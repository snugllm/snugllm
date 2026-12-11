"""Structural surgery + transactional export (NN-01, NN-10, NN-11, R-04, R-22).

Every output is first written to a private staging directory, verified, and only then
atomically renamed. The source checkpoint is opened read-only and never written.
"""
from __future__ import annotations

import ctypes
import datetime as _dt
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .. import __version__
from ..core import Model
from ..io.integrity import digest, directory_signature, hash_directory
from ..io.safetensors_io import OutTensor, write_safetensors
from ..planning import compat
from ..planning.estimator import (attn_aux, attn_norm_rows, estimate, experts_to_keep, kv_groups_to_keep, mlp_block,
                                  mlp_neurons_to_remove)
from ..planning.plan import Plan

Progress = Callable[[float, str], None]
GiB = 2**30


class SurgeryError(RuntimeError):
    pass


@dataclass
class Selection:
    kept_layers: list[int]
    expert_keep: dict[int, list[int]] = field(default_factory=dict)
    mlp_keep_blocks: dict[int, list[int]] = field(default_factory=dict)
    head_keep: dict[int, list[int]] = field(default_factory=dict)  # layer -> kept KV groups
    merge_map: dict[int, dict[int, list[int]]] = field(default_factory=dict)  # layer -> kept -> merged-in
    vocab: dict | None = None
    importance: object = None
    evidence: dict[str, str] = field(default_factory=dict)


# ------------------------------------------------------------------ guards
def _guard_paths(src: Path, out: Path) -> None:
    if out.exists() or out.is_symlink():
        raise SurgeryError(f"Output {out} already exists; choose a new directory (originals and prior outputs are "
                           "never overwritten).")
    src, out = src.resolve(), out.resolve()
    if out == src or src in out.parents or out in src.parents:
        raise SurgeryError(f"Output {out} must be outside the source checkpoint {src} (NN-01).")


def _publish(staged: Path, out: Path) -> None:
    if sys.platform == "darwin":
        rename = ctypes.CDLL(None, use_errno=True).renamex_np
        rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        if rename(os.fsencode(staged), os.fsencode(out), 0x00000004):  # RENAME_EXCL
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), str(out))
    else:
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"Output {out} already exists.")
        staged.rename(out)


def _guard_disk(out: Path, need: int) -> None:
    parent = out.parent
    parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(parent).free
    if need * 1.05 > free:
        raise SurgeryError(f"Not enough free disk at {parent}: need ≈{need / GiB:.2f} GB, have {free / GiB:.2f} GB.")


# --------------------------------------------------------------- selection
def select(model: Model, plan: Plan, importance=None) -> Selection:
    r = model.report
    removed = set(plan.remove_layers)
    kept = [l.index for l in r.layers if l.index not in removed]
    sel = Selection(kept_layers=kept, importance=importance)
    sel.evidence["layers"] = "user-selected"

    keep_e = experts_to_keep(r, plan.expert_prune_ratio)
    if keep_e:
        from ..analysis.importance import static_expert_scores
        basis = set()
        for layer in r.moe_layers:
            if layer.index in removed:
                continue
            scores = importance.expert_scores.get(layer.index) if importance is not None else None
            if scores and len(scores) == r.num_experts:
                basis.add(importance.evidence)
            else:
                scores = static_expert_scores(model, layer.index)
                basis.add("heuristic")
            if not scores:
                raise SurgeryError(f"Cannot rank experts in layer {layer.index}.")
            order = sorted(range(len(scores)), key=lambda e: scores[e], reverse=True)
            sel.expert_keep[layer.index] = sorted(order[:keep_e])
        sel.evidence["experts"] = "+".join(sorted(basis))

    keep_kv = kv_groups_to_keep(r, plan.attn_group_prune_ratio)
    if keep_kv:
        from ..analysis.importance import static_head_scores
        basis = set()
        for layer in r.attention_layers:
            if layer.index in removed:
                continue
            hs = getattr(importance, "head_scores", None) if importance is not None else None
            scores = hs.get(layer.index) if hs else None
            if scores and len(scores) == r.num_kv_heads:
                basis.add(importance.evidence)
            else:
                scores = static_head_scores(model, layer.index)
                basis.add("heuristic")
            order = sorted(range(r.num_kv_heads), key=lambda g: scores[g], reverse=True)
            sel.head_keep[layer.index] = sorted(order[:keep_kv])
        sel.evidence["attention_heads"] = "+".join(sorted(basis))

    if keep_e and plan.merge_experts:
        from .merge import plan_merges
        sel.merge_map = plan_merges(model, sel.expert_keep, importance)
        sel.evidence["experts"] += " (merged)"

    if plan.vocab_corpus:
        from .vocab import plan_vocabulary
        sel.vocab = plan_vocabulary(model.ckpt.path, plan.vocab_corpus)
        sel.evidence["vocabulary"] = "corpus token usage"

    rm = mlp_neurons_to_remove(model.ckpt, r, plan.mlp_prune_ratio)
    if rm:
        from ..analysis.importance import static_mlp_scores
        blk = mlp_block(model.ckpt, r)
        nblocks = r.intermediate_size // blk
        keep_n = nblocks - rm // blk
        basis = set()
        for layer in r.layers:
            if layer.index in removed or len(layer.mlp_tensors) != 3:
                continue
            scores = importance.mlp_scores.get(layer.index) if importance is not None else None
            if scores and len(scores) == nblocks and importance.mlp_block_size == blk:
                basis.add(importance.evidence)
            else:
                scores = static_mlp_scores(model, layer.index)
                basis.add("heuristic")
            if not scores:
                raise SurgeryError(f"Cannot rank MLP blocks in layer {layer.index}.")
            order = sorted(range(nblocks), key=lambda b: scores[b], reverse=True)
            sel.mlp_keep_blocks[layer.index] = sorted(order[:keep_n])
        sel.evidence["mlp_neurons"] = "+".join(sorted(basis))
    return sel


# --------------------------------------------------------------- transform
def build_outputs(model: Model, plan: Plan, sel: Selection) -> tuple[dict[Path, list[OutTensor]], dict]:
    """Map every source tensor to zero or one output tensor, grouped by source shard."""
    ck, r = model.ckpt, model.report
    prefix = r.layer_prefix
    old_n = r.num_layers
    remap = {old: new for new, old in enumerate(sel.kept_layers)}
    n_removed = old_n - len(sel.kept_layers)
    layer_re = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.(.*)$") if prefix else None

    drop: set[str] = set()
    if plan.drop_mtp and "mtp" in r.components:
        drop.update(r.components["mtp"].tensors)
    if plan.drop_multimodal:
        for c in r.components.values():
            if c.category == "multimodal":
                drop.update(c.tensors)

    layer_by_idx = {l.index: l for l in r.layers}
    expert_set: dict[str, int] = {}
    router_set: dict[str, int] = {}
    unstacked: dict[str, tuple[int, int]] = {}
    mlp_rows: dict[str, int] = {}
    mlp_cols: dict[str, int] = {}
    for idx, layer in layer_by_idx.items():
        for t in layer.expert_tensors:
            expert_set[t] = idx
        for t in layer.router_tensors:
            router_set[t] = idx
        for e, ts in layer.unstacked_expert_tensors.items():
            for t in ts:
                unstacked[t] = (idx, e)
        if idx in sel.mlp_keep_blocks:
            for role, w in layer.mlp_tensors.items():
                base = w[: -len(".weight")]
                for suf in (".weight", ".scales", ".biases", ".bias"):
                    nm = base + suf
                    if nm not in ck.tensors:
                        continue
                    if role in ("gate", "up"):
                        mlp_rows[nm] = idx
                    elif suf != ".bias":
                        mlp_cols[nm] = idx

    head_rows: dict[str, list[int]] = {}
    head_cols: dict[str, tuple[list[int], int]] = {}
    hd = r.head_dim or 0
    n_rep = (r.num_attention_heads or 1) // max(r.num_kv_heads or 1, 1)
    for idx, groups_kept in sel.head_keep.items():
        layer = layer_by_idx[idx]
        q_heads = [g * n_rep + j for g in groups_kept for j in range(n_rep)]
        q_rows = [h * hd + d for h in q_heads for d in range(hd)]
        kv_rows = [g * hd + d for g in groups_kept for d in range(hd)]
        for role, rows in (("q", q_rows), ("k", kv_rows), ("v", kv_rows)):
            for nm in attn_aux(ck, layer.attn_tensors[role]):
                head_rows[nm] = rows
        for nm, kind in attn_norm_rows(ck, r, layer).items():
            head_rows[nm] = q_rows if kind == "q" else kv_rows
        for nm in attn_aux(ck, layer.attn_tensors["o"]):
            if nm.endswith(".bias"):
                continue
            if nm.endswith(".weight"):
                bits = ck.quant_bits_for(nm)
                elems = hd * bits // 32 if bits else hd
            else:
                elems = hd // (ck.group_size_for(layer.attn_tensors["o"]) or 64)
            head_cols[nm] = (q_heads, elems)

    vocab_rows: dict[str, list[int]] = {}
    if sel.vocab:
        for key in ("token_embeddings", "lm_head"):
            c = r.components.get(key)
            for t in (c.tensors if c else []):
                if ck.tensors[t].shape and ck.tensors[t].shape[0] == r.vocab_size:
                    vocab_rows[t] = sel.vocab["keep_ids"]

    merged: dict[str, OutTensor] = {}
    if sel.merge_map:
        from .merge import merged_expert_tensors
        merged = merged_expert_tensors(model, sel, layer_by_idx, remap)

    blk = mlp_block(ck, r)
    groups: dict[Path, list[OutTensor]] = defaultdict(list)
    stats = defaultdict(int)
    for name, t in ck.tensors.items():
        if name in drop:
            stats["dropped_component"] += 1
            continue
        new_name = name
        m = layer_re.match(name) if layer_re else None
        if m:
            idx = int(m.group(1))
            if idx < old_n:
                if idx not in remap:
                    stats["dropped_layer"] += 1
                    continue
                new_name = f"{prefix}.{remap[idx]}.{m.group(2)}"
            else:  # trailing MTP layers (DeepSeek-style) shift down
                new_name = f"{prefix}.{idx - n_removed}.{m.group(2)}"

        if name in merged:
            out = merged[name]
            out.name = new_name
            stats["experts_merged"] += 1
        elif name in head_rows:
            out = OutTensor.select_rows(t, head_rows[name], new_name)
            stats["attn_rows_sliced"] += 1
        elif name in head_cols:
            heads, elems = head_cols[name]
            out = OutTensor.select_last_dim_blocks(t, heads, elems, new_name)
            stats["attn_cols_sliced"] += 1
        elif name in vocab_rows:
            out = OutTensor.select_rows(t, vocab_rows[name], new_name)
            stats["vocab_rows_sliced"] += 1
        elif name in expert_set and expert_set[name] in sel.expert_keep:
            out = OutTensor.select_rows(t, sel.expert_keep[expert_set[name]], new_name)
            stats["experts_sliced"] += 1
        elif name in router_set and router_set[name] in sel.expert_keep:
            out = OutTensor.select_rows(t, sel.expert_keep[router_set[name]], new_name)
            stats["router_sliced"] += 1
        elif name in unstacked and unstacked[name][0] in sel.expert_keep:
            li, e = unstacked[name]
            keep = sel.expert_keep[li]
            if e not in keep:
                stats["unstacked_expert_dropped"] += 1
                continue
            new_name = re.sub(r"experts\.\d+\.", f"experts.{keep.index(e)}.", new_name, count=1)
            out = OutTensor.copy(t, new_name)
        elif name in mlp_rows:
            keep_blocks = sel.mlp_keep_blocks[mlp_rows[name]]
            rows = [b * blk + j for b in keep_blocks for j in range(blk)]
            out = OutTensor.select_rows(t, rows, new_name)
            stats["mlp_rows_sliced"] += 1
        elif name in mlp_cols:
            keep_blocks = sel.mlp_keep_blocks[mlp_cols[name]]
            if name.endswith(".weight"):
                bits = ck.quant_bits_for(name)
                block_elems = blk * bits // 32 if bits else blk
            else:  # quantization scales / biases: one column per group
                block_elems = 1
            out = OutTensor.select_last_dim_blocks(t, keep_blocks, block_elems, new_name)
            stats["mlp_cols_sliced"] += 1
        else:
            out = OutTensor.copy(t, new_name)
            stats["copied"] += 1
        groups[t.file].append(out)
    return groups, dict(stats)


def _rewrite_quant_overrides(cfg: dict, prefix: str, remap: dict[int, int]) -> None:
    for key in ("quantization", "quantization_config"):
        q = cfg.get(key)
        if not isinstance(q, dict):
            continue
        new = {}
        for k, v in q.items():
            m = re.match(rf"^{re.escape(prefix)}\.(\d+)\.(.*)$", k) if prefix else None
            if m and isinstance(v, (dict, bool)):
                i = int(m.group(1))
                if i in remap:
                    new[f"{prefix}.{remap[i]}.{m.group(2)}"] = v
            else:
                new[k] = v
        cfg[key] = new


def write_structural(model: Model, plan: Plan, sel: Selection, out: Path, progress: Progress | None = None) -> dict:
    ck, r = model.ckpt, model.report
    groups, stats = build_outputs(model, plan, sel)
    out.mkdir(parents=True)
    separate = model.adapter.separate_weight_files
    files = [f for f in ck.weight_files if groups.get(f) and f.name not in separate]
    total = sum(o.nbytes for f in files for o in groups[f]) or 1
    done = [0]
    last = [-1]

    def on_bytes(n):
        done[0] += n
        pct = int(100 * done[0] / total)
        if progress and pct != last[0]:
            last[0] = pct
            progress(done[0] / total, f"writing tensors {done[0] / GiB:.2f}/{total / GiB:.2f} GB")

    weight_map, total_size = {}, 0
    nfiles = len(files)
    for k, f in enumerate(files):
        fname = "model.safetensors" if nfiles == 1 else f"model-{k + 1:05d}-of-{nfiles:05d}.safetensors"
        write_safetensors(out / fname, groups[f], {"format": "mlx"}, on_bytes)
        for o in groups[f]:
            weight_map[o.name] = fname
            total_size += o.nbytes
    for f in ck.weight_files:
        if f.name in separate and groups.get(f):
            shutil.copyfile(f, out / f.name)
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total_size}, "weight_map": dict(sorted(weight_map.items()))}, indent=2), encoding="utf-8")

    remap = {old: new for new, old in enumerate(sel.kept_layers)}
    keep_e = next(iter(sel.expert_keep.values()), None)
    cfg = model.adapter.rewrite_config(
        ck.config, kept_layers=sel.kept_layers if plan.remove_layers else None, old_num_layers=r.num_layers,
        experts_kept=len(keep_e) if keep_e is not None else None,
        new_intermediate=(len(next(iter(sel.mlp_keep_blocks.values()))) * mlp_block(ck, r)
                          if sel.mlp_keep_blocks else None),
        dropped_mtp=plan.drop_mtp and "mtp" in r.components,
        kv_heads_kept=len(next(iter(sel.head_keep.values()))) if sel.head_keep else None, head_dim=r.head_dim)
    if sel.vocab:
        from .vocab import rewrite_config_ids
        rewrite_config_ids(cfg, sel.vocab)
    if plan.remove_layers:
        _rewrite_quant_overrides(cfg, r.layer_prefix, remap)
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    for p in ck.other_files:
        if p.name in ("config.json", "manifest.json"):
            continue
        shutil.copyfile(p, out / p.name)  # tokenizer etc.: byte-exact (NN-08)
    if sel.vocab:
        from .vocab import write_tokenizer
        write_tokenizer(ck.path, out, sel.vocab)  # explicit, recorded tokenizer surgery
    return {"tensor_stats": stats, "config": cfg}


# ------------------------------------------------------------------ execute
def execute(model: Model, plan: Plan, out_dir: str | Path, *, importance=None, mode: str = "experiment",
            approved: bool = False, hash_inputs: bool = False, progress: Progress | None = None,
            extra_manifest: dict | None = None, runtime_check: bool = True,
            before_publish: Callable[[Path, dict], None] | None = None, publish: bool = True) -> dict:
    """Run the plan into a new directory. Returns the manifest.

    mode="experiment": disposable copy inside the workspace.
    mode="production": requires approved=True (NN-15).
    """
    if mode == "production" and (not approved or before_publish is None):
        raise SurgeryError("Production export requires explicit approval and a pre-publication policy check.")
    if plan.is_noop:
        raise SurgeryError("Plan contains no operations.")
    from .verify import verify

    out = Path(out_dir).expanduser()
    out = out.parent.resolve() / out.name
    _guard_paths(model.ckpt.path, out)
    cr = compat.validate(plan, model.report, model.adapter, importance)
    if not cr.ok:
        raise SurgeryError("Plan rejected by compatibility graph: " + "; ".join(cr.errors))
    est = estimate(model.ckpt, model.report, plan, model.adapter, None, importance)
    if est.errors:
        raise SurgeryError("; ".join(est.errors))
    _guard_disk(out, int(est.memory["temp_disk_bytes"]["value"]))

    t0 = time.time()
    phase = lambda a, b: (lambda f, msg: progress(a + (b - a) * f, msg)) if progress else None
    manifest = {
        "tool": "snugllm", "version": __version__, "mode": mode,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "source": {"path": str(model.ckpt.path), "name": model.name, "fingerprint": model.fingerprint,
                   "model_type": model.report.model_type, "bytes": model.ckpt.total_bytes,
                   "license": model.ckpt.license},
        "plan": plan.to_dict(), "operations_order": cr.order, "compat": cr.to_dict(),
        "estimate": est.to_dict(), "approved": approved, **(extra_manifest or {}),
    }
    hash_inputs = hash_inputs or mode == "production"
    source_signature = directory_signature(model.ckpt.path) if hash_inputs else None
    if hash_inputs:
        if progress:
            progress(0.01, "hashing source files")
        manifest["source"]["file_sha256"] = hash_directory(model.ckpt.path)

    with tempfile.TemporaryDirectory(prefix=".snugllm-", dir=out.parent) as work_dir:
        work_dir = Path(work_dir)
        partial = work_dir / "checkpoint"
        staging = work_dir / "structural"
        healed = work_dir / "healed"
        sel = select(model, plan, importance)
        manifest["selection"] = {"kept_layers": sel.kept_layers, "removed_layers": plan.remove_layers,
                                 "expert_keep": {str(k): v for k, v in sel.expert_keep.items()},
                                 "mlp_keep_blocks": {str(k): v for k, v in sel.mlp_keep_blocks.items()},
                                 "kv_groups_kept": {str(k): v for k, v in sel.head_keep.items()},
                                 "expert_merges": {str(k): {str(a): b for a, b in v.items()}
                                                   for k, v in sel.merge_map.items()},
                                 "vocab_kept": len(sel.vocab["keep_ids"]) if sel.vocab else None,
                                 "vocab_keep_ids_sha256": digest(sel.vocab["keep_ids"]) if sel.vocab else None,
                                 "evidence": sel.evidence}
        structural_ops = [o for o in cr.order if o not in ("quantization", "healing")]
        later = [o for o in ("healing", "quantization") if o in cr.order]
        current = model.ckpt.path
        if structural_ops:
            target = staging if later else partial
            res = write_structural(model, plan, sel, target, phase(0.02, 0.45 if later else 0.85))
            manifest["tensor_stats"] = res["tensor_stats"]
            current = target
        if plan.heal_steps:
            from ..analysis.calibration import load_texts
            from .quantize import heal
            if progress:
                progress(0.5, f"LoRA healing ({plan.heal_steps} steps on calibration data)")
            texts = [t for _, t in load_texts("general")[0]]
            target = healed if plan.quant_bits else partial
            manifest["healing"] = heal(current, target, plan.heal_steps, texts)
            manifest["healing"]["data"] = "calibration (never held-out)"
            manifest["healing"]["calibration_sha256"] = digest(texts)
            current = target
        if plan.quant_bits:
            from .quantize import quantize
            if progress:
                progress(0.65, f"quantizing to {plan.quant_bits}-bit (mlx-lm subprocess)")
            quantize(current, partial, plan.quant_bits, plan.quant_group_size, plan.quant_recipe)
        for p in (staging, healed):
            if p.exists():
                shutil.rmtree(p)  # intermediate stages created by this run
        if progress:
            progress(0.88, "verifying output")
        v = verify(model, plan, sel, partial, runtime_check=runtime_check)
        manifest["verification"] = v
        if not v["ok"]:
            raise SurgeryError("Verification failed: " + "; ".join(v["errors"]))
        manifest["output"] = {"path": str(out), "fingerprint": v.get("output_fingerprint"),
                              "bytes": v.get("output_bytes")}
        if before_publish:
            before_publish(partial, manifest)
        manifest["output"]["file_sha256"] = hash_directory(partial)
        if hash_inputs and directory_signature(model.ckpt.path) != source_signature:
            raise SurgeryError("Source checkpoint changed during the run.")
        manifest["seconds"] = round(time.time() - t0, 2)
        manifest["status"] = "ok"
        (partial / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        if publish:
            if mode == "production":
                from .runner_util import finish_job
                finish_job()
            _publish(partial, out)
    if progress:
        progress(1.0, "done")
    return manifest
