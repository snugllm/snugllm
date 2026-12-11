"""Post-transformation verification (FR-15, NN-10): headers, shapes, config, runtime load."""
from __future__ import annotations

from pathlib import Path

from ..adapters.registry import uses_vlm
from ..discovery.architecture import analyze
from ..io.checkpoint import Checkpoint
from ..io.integrity import structural_fingerprint
from ..io.safetensors_io import MalformedCheckpoint
from ..planning.estimator import mlp_block
from .runner_util import WorkerError, run_worker


def verify(model, plan, sel, out_dir: str | Path, runtime_check: bool = True) -> dict:
    errors, checks = [], []

    def check(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        if not ok:
            errors.append(f"{name}: {detail}")

    try:
        new = Checkpoint.load(out_dir)
    except (MalformedCheckpoint, FileNotFoundError, ValueError) as e:
        return {"ok": False, "errors": [f"reopen: {e}"], "checks": checks}
    rep = analyze(new)
    check("reopen headers", True, f"{len(new.tensors)} tensors")
    exp_layers = len(sel.kept_layers)
    check("layer count", rep.num_layers == exp_layers, f"{rep.num_layers} vs expected {exp_layers}")
    cfg_layers = new.cfg("num_hidden_layers", "n_layer", "num_layers")
    check("config num_hidden_layers", cfg_layers in (None, exp_layers), f"{cfg_layers}")
    if sel.expert_keep:
        k = len(next(iter(sel.expert_keep.values())))
        check("config num_experts", rep.num_experts == k, f"{rep.num_experts} vs {k}")
        bad = [n for layer in rep.moe_layers for n in layer.expert_tensors + layer.router_tensors
               if new.tensors[n].shape[0] != k]
        check("expert/router dim0", not bad, bad[0] if bad else f"all = {k}")
        missing_router = [l.index for l in rep.moe_layers if not l.router_tensors]
        check("router tensors present", not missing_router, str(missing_router[:5]))
        if uses_vlm(model.ckpt.config):
            expected = {name: (k, *model.ckpt.tensors[name].shape[1:])
                        for layer in model.report.moe_layers for name in layer.expert_tensors + layer.router_tensors}
            mismatches = [name for name, shape in expected.items() if name not in new.tensors
                          or new.tensors[name].shape != shape or new.tensors[name].dtype != model.ckpt.tensors[name].dtype]
            check("Expert, scale and router shapes and dtypes", not mismatches, str(mismatches[:5]))
    if sel.mlp_keep_blocks:
        inter = len(next(iter(sel.mlp_keep_blocks.values()))) * mlp_block(model.ckpt, model.report)
        check("config intermediate_size", rep.intermediate_size == inter, f"{rep.intermediate_size} vs {inter}")
    if sel.head_keep:
        k = len(next(iter(sel.head_keep.values())))
        check("config num_key_value_heads", rep.num_kv_heads == k, f"{rep.num_kv_heads} vs {k}")
        bad = [l.index for l in rep.attention_layers if len(l.attn_tensors) == 4
               and new.tensors[l.attn_tensors["k"]].shape[0] != k * rep.head_dim]
        check("k/v projection rows", not bad, str(bad[:5]))
    if sel.vocab:
        from .vocab import verify_tokenizer
        ok, detail = verify_tokenizer(out_dir, sel.vocab)
        check("tokenizer round-trip + id remap", ok, detail)
        check("config vocab_size", rep.vocab_size == len(sel.vocab["keep_ids"]), f"{rep.vocab_size}")
    tok_files = [p.name for p in model.ckpt.other_files
                 if "token" in p.name or p.name in ("vocab.json", "merges.txt")]
    missing = [f for f in tok_files if not (Path(out_dir) / f).exists()]
    check("tokenizer files present", not missing, ",".join(missing))
    if plan.quant_bits:
        q = new.quantization
        check("quantization metadata", bool(q) and int(q.get("bits", 0)) == plan.quant_bits, str(q))
    runtime = None
    if runtime_check and not errors:
        backend = "mlx-vlm" if uses_vlm(model.ckpt.config) else "mlx-lm"
        try:
            from ..evaluation.fingerprint import needs_streaming
            if needs_streaming(out_dir):
                runtime = run_worker("stream_check", {"path": str(out_dir)}, timeout=7200)
                check("mlx-lm streamed load + forward (larger than memory)", True, repr(runtime.get("sample", "")))
            else:
                runtime = run_worker("load_check", {"path": str(out_dir)}, timeout=1800)
                check(f"{backend} load + generate", True, repr(runtime.get("sample", ""))[:80])
        except (WorkerError, OSError) as e:
            check(f"{backend} load + generate", False, str(e)[-300:])
    return {"ok": not errors, "errors": errors, "checks": checks, "runtime": runtime,
            "output_fingerprint": structural_fingerprint(new), "output_bytes": new.total_bytes,
            "output_layers": rep.num_layers, "output_params": rep.total_params}
