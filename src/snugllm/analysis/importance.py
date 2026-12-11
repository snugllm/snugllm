"""Importance intelligence (FR-06).

* static proxies (no MLX, evidence = heuristic): expert down-projection norms, MLP block norms.
* calibration (MLX, evidence = calibration):
    - layer block influence: 1 - cos(h_in, h_out)        (ShortGPT)
    - expert REAP-style score: (1/N) Σ_tokens g_e(x)·||f_e(x)||  and router frequency
    - MLP channel importance: mean |activation| entering down_proj, summed per block
Scores only *rank* candidates; they never authorize deletion on their own (R-01).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from ..core import Model
from ..discovery.hardware import resident_calibration_bytes
from ..io.safetensors_io import dequantize_affine, read_bytes, to_float32
from ..planning.estimator import mlp_block

Progress = Callable[[float, str], None]


@dataclass
class Importance:
    model_fingerprint: str
    evidence: str  # "heuristic" | "calibration"
    layer_scores: dict[int, float] = field(default_factory=dict)
    expert_scores: dict[int, list[float]] = field(default_factory=dict)
    expert_frequency: dict[int, list[float]] = field(default_factory=dict)
    mlp_scores: dict[int, list[float]] = field(default_factory=dict)  # per block
    head_scores: dict[int, list[float]] = field(default_factory=dict)  # per KV group
    mlp_block_size: int = 64
    baseline_calibration_ppl: float | None = None
    profile: dict = field(default_factory=dict)
    methods: dict = field(default_factory=dict)
    seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Importance":
        imp = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        imp.layer_scores = {int(k): float(v) for k, v in imp.layer_scores.items()}
        imp.expert_scores = {int(k): list(v) for k, v in imp.expert_scores.items()}
        imp.expert_frequency = {int(k): list(v) for k, v in imp.expert_frequency.items()}
        imp.mlp_scores = {int(k): list(v) for k, v in imp.mlp_scores.items()}
        imp.head_scores = {int(k): list(v) for k, v in (imp.head_scores or {}).items()}
        return imp


# ------------------------------------------------------------------ static
def _dequant(model: Model, wname: str) -> np.ndarray | None:
    ck = model.ckpt
    t = ck.tensors[wname]
    bits = ck.quant_bits_for(wname)
    if bits:
        base = wname[: -len(".weight")]
        quantization = ck.quantization
        settings = quantization.get(base)
        mode = settings.get("mode", quantization.get("mode", "affine")) if isinstance(settings, dict) \
            else quantization.get("mode", "affine")
        if mode != "affine":
            return None
        if bits not in (2, 4, 8):
            return to_float32(ck.tensors[base + ".scales"])  # proxy: scale magnitudes
        wq = np.frombuffer(read_bytes(t), dtype=np.uint32).reshape(t.shape)
        return dequantize_affine(wq, to_float32(ck.tensors[base + ".scales"]),
                                 to_float32(ck.tensors[base + ".biases"]), bits, ck.group_size_for(wname))
    if t.dtype in ("BF16", "F16", "F32"):
        return to_float32(t)
    return None


def static_expert_scores(model: Model, layer_index: int) -> list[float] | None:
    layer = next(l for l in model.report.layers if l.index == layer_index)
    for name in layer.router_tensors:
        if (name.endswith(".mlp.e_score_correction_bias")
                and name.removesuffix(".e_score_correction_bias") + ".gate_weight" in layer.router_tensors):
            tensor = model.ckpt.tensors[name]
            if tensor.shape == (model.report.num_experts,) and tensor.dtype in ("BF16", "F16", "F32"):
                scores = to_float32(tensor)
                return (scores - scores.min()).tolist()
    down = [n for n in layer.expert_tensors if "down" in n and n.endswith(".weight")]
    if down:
        w = _dequant(model, down[0])
        if w is not None:
            return [float(np.linalg.norm(w[e])) for e in range(w.shape[0])]
    if layer.unstacked_expert_tensors:
        out = []
        for e in sorted(layer.unstacked_expert_tensors):
            names = [n for n in layer.unstacked_expert_tensors[e] if ("down" in n or "w2" in n) and n.endswith(".weight")]
            w = _dequant(model, names[0]) if names else None
            out.append(float(np.linalg.norm(w)) if w is not None else 0.0)
        return out
    for name in layer.router_tensors:
        tensor = model.ckpt.tensors[name]
        if (name.endswith(".mlp.gate.weight") and len(tensor.shape) == 2
                and tensor.dtype in ("BF16", "F16", "F32")):
            return np.linalg.norm(to_float32(tensor), axis=1).tolist()
    return None


def static_mlp_scores(model: Model, layer_index: int) -> list[float] | None:
    layer = next(l for l in model.report.layers if l.index == layer_index)
    if len(layer.mlp_tensors) != 3:
        return None
    blk = mlp_block(model.ckpt, model.report)
    down = _dequant(model, layer.mlp_tensors["down"])  # [H, I]
    up = _dequant(model, layer.mlp_tensors["up"])      # [I, H]
    if down is None or up is None or down.shape[-1] != model.report.intermediate_size:
        return None
    neuron = np.linalg.norm(down, axis=0) * np.linalg.norm(up, axis=1)
    return [float(x) for x in neuron.reshape(-1, blk).sum(axis=1)]


def static_head_scores(model: Model, layer_index: int) -> list[float] | None:
    """Per KV group: Σ over its query heads of ||o_proj[:, head block]|| (weak proxy)."""
    r = model.report
    layer = next(l for l in r.layers if l.index == layer_index)
    if "o" not in layer.attn_tensors or not r.num_kv_heads:
        return None
    w = _dequant(model, layer.attn_tensors["o"])
    hq, hd = r.num_attention_heads, r.head_dim
    if w is None or w.shape[-1] != hq * hd:
        return None
    per_head = np.linalg.norm(w.reshape(w.shape[0], hq, hd), axis=(0, 2))
    return [float(x) for x in per_head.reshape(r.num_kv_heads, -1).sum(1)]


def static_importance(model: Model, progress: Progress | None = None) -> Importance:
    t0 = time.time()
    imp = Importance(model.fingerprint, "heuristic", mlp_block_size=mlp_block(model.ckpt, model.report),
                     methods={"layers": "none (position heuristic used at selection time)",
                              "experts": "L2 norm of expert down-projection or router row (weak proxy)",
                              "mlp": "||down_proj[:, j]|| x ||up_proj[j, :]|| summed per block (weak proxy)",
                              "attention": "||o_proj[:, head]|| summed per KV group (weak proxy)"})
    layers = model.report.layers
    from ..adapters.inkling import Inkling2Adapter
    if isinstance(model.adapter, Inkling2Adapter):
        imp.methods["experts"] = "Learned router correction bias (input-independent heuristic)"
    for i, layer in enumerate(layers):
        if progress:
            progress(i / max(len(layers), 1), f"static analysis layer {layer.index}")
        if len(layer.attn_tensors) == 4:
            hs = static_head_scores(model, layer.index)
            if hs:
                imp.head_scores[layer.index] = hs
        if layer.mlp == "moe":
            s = static_expert_scores(model, layer.index)
            if s:
                imp.expert_scores[layer.index] = s
        elif layer.mlp == "dense":
            s = static_mlp_scores(model, layer.index)
            if s:
                imp.mlp_scores[layer.index] = s
    imp.seconds = round(time.time() - t0, 2)
    imp.warnings.append("Static weight proxies are low-confidence estimates of importance.")
    return imp


# --------------------------------------------------------------- calibration
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _image_files(images: str | None, limit: int = 32) -> list:
    if not images:
        return []
    from pathlib import Path
    p = Path(images).expanduser()
    files = [p] if p.is_file() else sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT)
    return files[:limit]


def calibrate(model: Model, workload: str = "general", *, seq_len: int = 512, max_tokens: int = 16384,
              extra_files: list[str] | None = None, progress: Progress | None = None,
              memory_budget_bytes: int | None = None, images: str | None = None,
              acknowledge_text_only: bool = False, stream: bool = False, pack: bool | None = None) -> Importance:
    """Run the model on the calibration profile and collect importance statistics."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load

    from .calibration import check_coverage, load_texts

    from ..adapters.base import mlx_lm_supports
    from ..adapters.registry import uses_vlm
    from .streaming import LayerStreamer, patch_after, resident_bytes_estimate

    need = resident_calibration_bytes(model.ckpt.total_bytes)
    streamed = bool(stream) or bool(memory_budget_bytes and need > memory_budget_bytes)
    if streamed:
        need = resident_bytes_estimate(model.ckpt, model.report)
        if memory_budget_bytes and need > memory_budget_bytes:
            raise MemoryError(f"Even streamed calibration needs ≈{need / 2**30:.1f} GB (non-layer weights + one "
                              f"layer) but the budget is {memory_budget_bytes / 2**30:.1f} GB (R-18).")

    t0 = time.time()
    texts, profile = load_texts(workload, extra_files)
    image_files = _image_files(images)
    use_vlm = bool(image_files) or uses_vlm(model.ckpt.config) or not mlx_lm_supports(model.report.model_type)
    if streamed and use_vlm:
        raise ValueError("SSD streaming is available for mlx-lm text models only (not image calibration).")
    if progress:
        progress(0.02, "loading model (lazy)" + (" with mlx-vlm" if use_vlm else "")
                 + (" — SSD layer streaming" if streamed else ""))
    proc = None
    if use_vlm:
        try:
            from mlx_vlm import load as vlm_load
        except ImportError as e:
            raise RuntimeError("Image calibration / this architecture needs mlx-vlm: pip install mlx-vlm") from e
        net, proc = vlm_load(str(model.ckpt.path))
        lm = net.language_model
        tok = getattr(proc, "tokenizer", proc)
    elif streamed:
        from mlx_lm.utils import load_model, load_tokenizer
        net, cfg = load_model(model.ckpt.path, lazy=True)
        tok = load_tokenizer(model.ckpt.path, eos_token_ids=cfg.get("eos_token_id"))
        lm = net
    else:
        net, tok = load(str(model.ckpt.path), lazy=True)
        lm = net
    if "multimodal" in model.report.kind and not image_files and not acknowledge_text_only:
        profile.warnings.append("Multimodal model calibrated on text only: expert pruning will require explicit "
                                "acknowledgement (R-13).")

    layers = lm.layers
    n = len(layers)
    acc = {"cos": [0.0] * n, "cnt": [0] * n}
    expert_acc: dict[int, dict] = {}
    mlp_acc: dict[int, object] = {}
    head_acc: dict[int, object] = {}
    hq, hd = model.report.num_attention_heads or 0, model.report.head_dim or 0
    E = model.report.num_experts

    def pending():
        t = [c for c in acc["cos"] if isinstance(c, mx.array)]
        t += [v for st in expert_acc.values() for k, v in st.items() if k in ("reap", "freq")]
        t += [v for v in mlp_acc.values() if v is not None] + [v for v in head_acc.values() if v is not None]
        return t

    # Probes patch the module *class* (parameter paths stay unchanged, which SSD streaming relies on).
    def layer_hook(i):
        def after(a, y):
            h = y[0] if isinstance(y, tuple) else y
            x, hh = a[0].astype(mx.float32), h.astype(mx.float32)
            cos = (x * hh).sum(-1) / (mx.linalg.norm(x, axis=-1) * mx.linalg.norm(hh, axis=-1) + 1e-6)
            acc["cos"][i] = acc["cos"][i] + cos.sum()
            acc["cnt"][i] += cos.size
        return after

    def gate_hook(i):
        def after(a, logits):
            expert_acc[i]["probs"] = mx.softmax(logits.astype(mx.float32), axis=-1)
        return after

    def switch_hook(i):
        def after(a, y):
            indices = a[1]
            st = expert_acc[i]
            probs = st.get("probs")
            norms = mx.linalg.norm(y.astype(mx.float32), axis=-1)
            g = mx.take_along_axis(probs, indices, axis=-1) if probs is not None else mx.ones_like(norms)
            flat = indices.reshape(-1)
            st["reap"] = st["reap"].at[flat].add((g * norms).reshape(-1))
            st["freq"] = st["freq"].at[flat].add(mx.ones(flat.shape, dtype=mx.float32))
            st["tokens"] += int(indices.size // indices.shape[-1])
        return after

    def down_hook(i):
        def after(a, _):
            x = a[0]
            s = mx.abs(x.astype(mx.float32)).reshape(-1, x.shape[-1]).sum(0)
            mlp_acc[i] = s if mlp_acc.get(i) is None else mlp_acc[i] + s
        return after

    def head_hook(i):
        def after(a, _):
            x = a[0]
            if hq and hd and x.shape[-1] == hq * hd:
                s = mx.linalg.norm(x.astype(mx.float32).reshape(-1, hq, hd), axis=-1).sum(0)
                head_acc[i] = s if head_acc.get(i) is None else head_acc[i] + s
        return after

    for i in range(n):
        layer = layers[i]
        for attr in ("mlp", "block_sparse_moe", "moe", "feed_forward"):
            blk = layer[attr] if attr in layer else None
            if not isinstance(blk, nn.Module):
                continue
            if "gate" in blk and "switch_mlp" in blk and E:
                expert_acc[i] = {"reap": mx.zeros((E,)), "freq": mx.zeros((E,)), "tokens": 0}
                patch_after(blk["gate"], gate_hook(i))
                patch_after(blk["switch_mlp"], switch_hook(i))
            elif "down_proj" in blk:
                patch_after(blk["down_proj"], down_hook(i))
            break
        attn = layer["self_attn"] if "self_attn" in layer else None
        if isinstance(attn, nn.Module) and "o_proj" in attn:
            patch_after(attn["o_proj"], head_hook(i))
        patch_after(layer, layer_hook(i))
    streamer = None
    if streamed:
        streamer = LayerStreamer(net, model.ckpt.path)
        for i in range(n):
            def release(a, y, i=i):
                mx.eval([y[0] if isinstance(y, tuple) else y] + pending())
                streamer.release(layers[i], i)
            patch_after(layers[i], release)

    tokens_per_cat: dict[str, int] = {}
    chunks: list[list[int]] = []
    for cat, t in texts:
        ids = tok.encode(t)
        tokens_per_cat[cat] = tokens_per_cat.get(cat, 0) + len(ids)
        chunks.append(ids[:seq_len])
    profile.tokens = tokens_per_cat
    if not any(len(c) >= 2 for c in chunks):
        raise ValueError("The model's tokenizer produced no tokens for the calibration texts. "
                         "Check that the checkpoint folder has its tokenizer files (tokenizer.json).")
    total, nll_sum, nll_cnt = 0, 0.0, 0
    if streamed if pack is None else pack:
        # pack every calibration token into equal rows → a single pass over the weights on SSD
        flat = [t for c in chunks for t in c][:max_tokens]
        rows = [flat[k:k + seq_len] for k in range(0, len(flat) - seq_len + 1, seq_len)] or [flat]
        batches = [rows]
    else:
        batches = [[c] for c in chunks if len(c) >= 2]
    for bi, batch in enumerate(batches):
        if total >= max_tokens:
            break
        x = mx.array(batch)
        logits = lm(x)
        logits = getattr(logits, "logits", logits)
        lp = nn.losses.cross_entropy(logits[:, :-1].astype(mx.float32), x[:, 1:], reduction="sum")
        mx.eval([lp] + pending())
        nll_sum += lp.item()
        nll_cnt += x.shape[0] * (x.shape[1] - 1)
        total += x.size
        if progress:
            progress(0.05 + 0.9 * min(total / max_tokens, (bi + 1) / len(batches)), f"calibration {total} tokens")
    if streamer is not None:
        profile.warnings.append(f"SSD layer streaming used: {streamer.reads} layer reloads, rows packed to "
                                f"{seq_len} tokens.")

    if image_files:
        from mlx_vlm import generate as vlm_generate
        from mlx_vlm.prompt_utils import apply_chat_template
        prompt = apply_chat_template(proc, net.config if hasattr(net, "config") else {},
                                     "Describe this image in detail.", num_images=1)
        for k, img in enumerate(image_files):
            vlm_generate(net, proc, prompt, image=[str(img)], max_tokens=1, verbose=False)
            mx.eval([c for c in acc["cos"] if isinstance(c, mx.array)]
                    + [v for st in expert_acc.values() for kk, v in st.items() if kk in ("reap", "freq")])
            if progress:
                progress(0.95, f"image calibration {k + 1}/{len(image_files)}")
        profile.modalities = ["text", "image"]
        profile.samples["image"] = len(image_files)

    imp = Importance(model.fingerprint, "calibration", mlp_block_size=mlp_block(model.ckpt, model.report),
                     profile=profile.to_dict(),
                     methods={"layers": "block influence 1 - cos(h_in, h_out), mean over tokens",
                              "experts": "REAP-style (1/N) Σ g_e(x)·||f_e(x)||; router frequency recorded",
                              "mlp": "mean |activation| entering down_proj, summed per block"})
    for i in range(n):
        if acc["cnt"][i]:
            imp.layer_scores[i] = float(1 - float(acc["cos"][i].item() if hasattr(acc["cos"][i], "item")
                                                  else acc["cos"][i]) / acc["cnt"][i])
    for i, st in expert_acc.items():
        N = max(st["tokens"], 1)
        imp.expert_scores[i] = [float(v) / N for v in np.array(st["reap"])]
        imp.expert_frequency[i] = [float(v) / N for v in np.array(st["freq"])]
    blk = imp.mlp_block_size
    for i, s in mlp_acc.items():
        if s is None:
            continue
        a = np.array(s) / max(total, 1)
        if a.size % blk == 0:
            imp.mlp_scores[i] = [float(v) for v in a.reshape(-1, blk).sum(1)]
    kvh = model.report.num_kv_heads or 0
    for i, s in head_acc.items():
        if s is not None and kvh:
            a = np.array(s) / max(total, 1)
            imp.head_scores[i] = [float(v) for v in a.reshape(kvh, -1).sum(1)]
    imp.methods["attention"] = "mean per-head output norm entering o_proj, summed per KV group"
    imp.baseline_calibration_ppl = float(np.exp(nll_sum / nll_cnt)) if nll_cnt else None
    imp.warnings = check_coverage(profile, model.report) + profile.warnings
    imp.seconds = round(time.time() - t0, 2)
    del net
    mx.clear_cache()
    if progress:
        progress(1.0, "calibration complete")
    return imp
