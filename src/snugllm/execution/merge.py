"""Expert merging (B8): fold pruned experts into their most similar kept expert.

Similarity = cosine between router rows (what inputs route to each expert).
Merged weights = usage-weighted average (router frequency from calibration when
available, otherwise uniform). Quantized experts are dequantized, averaged and
re-quantized with MLX-compatible affine quantization (2/4/8-bit).
"""
from __future__ import annotations

import numpy as np

from ..io.safetensors_io import (OutTensor, dequantize_affine, encode_float, quantize_affine, read_bytes,
                                 to_float32)


def _float(model, name: str) -> np.ndarray:
    ck = model.ckpt
    t = ck.tensors[name]
    bits = ck.quant_bits_for(name)
    if bits:
        base = name[: -len(".weight")]
        wq = np.frombuffer(read_bytes(t), dtype=np.uint32).reshape(t.shape)
        return dequantize_affine(wq, to_float32(ck.tensors[base + ".scales"]), to_float32(ck.tensors[base + ".biases"]),
                                 bits, ck.group_size_for(name))
    return to_float32(t)


def plan_merges(model, expert_keep: dict[int, list[int]], importance=None) -> dict[int, dict[int, list[int]]]:
    out: dict[int, dict[int, list[int]]] = {}
    layers = {l.index: l for l in model.report.layers}
    for li, keep in expert_keep.items():
        layer = layers[li]
        router = next((n for n in layer.router_tensors if n.endswith(".weight")), None)
        if router is None:
            raise ValueError(f"layer {li}: router weight not found for merging")
        R = _float(model, router)
        R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)
        E = R.shape[0]
        sim = R @ R.T
        mapping = {k: [] for k in keep}
        for d in range(E):
            if d in mapping:
                continue
            target = max(keep, key=lambda k: sim[d, k])
            mapping[target].append(d)
        out[li] = mapping
    return out


def merged_expert_tensors(model, sel, layer_by_idx, remap) -> dict[str, OutTensor]:
    """Return replacement OutTensors (keyed by *source* name) for every stacked expert tensor in merged layers."""
    ck = model.ckpt
    out: dict[str, OutTensor] = {}
    for li, mapping in sel.merge_map.items():
        layer = layer_by_idx[li]
        keep = sorted(mapping)
        freq = None
        if getattr(sel, "importance", None) is not None and sel.importance.expert_frequency.get(li):
            freq = np.array(sel.importance.expert_frequency[li], dtype=np.float64)
        weights = [n for n in layer.expert_tensors if n.endswith(".weight")]
        for wname in weights:
            W = _float(model, wname)  # [E, out, in]
            rows = []
            for k in keep:
                members = [k] + mapping[k]
                w = freq[members] if freq is not None else np.ones(len(members))
                w = w / (w.sum() or 1.0)
                rows.append(np.tensordot(w, W[members], axes=1))
            new = np.stack(rows).astype(np.float32)
            bits = ck.quant_bits_for(wname)
            src = ck.tensors[wname]
            if bits:
                base = wname[: -len(".weight")]
                gs = ck.group_size_for(wname)
                packed, scales, biases = quantize_affine(new, bits, gs)
                sdt = ck.tensors[base + ".scales"].dtype
                out[wname] = OutTensor.from_bytes(wname, "U32", packed.shape, packed.tobytes())
                out[base + ".scales"] = OutTensor.from_bytes(base + ".scales", sdt, scales.shape, encode_float(scales, sdt))
                out[base + ".biases"] = OutTensor.from_bytes(base + ".biases", sdt, biases.shape, encode_float(biases, sdt))
            else:
                out[wname] = OutTensor.from_bytes(wname, src.dtype, new.shape, encode_float(new, src.dtype))
    return out
