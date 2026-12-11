"""Opportunity discovery: 12 categories, honest status from the adapter (FR-02, FR-03)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..adapters.base import INSPECTION, NOT_APPLICABLE, Adapter
from ..adapters.registry import uses_vlm
from ..discovery.architecture import ArchitectureReport
from ..io.checkpoint import Checkpoint


@dataclass
class Opportunity:
    id: str
    category: str
    title: str
    description: str
    status: str
    status_reason: str = ""
    affected_tensors: int = 0
    component_bytes: int = 0
    max_savings_bytes: int = 0
    affects: list[str] = field(default_factory=list)
    reversibility: str = "Original checkpoint is never modified; the operation itself is not invertible."
    required_validation: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _mlp_bytes(ckpt: Checkpoint, report: ArchitectureReport) -> tuple[int, int]:
    total = n = 0
    for layer in report.layers:
        for w in layer.mlp_tensors.values():
            base = w[: -len(".weight")]
            for suf in (".weight", ".scales", ".biases", ".bias"):
                if base + suf in ckpt.tensors:
                    total += ckpt.tensors[base + suf].nbytes
                    n += 1
    return total, n


def discover(ckpt: Checkpoint, report: ArchitectureReport, adapter: Adapter) -> list[Opportunity]:
    r = report
    ops: list[Opportunity] = []

    def cap(op):
        c = adapter.capability(op, r)
        return c.status, c.reason, c.limitations

    reload = "Reload in mlx-vlm" if uses_vlm(ckpt.config) else "Reload in mlx-lm"
    std_val = [reload, "Held-out capability fingerprint vs. baseline", "Benchmark speed/memory"]

    # 1 Transformer layers
    st, why, lim = cap("layers")
    layer_bytes = sum(l.bytes for l in r.layers)
    ops.append(Opportunity(
        "layers", "Transformer layers", "Layer pruning",
        "Remove low-influence decoder blocks (block-influence ranking) and re-index the stack.",
        st, why, sum(len(l.tensors) for l in r.layers), layer_bytes, int(layer_bytes * 0.25),
        ["All capabilities (residual stream depth)", "Long-context and multi-step reasoning especially"],
        required_validation=std_val + ["Per-category regression check (reasoning, code, long-context)"],
        risks=lim, details={"num_layers": r.num_layers, "pattern": r.layer_pattern,
                            "group_size": adapter.layer_group_size(r)}))

    # 2 MoE
    st, why, lim = cap("experts")
    eb = sum(l.expert_bytes for l in r.moe_layers)
    max_rm = max(r.num_experts - max(2 * (r.experts_per_token or 1), 1), 0) if r.num_experts else 0
    ops.append(Opportunity(
        "experts", "MoE", "Expert pruning",
        "Remove routed experts with the lowest REAP-style (router-weighted output) contribution per layer.",
        st, why, sum(len(l.expert_tensors) + len(l.router_tensors) for l in r.moe_layers), eb,
        int(eb * max_rm / r.num_experts) if r.num_experts else 0,
        ["Specialised domains (code, maths, languages, modalities) served by rare experts"],
        required_validation=std_val + ["Workload-weighted calibration", "Per-category holdout"],
        risks=lim, details={"num_experts": r.num_experts, "experts_per_token": r.experts_per_token,
                            "moe_layers": len(r.moe_layers),
                            "shared_expert": any(l.has_shared_expert for l in r.moe_layers)}))
    if r.moe_layers:
        ops.append(Opportunity(
            "expert_merging", "MoE", "Expert merging / router reduction",
            "Merge similar experts instead of deleting them.", INSPECTION, "Planned (Phase 7).",
            component_bytes=eb))

    # 3 Attention
    st, why, lim = cap("attention_heads")
    attn_b = sum(model_bytes for model_bytes in [
        ckpt.tensors[n].nbytes for l in r.attention_layers for w in l.attn_tensors.values()
        for n in (w, w[:-6] + "scales", w[:-6] + "biases") if n in ckpt.tensors])
    ops.append(Opportunity(
        "attention_heads", "Attention", "Attention KV-group pruning",
        "Remove whole GQA groups (one key/value head with its query heads) uniformly; also shrinks the KV cache.",
        st, why, sum(len(l.attn_tensors) for l in r.attention_layers), attn_b,
        int(attn_b * 0.5) if st in ("supported", "experimental") else 0,
        required_validation=std_val + ["Long-context retrieval check"], risks=lim,
        details={"attention_layers": len(r.attention_layers), "heads": r.num_attention_heads,
                 "kv_heads": r.num_kv_heads, "head_dim": r.head_dim,
                 "linear_attention_layers": sum(1 for l in r.layers if l.attention == "linear")},
        affects=["Long-context retrieval", "Instruction following", "Generation stability"]))

    # 4 MLP
    st, why, lim = cap("mlp_neurons")
    mb, mn = _mlp_bytes(ckpt, r)
    ops.append(Opportunity(
        "mlp_neurons", "MLP", "MLP neuron pruning",
        "Shrink intermediate_size by removing low-activation neuron blocks (group-aligned).",
        st, why, mn, mb, int(mb * 0.3), ["Knowledge stored in MLP features"],
        required_validation=std_val, risks=lim, details={"intermediate_size": r.intermediate_size}))

    # 5 Embeddings / 9 Vocabulary
    emb, head, aux = (r.components.get(k) for k in ("token_embeddings", "lm_head", "auxiliary_embeddings"))
    st, why, lim = cap("vocabulary")
    vb = (emb.bytes if emb else 0) + (head.bytes if head else 0)
    ops.append(Opportunity(
        "vocabulary", "Vocabulary", "Vocabulary reduction (with tokenizer surgery)",
        "Drop tokens unused by your corpus; tokenizer, embeddings, lm_head and ids remapped together.", st, why,
        len(emb.tensors) if emb else 0, vb, int(vb * 0.6) if st in ("supported", "experimental") else 0,
        affects=["Multilingual output", "Rare tokens / code symbols"], risks=lim,
        required_validation=["Tokenizer round-trip", "Held-out fingerprint"],
        details={"vocab_size": r.vocab_size, "tied_embeddings": r.tied_embeddings}))
    if aux:
        ops.append(Opportunity(
            "aux_embeddings", "Embeddings", "Auxiliary / n-gram embedding tables",
            "Large auxiliary embedding tables; candidates for SSD offload or compression.", INSPECTION,
            "Removal changes behaviour unless the architecture treats them as optional.",
            len(aux.tensors), aux.bytes))

    # 6 Normalization, 7 Positional
    norm = sum(l_bytes for l_bytes in [c.bytes for c in r.components.values() if c.category == "normalization"])
    ops.append(Opportunity("normalization", "Normalization", "Normalization layers",
                           "Reported for completeness.", INSPECTION,
                           "Unsafe: tiny savings, large behavioural risk.", component_bytes=norm))
    ops.append(Opportunity("positional", "Positional encoding", "RoPE / positional parameters",
                           "Inspect RoPE theta/scaling and max context.", INSPECTION, "Inspection only.",
                           details={"max_context": r.max_context}))

    # 8 Quantization
    st, why, lim = cap("quantization")
    ops.append(Opportunity(
        "quantization", "Quantization", "Weight quantization (8/6/5/4/3/2-bit, affine)",
        "Re-quantize with MLX affine quantization; always applied after structural pruning.",
        st, why, 0, r.total_bytes,
        int(r.total_bytes * (1 - 4.5 / ((r.quantization or {}).get("bits", 16) + (0.5 if r.quantization else 0))))
        if (r.quantization or {}).get("bits", 16) > 4 else 0, ["Maths, code, long-context and multilingual are most sensitive"],
        required_validation=std_val, risks=lim + ["≤3-bit usually degrades quality noticeably."],
        details={"current": r.quantization}))

    # 10 Auxiliary MTP
    st, why, lim = cap("drop_mtp")
    mtp = r.components.get("mtp")
    ops.append(Opportunity(
        "drop_mtp", "Auxiliary", "Multi-token-prediction heads", "Drop MTP / next-n prediction weights.",
        st, why, len(mtp.tensors) if mtp else 0, mtp.bytes if mtp else 0, mtp.bytes if mtp else 0,
        ["Speculative decoding only — standard generation unaffected"], required_validation=[reload],
        risks=lim))

    # 11 Multimodal
    st, why, lim = cap("drop_multimodal")
    mm = [c for c in r.components.values() if c.category == "multimodal"]
    mmb = sum(c.bytes for c in mm)
    ops.append(Opportunity(
        "drop_multimodal", "Multimodal", "Vision / audio towers and projectors",
        "Strip modality encoders to produce a text-only checkpoint.", st, why,
        sum(len(c.tensors) for c in mm), mmb, mmb, ["Image / audio input"],
        required_validation=[reload, "Text holdout fingerprint"], risks=lim,
        details={"components": [c.name for c in mm]}))

    # Recovery
    st, why, lim = cap("healing")
    ops.append(Opportunity(
        "healing", "Recovery", "LoRA healing after pruning",
        "Short LoRA fine-tune on calibration data to recover quality lost by structural pruning.", st, why,
        affects=["All capabilities (aims to recover them)"], required_validation=std_val, risks=lim))

    # 12 Storage
    ops.append(Opportunity(
        "storage", "Storage", "Shard layout & serialization",
        "Output is re-indexed; tensors copied byte-exact (no re-encoding).", "supported",
        "Always applied.", len(ckpt.tensors), r.total_bytes, 0, details={"files": r.num_files}))

    for o in ops:
        if o.status == NOT_APPLICABLE:
            o.max_savings_bytes = 0
    return ops
