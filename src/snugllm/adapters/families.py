"""Concrete adapters for model families."""
from __future__ import annotations

from .base import (EXPERIMENTAL, INSPECTION, NOT_APPLICABLE, UNSUPPORTED, Adapter, OpCapability, _get,
                   mlx_lm_supports)

DENSE_FAMILIES = frozenset({
    "llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "gemma3_text", "phi3", "granite", "olmo",
    "olmo2", "olmo3", "internlm3", "cohere", "exaone", "glm4", "helium", "ministral3", "nemotron",
    "smollm3", "starcoder2", "hunyuan_v1_dense", "seed_oss", "apertus",
})
MOE_FAMILIES = frozenset({
    "qwen3_moe", "qwen2_moe", "mixtral", "olmoe", "deepseek_v2", "deepseek_v3", "deepseek_v32", "glm4_moe",
    "gpt_oss", "granitemoe", "ernie4_5_moe", "phimoe", "dots1", "bailing_moe", "hunyuan", "minimax",
    "llama4_text", "kimi_k2", "afmoe", "exaone_moe", "lfm2_moe", "longcat_flash",
})
HYBRID_FAMILIES = frozenset({
    "qwen3_next", "qwen3_5", "qwen3_5_moe", "nemotron_h", "falcon_h1", "jamba", "granitemoehybrid", "lfm2",
    "kimi_linear", "olmo_hybrid", "bailing_hybrid", "longcat_flash_ngram",
})


class _StructuralMixin:
    """Layer + MLP surgery for stacks with standard `<prefix>.layers.N.` naming."""

    def cap_layers(self, report) -> OpCapability:
        if not report.layer_prefix or report.num_layers < 4:
            return OpCapability(INSPECTION, "No re-indexable decoder stack found.")
        step = _get(self.config, "decoder_sparse_step")
        if isinstance(step, int) and step > 1:
            return OpCapability(UNSUPPORTED, f"decoder_sparse_step={step}: removing layers would change which "
                                             "layers are MoE.")
        lim = ["Removing >25% of layers usually needs healing (fine-tuning) to recover quality."]
        g = self.layer_group_size(report)
        if g > 1:
            lim.append(f"Patterned stack: layers are removed in whole groups of {g}.")
        return OpCapability(self._level(), "Removes decoder blocks, re-indexes tensors and rewrites config.", lim)

    def cap_mlp_neurons(self, report) -> OpCapability:
        dense = [l for l in report.layers if l.mlp == "dense" and len(l.mlp_tensors) == 3]
        if not dense:
            return OpCapability(NOT_APPLICABLE, "No dense gated MLP (gate/up/down) found.")
        if any(l.mlp == "moe" for l in report.layers):
            return OpCapability(INSPECTION, "Mixed dense/MoE stacks share intermediate_size semantics differently; "
                                            "analysis only.")
        return OpCapability(EXPERIMENTAL, "Removes MLP neuron blocks (group-aligned) uniformly per layer.",
                            ["intermediate_size must stay uniform across layers.",
                             "Activation-aware (calibration) ranking strongly recommended."])


def _accepts_head_dim(config: dict) -> bool:
    try:
        import dataclasses

        from mlx_lm.utils import _get_classes
        _, args_cls = _get_classes(config.get("text_config") if "vision_config" in config else config)
        return "head_dim" in {f.name for f in dataclasses.fields(args_cls)}
    except Exception:
        return False


def _attention_capability(self, report) -> OpCapability:
    attn = report.attention_layers
    if not attn:
        return OpCapability(NOT_APPLICABLE, "No softmax attention layers.")
    if any(len(l.attn_tensors) != 4 for l in attn):
        return OpCapability(INSPECTION, "Fused or non-standard q/k/v/o projections; analysis only.")
    kv = report.num_kv_heads or 0
    if kv < 2:
        return OpCapability(UNSUPPORTED, "Only one key/value head: no GQA group can be removed.")
    if not _accepts_head_dim(self.config):
        return OpCapability(UNSUPPORTED, f"mlx-lm '{self.model_type}' derives head_dim from hidden_size / heads, so "
                                         "removing heads would change head_dim and break loading.")
    hd = report.head_dim or 0
    q = report.quantization
    if q and hd % int(q.get("group_size", 64)):
        return OpCapability(UNSUPPORTED, f"head_dim {hd} is not a multiple of the quantization group size "
                                         f"{q.get('group_size')}: o_proj columns cannot be removed without re-quantizing.")
    return OpCapability(self._level(), "Removes whole GQA groups (a key/value head with its query heads) uniformly in "
                                       "every attention layer; rewrites num_attention_heads / num_key_value_heads.",
                        ["Long-context retrieval and instruction following are most sensitive.",
                         "Calibration-ranked selection strongly recommended."])


_StructuralMixin.cap_attention_heads = _attention_capability


class DenseAdapter(_StructuralMixin, Adapter):
    name = "dense-transformer"
    families = DENSE_FAMILIES
    # End-to-end tested (tests/test_families.py): surgery + reload in mlx-lm, float and 4-bit.
    validated = frozenset({"llama", "mistral", "qwen2", "qwen3", "gemma2", "gemma3_text", "olmo2", "phi3"})


class MoEAdapter(_StructuralMixin, Adapter):
    name = "mixture-of-experts"
    families = MOE_FAMILIES
    validated = frozenset({"qwen3_moe", "qwen2_moe", "mixtral", "olmoe", "phimoe"})

    def cap_experts(self, report) -> OpCapability:
        if not report.moe_layers or not report.num_experts:
            return OpCapability(NOT_APPLICABLE, "No routed experts found.")
        n_group = _get(self.config, "n_group")
        if isinstance(n_group, int) and n_group > 1:
            return OpCapability(UNSUPPORTED, f"Group-limited routing (n_group={n_group}) requires experts to stay "
                                             "evenly divisible across groups.")
        missing = [l.index for l in report.moe_layers if not l.router_tensors]
        if missing:
            return OpCapability(UNSUPPORTED, f"Router tensors not identified for layers {missing[:5]}.")
        return OpCapability(self._level(), "Removes routed experts per layer (REAP-style ranking); slices router rows "
                                           "and updates num_experts.",
                            ["Keep at least 2x experts-per-token.",
                             "Text-only calibration can remove experts needed for code/maths/languages/modalities."])


class HybridAdapter(MoEAdapter):
    name = "hybrid (linear + full attention)"
    families = HYBRID_FAMILIES
    validated = frozenset()

    def limitations(self, report):
        return super().limitations(report) + [
            "Hybrid recurrent/linear-attention stack: layer removal must preserve the layer-type pattern."]

    def cap_attention_heads(self, report):
        return OpCapability(INSPECTION, "Hybrid stacks share head settings between attention types; analysis only.")


class GenericAdapter(Adapter):
    """Unknown architectures: inspection only (R-20). Never falls back to generic destructive pruning."""
    name = "generic (inspection-only)"

    def cap_drop_mtp(self, report):
        return OpCapability(INSPECTION, "Unknown architecture: component removal not allowed.")

    def cap_drop_multimodal(self, report):
        return OpCapability(INSPECTION, "Unknown architecture: component removal not allowed.")

    def cap_vocabulary(self, report):
        return OpCapability(INSPECTION, "Unknown architecture: vocabulary surgery not allowed.")

    def cap_healing(self, report):
        return OpCapability(INSPECTION, "Unknown architecture: healing not allowed.")

    def cap_quantization(self, report):
        if mlx_lm_supports(self.model_type):
            return super().cap_quantization(report)
        return OpCapability(UNSUPPORTED, "No mlx-lm implementation for this model_type.")

    def limitations(self, report):
        return [f"Unknown model_type '{self.model_type}': structural operations are inspection-only."]


class OllamaInspectionAdapter(Adapter):
    name = "Ollama MLX (inspection-only)"
    reason = "Ollama blobs are available for inspection. Use a standalone supported checkpoint to run transformations."

    def capability(self, op, report):
        return OpCapability(INSPECTION, self.reason)

    def limitations(self, report):
        return [self.reason]
