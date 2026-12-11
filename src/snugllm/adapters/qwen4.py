"""Routed-expert pruning for Qwen4 MoE checkpoints."""
from .base import EXPERIMENTAL, INSPECTION, UNSUPPORTED, Adapter, OpCapability, _get
from .inkling import vlm_model_available

QWEN4_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text"})


class Qwen4MoEAdapter(Adapter):
    name = "Qwen4 MoE"
    families = QWEN4_TYPES
    separate_weight_files = frozenset({"mtp.safetensors"})

    def runtime_available(self) -> bool:
        return vlm_model_available(self.model_type)

    def cap_experts(self, report):
        n = _get(self.config, "num_hidden_layers")
        if (not isinstance(n, int) or n < 1 or not 0 < report.experts_per_token < report.num_experts
                or [layer.index for layer in report.moe_layers] != list(range(n))):
            return OpCapability(INSPECTION, "A complete Qwen4 MoE decoder is required.")
        for layer in report.moe_layers:
            base = f"{report.layer_prefix}.{layer.index}.mlp."
            expected = {name for name in layer.tensors if name.startswith((base + "experts.", base + "switch_mlp."))}
            if not expected or expected != set(layer.expert_tensors) or base + "gate.weight" not in layer.router_tensors:
                return OpCapability(INSPECTION, f"Layer {layer.index} uses an unrecognized expert or router layout.")
            modules = {name.removeprefix(base).split(".", 1)[1].removesuffix(".weight") for name in expected
                       if name.endswith((".weight", ".gate_up_proj", ".down_proj"))}
            if modules not in ({"gate_up_proj", "down_proj"}, {"gate_proj", "up_proj", "down_proj"}):
                return OpCapability(INSPECTION, f"Layer {layer.index} lacks a complete set of expert projections.")
        if not self.runtime_available():
            return OpCapability(UNSUPPORTED, "Install mlx-vlm with Qwen4 MoE support in SnugLLM's Python environment.")
        return OpCapability(EXPERIMENTAL, "Prunes routed experts and router rows while retaining the Qwen4 stack, "
                            "n-gram embeddings, vision weights and draft tensors.")

    def _unvalidated_operation(self, report):
        return OpCapability(INSPECTION, "Only routed-expert pruning is implemented for Qwen4 MoE.")

    cap_drop_mtp = cap_drop_multimodal = cap_vocabulary = cap_healing = cap_quantization = _unvalidated_operation
