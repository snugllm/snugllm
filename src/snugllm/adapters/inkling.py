"""Adapter for the native MLX layout of Inkling 2 Mini."""
from __future__ import annotations

from .base import EXPERIMENTAL, INSPECTION, UNSUPPORTED, Adapter, OpCapability, _get, runtime_model_available

INKLING2_TYPES = frozenset({"inkling2_loop", "inkling2_loop_text"})
INKLING2_DECODER = "language_model.model.layers"


def vlm_model_available(module: str) -> bool:
    return runtime_model_available("mlx_vlm", module)


def inkling_vlm_available() -> bool:
    return vlm_model_available("inkling2")


def is_inkling2(config: dict) -> bool:
    text = config.get("text_config")
    return config.get("model_type") in INKLING2_TYPES or (
        isinstance(text, dict) and text.get("model_type") in INKLING2_TYPES
    )


class Inkling2Adapter(Adapter):
    name = "Inkling 2 looped MoE"
    families = INKLING2_TYPES
    separate_weight_files = frozenset({"mtp.safetensors"})

    def runtime_available(self) -> bool:
        return inkling_vlm_available()

    def cap_experts(self, report) -> OpCapability:
        quantization = report.quantization or {}
        raw = report.layer_prefix == "model.llm.layers"
        if not raw and (report.layer_prefix != INKLING2_DECODER or quantization.get("mode") != "nvfp4"):
            return OpCapability(INSPECTION, "Expert pruning requires the native MLX NVFP4/MXFP8 checkpoint layout.")
        if (not _get(self.config, "vision_config") or not _get(self.config, "text_config")
                or report.num_layers != _get(self.config, "num_hidden_layers")
                or not 0 < report.experts_per_token < report.num_experts
                or [layer.index for layer in report.moe_layers] != list(range(report.num_layers))):
            return OpCapability(INSPECTION, "The complete Inkling 2 Mini text and vision checkpoint is required.")
        for layer in report.moe_layers:
            base = f"{report.layer_prefix}.{layer.index}.mlp."
            if raw:
                router = {base + "gate.weight", base + "gate.bias"}
                expert_tensors = {name for name in layer.tensors if name.startswith(base + "experts.")}
                required = {base + "experts." + projection + suffix for projection in ("w13_weight", "w2_weight")
                            for suffix in ("", "_scale")}
                if (router != set(layer.router_tensors) or not required <= expert_tensors
                        or expert_tensors != set(layer.expert_tensors)):
                    return OpCapability(INSPECTION, f"Layer {layer.index} has unrecognized raw expert or router axes.")
                continue
            router = {base + "gate_weight", base + "e_score_correction_bias"}
            expert_tensors = {name for name in layer.tensors if name.startswith(base + "switch_mlp.")}
            if router != set(layer.router_tensors) or expert_tensors != set(layer.expert_tensors):
                return OpCapability(INSPECTION, f"Layer {layer.index} has unrecognized expert or router axes.")
            for projection in ("gate_proj", "up_proj", "down_proj"):
                module = base + f"switch_mlp.{projection}"
                settings = quantization.get(module, quantization)
                mode = settings.get("mode") if isinstance(settings, dict) else None
                suffixes = (".weight", ".scales", ".weight_scale_2") if mode == "nvfp4" else (".weight", ".scales")
                if mode not in ("nvfp4", "mxfp8") or not {module + suffix for suffix in suffixes} <= expert_tensors:
                    return OpCapability(INSPECTION, f"Layer {layer.index} is missing native expert weights or scales.")
        if not self.runtime_available():
            return OpCapability(UNSUPPORTED, "Install mlx-vlm with Inkling 2 Mini support in SnugLLM's Python environment.")
        return OpCapability(EXPERIMENTAL, "Slices routed experts, packed scales and router rows on the expert axis.",
                            ["Held-out evaluation currently covers text workloads.",
                             "The loop, vision tower and separate MTP weights are preserved."])

    def cap_layers(self, report) -> OpCapability:
        return OpCapability(INSPECTION, "Loop boundaries, residual blocks and draft-layer references depend on layer indices.")

    def cap_quantization(self, report) -> OpCapability:
        return OpCapability(INSPECTION, "Mixed native NVFP4/MXFP8 re-quantization is unavailable.")

    def _unvalidated_operation(self, report) -> OpCapability:
        return OpCapability(INSPECTION, "Only routed-expert pruning is implemented for this Inkling layout.")

    cap_drop_mtp = cap_drop_multimodal = cap_vocabulary = cap_healing = _unvalidated_operation
