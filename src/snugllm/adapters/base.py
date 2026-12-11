"""Adapter contract (ADR-003, R-20).

An adapter declares which operations it can perform for which model families,
how config.json must be rewritten, and which constraints block an operation.
`supported` is granted only for families in `validated` (end-to-end tested).
"""
from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass, field
from importlib.machinery import PathFinder
from pathlib import Path

SUPPORTED = "supported"
EXPERIMENTAL = "experimental"
INSPECTION = "inspection-only"
UNSUPPORTED = "unsupported"
NOT_APPLICABLE = "not-applicable"

EXECUTABLE = (SUPPORTED, EXPERIMENTAL)

STRUCTURAL_OPS = ("drop_mtp", "drop_multimodal", "vocabulary", "layers", "attention_heads", "experts",
                  "mlp_neurons")
ALL_OPS = STRUCTURAL_OPS + ("healing", "quantization")

EXPERT_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
TOPK_KEYS = ("num_experts_per_tok", "num_experts_per_token", "moe_top_k")
LAYER_KEYS = ("num_hidden_layers", "n_layer", "num_layers", "n_layers")
INTERVAL_KEYS = ("full_attention_interval", "sliding_window_pattern")


@dataclass
class OpCapability:
    status: str
    reason: str = ""
    limitations: list[str] = field(default_factory=list)

    @property
    def executable(self) -> bool:
        return self.status in EXECUTABLE

    def to_dict(self) -> dict:
        return asdict(self)


def runtime_model_available(package_name: str, model_type: str) -> bool:
    """Check the model module without initializing its parent runtime or GPU."""
    if not model_type.isidentifier():
        return False
    try:
        package = importlib.util.find_spec(package_name)
    except (ImportError, ValueError):
        return False
    if package is None or package.submodule_search_locations is None:
        return False
    model_paths = [str(Path(path) / "models") for path in package.submodule_search_locations]
    return PathFinder.find_spec(model_type, model_paths) is not None


def mlx_lm_supports(model_type: str) -> bool:
    return runtime_model_available("mlx_lm", model_type)


def _cfg_sections(config: dict) -> list[dict]:
    secs = [config]
    if isinstance(config.get("text_config"), dict):
        secs.append(config["text_config"])
    return secs


def _get(config: dict, *keys):
    for sec in reversed(_cfg_sections(config)):
        for k in keys:
            if sec.get(k) is not None:
                return sec[k]
    return None


class Adapter:
    name = "base"
    families: frozenset[str] = frozenset()
    validated: frozenset[str] = frozenset()
    separate_weight_files: frozenset[str] = frozenset()

    def __init__(self, model_type: str, config: dict):
        self.model_type = model_type
        self.config = config

    # ---------------------------------------------------------------- status
    @property
    def is_validated(self) -> bool:
        return self.model_type in self.validated and not self.is_multimodal_wrapper

    @property
    def is_multimodal_wrapper(self) -> bool:
        return any(k in self.config for k in ("vision_config", "audio_config"))

    def _level(self) -> str:
        return SUPPORTED if self.is_validated else EXPERIMENTAL

    def capability(self, op: str, report) -> OpCapability:
        fn = getattr(self, f"cap_{op}", None)
        if fn is None:
            return OpCapability(INSPECTION, "Analysis only in this version.")
        return fn(report)

    def cap_quantization(self, report) -> OpCapability:
        if not mlx_lm_supports(self.model_type):
            return OpCapability(UNSUPPORTED, f"mlx-lm has no implementation for model_type '{self.model_type}' "
                                             "(or mlx-lm is not installed).")
        q = report.quantization
        lim = []
        if q and q.get("mode", "affine") != "affine":
            lim.append(f"Source uses '{q.get('mode')}' quantization; re-quantization dequantizes first.")
        return OpCapability(SUPPORTED, "MLX affine quantization via mlx-lm.", lim)

    def cap_drop_mtp(self, report) -> OpCapability:
        if "mtp" not in report.components:
            return OpCapability(NOT_APPLICABLE, "No MTP / next-n tensors found.")
        return OpCapability(SUPPORTED, "MTP tensors are only used for speculative decoding; mlx-lm ignores them.",
                            ["Disables built-in speculative decoding."])

    def cap_drop_multimodal(self, report) -> OpCapability:
        if not any(c.category == "multimodal" for c in report.components.values()):
            return OpCapability(NOT_APPLICABLE, "No vision/audio components found.")
        return OpCapability(EXPERIMENTAL, "Removes modality encoders/projectors.",
                            ["Image/audio input is lost.", "Loader may require a text-only model_type."])

    def cap_layers(self, report) -> OpCapability:
        return OpCapability(INSPECTION, "Layer surgery not implemented for this architecture.")

    def cap_vocabulary(self, report) -> OpCapability:
        from ..execution.vocab import supported
        ok, why = supported(report.model_path)
        if not ok:
            return OpCapability(INSPECTION, why)
        return OpCapability(EXPERIMENTAL, "Trims tokens unused by your corpus (byte-level BPE): tokenizer, embeddings, "
                                          "lm_head and every token id are remapped together and recorded.",
                            ["Opt-in only; requires a representative corpus file.",
                             "Rare words/languages absent from the corpus get longer token sequences."])

    def cap_healing(self, report) -> OpCapability:
        if not mlx_lm_supports(self.model_type):
            return OpCapability(UNSUPPORTED, "mlx-lm has no implementation for this model_type.")
        return OpCapability(EXPERIMENTAL, "Short LoRA fine-tune on calibration data after pruning, fused into weights.",
                            ["Uses calibration data only — never held-out evaluation data (NN-05)."])

    def cap_attention_heads(self, report) -> OpCapability:
        return OpCapability(INSPECTION, "Attention surgery not implemented for this architecture.")

    def cap_experts(self, report) -> OpCapability:
        return OpCapability(NOT_APPLICABLE, "No routed experts.")

    def cap_mlp_neurons(self, report) -> OpCapability:
        return OpCapability(INSPECTION, "MLP surgery not implemented for this architecture.")

    # ------------------------------------------------------ shared structure
    def layer_group_size(self, report) -> int:
        """Layers must be removed in whole groups of this size to keep attention patterns."""
        g = _get(self.config, *INTERVAL_KEYS)
        if isinstance(g, int) and g > 1:
            return g
        return 1

    def protected_layers(self, report) -> set[int]:
        """Layers that may never be removed."""
        n = report.num_layers
        return {0, n - 1} if n > 1 else {0}

    def limitations(self, report) -> list[str]:
        lim = []
        if not self.is_validated:
            lim.append(f"'{self.model_type}' is not in the validated family list: executable operations are "
                       "experimental and must pass experiment validation.")
        if self.is_multimodal_wrapper:
            lim.append("Multimodal wrapper: text-only calibration may remove capacity needed for other modalities.")
        return lim

    # -------------------------------------------------------- config rewrite
    def rewrite_config(self, config: dict, *, kept_layers: list[int] | None, old_num_layers: int,
                       experts_kept: int | None, new_intermediate: int | None, dropped_mtp: bool,
                       kv_heads_kept: int | None = None, head_dim: int | None = None) -> dict:
        import copy
        cfg = copy.deepcopy(config)
        for sec in _cfg_sections(cfg):
            if kept_layers is not None:
                remap = {old: new for new, old in enumerate(kept_layers)}
                for k in LAYER_KEYS:
                    if k in sec:
                        sec[k] = len(kept_layers)
                lt = sec.get("layer_types")
                if isinstance(lt, list) and len(lt) == old_num_layers:
                    sec["layer_types"] = [lt[i] for i in kept_layers]
                mol = sec.get("mlp_only_layers")
                if isinstance(mol, list):
                    sec["mlp_only_layers"] = sorted(remap[i] for i in mol if i in remap)
                if isinstance(sec.get("max_window_layers"), int):
                    sec["max_window_layers"] = sum(1 for i in kept_layers if i < sec["max_window_layers"])
                if isinstance(sec.get("first_k_dense_replace"), int):
                    sec["first_k_dense_replace"] = sum(1 for i in kept_layers if i < sec["first_k_dense_replace"])
            if experts_kept is not None:
                for k in EXPERT_KEYS:
                    if k in sec and sec[k]:
                        sec[k] = experts_kept
                for k in TOPK_KEYS:
                    if k in sec and sec[k]:
                        sec[k] = min(sec[k], experts_kept)
            if new_intermediate is not None and "intermediate_size" in sec:
                sec["intermediate_size"] = new_intermediate
            if kv_heads_kept is not None and "num_attention_heads" in sec:
                n_rep = sec["num_attention_heads"] // (sec.get("num_key_value_heads") or sec["num_attention_heads"])
                sec["num_attention_heads"] = kv_heads_kept * n_rep
                sec["num_key_value_heads"] = kv_heads_kept
                sec["head_dim"] = head_dim
            if dropped_mtp:
                for k in ("num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers"):
                    if k in sec:
                        sec[k] = 0
        return cfg
