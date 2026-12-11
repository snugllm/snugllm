"""Transformation compatibility / dependency graph (R-12, NN-02, NN-09)."""
from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass, field

from ..adapters.base import EXECUTABLE, Adapter
from ..adapters.registry import uses_vlm
from .plan import QUANT_RECIPES, VALID_BITS, VALID_GROUP_SIZES, Plan

# Execution order: component drops → layers → experts → MLP → quantization (always last).
# Execution order: component drops → vocabulary → layers → attention → experts → MLP → healing → quantization.
ORDER = ["drop_mtp", "drop_multimodal", "vocabulary", "layers", "attention_heads", "experts", "mlp_neurons",
         "healing", "quantization"]
LOSSY = {"vocabulary", "layers", "attention_heads", "experts", "mlp_neurons", "healing", "quantization"}
REQUIRES = {"quantization": ["mlx", "mlx_lm"], "healing": ["mlx", "mlx_lm"], "vocabulary": ["tokenizers"]}
EDGES = [
    ("drop_mtp", "layers", "order"), ("drop_multimodal", "layers", "order"), ("vocabulary", "layers", "order"),
    ("layers", "attention_heads", "order"), ("attention_heads", "experts", "order"),
    ("experts", "mlp_neurons", "order"), ("mlp_neurons", "healing", "order"), ("healing", "quantization", "order"),
    ("layers", "healing", "recovers"), ("experts", "healing", "recovers"), ("attention_heads", "healing", "recovers"),
    ("experts", "quantization", "interaction"), ("attention_heads", "quantization", "interaction"),
    ("layers", "quantization", "interaction"), ("mlp_neurons", "quantization", "interaction"),
    ("layers", "experts", "interaction"),
]


@dataclass
class CompatResult:
    ok: bool
    order: list[str]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    requires_joint_validation: bool = False
    statuses: dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def validate(plan: Plan, report, adapter: Adapter, importance=None) -> CompatResult:
    ops = plan.operations()
    order = [o for o in ORDER if o in ops]
    errors, warnings, statuses = [], [], {}
    for op in ops:
        cap = adapter.capability(op, report)
        statuses[op] = cap.to_dict()
        if not cap.executable:
            errors.append(f"{op}: {cap.status} — {cap.reason}")
        for req in REQUIRES.get(op, []):
            if not _has_module(req):
                errors.append(f"{op} requires '{req}' (pip install 'snugllm[mlx]').")

    if plan.quant_bits and plan.quant_bits not in VALID_BITS:
        errors.append(f"quantization: unsupported bits {plan.quant_bits}; choose from {VALID_BITS}.")
    if plan.quant_recipe and plan.quant_recipe not in QUANT_RECIPES:
        errors.append(f"quantization: unknown recipe {plan.quant_recipe}; choose from {sorted(QUANT_RECIPES)}.")
    if plan.quant_recipe and not any("down" in n for l in report.layers for n in l.mlp_tensors.values()) \
            and not any(any("down" in n for n in l.expert_tensors) for l in report.layers):
        errors.append("quantization: mixed recipes need down_proj modules.")
    if plan.quant_bits and plan.quant_group_size not in VALID_GROUP_SIZES:
        errors.append(f"quantization: group size must be one of {VALID_GROUP_SIZES}.")
    if plan.remove_layers:
        n = report.num_layers
        bad = [i for i in plan.remove_layers if i < 0 or i >= n]
        if bad:
            errors.append(f"layers: indices out of range {bad}.")
        protected = adapter.protected_layers(report) & set(plan.remove_layers)
        if protected:
            errors.append(f"layers: {sorted(protected)} are protected (first/last layer).")
        g = adapter.layer_group_size(report)
        if g > 1:
            groups = {i // g for i in plan.remove_layers}
            if any(sum(1 for i in plan.remove_layers if i // g == k) != g for k in groups):
                errors.append(f"layers: patterned stack — remove complete groups of {g} "
                              f"(e.g. {list(range(g, 2 * g))}).")
        if len(plan.remove_layers) >= n - 1:
            errors.append("layers: cannot remove (almost) every layer.")
    if not 0 <= plan.expert_prune_ratio < 1:
        errors.append("experts: ratio must be in [0, 1).")
    if not 0 <= plan.attn_group_prune_ratio < 1:
        errors.append("attention_heads: ratio must be in [0, 1).")
    if plan.merge_experts and not plan.expert_prune_ratio:
        errors.append("experts: merging requires an expert reduction ratio.")
    if plan.merge_experts and uses_vlm(adapter.config):
        errors.append("experts: this architecture supports pruning only; expert merging is unavailable.")
    if plan.merge_experts and report.quantization and int(report.quantization.get("bits", 4)) not in (2, 4, 8):
        errors.append("experts: merging quantized experts supports 2/4/8-bit sources only.")
    if plan.merge_experts and report.quantization and report.quantization.get("mode", "affine") != "affine":
        errors.append("experts: merging requires affine quantization; packed floating-point weights can only be sliced.")
    if plan.heal_steps and not 0 < plan.heal_steps <= 5000:
        errors.append("healing: steps must be in 1..5000.")
    if plan.vocab_corpus:
        from pathlib import Path
        if not Path(plan.vocab_corpus).expanduser().is_file():
            errors.append(f"vocabulary: corpus file not found: {plan.vocab_corpus}")
    if not 0 <= plan.mlp_prune_ratio < 0.95:
        errors.append("mlp_neurons: ratio must be in [0, 0.95).")
    if plan.expert_prune_ratio and "multimodal" in report.kind:
        mods = set(((importance.profile if importance is not None else {}) or {}).get("modalities", []))
        if not (mods - {"text"}) and not plan.allow_text_only_multimodal:
            errors.append("experts: image calibration is missing. Run image calibration or enable "
                          "'Allow experimental expert pruning without image calibration' (R-13).")
    lossy = [o for o in ops if o in LOSSY]
    joint = len(lossy) >= 2
    if joint:
        warnings.append(f"Combined lossy operations {lossy}: individually-good results do not guarantee a good "
                        "combination — a joint experiment is required before production export (NN-09).")
    return CompatResult(not errors, order, errors, warnings, joint, statuses)


def graph() -> dict:
    return {"nodes": ORDER, "edges": [{"from": a, "to": b, "kind": k} for a, b, k in EDGES],
            "lossy": sorted(LOSSY), "requires": REQUIRES}
