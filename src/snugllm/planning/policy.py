"""Optimization policy: explicit user constraints (FR-09, §14). Verdicts require measurements (NN-04)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite

GiB = 2**30
WORKLOADS = {
    "general": {"general": 0.4, "reasoning": 0.2, "code": 0.1, "math": 0.1, "multilingual": 0.1, "long_context": 0.1},
    "coding": {"code": 0.6, "reasoning": 0.2, "general": 0.1, "math": 0.1},
    "reasoning": {"math": 0.35, "reasoning": 0.35, "general": 0.15, "code": 0.15},
    "multilingual": {"multilingual": 0.6, "general": 0.3, "reasoning": 0.1},
    "long_context": {"long_context": 0.6, "general": 0.2, "reasoning": 0.2},
}


@dataclass
class OptimizationPolicy:
    workload: str = "general"
    max_ppl_increase_pct: float | None = 15.0      # weighted held-out perplexity increase
    max_category_ppl_increase_pct: float | None = 35.0  # worst single relevant category
    max_kl: float | None = 0.35                    # weighted mean token KL vs baseline
    min_top1_agreement: float | None = 0.70
    min_probe_pass_ratio: float | None = 0.8       # candidate pass rate / baseline pass rate
    max_checkpoint_gb: float | None = None
    max_runtime_memory_gb: float | None = None
    min_decode_tps: float | None = None
    max_experiment_minutes: float | None = 60.0
    max_storage_gb: float | None = None
    max_risk_class: str = "High"                   # theoretical pre-filter for the optimizer
    require_approval: bool = True                  # NN-15: cannot be disabled for production
    holdout_dir: str | None = None
    holdout_max_tokens: int = 512
    min_holdout_texts: int = 5                     # per workload category
    min_holdout_probes: int = 3

    def __post_init__(self):
        for name, minimum in (("holdout_max_tokens", 2), ("min_holdout_texts", 1), ("min_holdout_probes", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}.")

    @classmethod
    def from_dict(cls, d: dict | None) -> "OptimizationPolicy":
        d = d or {}
        keys = cls.__dataclass_fields__.keys()
        p = cls(**{k: v for k, v in d.items() if k in keys})
        p.require_approval = True
        if p.workload not in WORKLOADS:
            p.workload = "general"
        return p

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def weights(self) -> dict[str, float]:
        return WORKLOADS[self.workload]


RISK_ORDER = ["None", "Low", "Moderate", "High", "Severe"]


def risk_allowed(risk_class: str, max_class: str) -> bool:
    return RISK_ORDER.index(risk_class) <= RISK_ORDER.index(max_class)


def verdict(policy: OptimizationPolicy, comparison: dict | None, benchmark: dict | None = None,
            checkpoint_bytes: int | None = None) -> dict:
    """Return pass / fail / unknown. Without measured comparison the verdict is never 'pass'."""
    violations, missing, checks = [], [], []

    def check(name, value, limit, ok):
        if limit is None:
            return
        if value is None or not isfinite(value):
            missing.append(name)
            return
        passed = ok(value, limit)
        checks.append({"constraint": name, "value": value, "limit": limit, "passed": passed})
        if not passed:
            violations.append(f"{name}: {value} vs limit {limit}")

    w = (comparison or {}).get("weighted", {})
    if not any(value is not None and isfinite(value) for value in w.values()):
        missing.append("measured holdout comparison")
    check("weighted_ppl_increase_pct", w.get("ppl_delta_pct"), policy.max_ppl_increase_pct, lambda v, l: v <= l)
    check("worst_category_ppl_increase_pct", w.get("worst_ppl_delta_pct"), policy.max_category_ppl_increase_pct,
          lambda v, l: v <= l)
    check("weighted_kl", w.get("kl"), policy.max_kl, lambda v, l: v <= l)
    check("top1_agreement", w.get("top1_agreement"), policy.min_top1_agreement, lambda v, l: v >= l)
    check("probe_pass_ratio", w.get("probe_pass_ratio"), policy.min_probe_pass_ratio, lambda v, l: v >= l)
    kinds = (comparison or {}).get("probe_kinds", {})
    for kind, required in (comparison or {}).get("required_probe_kinds", {}).items():
        measured = kinds.get(kind, {})
        if measured.get("paired", 0) < required:
            missing.append(f"{kind} probes: {measured.get('paired', 0)}/{required} paired")
        failed = measured.get("candidate_tested", 0) - measured.get("candidate_passed", 0)
        if failed:
            violations.append(f"{kind} probes: {failed} candidate fixtures failed ({measured.get('regressions', 0)} regressions)")
    if policy.max_checkpoint_gb is not None:
        check("checkpoint_gb", round(checkpoint_bytes / GiB, 3) if checkpoint_bytes else None,
              policy.max_checkpoint_gb, lambda v, l: v <= l)
    b = benchmark or {}
    if policy.max_runtime_memory_gb is not None:
        pm = b.get("peak_memory_bytes")
        if (b.get("method") or {}).get("version", 0) >= 2 and b.get("generation_tps") is None:
            pm = None
        check("peak_memory_gb", round(pm / GiB, 3) if pm else None, policy.max_runtime_memory_gb, lambda v, l: v <= l)
    check("decode_tps", b.get("generation_tps"), policy.min_decode_tps, lambda v, l: v >= l)

    coverage = (comparison or {}).get("coverage", {})
    requirements = {
        "texts": (policy.min_holdout_texts, (policy.max_ppl_increase_pct, policy.max_category_ppl_increase_pct)),
        "compared_texts": (policy.min_holdout_texts, (policy.max_kl, policy.min_top1_agreement)),
        "probes": (policy.min_holdout_probes, (policy.min_probe_pass_ratio,)),
    }
    for category in policy.weights:
        for metric, (minimum, limits) in requirements.items():
            measured = coverage.get(category, {}).get(metric, 0)
            if any(limit is not None for limit in limits) and measured < minimum:
                missing.append(f"{category}: {measured}/{minimum} {metric.replace('_', ' ')}")

    if violations:
        v = "fail"
    elif missing or not comparison:
        v = "unknown"
    else:
        v = "pass"
    return {"verdict": v, "violations": violations, "missing_measurements": missing, "checks": checks,
            "evidence": "measured" if comparison else "unknown"}
