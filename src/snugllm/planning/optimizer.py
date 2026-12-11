"""Candidate generation + theoretical and measured Pareto frontiers (FR-10, §17)."""
from __future__ import annotations

from itertools import product
from math import inf, isfinite

from ..adapters.base import Adapter
from ..discovery.architecture import ArchitectureReport
from ..discovery.hardware import Hardware
from ..io.checkpoint import Checkpoint
from ..io.integrity import digest
from . import compat
from .estimator import estimate, experts_to_keep, select_layers
from .plan import Plan
from .policy import GiB, OptimizationPolicy, risk_allowed

GOALS = ("max_reduction", "balanced", "quality")


def _candidates(report: ArchitectureReport, adapter: Adapter, importance, context_length: int,
                allow_experimental: bool, allow_text_only_multimodal: bool, allow_drop_mtp: bool):
    caps = {op: adapter.capability(op, report) for op in ("layers", "experts", "mlp_neurons", "quantization",
                                                            "drop_mtp")}

    def usable(op):
        c = caps[op]
        return c.status == "supported" or (allow_experimental and c.status == "experimental")

    src_bits = int(report.quantization["bits"]) if report.quantization else 16
    quant = [None] + ([b for b in (8, 6, 5, 4, 3, 2) if b < src_bits] if usable("quantization") else [])
    experts = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5] if usable("experts") else [0.0]
    n = report.num_layers
    g = adapter.layer_group_size(report)
    layers = [0]
    if usable("layers") and n > 6:
        layers = sorted({0, max(g, round(n * 0.05)), round(n * 0.1), round(n * 0.15), round(n * 0.2)})
    mlp = [0.0, 0.1, 0.2] if usable("mlp_neurons") else [0.0]
    mtp = [False, True] if allow_drop_mtp and usable("drop_mtp") else [False]
    layer_sets = list(dict.fromkeys(tuple(select_layers(report, adapter, count, importance)) for count in layers))
    distinct_experts = {}
    for ratio in experts:
        kept = experts_to_keep(report, ratio) or report.num_experts
        distinct_experts.setdefault(kept, ratio)
    for qb, er, removed, mr, drop_mtp in product(quant, distinct_experts.values(), layer_sets, mlp, mtp):
        plan = Plan(remove_layers=list(removed), expert_prune_ratio=er, mlp_prune_ratio=mr,
                    drop_mtp=drop_mtp, quant_bits=qb, context_length=context_length,
                    allow_text_only_multimodal=allow_text_only_multimodal)
        plan.name = plan.describe()
        yield plan


def optimize(ckpt: Checkpoint, report: ArchitectureReport, adapter: Adapter, hw: Hardware | None,
             policy: OptimizationPolicy, *, goal: str = "balanced", importance=None, context_length: int = 8192,
             allow_experimental: bool = False, top_n: int = 5, allow_text_only_multimodal: bool = False,
             allow_drop_mtp: bool = False, exclude_baseline: bool = False, checkpoint=None) -> dict:
    if goal not in GOALS:
        raise ValueError(f"Unknown optimization goal '{goal}'.")
    limits = (policy.max_runtime_memory_gb * GiB if policy.max_runtime_memory_gb else None,
              hw.usable_bytes if hw else None)
    budget = min((limit for limit in limits if limit), default=None)
    size_cap = policy.max_checkpoint_gb * GiB if policy.max_checkpoint_gb else None
    storage_cap = policy.max_storage_gb * GiB if policy.max_storage_gb else None
    evaluated = []
    rejected = {"compatibility": 0, "budget": 0, "risk": 0}
    for plan in _candidates(report, adapter, importance, context_length, allow_experimental,
                            allow_text_only_multimodal, allow_drop_mtp):
        if checkpoint:
            checkpoint()
        if exclude_baseline and plan.is_noop:
            continue
        cr = compat.validate(plan, report, adapter, importance)
        if not cr.ok:
            rejected["compatibility"] += 1
            continue
        est = estimate(ckpt, report, plan, adapter, hw, importance)
        if est.errors:
            rejected["compatibility"] += 1
            continue
        evaluated.append((plan, est, cr))

    viable = []
    for p, e, c in evaluated:
        if budget and e.runtime_bytes > budget:
            rejected["budget"] += 1
            continue
        if size_cap and e.final_bytes > size_cap:
            rejected["budget"] += 1
            continue
        if storage_cap and e.memory["temp_disk_bytes"]["value"] > storage_cap:
            rejected["budget"] += 1
            continue
        if not risk_allowed(e.risk_class, policy.max_risk_class):
            rejected["risk"] += 1
            continue
        viable.append((p, e, c))

    front, best = [], inf
    for p, e, c in sorted(viable, key=lambda x: (x[1].final_bytes, x[1].score)):
        if e.score < best - 1e-9:
            front.append((p, e, c))
            best = e.score

    if goal == "max_reduction":
        key = lambda x: (x[1].final_bytes, x[1].score)
    elif goal == "quality":
        key = lambda x: (x[1].score, x[1].final_bytes)
    else:
        mx_size = max((e.final_bytes for _, e, _ in viable), default=1) or 1
        key = lambda x: 0.5 * (x[1].final_bytes / mx_size) * 100 + 0.5 * x[1].score
    ranked = sorted(viable, key=key)[:top_n]

    def pack(p, e, c, why=None):
        d = {"plan": p.to_dict(), "estimate": e.to_dict(), "compat": c.to_dict()}
        if why:
            d["why"] = why
        return d

    recs = []
    for i, (p, e, c) in enumerate(ranked):
        why = (f"{'Best' if i == 0 else 'Alternative'} for goal '{goal}': "
               f"{e.sizes['savings_pct']['value']}% smaller (theoretical), risk {e.risk_class} "
               f"({e.risk_confidence} confidence), runtime ≈{e.runtime_bytes / GiB:.1f} GB. "
               "Must be validated by experiment before export.")
        recs.append(pack(p, e, c, why))
    return {
        "goal": goal, "policy": policy.to_dict(), "budget_bytes": budget, "evaluated": len(evaluated),
        "rejected": rejected,
        "pareto": [pack(p, e, c) for p, e, c in front],
        "recommendations": recs,
        "reason": None if recs else "No compatible candidate satisfies the current optimization settings.",
        "evidence": "theoretical",
    }


def _metric(value, *, maximize: bool = False) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value):
        return -value if maximize else value
    return inf


def _measured_objectives(row: dict) -> tuple:
    m = row["measurements"]
    quality = m["comparison"]["weighted"]
    bench = m.get("benchmark") or {}
    return (_metric(m.get("checkpoint_bytes")), _metric(bench.get("peak_memory_bytes")),
            _metric(bench.get("generation_tps"), maximize=True),
            (_metric(quality.get("probe_pass_ratio"), maximize=True), _metric(quality.get("kl")),
             _metric(quality.get("ppl_delta_pct")), _metric(quality.get("top1_agreement"), maximize=True)))


def _passing_measurements(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r.get("status") == "done" and r.get("verdict") == "pass"
            and not r.get("selection_blocker")
            and ((r.get("measurements") or {}).get("comparison") or {}).get("weighted")]


def rank_measured(rows: list[dict], goal: str) -> list[dict]:
    """Rank passing candidates by measured size, peak memory, speed and held-out quality."""
    passing = _passing_measurements(rows)
    values = [_measured_objectives(row) for row in passing]
    if not values:
        return []
    if goal == "max_reduction":
        keys = [(size, quality, memory, speed) for size, memory, speed, quality in values]
    elif goal == "quality":
        keys = [(quality, size, memory, speed) for size, memory, speed, quality in values]
    else:
        ranks = [{value: i for i, value in enumerate(sorted(set(column)))} for column in zip(*values)]
        keys = [(sum(rank[value] for rank, value in zip(ranks, point)), point[3], point[0]) for point in values]
    return [passing[i] for i in sorted(range(len(keys)), key=keys.__getitem__)]


def measured_frontier(rows: list[dict]) -> list[dict]:
    """Pareto frontier within comparable evaluation groups, using only passing measurements."""
    groups = {}
    for row in _passing_measurements(rows):
        m = row["measurements"]
        holdout = (m.get("holdout") or {}).get("sha256")
        source = ((row.get("manifest") or {}).get("source") or {}).get("file_sha256")
        group = digest({"model": row.get("model_fp"), "workload": row.get("workload"), "source": source,
                        "holdout": holdout, "benchmark": (m.get("benchmark") or {}).get("method")})
        groups.setdefault(group, []).append((row, _measured_objectives(row)))
    return [row for points in groups.values() for row, a in points
            if not any(all(x <= y for x, y in zip(b, a)) and b != a for _, b in points)]
