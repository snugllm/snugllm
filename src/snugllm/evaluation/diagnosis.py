"""Automatic regression diagnosis (FR-14, §7, additional recommendation #2).

Runs each lossy operation alone and cumulatively (in compatibility-graph order),
then attributes the regression to the operation with the largest marginal
damage. Flags interaction when the combined damage exceeds the sum of parts.
"""
from __future__ import annotations

from typing import Callable

from ..core import Model
from ..planning import compat
from ..planning.plan import Plan
from ..planning.policy import OptimizationPolicy
from .._diag_metrics import damage
from ..experiments.runner import run_experiment
from ..experiments.store import Store

Progress = Callable[[float, str], None]


def diagnose(model: Model, plan: Plan, policy: OptimizationPolicy, *, store: Store | None = None,
             parent_id: str | None = None, progress: Progress | None = None) -> dict:
    store = store or Store()
    cr = compat.validate(plan, model.report, model.adapter)
    ops = [o for o in cr.order]
    if len(ops) < 2:
        return {"ops": ops, "note": "Single operation: nothing to attribute.", "singles": {}, "cumulative": []}
    runs = [("single", [o]) for o in ops] + [("cumulative", ops[: i + 1]) for i in range(1, len(ops))]
    singles, cumulative = {}, []
    for k, (kind, sub) in enumerate(runs):
        if progress:
            progress(k / len(runs), f"diagnosis: {kind} {'+'.join(sub)}")
        row = run_experiment(model, plan.only(sub), policy, store=store, run_benchmark=False, kind="diagnosis",
                             parent_id=parent_id)
        comp = (row.get("measurements") or {}).get("comparison") or {}
        entry = {"ops": sub, "experiment_id": row["id"], "verdict": row["verdict"], "damage": damage(comp),
                 "weighted": comp.get("weighted"), "largest_regressions": comp.get("largest_regressions")}
        if kind == "single":
            singles[sub[0]] = entry
        else:
            cumulative.append(entry)
    marginal, prev = {}, singles[ops[0]]["damage"]
    marginal[ops[0]] = prev
    for entry in cumulative:
        op = entry["ops"][-1]
        marginal[op] = round(entry["damage"] - prev, 4)
        prev = entry["damage"]
    culprit = max(marginal, key=marginal.get)
    combined = cumulative[-1]["damage"] if cumulative else prev
    parts = sum(s["damage"] for s in singles.values())
    interaction = combined > parts * 1.15 + 0.5
    if progress:
        progress(1.0, f"diagnosis complete: largest contributor {culprit}")
    return {"ops": ops, "singles": singles, "cumulative": cumulative, "marginal_damage": marginal,
            "primary_cause": culprit, "combined_damage": combined, "sum_of_single_damage": round(parts, 4),
            "interaction_detected": interaction, "evidence": "measured",
            "note": ("Damage = weighted held-out perplexity increase (%) + 100 x weighted KL. "
                     + ("Combined damage exceeds the sum of single-operation damage: the operations interact."
                        if interaction else ""))}
