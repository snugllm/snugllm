"""Run a bounded set of disposable experiments and rank the measured survivors."""
from __future__ import annotations

from math import isfinite
from uuid import uuid4

from ..core import Model, hardware
from ..doctor import runtime_versions
from ..evaluation.benchmark import BENCHMARK_VERSION
from ..execution.runner_util import DeadlineExceeded, JobCancelled, job_checkpoint, worker_deadline
from ..io.integrity import digest, directory_signature, hash_directory
from ..planning.optimizer import optimize, rank_measured
from ..planning.plan import Plan
from ..planning.policy import OptimizationPolicy
from .runner import _evaluation_data, load_importance, run_experiment
from .store import Store


def _candidate_result(row: dict, reused: bool = False, budget_bytes: int | None = None) -> dict:
    measurements = {key: value for key, value in (row.get("measurements") or {}).items() if key != "fingerprint"}
    blocker = None
    if row["verdict"] == "pass":
        benchmark = measurements.get("benchmark") or {}
        memory = benchmark.get("peak_memory_bytes")
        numbers = (measurements.get("checkpoint_bytes"), memory, benchmark.get("generation_tps"))
        if not all(type(value) in (int, float) and isfinite(value) and value > 0 for value in numbers):
            blocker = "Measured size, peak memory and generation speed are required."
        elif budget_bytes and memory > budget_bytes:
            blocker = "Measured peak memory exceeded the sweep budget."
    return {key: row.get(key) for key in ("id", "plan", "estimate", "status", "verdict", "error")} | {
        "measurements": measurements, "reused": reused, "selection_blocker": blocker,
    }


def run_sweep(model: Model, policy: OptimizationPolicy, *, goal: str = "balanced", context_length: int = 8192,
              allow_experimental: bool = False, allow_text_only_multimodal: bool = False,
              allow_drop_mtp: bool = False, max_candidates: int = 3, max_minutes: float = 60.0,
              sweep_id: str | None = None, progress=None, store: Store | None = None) -> dict:
    """Use one wall-clock budget per run and reuse completed candidates when resuming the same sweep."""
    if type(max_candidates) is not int or not 1 <= max_candidates <= 20:
        raise ValueError("Choose between 1 and 20 measured candidates.")
    if (not isinstance(max_minutes, (int, float)) or isinstance(max_minutes, bool) or
            not isfinite(max_minutes) or max_minutes <= 0):
        raise ValueError("The sweep time budget must be a finite positive number of minutes.")
    if model.ckpt.ollama_tag:
        raise ValueError("Create a standalone checkpoint before running a measured sweep.")

    store = store or Store()
    sweep_id = sweep_id or uuid4().hex
    candidates, proposals = [], []
    stop_reason = None
    timed_out = False
    rejected = {}
    try:
        with worker_deadline(max_minutes * 60):
            hw = hardware()
            importance = load_importance(store, model)
            search = optimize(model.ckpt, model.report, model.adapter, hw, policy, goal=goal,
                              importance=importance, context_length=context_length,
                              allow_experimental=allow_experimental,
                              allow_text_only_multimodal=allow_text_only_multimodal,
                              allow_drop_mtp=allow_drop_mtp, exclude_baseline=True, top_n=max_candidates,
                              checkpoint=job_checkpoint)
            job_checkpoint()
            proposals = search["recommendations"]
            rejected = search["rejected"]
            stop_reason = search["reason"]
            if proposals:
                if progress:
                    progress(0.01, "verifying source and holdout for measured candidates")
                _, dataset = _evaluation_data(policy)
                source_path = model.ckpt.path
                source_signature = directory_signature(source_path)
                source_hashes = hash_directory(source_path)

                def check_source():
                    job_checkpoint()
                    if directory_signature(source_path) != source_signature:
                        raise RuntimeError("Source checkpoint changed during the sweep.")

                check_source()
                parent_id = digest({"sweep": sweep_id, "source": source_hashes, "test_data": dataset["sha256"],
                                    "policy": policy.to_dict(), "importance": importance.to_dict() if importance else None,
                                    "runtime": runtime_versions(), "benchmark_protocol": BENCHMARK_VERSION,
                                    "chip": hw.chip, "os": hw.os})
                completed = {}
                for row in store.list(model.fingerprint, parent_id=parent_id):
                    manifest = row.get("manifest") or {}
                    measures = row.get("measurements") or {}
                    if (row["kind"] == "sweep" and row["parent_id"] == parent_id and row["status"] == "done"
                            and manifest.get("build_provenance")
                            and (manifest.get("source") or {}).get("file_sha256") == source_hashes
                            and (measures.get("holdout") or {}).get("sha256") == dataset["sha256"]):
                        completed.setdefault(digest(row["plan"]), row)
                for i, proposal in enumerate(proposals):
                    check_source()
                    plan = Plan.from_dict(proposal["plan"])
                    fraction = 0.02 + 0.97 * i / len(proposals)
                    width = 0.97 / len(proposals)

                    def update(f, message):
                        job_checkpoint()
                        if progress:
                            progress(fraction + width * f, f"candidate {i + 1}/{len(proposals)} · {message}")

                    if row := completed.get(digest(plan.to_dict())):
                        update(1.0, f"reused {plan.name}")
                        candidates.append(_candidate_result(row, reused=True, budget_bytes=search["budget_bytes"]))
                        continue
                    update(0.0, plan.name)
                    try:
                        row = run_experiment(model, plan, policy, store=store, importance=importance, kind="sweep",
                                             parent_id=parent_id, progress=update, stop_on_quality_failure=True)
                    except (JobCancelled, DeadlineExceeded):
                        raise
                    except (ValueError, RuntimeError, OSError, MemoryError) as error:
                        check_source()
                        candidates.append(_candidate_result({
                            "plan": plan.to_dict(), "estimate": proposal["estimate"], "status": "failed",
                            "verdict": "unknown", "error": f"{type(error).__name__}: {error}",
                        }))
                        continue
                    check_source()
                    if (row["manifest"]["source"]["file_sha256"] != source_hashes
                            or row["measurements"]["holdout"]["sha256"] != dataset["sha256"]):
                        raise RuntimeError("Source checkpoint or held-out data changed during the sweep.")
                    candidates.append(_candidate_result(row, budget_bytes=search["budget_bytes"]))
    except DeadlineExceeded:
        stop_reason = "The sweep reached its time budget."
        timed_out = True

    ranked = rank_measured(candidates, goal)
    if not stop_reason and not ranked:
        stop_reason = "No candidate passed both the evaluation policy and measured runtime checks."
    return {"sweep_id": sweep_id, "goal": goal, "policy": policy.to_dict(), "candidates": candidates,
            "ranked": ranked, "recommendation": ranked[0] if ranked else None, "rejected": rejected,
            "remaining": [p["plan"] for p in proposals[len(candidates):]], "stop_reason": stop_reason,
            "timed_out": timed_out,
            "evidence": "measured" if any(r["measurements"].get("comparison") for r in candidates) else "unknown"}
