import json
from pathlib import Path

import pytest

from snugllm.adapters import inkling
from snugllm.adapters.base import SUPPORTED, OpCapability
from snugllm.analysis.importance import Importance
from snugllm.core import open_model
from snugllm.evaluation import benchmark, fingerprint
from snugllm.execution import verify
from snugllm.execution.runner_util import DeadlineExceeded, JobCancelled
from snugllm.experiments import sweep
from snugllm.experiments.store import Store
from snugllm.planning.optimizer import measured_frontier, optimize, rank_measured
from snugllm.planning.policy import WORKLOADS, OptimizationPolicy

from .test_inkling import _checkpoint


def test_optimizer_requires_multimodal_acknowledgement_and_keeps_mtp_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(inkling, "inkling_vlm_available", lambda: True)
    monkeypatch.setattr(inkling.Inkling2Adapter, "cap_drop_mtp", lambda self, report: OpCapability(SUPPORTED))
    model = _checkpoint(tmp_path / "source")

    def plans(**options):
        result = optimize(model.ckpt, model.report, model.adapter, None, OptimizationPolicy(),
                          allow_experimental=True, top_n=100, **options)
        return [r["plan"] for r in result["recommendations"]]

    assert not any(p["expert_prune_ratio"] or p["drop_mtp"] for p in plans())
    acknowledged = plans(allow_text_only_multimodal=True)
    assert any(p["expert_prune_ratio"] and p["allow_text_only_multimodal"] for p in acknowledged)
    assert not any(p["drop_mtp"] for p in acknowledged)
    assert {p["drop_mtp"] for p in plans(allow_drop_mtp=True)} == {False, True}


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    monkeypatch.setattr(inkling, "inkling_vlm_available", lambda: True)
    model = _checkpoint(tmp_path / "source")
    store = Store()
    importance = Importance(model.fingerprint, "heuristic", expert_scores={i: list(range(8)) for i in range(2)})
    store.save_importance(model.fingerprint, "static", importance.evidence, importance.to_dict())
    holdout = tmp_path / "holdout"
    holdout.mkdir()
    for category in WORKLOADS["coding"]:
        entries = [{"text": f"Held-out {category} number {i}."} for i in range(5)]
        entries += [{"prompt": f"Probe {category} number {i}?", "expect": ["OK"]} for i in range(3)]
        (holdout / f"{category}.jsonl").write_text("\n".join(map(json.dumps, entries)))
    policy = OptimizationPolicy(workload="coding", holdout_dir=str(holdout))
    return model, policy, store


def test_sweep_runs_and_reuses_measured_candidates_until_input_changes(scenario, monkeypatch):
    model, policy, store = scenario
    benchmarks = []

    def worker(command, args, **kwargs):
        experts = open_model(args["path"]).report.num_experts
        if command == "load_check":
            return {"sample": "OK", "generation_tokens": 1}
        if command == "benchmark":
            benchmarks.append(experts)
            return {"generation_tps": 10.0, "peak_memory_bytes": 200 + experts}
        assert command == "fingerprint"
        if "save_npz" in args:
            Path(args["save_npz"]).write_bytes(b"fixture")
        return {"streamed": False, "categories": {
            name: {"ppl": 2.0 if experts > 6 else 4.0, "kl": 0.0, "top1_agreement": 1.0, "probe_pass_rate": 1.0,
                   "text_samples": len(data["texts"]), "compared_samples": len(data["texts"]),
                   "probes": [{"pass": True} for _ in data["probes"]]}
            for name, data in args["categories"].items()
        }}

    monkeypatch.setattr(fingerprint, "needs_streaming", lambda path: False)
    for module in (verify, benchmark, fingerprint):
        monkeypatch.setattr(module, "run_worker", worker)

    options = {"goal": "quality", "max_candidates": 2, "allow_experimental": True,
               "allow_text_only_multimodal": True, "sweep_id": "reusable-job", "store": store}
    first = sweep.run_sweep(model, policy, **options)
    assert [candidate["verdict"] for candidate in first["candidates"]] == ["pass", "fail"]
    assert set(benchmarks) == {7, 8}
    assert first["recommendation"]["id"] == first["candidates"][0]["id"]
    assert first["evidence"] == "measured"
    assert first["remaining"] == []

    replay = sweep.run_sweep(model, policy, **options)
    assert all(candidate["reused"] for candidate in replay["candidates"])
    assert replay["recommendation"]["id"] == first["recommendation"]["id"]

    data = Path(policy.holdout_dir) / "code.jsonl"
    data.write_text(data.read_text().replace("Held-out code", "New held-out code"))
    changed_holdout = sweep.run_sweep(model, policy, **options)
    assert not any(candidate["reused"] for candidate in changed_holdout["candidates"])

    # Preserve tensor names and shapes while changing the source's content hash.
    source = model.ckpt.path / "model.safetensors"
    contents = source.read_bytes()
    source.write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
    changed_source = sweep.run_sweep(model, policy, **options)
    assert not any(candidate["reused"] for candidate in changed_source["candidates"])


def test_sweep_stops_at_deadline_and_propagates_cancellation(scenario, monkeypatch):
    model, policy, store = scenario
    options = {"allow_experimental": True, "allow_text_only_multimodal": True, "store": store}
    calls = 0

    def timed_out(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise DeadlineExceeded

    monkeypatch.setattr(sweep, "run_experiment", timed_out)
    result = sweep.run_sweep(model, policy, **options)
    assert "time budget" in result["stop_reason"]
    assert result["timed_out"]
    assert calls == 1
    assert not result["candidates"]
    assert result["remaining"]

    def cancelled(*args, **kwargs):
        raise JobCancelled

    monkeypatch.setattr(sweep, "run_experiment", cancelled)
    with pytest.raises(JobCancelled):
        sweep.run_sweep(model, policy, **options)


def test_measured_frontier_compares_separate_suites_and_excludes_failed_rows():
    def row(ident, size, memory, speed, suite="one", outcome="pass"):
        return {"id": ident, "model_fp": "model", "workload": "coding", "status": "done", "verdict": outcome,
                "measurements": {"checkpoint_bytes": size, "holdout": {"sha256": suite},
                                 "benchmark": {"peak_memory_bytes": memory, "generation_tps": speed},
                                 "comparison": {"weighted": {"kl": 0.01, "probe_pass_ratio": 1.0}}}}

    rows = [row("small", 5, 10, 15), row("fast", 8, 7, 20), row("dominated", 10, 10, 10),
            row("different-suite", 15, 15, 5, suite="two"), row("failed", 1, 1, 30, outcome="fail")]
    assert [r["id"] for r in rank_measured(rows, "max_reduction")] == [
        "small", "fast", "dominated", "different-suite",
    ]
    assert [r["id"] for r in measured_frontier(rows)] == ["small", "fast", "different-suite"]


def test_sweep_does_not_recommend_candidates_with_missing_or_over_budget_runtime():
    row = {"status": "done", "verdict": "pass", "measurements": {
        "checkpoint_bytes": 20, "comparison": {"weighted": {"kl": 0.0}},
    }}
    assert sweep._candidate_result(row)["selection_blocker"] == "Measured size, peak memory and generation speed are required."
    row["measurements"]["benchmark"] = {"peak_memory_bytes": 500, "generation_tps": 20}
    blocker = sweep._candidate_result(row, budget_bytes=499)
    assert blocker["selection_blocker"] == "Measured peak memory exceeded the sweep budget."
    candidate = sweep._candidate_result(row, budget_bytes=500)
    assert rank_measured([blocker, candidate], "balanced") == [candidate]
