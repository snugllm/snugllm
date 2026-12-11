import json
from pathlib import Path

import pytest

from snugllm import jobs
from snugllm.adapters.base import runtime_model_available
from snugllm.execution.runner_util import DeadlineExceeded, finish_job, worker_deadline
from snugllm.experiments.store import Store
from snugllm.experiments import runner
from snugllm.core import open_model
from snugllm.planning.policy import OptimizationPolicy, verdict
from .test_inkling import _write


def test_cancelled_queued_job_is_not_claimed(monkeypatch):
    store = Store()
    jid = jobs.submit(store, "analyze", {})
    assert jobs.cancel(store, jid)["status"] == "cancelled"

    def should_not_run(*args, **kwargs):
        pytest.fail("A cancelled job was executed")

    monkeypatch.setattr(jobs, "execute", should_not_run)
    assert jobs.run(store, jid)["status"] == "cancelled"
    assert jobs.resume(store, jid) == jid
    assert store.queued_job_ids() == [jid]


def test_cancel_and_publication_have_an_atomic_boundary(monkeypatch):
    store = Store()
    jid = jobs.submit(store, "import_ollama", {})

    def cancelled_before_publication(*args, job_id, **kwargs):
        assert jobs.cancel(store, job_id)["status"] == "cancelling"
        finish_job()
        pytest.fail("Cancellation permitted publication")

    monkeypatch.setattr(jobs, "execute", cancelled_before_publication)
    assert jobs.run(store, jid)["status"] == "cancelled"
    jobs.resume(store, jid)

    def committed(*args, job_id, **kwargs):
        finish_job()
        with pytest.raises(ValueError, match="can no longer be cancelled"):
            jobs.cancel(store, job_id)
        return {"published": True}

    monkeypatch.setattr(jobs, "execute", committed)
    assert jobs.run(store, jid)["result"] == {"published": True}


def test_timed_out_sweep_keeps_partial_result_and_can_resume(monkeypatch):
    store = Store()
    jid = jobs.submit(store, "sweep", {})
    partial = {"timed_out": True, "stop_reason": "budget expired", "completed": 1}
    monkeypatch.setattr(jobs, "execute", lambda *args, **kwargs: partial)
    assert jobs.run(store, jid)["status"] == "interrupted"
    assert store.list_jobs()[0]["has_result"]
    assert store.get_job(jid)["result"] == partial
    assert jobs.resume(store, jid) == jid


def test_worker_deadlines_nest_with_the_shorter_limit():
    with worker_deadline(60), pytest.raises(DeadlineExceeded):
        with worker_deadline(0):
            pytest.fail("Expired deadline executed work")


def test_policy_requires_typed_success_and_memory_at_the_primary_context():
    policy = OptimizationPolicy(max_runtime_memory_gb=20, max_ppl_increase_pct=None,
                                max_category_ppl_increase_pct=None, max_kl=None,
                                min_top1_agreement=None, min_probe_pass_ratio=None)
    comparison = {"weighted": {"probe_pass_ratio": 1}, "required_probe_kinds": {"vision": 1},
                  "probe_kinds": {"vision": {"paired": 1, "candidate_tested": 1, "candidate_passed": 0}}}
    measurement = {"method": {"version": 2}, "peak_memory_bytes": 15 * 2**30, "generation_tps": None}
    result = verdict(policy, comparison, measurement)
    assert result["verdict"] == "fail"
    assert result["missing_measurements"] == ["peak_memory_gb"]
    assert "vision probes: 1 candidate fixtures failed" in result["violations"][0]
    comparison["probe_kinds"]["vision"]["candidate_passed"] = 1
    assert verdict(policy, comparison, measurement)["verdict"] == "unknown"
    assert verdict(policy, comparison, {**measurement, "generation_tps": 22})["verdict"] == "pass"


def test_existing_checkpoint_comparison_keeps_failed_policy_report(tmp_path, monkeypatch):
    def make(name, payload):
        path = tmp_path / name
        path.mkdir()
        (path / "config.json").write_text('{"model_type":"llama","num_hidden_layers":1}')
        _write(path / "model.safetensors", {"model.layers.0.input_layernorm.weight": ("U8", [1], payload)})
        return open_model(str(path))

    original, modified = make("original", b"a"), make("modified", b"b")
    paths = [p for m in (original, modified) for p in m.ckpt.path.iterdir()]
    before = {p: p.read_bytes() for p in paths}
    monkeypatch.setattr(runner, "needs_streaming", lambda path: False)

    def evaluate(store, model, staged, manifest, policy, categories, dataset, streamed, run_benchmark, *,
                 context_length, tokenizers_match, comparison_run):
        assert model is original and staged == modified.ckpt.path and run_benchmark and context_length == 4096
        assert not tokenizers_match and comparison_run
        assert manifest["source"]["file_sha256"] != manifest["output"]["file_sha256"]
        return {"holdout": dataset, "verdict": {"verdict": "fail", "violations": ["fixture failed"]}}, {}

    monkeypatch.setattr(runner, "_evaluate", evaluate)
    result = runner.compare_checkpoints(original, modified, OptimizationPolicy(workload="coding"),
                                        context_length=4096)
    assert result["status"] == "done" and result["verdict"] == "fail"
    report = json.loads(Path(result["report"]["json"]).read_text())
    assert report["modified"]["path"] == str(modified.ckpt.path)
    assert report["policy_verdict"]["violations"] == ["fixture failed"]
    assert Path(result["report"]["html"]).is_file()
    assert {p: p.read_bytes() for p in paths} == before


def test_read_only_runtime_discovery_never_initializes_package(tmp_path, monkeypatch):
    package = tmp_path / "example_runtime"
    (package / "models").mkdir(parents=True)
    (package / "__init__.py").write_text("raise AssertionError('importing runtime started Metal')")
    (package / "models" / "example.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert runtime_model_available(package.name, "example")
    assert not runtime_model_available(package.name, "missing")
