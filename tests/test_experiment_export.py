import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from snugllm.analysis.calibration import load_texts
from snugllm.core import open_model
from snugllm.evaluation import benchmark, fingerprint
from snugllm.execution import verify
from snugllm.execution.surgery import SurgeryError, execute
from snugllm.experiments import runner
from snugllm.experiments.store import Store
from snugllm.io.integrity import digest, file_sha256
from snugllm.planning.plan import Plan
from snugllm.planning.policy import OptimizationPolicy

from .test_safetensors import _write


@pytest.fixture
def checkpoint(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 4, "hidden_size": 4}))
    weights = {f"model.layers.{i}.input_layernorm.weight": np.ones(4, dtype=np.float32) for i in range(4)}
    _write(source / "model.safetensors", weights)
    return open_model(str(source)), weights


@pytest.fixture
def policy(tmp_path):
    holdout = tmp_path / "holdout"
    holdout.mkdir()
    policy = OptimizationPolicy(holdout_dir=str(holdout))
    for category in policy.weights:
        records = [{"text": f"{category} text {i}"} for i in range(5)]
        records += [{"prompt": f"{category} probe {i}", "expect": ["answer"]} for i in range(3)]
        (holdout / f"{category}.jsonl").write_text("\n".join(map(json.dumps, records)))
    return policy


@pytest.fixture
def runtime(monkeypatch):
    state = {"candidate_ppl": 2, "calls": [], "error": None}

    def worker(command, args, **kwargs):
        path = Path(args["path"])
        if command == "load_check":
            return {"sample": "answer"}
        if command == "benchmark":
            return {"generation_tps": 10, "peak_memory_bytes": 1024}
        assert command == "fingerprint"
        is_baseline = "save_npz" in args
        state["calls"].append((is_baseline, args["streamed"], path))
        if is_baseline:
            Path(args["save_npz"]).write_bytes(b"baseline")
        elif state["error"]:
            raise state["error"]
        return {"streamed": args["streamed"], "categories": {
            cat: {"ppl": 2 if is_baseline else state["candidate_ppl"], "kl": 0, "top1_agreement": 1,
                  "probe_pass_rate": 1, "text_samples": len(rows["texts"]), "compared_samples": len(rows["texts"]),
                  "probes": [] if args["streamed"] else [{"pass": True} for _ in rows["probes"]]}
            for cat, rows in args["categories"].items()
        }}

    for module in (verify, benchmark, fingerprint):
        monkeypatch.setattr(module, "run_worker", worker)
    monkeypatch.setattr(fingerprint, "needs_streaming", lambda path: False)
    return state


@pytest.mark.parametrize("result", ["fail", "unknown", "error", "pass"])
def test_export_checks_staged_checkpoint_before_publish(checkpoint, policy, runtime, tmp_path, result, monkeypatch):
    model, _ = checkpoint
    store, plan = Store(), Plan(remove_layers=[1])
    experiment = runner.run_experiment(model, plan, policy, store=store)
    assert experiment["verdict"] == "pass"
    out = tmp_path / "export"
    if result == "fail":
        runtime["candidate_ppl"] = 3
    elif result == "unknown":
        runtime["candidate_ppl"] = None
    elif result == "error":
        runtime["error"] = RuntimeError("evaluation stopped")

    evaluate = runner._evaluate

    def assert_staged(*args, **kwargs):
        assert not out.exists()
        assert args[2].parent.parent == out.parent.resolve()
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(runner, "_evaluate", assert_staged)
    if result != "pass":
        with pytest.raises(RuntimeError, match="evaluation stopped|final policy verdict"):
            runner.export(model, plan, out, policy, approved=True, experiment_id=experiment["id"], store=store)
        assert not out.exists()
        assert not list(tmp_path.glob(".snugllm-*"))
        if result != "error":
            exported = runner.export(model, plan, out, policy, approved=True, experiment_id=experiment["id"],
                                     allow_unvalidated=True, store=store)
            assert exported["manifest"]["validation"] == f"OVERRIDE: final policy verdict is {result}"
            assert exported["verdict"] == result
    else:
        exported = runner.export(model, plan, out, policy, approved=True, experiment_id=experiment["id"], store=store)
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["policy_verdict"]["verdict"] == "pass"
        assert manifest["validated_by_experiment"] == experiment["id"]
        report = out / "SNUGLLM_REPORT.html"
        assert manifest["output"]["file_sha256"][report.name] == file_sha256(report)
        assert exported["output_path"] == str(out.resolve())


def test_export_rejects_changed_policy_holdout_weights_or_selection(checkpoint, policy, runtime, tmp_path, monkeypatch):
    model, weights = checkpoint
    store, plan = Store(), Plan(remove_layers=[1])
    experiment = runner.run_experiment(model, plan, policy, store=store)
    out = tmp_path / "export"
    export_args = {"approved": True, "experiment_id": experiment["id"], "store": store}
    with pytest.raises(SurgeryError, match="export policy differs"):
        stricter = OptimizationPolicy.from_dict({**policy.to_dict(), "max_kl": 0.1})
        runner.export(model, plan, out, stricter, **export_args)
    holdout = Path(policy.holdout_dir) / "general.jsonl"
    original = holdout.read_text()
    holdout.write_text(original + '\n{"text":"new held-out input"}')
    with pytest.raises(SurgeryError, match="evaluation data differs"):
        runner.export(model, plan, out, policy, **export_args)
    holdout.write_text(original)

    provenance = runner._build_provenance

    def changed_selection(manifest):
        build = provenance(manifest)
        build["selection"]["mlp_keep_blocks"] = {"1": [2]}
        return build

    with monkeypatch.context() as mp:
        mp.setattr(runner, "_build_provenance", changed_selection)
        with pytest.raises(SurgeryError, match="pruning selection"):
            runner.export(model, plan, out, policy, **export_args)

    _write(model.ckpt.path / "model.safetensors", {name: values + 1 for name, values in weights.items()})
    changed = open_model(str(model.ckpt.path))
    assert changed.fingerprint == model.fingerprint
    with pytest.raises(SurgeryError, match="source checkpoint"):
        runner.export(changed, plan, out, policy, **export_args)
    assert not out.exists()

    updated = runner.run_experiment(changed, plan, policy, store=store)
    assert updated["verdict"] == "pass"
    assert updated["manifest"]["build_provenance"] != experiment["manifest"]["build_provenance"]
    assert sum(is_baseline for is_baseline, _, _ in runtime["calls"]) == 2


def test_staging_preserves_existing_directories(checkpoint, tmp_path):
    model, _ = checkpoint
    out = tmp_path / "out"
    for suffix in (".partial", ".structural.partial", ".healed.partial"):
        sibling = tmp_path / ("out" + suffix)
        sibling.mkdir()
        (sibling / "keep").write_text("user-owned")

    def destination_created_during_run(staged, manifest):
        assert staged.parent != tmp_path
        out.mkdir()

    with pytest.raises(FileExistsError):
        execute(model, Plan(remove_layers=[1]), out, runtime_check=False,
                before_publish=destination_created_during_run)
    assert not list(out.iterdir())
    assert len(list(tmp_path.glob("out.*.partial/keep"))) == 2
    assert (tmp_path / "out.partial" / "keep").read_text() == "user-owned"
    assert not list(tmp_path.glob(".snugllm-*"))


def test_oversized_baseline_can_stream_with_smaller_candidate(checkpoint, policy, runtime, monkeypatch):
    model, _ = checkpoint
    GiB = 2**30
    hw = SimpleNamespace(usable_bytes=28 * GiB, bandwidth_gbps=0, free_disk_bytes=100 * GiB)
    monkeypatch.setattr(runner, "hardware", lambda: hw)
    monkeypatch.setattr(runner, "resident_evaluation_bytes", lambda size: 90 * GiB)
    monkeypatch.setattr("snugllm.core.hardware", lambda: hw)
    row = runner.run_experiment(model, Plan(remove_layers=[1]), policy)
    assert [(baseline, streamed) for baseline, streamed, _ in runtime["calls"]] == [(True, True), (False, False)]
    assert row["verdict"] == "unknown"
    assert "code: 0/3 probes" in row["measurements"]["verdict"]["missing_measurements"]
    assert row["output_path"] is None


def test_holdout_coverage_counts_unique_samples_and_rejects_calibration(policy):
    data = Path(policy.holdout_dir) / "code.jsonl"
    record = {"text": "One distinct example."}
    data.write_text("\n".join([json.dumps(record)] * 5))
    payload, manifest = runner._evaluation_data(policy)
    assert payload["code"]["texts"] == [record["text"]]
    assert manifest["samples"]["code"] == {"texts": 1, "probes": 0}
    assert manifest["sha256"] == digest({"categories": fingerprint.holdout_provenance(payload),
                                         "max_tokens": policy.holdout_max_tokens,
                                         "evaluation_version": fingerprint.EVALUATION_VERSION})
    calibration_example = load_texts()[0][0][1]
    data.write_text(json.dumps({"text": calibration_example}))
    with pytest.raises(ValueError, match="also appears in calibration"):
        runner._evaluation_data(policy)
