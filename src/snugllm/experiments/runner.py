"""Shadow experiments on disposable copies + approved production export (FR-11, FR-15, §14)."""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Callable

from ..adapters.registry import uses_vlm
from ..analysis.importance import Importance
from ..analysis.streaming import resident_bytes_estimate
from ..config import experiments_dir
from ..core import Model, hardware
from ..doctor import runtime_versions
from ..evaluation.benchmark import BENCHMARK_VERSION, benchmark
from ..evaluation.fingerprint import (EVALUATION_VERSION, baseline_path, compare, eval_payload, fingerprint,
                                      holdout_provenance, needs_streaming, resident_evaluation_bytes, vlm_resident_bytes)
from ..evaluation.probes import MAX_CONTEXT_TOKENS
from ..execution.runner_util import DeadlineExceeded, JobCancelled, WorkerError
from ..execution.surgery import SurgeryError, execute
from ..io.integrity import digest, directory_signature, hash_directory
from ..planning.estimator import estimate
from ..planning.plan import Plan
from ..planning.policy import OptimizationPolicy, verdict
from ..reporting.report import build, to_html, write_report
from .store import Store

Progress = Callable[[float, str], None]
GiB = 2**30


def load_importance(store: Store, model: Model) -> Importance | None:
    d = store.get_importance(model.fingerprint)
    return Importance.from_dict(d) if d else None


def _guard_memory(model: Model, est, plan: Plan, budget: int) -> bool:
    vlm = uses_vlm(model.ckpt.config)
    baseline_need = (vlm_resident_bytes if vlm else resident_evaluation_bytes)(model.ckpt.total_bytes)
    streamed = bool(budget and baseline_need > budget)
    if streamed and vlm:
        raise MemoryError(f"MLX-VLM needs an estimated {baseline_need / GiB:.1f} GiB for resident evaluation, "
                          f"with {budget / GiB:.1f} GiB available.")
    if streamed:
        baseline_need = resident_bytes_estimate(model.ckpt, model.report)
    surgery_need = est.memory["surgery_peak_bytes"]["value"]
    if plan.heal_steps:
        surgery_need = max(surgery_need, resident_evaluation_bytes(est.sizes["structural_bytes"]["value"]))
    for phase, need in (("Baseline evaluation", baseline_need), ("Checkpoint transformation", surgery_need)):
        if budget and need > budget:
            raise MemoryError(f"{phase} needs about {need / GiB:.1f} GiB, with {budget / GiB:.1f} GiB available.")
    return streamed


def _evaluate(store: Store, model: Model, staged: Path, manifest: dict, policy: OptimizationPolicy,
              categories: dict, dataset: dict, streamed: bool, run_benchmark: bool,
              stop_on_quality_failure: bool = False, context_length: int = 8192, *,
              tokenizers_match: bool = True, comparison_run: bool = False) -> tuple[dict, dict]:
    workload = policy.workload
    key = digest({"source": manifest["source"]["file_sha256"], "holdout": dataset["sha256"],
                  "streamed": streamed, "runtime": runtime_versions(),
                  "evaluation_protocol": EVALUATION_VERSION, "benchmark_protocol": BENCHMARK_VERSION,
                  "benchmark_primary_context": context_length})
    baseline = store.get_fingerprint(key, workload)
    baseline_cached = bool(baseline and baseline_path(key, workload).is_file())
    if not baseline_cached:
        baseline = fingerprint(model.ckpt.path, workload, save_baseline_fp=key, streamed=streamed,
                               categories=categories, max_tokens=policy.holdout_max_tokens)
        store.save_fingerprint(key, workload, baseline)
    candidate = fingerprint(staged, workload, baseline_of=key if tokenizers_match else None, categories=categories,
                            max_tokens=policy.holdout_max_tokens)
    if not tokenizers_match:
        for category in candidate["categories"].values():
            category["tokenizer_changed"] = True
    comp = compare(baseline, candidate, workload)
    if not tokenizers_match:
        comp["text_comparison_note"] = "Tokenizer files differ or are missing. Token-level deltas are unavailable."
    comp["required_probe_kinds"] = dict(Counter(probe["kind"] for data in categories.values()
                                               for probe in data["probes"] if probe.get("kind", "text") != "text"))
    size = manifest["output"]["bytes"]
    early = stop_on_quality_failure and verdict(policy, comp, checkpoint_bytes=size)["verdict"] == "fail"
    bench = None
    if run_benchmark and not early:
        if not 1 <= context_length <= MAX_CONTEXT_TOKENS:
            bench = {"evidence": "unknown", "skipped": "The requested context exceeds the benchmark's supported range."}
        else:
            max_generated = min(128, max(1, context_length // 4))
            prompt_tokens = max(1, context_length - max_generated)
            options = {"context_tokens": sorted({128, 512, 2048, prompt_tokens}),
                       "primary_context_tokens": prompt_tokens, "max_tokens": max_generated}

            def measure_speed(path):
                try:
                    return benchmark(path, **options)
                except (WorkerError, MemoryError, OSError, ValueError) as e:
                    if not comparison_run:
                        raise
                    return {"evidence": "unknown", "skipped": str(e)}

            if comparison_run or not baseline.get("benchmark"):
                baseline = {**baseline, "benchmark": measure_speed(model.ckpt.path)}
                if baseline["benchmark"].get("evidence") != "unknown":
                    store.save_fingerprint(key, workload, baseline)
            bench = measure_speed(staged)
    elif early:
        bench = {"evidence": "unknown", "skipped": "A held-out policy limit failed before benchmarking."}
    result = {"checkpoint_bytes": size, "fingerprint": candidate, "comparison": comp, "benchmark": bench,
              "baseline_benchmark": baseline.get("benchmark"), "baseline_quality_cached": baseline_cached,
              "holdout": dataset,
              "verdict": verdict(policy, comp, bench, size)}
    return result, baseline


def _evaluation_data(policy: OptimizationPolicy) -> tuple[dict, dict]:
    categories = eval_payload(policy.workload, policy.holdout_dir)
    return categories, {
        "sha256": digest({"categories": holdout_provenance(categories), "max_tokens": policy.holdout_max_tokens,
                          "evaluation_version": EVALUATION_VERSION}),
        "source": "custom" if policy.holdout_dir else "built-in smoke suite",
        "max_tokens": policy.holdout_max_tokens,
        "samples": {name: {kind: len(rows) for kind, rows in data.items()} for name, data in categories.items()},
    }


def _policy_settings(policy: OptimizationPolicy) -> dict:
    # The dataset hash matches its contents independently of its location.
    return {key: value for key, value in policy.to_dict().items() if key != "holdout_dir"}


def _build_provenance(manifest: dict) -> dict:
    return {"source": manifest["source"]["file_sha256"],
            "selection": {key: value for key, value in manifest["selection"].items() if key != "evidence"},
            "healing_data": (manifest.get("healing") or {}).get("calibration_sha256"),
            "tool_version": manifest["version"]}


def _experiment_validation(exp: dict | None, model: Model, plan: Plan, policy: OptimizationPolicy,
                           dataset: dict) -> str | None:
    if not exp or exp["model_fp"] != model.fingerprint:
        return "experiment not found for this model"
    if Plan.from_dict(exp["plan"]).to_dict() != plan.to_dict():
        return "experiment plan differs from the export plan"
    if exp["status"] != "done" or exp["verdict"] != "pass":
        return f"experiment verdict is {exp['verdict']}"
    if not (exp["manifest"] or {}).get("build_provenance"):
        return "experiment predates build provenance tracking; rerun it"
    if _policy_settings(OptimizationPolicy.from_dict(exp["policy"])) != _policy_settings(policy):
        return "export policy differs from the experiment policy"
    if ((exp["measurements"] or {}).get("holdout") or {}).get("sha256") != dataset["sha256"]:
        return "held-out evaluation data differs from the experiment"
    return None


def run_experiment(model: Model, plan: Plan, policy: OptimizationPolicy, *, store: Store | None = None,
                   importance: Importance | None = None, keep_artifacts: bool = False, run_benchmark: bool = True,
                   kind: str = "experiment", parent_id: str | None = None,
                   progress: Progress | None = None, stop_on_quality_failure: bool = False) -> dict:
    store = store or Store()
    store.upsert_model(model)
    importance = importance if importance is not None else load_importance(store, model)
    hw = hardware()
    est = estimate(model.ckpt, model.report, plan, model.adapter, hw, importance)
    eid = store.create(model.fingerprint, kind, plan.to_dict(), policy.workload, policy.to_dict(), est.to_dict(),
                       parent_id)
    out = experiments_dir() / eid
    t0 = time.time()
    p = (lambda a, b: (lambda f, m: progress(a + (b - a) * f, m))) if progress else (lambda a, b: None)
    measurements, baseline = {}, {}
    try:
        streamed = _guard_memory(model, est, plan, hw.usable_bytes)
        categories, dataset = _evaluation_data(policy)

        def measure(staged, manifest):
            if progress:
                progress(0.55, "measuring baseline and candidate on held-out data")
            result, reference = _evaluate(store, model, staged, manifest, policy, categories, dataset, streamed,
                                          run_benchmark, stop_on_quality_failure, plan.context_length)
            baseline.update(reference)
            elapsed = (time.time() - t0) / 60
            result["minutes"] = round(elapsed, 2)
            if policy.max_experiment_minutes and elapsed > policy.max_experiment_minutes:
                result["verdict"]["violations"].append(
                    f"experiment took {elapsed:.1f} min > {policy.max_experiment_minutes}")
                result["verdict"]["verdict"] = "fail"
            measurements.update(result)
            manifest["build_provenance"] = digest(_build_provenance(manifest))
            manifest["holdout"] = dataset

        manifest = execute(model, plan, out, importance=importance, hash_inputs=True, progress=p(0.0, 0.55),
                           extra_manifest={"experiment_id": eid}, before_publish=measure, publish=keep_artifacts)
        v = measurements["verdict"]
        store.update(eid, status="done", verdict=v["verdict"], output_path=str(out) if keep_artifacts else None,
                     output_fp=manifest["output"]["fingerprint"], measurements=measurements, manifest=manifest)
    except (JobCancelled, DeadlineExceeded) as e:
        store.update(eid, status="interrupted", verdict="unknown", error=str(e))
        raise
    except Exception as e:
        store.update(eid, status="failed", verdict="fail", error=f"{type(e).__name__}: {e}")
        raise
    if progress:
        progress(1.0, f"experiment {eid}: {v['verdict']}")
    row = store.get(eid)
    if kind == "experiment":
        _write_experiment_report(model, row, baseline)
    return row


def _write_experiment_report(model: Model, row: dict, baseline: dict) -> None:
    try:
        row["report"] = write_report(model, row, baseline)
    except OSError as e:
        row["report"] = {"error": str(e)}


def compare_checkpoints(original: Model, modified: Model, policy: OptimizationPolicy, *,
                        context_length: int = 8192, progress: Progress | None = None,
                        store: Store | None = None) -> dict:
    """Measure two existing checkpoint directories without changing either checkpoint."""
    if original.ckpt.ollama_tag or modified.ckpt.ollama_tag:
        raise ValueError("Compare standalone checkpoints. Copy an Ollama MLX tag to a checkpoint first.")
    if type(context_length) is not int or not 2 <= context_length <= MAX_CONTEXT_TOKENS:
        raise ValueError(f"Choose a context length between 2 and {MAX_CONTEXT_TOKENS} tokens.")
    store = store or Store()
    store.upsert_model(original)
    plan = Plan(name="Compare existing checkpoint", context_length=context_length)
    eid = store.create(original.fingerprint, "comparison", plan.to_dict(), policy.workload, policy.to_dict(), {})
    baseline, measurements = {}, {}
    report = modified.report
    manifest = {"version": "comparison", "source": {}, "output": {
        "bytes": modified.ckpt.total_bytes, "path": str(modified.ckpt.path), "fingerprint": modified.fingerprint,
        "model_type": report.model_type, "architecture": report.kind, "layers": report.num_layers,
        "experts": report.num_experts, "stored_parameters_estimate": report.total_params,
        "quantization": report.quantization,
    }}
    try:
        if progress:
            progress(0.01, "hashing both checkpoints")
        paths = (original.ckpt.path, modified.ckpt.path)
        before = [directory_signature(path) for path in paths]
        for key, path in zip(("source", "output"), paths):
            manifest[key]["file_sha256"] = hash_directory(path)
        tokenizer_files = {"tokenizer.model", "spiece.model", "vocab.json", "vocab.txt", "merges.txt",
                           "special_tokens_map.json", "added_tokens.json", "sentencepiece.bpe.model"}
        tokenizer_hashes = [{k: v for k, v in manifest[section]["file_sha256"].items()
                             if k.startswith("tokenizer") or k in tokenizer_files} for section in ("source", "output")]
        same_tokenizer = bool(tokenizer_hashes[0] and tokenizer_hashes[0] == tokenizer_hashes[1])
        categories, dataset = _evaluation_data(policy)
        if progress:
            progress(0.10, "running identical holdout and benchmarks on both models")
        measurements, baseline = _evaluate(store, original, paths[1], manifest, policy, categories, dataset,
                                           needs_streaming(paths[0]), True, context_length=context_length,
                                           tokenizers_match=same_tokenizer, comparison_run=True)
        if before != [directory_signature(path) for path in paths]:
            raise RuntimeError("A checkpoint changed during the comparison.")
        store.update(eid, status="done", verdict=measurements["verdict"]["verdict"],
                     output_path=str(paths[1]), output_fp=modified.fingerprint,
                     measurements=measurements, manifest=manifest)
    except (JobCancelled, DeadlineExceeded) as e:
        store.update(eid, status="interrupted", verdict="unknown", error=str(e))
        raise
    except Exception as e:
        store.update(eid, status="failed", verdict="unknown", error=f"{type(e).__name__}: {e}",
                     measurements=None, manifest=manifest, output_path=str(modified.ckpt.path),
                     output_fp=modified.fingerprint)
    row = store.get(eid)
    _write_experiment_report(original, row, baseline)
    if progress:
        progress(1, f"comparison {eid}: {row['verdict']}")
    return row


def export(model: Model, plan: Plan, out_dir: str | Path, policy: OptimizationPolicy, *, approved: bool,
           experiment_id: str | None = None, allow_unvalidated: bool = False, store: Store | None = None,
           importance: Importance | None = None, progress: Progress | None = None) -> dict:
    """Production export: approval + validated experiment (or explicit override) + verify + fingerprint."""
    if not approved:
        raise SurgeryError("Production export requires explicit approval (NN-15).")
    store = store or Store()
    store.upsert_model(model)
    importance = importance if importance is not None else load_importance(store, model)
    categories, dataset = _evaluation_data(policy)
    exp = store.get(experiment_id) if experiment_id else None
    problem = (_experiment_validation(exp, model, plan, policy, dataset) if experiment_id
               else "no passing experiment was supplied")
    if problem and not allow_unvalidated:
        raise SurgeryError(f"Export refused: {problem}.")

    hw = hardware()
    est = estimate(model.ckpt, model.report, plan, model.adapter, hw, importance)
    eid = store.create(model.fingerprint, "production", plan.to_dict(), policy.workload, policy.to_dict(),
                       est.to_dict(), experiment_id)
    p = (lambda a, b: (lambda f, m: progress(a + (b - a) * f, m))) if progress else (lambda a, b: None)
    measurements, baseline = {}, {}
    try:
        streamed = _guard_memory(model, est, plan, hw.usable_bytes)

        def check_before_publish(staged, manifest):
            manifest["build_provenance"] = digest(_build_provenance(manifest))
            issues = [problem] if problem else []
            if not problem and exp["manifest"]["build_provenance"] != manifest["build_provenance"]:
                issues.append("source checkpoint, pruning selection, healing data, or tool version changed")
            if issues and not allow_unvalidated:
                raise SurgeryError(f"Export refused: {'; '.join(issues)}.")
            manifest["validated_by_experiment"] = experiment_id if not issues else None
            if progress:
                progress(0.6, "checking held-out quality and benchmarks before publication")
            result, reference = _evaluate(store, model, staged, manifest, policy, categories, dataset, streamed, True,
                                          context_length=plan.context_length)
            measurements.update(result, evidence="verified")
            baseline.update(reference)
            final_verdict = result["verdict"]
            if final_verdict["verdict"] != "pass":
                issues.append(f"final policy verdict is {final_verdict['verdict']}")
            manifest["holdout"] = dataset
            manifest["policy"] = policy.to_dict()
            manifest["policy_verdict"] = final_verdict
            manifest["validation"] = "OVERRIDE: " + "; ".join(issues) if issues else "validated"
            if issues and not allow_unvalidated:
                detail = final_verdict["violations"] + final_verdict["missing_measurements"]
                raise SurgeryError(f"Export refused: {issues[-1]}. {'; '.join(detail)}")
            row = {**store.get(eid), "manifest": manifest, "measurements": measurements,
                   "output_path": manifest["output"]["path"], "output_fp": manifest["output"]["fingerprint"]}
            (staged / "SNUGLLM_REPORT.html").write_text(to_html(build(model, row, baseline)), encoding="utf-8")

        manifest = execute(model, plan, out_dir, importance=importance, mode="production", approved=True,
                           progress=p(0.0, 0.6), extra_manifest={"production_id": eid, "experiment_id": experiment_id},
                           before_publish=check_before_publish)
        v = measurements["verdict"]
        store.update(eid, status="done", verdict=v["verdict"], output_path=manifest["output"]["path"],
                     output_fp=manifest["output"]["fingerprint"], measurements=measurements, manifest=manifest)
    except (JobCancelled, DeadlineExceeded) as e:
        store.update(eid, status="interrupted", verdict="unknown", error=str(e))
        raise
    except Exception as e:
        failed_verdict = "unknown" if (measurements.get("verdict") or {}).get("verdict") == "unknown" else "fail"
        store.update(eid, status="failed", verdict=failed_verdict,
                     error=f"{type(e).__name__}: {e}", measurements=measurements or None)
        raise
    row = store.get(eid)
    try:
        row["report"] = write_report(model, row, baseline)
    except OSError as e:
        row["report"] = {"html": str(Path(row["output_path"]) / "SNUGLLM_REPORT.html"), "error": str(e)}
    if progress:
        progress(1.0, f"exported → {manifest['output']['path']} ({v['verdict']})")
    return row
