"""Opt-in smoke runs against actual Apple Silicon runtimes and model weights."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from . import api
from .doctor import doctor
from .execution.import_ollama import import_ollama
from .execution.runner_util import run_worker
from .io.integrity import file_sha256

RELEASE_CASES = {
    "qwen4": "qwen4:35b-a3b-nvfp4",
    "inkling": "inkling-2-mini:26b-a5b-nvfp4",
}


def validate_release(output: str, holdout_dir: str, *, dense: str | None = None, only: str | None = None,
                     ollama_tag_prefix: str | None = None, approved: bool = False, progress=None) -> dict:
    if not approved:
        raise PermissionError("Approve creating local validation checkpoints with --yes.")
    environment = doctor()
    if not environment["metal"]["available"]:
        raise RuntimeError(f"Release smoke tests require Metal. {environment['metal']['detail']}")
    holdout = Path(holdout_dir).expanduser().resolve()
    if not holdout.is_dir():
        raise ValueError(f"Holdout directory does not exist: {holdout}")
    if only in (None, "dense") and not dense:
        raise ValueError("Provide a standalone dense MLX checkpoint with --dense.")
    cases = RELEASE_CASES | ({"dense": str(dense)} if dense else {})
    if only:
        cases = {only: cases[only]}
    parent = Path(output).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="release-", dir=parent))
    report_path = work / "release-validation.json"
    result = {"environment": environment, "report": str(report_path), "cases": {}}
    policy = {"holdout_dir": str(holdout)}
    for name, source in cases.items():
        row = result["cases"][name] = {"source": source, "status": "running"}
        try:
            model = api.model(source)
            row["source_fingerprint"] = model.fingerprint
            if model.ckpt.ollama_tag:
                row["ollama_manifest_sha256"] = file_sha256(model.ckpt.path)
                imported = import_ollama(source, work / f"{name}-import", progress)
                row["import"] = imported
                path = imported["path"]
            else:
                path = str(model.ckpt.path)
            row["baseline_generation"] = run_worker("load_check", {"path": path}, timeout=1800)
            if not row["baseline_generation"].get("generation_tokens"):
                raise RuntimeError("The baseline generated no tokens.")
            plan = ({"quant_bits": 4} if name == "dense" else
                    {"expert_prune_ratio": 0.10, "allow_text_only_multimodal": True})
            experiment = api.experiment(path, plan, policy, progress=progress)
            row["experiment"] = {k: experiment[k] for k in ("id", "verdict", "measurements")}
            if experiment["verdict"] != "pass":
                raise RuntimeError(f"Experiment verdict is {experiment['verdict']}.")
            export = api.export(path, plan, str(work / f"{name}-export"), policy, approved=True,
                                experiment_id=experiment["id"], progress=progress)
            row["export"] = {k: export[k] for k in ("id", "verdict", "output_path", "manifest")}
            row["export_generation"] = run_worker("load_check", {"path": export["output_path"]}, timeout=1800)
            if not row["export_generation"].get("generation_tokens"):
                raise RuntimeError("The exported checkpoint generated no tokens.")
            if ollama_tag_prefix:
                from .execution.ollama_deploy import deploy_ollama
                row["ollama"] = deploy_ollama(export["output_path"], f"{ollama_tag_prefix}:{name}",
                                              approved=approved, progress=progress)
            row["status"] = "pass"
        except Exception as e:
            row.update(status="fail", error=f"{type(e).__name__}: {e}")
        finally:
            result["ok"] = (len(result["cases"]) == len(cases) and
                            all(case["status"] == "pass" for case in result["cases"].values()))
            report_path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    return result
