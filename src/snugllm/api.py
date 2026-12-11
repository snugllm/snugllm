"""Service layer shared by the CLI and the dashboard. Everything returns JSON-serialisable dicts."""
from __future__ import annotations

import re
from typing import Callable

from .adapters.base import ALL_OPS
from .adapters.registry import uses_vlm, vlm_runtime_problem
from .analysis.importance import Importance, calibrate, static_importance
from .config import reports_dir
from .core import Model, hardware, open_model
from .discovery.hardware import resident_calibration_bytes
from .execution.import_ollama import ollama_import_problem
from .experiments.runner import export as _export
from .experiments.runner import compare_checkpoints, load_importance, run_experiment
from .experiments.store import Store
from .io.checkpoint import looks_like_path
from .io.ollama import inspect_metadata
from .planning import compat
from .planning.estimator import estimate as _estimate
from .planning.estimator import select_layers
from .planning.opportunities import discover
from .planning.optimizer import measured_frontier, optimize as _optimize
from .planning.plan import Plan
from .planning.policy import OptimizationPolicy

Progress = Callable[[float, str], None] | None


def model(path: str) -> Model:
    return open_model(str(path))


def _importance(m: Model, store: Store) -> Importance | None:
    return load_importance(store, m)


def _calibration_blocker(m: Model, usable_bytes: int) -> str | None:
    if m.ckpt.ollama_tag:
        return "Ollama weights support static analysis. Calibration requires a standalone checkpoint."
    if uses_vlm(m.ckpt.config):
        if problem := vlm_runtime_problem(m.adapter):
            return problem
        need = resident_calibration_bytes(m.ckpt.total_bytes)
        if usable_bytes and need > usable_bytes:
            return f"MLX-VLM calibration needs about {need / 2**30:.2f} GiB on this model. " \
                   f"SnugLLM's memory budget is {usable_bytes / 2**30:.2f} GiB. Static analysis is available."
    return None


def inspect(path: str) -> dict:
    from .io import gguf
    summary = gguf.inspect(path)
    if summary is not None:
        return {"model": {"name": summary["name"], "path": summary["path"], "source": "gguf"},
                "gguf_metadata": summary}
    try:
        m = model(path)
    except (OSError, ValueError):
        metadata = inspect_metadata(path)
        if metadata is None:
            raise
        return {"model": {"name": path, "path": path, "source": "ollama"}, "ollama_metadata": metadata}
    store = Store()
    store.upsert_model(m)
    imp = _importance(m, store)
    hw = hardware()
    ops = discover(m.ckpt, m.report, m.adapter)
    caps = {op: m.adapter.capability(op, m.report).to_dict() for op in ALL_OPS}
    base = Plan(context_length=8192)
    base_est = _estimate(m.ckpt, m.report, base, m.adapter, hw, imp)
    tag = m.ckpt.ollama_tag
    reported = inspect_metadata(tag) if tag else None
    import_dir = None
    reusable_import = False
    if tag:
        from .execution.import_ollama import ollama_copy_available
        slug = re.sub(r"[^A-Za-z0-9_.-]", "-", tag)[:100]
        import_dir = f"~/Models/{slug}-{m.fingerprint}"
        reusable_import = ollama_copy_available(tag, import_dir)
    return {
        "model": {"name": m.name, "path": m.ckpt.ollama_tag or str(m.ckpt.path), "fingerprint": m.fingerprint,
                  "source": "ollama" if m.ckpt.ollama_tag else "checkpoint",
                  "reported": reported, "import_dir": import_dir, "reusable_import": reusable_import,
                  "import_expert_pruning_only": bool(tag and uses_vlm(m.ckpt.config)),
                  "import_blocker": ollama_import_problem(tag) if tag else None,
                  "license": m.ckpt.license or (reported or {}).get("license"), "custom_code_files": m.ckpt.custom_code_files,
                  "files": [p.name for p in m.ckpt.weight_files]},
        "architecture": m.report.to_dict(),
        "adapter": {"name": m.adapter.name, "validated": m.adapter.is_validated,
                    "merge_experts": caps["experts"]["status"] in ("supported", "experimental")
                    and not uses_vlm(m.ckpt.config) and (m.report.quantization or {}).get("mode", "affine") == "affine",
                    "limitations": m.adapter.limitations(m.report), "capabilities": caps,
                    "layer_group_size": m.adapter.layer_group_size(m.report),
                    "protected_layers": sorted(m.adapter.protected_layers(m.report))},
        "opportunities": [o.to_dict() for o in ops],
        "hardware": hw.to_dict(),
        "baseline_estimate": base_est.to_dict(),
        "importance": imp.to_dict() if imp else None,
        "calibration_blocker": _calibration_blocker(m, hw.usable_bytes),
        "compat_graph": compat.graph(),
    }


def estimate(path: str, plan: dict, layer_count: int | None = None) -> dict:
    m = model(path)
    imp = _importance(m, Store())
    p = Plan.from_dict(plan)
    if layer_count is not None:
        p.remove_layers = select_layers(m.report, m.adapter, int(layer_count), imp)
    p.name = p.describe()
    cr = compat.validate(p, m.report, m.adapter, imp)
    est = _estimate(m.ckpt, m.report, p, m.adapter, hardware(), imp)
    return {"plan": p.to_dict(), "estimate": est.to_dict(), "compat": cr.to_dict(),
            "layer_selection_basis": (imp.evidence if imp and imp.layer_scores else "heuristic")
            if p.remove_layers else None}


def optimize(path: str, policy: dict | None = None, goal: str = "balanced", allow_experimental: bool = False,
             context_length: int = 8192, *, allow_text_only_multimodal: bool = False,
             allow_drop_mtp: bool = False) -> dict:
    m = model(path)
    imp = _importance(m, Store())
    return _optimize(m.ckpt, m.report, m.adapter, hardware(), OptimizationPolicy.from_dict(policy), goal=goal,
                     importance=imp, context_length=context_length, allow_experimental=allow_experimental,
                     allow_text_only_multimodal=allow_text_only_multimodal, allow_drop_mtp=allow_drop_mtp)


def sweep(path: str, policy: dict | None = None, **options) -> dict:
    from .experiments.sweep import run_sweep
    return run_sweep(model(path), OptimizationPolicy.from_dict(policy), **options)


def analyze(path: str, mode: str = "calibration", workload: str = "general", max_tokens: int = 16384,
            progress: Progress = None, images: str | None = None, acknowledge_text_only: bool = False,
            stream: bool = False) -> dict:
    m = model(path)
    store = Store()
    if mode == "static":
        imp = static_importance(m, progress)
        profile = "static"
    else:
        budget = hardware().usable_bytes
        if problem := _calibration_blocker(m, budget):
            raise ValueError(problem)
        imp = calibrate(m, workload, max_tokens=max_tokens, progress=progress,
                        memory_budget_bytes=budget, images=images,
                        acknowledge_text_only=acknowledge_text_only, stream=stream)
        profile = f"builtin-{workload}"
    store.save_importance(m.fingerprint, profile, imp.evidence, imp.to_dict())
    return imp.to_dict()


def experiment(path: str, plan: dict, policy: dict | None = None, keep_artifacts: bool = False,
               progress: Progress = None) -> dict:
    m = model(path)
    return run_experiment(m, Plan.from_dict(plan), OptimizationPolicy.from_dict(policy),
                          keep_artifacts=keep_artifacts, progress=progress)


def compare_models(path: str, modified_path: str, policy: dict | None = None, context_length: int = 8192,
                   progress: Progress | None = None) -> dict:
    return compare_checkpoints(model(path), model(modified_path), OptimizationPolicy.from_dict(policy),
                               context_length=context_length, progress=progress)


def diagnose(path: str, plan: dict, policy: dict | None = None, parent_id: str | None = None,
             progress: Progress = None) -> dict:
    from .evaluation.diagnosis import diagnose as _diag
    m = model(path)
    return _diag(m, Plan.from_dict(plan), OptimizationPolicy.from_dict(policy), parent_id=parent_id,
                 progress=progress)


def export(path: str, plan: dict, out_dir: str, policy: dict | None = None, *, approved: bool,
           experiment_id: str | None = None, allow_unvalidated: bool = False, progress: Progress = None) -> dict:
    m = model(path)
    return _export(m, Plan.from_dict(plan), out_dir, OptimizationPolicy.from_dict(policy), approved=approved,
                   experiment_id=experiment_id, allow_unvalidated=allow_unvalidated, progress=progress)


def experiments(path: str | None = None) -> dict:
    store = Store()
    fp = model(path).fingerprint if path else None
    rows = store.list(fp)
    reports = reports_dir()
    slim = []
    for r in rows:
        meas = r.get("measurements") or {}
        slim.append({k: r.get(k) for k in ("id", "kind", "status", "verdict", "workload", "created_at",
                                            "finished_at", "error", "output_path", "parent_id", "plan", "policy")}
                    | {"weighted": ((meas.get("comparison") or {}).get("weighted")),
                       "largest_regressions": (meas.get("comparison") or {}).get("largest_regressions"),
                       "checkpoint_bytes": meas.get("checkpoint_bytes"),
                       "generation_tps": (meas.get("benchmark") or {}).get("generation_tps"),
                       "benchmark": meas.get("benchmark"),
                       "baseline_benchmark": meas.get("baseline_benchmark"),
                       "probe_kinds": (meas.get("comparison") or {}).get("probe_kinds"),
                       "has_report": (reports / f"{r['id']}.html").is_file(),
                       "joules_per_token": (((meas.get("benchmark") or {}).get("energy") or {})
                                            .get("joules_per_token")),
                       "violations": (meas.get("verdict") or {}).get("violations"),
                       "missing_measurements": (meas.get("verdict") or {}).get("missing_measurements"),
                       "estimate_risk": (r.get("estimate") or {}).get("risk_class")})
    return {"experiments": slim, "measured_pareto": [r["id"] for r in measured_frontier(rows)]}


OP_LABEL = {"quantization": "quantization", "layers": "layer removal", "experts": "expert pruning",
            "attention_heads": "attention pruning", "mlp_neurons": "neuron pruning", "vocabulary": "vocabulary trim",
            "drop_mtp": "drop MTP", "drop_multimodal": "drop vision", "healing": "healing"}


def _search_hint(name: str) -> str:
    """A Hugging Face search phrase for the safetensors original of a GGUF or Ollama model."""
    base = name.split(" · ")[0].rsplit("/", 1)[-1]
    size = None
    if ":" in base:  # Ollama tag: qwen3:8b -> qwen3 8b
        base, tag = base.split(":", 1)
        size = re.match(r"(?i)(\d+(?:\.\d+)?[bm])", tag)
    base = re.sub(r"(?i)[-_.]?(gguf|ggml)$", "", base)
    return f"{base} {size.group(1)}" if size else base


_NOT_TEXT = re.compile(r"embed|rerank|whisper|bge-|minilm", re.I)


def readiness(path: str, name: str | None = None) -> dict:
    """Can this local model be pruned, and if not, why and what to do next. Reads headers only."""
    from .io import gguf
    from .io.ollama import mlx_manifest
    name = name or path
    if _NOT_TEXT.search(name):
        return {"status": "inspect", "reason": "Embedding or speech model. Pruning targets text-generation models.",
                "next": None}
    try:
        if gguf.resolve(path):
            return {"status": "inspect", "reason": "GGUF file. Pruning edits safetensors or MLX weights, not GGUF.",
                    "next": "find", "query": _search_hint(name)}
        if ":" in path.rsplit("/", 1)[-1] and not looks_like_path(path):
            try:
                mlx_manifest(path)
            except ValueError:
                return {"status": "inspect", "reason": "Ollama GGUF build. Only Ollama MLX builds can be copied for "
                        "pruning.", "next": "find", "query": _search_hint(name)}
            problem = ollama_import_problem(path)
            if problem:
                return {"status": "blocked", "reason": problem, "next": "open"}
            return {"status": "copy", "reason": "Ollama MLX build. Create a checkpoint copy first, then prune the copy.",
                    "next": "open"}
        m = model(path)
        runnable = [op for op in ALL_OPS if m.adapter.capability(op, m.report).executable]
        if runnable:
            return {"status": "ready", "reason": "Can prune: " + ", ".join(OP_LABEL.get(op, op) for op in runnable) + ".",
                    "next": "open"}
        order = ("experts", "quantization", "layers") if getattr(m.report, "num_experts", 0) else \
            ("quantization", "layers", "experts")
        reasons = [m.adapter.capability(op, m.report).reason for op in order]
        return {"status": "inspect", "reason": next((r for r in reasons if r), "No pruning adapter for this architecture."),
                "next": "open"}
    except (OSError, ValueError, RuntimeError, KeyError) as e:
        return {"status": "error", "reason": f"{type(e).__name__}: {e}", "next": None}
