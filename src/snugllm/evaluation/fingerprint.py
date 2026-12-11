"""Capability fingerprinting on held-out data (FR-12, NN-04, NN-05)."""
from __future__ import annotations

import tempfile
from pathlib import Path

from ..analysis.calibration import CATEGORIES, assert_disjoint, holdout
from ..config import home
from ..execution.runner_util import run_worker
from ..planning.policy import WORKLOADS
from .probes import PROBE_KINDS

EVALUATION_VERSION = 3


def eval_payload(workload: str, holdout_dir: str | None = None) -> dict:
    directory = Path(holdout_dir).expanduser() if holdout_dir else None
    if directory is not None and not directory.is_dir():
        raise ValueError(f"Holdout directory does not exist: {directory}")
    weights = WORKLOADS.get(workload, WORKLOADS["general"])
    cats = {}
    for c in CATEGORIES:
        if weights.get(c, 0) <= 0:
            continue
        texts, probes = holdout(c, directory)
        if texts or probes:
            cats[c] = {"texts": texts, "probes": probes}
    if not cats:
        raise ValueError(f"No holdout samples found for workload '{workload}'.")
    assert_disjoint(cats)
    return cats


def holdout_provenance(categories: dict) -> dict:
    """Preserve fixture inputs and image hashes without including local absolute paths."""
    return {
        category: {"texts": data["texts"],
                   "probes": [{key: value for key, value in probe.items() if key != "_image_path"}
                              for probe in data["probes"]]}
        for category, data in categories.items()
    }


def baseline_path(model_fp: str, workload: str) -> Path:
    p = home() / "baselines"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{model_fp}_{workload}.npz"


def needs_streaming(path: str | Path) -> bool:
    from ..adapters.registry import uses_vlm
    from ..core import hardware
    from ..io.checkpoint import Checkpoint
    budget = hardware().usable_bytes
    if not budget:
        return False
    checkpoint = Checkpoint.load(path)
    if uses_vlm(checkpoint.config):
        return vlm_resident_bytes(checkpoint.total_bytes) > budget
    return resident_evaluation_bytes(checkpoint.total_bytes) > budget


def resident_evaluation_bytes(checkpoint_bytes: int) -> int:
    return int(checkpoint_bytes * 1.15 + 1.5 * 2**30)


def vlm_resident_bytes(checkpoint_bytes: int) -> int:
    return checkpoint_bytes + 2**31


def fingerprint(path: str | Path, workload: str, *, baseline_of: str | None = None, save_baseline_fp: str | None = None,
                timeout: float | None = 3600, streamed: bool | None = None, categories: dict | None = None,
                max_tokens: int = 512) -> dict:
    """Run the fingerprint worker. `save_baseline_fp` stores baseline top-k logits; `baseline_of` compares to them.
    Models larger than the memory budget are evaluated with SSD layer streaming (probes become unknown)."""
    if streamed is None:
        streamed = needs_streaming(path)
    if streamed:
        from ..analysis.streaming import resident_bytes_estimate
        from ..adapters.registry import uses_vlm
        from ..core import hardware, open_model
        model = open_model(str(path))
        if uses_vlm(model.ckpt.config):
            raise MemoryError("Held-out evaluation for this architecture requires a resident MLX-VLM checkpoint.")
        budget = hardware().usable_bytes
        need = resident_bytes_estimate(model.ckpt, model.report)
        if budget and need > budget:
            raise MemoryError(f"SSD-streamed evaluation needs about {need / 2**30:.1f} GiB, "
                              f"with {budget / 2**30:.1f} GiB available.")
    payload = {"path": str(path), "categories": categories if categories is not None else eval_payload(workload),
               "streamed": streamed, "max_len": max_tokens}
    if baseline_of:
        bp = baseline_path(baseline_of, workload)
        if bp.exists():
            payload["baseline_npz"] = str(bp)
    if save_baseline_fp:
        destination = baseline_path(save_baseline_fp, workload)
        with tempfile.TemporaryDirectory(prefix=".baseline-", dir=destination.parent) as work_dir:
            staged = Path(work_dir) / "baseline.npz"
            res = run_worker("fingerprint", {**payload, "save_npz": str(staged)}, timeout=timeout)
            staged.replace(destination)
    else:
        res = run_worker("fingerprint", payload, timeout=timeout)
    res["workload"] = workload
    res["evidence"] = "measured"
    return res


def compare(baseline: dict, candidate: dict, workload: str) -> dict:
    weights = WORKLOADS.get(workload, WORKLOADS["general"])
    per, coverage = {}, {}
    agg = {"ppl_delta_pct": 0.0, "kl": 0.0, "top1_agreement": 0.0, "probe_pass_ratio": 0.0}
    have = {k: 0.0 for k in agg}
    worst = None
    kinds = {kind: {"baseline_passed": 0, "baseline_tested": 0, "candidate_passed": 0, "candidate_tested": 0,
                    "paired": 0, "unavailable": 0, "regressions": 0} for kind in PROBE_KINDS}
    for cat, b in baseline["categories"].items():
        c = candidate["categories"].get(cat)
        if not c:
            continue
        w = weights.get(cat, 0)
        d = {}
        if b.get("ppl") and c.get("ppl") and not c.get("tokenizer_changed"):
            d["ppl_delta_pct"] = round(100 * (c["ppl"] / b["ppl"] - 1), 2)
            worst = d["ppl_delta_pct"] if worst is None else max(worst, d["ppl_delta_pct"])
        if c.get("kl") is not None and not c.get("tokenizer_changed"):
            d["kl"] = round(c["kl"], 4)
        if c.get("top1_agreement") is not None and not c.get("tokenizer_changed"):
            d["top1_agreement"] = round(c["top1_agreement"], 4)
        baseline_rate, candidate_rate = b.get("probe_pass_rate"), c.get("probe_pass_rate")
        b_probes, c_probes = b.get("probes", []), c.get("probes", [])
        matched = min(len(b_probes), len(c_probes))
        if any("id" in probe for probe in (*b_probes, *c_probes)):
            base_by_id = {p["id"]: p for p in b_probes if "id" in p}
            candidate_by_id = {p["id"]: p for p in c_probes if "id" in p}
            b_passes, c_passes = [], []
            for fixture_id in base_by_id.keys() | candidate_by_id.keys():
                baseline_result = base_by_id.get(fixture_id, {})
                candidate_result = candidate_by_id.get(fixture_id, {})
                kind = baseline_result.get("kind") or candidate_result.get("kind", "text")
                counts = kinds[kind]
                baseline_pass, candidate_pass = baseline_result.get("pass"), candidate_result.get("pass")
                if type(baseline_pass) is bool:
                    counts["baseline_tested"] += 1
                    counts["baseline_passed"] += baseline_pass
                if type(candidate_pass) is bool:
                    counts["candidate_tested"] += 1
                    counts["candidate_passed"] += candidate_pass
                if type(baseline_pass) is bool and type(candidate_pass) is bool:
                    counts["paired"] += 1
                    counts["regressions"] += baseline_pass and not candidate_pass
                    b_passes.append(baseline_pass)
                    c_passes.append(candidate_pass)
                else:
                    counts["unavailable"] += 1
            matched = len(b_passes)
            baseline_rate = sum(b_passes) / matched if matched else None
            candidate_rate = sum(c_passes) / matched if matched else None
        if baseline_rate is not None and candidate_rate is not None:
            d["probe_pass_ratio"] = round(candidate_rate / baseline_rate, 3) if baseline_rate else 1.0
        d.update({"baseline_ppl": b.get("ppl"), "candidate_ppl": c.get("ppl"),
                  "baseline_probe_pass": baseline_rate, "candidate_probe_pass": candidate_rate})
        per[cat] = d
        coverage[cat] = {
            "texts": min(b.get("text_samples", 0), c.get("text_samples", 0)) if "ppl_delta_pct" in d else 0,
            "compared_texts": c.get("compared_samples", 0) if "kl" in d and "top1_agreement" in d else 0,
            "probes": matched if "probe_pass_ratio" in d else 0,
        }
        for k in agg:
            if d.get(k) is not None:
                agg[k] += w * d[k]
                have[k] += w
    weighted = {k: round(agg[k] / have[k], 4) if have[k] else None for k in agg}
    weighted["worst_ppl_delta_pct"] = worst
    regressions = sorted(((cat, d.get("ppl_delta_pct", 0)) for cat, d in per.items()), key=lambda x: -x[1])
    return {"workload": workload, "categories": per, "weighted": weighted, "coverage": coverage,
            "probe_kinds": {kind: counts for kind, counts in kinds.items() if counts["paired"] or counts["unavailable"]},
            "largest_regressions": regressions[:3], "evidence": "measured",
            "untested_categories": [c for c in CATEGORIES if c not in per]}
