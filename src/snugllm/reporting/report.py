"""Auditable JSON + HTML reports (FR-16, §18, NN-14)."""
from __future__ import annotations

import html
import json
from pathlib import Path

from ..analysis.calibration import CATEGORIES
from ..config import reports_dir

GiB = 2**30


def _gb(x):
    return f"{x / GiB:.2f} GiB" if isinstance(x, (int, float)) else "unknown"


def untested_capabilities(model, comparison: dict | None) -> list[str]:
    tested = set((comparison or {}).get("categories", {}).keys())
    probe_kinds = (comparison or {}).get("probe_kinds") or {}
    out = [f"text/{c}" for c in CATEGORIES if c not in tested]
    if "multimodal" in model.report.kind:
        if not (probe_kinds.get("vision") or {}).get("paired"):
            out.append("vision input")
        out.append("audio input (if present)")
    if not (probe_kinds.get("tool") or {}).get("paired"):
        out.append("structured tool-call output")
    out += ["Tool execution", "Context lengths beyond the recorded probes", "Safety / refusal behaviour"]
    return out


def build(model, row: dict, baseline: dict | None) -> dict:
    m = row.get("measurements") or {}
    man = row.get("manifest") or {}
    est = row.get("estimate") or {}
    comp = m.get("comparison")
    rejected = [{"operation": o["id"], "status": o["status"], "reason": o["status_reason"]}
                for o in _opps(model) if o["status"] not in ("supported", "experimental")]
    return {
        "title": f"SnugLLM report — {model.name}",
        "original": {"name": model.name, "path": str(model.ckpt.path), "fingerprint": model.fingerprint,
                     "bytes": model.ckpt.total_bytes, "model_type": model.report.model_type,
                     "architecture": model.report.kind, "layers": model.report.num_layers,
                     "experts": model.report.num_experts, "params": model.report.total_params,
                     "quantization": model.report.quantization,
                     "license": model.ckpt.license or "unknown — review before redistribution",
                     "file_sha256": (man.get("source") or {}).get("file_sha256")},
        "selected_transformations": row.get("plan"),
        "modified": man.get("output") if row.get("kind") == "comparison" else None,
        "run_error": row.get("error"),
        "operations_order": man.get("operations_order"),
        "selection_evidence": (man.get("selection") or {}).get("evidence"),
        "rejected_transformations": rejected,
        "estimated": {"sizes": est.get("sizes"), "memory": est.get("memory"), "speed": est.get("speed"),
                      "risk_class": est.get("risk_class"), "risk_confidence": est.get("risk_confidence")},
        "measured": {"checkpoint_bytes": m.get("checkpoint_bytes"), "benchmark": m.get("benchmark"),
                     "baseline_benchmark": m.get("baseline_benchmark"), "baseline_quality_cached": m.get("baseline_quality_cached"),
                     "evidence": m.get("evidence", "measured" if comp else "unknown")},
        "quality_baseline": (baseline or {}).get("categories"),
        "quality_after": (m.get("fingerprint") or {}).get("categories"),
        "quality_comparison": comp,
        "holdout": m.get("holdout"),
        "policy_verdict": m.get("verdict"),
        "verification": man.get("verification"),
        "validation": man.get("validation"),
        "manifest_path": (str(Path(row["output_path"]) / "manifest.json")
                          if row.get("output_path") and row.get("kind") != "comparison" else None),
        "output_fingerprint": row.get("output_fp"),
        "untested_capabilities": untested_capabilities(model, comp),
        "methodology": {"evaluation": "held-out data only, greedy decoding, top-20 truncated KL vs "
                                      "baseline, deterministic probes",
                        "benchmark": (m.get("benchmark") or {}).get("method")},
    }


def _opps(model):
    from ..planning.opportunities import discover
    return [o.to_dict() for o in discover(model.ckpt, model.report, model.adapter)]


def to_html(rep: dict) -> str:
    def table(d):
        if not isinstance(d, dict):
            return f"<pre>{html.escape(json.dumps(d, indent=2, default=str))}</pre>"
        rows = "".join(f"<tr><th>{html.escape(str(k))}</th><td>{_cell(v)}</td></tr>" for k, v in d.items())
        return f"<table>{rows}</table>"

    def _cell(v):
        if isinstance(v, dict) and set(v) >= {"value", "evidence"}:
            val = v["value"]
            if isinstance(val, int) and val > 10**6:
                val = _gb(val)
            return f"{html.escape(str(val))} <span class='ev {v['evidence']}'>{v['evidence']}</span>"
        if isinstance(v, (dict, list)):
            return f"<pre>{html.escape(json.dumps(v, indent=2, default=str))}</pre>"
        return html.escape(str(v))

    verdict = (rep.get("policy_verdict") or {}).get("verdict", "unknown")
    measured = rep.get("measured") or {}
    before = {row["target_prompt_tokens"]: row for row in (measured.get("baseline_benchmark") or {}).get("contexts", [])}
    after = {row["target_prompt_tokens"]: row for row in (measured.get("benchmark") or {}).get("contexts", [])}

    def range_text(row, metric, fmt):
        values = (row or {}).get("summary", {}).get(metric, {})
        if not values.get("samples"):
            return "unavailable"
        return f"{fmt(values['median'])} ({fmt(values['min'])}–{fmt(values['max'])}, n={values['samples']})"

    metrics = (("ttft_seconds", "{:.3f}".format), ("prompt_tps", "{:.2f}".format),
               ("generation_tps", "{:.2f}".format), ("peak_memory_bytes", _gb))
    speed_rows = []
    for size in sorted(before.keys() | after.keys()):
        cells = (f"<td>{html.escape(range_text(before.get(size), key, fmt))} → "
                 f"{html.escape(range_text(after.get(size), key, fmt))}</td>" for key, fmt in metrics)
        speed_rows.append(f"<tr><td>{size}</td>{''.join(cells)}</tr>")
    speed = ("<h2>Performance before and after</h2><table><tr><th>Target prompt tokens</th><th>First token (s)</th>"
             "<th>Prefill tok/s</th><th>Decode tok/s</th><th>Peak memory</th></tr>"
             + "".join(speed_rows) + "</table>") if speed_rows else ""
    sections = "".join(f"<h2>{html.escape(k.replace('_', ' ').title())}</h2>{table(v)}"
                       for k, v in rep.items() if k != "title" and v is not None)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(rep['title'])}</title>
<style>body{{font:14px -apple-system,system-ui;margin:32px;max-width:1100px;color:#1f2328}}
table{{border-collapse:collapse;width:100%;margin:8px 0}}th,td{{border:1px solid #d0d7de;padding:6px;text-align:left;
vertical-align:top}}th{{background:#f6f8fa;width:260px}}pre{{margin:0;white-space:pre-wrap;font-size:12px}}
.ev{{font-size:11px;padding:1px 6px;border-radius:10px;background:#eee}}.measured,.verified{{background:#dafbe1}}
.theoretical{{background:#ddf4ff}}.heuristic{{background:#fff8c5}}.verdict{{font-size:18px;padding:8px 12px;
border-radius:6px;display:inline-block}}.pass{{background:#dafbe1}}.fail{{background:#ffebe9}}.unknown{{background:#eee}}
</style></head><body><h1>{html.escape(rep['title'])}</h1>
<div class="verdict {verdict}">Policy verdict <b>{verdict}</b></div>{speed}{sections}</body></html>"""


def write_report(model, row: dict, baseline: dict | None) -> dict:
    rep = build(model, row, baseline)
    d = reports_dir()
    j = d / f"{row['id']}.json"
    h = d / f"{row['id']}.html"
    j.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    h.write_text(to_html(rep), encoding="utf-8")
    return {"json": str(j), "html": str(h)}
