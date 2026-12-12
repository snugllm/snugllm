"""Turn results/jobs.jsonl into an evidence report (HTML and Markdown).

Every number in the report comes from a recorded job; nothing is estimated except the clearly marked
"fit calibration" comparison. Text from files and logs is escaped before it reaches the page."""
from __future__ import annotations

import html
import json
import math
import statistics
from pathlib import Path

from .manifest import Manifest

GIB = 2**30
e = html.escape


# ---------------------------------------------------------------- assemble
def latest_ok(records: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in records:
        if r.get("ok"):
            out[r["key"]] = r
    return out


def collect(records: list[dict], m: Manifest) -> dict:
    ok = latest_ok(records)
    label16 = m.base_type.upper()
    models = {}
    for repo in m.models:
        base_q = ok.get(f"quality|{repo}|{label16}", {})
        base_fp = ok.get(f"footprint|{repo}|{label16}", {})
        base_speed = next((r for k, r in ok.items() if k.startswith(f"speed|{repo}|{label16}|")), {})
        base_bytes = base_fp.get("file_bytes") or ok.get(f"convert|{repo}", {}).get("bytes")
        rows = []
        for quant in (label16, *m.quants):
            q = ok.get(f"quality|{repo}|{quant}", {})
            fp = ok.get(f"footprint|{repo}|{quant}", {})
            sp = next((r for k, r in ok.items() if k.startswith(f"speed|{repo}|{quant}|")
                       and r.get("settings") == m.baseline), {})
            size = fp.get("file_bytes") or ok.get(f"quantize|{repo}|{quant}", {}).get("bytes")
            if not (q or fp or sp or size):
                continue
            row = {"quant": quant, "bytes": size, "rss": fp.get("rss_bytes"), "wall": fp.get("wall_seconds"),
                   "ppl": q.get("ppl"), "kld": q.get("kld"), "kld_p99": q.get("kld_p99"), "same_top": q.get("same_top_pct"),
                   "pp": sp.get("pp"), "tg": sp.get("tg"), "pp_sd": sp.get("pp_sd"), "tg_sd": sp.get("tg_sd"),
                   "arch": ok.get(f"quantize|{repo}|{quant}", {}).get("arch")}
            if size and base_bytes:
                row["bpw"] = size * 8 / (base_bytes / 2)
                row["ratio"] = size / base_bytes
            if row["ppl"] and base_q.get("ppl"):
                row["dppl_pct"] = (row["ppl"] / base_q["ppl"] - 1) * 100
            if row["tg"] and base_speed.get("tg"):
                row["tg_vs_base"] = row["tg"] / base_speed["tg"]
            row["passes"] = (quant != label16 and row["kld"] is not None and row["same_top"] is not None
                             and row["kld"] <= m.quality["max_mean_kld"]
                             and row["same_top"] >= m.quality["min_same_top_token_pct"])
            rows.append(row)
        sweeps = [r for k, r in ok.items() if k.startswith(f"speed|{repo}|{m.reference_quant}|")
                  and r.get("settings") != m.baseline]
        passing = [r for r in rows if r["passes"] and r["bytes"]]
        packs = [ok[k] for label in ("source", label16, m.reference_quant) if (k := f"pack|{repo}|{label}") in ok]
        loaded = ok.get(f"ollama|{repo}|{m.reference_quant}")
        models[repo] = {"rows": rows, "sweeps": sweeps, "base_ppl": base_q.get("ppl"), "packs": packs, "ollama": loaded,
                        "recommended": min(passing, key=lambda r: r["bytes"])["quant"] if passing else None,
                        "measured": bool(rows)}
    failures = [r for r in records if not r.get("ok")
                and not latest_ok([x for x in records if x.get("key") == r.get("key")])]
    return {"models": models, "failures": failures, "records": len(records)}


def by_quant(data: dict, m: Manifest) -> list[dict]:
    out = []
    for quant in m.quants:
        rows = [r for d in data["models"].values() for r in d["rows"] if r["quant"] == quant]
        def med(key):
            vals = [r[key] for r in rows if r.get(key) is not None]
            return statistics.median(vals) if vals else None
        out.append({"quant": quant, "models": len(rows), "ratio": med("ratio"), "bpw": med("bpw"), "kld": med("kld"),
                    "same_top": med("same_top"), "dppl_pct": med("dppl_pct"), "tg_vs_base": med("tg_vs_base"),
                    "passing": sum(1 for r in rows if r["passes"])})
    return out


def calibration(data: dict, m: Manifest) -> list[dict]:
    """Memory SnugLLM's `fit` would predict for the file at the context used in the footprint run, against the
    peak resident memory actually measured. Resident memory is a lower bound on Apple Silicon (Metal buffers)."""
    try:
        from snugllm import fit
    except ImportError:
        return []
    ctx = m.speed["prompt_tokens"] + 16
    out = []
    for repo, d in data["models"].items():
        for r in d["rows"]:
            if r["rss"] and r["bytes"] and r.get("arch"):
                kv = fit.kv_cache_bytes(r["arch"], ctx)
                predicted = fit.total_bytes(r["bytes"], kv, ctx)
                out.append({"repo": repo, "quant": r["quant"], "predicted": predicted, "measured": r["rss"],
                            "ratio": r["rss"] / predicted})
    return out


# ---------------------------------------------------------------- formatting
def f(value, digits=2, unit=""):
    return "–" if value is None else f"{value:.{digits}f}{unit}"


def gib(value):
    return "–" if not value else f"{value / GIB:.2f}"


def svg_scatter(points: list[tuple[float, float, str, bool]], w=420, h=220, xlabel="", ylabel="") -> str:
    """points: (x, y, label, highlighted). y on a log scale because drift spans orders of magnitude."""
    pts = [(x, y, l, hi) for x, y, l, hi in points if x is not None and y and y > 0]
    if len(pts) < 2:
        return ""
    xs, ys = [p[0] for p in pts], [math.log10(p[1]) for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    sx = lambda v: 48 + (v - x0) / ((x1 - x0) or 1) * (w - 70)  # noqa: E731
    sy = lambda v: h - 34 - (v - y0) / ((y1 - y0) or 1) * (h - 56)  # noqa: E731
    body = "".join(
        f'<circle cx="{sx(x):.1f}" cy="{sy(math.log10(y)):.1f}" r="4" fill="{"#B42318" if not hi else "#14733F"}"/>'
        f'<text x="{sx(x) + 6:.1f}" y="{sy(math.log10(y)) - 5:.1f}" font-size="9">{e(l)}</text>' for x, y, l, hi in pts)
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{e(ylabel)} against {e(xlabel)}">'
            f'<rect x="48" y="12" width="{w - 70}" height="{h - 46}" fill="none" stroke="#B9BEB9"/>{body}'
            f'<text x="{w / 2:.0f}" y="{h - 8}" font-size="10" text-anchor="middle">{e(xlabel)}</text>'
            f'<text x="10" y="{h / 2:.0f}" font-size="10" transform="rotate(-90 10 {h / 2:.0f})" text-anchor="middle">'
            f'{e(ylabel)} (log)</text></svg>')


def table(head: list[str], rows: list[list[str]], raw: bool = False) -> str:
    th = "".join(f"<th>{e(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c if raw else e(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><tr>{th}</tr>{tr}</table></div>'


def md_table(head: list[str], rows: list[list[str]]) -> str:
    esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows]) + "\n"


MODEL_HEAD = ["Quant", "File GiB", "bits/weight", "PPL", "ΔPPL %", "mean KLD", "same top token %", "prompt tok/s",
              "generate tok/s", "gen speed vs 16-bit", "peak RSS GiB", "passes gate"]


def model_rows(rows: list[dict]) -> list[list[str]]:
    return [[r["quant"], gib(r["bytes"]), f(r.get("bpw"), 2), f(r["ppl"], 3), f(r.get("dppl_pct"), 2),
             f(r["kld"], 4), f(r["same_top"], 2), f(r["pp"], 1), f(r["tg"], 1), f(r.get("tg_vs_base"), 2, "×"),
             gib(r["rss"]), "yes" if r["passes"] else ("reference" if r.get("bpw") is None else "no")] for r in rows]


def sweep_rows(m: Manifest, d: dict) -> list[list[str]]:
    base = next((r for r in d["rows"] if r["quant"] == m.reference_quant), {})
    out = []
    for r in sorted(d["sweeps"], key=lambda r: json.dumps(r["settings"], sort_keys=True)):
        s = r["settings"]
        changed = ", ".join(f"{k}={v}" for k, v in s.items() if m.baseline.get(k) != v)
        rel = (r["tg"] / base["tg"]) if r.get("tg") and base.get("tg") else None
        out.append([changed, f(r.get("pp"), 1), f(r.get("tg"), 1), f(rel, 2, "×")])
    return out


METHOD = [
    "Every file is a GGUF built with the pinned llama.cpp release; speed comes from `llama-bench` (median of the "
    "repetitions in the manifest, after the tool's own warm-up), quality from `llama-perplexity` on the same fixed text.",
    "'Mean KLD' and 'same top token %' compare each quantization with the 16-bit model's own predictions on that text. "
    "They measure how much a quantization changes the model, not whether answers are right.",
    "PPL (perplexity) is only comparable within one model. Do not compare it across models.",
    "'Passes gate' is a policy set in the manifest (maximum mean KLD and minimum same-top-token rate), not a standard.",
    "Peak RSS is the process's resident memory; on Apple Silicon, GPU buffers may sit outside it, so it is a lower bound.",
    "Results hold for this machine, these settings and this llama.cpp build. They are not a ranking of the models.",
]


# ---------------------------------------------------------------- build
def build(records: list[dict], m: Manifest, environment: dict, lock: dict, out_dir: Path, manifest_text: str = "") -> dict:
    data = collect(records, m)
    agg = by_quant(data, m)
    calib = calibration(data, m)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_rows = [[k, v if isinstance(v, str) else json.dumps(v)] for k, v in sorted(environment.items())]
    agg_head = ["Quant", "models", "size vs 16-bit", "bits/weight", "ΔPPL % (median)", "mean KLD (median)",
                "same top token % (median)", "gen speed vs 16-bit (median)", "models passing gate"]
    agg_rows = [[a["quant"], a["models"], f(a["ratio"], 3), f(a["bpw"], 2), f(a["dppl_pct"], 2), f(a["kld"], 4),
                 f(a["same_top"], 2), f(a["tg_vs_base"], 2, "×"), f"{a['passing']} of {a['models']}"] for a in agg]
    measured = {r: d for r, d in data["models"].items() if d["measured"]}
    md = ["# SnugLLM benchmark report\n", f"{len(measured)} of {len(m.models)} models measured; {data['records']} recorded jobs.\n",
          "## How to read this\n", "\n".join(f"- {t}" for t in METHOD) + "\n", "## Environment\n",
          md_table(["field", "value"], env_rows), "## Results by quantization (median across models)\n",
          md_table(agg_head, agg_rows)]
    page = [f"<h1>SnugLLM benchmark report</h1><p>{len(measured)} of {len(m.models)} models measured; "
            f"{data['records']} recorded jobs.</p>",
            "<h2>How to read this</h2><ul>" + "".join(f"<li>{e(t)}</li>" for t in METHOD) + "</ul>",
            "<h2>Environment</h2>" + table(["field", "value"], env_rows),
            "<h2>Results by quantization (median across models)</h2>" + table(agg_head, agg_rows)]
    for repo, d in measured.items():
        rows = d["rows"]
        rec = d["recommended"]
        verdict = (f"Smallest quantization inside the gate: {rec}." if rec else
                   "No quantization stayed inside the gate (or its quality was not measured).")
        scatter = svg_scatter([(r["bytes"] / GIB, r["kld"], r["quant"], r["passes"]) for r in rows
                               if r["bytes"] and r["kld"]], xlabel="file size (GiB)", ylabel="mean KLD")
        md += [f"\n## {repo}\n", f"{verdict}\n", md_table(MODEL_HEAD, model_rows(rows))]
        page += [f"<h2>{e(repo)}</h2><p>{e(verdict)} 16-bit perplexity: {f(d['base_ppl'], 3)}.</p>",
                 table(MODEL_HEAD, model_rows(rows)), scatter]
        if d["sweeps"]:
            sw = sweep_rows(m, d)
            md += [f"\nSettings sweep on {m.reference_quant} (one change at a time):\n",
                   md_table(["changed", "prompt tok/s", "generate tok/s", "gen speed vs baseline"], sw)]
            page += [f"<h3>Settings sweep on {e(m.reference_quant)}</h3>",
                     table(["changed", "prompt tok/s", "generate tok/s", "gen speed vs baseline"], sw)]
    packs = [(repo, p) for repo, d in data["models"].items() for p in d["packs"]]
    if packs:
        head = ["model", "files", "original GiB", "packed GiB", "packed size", "pack s", "unpack s", "peak RSS GiB"]
        rows = [[repo, p["label"], gib(p["bytes"]), gib(p["packed_bytes"]), f(100 * p["packed_bytes"] / p["bytes"], 1, "%"),
                 f(p["pack_seconds"], 1), f(p["unpack_seconds"], 1), gib(p["rss_bytes"])] for repo, p in packs]
        medians = []
        for label in ("source", m.base_type.upper(), m.reference_quant):
            values = [100 * p["packed_bytes"] / p["bytes"] for _r, p in packs if p["label"] == label]
            if values:
                medians.append(f"{label}: {statistics.median(values):.1f}%")
        note = ("Lossless: every chunk was restored and compared with the original. Median packed size, "
                + ", ".join(medians) + ". Times are compression alone, without disk reads and writes. A packed file "
                "must be unpacked before use, so this saves disk space, not memory.")
        md += ["\n## Lossless packing\n", note + "\n", md_table(head, rows)]
        page += ["<h2>Lossless packing</h2>", f"<p>{e(note)}</p>", table(head, rows)]
    loads = [[repo, d["ollama"]["quant"], d["ollama"]["ollama_version"], d["ollama"]["tag"], f(d["ollama"].get("tg"), 1),
              d["ollama"]["reply"]] for repo, d in data["models"].items() if d["ollama"]]
    if loads:
        head = ["model", "quant", "Ollama", "tag", "generate tok/s", "reply"]
        md += ["\n## Loaded in Ollama\n", md_table(head, loads)]
        page += ["<h2>Loaded in Ollama</h2>", table(head, loads)]
    if calib:
        ratios = [c["ratio"] for c in calib]
        note = (f"Measured peak memory over the prediction: median {statistics.median(ratios):.2f}, "
                f"range {min(ratios):.2f} to {max(ratios):.2f} across {len(calib)} files.")
        rows = [[c["repo"], c["quant"], gib(c["predicted"]), gib(c["measured"]), f(c["ratio"], 2)] for c in calib]
        md += ["\n## SnugLLM fit calibration\n", note + "\n", md_table(["model", "quant", "predicted GiB", "measured GiB", "ratio"], rows)]
        page += ["<h2>SnugLLM fit calibration</h2>", f"<p>{e(note)}</p>",
                 table(["model", "quant", "predicted GiB", "measured GiB", "ratio"], rows)]
    if data["failures"]:
        rows = [[r.get("key", ""), (r.get("error") or "")[:240]] for r in data["failures"]]
        md += ["\n## Steps that failed\n", md_table(["step", "error"], rows)]
        page += ["<h2>Steps that failed</h2>", table(["step", "error"], rows)]
    pins = [[repo, v.get("revision", "")] for repo, v in sorted(lock.items()) if isinstance(v, dict) and "revision" in v]
    if pins:
        md += ["\n## Model revisions\n", md_table(["repo", "revision"], pins)]
        page += ["<h2>Model revisions</h2>", table(["repo", "revision"], pins)]
    if manifest_text:
        md += ["\n## Manifest\n", "```yaml\n" + manifest_text + "\n```\n"]
        page += [f"<h2>Manifest</h2><pre>{e(manifest_text)}</pre>"]
    css = ("body{font:15px/1.5 'IBM Plex Sans',system-ui,sans-serif;max-width:78rem;margin:2rem auto;padding:0 1rem;"
           "border-top:10px solid #FFC72C;color:#111315}table{border-collapse:collapse;width:100%;margin:.6rem 0;font-size:13px}"
           "th,td{border-bottom:1px solid #DADCD8;padding:.35rem .5rem;text-align:left;white-space:nowrap}"
           "th{font:500 11px 'IBM Plex Mono',monospace;text-transform:uppercase;letter-spacing:.06em;color:#626A72}"
           ".scroll{overflow-x:auto}pre{overflow-x:auto;background:#EDEEEB;padding:1rem}svg{max-width:100%}")
    (out_dir / "report.html").write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>SnugLLM benchmark report</title>'
        f"<style>{css}</style><body>{''.join(page)}</body></html>\n", encoding="utf-8")
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"by_quant": agg, "models": {
        r: {"recommended": d["recommended"], "rows": [{k: v for k, v in x.items() if k != "arch"} for x in d["rows"]]}
        for r, d in measured.items()}}, indent=2, sort_keys=True), encoding="utf-8")
    return {"models": len(measured), "failures": len(data["failures"]), "calibration_files": len(calib)}
