"""Turn results/jobs.jsonl into an evidence report (HTML and Markdown).

Every number in the report comes from a recorded job; nothing is estimated except the clearly marked
"fit calibration" comparison. Text from files and logs is escaped before it reaches the page."""
from __future__ import annotations

import html
import json
import math
import re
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
                   "arch": ok.get(f"quantize|{repo}|{quant}", {}).get("arch"), "is_base": quant == label16}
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
        models[repo] = {"repo": repo, "rows": rows, "sweeps": sweeps, "base_ppl": base_q.get("ppl"), "packs": packs, "ollama": loaded,
                        "library": ok.get(f"library|{repo}"),
                        "memory": ok.get(f"ollama_memory|{repo}|{m.reference_quant}"),
                        "f16_bytes": base_bytes, "arch": next((r["arch"] for r in rows if r.get("arch")), None),
                        "max_context": ok.get(f"download|{repo}", {}).get("max_context"),
                        "recommended": min(passing, key=lambda r: r["bytes"])["quant"] if passing else None,
                        "measured": bool(rows)}
    failures = [r for r in records if not r.get("ok") and r.get("repo") in m.models  # dropped models do not count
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


# ---------------------------------------------------------------- decisions
# Plain-language labels for how far a quantization drifts from its own 16-bit original (mean KLD on the
# evaluation text). The cut-offs are this report's own policy, printed on the page; they are not a standard.
GRADES = [(0.01, "Excellent", "g1"), (0.05, "Very good", "g2"), (0.10, "Good", "g3"),
          (0.30, "Fair", "g4"), (1.0, "Poor", "g5"), (math.inf, "Unusable", "g6")]
GOOD = 0.10          # Good or better
USABLE = 0.30        # Fair or better: still worth suggesting when nothing better fits
RAM_SIZES = (8, 16, 24, 32)
CONTEXTS = (4096, 8192, 32768)
SIZE_GROUPS = (("under 2B", 0, 2e9), ("2B to 5B", 2e9, 5e9), ("over 5B", 5e9, math.inf))


def grade_rank(name: str) -> int:
    return [n for _l, n, _c in GRADES].index(name)


def grade(kld):
    if kld is None:
        return None
    return next((name, css) for limit, name, css in GRADES if kld <= limit)


def short(repo: str) -> str:
    return repo.split("/", 1)[-1]


SIZE_IN_NAME = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)([BM])(?![A-Za-z0-9])", re.I)


def params(d: dict) -> float | None:
    """Parameter count as the model is known by (the size in its name), else from the 16-bit file (two bytes a weight).
    The file count includes embeddings, so a "1.7B" model can weigh in at 2.0B."""
    found = SIZE_IN_NAME.findall(short(d.get("repo", "")))
    if found:
        number, unit = found[-1]
        return float(number) * (1e9 if unit.upper() == "B" else 1e6)
    return d["f16_bytes"] / 2 if d.get("f16_bytes") else None


def fmt_params(n) -> str:
    if not n:
        return "–"
    return f"{n / 1e6:.0f}M" if n < 1e9 else f"{n / 1e9:g}B"


def need_bytes(row: dict, arch: dict | None, context: int) -> int | None:
    """Memory to run this file at this context, by SnugLLM's own `fit` formula (weights + KV cache + overhead)."""
    from snugllm import fit
    if not row.get("bytes"):
        return None
    if arch and arch.get("max_context"):
        context = min(context, arch["max_context"])
    return fit.total_bytes(row["bytes"], fit.kv_cache_bytes(arch, context), context)


def budget_bytes(ram_gb: int) -> int:
    """What `snugllm fit` treats as comfortably usable on a computer with this much memory, less its 10% headroom."""
    from snugllm import fit
    return int(fit.machine(ram_gb=ram_gb, os_name="mac")["ram_budget_bytes"] * fit.HEADROOM)


def candidates(d: dict) -> list[dict]:
    return [r for r in d["rows"] if r.get("bpw") is not None and r.get("bytes") and r.get("kld") is not None]


def window(d: dict) -> int | None:
    """The longest context the model was trained for, from its GGUF metadata."""
    return (d.get("arch") or {}).get("max_context") or d.get("max_context")


def too_short(d: dict, context: int) -> bool:
    """True when the model cannot hold this much text at all: no amount of memory makes it fit."""
    w = window(d)
    return bool(w and w < context)


def pick(d: dict, ram_gb: int, context: int) -> dict | None:
    """The most faithful quantization of this model that fits, if any of them is at least Fair."""
    if too_short(d, context):
        return None
    room = budget_bytes(ram_gb)
    fits = [r for r in candidates(d) if r["kld"] <= USABLE and (need_bytes(r, d["arch"], context) or math.inf) <= room]
    return min(fits, key=lambda r: (r["kld"], r["bytes"])) if fits else None


def empty_cell(d: dict, context: int | None = None) -> str:
    if context and too_short(d, context):
        return f"reads at most {window(d) // 1024}K tokens"
    return "does not fit" if candidates(d) else "not measured yet"


def smallest_ram(d: dict, row: dict, context: int) -> str:
    need = need_bytes(row, d["arch"], context)
    return next((f"{g} GB" for g in (*RAM_SIZES, 48, 64) if need and need <= budget_bytes(g)), "more")


def fit_matrix(models: dict, context: int) -> dict:
    """For every model and memory size: the pick, plus the largest model per column that is Good or better."""
    order = sorted(models, key=lambda r: -(params(models[r]) or 0))
    cells = {repo: {g: pick(models[repo], g, context) for g in RAM_SIZES} for repo in order}
    star = {}
    for g in RAM_SIZES:
        good = [r for r in order if cells[r][g] and cells[r][g]["kld"] <= GOOD]
        star[g] = good[0] if good else None
    return {"order": order, "cells": cells, "star": star, "context": context}


def group_of(d: dict):
    n = params(d)
    return next((name for name, lo, hi in SIZE_GROUPS if n is not None and lo <= n < hi), None)


def quant_guide(models: dict, m: Manifest) -> list[dict]:
    out = []
    for quant in m.quants:
        rows = [(d, r) for d in models.values() for r in d["rows"] if r["quant"] == quant]
        if not rows:
            continue
        med = lambda vals: statistics.median(vals) if vals else None  # noqa: E731
        groups = {}
        for name, _lo, _hi in SIZE_GROUPS:
            sel = [r for d, r in rows if group_of(d) == name and r.get("kld") is not None]
            groups[name] = {"kld": med([r["kld"] for r in sel]), "same_top": med([r["same_top"] for r in sel if r.get("same_top")]),
                            "n": len(sel)}
        out.append({"quant": quant, "n": len(rows), "ratio": med([r["ratio"] for _d, r in rows if r.get("ratio")]),
                    "tg_vs_base": med([r["tg_vs_base"] for _d, r in rows if r.get("tg_vs_base")]),
                    "kld": med([r["kld"] for _d, r in rows if r.get("kld") is not None]), "groups": groups})
    return sorted(out, key=lambda q: -(q["ratio"] or 0))


def best_first(guide: list[dict]) -> list[dict]:
    """The guide as the pages show it: Excellent down to Unusable (median drift), the larger file first on a tie.
    `quant_guide` itself stays in file-size order, which `takeaways` relies on."""
    return sorted(guide, key=lambda q: (q["kld"] is None, q["kld"] or 0, -(q["ratio"] or 0)))


SETTINGS = [  # (manifest key, value, plain name, what it is in Ollama)
    ("depth", 2048, "2K tokens already in the conversation", "a longer chat or document"),
    ("depth", 8192, "8K tokens already in the conversation", "a longer chat or document"),
    ("depth", 32768, "32K tokens already in the conversation", "a longer chat or document"),
    ("kv", "q8_0", "8-bit KV cache (context memory)", "OLLAMA_KV_CACHE_TYPE=q8_0"),
    ("kv", "q4_0", "4-bit KV cache (context memory)", "OLLAMA_KV_CACHE_TYPE=q4_0"),
    ("flash_attn", 0, "Flash attention off", "OLLAMA_FLASH_ATTENTION=0"),
    ("ngl", 0, "No GPU (everything on the CPU)", "num_gpu 0"),
]


def settings_effects(models: dict, m: Manifest) -> list[dict]:
    out = []
    for key, value, name, ollama in SETTINGS:
        tg, pp = [], []
        for d in models.values():
            base = next((r for r in d["rows"] if r["quant"] == m.reference_quant), {})
            for s in d["sweeps"]:
                changed = {k: v for k, v in s["settings"].items() if m.baseline.get(k) != v}
                if changed == {key: value}:
                    if s.get("tg") and base.get("tg"):
                        tg.append(s["tg"] / base["tg"])
                    if s.get("pp") and base.get("pp"):
                        pp.append(s["pp"] / base["pp"])
        if not tg:
            continue
        memory = {"q8_0": "context memory about halves", "q4_0": "context memory drops to about a quarter"}.get(value, "")
        if key == "depth":
            memory = "context memory grows with every token"
        out.append({"name": name, "ollama": ollama, "tg": statistics.median(tg), "tg_lo": min(tg), "tg_hi": max(tg),
                    "pp": statistics.median(pp) if pp else None, "memory": memory, "n": len(tg)})
    return out


def pct(ratio) -> str:
    if ratio is None:
        return "–"
    change = (ratio - 1) * 100
    return "no change" if abs(change) < 1 else f"{change:+.0f}%"


def takeaways(models: dict, guide: list[dict], effects: list[dict], m: Manifest) -> list[str]:
    """Short findings, each computed from the recorded jobs. A finding with no data behind it is left out."""
    out = []
    by = {q["quant"]: q for q in guide}
    ref = by.get(m.reference_quant)
    if ref and ref["ratio"] and ref["tg_vs_base"]:
        out.append(f"{m.reference_quant}, the usual default, takes {ref['ratio'] * 100:.0f}% of the 16-bit file's space "
                   f"and generates {ref['tg_vs_base']:.1f}× as fast (median of {ref['n']} models).")
    for name, _lo, _hi in SIZE_GROUPS:
        good = [q for q in guide if (q["groups"][name]["kld"] is not None and q["groups"][name]["kld"] <= GOOD)]
        if good:
            q = good[-1]  # guide runs from largest to smallest file
            g = q["groups"][name]
            out.append(f"Models {name}: the smallest quantization that stays Good is {q['quant']} "
                       f"(agrees with the original's next word {g['same_top']:.0f}% of the time, median of {g['n']}).")
    bad = [q["quant"] for q in guide if q["kld"] is not None and q["kld"] > USABLE]
    if bad:
        out.append(f"Avoid {', '.join(bad)}: the median model drifts too far from its original to be useful.")
    a, b = by.get("IQ4_XS"), by.get("Q4_K_M")
    if a and b and a["ratio"] and b["ratio"] and a["kld"] is not None and b["kld"] is not None:
        smaller = (1 - a["ratio"] / b["ratio"]) * 100
        verdict = "about as faithful" if a["kld"] <= b["kld"] * 1.2 else "less faithful"
        out.append(f"IQ4_XS is {smaller:.0f}% smaller than Q4_K_M and {verdict} "
                   f"(median drift {a['kld']:.3f} against {b['kld']:.3f}).")
    eff = {x["name"]: x for x in effects}
    if (x := eff.get("32K tokens already in the conversation")):
        out.append(f"After 32K tokens of conversation, generation runs at {x['tg'] * 100:.0f}% of its empty-chat speed.")
    if (x := eff.get("8-bit KV cache (context memory)")):
        out.append(f"An 8-bit KV cache about halves the memory for context; generation speed: {pct(x['tg'])} here.")
    if (x := eff.get("No GPU (everything on the CPU)")) and x["pp"]:
        out.append(f"Without the GPU, generation is {1 / x['tg']:.1f}× slower and reading a prompt "
                   f"{1 / x['pp']:.0f}× slower.")
    return out


def snugllm_help(data: dict, guide: list[dict], calib: list[dict], m: Manifest) -> list[dict]:
    """What each SnugLLM command does with these findings, with the evidence from this run. Claims with no recorded
    evidence behind them are left out or stated as plain descriptions."""
    out = []
    fit_note = "Tells you, before you download anything, which versions of a model will run on your computer."
    evidence = ""
    if calib:
        ratios = [c["ratio"] for c in calib]
        over = sum(1 for x in ratios if x > 1)
        evidence = (f"Checked here on {len(ratios)} files: the memory they actually used was {min(ratios) * 100:.0f}% to "
                    f"{max(ratios) * 100:.0f}% of SnugLLM's estimate (median {statistics.median(ratios) * 100:.0f}%). "
                    + ("None used more than estimated, so the advice errs on the safe side." if not over else
                       f"{over} used more than estimated."))
    out.append({"title": "Know what fits before you download", "command": "snugllm fit qwen3 --ram 8 --os windows",
                "what": fit_note, "evidence": evidence,
                "caveat": "Measured with a short prompt; on Apple Silicon some GPU memory is not counted, so the real "
                          "margin is smaller than it looks." if calib else ""})
    try:
        from snugllm.execution.gguf_build import QUANTS as buildable
    except ImportError:
        buildable = ()
    loads = [d["ollama"] for d in data["models"].values() if d.get("ollama")]
    good = {q["quant"] for q in guide for g in q["groups"].values() if g["kld"] is not None and g["kld"] <= GOOD}
    missing = sorted(good - set(buildable), key=lambda q: [x["quant"] for x in guide].index(q)) if buildable else []
    evidence = ""
    if loads:
        evidence = (f"Every file in this report was made with the same pinned llama.cpp that SnugLLM uses, and "
                    f"{len(loads)} of {len(loads)} models checked loaded and answered in Ollama {loads[0]['ollama_version']}.")
    out.append({"title": "Make the exact version you need",
                "command": "snugllm download Qwen/Qwen3-4B\nsnugllm build-gguf Qwen/Qwen3-4B --quant Q5_K_M",
                "what": "Ollama's library has only some quantizations of each model, and many Hugging Face models have "
                        "none. SnugLLM turns a full-precision Hugging Face model into "
                        + (", ".join(buildable) if buildable else "a common quantization")
                        + " and adds it to Ollama, so you can run the version this report recommends for your memory.",
                "evidence": evidence,
                "caveat": (f"Measured here but not yet offered by build-gguf: {', '.join(missing)}." if missing else "")})
    packs = [p for d in data["models"].values() for p in d["packs"]]
    if packs:
        def saving(label):
            vals = [1 - p["packed_bytes"] / p["bytes"] for p in packs if p["label"] == label]
            return statistics.median(vals) * 100 if vals else None
        src, full, ref = saving("source"), saving(m.base_type.upper()), saving(m.reference_quant)
        parts = [f"{name}: {v:.0f}% smaller" for name, v in (("downloaded originals", src), ("16-bit GGUF files", full),
                                                              (f"{m.reference_quant} files", ref)) if v is not None]
        out.append({"title": "Keep and move models in less disk space", "command": "snugllm pack model.gguf",
                    "what": "Compresses a model file so that unpacking gives back the identical file, byte for byte.",
                    "evidence": "Median here, every file checked byte for byte after unpacking: " + "; ".join(parts) + ".",
                    "caveat": "Worth it for full-precision files, not for files that are already quantized. A packed file "
                              "must be unpacked to run, so it saves disk, not memory."})
    out.append({"title": "Check an estimate against reality", "command": "snugllm fit-report qwen3:4b",
                "what": "Compares SnugLLM's estimate with the memory Ollama actually used for a loaded model, and "
                        "prepares a report you can send to improve the estimates for everyone.",
                "evidence": "", "caveat": ""})
    return out


def headline(measured: dict, guide: list[dict], calib: list[dict], packs: list[dict], m: Manifest) -> list[tuple[str, str]]:
    """The few numbers that show what SnugLLM gets a user, each computed from this run: (big text, explanation)."""
    out = []
    try:
        mx = fit_matrix(measured, 8192)
    except ImportError:
        mx = None
    mem = [r for r in memory_rows(measured) if r["own"] and r["file"]]
    if mem:
        r = mem[0]
        est = r["own"].get("estimate")
        out.append((f"{gib(r['file'])} GiB file, {gib(r['own']['size'])} GiB used",
                    f"{short(r['repo'])} in Ollama: it chose a {r['own']['context']:,}-token context by itself, so the model "
                    f"took {r['own']['size'] / r['file']:.1f}× its file size."
                    + (f" SnugLLM estimated {gib(est)} GiB; the file size alone would have misled you." if est else "")))
    if mx:
        picks = {(repo, c["quant"]) for repo, row in mx["cells"].items() for c in row.values()
                 if c and in_library(measured[repo], c["quant"]) is not None}
        only = {x for x in picks if only_snugllm(measured[x[0]], x[1])}
        if only:
            out.append((f"{len(only)} of {len(picks)}", "best-fit versions here are not in Ollama's library. "
                        "SnugLLM builds them for you with one command."))
    if mx and (repo := mx["star"].get(8)):
        r = mx["cells"][repo][8]
        out.append((f"{short(repo)} on 8 GB", f"The largest model here that runs on an 8 GB computer at "
                    f"{grade(r['kld'])[0]} quality, as {r['quant']}. SnugLLM finds it (fit) and builds it (build-gguf)."))
    ref = next((q for q in guide if q["quant"] == m.reference_quant), None)
    if ref and ref["ratio"] and ref["tg_vs_base"]:
        out.append((f"{(1 - ref['ratio']) * 100:.0f}% smaller",
                    f"model weights and {ref['tg_vs_base']:.1f}× faster replies with {m.reference_quant} than with the 16-bit original "
                    f"(median of {ref['n']} models), at the quality shown below."))
    if calib:
        over = sum(1 for c in calib if c["ratio"] > 1)
        out.append((f"{len(calib) - over} of {len(calib)}", "files stayed within SnugLLM's memory estimate when "
                    "measured with a short prompt, so a “fits” answer from snugllm fit errs on the safe side."))
    full = [1 - p["packed_bytes"] / p["bytes"] for p in packs if p["label"] in ("source", m.base_type.upper())]
    if full:
        out.append((f"{statistics.median(full) * 100:.0f}% less disk", "for full-precision model files with snugllm "
                    "pack, restored byte for byte when you need them."))
    return out


def headline_html(items: list[tuple[str, str]]) -> str:
    return '<div class="hero">' + "".join(f'<div class="stat"><b>{e(big)}</b><span>{e(text)}</span></div>'
                                           for big, text in items) + "</div>"


def help_html(items: list[dict]) -> str:
    cards = []
    for it in items:
        parts = [f"<h3>{e(it['title'])}</h3><p>{e(it['what'])}</p><pre>{e(it['command'])}</pre>"]
        if it["evidence"]:
            parts.append(f'<p class="evidence"><b>Evidence from this run:</b> {e(it["evidence"])}</p>')
        if it["caveat"]:
            parts.append(f'<p class="meta">{e(it["caveat"])}</p>')
        cards.append(f'<div class="card help">{"".join(parts)}</div>')
    return f'<div class="helpgrid">{"".join(cards)}</div>'


def in_library(d: dict, quant: str) -> bool | None:
    """True/False when the Ollama library's versions of this model are known, None when they are not."""
    lib = d.get("library")
    if not lib:
        return None
    if not lib.get("in_library"):
        return False
    offered = set(lib.get("offered") or [])
    if lib.get("default_quant"):
        offered.add(lib["default_quant"])
    return quant in offered if offered else None


def only_snugllm(d: dict, quant: str) -> bool:
    return in_library(d, quant) is False


def memory_rows(models: dict) -> list[dict]:
    """Per model: the file, what Ollama loaded by itself and at fixed contexts, and SnugLLM's estimate."""
    out = []
    for repo, d in models.items():
        rec = d.get("memory")
        if not rec or not rec.get("loads"):
            continue
        by = {x["asked"]: x for x in rec["loads"]}
        own = by.get(None)
        out.append({"repo": repo, "file": rec["file_bytes"], "quant": rec["quant"], "own": own,
                    "at4k": by.get(4096), "at32k": by.get(32768)})
    return sorted(out, key=lambda r: -(r["own"]["size"] / r["file"] if r["own"] and r["file"] else 0))


def drift(row: dict) -> float | None:
    """How far a version drifts from the 16-bit original: its KLD, or 0 for the 16-bit file itself."""
    if row.get("kld") is not None:
        return row["kld"]
    return 0.0 if row.get("is_base") else None


def default_vs_pick(models: dict, ram_gb: int, context: int = 8192) -> list[dict]:
    """What a plain `ollama pull` of the default tag gets on this much memory, against SnugLLM's pick."""
    out = []
    for repo, d in models.items():
        lib = d.get("library")
        if not lib or not candidates(d) or too_short(d, context):
            continue  # nothing to compare: not measured, or it cannot read this much text at all
        pick_row = pick(d, ram_gb, context)
        row = {"repo": repo, "pick": pick_row, "default_tag": lib.get("default_tag"), "in_library": lib.get("in_library")}
        dq = lib.get("default_quant")
        default_row = next((r for r in d["rows"] if r["quant"] == dq), None) if dq else None
        if not lib.get("in_library"):
            verdict = "not in Ollama's library" + (": SnugLLM builds it" if pick_row else "")
            kind = "only"
        elif not lib.get("default_is_this_release"):
            verdict, kind = "the default tag is a different release of this model", "other"
        elif not default_row:
            verdict, kind = "the default's version was not measured", "unknown"
        else:
            need = need_bytes(default_row, d["arch"], context)
            fits = need is not None and need <= budget_bytes(ram_gb)
            row["default"] = default_row
            room = budget_bytes(ram_gb)
            if not fits:
                verdict = f"too big: needs {need / GIB:.1f} GiB, about {room / GIB:.1f} GiB is free for it"
                kind = "rescue" if pick_row else "none"
            elif pick_row and pick_row["quant"] != default_row["quant"] and None in (drift(pick_row), drift(default_row)):
                verdict, kind = "fits; the quality of one of the two versions was not measured", "unknown"
            elif pick_row and pick_row["quant"] != default_row["quant"] and drift(pick_row) < drift(default_row):
                speed = ""
                if pick_row.get("tg") and default_row.get("tg"):
                    speed = f", {pct(pick_row['tg'] / default_row['tg'])} speed"
                verdict = (f"fits; {pick_row['quant']} also fits: {grade(drift(pick_row))[0]} instead of "
                           f"{grade(drift(default_row))[0]}{speed}")
                kind = "better"
            else:
                verdict, kind = "fits, and is already the best choice", "same"
        row.update(verdict=verdict, kind=kind)
        out.append(row)
    return sorted(out, key=lambda r: (_rank(r.get("pick")), -(params(models[r["repo"]]) or 0)))


def _rank(row: dict | None) -> int:
    """Where a version's grade sits from Excellent (0) down; no version or no score sorts last."""
    g = grade(drift(row)) if row else None
    return grade_rank(g[0]) if g else len(GRADES)


# ---------------------------------------------------------------- html pieces
def chip(row: dict | None) -> str:
    g = grade(row.get("kld")) if row else None
    return "" if not g else f'<span class="chip {g[1]}">{e(g[0])}</span>'


def matrix_html(models: dict, mx: dict) -> str:
    head = "".join(f"<th>{g} GB</th>" for g in RAM_SIZES)
    body = []
    for repo in mx["order"]:
        d = models[repo]
        cells = []
        for g in RAM_SIZES:
            r = mx["cells"][repo][g]
            if not r:
                cells.append(f'<td class="none">{e(empty_cell(d, mx.get("context")))}</td>')
                continue
            star = ' <span class="star" title="Largest model that fits with Good quality or better">★</span>' \
                if mx["star"][g] == repo else ""
            tg = f" · {r['tg']:.0f} tok/s" if r.get("tg") else ""
            badge = '<span class="only">only with SnugLLM</span>' if only_snugllm(d, r["quant"]) else ""
            cells.append(f'<td class="cell {grade(r["kld"])[1]}"><b>{e(r["quant"])}</b>{star}'
                         f'<small>{e(grade(r["kld"])[0])}{e(tg)}</small>{badge}</td>')
        body.append(f'<tr><th class="model">{e(short(repo))}<small>{e(fmt_params(params(d)))}</small></th>{"".join(cells)}</tr>')
    return f'<div class="scroll"><table class="matrix"><tr><th>Model</th>{head}</tr>{"".join(body)}</table></div>'


def memory_html(rows: list[dict]) -> str:
    def cell(x):
        if not x:
            return '<td class="none">–</td>'
        est = f"SnugLLM estimated {gib(x['estimate'])}" if x.get("estimate") else ""
        return f"<td><b>{gib(x['size'])} GiB</b><small>{e(est)}</small></td>"
    trs = []
    for r in rows:
        own = r["own"]
        ctx = f"{own['context']:,} tokens" if own and own.get("context") else "–"
        times = f"{own['size'] / r['file']:.1f}×" if own and r["file"] else "–"
        trs.append(f"<tr><th>{e(short(r['repo']))}<small>{e(r['quant'])}</small></th><td>{gib(r['file'])} GiB</td>"
                   f"<td>{e(ctx)}</td>{cell(own)}<td><b>{e(times)}</b></td>{cell(r['at4k'])}{cell(r['at32k'])}</tr>")
    return ('<div class="scroll"><table><tr><th>Model</th><th>File size</th><th>Context Ollama chose</th>'
            '<th>Memory Ollama used</th><th>vs file size</th><th>At 4K context</th><th>At 32K context</th></tr>'
            + "".join(trs) + "</table></div>")


def library_html(models: dict, guide: list[dict]) -> str:
    quants = [q["quant"] for q in guide]
    head = "<tr><th>Model</th><th><code>ollama pull</code> gets</th>" + "".join(f"<th>{e(q)}</th>" for q in quants) + "</tr>"
    trs = []
    for repo in sorted(models, key=lambda r: -(params(models[r]) or 0)):
        d = models[repo]
        lib = d.get("library")
        if not lib:
            continue
        if not lib.get("in_library"):
            pulled = "not in the library"
        elif not lib.get("default_is_this_release"):
            pulled = f"{lib['default_tag']}: a different release"
        else:
            pulled = f"{lib['default_tag']} = {lib.get('default_quant') or 'one version'}"
        cells = []
        for q in quants:
            have = in_library(d, q)
            cells.append('<td class="yes">✓</td>' if have else ('<td class="snug">SnugLLM</td>' if have is False
                                                                 else '<td class="none">?</td>'))
        trs.append(f"<tr><th>{e(short(repo))}</th><td>{e(pulled)}</td>{''.join(cells)}</tr>")
    return f'<div class="scroll"><table class="lib">{head}{"".join(trs)}</table></div>' if trs else ""


def versus_html(models: dict) -> str:
    blocks = []
    for g in (8, 16):
        rows = default_vs_pick(models, g)
        trs = []
        for r in rows:
            p = r["pick"]
            pick_txt = (f"<b>{e(p['quant'])}</b> · {e(grade(p['kld'])[0])}" + (f" · {p['tg']:.0f} tok/s" if p.get("tg") else "")
                        + (' <span class="only">only with SnugLLM</span>' if only_snugllm(models[r["repo"]], p["quant"]) else "")
                        if p else '<span class="none">nothing fits</span>')
            dflt = r.get("default")
            dtxt = (f"<b>{e(r['default_tag'])}</b> · {e(dflt['quant'])}"
                    f"<small>{e(grade(dflt['kld'])[0]) if dflt.get('kld') is not None else '–'}"
                    f"{' · ' + format(dflt['tg'], '.0f') + ' tok/s' if dflt.get('tg') else ''}</small>"
                    if dflt else e(r.get("default_tag") or "–"))
            trs.append(f'<tr class="k-{r["kind"]}"><th>{e(short(r["repo"]))}</th><td>{dtxt}</td><td>{e(r["verdict"])}</td>'
                       f"<td>{pick_txt}</td></tr>")
        if trs:
            blocks.append(f"<h3>On a {g} GB computer</h3><div class=\"scroll\"><table><tr><th>Model</th>"
                          "<th>Plain <code>ollama pull</code></th><th>What happens</th><th>SnugLLM’s pick</th></tr>"
                          + "".join(trs) + "</table></div>")
    return "".join(blocks)


def guide_html(guide: list[dict]) -> str:
    head = "<tr><th>Quantization</th><th>Size vs 16-bit</th><th>Speed vs 16-bit</th>" + \
           "".join(f"<th>Models {e(n)}</th>" for n, _lo, _hi in SIZE_GROUPS) + "</tr>"
    rows = []
    for q in best_first(guide):
        cells = []
        for name, _lo, _hi in SIZE_GROUPS:
            g = q["groups"][name]
            if g["kld"] is None:
                cells.append('<td class="none">–</td>')
            else:
                gr = grade(g["kld"])
                top = f"{g['same_top']:.0f}% same word" if g["same_top"] else ""
                cells.append(f'<td class="cell {gr[1]}"><b>{e(gr[0])}</b><small>{e(top)}</small></td>')
        ratio = f"{q['ratio'] * 100:.0f}%" if q["ratio"] else "–"
        speed = f"{q['tg_vs_base']:.1f}×" if q["tg_vs_base"] else "–"
        rows.append(f"<tr><th>{e(q['quant'])}</th><td>{ratio}</td><td>{speed}</td>{''.join(cells)}</tr>")
    return f'<div class="scroll"><table class="matrix">{head}{"".join(rows)}</table></div>'


def settings_html(effects: list[dict]) -> str:
    rows = "".join(
        f"<tr><th>{e(x['name'])}</th><td>{e(x['ollama'])}</td><td><b>{e(pct(x['tg']))}</b>"
        f"<small>{e(pct(x['tg_lo']))} to {e(pct(x['tg_hi']))}</small></td><td>{e(pct(x['pp']))}</td><td>{e(x['memory'])}</td></tr>"
        for x in effects)
    return ('<div class="scroll"><table><tr><th>Change</th><th>How you set it</th><th>Generation speed</th>'
            f'<th>Prompt reading speed</th><th>Memory</th></tr>{rows}</table></div>')


def model_html(repo: str, d: dict, m: Manifest, context: int) -> str:
    rows = [r for r in d["rows"] if r.get("bytes")]
    ref = next((r for r in rows if r["quant"] == m.reference_quant), None)
    summary = f"{short(repo)} · {fmt_params(params(d))}"
    if ref:
        summary += f" · {m.reference_quant}: {gib(ref['bytes'])} GiB, {f(ref.get('tg'), 0)} tok/s, {grade(ref['kld'])[0] if ref.get('kld') is not None else '–'}"
    trs = []
    for r in rows:
        need = need_bytes(r, d["arch"], context)
        top = f"{r['same_top']:.0f}%" if r.get("same_top") else "–"
        quality = "original" if r.get("bpw") is None else chip(r)
        trs.append(f"<tr><th>{e(r['quant'])}</th><td>{gib(r['bytes'])}</td><td>{gib(need)}</td><td>{e(smallest_ram(d, r, context))}</td>"
                   f"<td>{quality}</td><td>{top}</td><td>{f(r.get('tg'), 0)}</td><td>{f(r.get('pp'), 0)}</td></tr>")
    table_html = ('<div class="scroll"><table><tr><th>Quant</th><th>File GiB</th><th>Memory GiB at 8K</th><th>Fits in</th>'
                  '<th>Quality</th><th>Same next word</th><th>Generate tok/s</th><th>Prompt tok/s</th></tr>'
                  + "".join(trs) + "</table></div>")
    extra = ""
    if d["ollama"]:
        o = d["ollama"]
        extra += (f"<p>Checked in Ollama {e(o['ollama_version'])}: {e(o['quant'])} loaded and answered "
                  f"“{e(o['reply'][:120])}” at {f(o.get('tg'), 0)} tok/s.</p>")
    if d["sweeps"]:
        base = ref or {}
        items = []
        for s in sorted(d["sweeps"], key=lambda s: json.dumps(s["settings"], sort_keys=True)):
            changed = ", ".join(f"{k}={v}" for k, v in s["settings"].items() if m.baseline.get(k) != v)
            ratio = s["tg"] / base["tg"] if s.get("tg") and base.get("tg") else None
            items.append(f"<li>{e(changed)}: {f(s.get('tg'), 0)} tok/s ({e(pct(ratio))})</li>")
        extra += f"<p>Generation speed of {e(m.reference_quant)} with one setting changed:</p><ul class=cols>{''.join(items)}</ul>"
    return f"<details><summary>{e(summary)}</summary>{table_html}{extra}</details>"


GRADE_NOTE = ("Quality compares each file with its own 16-bit original on the same text: how often both pick the same "
              "next word, and how far their predictions drift (mean KLD). Labels by drift: "
              + ", ".join(f"{name} ≤ {limit:g}" for limit, name, _c in GRADES[:-1]) + ", Unusable above. "
              "The labels are this report's, not a standard. They show what quantizing costs a model, not how smart the "
              "model is: a 0.6B model at Excellent still knows far less than an 8B model at Good.")

METHOD = [
    "Every file is a GGUF built with the pinned llama.cpp release; speed comes from `llama-bench` (median of the "
    "repetitions in the manifest, after the tool's own warm-up), quality from `llama-perplexity` on the same fixed text.",
    "'Mean KLD' and 'same top token %' compare each quantization with the 16-bit model's own predictions on that text. "
    "They measure how much a quantization changes the model, not whether answers are right.",
    "PPL (perplexity) is only comparable within one model. Do not compare it across models.",
    "'Passes gate' is a policy set in the manifest (maximum mean KLD and minimum same-top-token rate), not a standard.",
    "Memory needed is SnugLLM's `fit` estimate: file + KV cache at the stated context + 0.5 GiB. 'Fits in' uses the "
    "share of memory `snugllm fit` treats as comfortable (RAM less a quarter, at least 2 GB, then 10% headroom).",
    "Peak RSS is the process's resident memory; on Apple Silicon, GPU buffers may sit outside it, so it is a lower bound.",
    "Speeds are from this one computer. Slower computers are slower, but how the options compare is usually similar.",
]

CSS = """
:root{--ink:#14171A;--mute:#5E666E;--line:#DFE2DE;--bg:#FAFAF8}
*{box-sizing:border-box}body{font:15px/1.55 system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--ink);
background:var(--bg);max-width:76rem;margin:0 auto;padding:2rem 1.25rem 4rem}
h1{font-size:1.9rem;margin:.2rem 0 .4rem}h2{font-size:1.3rem;margin:2.6rem 0 .3rem}h3{font-size:1.05rem}
.lede{color:var(--mute);margin:0 0 1rem}.meta{font-size:13px;color:var(--mute)}
.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:1rem 1.2rem;margin:.8rem 0}
.alert{border-color:#E9A79F;background:#FDF1EF}
ul.take{margin:.3rem 0;padding-left:1.2rem}ul.take li{margin:.35rem 0}
table{border-collapse:collapse;width:100%;font-size:13.5px;background:#fff}
th,td{border-bottom:1px solid var(--line);padding:.45rem .6rem;text-align:left;vertical-align:top}
tr:first-child th{font-size:12px;color:var(--mute);font-weight:600;background:var(--bg)}
td small,th small{display:block;color:var(--mute);font-size:11.5px;font-weight:400}
.matrix td{min-width:8.5rem}.matrix th.model{white-space:nowrap}
.cell b{font-weight:650}.none{color:#9AA0A6;font-size:12.5px}
.g1{background:#D4EFDC}.g2{background:#E1F2D6}.g3{background:#EEF4D2}.g4{background:#FBEFCB}.g5{background:#FADFCF}.g6{background:#F6D3CE}
.chip{display:inline-block;padding:.05rem .5rem;border-radius:99px;font-size:12px;font-weight:600}
.star{color:#B7791F}.legend{display:flex;flex-wrap:wrap;gap:.4rem;margin:.5rem 0}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:8px;margin:.6rem 0}
.tabs input{position:absolute;opacity:0}.tabs label{display:inline-block;padding:.35rem .9rem;border:1px solid var(--line);
border-radius:99px;margin:0 .3rem .4rem 0;cursor:pointer;background:#fff;font-size:13.5px}
.tabs input:checked+label{background:var(--ink);color:#fff;border-color:var(--ink)}
.tabs input:focus-visible+label{outline:2px solid #2B6CB0;outline-offset:2px}
.panel{display:none}""" + "".join(
    f"#ctx{c}:checked~.p{c}{{display:block}}" for c in CONTEXTS) + """
details{background:#fff;border:1px solid var(--line);border-radius:8px;margin:.45rem 0;padding:.2rem .9rem}
details[open]{padding-bottom:.8rem}summary{cursor:pointer;padding:.45rem 0;font-weight:550}
ul.cols{columns:2;font-size:13.5px}pre{overflow-x:auto;background:#EEF0EC;padding:1rem;font-size:12px}
.appendix h2{font-size:1.1rem}\n.only{display:inline-block;margin-top:.2rem;font-size:10.5px;font-weight:700;letter-spacing:.02em;color:#7A4B00;background:#FFE7A8;border-radius:4px;padding:0 .35rem}\n.lib td{text-align:center;font-size:12px}.lib td:nth-child(2){text-align:left}.yes{color:#3F6E3A}.snug{background:#FFE7A8;color:#7A4B00;font-weight:700}\ntr.k-rescue td:nth-child(3),tr.k-only td:nth-child(3){color:#9A3412;font-weight:600}tr.k-better td:nth-child(3){color:#7A4B00;font-weight:600}\n.hero{display:grid;grid-template-columns:repeat(auto-fit,minmax(15rem,1fr));gap:.8rem;margin:1rem 0 1.4rem}\n.stat{background:#14171A;color:#fff;border-radius:10px;padding:1rem 1.1rem}.stat b{display:block;font-size:1.45rem;line-height:1.2;color:#FFC72C;margin-bottom:.35rem}.stat span{font-size:13.5px;color:#E4E6E3}\n.helpgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(20rem,1fr));gap:.8rem}\n.help{margin:0}.help h3{margin:.1rem 0 .3rem}.help pre{margin:.4rem 0;padding:.5rem .7rem}\n.evidence{background:#F1F6EE;border-radius:6px;padding:.45rem .6rem;font-size:13.5px}
@media print{.tabs input,.tabs label{display:none}.panel{display:block}}
"""


# ---------------------------------------------------------------- build
# ---------------------------------------------------------------- big new models (published GGUF files)
BIG_RAMS = (16, 24, 32, 48, 64, 96, 128)


def _latest(ok: dict, base: str) -> dict:
    """The record of this key, or of its repeat ('…|again-N' after its files were removed)."""
    return ok.get(base) or next((r for k, r in reversed(list(ok.items())) if k.startswith(base + "|")), None) or {}


def _loads(rec: dict | None) -> dict:
    loads = (rec or {}).get("loads") or []
    at = lambda asked: next((x for x in loads if x.get("asked") == asked), None)  # noqa: E731
    return {"own": at(None), "at4k": at(4096), "at32k": at(32768)}


SANE = 0.9    # no model loads in less than 90% of what llama.cpp measured for the same file
AGREE = 0.05  # loads further apart than this, at the same context, are shown as a range


def recheck_records(path: Path) -> list[dict]:
    """Extra Ollama loads of the published tags (results/published/recheck.json), as records the report can read."""
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [{"kind": "pub_recheck", "key": f"pub_recheck|{data.get('ts')}", "ok": True, "loads": data.get("loads") or []}]


def _readings(rec: dict | None, records: list[dict]) -> list[dict]:
    """Every load of this record's tag: its own, then any re-checks."""
    if not rec:
        return []
    again = [x for r in records if r.get("kind") == "pub_recheck" and r.get("ok") for x in r.get("loads") or []
             if x.get("tag") == rec.get("tag")]
    return list(rec.get("loads") or []) + again


def ollama_used(readings: list[dict], context: int | None, weights: int | None = None) -> dict | None:
    """What Ollama reported at one context over every load, keeping only readings that can be true.

    Ollama's figure for a big model is not always a measurement: it was smaller than the weights for one imported
    model, and moved by 5 GB between loads of another. A reading below 90% of llama.cpp's measured memory for the
    same file is left out; readings that disagree are shown as a range."""
    sizes = [x["size"] for x in readings if context and x.get("context") == context and x.get("size")]
    if not sizes:
        return None
    kept = [s for s in sizes if not weights or s >= SANE * weights]
    return {"context": context, "loads": len(sizes), "dropped": [s for s in sizes if s not in kept],
            "low": min(kept) if kept else None, "high": max(kept) if kept else None,
            "varies": bool(kept) and max(kept) > min(kept) * (1 + AGREE)}


def chosen_context(readings: list[dict]) -> int | None:
    """The context Ollama picked when it was not asked for one."""
    return next((x.get("context") for x in readings if x.get("asked") is None and x.get("context")), None)


def used_text(u: dict | None, *, flat: bool = False) -> str:
    if not u:
        return "–"
    if u["low"] is None:
        return f"not usable: Ollama reported {gib(max(u['dropped']))} GiB, less than the weights"
    t = f"{gib(u['high'])} GiB" if not u["varies"] else f"{gib(u['low'])}–{gib(u['high'])} GiB (changed between loads)"
    if u["dropped"]:
        t += f"; {len(u['dropped'])} of {u['loads']} readings were below the weights and are left out"
    if flat:
        t += "; the same at 4K, so Ollama may not count the context"
    return t


def _same(a: dict | None, b: dict | None) -> bool:
    """Both contexts read, and Ollama gave the same figure for each: its number did not change with the context."""
    return bool(a and b and a["low"] and b["low"] and a["context"] != b["context"]
                and max(a["high"], b["high"]) <= min(a["low"], b["low"]) * 1.001)


def memory(readings: list[dict], weights: int | None = None) -> dict:
    """Ollama's readings at 4K and at the context it chose, cleaned up as `ollama_used` explains."""
    ctx = chosen_context(readings)
    at4k, own = ollama_used(readings, 4096, weights), ollama_used(readings, ctx, weights)
    return {"at4k": at4k, "chosen": own, "flat": _same(at4k, own)}


def collect_published(records: list[dict], m: Manifest) -> list[dict]:
    """Models measured from their published GGUF files (results/published/jobs.jsonl)."""
    if not m.published:
        return []
    ok = latest_ok(records)
    out = []
    for repo, entry in m.published.items():
        ref, rows, arch = entry["quality_reference"], [], None
        for q in entry["quants"]:
            dl = _latest(ok, f"pub_download|{repo}|{q}")
            fp = ok.get(f"pub_footprint|{repo}|{q}", {})
            sp = next((r for k, r in ok.items() if k.startswith(f"pub_speed|{repo}|{q}|")), {})
            ql = _latest(ok, f"pub_quality|{repo}|{q}")
            loaded = ok.get(f"pub_ollama|{repo}|{q}")
            arch = arch or dl.get("arch")
            if not (fp or sp or ql or loaded):
                continue  # downloaded at most: nothing measured yet
            rss = fp.get("rss_bytes")
            rows.append({"quant": q, "bytes": dl.get("bytes") or fp.get("file_bytes"), "rss": rss,
                         "tg": sp.get("tg"), "pp": sp.get("pp"), "is_ref": q == ref,
                         "kld": None if q == ref else ql.get("kld"), "same_top": None if q == ref else ql.get("same_top_pct"),
                         "ollama": loaded, **_loads(loaded), "memory": memory(_readings(loaded, records), rss)})
        default = ok.get(f"pub_default|{repo}")
        failed = [r for r in records if not r.get("ok") and r.get("repo") == repo and r.get("key") not in ok]
        out.append({"repo": repo, "model": entry["model"] or repo, "reference": ref, "rows": rows, "arch": arch,
                    "library": ok.get(f"pub_library|{repo}"), "default": default, "default_loads": _loads(default),
                    "default_memory": memory(_readings(default, records)),
                    "failed": [{"key": r["key"], "error": r.get("error", "")} for r in failed]})
    return out


def big_fit(file_bytes: int | None, arch: dict | None, context: int = 8192) -> tuple[int | None, int | None]:
    """(smallest memory size in GB that `snugllm fit` would call comfortable, bytes needed) at this context."""
    need = need_bytes({"bytes": file_bytes}, arch, context)
    return next((g for g in BIG_RAMS if need and need <= budget_bytes(g)), None), need


def _vs_ref(r: dict, ref: str | None) -> str:
    if r["is_ref"]:
        return "reference"
    if r["same_top"] is None:
        return "–"
    return f"{r['same_top']:.0f}% same next word as {ref} · KLD {r['kld']:.3f}" if r["kld"] is not None \
        else f"{r['same_top']:.0f}% same next word as {ref}"


def published_rows(p: dict) -> list[list[str]]:
    """One line per published file, then the library's default tag: plain text cells for HTML and Markdown."""
    def ollama(mem, *, chosen):
        u = mem["chosen"] if chosen else mem["at4k"]
        if chosen and u:
            return f"{used_text(u, flat=mem['flat'])} at {u['context']:,} tokens"
        return used_text(u)

    rows = []
    for r in p["rows"]:
        ram, need = big_fit(r["bytes"], p["arch"])
        failed = any(x["key"] == f"pub_ollama|{p['repo']}|{r['quant']}" for x in p["failed"])
        mem = r["memory"]
        rows.append([r["quant"], f"{gib(r['bytes'])} GiB", f"{ram} GB" if ram else "more than 128 GB",
                     f"{gib(need)} GiB" if need else "–", f"{gib(r['rss'])} GiB" if r["rss"] else "–",
                     ollama(mem, chosen=False) if r["ollama"] else "did not load" if failed else "–",
                     ollama(mem, chosen=True) if r["ollama"] else "did not load" if failed else "–",
                     f(r["tg"], 1), _vs_ref(r, p["reference"])])
    d = p["default"]
    if d:
        ram, need = big_fit(d.get("file_bytes"), p["arch"])
        mem = p["default_memory"]
        rows.append([f"ollama pull {d['tag']}", f"{gib(d.get('file_bytes'))} GiB", f"{ram} GB" if ram else "more than 128 GB",
                     f"{gib(need)} GiB" if need else "–", "not measured", ollama(mem, chosen=False),
                     ollama(mem, chosen=True), f(d.get("tg"), 1, ""), "not measured"])
    return rows


PUBLISHED_HEAD = ["Version", "File", "Smallest computer it fits (8K context)", "SnugLLM estimate at 8K",
                  "Measured by llama.cpp (short context)", "Ollama reported at 4K", "Ollama reported at the context it chose",
                  "Tokens/s", "Compared with the reference file"]
PUBLISHED_NOTE = ("These models are too big to convert from their 16-bit originals on the test computer, so they are "
                  "measured from the GGUF files published on Hugging Face. Quality is only compared with the larger "
                  "published file, not with the original model, so it is not graded like the models above. Tokens/s is "
                  "llama-bench for the files and Ollama's own reply for the library tag. Each model was loaded in Ollama "
                  "several times. For these big models Ollama's own memory figure is not always a measurement: it can "
                  "be smaller than the weights, or change between loads at the same context. So readings below 90% of "
                  "what llama.cpp measured for the same file are left out, and readings that disagree are shown as a range.")


def published_html(models: list[dict]) -> str:
    out = []
    for p in models:
        if not p["rows"] and not p["default"]:
            continue
        lib = p["library"] or {}
        sub = f"Ollama library default: {lib['default_tag']} ({lib.get('default_size') or '?'})" if lib.get("default_tag") else ""
        out.append(f"<h3>{e(short(p['model']))}</h3>" + (f'<p class="meta">{e(sub)}</p>' if sub else "")
                   + table(PUBLISHED_HEAD, published_rows(p)))
        if p["failed"]:
            out.append('<p class="meta">Failed: ' + "; ".join(e(f"{x['key']}: {x['error'][:160]}") for x in p["failed"]) + "</p>")
    return "".join(out)


def build(records: list[dict], m: Manifest, environment: dict, lock: dict, out_dir: Path, manifest_text: str = "",
          published_records: list[dict] = ()) -> dict:
    data = collect(records, m)
    agg = by_quant(data, m)
    calib = calibration(data, m)
    out_dir.mkdir(parents=True, exist_ok=True)
    measured = {r: d for r, d in data["models"].items() if d["measured"]}
    try:
        import snugllm.fit  # noqa: F401
        can_fit = True
    except ImportError:
        can_fit = False
    guide = quant_guide(measured, m)
    effects = settings_effects(measured, m)
    points = takeaways(measured, guide, effects, m)
    chip_name = environment.get("chip") or environment.get("machine") or "this computer"
    mem = environment.get("memory_bytes")
    where = f"{chip_name}" + (f", {mem / GIB:.0f} GB" if mem else "") + \
        (f", llama.cpp {environment['llama_cpp_tag']}" if environment.get("llama_cpp_tag") else "")
    progress = f"{len(measured)} of {len(m.models)} models measured"

    # ---- page
    all_packs = [p for d in data["models"].values() for p in d["packs"]]
    hero = headline(measured, guide, calib, all_packs, m)
    page = ['<p class="meta">SnugLLM benchmark</p><h1>Run bigger, faster models on the computer you already have</h1>',
            '<p class="lede">SnugLLM tells you which version of a model fits your memory, builds it, and loads it into '
            f'Ollama. This report measures what that gets you: {e(progress)} on {e(where)}, every number from a recorded '
            'measurement.</p>', headline_html(hero)]
    if data["failures"]:
        page.append(f'<div class="card alert"><b>{len(data["failures"])} step(s) failed.</b> '
                    'Those numbers are missing below; see “Steps that failed” at the end.</div>')
    if points:
        page.append('<div class="card"><h3 style="margin:.2rem 0">What the measurements say so far</h3><ul class="take">'
                    + "".join(f"<li>{e(p)}</li>" for p in points) + "</ul></div>")
    helps = snugllm_help(data, guide, calib, m)
    page += ["<h2>How SnugLLM gets you there</h2>",
             '<p class="lede">The sections below say what to run. These are the SnugLLM commands that get you there on '
             'your own computer, with what this run showed about each.</p>', help_html(helps)]
    legend = '<div class="legend">' + "".join(f'<span class="chip {c}">{e(n)}</span>' for _l, n, c in GRADES) + "</div>"
    mem = memory_rows(measured)
    if mem:
        page += ["<h2>The file size is not the memory you need</h2>",
                 '<p class="lede">Each model loaded in Ollama on this computer: first with no settings, as a plain '
                 '<code>ollama run</code> does, then at fixed contexts. Ollama chose the context itself, and the context '
                 'cache it needs can be several times the model. This is why a model that “should fit” does not. '
                 '<code>snugllm fit</code> counts it; the small print is its estimate.</p>', memory_html(mem),
                 '<p class="meta">Memory as Ollama reports it (/api/ps). Ollama may choose a different context on a '
                 'computer with less memory.</p>']
    if can_fit and any(d.get("library") for d in measured.values()):
        page += ["<h2>Plain ollama pull compared with SnugLLM’s pick</h2>",
                 '<p class="lede">What you get by pulling the default tag, against the version SnugLLM recommends for the '
                 'same memory, at 8K context.</p>', versus_html(measured), legend]
    big = collect_published(list(published_records), m) if can_fit else []
    if any(p["rows"] or p["default"] for p in big):
        page += ["<h2>The newest big models, from their published files</h2>",
                 f'<p class="lede">{e(PUBLISHED_NOTE)}</p>', published_html(big)]
    if can_fit and measured:
        tabs = []
        for c in CONTEXTS:
            checked = " checked" if c == 8192 else ""
            tabs.append(f'<input type="radio" name="ctx" id="ctx{c}"{checked}><label for="ctx{c}">{c // 1024}K context</label>')
        panels = "".join(f'<div class="panel p{c}">{matrix_html(measured, fit_matrix(measured, c))}</div>' for c in CONTEXTS)
        page += ["<h2>What fits on your computer</h2>",
                 '<p class="lede">Find your computer’s memory (RAM; on a Mac, unified memory) in the top row. Each cell is '
                 'the most faithful version of that model that fits with room left for your other apps, with its quality '
                 'and speed. ★ marks the largest model that fits at Good quality or better: usually the best place to '
                 'start. Context is how much text the model can keep in mind; longer context needs more memory.</p>',
                 f'<div class="tabs">{"".join(tabs)}{panels}</div>', legend,
                 '<p class="meta">PC with an NVIDIA graphics card? Its video memory changes the picture: run '
                 '<code>snugllm fit &lt;model&gt;</code> on that computer.</p>']
    if guide:
        page += ["<h2>Which quantization to choose</h2>",
                 '<p class="lede">Smaller files load in less memory and generate faster, but drift further from the original '
                 'model. Small models lose more, so the table splits them by size. Each cell is the median model in that group.</p>',
                 guide_html(guide), legend, f'<p class="meta">{e(GRADE_NOTE)}</p>']
        lib = library_html(measured, guide)
        if lib:
            page += ["<h3>Which of these the Ollama library has</h3>",
                     '<p class="lede">✓ = <code>ollama pull</code> can get it. <b>SnugLLM</b> = not in the library: '
                     '<code>snugllm build-gguf</code> makes it from the Hugging Face model.</p>', lib]
    if effects:
        page += ["<h2>Settings that change speed and memory</h2>",
                 f'<p class="lede">Each row changes one setting on {e(m.reference_quant)} and compares it with the default '
                 '(all layers on the GPU, flash attention on, 16-bit KV cache, empty conversation). Median across models; '
                 'the small print is the range.</p>', settings_html(effects)]
    if measured:
        page += ["<h2>Each model in detail</h2>",
                 '<p class="lede">Open a model to see every quantization side by side. Memory is estimated at 8K context.</p>']
        order = sorted(measured, key=lambda r: -(params(measured[r]) or 0))
        page += [model_html(r, measured[r], m, 8192) if can_fit else "" for r in order]

    # ---- appendix: every number, the method and the provenance
    env_rows = [[k, v if isinstance(v, str) else json.dumps(v)] for k, v in sorted(environment.items())]
    agg_head = ["Quant", "models", "size vs 16-bit", "bits/weight", "ΔPPL % (median)", "mean KLD (median)",
                "same top token % (median)", "gen speed vs 16-bit (median)", "models passing gate"]
    agg_rows = [[a["quant"], a["models"], f(a["ratio"], 3), f(a["bpw"], 2), f(a["dppl_pct"], 2), f(a["kld"], 4),
                 f(a["same_top"], 2), f(a["tg_vs_base"], 2, "×"), f"{a['passing']} of {a['models']}"] for a in agg]
    app = ["<h2>How to read this</h2><ul>" + "".join(f"<li>{e(t)}</li>" for t in METHOD) + "</ul>",
           "<h2>Results by quantization (median across models)</h2>" + table(agg_head, agg_rows)]
    md = ["# SnugLLM benchmark report\n", f"{progress} on {where}.\n",
          "## What SnugLLM gets you\n", "\n".join(f"- **{big}** {text}" for big, text in hero) + "\n"]
    if points:
        md += ["## What the results say so far\n", "\n".join(f"- {p}" for p in points) + "\n"]
    md += ["## How SnugLLM gets you there\n"] + [
        f"### {it['title']}\n\n{it['what']}\n\n```\n{it['command']}\n```\n"
        + (f"\n**Evidence from this run:** {it['evidence']}\n" if it["evidence"] else "")
        + (f"\n_{it['caveat']}_\n" if it["caveat"] else "") for it in helps]
    if mem:
        md += ["## The file size is not the memory you need\n",
               md_table(["Model", "File GiB", "Context Ollama chose", "Memory Ollama used GiB", "vs file", "SnugLLM estimate GiB",
                         "At 4K GiB", "At 32K GiB"],
                        [[f"{short(r['repo'])} {r['quant']}", gib(r["file"]),
                          f"{r['own']['context']:,}" if r["own"] and r["own"].get("context") else "–",
                          gib(r["own"]["size"]) if r["own"] else "–",
                          f"{r['own']['size'] / r['file']:.1f}×" if r["own"] and r["file"] else "–",
                          gib(r["own"].get("estimate")) if r["own"] else "–",
                          gib(r["at4k"]["size"]) if r["at4k"] else "–", gib(r["at32k"]["size"]) if r["at32k"] else "–"]
                         for r in mem])]
    if can_fit and any(d.get("library") for d in measured.values()):
        for g in (8, 16):
            vs = default_vs_pick(measured, g)
            if vs:
                md += [f"## {g} GB computer: plain ollama pull compared with SnugLLM's pick (8K context)\n",
                       md_table(["Model", "ollama pull", "What happens", "SnugLLM's pick"],
                                [[short(r["repo"]), (f"{r['default_tag']} ({r['default']['quant']})" if r.get("default")
                                                     else (r.get("default_tag") or "–")), r["verdict"],
                                  (f"{r['pick']['quant']} – {grade(r['pick']['kld'])[0]}"
                                   + (" (only with SnugLLM)" if only_snugllm(measured[r["repo"]], r["pick"]["quant"]) else ""))
                                  if r["pick"] else "nothing fits"] for r in vs])]
    for pb in big:
        if pb["rows"] or pb["default"]:
            md += [f"## {short(pb['model'])} (from its published files)\n", PUBLISHED_NOTE + "\n",
                   md_table(PUBLISHED_HEAD, published_rows(pb))]
    if can_fit and measured:
        mx = fit_matrix(measured, 8192)
        rows = [[short(r) + f" ({fmt_params(params(measured[r]))})"]
                + [(f"{c['quant']} – {grade(c['kld'])[0]}" + (" ★" if mx["star"][g] == r else "")) if (c := mx["cells"][r][g])
                   else empty_cell(measured[r], 8192) for g in RAM_SIZES] for r in mx["order"]]
        md += ["## What fits on your computer (8K context)\n",
               "Most faithful version that fits with room for other apps. ★ = largest model at Good quality or better.\n",
               md_table(["Model", *[f"{g} GB" for g in RAM_SIZES]], rows)]
    if guide:
        md += ["## Which quantization to choose (median model per size group)\n",
               md_table(["Quant", "size vs 16-bit", "speed vs 16-bit", *[f"models {n}" for n, _l, _h in SIZE_GROUPS]],
                        [[q["quant"], f(q["ratio"] and q["ratio"] * 100, 0, "%"), f(q["tg_vs_base"], 1, "×"),
                          *[(f"{grade(g['kld'])[0]} ({g['same_top']:.0f}% same word)" if g["kld"] is not None and g["same_top"]
                             else "–") for g in q["groups"].values()]] for q in best_first(guide)]),
               GRADE_NOTE + "\n"]
    if effects:
        md += ["## Settings that change speed and memory\n",
               md_table(["Change", "How you set it", "Generation speed", "Prompt speed", "Memory"],
                        [[x["name"], x["ollama"], pct(x["tg"]), pct(x["pp"]), x["memory"]] for x in effects])]
    md += ["## How to read this\n", "\n".join(f"- {t}" for t in METHOD) + "\n", "## Environment\n",
           md_table(["field", "value"], env_rows), "## Results by quantization (median across models)\n",
           md_table(agg_head, agg_rows)]
    for repo, d in measured.items():
        rec = d["recommended"]
        verdict = (f"Smallest quantization inside the manifest gate: {rec}." if rec else
                   "No quantization stayed inside the manifest gate (or its quality was not measured).")
        md += [f"\n## {repo}\n", f"{verdict}\n", md_table(MODEL_HEAD, model_rows(d["rows"]))]
        app += [f"<h3>{e(repo)}</h3><p>{e(verdict)} 16-bit perplexity: {f(d['base_ppl'], 3)}.</p>",
                table(MODEL_HEAD, model_rows(d["rows"]))]
        if d["sweeps"]:
            sw = sweep_rows(m, d)
            head = ["changed", "prompt tok/s", "generate tok/s", "gen speed vs baseline"]
            md += [f"\nSettings sweep on {m.reference_quant} (one change at a time):\n", md_table(head, sw)]
            app += [f"<p>Settings sweep on {e(m.reference_quant)}</p>", table(head, sw)]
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
        app += ["<h2>Lossless packing</h2>", f"<p>{e(note)}</p>", table(head, rows)]
    loads = [[repo, d["ollama"]["quant"], d["ollama"]["ollama_version"], d["ollama"]["tag"], f(d["ollama"].get("tg"), 1),
              d["ollama"]["reply"]] for repo, d in data["models"].items() if d["ollama"]]
    if loads:
        head = ["model", "quant", "Ollama", "tag", "generate tok/s", "reply"]
        md += ["\n## Loaded in Ollama\n", md_table(head, loads)]
        app += ["<h2>Loaded in Ollama</h2>", table(head, loads)]
    if calib:
        ratios = [c["ratio"] for c in calib]
        note = (f"Measured peak memory over the prediction: median {statistics.median(ratios):.2f}, "
                f"range {min(ratios):.2f} to {max(ratios):.2f} across {len(calib)} files.")
        rows = [[c["repo"], c["quant"], gib(c["predicted"]), gib(c["measured"]), f(c["ratio"], 2)] for c in calib]
        md += ["\n## SnugLLM fit calibration\n", note + "\n", md_table(["model", "quant", "predicted GiB", "measured GiB", "ratio"], rows)]
        app += ["<h2>SnugLLM fit calibration</h2>", f"<p>{e(note)}</p>",
                table(["model", "quant", "predicted GiB", "measured GiB", "ratio"], rows)]
    if data["failures"]:
        rows = [[r.get("key", ""), (r.get("error") or "")[:240]] for r in data["failures"]]
        md += ["\n## Steps that failed\n", md_table(["step", "error"], rows)]
        app += ["<h2>Steps that failed</h2>", table(["step", "error"], rows)]
    app += ["<h2>Environment</h2>" + table(["field", "value"], env_rows)]
    pins = [[repo, v.get("revision", "")] for repo, v in sorted(lock.items()) if isinstance(v, dict) and "revision" in v]
    if pins:
        md += ["\n## Model revisions\n", md_table(["repo", "revision"], pins)]
        app += ["<h2>Model revisions</h2>", table(["repo", "revision"], pins)]
    if manifest_text:
        md += ["\n## Manifest\n", "```yaml\n" + manifest_text + "\n```\n"]
        app += [f"<h2>Manifest</h2><pre>{e(manifest_text)}</pre>"]
    page.append('<h2>All numbers, method and sources</h2><details class="appendix"><summary>'
                'Show every measurement, how they were taken, and exactly what was run</summary>' + "".join(app) + "</details>")

    (out_dir / "report.html").write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>SnugLLM benchmark report</title><style>{CSS}</style><body>{''.join(page)}</body></html>\n", encoding="utf-8")
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"by_quant": agg, "models": {
        r: {"recommended": d["recommended"], "rows": [{k: v for k, v in x.items() if k != "arch"} for x in d["rows"]]}
        for r, d in measured.items()}}, indent=2, sort_keys=True), encoding="utf-8")
    return {"models": len(measured), "failures": len(data["failures"]), "calibration_files": len(calib)}
