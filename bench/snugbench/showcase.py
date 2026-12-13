"""The public showcase: one page that shows a reader what SnugLLM gets them, built only from recorded measurements.

Every figure on the page is computed here from results/jobs.jsonl by the same functions as the full report. A
section whose measurements are missing is left out rather than filled in. Text reaches the page as JSON and is
written with textContent, so nothing recorded can become markup."""
from __future__ import annotations

import json
from pathlib import Path

from . import how_it_works, report as R
from .manifest import Manifest

RAMS = (8, 16, 24, 32)
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072)
MEASURED_UP_TO = 32768  # Ollama's real memory was measured up to here; longer contexts are SnugLLM's estimate


def _commands(repo: str, d: dict, quant: str) -> list[str]:
    lib = d.get("library") or {}
    tag = ((lib.get("tags") or {}).get(quant) or {}).get("tag")
    if not tag and lib.get("default_quant") == quant and lib.get("default_is_this_release"):
        tag = lib.get("default_tag")
    if tag:
        return [f"ollama run {tag}"]
    return [f"snugllm download {repo}", f"snugllm build-gguf {repo} --quant {quant}"]


def _option(repo: str, d: dict, row: dict, ram: int, ctx: int) -> dict:
    from snugllm import fit
    arch = d["arch"]
    eff = min(ctx, arch["max_context"]) if arch and arch.get("max_context") else ctx
    kv = fit.kv_cache_bytes(arch, eff)
    need = R.need_bytes(row, arch, ctx)
    name, css = R.grade(row["kld"])
    return {"repo": repo, "model": R.short(repo), "params": R.fmt_params(R.params(d)), "quant": row["quant"],
            "grade": name, "css": css, "same_top": row.get("same_top"), "tg": row.get("tg"),
            "weights": row["bytes"] / R.GIB, "kv": (kv or 0) / R.GIB, "overhead": (need - row["bytes"] - (kv or 0)) / R.GIB,
            "need": need / R.GIB, "context": eff, "only": R.only_snugllm(d, row["quant"]),
            "commands": _commands(repo, d, row["quant"])}


def payload(records: list[dict], m: Manifest, environment: dict, published_records=()) -> dict:
    data = R.collect(records, m)
    measured = {r: d for r, d in data["models"].items() if d["measured"]}
    guide = R.quant_guide(measured, m)
    calib = R.calibration(data, m)
    packs = [p for d in data["models"].values() for p in d["packs"]]
    mem = environment.get("memory_bytes")
    out = {"measured": len(measured), "total": len(m.models),
           "machine": (environment.get("chip") or "this computer") + (f", {mem / R.GIB:.0f} GB" if mem else ""),
           "llama": environment.get("llama_cpp_tag"), "proof": [], "picks": {}, "ladder": [], "memory": [],
           "versus": [], "library": None, "ollama_ok": 0, "big": [], "short": {}, "measured_up_to": MEASURED_UP_TO}
    out["proof"] = [{"big": b, "text": t} for b, t in R.headline(measured, guide, calib, packs, m)]
    # what fits, best first, for each memory size and context
    for ctx in CONTEXTS:
        mx = R.fit_matrix(measured, ctx)
        per = {}
        for ram in RAMS:
            opts = [_option(repo, measured[repo], mx["cells"][repo][ram], ram, ctx)
                    for repo in mx["order"] if mx["cells"][repo][ram]]
            good = [o for o in opts if R.grade_rank(o["grade"]) <= R.grade_rank("Good")]
            rest = [o for o in opts if o not in good]
            per[str(ram)] = {"options": (good + rest)[:6], "budget": R.budget_bytes(ram) / R.GIB}
        out["picks"][str(ctx)] = per
        out["short"][str(ctx)] = sorted(R.short(r) for r, d in measured.items() if R.too_short(d, ctx))
    ratios = [x["size"] / x["estimate"] for d in measured.values() for x in ((d.get("memory") or {}).get("loads") or [])
              if x.get("size") and x.get("estimate")]
    out["used_vs_estimate"] = max(ratios) if ratios else None  # largest share of the estimate Ollama really used
    # the quantization ladder: median over models
    for q in R.best_first(guide):
        tops = [g["same_top"] for g in q["groups"].values() if g["same_top"]]
        if q["kld"] is None or not q["ratio"]:
            continue
        name, css = R.grade(q["kld"])
        out["ladder"].append({"quant": q["quant"], "size": q["ratio"] * 100, "speed": q["tg_vs_base"],
                              "same_top": sum(tops) / len(tops) if tops else None, "grade": name, "css": css})
    # memory Ollama really used
    for r in R.memory_rows(measured)[:6]:
        own = r["own"]
        if own and r["file"]:
            out["memory"].append({"model": R.short(r["repo"]), "file": r["file"] / R.GIB, "used": own["size"] / R.GIB,
                                  "context": own.get("context"), "estimate": (own.get("estimate") or 0) / R.GIB})
    # plain pull against SnugLLM's pick on an 8 GB computer
    for r in R.default_vs_pick(measured, 8):
        if r["kind"] in ("rescue", "better", "only", "other") and r["pick"]:
            p = r["pick"]
            out["versus"].append({"model": R.short(r["repo"]), "pull": r.get("default_tag"),
                                  "pull_quant": (r.get("default") or {}).get("quant"),
                                  "pull_grade": R.grade((r.get("default") or {}).get("kld"))[0] if r.get("default") else None,
                                  "verdict": r["verdict"], "kind": r["kind"], "quant": p["quant"],
                                  "grade": R.grade(p["kld"])[0], "css": R.grade(p["kld"])[1],
                                  "only": R.only_snugllm(measured[r["repo"]], p["quant"])})
    # the library: how many best-fit versions only SnugLLM can make
    picks = {(repo, c["quant"]) for ctx in (8192,) for repo, row in R.fit_matrix(measured, ctx)["cells"].items()
             for c in row.values() if c and R.in_library(measured[repo], c["quant"]) is not None}
    if picks:
        only = sorted({q for repo, q in picks if R.only_snugllm(measured[repo], q)})
        out["library"] = {"picks": len(picks), "only": sum(1 for x in picks if R.only_snugllm(measured[x[0]], x[1])),
                          "quants": only,
                          "absent": [R.short(r) for r, d in measured.items()
                                     if d.get("library") and not d["library"].get("in_library")]}
    out["ollama_ok"] = sum(1 for d in measured.values() if d.get("ollama"))
    out["big"] = _big(R.collect_published(list(published_records), m))
    return out


def _big(models: list[dict]) -> list[dict]:
    """The newest big models, from their published files: what each version needs and what Ollama really used."""
    out = []
    for p in models:
        def entry(label, size, mem, tg, extra=None):
            ram, need = R.big_fit(size, p["arch"])
            u = mem["chosen"] if not mem["flat"] else None  # a figure that ignores the context is not shown
            ok = u and u["low"]
            return {"label": label, "file": (size or 0) / R.GIB, "ram": ram, "need": (need or 0) / R.GIB,
                    "used": (u["low"] if u["varies"] else u["high"]) / R.GIB if ok else None, "used_high": u["high"] / R.GIB if ok and u["varies"] else None,
                    "context": u["context"] if ok else None, "tg": tg, **(extra or {})}
        rows = [entry(r["quant"], r["bytes"], r["memory"], r["tg"],
                      {"same_top": r["same_top"], "ref": None if r["is_ref"] else p["reference"], "is_ref": r["is_ref"],
                       "measured": r["rss"] / R.GIB if r["rss"] else None})
                for r in p["rows"] if r["bytes"]]
        d = p["default"]
        pull = entry(f"ollama pull {d['tag']}", d.get("file_bytes"), p["default_memory"], d.get("tg")) if d else None
        if rows or pull:
            out.append({"model": R.short(p["model"]), "rows": rows, "pull": pull})
    return out


GOOGLE_FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
                '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
                '<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600'
                '&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">')
# The weights the project site ships (scripts/build_model_pages.py copies them to fonts/).
SITE_FONTS = "<style>" + "".join(
    f'@font-face{{font-family:"IBM Plex {fam}";font-weight:{w};font-display:swap;'
    f'src:url(fonts/ibm-plex-{fam.lower()}-latin-{w}-normal.woff2) format("woff2")}}'
    for fam, w in (("Sans", 400), ("Sans", 600), ("Mono", 400), ("Mono", 500))) + "</style>"


def build(records: list[dict], m: Manifest, environment: dict, out: Path, *, site: bool = False,
          published_records=()) -> dict:
    """site=True: the home page of the project site, with the site's own fonts (no request to Google) and a link
    to its model pages. Otherwise a page that stands alone."""
    data = payload(records, m, environment, published_records)
    text = json.dumps(data, sort_keys=True).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    page = (PAGE.replace("__FONTS__", SITE_FONTS if site else GOOGLE_FONTS)
            .replace("__NAV__", '<a href="#how-it-works">How it works</a><a href="models/">Models</a>' if site else '<a href="#how-it-works">How it works</a>')
            .replace("__FOOTNAV__", '<a href="./">Home</a> · <a href="#how-it-works">How SnugLLM works</a> · <a href="models/">All models</a> · ' if site else "")
            .replace("__HOW__", how_it_works.section())
            .replace("__DATA__", text))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return {"models": data["measured"], "proof": len(data["proof"])}


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>SnugLLM: the best model your computer can hold</title>
<meta name="claude:search" content="A product page for SnugLLM, a command-line tool that picks, builds and checks local AI models for Ollama so they fit a computer's memory. Pick a memory size to see the model that fits, with its quality, speed and the command to run it. Every figure comes from a recorded benchmark. Also: landing page, local LLM fit checker, quantization guide.">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='3' fill='%23FFC72C'/%3E%3Crect x='6.5' y='6.5' width='19' height='19' fill='none' stroke='%23111315' stroke-width='2.5'/%3E%3Crect x='11' y='11' width='10' height='10' fill='%23111315'/%3E%3C/svg%3E">
__FONTS__
<style>
:root{color-scheme:light dark;--bg:light-dark(#f6f6f4,#0e1012);--card:light-dark(#ffffff,#17191c);--ink:light-dark(#111315,#eceeea);
--mute:light-dark(#5b636b,#a3aab1);--line:light-dark(#dadcd8,#2a2e33);--tape:#ffc72c;--night:#111315;--soft:light-dark(#fff3cc,#2b2410);
--g1:#2fcf86;--g2:#8ee6a8;--g3:#c9f2d3;--g4:#d9dcdf;--g5:#ffb27a;--g6:#ff8178;--qink:#0f1412}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:72px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;overflow-x:clip}
code,pre,.mono{font-family:"IBM Plex Mono",ui-monospace,Menlo,monospace}
pre,.scroll{overflow-x:auto}code{overflow-wrap:anywhere}
.band{padding-block:clamp(32px,5vw,72px);padding-inline:max(5vw,16px)}
.wrap{max-width:1240px;margin:0 auto}
h1{font-size:clamp(34px,5.4vw,56px);line-height:1.04;margin:0 0 14px;font-weight:700;letter-spacing:-.01em}
h2{font-size:clamp(26px,3.4vw,38px);line-height:1.08;margin:0 0 10px;font-weight:700}
h3{font-size:18px;margin:0 0 6px}
p{margin:0 0 12px;max-width:68ch}
.lede{font-size:18px;color:var(--mute)}
/* hero */
.hero{background:var(--night);color:#f3f3f0}
.hero .lede{color:#c9cdc8}
.top{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:clamp(24px,4vw,48px);flex-wrap:wrap}
.logo{font-weight:700;font-size:20px;display:flex;align-items:center;gap:10px;text-decoration:none}
.mark{width:34px;height:34px;flex:none;display:block}footer .mark{width:28px;height:28px}
.top a{color:#f3f3f0}.links{display:flex;gap:20px}.top .links a:hover,.top .links a[aria-current]{color:var(--tape)}
.grid{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,6fr);gap:clamp(24px,4vw,56px);align-items:start}
@media(max-width:900px){.grid{grid-template-columns:minmax(0,1fr)}}
.install{display:flex;align-items:center;gap:10px;background:#1d2024;border:1px solid #33373c;border-radius:10px;padding:10px 12px;margin-top:18px;max-width:420px}
.install code{flex:1;font-size:16px;color:var(--tape)}
button{font:inherit;cursor:pointer}
.copy{background:var(--tape);color:#111315;border:0;border-radius:8px;padding:8px 14px;min-height:40px;font-weight:600}
.copy:focus-visible,.seg button:focus-visible{outline:3px solid #fff;outline-offset:2px}
.panel{background:#191c1f;border:1px solid #2c3035;border-radius:16px;padding:clamp(16px,2.4vw,26px)}
.ask{font-size:14px;color:#c9cdc8;margin-bottom:8px}
.seg{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:14px}
.seg button{min-height:44px;min-width:64px;padding:8px 16px;border-radius:999px;border:1px solid #3a3f45;background:transparent;color:#f3f3f0;font-weight:600}
.seg button[aria-pressed=true]{background:var(--tape);color:#111315;border-color:var(--tape)}
.pick{border-top:1px solid #2c3035;padding-top:16px;margin-top:4px}
.pick .name{font-size:clamp(28px,3.6vw,40px);font-weight:700;line-height:1.05}
.pick .name small{font-size:16px;color:#a9aea9;font-weight:500;margin-left:8px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 14px}
.chip{display:inline-flex;align-items:center;gap:6px;border-radius:999px;padding:4px 12px;font-size:14px;font-weight:600;background:#2a2e33;color:#f3f3f0}
.g1{--q:var(--g1)}.g2{--q:var(--g2)}.g3{--q:var(--g3)}.g4{--q:var(--g4)}.g5{--q:var(--g5)}.g6{--q:var(--g6)}
.chip.q,.q{background:var(--q);color:var(--qink)}
.chip.only{background:var(--tape);color:#111315}
.bar{display:flex;height:34px;border-radius:8px;overflow:hidden;background:#2a2e33;margin:6px 0 6px}
.bar span{display:block;height:100%}
.w{background:var(--tape)}.k{background:#ff7a45}.o{background:#a7adb4}.f{background:transparent;box-shadow:inset 0 0 0 2px #4a5057}
.bar{background:#24282c}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;color:#c9cdc8}
.legend b{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.cmd{background:#0b0c0e;border-radius:10px;padding:10px 12px;margin-top:14px;display:flex;gap:10px;align-items:flex-start}
.cmd pre{margin:0;flex:1;color:#e9ece6;font-size:14px;line-height:1.6;white-space:pre-wrap}
.alts{margin-top:14px;font-size:14px;color:#c9cdc8}
.alts button{background:none;border:0;color:#f3f3f0;text-decoration:underline;text-decoration-color:#6b7178;padding:6px 4px;min-height:36px}
.note{font-size:13px;color:#a3aab1;margin-top:10px}
/* proof */
.proof{background:var(--tape);color:#111315}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr));gap:clamp(16px,3vw,36px)}
.fig b{display:block;font-size:clamp(28px,3.4vw,40px);line-height:1.05;font-weight:700;margin-bottom:8px}
.fig span{font-size:15px;display:block;max-width:34ch}
/* lower bands */
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:16px;margin-top:22px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px}
.big{font-size:clamp(30px,3.6vw,44px);font-weight:700;line-height:1.05}
.rows{display:grid;gap:10px;margin-top:18px}
.row{display:grid;grid-template-columns:minmax(0,9rem) minmax(0,1fr);gap:12px;align-items:center}
.track{position:relative;height:30px;background:var(--line);border-radius:6px}
.track span{position:absolute;left:0;top:0;bottom:0;border-radius:6px}
.track .file{background:var(--ink)}.track .used{background:#ff8a3d;opacity:.9}
.track em{position:absolute;right:8px;top:4px;font-style:normal;font-size:13px;font-weight:600}
.lbl{font-weight:600;font-size:15px}.lbl small{display:block;color:var(--mute);font-weight:400;font-size:13px}
.vs{display:grid;gap:12px;margin-top:20px}
.vrow{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.3fr) minmax(0,1fr);gap:12px;align-items:center;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
@media(max-width:700px){.vrow{grid-template-columns:minmax(0,1fr)}}
.bigs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:16px;margin-top:20px}
.bigm h3{margin:0 0 10px}
.bline{display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:10px 0;border-top:1px solid var(--line)}
.bline b{min-width:7.5em}
.bline.pull b{color:var(--mute)}
.vrow .was{color:var(--mute)}.vrow .why{font-weight:600}.vrow .now b{font-size:18px}
.tag{display:inline-block;font-size:12.5px;font-weight:700;border-radius:4px;padding:1px 7px;background:var(--tape);color:#111315;margin-left:6px}
span.q{display:inline-block;border-radius:999px;padding:1px 10px;font-size:13px;font-weight:600;white-space:nowrap}
.ladder{display:grid;gap:8px;margin-top:20px}
.lrow{display:grid;grid-template-columns:5.5rem minmax(0,1fr) 11rem;gap:14px;align-items:center}
.lrow .track{height:30px;background:light-dark(#e7e8e4,#202327)}.lrow .track span{background:var(--q)}
.lrow .track em{color:var(--qink);left:10px;right:auto;top:5px;white-space:nowrap}
.lrow .gl{font-size:14px;white-space:nowrap}.lrow .gl b{display:inline-block;width:10px;height:10px;border-radius:50%;background:var(--q);margin-right:8px}
.scale{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}
@media(max-width:600px){.lrow{grid-template-columns:4.5rem minmax(0,1fr)}.lrow .gl{grid-column:2}}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:16px;margin-top:22px}
.step .n{display:inline-grid;place-items:center;width:34px;height:34px;border-radius:50%;background:var(--tape);color:#111315;font-weight:700;margin-bottom:10px}
.step pre{background:var(--night);color:#e9ece6;border-radius:8px;padding:10px 12px;font-size:13.5px;margin:10px 0 0}
.honest{background:var(--card);border-top:1px solid var(--line)}
.honest ul{margin:10px 0 0;padding-left:20px;max-width:72ch}.honest li{margin:6px 0}
footer{background:var(--night);color:#c9cdc8;padding:34px 0 28px}
footer a{color:var(--tape)}
.frow{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:18px}
.fbrand{display:flex;align-items:center;gap:12px;text-decoration:none;color:#fff}
.fbrand b{display:block;font-size:17px}.fbrand small{display:block;color:#a3aab1;font-size:13.5px}
.fbrand:hover b{color:var(--tape)}
.factions{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
.fstar{display:flex;align-items:center;gap:10px;text-decoration:none;color:#c9cdc8;font-size:14px}
.fpill{display:inline-flex;align-items:center;gap:6px;background:var(--tape);color:#111315;font-weight:600;border-radius:999px;padding:7px 14px;min-height:36px}
.fpill svg{width:15px;height:15px}.fstar:hover .fpill{background:#ffd75e}
.fmenu{position:relative}
.fmenu summary{list-style:none;cursor:pointer;border:1px solid #3a3f45;border-radius:999px;padding:7px 16px;min-height:36px;display:inline-flex;align-items:center;color:#e9ece6;font-weight:600;font-size:14px}
.fmenu summary::-webkit-details-marker{display:none}.fmenu summary:hover,.fmenu[open] summary{border-color:var(--tape)}
.fpop{position:absolute;right:0;bottom:calc(100% + 8px);width:270px;background:#1b1e22;border:1px solid #3a3f45;border-radius:12px;padding:6px;box-shadow:0 12px 30px rgba(0,0,0,.45);z-index:5}
.fpop a{display:block;padding:9px 11px;border-radius:8px;text-decoration:none;color:#e9ece6}
.fpop a:hover,.fpop a:focus-visible{background:#2a2e33}.fpop b{display:block;font-size:14px}.fpop span{display:block;font-size:12.5px;color:#a3aab1}
.fsmall{margin:22px 0 0;padding-top:16px;border-top:1px solid #2a2e33;font-size:13.5px;color:#a3aab1}
@media(max-width:600px){.fprompt{display:none}.fpop{right:auto;left:0}}
@media(prefers-reduced-motion:no-preference){.bar span,.track span{transition:width .35s ease}}
</style></head><body>

<header class="band hero"><div class="wrap">
  <!--site:header--><div class="top"><a class="logo" href="./"><svg class="mark" viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="3" fill="#FFC72C"/><rect x="6.5" y="6.5" width="19" height="19" fill="none" stroke="#111315" stroke-width="2.5"/><rect x="11" y="11" width="10" height="10" fill="#111315"/></svg>SnugLLM</a><nav class="links" aria-label="Site">__NAV__<a href="https://github.com/snugllm/snugllm">GitHub</a></nav></div><!--/site:header-->
  <div class="grid">
    <div>
      <h1>Run the best AI model your computer can hold.</h1>
      <p class="lede">Pull a model blind and it may not fit, or it may be weaker than your computer could run.
      SnugLLM works it out first. It finds the version that fits your memory, builds it when Ollama's library
      does not have it, and tells you how good and how fast it will be.</p>
      <div class="install"><code id="inst">pipx install snugllm</code><button class="copy" data-copy="inst" type="button">Copy</button></div>
      <p class="note" id="basis"></p>
    </div>
    <div class="panel" aria-live="polite">
      <div class="ask">How much memory does your computer have?</div>
      <div class="seg" id="rams" role="group" aria-label="Computer memory"></div>
      <div class="ask">How much text should the model keep in mind?</div>
      <div class="seg" id="ctxs" role="group" aria-label="Context length"></div>
      <div class="pick" id="pick"></div>
    </div>
  </div>
</div></header>

<section class="band proof" id="proof-band"><div class="wrap"><div class="figs" id="proof"></div></div></section>

<section class="band" id="mem-band"><div class="wrap">
  <h2>The file size is not the memory you need.</h2>
  <p class="lede">Ollama picks how much context to load, and that context needs memory of its own, often more
  than the model. This is why a model that should fit does not. SnugLLM counts it before you download.</p>
  <div class="rows" id="mem"></div>
  <p class="note" style="color:var(--mute)">Black: the model file. Orange: what Ollama actually used after loading it with no settings, as reported by Ollama itself.</p>
</div></section>

<section class="band" id="vs-band"><div class="wrap">
  <h2>On an 8 GB computer, the default pull is often the wrong one.</h2>
  <p class="lede">What a plain <code>ollama pull</code> gets you, and what SnugLLM picks for the same memory.</p>
  <div class="vs" id="vs"></div>
</div></section>

<section class="band" id="big-band"><div class="wrap">
  <h2>The newest big models, measured before you download 30 GB.</h2>
  <p class="lede">Big new models come as several versions of 15 to 50 GB each. SnugLLM tells you which one your
  computer can hold, and here is what each needed when Ollama really loaded it.</p>
  <div class="bigs" id="big"></div>
  <p class="note" style="color:var(--mute)">Measured from the files published on Hugging Face; too big to convert on the
  test Mac, so quality is compared with the larger published file rather than the original model. Each was loaded in
  Ollama several times: where its memory figure changed between loads the range is shown, and where it was smaller
  than the weights themselves, llama.cpp's own measurement is shown instead.</p>
</div></section>

<section class="band" id="lib-band"><div class="wrap">
  <div class="cards">
    <div class="card"><div class="big" id="lib-big"></div><p id="lib-text"></p></div>
    <div class="card"><h3>One command builds it</h3><p>SnugLLM turns the original model from Hugging Face into the
    exact version you need and adds it to Ollama, with the same pinned llama.cpp used to measure this page.</p>
    <pre class="mono" style="background:var(--night);color:#e9ece6;border-radius:8px;padding:10px 12px;font-size:13.5px">snugllm download Qwen/Qwen3-4B
snugllm build-gguf Qwen/Qwen3-4B --quant Q6_K</pre></div>
  </div>
</div></section>

<section class="band" id="ladder-band"><div class="wrap">
  <h2>Smaller is faster, until quality falls off a cliff.</h2>
  <p class="lede">Each version as a share of the original's size, with how often it still picks the same next word
  as the original. SnugLLM stops before the cliff.</p>
  <div class="ladder" id="ladder"></div>
  <div class="scale" id="scale" aria-label="Quality scale"></div>
</div></section>

<section class="band" id="how-it-works"><div class="wrap">
  <h2>Three commands, no guessing.</h2>
  <p class="lede">SnugLLM measures your computer, finds the largest version of a model that fits, gets it into Ollama, building it first if nobody has published a ready file, and checks how much memory it really used.</p>
  __HOW__
  <div class="steps">
    <div class="card step"><div class="n">1</div><h3>See what fits</h3><p>Every version of a model, with the memory it needs on your computer, or on one you are buying.</p><pre>snugllm fit qwen3
snugllm fit qwen3 --ram 8 --os windows</pre></div>
    <div class="card step"><div class="n">2</div><h3>Build the right one</h3><p>Any of 11 versions from the original weights, added straight to Ollama.</p><pre>snugllm build-gguf Qwen/Qwen3-4B --quant Q5_K_M</pre></div>
    <div class="card step"><div class="n">3</div><h3>Check it for real</h3><p>Compare the estimate with what Ollama used, and share the result if you like. Nothing is sent unless you submit it.</p><pre>snugllm fit-report qwen3:4b</pre></div>
  </div>
</div></section>

<section class="band honest"><div class="wrap">
  <h2>Measured, not claimed.</h2>
  <p id="method"></p>
  <ul>
    <li>Quality means how closely each version follows its own full-size original on the same text. It shows what shrinking costs a model, not how smart the model is.</li>
    <li>Speeds come from one computer. Slower computers are slower, but the options usually compare the same way.</li>
    <li>“Fits” leaves a quarter of memory (at least 2 GB) for your system and apps, plus 10% spare: the same rule as <code>snugllm fit</code>.</li>
    <li>The shrinking itself is llama.cpp's work. SnugLLM's job is choosing the right version, building it and checking it.</li>
  </ul>
</div></section>

<!--site:footer--><footer class="foot" aria-label="About SnugLLM, feedback and support"><div class="wrap">
  <div class="frow">
    <a class="fbrand" href="https://github.com/snugllm/snugllm"><svg class="mark" viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="3" fill="#FFC72C"/><rect x="6.5" y="6.5" width="19" height="19" fill="none" stroke="#111315" stroke-width="2.5"/><rect x="11" y="11" width="10" height="10" fill="#111315"/></svg>
      <span><b>SnugLLM</b><small>The right local model for the computer you have.</small></span></a>
    <div class="factions">
      <a class="fstar" href="https://github.com/snugllm/snugllm" aria-label="Star SnugLLM on GitHub"><span class="fprompt">If SnugLLM helped you</span><span class="fpill"><svg viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M8 .8l2.2 4.6 5 .7-3.6 3.5.9 5L8 12.2 3.5 14.6l.9-5L.8 6.1l5-.7z"/></svg>Star on GitHub</span></a>
      <details class="fmenu">
        <summary>Feedback</summary>
        <div class="fpop" role="menu" aria-label="Feedback">
          <a role="menuitem" href="https://github.com/snugllm/snugllm/issues/new?template=fit_report.yml"><b>Share a fit result</b><span>Did a model fit as SnugLLM said?</span></a>
          <a role="menuitem" href="https://github.com/snugllm/snugllm/issues/new?template=model_request.yml"><b>Ask for a model</b><span>A model you want measured</span></a>
          <a role="menuitem" href="https://github.com/snugllm/snugllm/issues/new?template=bug_report.yml"><b>Report a bug</b><span>Something did not work</span></a>
        </div>
      </details>
    </div>
  </div>
  <p class="fsmall">Free and open source (MIT) · Windows, macOS and Linux · __FOOTNAV__<a href="https://github.com/snugllm/snugllm">Source and documentation</a> · <a href="https://pypi.org/project/snugllm/">PyPI</a></p>
</div></footer><!--/site:footer-->

<script>
{
const D = __DATA__;
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };
const gb = x => (x >= 10 ? x.toFixed(0) : x.toFixed(1)) + ' GB';
const state = {ram: '8', ctx: '8192', i: 0};

$('basis').textContent = `Every figure on this page was measured: ${D.measured} of ${D.total} models so far, on ${D.machine}` +
  (D.llama ? ` with llama.cpp ${D.llama}.` : '.');
$('method').textContent = `Each model was converted from its original weights to 11 versions, then every version was run: speed with llama-bench, ` +
  `quality against its own full-size original with llama-perplexity, and ${D.ollama_ok} models were loaded and answered in Ollama. ` +
  `${D.measured} of ${D.total} models measured so far, on ${D.machine}.`;

function seg(id, values, label, key) {
  const box = $(id); box.replaceChildren();
  for (const v of values) {
    const b = el('button', null, label(v)); b.type = 'button';
    b.setAttribute('aria-pressed', String(state[key] === v));
    b.addEventListener('click', () => { state[key] = v; state.i = 0; render(); });
    box.append(b);
  }
}

function render() {
  seg('rams', Object.keys(D.picks['8192']), v => v + ' GB', 'ram');
  seg('ctxs', Object.keys(D.picks), v => (v / 1024) + 'K context', 'ctx');
  const slot = D.picks[state.ctx][state.ram], box = $('pick'); box.replaceChildren();
  const short = (D.short || {})[state.ctx] || [];
  const shortNote = () => { if (short.length) box.append(el('p', 'note', `Not shown: ${short.length} model${short.length > 1 ? 's' : ''} that cannot read ${(+state.ctx / 1024)}K tokens at once (${short.slice(0, 5).join(', ')}${short.length > 5 ? ` and ${short.length - 5} more` : ''}).`)); };
  if (!slot || !slot.options.length) { box.append(el('p', null, 'Nothing measured so far fits this much memory at this context.')); shortNote(); return; }
  const o = slot.options[Math.min(state.i, slot.options.length - 1)], ram = +state.ram;
  const name = el('div', 'name', o.model); name.append(el('small', null, `${o.params} · ${o.quant}`)); box.append(name);
  const chips = el('div', 'chips');
  chips.append(el('span', 'chip q ' + o.css, `Quality: ${o.grade}`));
  if (o.same_top) chips.append(el('span', 'chip', `Same next word as the original ${o.same_top.toFixed(0)}% of the time`));
  if (o.tg) chips.append(el('span', 'chip', `${o.tg.toFixed(0)} tokens/s on the test Mac`));
  if (o.only) chips.append(el('span', 'chip only', 'Not in Ollama’s library: SnugLLM builds it'));
  box.append(chips);
  const bar = el('div', 'bar'); bar.setAttribute('role', 'img');
  bar.setAttribute('aria-label', `${gb(o.need)} of ${ram} GB used`);
  const parts = [['w', o.weights], ['k', o.kv], ['o', o.overhead], ['f', Math.max(ram - o.need, 0)]];
  for (const [c, v] of parts) { const s = el('span', c); s.style.width = (100 * v / ram) + '%'; bar.append(s); }
  box.append(bar);
  const lg = el('div', 'legend');
  for (const [c, t] of [['w', `Model ${gb(o.weights)}`], ['k', `Context ${gb(o.kv)}`], ['o', `Runtime ${gb(o.overhead)}`], ['f', `Left for your apps ${gb(Math.max(ram - o.need, 0))}`]]) {
    const s = el('span'); s.append(el('b', c), t); lg.append(s);
  }
  box.append(lg);
  const cmd = el('div', 'cmd'), pre = el('pre', 'mono', o.commands.join('\n')); pre.id = 'cmdtext';
  const cp = el('button', 'copy', 'Copy'); cp.type = 'button'; cp.dataset.copy = 'cmdtext';
  cmd.append(pre, cp); box.append(cmd);
  if (slot.options.length > 1) {
    const alts = el('div', 'alts', 'Also fits: ');
    slot.options.forEach((a, i) => { if (i === state.i) return;
      const b = el('button', null, `${a.model} ${a.quant}`); b.type = 'button';
      b.addEventListener('click', () => { state.i = i; render(); }); alts.append(b); });
    box.append(alts);
  }
  box.append(el('p', 'note', state.i === 0 ? 'The largest model that fits with good quality, in the most faithful version that fits.' : 'Another model that fits this memory.'));
  if (+state.ctx > D.measured_up_to) {
    const r = D.used_vs_estimate;
    const seen = r == null ? '' : r <= 1 ? `, where it never used more than the estimate` : `, where it used up to ${Math.round(r * 100)}% of the estimate`;
    box.append(el('p', 'note', `Memory at ${(+state.ctx / 1024)}K is SnugLLM's estimate: Ollama's real memory was measured up to ${D.measured_up_to / 1024}K${seen}.`));
  }
  shortNote();
}

function proof() {
  if (!D.proof.length) { $('proof-band').hidden = true; return; }
  for (const p of D.proof) { const f = el('div', 'fig'); f.append(el('b', null, p.big), el('span', null, p.text)); $('proof').append(f); }
}

function memory() {
  if (!D.memory.length) { $('mem-band').hidden = true; return; }
  const max = Math.max(...D.memory.map(r => r.used));
  for (const r of D.memory) {
    const row = el('div', 'row'), lbl = el('div', 'lbl', r.model);
    lbl.append(el('small', null, r.context ? `${r.context.toLocaleString()} tokens of context` : ''));
    const t = el('div', 'track'), u = el('span', 'used'), f = el('span', 'file');
    u.style.width = (100 * r.used / max) + '%'; f.style.width = (100 * r.file / max) + '%';
    t.append(u, f, el('em', null, `${gb(r.file)} file → ${gb(r.used)} used` + (r.estimate ? ` · SnugLLM said ${gb(r.estimate)}` : '')));
    row.append(lbl, t); $('mem').append(row);
  }
}

function versus() {
  if (!D.versus.length) { $('vs-band').hidden = true; return; }
  for (const r of D.versus) {
    const row = el('div', 'vrow');
    const was = el('div', 'was'); was.append(el('div', 'lbl', r.model));
    was.append(el('div', null, r.pull ? `ollama pull ${r.pull}` + (r.pull_quant ? ` (${r.pull_quant}${r.pull_grade ? ', ' + r.pull_grade : ''})` : '') : 'not in Ollama’s library'));
    const why = el('div', 'why', r.verdict.charAt(0).toUpperCase() + r.verdict.slice(1));
    const now = el('div', 'now'); now.append(el('b', null, r.quant), ' ', el('span', 'q ' + r.css, r.grade));
    if (r.only) now.append(el('span', 'tag', 'only with SnugLLM'));
    row.append(was, why, now); $('vs').append(row);
  }
}

function big() {
  if (!D.big.length) { $('big-band').hidden = true; return; }
  for (const m of D.big) {
    const card = el('div', 'card bigm'); card.append(el('h3', null, m.model));
    for (const r of [...m.rows, ...(m.pull ? [m.pull] : [])]) {
      const line = el('div', 'bline' + (r === m.pull ? ' pull' : ''));
      line.append(el('b', 'mono', r.label));
      const fits = r.ram ? `fits a ${r.ram} GB computer` : 'needs more than 128 GB';
      line.append(el('span', 'chip', `${gb(r.file)} file · ${fits} at 8K context`));
      if (r.used) line.append(el('span', 'chip', `Ollama used ` + (r.used_high ? `${gb(r.used).replace(' GB', '')}–${gb(r.used_high)}` : gb(r.used))
                                 + (r.context ? ` at ${r.context.toLocaleString()} tokens` : '')));
      else if (r.measured) line.append(el('span', 'chip', `llama.cpp used ${gb(r.measured)} at a short context`));
      if (r.tg) line.append(el('span', 'chip', `${r.tg.toFixed(0)} tokens/s`));
      if (r.same_top) line.append(el('span', 'chip', `${r.same_top.toFixed(0)}% same next word as ${r.ref}`));
      card.append(line);
    }
    $('big').append(card);
  }
}

function library() {
  const L = D.library;
  if (!L || !L.only) { $('lib-band').hidden = true; return; }
  $('lib-big').textContent = `${L.only} of ${L.picks}`;
  let t = `best-fit versions on this page are not in Ollama's library` + (L.quants.length ? ` (${L.quants.join(', ')})` : '') + '.';
  if (L.absent.length) t += ` ${L.absent.join(', ')} ${L.absent.length > 1 ? 'are' : 'is'} not in the library at all.`;
  $('lib-text').textContent = t + ' With Ollama alone you would settle for whatever the library has.';
}

function ladder() {
  if (!D.ladder.length) { $('ladder-band').hidden = true; return; }
  for (const q of D.ladder) {
    const row = el('div', 'lrow ' + q.css), t = el('div', 'track'), s = el('span');
    s.style.width = q.size + '%'; t.append(s, el('em', null, `${q.size.toFixed(0)}% of the size` + (q.speed ? ` · ${q.speed.toFixed(1)}× faster` : '')));
    const lab = el('div', 'gl'); lab.append(el('b'), el('strong', null, q.grade), q.same_top ? ` · ${q.same_top.toFixed(0)}% same word` : '');
    row.append(el('div', 'lbl mono', q.quant), t, lab); $('ladder').append(row);
  }
  const sc = $('scale');
  for (const [c, n] of [['g1', 'Excellent'], ['g2', 'Very good'], ['g3', 'Good'], ['g4', 'Fair'], ['g5', 'Poor'], ['g6', 'Unusable']])
    sc.append(el('span', 'q ' + c, n));
}

document.addEventListener('click', e => {
  const b = e.target.closest('[data-copy]'); if (!b) return;
  const text = $(b.dataset.copy).textContent;
  try { navigator.clipboard.writeText(text).then(() => { b.textContent = 'Copied'; setTimeout(() => b.textContent = 'Copy', 1500); }, () => {}); } catch (_) {}
});

render(); proof(); memory(); versus(); big(); library(); ladder();
}
</script>
</body></html>
"""
