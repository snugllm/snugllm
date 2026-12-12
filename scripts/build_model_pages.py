"""Build static "will <model> run on my computer?" pages from the same estimates as `snugllm fit`."""
from __future__ import annotations

import argparse
import functools
import html
import shutil
import sys
from datetime import date
from pathlib import Path

from snugllm.fit import GIB, advise
from snugllm.io import ollama_library

MODELS = ("qwen3", "llama3.1", "llama3.2", "gemma3", "mistral", "phi4", "deepseek-r1", "gpt-oss")
MACHINES = (
    ("Mac, 8 GB", {"os_name": "mac", "ram_gb": 8}),
    ("Mac, 16 GB", {"os_name": "mac", "ram_gb": 16}),
    ("Windows PC, 8 GB, no GPU", {"os_name": "windows", "ram_gb": 8}),
    ("Windows PC, 16 GB, 8 GB NVIDIA GPU", {"os_name": "windows", "ram_gb": 16, "vram_gb": 8}),
    ("Windows PC, 32 GB, 12 GB NVIDIA GPU", {"os_name": "windows", "ram_gb": 32, "vram_gb": 12}),
    ("Linux, 64 GB, 24 GB NVIDIA GPU", {"os_name": "linux", "ram_gb": 64, "vram_gb": 24}),
)
VERDICTS = {"fast": "Runs on the GPU", "split": "Runs on GPU + CPU", "cpu": "Runs on the CPU",
            "tight": "Only with other apps closed", "no": "Does not fit"}
CONTEXT = 4096
REPO = "https://github.com/snugllm/snugllm"
FONTS = ("ibm-plex-sans-latin-400-normal", "ibm-plex-sans-latin-600-normal",
         "ibm-plex-mono-latin-400-normal", "ibm-plex-mono-latin-500-normal")
FONT_DIR = Path(__file__).resolve().parents[1] / "src" / "snugllm" / "server" / "web" / "fonts"
OG_IMAGE = Path(__file__).resolve().parents[1] / "docs" / "assets" / "social-preview.png"
LOGO = ('<svg class="logo" viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="3" fill="#FFC72C"/>'
        '<rect x="6.5" y="6.5" width="19" height="19" fill="none" stroke="#111315" stroke-width="2.5"/>'
        '<rect x="11" y="11" width="10" height="10" fill="#111315"/></svg>')


def css(base_url: str) -> str:
    face = "".join(
        f'@font-face{{font-family:"IBM Plex {fam}";font-weight:{w};font-display:swap;'
        f'src:url({base_url}/fonts/ibm-plex-{fam.lower()}-latin-{w}-normal.woff2) format("woff2")}}'
        for fam, w in (("Sans", 400), ("Sans", 600), ("Mono", 400), ("Mono", 500)))
    return face + """
:root{--bg:#f6f6f4;--surface:#fff;--sunk:#edeeeb;--fg:#111315;--fg2:#3c4249;--muted:#626a72;--line:#dadcd8;--strong:#b9beb9;
--tape:#ffc72c;--soft:#fff3cc;--ok:#14733f;--info:#1d4f91;--warn:#9a4d00;--bad:#b42318;
--sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;--mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace}
@media(prefers-color-scheme:dark){:root{--bg:#0f1113;--surface:#16191c;--sunk:#272b30;--fg:#ecedee;--fg2:#c4c8cc;--muted:#9aa1a8;
--line:#2b3035;--strong:#454b52;--soft:#3a3115;--ok:#4cc38a;--info:#7eb0ee;--warn:#f0a04b;--bad:#ff7b72}}
*{box-sizing:border-box}
body{margin:0;font:16px/26px var(--sans);background:var(--bg);color:var(--fg);-webkit-font-smoothing:antialiased;border-top:12px solid var(--tape)}
a{color:var(--fg);text-underline-offset:3px;text-decoration-color:var(--strong)}a:hover{text-decoration-color:var(--fg)}
.wrap{max-width:62rem;margin:0 auto;padding:0 1.25rem}
header.top{display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:1.25rem 0;border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:.7rem;font-weight:600;font-size:18px;text-decoration:none}
.logo{width:30px;height:30px;display:block}
nav.top a{font:500 12px var(--mono);letter-spacing:.08em;text-transform:uppercase;text-decoration:none;margin-left:1.2rem;color:var(--muted)}
nav.top a:hover{color:var(--fg)}
h1{font-size:clamp(30px,5vw,48px);line-height:1.1;letter-spacing:-.02em;font-weight:600;margin:3rem 0 .8rem}
h2{font-size:20px;line-height:28px;font-weight:600;margin:2.6rem 0 .8rem}
.lede{font-size:18px;line-height:28px;color:var(--fg2);max-width:42rem;margin:0 0 1.6rem}
.eyebrow{font:500 11px/16px var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:2rem 0 .3rem}
.cmd{display:block;background:var(--fg);color:var(--bg);font:500 14px/22px var(--mono);padding:.9rem 1.1rem;border-radius:3px;overflow-x:auto;white-space:pre;margin:.8rem 0}
.cmd b{color:var(--tape);font-weight:500}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(14rem,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:6px;overflow:hidden;margin:1rem 0}
.grid a{display:block;background:var(--surface);padding:1rem 1.1rem;text-decoration:none}
.grid a:hover{background:var(--soft)}.grid b{display:block;font:500 17px var(--mono)}.grid span{font-size:13px;color:var(--muted)}
.card{background:var(--surface);border:1px solid var(--line);border-radius:6px;overflow:hidden}
.row{display:grid;grid-template-columns:minmax(10rem,1.2fr) minmax(8rem,1fr) minmax(10rem,1.4fr);gap:.4rem 1.2rem;padding:.9rem 1.1rem;border-top:1px solid var(--line);align-items:center}
.row:first-child{border-top:0}
.row .where{font-weight:600}.row .pick{font:500 15px var(--mono)}
.v{font:500 11px/16px var(--mono);letter-spacing:.06em;text-transform:uppercase;white-space:nowrap}
.v::before{content:"";display:inline-block;width:8px;height:8px;margin-right:6px;background:currentColor}
.fit-fast{color:var(--ok)}.fit-split,.fit-cpu{color:var(--info)}.fit-tight{color:var(--warn)}.fit-no{color:var(--bad)}
.gauge{display:block;height:8px;background:var(--sunk);border:1px solid var(--strong);margin-top:.4rem}
.gauge i{display:block;height:100%;background:currentColor}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;background:var(--surface);border:1px solid var(--line)}
th{font:500 11px/16px var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted);text-align:left;padding:.6rem .9rem;border-bottom:1px solid var(--strong)}
td{padding:.6rem .9rem;border-bottom:1px solid var(--line)}td.n{font:500 14px var(--mono);white-space:nowrap}
.note{font-size:14px;color:var(--muted);max-width:44rem}
footer{margin:4rem 0 3rem;padding-top:1.2rem;border-top:1px solid var(--line);font-size:14px;color:var(--muted)}
@media(max-width:640px){.row{grid-template-columns:1fr}nav.top a{margin-left:.8rem}}
"""


def page(title: str, description: str, url: str, body: str, base_url: str = "", image: bool = False) -> str:
    e = html.escape
    base = base_url.rstrip("/")
    og = (f'<meta property="og:image" content="{e(base)}/social-preview.png">'
          f'<meta name="twitter:card" content="summary_large_image">') if image else ""
    head = (f'<header class="top"><a class="brand" href="{e(base)}/">{LOGO}SnugLLM</a>'
            f'<nav class="top"><a href="{REPO}">GitHub</a><a href="https://pypi.org/project/snugllm/">PyPI</a></nav></header>')
    foot = (f'<footer>Estimates, not measurements. If a verdict is wrong on your computer, '
            f'<a href="{REPO}/issues">tell us</a>. SnugLLM is open source (MIT).</footer>')
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{e(title)}</title>"
            f'<meta name="description" content="{e(description)}">'
            f'<link rel="canonical" href="{e(url)}">'
            f'<meta property="og:title" content="{e(title)}">'
            f'<meta property="og:description" content="{e(description)}">{og}'
            f'<style>{css(base)}</style></head><body><div class="wrap">{head}{body}{foot}</div></body></html>\n')


def table(head: list[str], rows: list[list[str]], numeric: tuple[int, ...] = ()) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f'<td{" class=n" if i in numeric else ""}>{html.escape(c)}</td>'
                                  for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><tr>{th}</tr>{tr}</table></div>'


def capacity(machine: dict, tier: str) -> int:
    gpu = 0 if machine["apple_silicon"] else machine["gpu_budget_bytes"]
    if tier == "fast":
        return machine["gpu_budget_bytes"]
    return (gpu + machine["ram_budget_bytes"]) or 1


def model_page(name: str, results: list[tuple[str, dict]], base_url: str) -> str:
    e = html.escape
    rows = []
    for label, r in results:
        rec = next((o for o in r["rows"] if o["label"] == r["recommended"]), None)
        tier = rec["tier"] if rec else "no"
        pct = min(100, round(100 * rec["total_bytes"] / capacity(r["machine"], tier))) if rec else 100
        rows.append(f'<div class="row"><div class="where">{e(label)}</div>'
                    f'<div class="pick">{e(r["recommended"] or "Nothing fits")}</div>'
                    f'<div><span class="v fit-{tier}">{e(VERDICTS[tier])}</span>'
                    f'<span class="gauge fit-{tier}" role="img" aria-label="{pct}% of the memory available for a model">'
                    f'<i style="width:{pct}%"></i></span></div></div>')
    sizes = [[o["label"], f"{o['weights_bytes'] / GIB:.1f} GiB", f"{o['total_bytes'] / GIB:.1f} GiB"]
             for o in results[0][1]["rows"]]
    safe = e(name)
    body = (f'<p class="eyebrow">Will it run? / Ollama / {CONTEXT}-token context</p>'
            f"<h1>Can your computer run {safe}?</h1>"
            f'<p class="lede">The best {safe} size for six common computers, from an 8 GB Mac to a 24 GB GPU. '
            f"Estimated {date.today().isoformat()}; context memory includes a 15% margin and is not a measurement.</p>"
            f'<h2>Best size by computer</h2><div class="card">{"".join(rows)}</div>'
            f"<h2>Memory needed by size</h2>{table(['Ollama tag', 'Download', 'Memory needed'], sizes, (1, 2))}"
            f"<h2>Check your own computer</h2>"
            f'<p class="note">One command reads your RAM and GPU and prints the exact <code>ollama run</code> line.</p>'
            f'<code class="cmd"><b>$</b> pipx install snugllm\n<b>$</b> snugllm fit {safe}</code>'
            f'<p><a href="../">All models</a></p>')
    return page(f"Can I run {name}? RAM and VRAM needed | SnugLLM",
                f"Memory needed for every {name} size in Ollama, and the best one for 8 to 64 GB computers.",
                f"{base_url}/{name}/", body, base_url, image=True)


def build(models, out: Path, base_url: str, fetch=None) -> list[str]:
    fetch = functools.lru_cache(maxsize=None)(fetch or ollama_library._fetch)
    base_url = base_url.rstrip("/")
    built = []
    for name in models:
        try:
            ollama_library.check_model(name)
            results = [(label, advise(name, context=CONTEXT, fetch=fetch, **m)) for label, m in MACHINES]
        except Exception as e:  # one renamed or unreachable model must not stop the others
            print(f"skipped {name}: {e}", file=sys.stderr)
            continue
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "index.html").write_text(model_page(name, results, base_url), encoding="utf-8")
        built.append(name)
    if not built:
        raise SystemExit("No model pages were built.")
    cards = "".join(f'<a href="{html.escape(n)}/"><b>{html.escape(n)}</b><span>Can I run it?</span></a>' for n in built)
    home = (f'<p class="eyebrow">SnugLLM</p><h1>Which LLM fits your computer?</h1>'
            f'<p class="lede">Find the biggest model that fits your RAM or VRAM, and get the exact Ollama command. '
            f"Free, open source, for Windows, macOS and Linux.</p>"
            f'<code class="cmd"><b>$</b> pipx install snugllm\n<b>$</b> snugllm fit qwen3</code>'
            f"<h2>Popular models</h2><div class=\"grid\">{cards}</div>")
    (out / "index.html").write_text(page(
        "SnugLLM: which LLM fits your computer?", "RAM and VRAM needed to run popular local LLMs in Ollama.",
        f"{base_url}/", home, base_url, image=True), encoding="utf-8")
    (out / "fonts").mkdir(exist_ok=True)
    for f in FONTS:
        if (FONT_DIR / f"{f}.woff2").exists():
            shutil.copyfile(FONT_DIR / f"{f}.woff2", out / "fonts" / f"{f}.woff2")
    if OG_IMAGE.exists():
        shutil.copyfile(OG_IMAGE, out / "social-preview.png")
    urls = "".join(f"<url><loc>{html.escape(u)}</loc></url>"
                   for u in [f"{base_url}/"] + [f"{base_url}/{n}/" for n in built])
    (out / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>'
                                     f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>\n',
                                     encoding="utf-8")
    return built


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("site"))
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args()
    print("built:", ", ".join(build(a.models, a.out, a.base_url)))
