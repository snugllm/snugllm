"""Build static "will <model> run on my computer?" pages from the same estimates as `snugllm fit`."""
from __future__ import annotations

import argparse
import functools
import html
import json
import re
import shutil
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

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
LOGO = ('<svg class="mark" viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="3" fill="#FFC72C"/>'
        '<rect x="6.5" y="6.5" width="19" height="19" fill="none" stroke="#111315" stroke-width="2.5"/>'
        '<rect x="11" y="11" width="10" height="10" fill="#111315"/></svg>')

# One header and one footer for every page of the site. The builder writes them into the model pages, the front page
# and any page published beside it, between <!--site:header--> / <!--site:footer--> markers, so the links and wording
# cannot drift apart. `up` is the way back to the site's root from the page ("" or "../").
NAV = (("#how-it-works", "How it works"), ("models/", "Models"))  # How it works is a section of the front page


def site_header(up: str, here: str = "", site: bool = True) -> str:
    links = "".join(f'<a href="{up}{href}"{" aria-current=page" if href == here else ""}>{label}</a>'
                    for href, label in NAV) if site else ""
    return (f'<div class="top"><a class="logo" href="{up or "./"}">{LOGO}SnugLLM</a>'
            f'<nav class="links" aria-label="Site">{links}<a href="{REPO}">GitHub</a></nav></div>')


def site_footer(up: str, site: bool = True) -> str:
    pages = (f'<a href="{up or "./"}">Home</a> · <a href="{up}#how-it-works">How SnugLLM works</a> · '
             f'<a href="{up}models/">All models</a> · ') if site else ""
    return (f'<footer class="foot" aria-label="About SnugLLM, feedback and support"><div class="wrap">'
            f'<div class="frow"><a class="fbrand" href="{REPO}">{LOGO}'
            f'<span><b>SnugLLM</b><small>The right local model for the computer you have.</small></span></a>'
            f'<div class="factions"><a class="fstar" href="{REPO}" aria-label="Star SnugLLM on GitHub">'
            f'<span class="fprompt">If SnugLLM helped you</span><span class="fpill"><svg viewBox="0 0 16 16" aria-hidden="true">'
            f'<path fill="currentColor" d="M8 .8l2.2 4.6 5 .7-3.6 3.5.9 5L8 12.2 3.5 14.6l.9-5L.8 6.1l5-.7z"/></svg>'
            f'Star on GitHub</span></a><details class="fmenu"><summary>Feedback</summary>'
            f'<div class="fpop" role="menu" aria-label="Feedback">'
            f'<a role="menuitem" href="{REPO}/issues/new?template=fit_report.yml"><b>Share a fit result</b>'
            f'<span>Did a model fit as SnugLLM said?</span></a>'
            f'<a role="menuitem" href="{REPO}/issues/new?template=model_request.yml"><b>Ask for a model</b>'
            f'<span>A model you want measured</span></a>'
            f'<a role="menuitem" href="{REPO}/issues/new?template=bug_report.yml"><b>Report a bug</b>'
            f'<span>Something did not work</span></a></div></details></div></div>'
            f'<p class="fsmall">Free and open source (MIT) · Windows, macOS and Linux · {pages}'
            f'<a href="{REPO}">Source and documentation</a> · <a href="https://pypi.org/project/snugllm/">PyPI</a></p>'
            f'</div></footer>')


def with_site_chrome(text: str, up: str, here: str = "") -> str:
    """The page with the site's header and footer put between its markers; a page without markers is left as it is."""
    for name, new in (("header", site_header(up, here)), ("footer", site_footer(up))):
        start, end = f"<!--site:{name}-->", f"<!--/site:{name}-->"
        i, j = text.find(start), text.find(end)
        if i != -1 and j > i:
            text = text[:i + len(start)] + new + text[j:]
    return text


SITE_NAME = "SnugLLM"
HOME_DESCRIPTION = ("Find the largest local AI model that fits your computer's memory, get it into Ollama and check "
                    "what it really uses. Free and open source for Windows, macOS and Linux.")
IMAGE_ALT = "SnugLLM: the right local model for the computer you have"
ICON = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' "
        "height='32' rx='3' fill='%23FFC72C'/%3E%3Crect x='6.5' y='6.5' width='19' height='19' fill='none' "
        "stroke='%23111315' stroke-width='2.5'/%3E%3Crect x='11' y='11' width='10' height='10' fill='%23111315'/%3E"
        "%3C/svg%3E")


def png_size(path: Path) -> tuple[int, int] | None:
    """Width and height from a PNG's header, so the preview card can state them without opening an image library."""
    try:
        head = path.read_bytes()[:24]
    except OSError:
        return None
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def structured(*items: dict) -> str:
    """schema.org data for search engines. Only facts the site states; never ratings or reviews it does not have."""
    data = {"@context": "https://schema.org", "@graph": list(items)}
    return ('<script type="application/ld+json">'
            + json.dumps(data, separators=(",", ":")).replace("<", "\\u003c") + "</script>")


def breadcrumbs(*trail: tuple[str, str]) -> dict:
    return {"@type": "BreadcrumbList", "itemListElement": [
        {"@type": "ListItem", "position": i, "name": name, "item": url} for i, (name, url) in enumerate(trail, 1)]}


def software(base: str) -> dict:
    from snugllm import __version__
    return {"@type": "SoftwareApplication", "name": SITE_NAME, "url": f"{base}/", "description": HOME_DESCRIPTION,
            "applicationCategory": "DeveloperApplication", "operatingSystem": "Windows, macOS, Linux",
            "softwareVersion": __version__, "license": "https://opensource.org/licenses/MIT",
            "downloadUrl": "https://pypi.org/project/snugllm/", "sameAs": [REPO, "https://pypi.org/project/snugllm/"],
            "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"}}


def head_tags(title: str, description: str, url: str, base: str, *, icon: bool = True, data: str = "") -> str:
    """What search engines and link previews read: the description, the page's one address (none for a page that
    should not be indexed), and the preview card."""
    e = html.escape
    image = f"{base}/social-preview.png"
    size = png_size(OG_IMAGE)
    dims = (f'<meta property="og:image:width" content="{size[0]}"><meta property="og:image:height" content="{size[1]}">'
            if size else "")
    return ((f'<link rel="icon" href="{ICON}">' if icon else "")
            + f'<meta name="theme-color" content="#111315">'
            f'<meta name="description" content="{e(description)}">'
            + (f'<link rel="canonical" href="{e(url)}">' if url else "")
            + f'<meta property="og:type" content="website"><meta property="og:site_name" content="{SITE_NAME}">'
            f'<meta property="og:title" content="{e(title)}"><meta property="og:description" content="{e(description)}">'
            + (f'<meta property="og:url" content="{e(url)}">' if url else "")
            + f'<meta property="og:image" content="{e(image)}">{dims}'
            f'<meta property="og:image:alt" content="{e(IMAGE_ALT)}">'
            f'<meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="{e(title)}">'
            f'<meta name="twitter:description" content="{e(description)}"><meta name="twitter:image" content="{e(image)}">'
            + data)


def with_head_tags(text: str, tags: str) -> str:
    """A finished page (the front page) with the tags added before </head>, unless it already states its address."""
    if 'rel="canonical"' in text or "</head>" not in text:
        return text
    return text.replace("</head>", tags + "</head>", 1)


def page_title(text: str) -> str:
    found = re.search(r"<title>(.*?)</title>", text, re.S)
    return html.unescape(found.group(1).strip()) if found else SITE_NAME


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
body{margin:0;font:16px/26px var(--sans);background:var(--bg);color:var(--fg);-webkit-font-smoothing:antialiased}
a{color:var(--fg);text-underline-offset:3px;text-decoration-color:var(--strong)}a:hover{text-decoration-color:var(--fg)}
.wrap{max-width:62rem;margin:0 auto;padding:0 1.25rem}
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
@media(max-width:640px){.row{grid-template-columns:1fr}}
main.wrap{padding-bottom:3.5rem}
""" + CHROME_CSS


# The header bar and footer as the front page and "How it works" draw them: dark in both colour schemes.
CHROME_CSS = """
.sitebar{background:#111315;color:#f3f3f0}
.top{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;padding:18px 0}
.top .logo{font-weight:700;font-size:20px;display:flex;align-items:center;gap:10px;color:#f3f3f0;text-decoration:none}
.top .mark{width:34px;height:34px;flex:none;display:block}
.links{display:flex;gap:20px}.top .links a{color:#f3f3f0;text-decoration-color:#5b636b}
.top .links a:hover,.top .links a[aria-current]{color:#ffc72c}
footer{background:#111315;color:#c9cdc8;padding:34px 0 28px;font-size:16px;line-height:1.55}
footer a{color:#ffc72c}footer .mark{width:28px;height:28px;flex:none;display:block}
.frow{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:18px}
.fbrand{display:flex;align-items:center;gap:12px;text-decoration:none;color:#fff}
.fbrand b{display:block;font-size:17px}.fbrand small{display:block;color:#a3aab1;font-size:13.5px}
.fbrand:hover b{color:#ffc72c}
.factions{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
.fstar{display:flex;align-items:center;gap:10px;text-decoration:none;color:#c9cdc8;font-size:14px}
.fpill{display:inline-flex;align-items:center;gap:6px;background:#ffc72c;color:#111315;font-weight:600;border-radius:999px;padding:7px 14px;min-height:36px}
.fpill svg{width:15px;height:15px}.fstar:hover .fpill{background:#ffd75e}
.fmenu{position:relative}
.fmenu summary{list-style:none;cursor:pointer;border:1px solid #3a3f45;border-radius:999px;padding:7px 16px;min-height:36px;display:inline-flex;align-items:center;color:#e9ece6;font-weight:600;font-size:14px}
.fmenu summary::-webkit-details-marker{display:none}.fmenu summary:hover,.fmenu[open] summary{border-color:#ffc72c}
.fpop{position:absolute;right:0;bottom:calc(100% + 8px);width:270px;background:#1b1e22;border:1px solid #3a3f45;border-radius:12px;padding:6px;box-shadow:0 12px 30px rgba(0,0,0,.45);z-index:5}
.fpop a{display:block;padding:9px 11px;border-radius:8px;text-decoration:none;color:#e9ece6}
.fpop a:hover,.fpop a:focus-visible{background:#2a2e33}.fpop b{display:block;font-size:14px}.fpop span{display:block;font-size:12.5px;color:#a3aab1}
.fsmall{margin:22px 0 0;padding-top:16px;border-top:1px solid #2a2e33;font-size:13.5px;color:#a3aab1}
@media(max-width:600px){.fprompt{display:none}.fpop{right:auto;left:0}}
"""


def page(title: str, description: str, url: str, body: str, base_url: str = "", *,
         up: str = "", here: str = "", site: bool = False, data: str = "", extra_head: str = "") -> str:
    """`up` leads from this page back to the site's root; `site` means the site has a front page beside these pages,
    so the header and footer link to it."""
    e = html.escape
    base = base_url.rstrip("/")
    head = f'<header class="sitebar"><div class="wrap">{site_header(up, here, site)}</div></header>'
    foot = site_footer(up, site)
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{e(title)}</title>{extra_head}{head_tags(title, description, url, base, data=data)}"
            f'<style>{css(base)}</style></head><body>{head}<main class="wrap">{body}</main>{foot}</body></html>\n')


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


def model_page(name: str, results: list[tuple[str, dict]], base_url: str, listing: str = "") -> str:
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
            f'<p><a href="{e(base_url)}/{listing}">All models</a></p>'
            f'<p class="note">Estimates, not measurements. If a verdict is wrong on your computer, '
            f'<a href="{REPO}/issues/new?template=fit_report.yml">tell us</a>.</p>')
    trail = ([("Home", f"{base_url}/"), ("Models", f"{base_url}/{listing}")] if listing
             else [("Models", f"{base_url}/")]) + [(name, f"{base_url}/{name}/")]
    return page(f"Can I run {name}? RAM and VRAM needed | SnugLLM",
                f"Memory needed for every {name} size in Ollama, and the best one for 8 to 64 GB computers.",
                f"{base_url}/{name}/", body, base_url, up="../", site=bool(listing),
                data=structured(breadcrumbs(*trail)))


def build(models, out: Path, base_url: str, fetch=None, home: Path | None = None) -> list[str]:
    """Model pages and their list. With `home`, that page becomes the site's front page (it loads the site's own
    fonts from fonts/) and the list moves to /models/."""
    if home is not None and not Path(home).is_file():
        raise SystemExit(f"No front page at {home}. Make it first: cd bench && python -m snugbench showcase --site")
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
        (out / name / "index.html").write_text(model_page(name, results, base_url, "models/" if home else ""), encoding="utf-8")
        built.append(name)
    if not built:
        raise SystemExit("No model pages were built.")
    up = "../" if home else ""
    cards = "".join(f'<a href="{up}{html.escape(n)}/"><b>{html.escape(n)}</b><span>Can I run it?</span></a>' for n in built)
    body_home = (f'<p class="eyebrow">SnugLLM</p><h1>Which LLM fits your computer?</h1>'
            f'<p class="lede">Find the biggest model that fits your RAM or VRAM, and get the exact Ollama command. '
            f"Free, open source, for Windows, macOS and Linux.</p>"
            f'<code class="cmd"><b>$</b> pipx install snugllm\n<b>$</b> snugllm fit qwen3</code>'
            f"<h2>Popular models</h2><div class=\"grid\">{cards}</div>")
    listing = "models/" if home else ""
    website = {"@type": "WebSite", "name": SITE_NAME, "url": f"{base_url}/"}
    (out / listing).mkdir(parents=True, exist_ok=True)
    (out / listing / "index.html").write_text(page(
        "SnugLLM: which LLM fits your computer?", "RAM and VRAM needed to run popular local LLMs in Ollama.",
        f"{base_url}/{listing}", body_home, base_url, up="../" if home else "", here=listing, site=bool(home),
        data=structured(breadcrumbs(("Home", f"{base_url}/"), ("Models", f"{base_url}/models/"))) if home
        else structured(website, software(base_url))), encoding="utf-8")
    write_not_found(out, base_url, bool(home))
    extra = []
    if home:
        front = with_site_chrome(Path(home).read_text(encoding="utf-8"), "")
        tags = head_tags(page_title(front), HOME_DESCRIPTION, f"{base_url}/", base_url,
                         icon='rel="icon"' not in front, data=structured(website, software(base_url)))
        (out / "index.html").write_text(with_head_tags(front, tags), encoding="utf-8")
        # Pages kept beside the front page (docs/site/how-it-works/ ...) are published as they are, with the
        # site's header and footer.
        for folder in sorted(d for d in Path(home).parent.iterdir() if d.is_dir() and (d / "index.html").is_file()):
            if folder.name in built or folder.name in ("models", "fonts"):
                raise SystemExit(f"{folder} would replace a generated page of the same name.")
            shutil.copytree(folder, out / folder.name, dirs_exist_ok=True)
            index = out / folder.name / "index.html"
            index.write_text(with_site_chrome(index.read_text(encoding="utf-8"), "../", f"{folder.name}/"), encoding="utf-8")
            extra.append(folder.name)
    (out / "fonts").mkdir(exist_ok=True)
    for f in FONTS:
        if (FONT_DIR / f"{f}.woff2").exists():
            shutil.copyfile(FONT_DIR / f"{f}.woff2", out / "fonts" / f"{f}.woff2")
    if OG_IMAGE.exists():
        shutil.copyfile(OG_IMAGE, out / "social-preview.png")
    # The model pages and their list are made again on every build with today's estimates, so today is when they
    # changed. The front page and pages beside it come as they are, so they carry no date rather than a wrong one.
    today = date.today().isoformat()
    entries = ([(f"{base_url}/", None)] + ([(f"{base_url}/models/", today)] if home else [])
               + [(f"{base_url}/{n}/", None) for n in extra] + [(f"{base_url}/{n}/", today) for n in built])
    if not home:
        entries[0] = (f"{base_url}/", today)
    urls = "".join(f"<url><loc>{html.escape(u)}</loc>{f'<lastmod>{d}</lastmod>' if d else ''}</url>" for u, d in entries)
    (out / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>'
                                     f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>\n',
                                     encoding="utf-8")
    # Search engines read robots.txt only at the root of a host, so it is written only when the site is there
    # (a custom domain or a user site); under a path, submit the sitemap in Search Console instead.
    if urlsplit(base_url).path in ("", "/"):
        (out / "robots.txt").write_text(f"User-agent: *\nAllow: /\n\nSitemap: {base_url}/sitemap.xml\n", encoding="utf-8")
    return built


def write_not_found(out: Path, base_url: str, site: bool) -> None:
    """GitHub Pages shows 404.html for any address that does not exist, at any depth, so its links are absolute."""
    root = f"{base_url}/"
    more = (f'<a href="{root}#how-it-works">How SnugLLM works</a> · <a href="{root}models/">All models</a>' if site
            else f'<a href="{root}">All models</a>')
    body = ('<p class="eyebrow">404</p><h1>This page does not exist.</h1>'
            '<p class="lede">The address may be mistyped, or the page has moved. These are a good place to start:</p>'
            f'<p><a href="{root}">Home</a> · {more}</p>'
            '<p class="note">Or check any model on your own computer:</p>'
            '<code class="cmd"><b>$</b> pipx install snugllm\n<b>$</b> snugllm fit qwen3</code>')
    (out / "404.html").write_text(page("Page not found | SnugLLM", "This page does not exist on the SnugLLM site.",
                                       "", body, base_url, up=root, site=site,
                                       extra_head='<meta name="robots" content="noindex">'), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("site"))
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--home", type=Path, help="a page to use as the front page (the model list moves to /models/)")
    a = ap.parse_args()
    print("built:", ", ".join(build(a.models, a.out, a.base_url, home=a.home)))
