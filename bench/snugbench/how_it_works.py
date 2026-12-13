"""The "How it works" diagram on the home page: an SVG with its own small stylesheet and animation, no scripts.

Every box and arrow is listed below. The animation runs on a 10-second loop: a yellow glow moves along the steps,
first down the route where a ready file exists, then down the route where SnugLLM builds one. Visitors who ask
their system for less motion see the diagram without it.
"""
from __future__ import annotations

from html import escape

CYCLE = 10.0  # seconds

# Kinds of box, with their colour: the site's yellow for SnugLLM, its "fits" green for Ollama.
KINDS = {"you": "#8a929a", "snug": "#ffc72c", "source": "#a78bfa", "build": "#ffb27a", "ollama": "#2fcf86"}

LANES = (("01 / You", ""), ("02 / SnugLLM", ""), ("03 / Model sources", ""),
         ("04 / Build, only when no ready file exists", "only-when"), ("05 / Ollama", ""))
PHASES = (  # rule from, rule to, chip centre, chip width, text, style
    (98, 692, 395, 124, "1 · Find what fits", "lit"),
    (794, 870, 832, 76, "2 · Get it", ""),
    (999.6, 1086.8, 1043, 118, "3 · Run and check", "end"))

# id: x, y, width, height, kind, label, command (shown in the monospace font), glow times in seconds
BOXES = {
    "ask": (48, 86, 176, 68, "you", "snugllm fit <model>", True, (0.0,)),
    "machine": (174, 220, 164, 52, "snug", "Measure this computer", False, (0.7,)),
    "options": (370, 220, 168, 52, "snug", "List every version", False, (1.25,)),
    "library": (190, 346, 112, 52, "source", "Ollama library", False, (2.0,)),
    "hub": (378, 346, 152, 52, "source", "Hugging Face", False, (1.9,)),
    "pick": (570, 212, 168, 68, "snug", "Pick the best fit", False, (2.65, 5.4)),
    "download": (568, 472, 172, 52, "build", "snugllm download", True, (6.2,)),
    "build": (762, 464, 140, 68, "build", "snugllm build-gguf", True, (6.7,)),
    "ollama": (750, 598, 164, 52, "ollama", "ollama run", True, (3.85, 7.35)),
    "report": (965.6, 598, 144, 52, "snug", "snugllm fit-report", True, (4.45, 7.95)),
}

# id: path, style (main, plain or reads), label and its centre, glow (start, seconds to travel) pairs
ARROWS = {
    "ask-machine": ("M 224 120 L 248 120 Q 256 120 256 128 L 256 220", "main", None, ((0.25, 0.45),)),
    "machine-options": ("M 338 246 L 370 246", "main", None, ((0.95, 0.3),)),
    "options-library": ("M 370 253 L 362 253 Q 354 253 354 261 L 354 286 Q 354 294 346 294 L 326 294 "
                        "Q 318 294 318 302 L 318 364 Q 318 372 310 372 L 302 372", "reads",
                        ("read tags", 336, 284), ((1.55, 0.45),)),
    "options-hub": ("M 454 272 L 454 346", "reads", ("read file list", 454, 309), ((1.55, 0.35),)),
    "options-pick": ("M 538 246 L 570 246", "main", None, ((2.35, 0.3),)),
    "pick-ollama": ("M 738 246 L 1122 246 Q 1130 246 1130 254 L 1130 574 Q 1130 582 1122 582 L 864 582 "
                    "Q 856 582 856 590 L 856 598", "main", ("ready file exists", 934, 236), ((2.95, 0.9),)),
    "pick-download": ("M 654 280 L 654 472", "plain", ("only original weights", 654, 376), ((5.7, 0.5),)),
    "download-build": ("M 740 498 L 762 498", "plain", None, ((6.5, 0.2),)),
    "build-ollama": ("M 832 532 L 832 598", "plain", ("ollama create", 832, 565), ((7.0, 0.35),)),
    "ollama-report": ("M 914 624 L 965.6 624", "reads", ("/api/ps", 939.8, 614), ((4.15, 0.3), (7.65, 0.3))),
}

TITLE = "How SnugLLM gets a model running in Ollama"
DESCRIPTION = ("You run snugllm fit with a model name. SnugLLM measures this computer, lists every version of the "
               "model from the Ollama library and Hugging Face, and picks the largest one that fits. If a ready "
               "file exists, ollama run starts it. If there are only the original weights, snugllm download and "
               "snugllm build-gguf make one and add it to Ollama with ollama create. snugllm fit-report then "
               "compares the estimate with the memory Ollama used.")


def _pct(seconds: float) -> str:
    return f"{100 * seconds / CYCLE:.2f}%"


def _glow_keyframes(name: str, times) -> str:
    """Off, then up in 0.2 s and fading out by 0.9 s, at each time in the loop."""
    steps = ["0%,100%{opacity:0}"]
    for t in times:
        steps.append(f"{_pct(t)}{{opacity:0}}{_pct(t + 0.2)}{{opacity:1}}{_pct(t + 0.9)}{{opacity:0}}")
    return f"@keyframes {name}{{{''.join(steps)}}}"


def _travel_keyframes(name: str, windows) -> str:
    """A short bright dash that runs the length of the arrow (pathLength 100) during each window."""
    steps = ["0%{stroke-dashoffset:10;opacity:0}"]
    for start, length in windows:
        steps.append(f"{_pct(start)}{{stroke-dashoffset:10;opacity:1}}"
                     f"{_pct(start + length)}{{stroke-dashoffset:-100;opacity:1}}"
                     f"{_pct(start + length + 0.05)}{{stroke-dashoffset:-100;opacity:0}}")
    steps.append("100%{stroke-dashoffset:-100;opacity:0}")
    return f"@keyframes {name}{{{''.join(steps)}}}"


def svg() -> str:
    e = escape
    out = [f'<svg class="hw-svg" viewBox="20 12 1116 660" role="img" aria-labelledby="hw-title hw-desc">'
           f'<title id="hw-title">{e(TITLE)}</title><desc id="hw-desc">{e(DESCRIPTION)}</desc><defs>']
    for style in ("main", "plain", "reads"):
        out.append(f'<marker id="hw-head-{style}" markerWidth="10" markerHeight="7" refX="9" refY="3.5" '
                   f'orient="auto"><polygon points="0 0, 10 3.5, 0 7" class="hw-head-{style}"/></marker>')
    out.append("</defs>")
    for i, (label, extra) in enumerate(LANES):
        y = 52 + 126 * i
        out.append(f'<rect class="hw-lane" x="40" y="{y}" width="1078" height="106" rx="10"/>')
        if extra:
            out.append(f'<rect class="hw-{extra}" x="46" y="{y + 6}" width="1066" height="94" rx="8"/>')
        out.append(f'<text class="hw-lane-label{" hw-" + extra if extra else ""}" x="54" y="{y + 22}">{e(label)}</text>')
    for x1, x2, cx, w, text, style in PHASES:
        out.append(f'<path class="hw-rule hw-{style or "plain"}" d="M {x1} 35 H {x2}"/>'
                   f'<rect class="hw-chip" x="{cx - w / 2}" y="26" width="{w}" height="18" rx="9"/>'
                   f'<text class="hw-phase hw-phase-{style or "plain"}" x="{cx}" y="39">{e(text)}</text>')
    for key, (d, style, _, _) in ARROWS.items():
        out.append(f'<path class="hw-arrow hw-{style}" d="{d}" marker-end="url(#hw-head-{style})"/>')
    for key, (d, *_rest) in ARROWS.items():
        out.append(f'<path class="hw-travel" id="hw-t-{key}" d="{d}" pathLength="100"/>')
    for key, (x, y, w, h, kind, label, command, _) in BOXES.items():
        out.append(f'<g class="hw-box" style="--k:{KINDS[kind]}">'
                   f'<rect class="hw-fill" x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/>'
                   f'<rect class="hw-glow" id="hw-g-{key}" x="{x}" y="{y}" width="{w}" height="{h}" rx="8"/>'
                   f'<text class="{"hw-cmd" if command else "hw-label"}" x="{x + w / 2:g}" y="{y + h / 2 + 4.5:g}">'
                   f'{e(label)}</text></g>')
    for key, (_, style, label, _) in ARROWS.items():
        if label:
            text, cx, cy = label
            w = 12 + 5.6 * len(text)
            out.append(f'<rect class="hw-tag" x="{cx - w / 2:.1f}" y="{cy - 10}" width="{w:.1f}" height="15" rx="3"/>'
                       f'<text class="hw-tag-text hw-{style}" x="{cx}" y="{cy + 1}">{e(text)}</text>')
    out.append("</svg>")
    return "".join(out)


def css() -> str:
    rules = [
        ".hw{margin:22px 0 6px;background:#0e1012;border:1px solid #2a2e33;border-radius:16px;overflow:hidden}",
        ".hw-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}",
        ".hw-svg{display:block;width:100%;min-width:820px;height:auto}",
        ".hw-hint{display:none;margin:8px 0 0;font-size:14px;color:var(--mute)}",
        "@media(max-width:860px){.hw-hint{display:block}}",
        ".hw-svg text{font-family:\"IBM Plex Sans\",system-ui,sans-serif;fill:#f3f3f0}",
        ".hw-lane{fill:rgba(23,25,28,.45);stroke:#2a2e33}",
        ".hw-only-when{fill:none;stroke:#ff8178;stroke-opacity:.55;stroke-dasharray:4 3}",
        ".hw-svg .hw-lane-label{font:600 11px \"IBM Plex Mono\",ui-monospace,monospace;fill:#8a929a}",
        ".hw-svg .hw-lane-label.hw-only-when{fill:#ff8178;stroke:none}",
        ".hw-rule{stroke-width:1;fill:none;opacity:.5}.hw-rule.hw-lit{stroke:#ffc72c}",
        ".hw-rule.hw-plain{stroke:#5f676f}.hw-rule.hw-end{stroke:#ffb27a;stroke-dasharray:4 3}",
        ".hw-chip{fill:#141619;stroke:#2a2e33;stroke-width:.75}",
        ".hw-svg .hw-phase{font:600 10px \"IBM Plex Mono\",ui-monospace,monospace;text-anchor:middle;fill:#a3aab1}",
        ".hw-svg .hw-phase-lit{fill:#ffc72c}.hw-svg .hw-phase-end{fill:#ffb27a}",
        ".hw-arrow{fill:none;stroke-width:1.5}.hw-arrow.hw-main{stroke:#ffc72c;stroke-width:1.9}",
        ".hw-arrow.hw-plain{stroke:#5f676f}.hw-arrow.hw-reads{stroke:#a78bfa;stroke-dasharray:5 4}",
        ".hw-head-main{fill:#ffc72c}.hw-head-plain{fill:#5f676f}.hw-head-reads{fill:#a78bfa}",
        ".hw-fill{fill:color-mix(in srgb,var(--k) 13%,#141619);stroke:color-mix(in srgb,var(--k) 75%,#141619);stroke-width:1.5}",
        ".hw-glow{fill:none;stroke:#ffc72c;stroke-width:2.4;opacity:0;filter:drop-shadow(0 0 7px #ffc72c)}",
        ".hw-svg .hw-label{font-size:12.5px;font-weight:600;text-anchor:middle}",
        ".hw-svg .hw-cmd{font:500 11.5px \"IBM Plex Mono\",ui-monospace,monospace;text-anchor:middle}",
        ".hw-tag{fill:#141619}",
        ".hw-svg .hw-tag-text{font-size:10px;text-anchor:middle;fill:#a3aab1}",
        ".hw-svg .hw-tag-text.hw-main{fill:#ffc72c}.hw-svg .hw-tag-text.hw-reads{fill:#c4b5fd}",
        ".hw-travel{fill:none;stroke:#ffe08a;stroke-width:3;stroke-linecap:round;stroke-dasharray:10 110;"
        "stroke-dashoffset:10;opacity:0;filter:drop-shadow(0 0 5px #ffc72c)}",
    ]
    motion = []
    for key, (*_, times) in BOXES.items():
        motion.append(_glow_keyframes(f"hw-g-{key}", times))
        motion.append(f"#hw-g-{key}{{animation:hw-g-{key} {CYCLE:g}s linear infinite}}")
    for key, (*_, windows) in ARROWS.items():
        motion.append(_travel_keyframes(f"hw-t-{key}", windows))
        motion.append(f"#hw-t-{key}{{animation:hw-t-{key} {CYCLE:g}s linear infinite}}")
    rules.append("@media(prefers-reduced-motion:no-preference){" + "".join(motion) + "}")
    return "".join(rules)


def section() -> str:
    """The diagram with its stylesheet, ready to put inside a page section."""
    return (f"<style>{css()}</style>"
            f'<figure class="hw" style="margin-inline:0"><div class="hw-scroll">{svg()}</div></figure>'
            f'<p class="hw-hint">Swipe sideways to see the whole diagram.</p>')
