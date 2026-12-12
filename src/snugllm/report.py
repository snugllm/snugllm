"""`snugllm fit-report`: compare SnugLLM's estimate with the memory Ollama actually used for a loaded model, and
prepare a fit report to paste or open as a pre-filled GitHub issue. Nothing is sent anywhere."""
from __future__ import annotations

from urllib.parse import urlencode

from . import __version__
from .fit import GIB, advise
from .io.ollama import _local_request

ISSUE_URL = "https://github.com/snugllm/snugllm/issues/new"
LOAD_TIMEOUT = 600  # loading a large model from disk can take minutes


class ReportError(RuntimeError):
    pass


def _full(tag: str) -> str:
    return tag if ":" in tag else tag + ":latest"


def loaded_model(tag: str, request=_local_request) -> dict | None:
    """The entry for `tag` in Ollama's list of loaded models (`ollama ps`)."""
    for model in request("/api/ps").get("models") or []:
        if _full(str(model.get("name") or model.get("model") or "")) == _full(tag):
            return model
    return None


def load(tag: str, context: int, request=_local_request) -> None:
    """Load `tag` at `context` tokens without generating anything (an empty prompt only loads the model)."""
    request("/api/generate", {"model": tag, "prompt": "", "stream": False, "keep_alive": "10m",
                              "options": {"num_ctx": context}}, timeout=LOAD_TIMEOUT)


def build_report(tag: str, context: int = 4096, *, do_load: bool = False, request=_local_request,
                 estimate=advise) -> dict:
    if do_load:
        load(tag, context, request)
    model = loaded_model(tag, request)
    if model is None:
        raise ReportError(f"{tag} is not loaded in Ollama. Run `ollama run {tag} \"hi\"` first, or add --load "
                          "to load it at the context length you choose.")
    measured, on_gpu = int(model.get("size") or 0), int(model.get("size_vram") or 0)
    if measured <= 0:
        raise ReportError("Ollama did not report the memory this model uses.")
    loaded_context = model.get("context_length") or (context if do_load else None)
    plan = estimate(_full(tag), context=loaded_context or context)
    row = next((r for r in plan["rows"] if _full(r["label"]) == _full(tag)), plan["rows"][0] if plan["rows"] else None)
    if row is None:
        raise ReportError(f"SnugLLM has no estimate for {tag}.")
    error = (row["total_bytes"] - measured) / measured * 100
    m = plan["machine"]
    gib = lambda b: f"{b / GIB:.2f} GiB"  # noqa: E731
    ctx_text = f"{loaded_context} tokens" if loaded_context else \
        f"unknown (Ollama did not report it; the estimate assumes {context}. Use --load for an exact comparison)"
    layout = "real model layout" if row.get("kv_bytes") is not None else "rule of thumb (layout not readable)"
    gpu = m["gpu"] or "no GPU detected"
    if m.get("vram_bytes"):
        gpu += f" {gib(m['vram_bytes'])}"
    fields = {
        "command": f"snugllm fit {tag} --context {loaded_context or context}",
        "output": (f"estimate: weights {gib(row['weights_bytes'])}, total {gib(row['total_bytes'])} "
                   f"(context memory: {layout}), verdict: {row['tier']}\nsnugllm {__version__}"),
        "computer": f"{m['os']}, {m['memory_bytes'] / GIB:.0f} GiB RAM, {gpu}",
        "happened": (f"ollama ps: {gib(measured)} loaded, {gib(on_gpu)} on the GPU "
                     f"({on_gpu / measured:.0%}), context {ctx_text}\n"
                     f"SnugLLM's estimate was {abs(error):.0f}% {'high' if error >= 0 else 'low'}"),
    }
    title = f"Fit report: {tag} on {m['os']} with {m['memory_bytes'] / GIB:.0f} GiB RAM"
    url = ISSUE_URL + "?" + urlencode({"template": "fit_report.yml", "title": title, **fields})
    return {"tag": tag, "measured_bytes": measured, "gpu_bytes": on_gpu, "estimate_bytes": row["total_bytes"],
            "error_pct": error, "context": loaded_context, "fields": fields, "title": title, "url": url}


def print_report(r: dict, say=print) -> None:
    labels = {"command": "Command", "output": "SnugLLM output", "computer": "Computer", "happened": "What actually happened"}
    say(f"{r['title']}\n")
    for key, label in labels.items():
        say(f"{label}:\n  " + r["fields"][key].replace("\n", "\n  "))
    say("\nThis stays on your computer. To share it, open this link; GitHub shows the filled-in form and nothing is "
        "sent until you press Submit:")
    say(r["url"])
