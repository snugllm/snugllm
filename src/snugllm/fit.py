"""Will this model run in Ollama on this machine? Memory estimates per quantization, a recommendation,
and the exact Ollama commands to run it. Works on macOS, Windows and Linux without MLX."""
from __future__ import annotations

import ctypes
import json
import math
import platform
import re
import shutil
import subprocess

GIB = 2**30
# Approximate bits per weight over a whole GGUF model (mixed K-quants keep some tensors at higher precision),
# derived from llama.cpp's published Llama-3-8B file sizes. Real file sizes are used whenever they are known.
QUANT_BPW = {"Q2_K": 3.2, "Q3_K_M": 4.0, "Q4_K_M": 4.9, "Q5_K_M": 5.7, "Q6_K": 6.6, "Q8_0": 8.5, "F16": 16.0}
# KV cache bytes per element for Ollama's OLLAMA_KV_CACHE_TYPE values (q8_0/q4_0 are GGML block sizes).
KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
OVERHEAD = int(0.5 * GIB)  # compute buffers and runtime, approximate
UNKNOWN_CONTEXT_MARGIN = 0.15  # headroom for context memory when the model's layout is unknown
BASE_CONTEXT = 4096  # the context that margin is meant to cover
# Rule of thumb above BASE_CONTEXT, per extra token: 64 KiB x sqrt(weights in GiB), roughly the f16 cache of
# common 8B to 70B models, and never under 128 KiB because small models can need nearly as much.
UNKNOWN_TOKEN_BYTES = 64 * 1024
MIN_TOKEN_BYTES = 128 * 1024
CONTEXTS = (2048, 4096, 8192, 16384, 32768, 65536, 131072)
QUANT_NAME = re.compile(r"(?:^|[-_.])((?:I?Q\d(?:_[A-Z0-9]+)*)|NVFP4|MXFP4|BF16|F16|F32)$", re.I)
# Files that sit next to the weights but are not a model to run: vision projectors, multi-token-prediction
# drafts and importance matrices.
HELPER_GGUF = re.compile(r"^(?:mmproj|mtp)[-_.]|^imatrix|[-_.]imatrix\.gguf$", re.I)
# llama.cpp writes "Q4_K" for the same mix as Q4_K_M (and Q3_K, Q5_K likewise): list it once, by its usual name.
K_ALIAS = {"Q3_K": "Q3_K_M", "Q4_K": "Q4_K_M", "Q5_K": "Q5_K_M"}

FULL_PRECISION = re.compile(r"(?:^|[-_.:])(?:BF16|F16|FP16|F32|FP32)$", re.I)
SAFE_LABEL = re.compile(r"[A-Za-z0-9._-]+")  # anything else could be shell syntax in a copied command


def parse_context(text: str | None) -> int | None:
    """Ollama library context windows such as '40K' or '1M'."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([KM])?", (text or "").strip(), re.I)
    return int(float(m.group(1)) * {"K": 1024, "M": 1024**2, "": 1}[(m.group(2) or "").upper()]) if m else None


class FitError(ValueError):
    pass


# ---------------------------------------------------------------- machine
def _windows_memory() -> int:
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in ("total", "avail", "page_total", "page_avail",
                                                    "virtual_total", "virtual_avail", "extended")]
    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
    return int(status.total)


def _nvidia_gpu() -> tuple[str, int] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    gpus = []
    for line in out.splitlines():
        name, _, mib = line.rpartition(",")
        if mib.strip().isdigit():
            gpus.append((name.strip(), int(mib.strip()) * 2**20))
    return max(gpus, key=lambda g: g[1]) if gpus else None


OS_NAMES = {"windows": "Windows", "mac": "Darwin", "linux": "Linux"}


def _is_apple_silicon() -> bool:
    """True on an Apple-Silicon Mac, including a Python running under Rosetta (which reports x86_64)."""
    if platform.machine() == "arm64":
        return True
    if platform.system() != "Darwin":
        return False
    try:
        out = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.optional.arm64"], capture_output=True, text=True,
                             timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False
    return out == "1"


def machine(ram_gb: float | None = None, vram_gb: float | None = None, os_name: str | None = None) -> dict:
    """Memory Ollama can use here. Overrides (RAM, NVIDIA GPU memory, OS) plan for another computer."""
    if os_name is not None and os_name not in OS_NAMES:
        raise FitError(f"Unknown OS '{os_name}'. Use windows, mac or linux.")
    other = os_name is not None and OS_NAMES[os_name] != platform.system()
    if other and ram_gb is None:
        raise FitError("Planning for another kind of computer needs its RAM too (--ram).")
    system = OS_NAMES[os_name] if os_name else platform.system()
    apple = system == "Darwin" and (os_name == "mac" or _is_apple_silicon())
    if apple and vram_gb is not None and os_name is None:
        raise FitError("A Mac shares its memory with the GPU. To plan for a PC, add --os windows or --os linux.")
    if ram_gb is not None:
        memory = int(ram_gb * GIB)
    elif system == "Windows":
        memory = _windows_memory()
    else:
        from .discovery.hardware import detect
        memory = detect().memory_bytes
    gpu = None if apple else (("NVIDIA GPU", int(vram_gb * GIB)) if vram_gb is not None else
                              None if other or ram_gb is not None else _nvidia_gpu())
    # Comfortable: room for the operating system and a few apps. Tight: other apps closed.
    ram_budget = max(memory - max(2 * GIB, int(memory * 0.25)), 0)
    tight_budget = max(memory - max(int(1.5 * GIB), int(memory * 0.15)), 0)
    gpu_budget = ram_budget if apple else max((gpu[1] if gpu else 0) - int(0.5 * GIB), 0)
    return {"os": {"Darwin": "macOS"}.get(system, system), "apple_silicon": apple, "memory_bytes": memory,
            "gpu": gpu[0] if gpu else ("Apple GPU (shared memory)" if apple else None),
            "vram_bytes": gpu[1] if gpu else None, "ram_budget_bytes": ram_budget, "tight_budget_bytes": tight_budget,
            "gpu_budget_bytes": gpu_budget, "planned": ram_gb is not None}


TIER_RANK = {"fast": 3, "split": 2, "cpu": 2, "tight": 1, "no": 0}


def tier(total: int, m: dict) -> str:
    """fast: all on the GPU. split: GPU and CPU. cpu: CPU only. tight: only with other apps closed. no: too big."""
    gpu = 0 if m["apple_silicon"] else m["gpu_budget_bytes"]
    if m["gpu_budget_bytes"] and total <= m["gpu_budget_bytes"]:
        return "fast"
    if total <= gpu + m["ram_budget_bytes"]:
        return "split" if gpu else "cpu"
    return "tight" if total <= gpu + m["tight_budget_bytes"] else "no"


# ---------------------------------------------------------------- estimates
def arch_from_config(config: dict) -> dict | None:
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
    get = lambda key: text.get(key, config.get(key))  # noqa: E731
    layers, heads, hidden = get("num_hidden_layers"), get("num_attention_heads"), get("hidden_size")
    if not all(isinstance(v, int) and v > 0 for v in (layers, heads, hidden)):
        return None
    kv_heads = get("num_key_value_heads") or heads
    head_dim = get("head_dim") or hidden // heads
    return {"layers": layers, "kv_heads": kv_heads, "head_dim": head_dim,
            "max_context": get("max_position_embeddings")}


def kv_cache_bytes(arch: dict | None, context: int, kv_type: str = "f16") -> int | None:
    if not arch:
        return None
    return int(2 * arch["layers"] * arch["kv_heads"] * arch["head_dim"] * context * KV_BYTES[kv_type])


def total_bytes(weights: int, kv: int | None, context: int = BASE_CONTEXT) -> int:
    if kv is None:
        per_token = max(MIN_TOKEN_BYTES, UNKNOWN_TOKEN_BYTES * math.sqrt(weights / GIB))
        extra = max(context - BASE_CONTEXT, 0) * per_token
        return int(weights * (1 + UNKNOWN_CONTEXT_MARGIN) + extra) + OVERHEAD
    return weights + kv + OVERHEAD


def quant_label(name: str) -> str:
    m = QUANT_NAME.search(name.rsplit("/", 1)[-1].removesuffix(".gguf"))
    return m.group(1).upper() if m else name


def parse_size(text: str | None) -> int | None:
    """Ollama library sizes such as '5.2GB' or '815MB' (decimal units)."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGT])B", (text or "").strip(), re.I)
    return int(float(m.group(1)) * 1000 ** "KMGT".index(m.group(2).upper()) * 1000) if m else None


HEADROOM = 0.9


def _has_headroom(row: dict, m: dict) -> bool:
    """True when the option still gets the same verdict with 10% more memory needed."""
    return row["tier"] != "tight" and tier(int(row["total_bytes"] / HEADROOM), m) == row["tier"]


def assess(options: list[dict], arch: dict | None, m: dict, context: int = 4096, kv_type: str = "f16") -> dict:
    """options: [{label, weights_bytes, exact, run}]. Adds memory, tier, a recommendation and a context."""
    limit = arch.get("max_context") if arch else max((o.get("max_context") or 0 for o in options), default=0)
    if limit:
        context = min(context, limit)
    rows = []
    for o in options:
        kv = kv_cache_bytes(o.get("arch") or arch, context, kv_type)  # a row may carry its own layout
        total = total_bytes(o["weights_bytes"], kv, context)
        rows.append({**o, "kv_bytes": kv, "total_bytes": total, "tier": tier(total, m)})
    usable = [r for r in rows if r["tier"] != "no"]
    # Full precision is slower and gains almost nothing: recommend it only when nothing quantized exists.
    quantized = [r for r in usable if not FULL_PRECISION.search(r["label"])]
    # The estimate can be off by a few percent, so recommend an option with 10% to spare when one exists.
    # The verdict comes first: a snug fit on the GPU still beats a roomy split between GPU and CPU.
    pool = quantized or usable
    top = [r for r in pool if TIER_RANK[r["tier"]] == max((TIER_RANK[p["tier"]] for p in pool), default=0)]
    best = max([r for r in top if _has_headroom(r, m)] or top, key=lambda r: r["weights_bytes"], default=None)
    tight = [r for r in rows if r["tier"] != "no" and best and r["weights_bytes"] > best["weights_bytes"]
             and (r["tier"] == "tight" or not _has_headroom(r, m)) and not FULL_PRECISION.search(r["label"])]
    result = {"machine": m, "context": context, "kv_type": kv_type, "rows": rows, "context_known": all(o.get("arch") or arch for o in options),
              "context_partial": any(o.get("arch") for o in options) and not all(o.get("arch") or arch for o in options),
              "recommended": best["label"] if best else None, "max_context": None,
              "tight_alternative": max(tight, key=lambda r: r["weights_bytes"])["label"] if tight else None}
    best_arch = (best.get("arch") or arch) if best else None
    if best and best_arch:
        limit = best_arch.get("max_context") or CONTEXTS[-1]
        fitting = [c for c in CONTEXTS if c <= limit and
                   tier(total_bytes(best["weights_bytes"], kv_cache_bytes(best_arch, c, kv_type)), m) == best["tier"]]
        result["max_context"] = max(fitting, default=None)
    return result


def advise(target: str, *, context: int = 4096, ram_gb: float | None = None, vram_gb: float | None = None,
           os_name: str | None = None, api=None, fetch=None, registry=None) -> dict:
    """Assess a Hugging Face repo ('org/name') or an Ollama library model ('qwen3' or 'qwen3:8b')."""
    numbers = [context] + [v for v in (ram_gb, vram_gb) if v is not None]
    if not all(math.isfinite(v) for v in numbers) or context <= 0 or (ram_gb is not None and ram_gb <= 0) \
            or (vram_gb is not None and vram_gb < 0):
        raise FitError("--context and --ram must be above zero, and --vram cannot be negative.")
    m = machine(ram_gb, vram_gb, os_name)
    options, arch, source = _options(target, api=api, fetch=fetch, registry=registry)
    result = assess(options, arch, m, context)
    if (arch or any(o.get("arch") for o in options)) and (not result["recommended"] or _tier_of(result) != "fast"):
        smaller = assess(options, arch, m, context, "q8_0")
        if _rank(smaller) > _rank(result):
            result = {**smaller, "kv_suggested": True}
    result.update(target=target, source=source, setup=setup_commands(result, target, source), local_path=None)
    if source == "huggingface":  # no GGUF on the Hub: SnugLLM can build one, from the cache if present
        try:
            from .io.checkpoint import cached_weights_snapshot
            local = cached_weights_snapshot(target)
        except ImportError:
            local = None
        result["local_path"] = str(local) if local else None
    return result


def _tier_of(result: dict) -> str | None:
    return next((r["tier"] for r in result["rows"] if r["label"] == result["recommended"]), None)


def _rank(result: dict) -> tuple:
    best = next((r for r in result["rows"] if r["label"] == result["recommended"]), None)
    return (TIER_RANK[best["tier"]], best["weights_bytes"]) if best else (0, 0)


def _options(target: str, *, api=None, fetch=None, registry=None) -> tuple[list[dict], dict | None, str]:
    target = target.strip()
    if "/" in target and not target.startswith("hf.co/"):
        return _hf_options(target, api)
    from .io import ollama_library
    name = target.split(":", 1)[0]
    kwargs = {"fetch": fetch} if fetch else {}
    rows = ollama_library.tags(name, **kwargs)
    if ":" in target:
        rows = [r for r in rows if r["tag"] == target]
        if not rows:
            raise FitError(f"ollama.com has no tag '{target}'. Run `snugllm fit {name}` to see every size.")
    # Tags that name the same build (qwen3:latest = qwen3:8b = qwen3:8b-q4_K_M) are listed once, by the
    # shortest name other than 'latest'.
    builds: dict[str, list[dict]] = {}
    for r in rows:
        if not r["cloud"] and not r["mlx_hint"] and parse_size(r["size"]):
            builds.setdefault(r.get("id") or r["tag"], []).append(r)
    options = []
    for same in builds.values():
        r = min(same, key=lambda t: (t["tag"].endswith(":latest"), len(t["tag"])))
        options.append({"label": r["tag"], "weights_bytes": parse_size(r["size"]), "exact": True,
                        "run": f"ollama run {r['tag']}" if SAFE_LABEL.fullmatch(r["tag"].replace(":", "-")) else None,
                        "max_context": parse_context(r.get("context")),
                        "aliases": sorted(t["tag"].split(":", 1)[1] for t in same if t is not r)})
    if not options:
        raise FitError(f"ollama.com lists no downloadable sizes for '{target}'.")
    _add_layouts(name, options, rows, registry, offline=fetch is not None)
    return options, None, "ollama"


_QUANT_SUFFIX = re.compile(r"-(?:i?q\d\w*|fp16|bf16|f16|fp32|f32)$", re.I)


def _add_layouts(name: str, options: list[dict], rows: list[dict], registry, offline: bool) -> None:
    """Attach the real layer layout to each Ollama option, one lookup per model size (8b, 8b-q8_0 and
    8b-fp16 share a layout). A failed lookup leaves the rule-of-thumb estimate for that size."""
    if registry is None:
        if offline:  # tests and callers that supply their own pages stay off the network
            return
        from .io import ollama_layout
        registry = ollama_layout.layouts
    sizes: dict[str, list[dict]] = {}
    for o in options:
        tag = o["label"].split(":", 1)[1] if ":" in o["label"] else "latest"
        sizes.setdefault(_QUANT_SUFFIX.sub("", tag), []).append(o)
    probe = {key: min(group, key=lambda o: o["weights_bytes"])["label"].split(":", 1)[-1] for key, group in sizes.items()}
    try:
        found = registry(name, sorted(set(probe.values())))
    except Exception:  # noqa: BLE001 - the layout is a refinement; never fail the whole answer for it
        return
    for key, group in sizes.items():
        arch = found.get(probe[key])
        for o in group:
            if arch:
                o["arch"] = arch


def _hf_options(repo: str, api=None) -> tuple[list[dict], dict | None, str]:
    from . import hub
    hub.check_repo(repo)
    files, info = hub._siblings(repo, api)
    arch = _hf_arch(repo, info, api)
    quants = [q for q in hub.gguf_groups(files) if not HELPER_GGUF.search(q["name"].rsplit("/", 1)[-1])]
    if quants:
        options = []
        labels = {quant_label(q["name"]) for q in quants}
        for q in quants:
            label = quant_label(q["name"])
            if K_ALIAS.get(label) in labels:
                continue
            options.append({"label": label, "weights_bytes": q["bytes"], "exact": True,
                            "run": f"ollama run hf.co/{repo}:{label}" if SAFE_LABEL.fullmatch(label) else None})
        return options, arch, "huggingface-gguf"
    params = _hf_params(info)
    if not params:
        raise FitError(f"{repo} reports no parameter count, so its memory cannot be estimated.")
    return [{"label": q, "weights_bytes": int(params * bpw / 8), "exact": False, "run": None}
            for q, bpw in QUANT_BPW.items()], arch, "huggingface"


def _hf_params(info) -> int | None:
    st = getattr(info, "safetensors", None)
    params = getattr(st, "parameters", None) if st is not None else None
    if isinstance(params, dict) and params:
        from . import hub
        _, packed = hub.weights_size(params)
        return None if packed else sum(params.values())
    return getattr(st, "total", None) or None


def _hf_arch(repo: str, info, api=None) -> dict | None:
    """config.json of the repo, or of its base model (GGUF repos usually lack one)."""
    from . import hub
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None) or {}
    base = card.get("base_model") if hasattr(card, "get") else getattr(card, "base_model", None)
    candidates = [repo] + ([base] if isinstance(base, str) else list(base or []))[:1]
    for candidate in candidates:
        try:
            path = hub._api(api).hf_hub_download(candidate, "config.json")
            with open(path, encoding="utf-8") as f:
                arch = arch_from_config(json.load(f))
        except Exception:  # missing file, gated repo, offline: fall back to the next candidate
            continue
        if arch:
            return arch
    return None


# ---------------------------------------------------------------- Ollama setup
def setup_commands(result: dict, target: str, source: str) -> dict:
    best = next((r for r in result["rows"] if r["label"] == result["recommended"]), None)
    out = {"run": best["run"] if best else None, "env": [], "modelfile": None}
    if result.get("kv_suggested"):
        os_name = result["machine"]["os"]
        pairs = [("OLLAMA_FLASH_ATTENTION", "1"), ("OLLAMA_KV_CACHE_TYPE", result["kv_type"])]
        if os_name == "Windows":
            out["env"] = [f"setx {k} {v}" for k, v in pairs] + ["Quit Ollama from the system tray and start it again."]
        elif os_name == "macOS":
            out["env"] = [f"launchctl setenv {k} {v}" for k, v in pairs] + [
                "Quit the Ollama app and open it again. This lasts until you restart the Mac; run it again then."]
        else:
            out["env"] = ["sudo systemctl edit ollama   # add under [Service]:"] + \
                [f'Environment="{k}={v}"' for k, v in pairs] + ["sudo systemctl restart ollama"]
    if best and best["run"] and result["context"]:
        name = best["run"].removeprefix("ollama run ")
        out["modelfile"] = f"FROM {name}\nPARAMETER num_ctx {result['context']}\n"
    return out
