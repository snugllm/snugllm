"""The run: download, convert, quantize, then measure every file. Every step is recorded as one line in
results/jobs.jsonl, so an interrupted run resumes where it stopped and a finished one can be audited."""
from __future__ import annotations

import io
import json
import re
import shutil
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from . import tools
from .manifest import Manifest, safe_name, sweep_settings

# bits per weight over a whole file; the K-quants keep some tensors at higher precision
BPW = {"Q8_0": 8.5, "Q6_K": 6.6, "Q5_K_M": 5.7, "Q5_K_S": 5.5, "Q5_0": 5.5, "Q4_K_M": 4.9, "Q4_K_S": 4.6, "Q4_0": 4.5,
       "Q3_K_L": 4.3, "Q3_K_M": 4.0, "Q3_K_S": 3.5, "Q2_K": 3.2, "IQ4_XS": 4.3, "IQ4_NL": 4.5}
MAX_EVAL_ZIP = 64 * 2**20
EVAL_MEMBER = "wikitext-2-raw/wiki.test.raw"


class StepError(RuntimeError):
    pass


def _ollama_version() -> str:
    from snugllm.io.ollama import _local_request
    return str(_local_request("/api/version").get("version"))


def _ollama_generate(tag: str, prompt: str) -> dict:
    from snugllm.io.ollama import _generate
    return _generate(tag, prompt, context_length=512, max_tokens=32)


def _ollama_request(endpoint: str, payload: dict | None = None, timeout: float = 600) -> dict:
    from snugllm.io.ollama import _local_request
    return _local_request(endpoint, payload, timeout=timeout)


def _library_tags(model: str) -> list[dict]:
    from snugllm.io import ollama_library
    return ollama_library.tags(model)


# Contexts the reference file is loaded at in Ollama: None is whatever Ollama chooses by itself.
OLLAMA_CONTEXTS = (None, 4096, 32768)
_TAG_QUANT = re.compile(r"(?:i?q\d(?:_[a-z0-9]+)*|nvfp4|mxfp4|fp16|bf16|f16)", re.I)


def tag_quant(suffix: str) -> str | None:
    """'q4_K_M' -> 'Q4_K_M', 'fp16' -> 'F16'; None when the text is not just a quantization name."""
    if not _TAG_QUANT.fullmatch(suffix):
        return None
    up = suffix.upper()
    return "F16" if up in ("FP16", "F16") else ("BF16" if up == "BF16" else up)


def library_offer(rows: list[dict], default: str, prefix: str | None) -> dict:
    """What `ollama pull` can get for one model: the default tag's version and every quantization of the same release."""
    by_tag = {r["tag"]: r for r in rows}
    if default not in by_tag:
        raise StepError(f"{default} is not in the Ollama library")
    offered = {}
    for r in rows:
        if prefix and r["tag"].startswith(prefix) and (q := tag_quant(r["tag"][len(prefix):])):
            offered[q] = {"tag": r["tag"], "size": r.get("size"), "id": r.get("id")}
    d = by_tag[default]
    same = next((q for q, o in offered.items() if o["id"] and o["id"] == d.get("id")), None)
    return {"default_tag": default, "default_size": d.get("size"), "default_quant": same,
            "default_is_this_release": bool(same) or not prefix, "offered": sorted(offered),
            "tags": offered}


def ollama_loads(env, tag: str, arch: dict | None, window: int | None, size: int) -> list[dict]:
    """Load `tag` at Ollama's own default context and at fixed ones, from nothing each time, and record the
    memory Ollama reports next to SnugLLM's estimate for the same file and context. Unloads it at the end."""
    from snugllm import fit
    loads = []
    full = tag if ":" in tag else f"{tag}:latest"

    def running() -> dict | None:
        return next((x for x in env.ollama_request("/api/ps", None, timeout=30).get("models", [])
                     if x.get("name") == full or x.get("model") == full), None)

    def unload() -> None:
        if running():
            env.ollama_request("/api/generate", {"model": tag, "keep_alive": 0}, timeout=120)

    for asked in OLLAMA_CONTEXTS:
        if asked and window and asked > window:
            continue
        unload()  # each load starts from nothing, so the context asked for is the one measured
        payload = {"model": tag, "prompt": "", "stream": False, "keep_alive": "5m"}
        if asked:
            payload["options"] = {"num_ctx": asked}
        env.ollama_request("/api/generate", payload, timeout=1800)
        entry = running()
        if not entry:
            raise StepError(f"Ollama did not list {tag} as loaded")
        context = entry.get("context_length") or asked
        estimate = fit.total_bytes(size, fit.kv_cache_bytes(arch, context), context) if context and size else None
        loads.append({"asked": asked, "context": context, "size": entry.get("size"),
                      "size_vram": entry.get("size_vram"), "estimate": estimate})
    unload()
    return loads


class Store:
    """Append-only job log. A step counts as done only when its latest record succeeded."""

    def __init__(self, path: Path):
        self.path = path
        self.records: list[dict] = []
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        self.records.append(json.loads(line))
                    except ValueError:
                        pass  # a line cut off by a crash; the step will simply run again

    def get(self, key: str) -> dict | None:
        found = [r for r in self.records if r.get("key") == key]
        return found[-1] if found else None

    def done(self, key: str) -> bool:
        r = self.get(key)
        return bool(r and r.get("ok"))

    def add(self, record: dict) -> dict:
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
        self.records.append(record)
        return record


@dataclass
class Env:
    manifest: Manifest
    work: Path
    results: Path
    store: Store
    llama: dict                      # {"bench", "perplexity", "quantize": Path, "converter": (python, script)}
    run: Callable = tools.run_measured
    sleep: Callable = time.sleep
    download: Callable | None = None  # (repo, dest, revision) -> revision
    check_source: Callable | None = None
    say: Callable = print
    ollama_version: Callable = _ollama_version
    ollama_generate: Callable = _ollama_generate
    ollama_request: Callable = _ollama_request
    library_tags: Callable = _library_tags
    list_files: Callable | None = None   # (repo, revision) -> (revision, [(path, bytes)]): published GGUF repos
    fetch_files: Callable | None = None  # (repo, paths, dest, revision) -> None
    lock: dict = field(default_factory=dict)

    @property
    def lock_path(self) -> Path:
        return self.results / "models.lock.json"

    def save_lock(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path.write_text(json.dumps(self.lock, indent=2, sort_keys=True), encoding="utf-8")


def load_lock(results: Path) -> dict:
    p = results / "models.lock.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


# ---------------------------------------------------------------- a recorded step
def step(env: Env, key: str, kind: str, repo: str, fn: Callable[[], dict], **extra) -> dict | None:
    """Run `fn` unless this step already succeeded. Failures are recorded and returned as None."""
    if env.store.done(key):
        return env.store.get(key)
    started = time.monotonic()
    env.say(f"  {kind}: {key}")
    try:
        payload = fn()
        return env.store.add({"key": key, "kind": kind, "repo": repo, "ok": True,
                              "seconds": round(time.monotonic() - started, 2), **extra, **payload})
    except (RuntimeError, OSError, ValueError, KeyError) as e:  # StepError, ToolError and the build errors
        env.say(f"    FAILED: {e}")
        env.store.add({"key": key, "kind": kind, "repo": repo, "ok": False, "error": str(e)[:600],
                       "seconds": round(time.monotonic() - started, 2), **extra})
        return None


def _run_ok(env: Env, cmd: list[str], log: Path, timeout: float = 6 * 3600) -> dict:
    result = env.run(cmd, log, timeout=timeout)
    if result.get("timed_out"):
        raise StepError(f"timed out after {timeout:.0f} s ({log.name})")
    if result["code"] != 0:
        tail = " | ".join(tools.read_log(result).strip().splitlines()[-4:])
        raise StepError(f"exit {result['code']}: {tail[:400]}")
    return result


# ---------------------------------------------------------------- shared inputs
def eval_text(env: Env) -> Path:
    """The scoring text. Downloaded once; its hash is pinned on first use and checked after that."""
    dest = env.work / "eval" / "wiki.test.raw"
    url = env.manifest.quality["eval_text_url"]
    pinned = env.lock.get("eval_text", {}).get("sha256")
    if dest.is_file() and pinned and tools.file_sha256(dest) == pinned:
        return dest
    request = urllib.request.Request(url, headers={"User-Agent": "snugbench"})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 (https URL from the manifest)
        raw = response.read(MAX_EVAL_ZIP + 1)
    if len(raw) > MAX_EVAL_ZIP:
        raise StepError("the evaluation text download is unexpectedly large")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        data = z.read(EVAL_MEMBER)  # one named member, never extractall
    import hashlib
    digest = hashlib.sha256(data).hexdigest()
    if pinned and digest != pinned:
        raise StepError(f"the evaluation text changed (sha256 {digest[:12]} but {pinned[:12]} is pinned)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    env.lock["eval_text"] = {"url": url, "sha256": digest, "bytes": len(data)}
    env.save_lock()
    return dest


def disk_needed(f16_bytes: int, quants) -> int:
    return int(f16_bytes * (1 + sum(BPW[q] for q in quants) / 16)) + 8 * 2**30  # base + quants + logits cushion


# ---------------------------------------------------------------- one model
def process_model(env: Env, repo: str, index: str = "") -> bool:
    """Everything for one model. Returns True when every step succeeded."""
    m = env.manifest
    name = safe_name(repo)
    src, gdir, logs = env.work / "src" / name, env.work / "gguf" / name, env.results / "logs" / name
    base = gdir / f"{name}-{m.base_type.upper()}.gguf"
    kld = env.work / "kld" / f"{name}.kld"
    env.say(f"{index} {repo}")
    ok = True

    # -- download (lazy: only when a later step needs the files)
    ctx_window = (env.store.get(f"download|{repo}") or {}).get("max_context")

    def ensure_source() -> None:
        nonlocal ctx_window
        if (src / "config.json").is_file() and env.store.done(f"download|{repo}"):
            return
        # a finished model had its source folder removed to save disk; fetching again is a new recorded step
        key = f"download|{repo}" if not env.store.done(f"download|{repo}") else f"download|{repo}|again-{len(env.store.records)}"

        def fetch() -> dict:
            revision = env.download(repo, src, env.lock.get(repo, {}).get("revision"))
            env.lock.setdefault(repo, {})["revision"] = revision
            env.save_lock()
            env.check_source(src)
            config = json.loads((src / "config.json").read_text(encoding="utf-8"))
            window = (config.get("text_config") or {}).get("max_position_embeddings") or config.get("max_position_embeddings")
            return {"revision": revision, "max_context": window if isinstance(window, int) else None,
                    "source_bytes": sum(p.stat().st_size for p in src.glob("*.safetensors"))}
        rec = step(env, key, "download", repo, fetch)
        if not rec:
            raise StepError("download failed")
        ctx_window = rec.get("max_context")

    def ensure_base() -> Path:
        if base.is_file():
            return base
        ensure_source()
        need = disk_needed((env.store.get(f"download|{repo}") or {}).get("source_bytes", 0), m.quants)
        gdir.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(gdir).free < need:
            raise StepError(f"not enough free disk: about {need / 2**30:.0f} GiB are needed for this model")
        python, script = env.llama["converter"]

        def convert() -> dict:
            _run_ok(env, tools.convert_cmd(python, script, src, base, m.base_type), logs / "convert.log")
            return {"bytes": base.stat().st_size, "sha256": tools.file_sha256(base)}
        if not step(env, f"convert|{repo}", "convert", repo, convert) and not base.is_file():
            raise StepError("conversion failed")
        return base

    def measure(label: str, gguf: Path, settings: dict) -> None:
        nonlocal ok
        sig = _signature(settings)
        sp = m.speed

        def speed() -> dict:
            cmd = tools.bench_cmd(env.llama["bench"], gguf, ngl=settings["ngl"], flash_attn=settings["flash_attn"],
                                  kv=settings["kv"], depth=settings["depth"], prompt=sp["prompt_tokens"],
                                  gen=sp["gen_tokens"], reps=sp["repetitions"])
            result = _run_ok(env, cmd, logs / f"speed-{label}-{sig}.log")
            out = tools.parse_bench_json(tools.read_log(result))
            env.sleep(sp["cooldown_seconds"])
            return {"quant": label, "settings": settings, "cmd": cmd, "conditions": tools.conditions(), **out}
        if not step(env, f"speed|{repo}|{label}|{sig}", "speed", repo, speed):
            ok = False

    def footprint(label: str, gguf: Path) -> None:
        nonlocal ok
        b = m.baseline

        def run_it() -> dict:
            cmd = tools.bench_cmd(env.llama["bench"], gguf, ngl=b["ngl"], flash_attn=b["flash_attn"], kv=b["kv"],
                                  depth=0, prompt=m.speed["prompt_tokens"], gen=16, reps=1)
            result = _run_ok(env, cmd, logs / f"footprint-{label}.log")
            return {"quant": label, "rss_bytes": result["rss_bytes"], "wall_seconds": round(result["seconds"], 2),
                    "file_bytes": gguf.stat().st_size, "cmd": cmd}
        if not step(env, f"footprint|{repo}|{label}", "footprint", repo, run_it):
            ok = False

    def quality(label: str, gguf: Path, *, is_base: bool, key: str | None = None) -> None:
        nonlocal ok
        q = m.quality

        def score() -> dict:
            text = eval_text(env)
            kld.parent.mkdir(parents=True, exist_ok=True)
            if not is_base and not kld.is_file():
                ensure_base_quality()
            cmd = tools.perplexity_cmd(env.llama["perplexity"], gguf, text, context=q["context"], chunks=q["chunks"],
                                       ngl=m.baseline["ngl"], kld_base=kld, compare=not is_base)
            result = _run_ok(env, cmd, logs / f"quality-{label}.log")
            return {"quant": label, "context": q["context"], "chunks": q["chunks"], "cmd": cmd,
                    **tools.parse_perplexity(tools.read_log(result))}
        if not step(env, key or f"quality|{repo}|{label}", "quality", repo, score):
            ok = False

    def ensure_base_quality() -> None:
        label = m.base_type.upper()
        quality(label, ensure_base(), is_base=True)
        if not kld.is_file():  # the reference score was recorded earlier but its logits were cleaned up
            quality(label, ensure_base(), is_base=True, key=f"quality|{repo}|{label}|logits-{len(env.store.records)}")
        if not kld.is_file():
            raise StepError("the 16-bit reference run saved no logits to compare against")

    def ensure_quant(quant: str) -> Path | None:
        """The quantized file, built if it is not on disk (again, if a finished run did not keep it)."""
        nonlocal ok
        out = gdir / f"{name}-{quant}.gguf"
        key = f"quantize|{repo}|{quant}"
        if out.is_file() and env.store.done(key):
            return out
        f16 = ensure_base()
        if env.store.done(key):
            key = f"{key}|again-{len(env.store.records)}"

        def make() -> dict:
            _run_ok(env, tools.quantize_cmd(env.llama["quantize"], f16, out, quant), logs / f"quantize-{quant}.log")
            from snugllm.io.ollama_layout import parse_gguf_arch
            with open(out, "rb") as fh:
                arch = parse_gguf_arch(fh.read(512 * 1024))
            return {"quant": quant, "bytes": out.stat().st_size, "sha256": tools.file_sha256(out), "arch": arch}
        if not step(env, key, "quantize", repo, make):
            ok = False
            return None
        return out

    def packing(label: str, files: Callable[[], list]) -> None:
        """Packed size, time and memory for these files. Measured in memory, so no extra disk is used."""
        nonlocal ok

        def run_it() -> dict:
            sources = files()
            if not sources:
                raise StepError("there is nothing to pack")
            total = {"bytes": 0, "packed_bytes": 0, "pack_seconds": 0.0, "unpack_seconds": 0.0}
            peaks = []
            for i, source in enumerate(sources):
                result = _run_ok(env, tools.pack_cmd(source), logs / f"pack-{label}-{i}.log")
                out = tools.parse_pack(tools.read_log(result))
                total["bytes"] += out["size"]
                total["packed_bytes"] += out["packed"]
                total["pack_seconds"] = round(total["pack_seconds"] + out["pack_seconds"], 2)
                total["unpack_seconds"] = round(total["unpack_seconds"] + out["unpack_seconds"], 2)
                if result["rss_bytes"]:
                    peaks.append(result["rss_bytes"])
            return {"label": label, "rss_bytes": max(peaks) if peaks else None, **total}
        if not step(env, f"pack|{repo}|{label}", "pack", repo, run_it):
            ok = False

    def load_in_ollama(quant: str, gguf: Path) -> None:
        nonlocal ok

        def run_it() -> dict:
            found = env.ollama_version()
            if found != m.ollama_version:
                raise StepError(f"Ollama {found} is running, but the manifest pins {m.ollama_version}")
            tag = f"snugbench-{re.sub(r'[^a-z0-9._-]+', '-', name.lower())}:{quant.lower()}"
            modelfile = gdir / "Modelfile"
            modelfile.write_text(f"FROM ./{gguf.name}\n", encoding="utf-8")
            _run_ok(env, ["ollama", "create", tag, "-f", str(modelfile.resolve())], logs / "ollama-create.log")
            reply = env.ollama_generate(tag, "In one short sentence, what is the capital of France?")
            tokens, nanos = reply.get("eval_count") or 0, reply.get("eval_duration") or 0
            if not tokens:
                raise StepError("Ollama loaded the model but generated nothing")
            return {"quant": quant, "tag": tag, "ollama_version": found, "tokens": tokens,
                    "tg": round(tokens / nanos * 1e9, 2) if nanos else None, "reply": str(reply.get("response", ""))[:200]}
        if not step(env, f"ollama|{repo}|{quant}", "ollama", repo, run_it):
            ok = False

    def ollama_memory(quant: str, gguf: Path) -> None:
        """Load the file in Ollama at its own default context and at fixed ones; record the memory Ollama reports.
        This is what a user meets: the file size is not the memory a model needs."""
        nonlocal ok
        loaded = env.store.get(f"ollama|{repo}|{quant}") or {}
        q = env.store.get(f"quantize|{repo}|{quant}") or {}

        def run_it() -> dict:
            tag = loaded.get("tag")
            if not tag:
                raise StepError("the model was not loaded in Ollama")
            modelfile = gdir / "Modelfile"
            modelfile.write_text(f"FROM ./{gguf.name}\n", encoding="utf-8")
            _run_ok(env, ["ollama", "create", tag, "-f", str(modelfile.resolve())], logs / "ollama-create.log")
            arch, size = q.get("arch"), gguf.stat().st_size
            window = (arch or {}).get("max_context") or ctx_window
            return {"quant": quant, "tag": tag, "file_bytes": size, "loads": ollama_loads(env, tag, arch, window, size)}
        if not step(env, f"ollama_memory|{repo}|{quant}", "ollama_memory", repo, run_it):
            ok = False

    def library() -> None:
        """What the Ollama library offers for this model. Only informative: a failure does not fail the model."""
        entry = (m.ollama_library or {}).get(repo, ())
        if entry is None:
            env.store.add({"key": f"library|{repo}", "kind": "library", "repo": repo, "ok": True, "in_library": False})
            return
        default, prefix = entry[0], (entry[1] if len(entry) > 1 else None)
        step(env, f"library|{repo}", "library", repo,
             lambda: {"in_library": True, **library_offer(env.library_tags(default.split(":")[0]), default, prefix)})

    try:
        label16 = m.base_type.upper()
        if m.ollama_library is not None and repo in m.ollama_library and not env.store.done(f"library|{repo}"):
            library()
        if all(env.store.done(k) for k in _all_keys(repo, m, ctx_window, label16)):
            env.say("  already complete")
            return True
        # 16-bit reference
        footprint_needed = not env.store.done(f"footprint|{repo}|{label16}")
        if footprint_needed or not env.store.done(f"quality|{repo}|{label16}"):
            b16 = ensure_base()
            footprint(label16, b16)
            quality(label16, b16, is_base=True)
        if not env.store.done(f"speed|{repo}|{label16}|{_signature(m.baseline)}"):
            measure(label16, ensure_base(), m.baseline)
        if m.pack:
            if not env.store.done(f"pack|{repo}|source"):
                def source_files() -> list:
                    ensure_source()
                    return sorted(src.glob("*.safetensors"))
                packing("source", source_files)
            if not env.store.done(f"pack|{repo}|{label16}"):
                packing(label16, lambda: [ensure_base()])
        # every quantization at the baseline
        for quant in m.quants:
            if all(env.store.done(k) for k in _quant_keys(repo, m, quant)):
                continue
            out = ensure_quant(quant)
            if not out:
                continue
            footprint(quant, out)
            measure(quant, out, m.baseline)
            quality(quant, out, is_base=False)
        # the reference quantization: one setting changed at a time, then packing and Ollama
        ref_quant = m.reference_quant
        pending = [settings for _factor, settings in sweep_settings(m, ctx_window)
                   if not env.store.done(f"speed|{repo}|{ref_quant}|{_signature(settings)}")]
        need_pack = m.pack and not env.store.done(f"pack|{repo}|{ref_quant}")
        need_ollama = m.ollama_version and not env.store.done(f"ollama|{repo}|{ref_quant}")
        need_memory = m.ollama_version and not env.store.done(f"ollama_memory|{repo}|{ref_quant}")
        if (pending or need_pack or need_ollama or need_memory) and (ref := ensure_quant(ref_quant)):
            for settings in pending:
                measure(ref_quant, ref, settings)
            if need_pack:
                packing(ref_quant, lambda: [ref])
            if need_ollama:
                load_in_ollama(ref_quant, ref)
            if need_memory and env.store.done(f"ollama|{repo}|{ref_quant}"):
                ollama_memory(ref_quant, ref)
    except (RuntimeError, OSError) as e:
        env.say(f"    FAILED: {e}")
        env.store.add({"key": f"model|{repo}", "kind": "model", "repo": repo, "ok": False, "error": str(e)[:600]})
        ok = False
    finally:
        _cleanup(env, repo, base, kld, src, gdir, name, ok)
    if ok:
        env.store.add({"key": f"model|{repo}", "kind": "model", "repo": repo, "ok": True})
    return ok


def _signature(s: dict) -> str:
    return f"ngl{s['ngl']}-fa{s['flash_attn']}-kv{s['kv']}-d{s['depth']}"


def _quant_keys(repo, m: Manifest, q: str) -> list[str]:
    return [f"quantize|{repo}|{q}", f"footprint|{repo}|{q}", f"speed|{repo}|{q}|{_signature(m.baseline)}",
            f"quality|{repo}|{q}"]


def _all_keys(repo, m: Manifest, ctx_window, label16: str) -> list[str]:
    keys = [f"footprint|{repo}|{label16}", f"quality|{repo}|{label16}", f"speed|{repo}|{label16}|{_signature(m.baseline)}"]
    for q in m.quants:
        keys += _quant_keys(repo, m, q)
    if m.pack:
        keys += [f"pack|{repo}|{label}" for label in ("source", label16, m.reference_quant)]
    if m.ollama_version:
        keys += [f"ollama|{repo}|{m.reference_quant}", f"ollama_memory|{repo}|{m.reference_quant}"]
    if m.ollama_library is not None and repo in m.ollama_library:
        keys.append(f"library|{repo}")
    if ctx_window is not None or not m.sweep:
        keys += [f"speed|{repo}|{m.reference_quant}|{_signature(s)}" for _f, s in sweep_settings(m, ctx_window)]
    else:
        keys.append(f"unknown-context|{repo}")  # never done, so the sweep still runs once the window is known
    return keys


def _cleanup(env: Env, repo: str, base: Path, kld: Path, src: Path, gdir: Path, name: str, ok: bool) -> None:
    """Free disk once a model is finished. A failed model keeps its files so the cause can be examined."""
    if not ok:
        return
    kld.unlink(missing_ok=True)
    base.unlink(missing_ok=True)
    shutil.rmtree(src, ignore_errors=True)
    keep = env.manifest.keep_ggufs
    for g in gdir.glob("*.gguf"):
        quant = g.stem.removeprefix(f"{name}-")
        if keep == "none" or (keep == "reference" and quant != env.manifest.reference_quant):
            g.unlink(missing_ok=True)


# ---------------------------------------------------------------- the whole run
def run_all(env: Env, only: list[str] | None = None) -> dict:
    env.lock.update(load_lock(env.results))
    repos = [r for r in env.manifest.models if not only or r in only]
    summary = {"ok": [], "failed": []}
    for i, repo in enumerate(repos, 1):
        good = process_model(env, repo, f"[{i}/{len(repos)}]")
        summary["ok" if good else "failed"].append(repo)
    return summary
