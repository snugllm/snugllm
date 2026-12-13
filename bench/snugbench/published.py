"""Big new models, measured from the GGUF files their makers publish.

The main run converts every model from its original weights, which needs the whole 16-bit model on disk and in
memory. Models such as Qwen4-35B-A3B (about 106 GiB at 16 bits) cannot be converted on a 48 GB computer, so this
track downloads the quantized files published on Hugging Face instead and measures what a user meets:

  * size on disk, the peak memory of llama.cpp, and speed at the baseline settings;
  * whether the pinned Ollama loads the file, and the memory Ollama reports at its own default context and at
    fixed ones, next to SnugLLM's estimate for the same file and context;
  * the version a plain `ollama pull` gives (optional, `pull_default`), measured the same way;
  * quality only where one of the published files can serve as the reference (`quality_reference`). That is a
    comparison with another quantized file, not with the 16-bit model, and is reported as such, never graded.

Every step is recorded in the same job log under `pub_*` keys, so it resumes like the main run."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from . import tools
from .manifest import safe_name
from .pipeline import Env, StepError, _run_ok, _signature, eval_text, library_offer, ollama_loads, step

SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.I)
DISK_CUSHION = 8 * 2**30
PROMPT = "In one short sentence, what is the capital of France?"


def files_for(files: list[tuple[str, int]], quant: str) -> list[tuple[str, int]]:
    """The file, or every shard, that holds this quantization; projectors, drafts and imatrix files excluded.
    'Q4_K' and 'Q4_K_M' are different files here: the name must match exactly."""
    from snugllm.fit import HELPER_GGUF, quant_label
    picked = []
    for name, size in files:
        base = name.rsplit("/", 1)[-1]
        if not base.lower().endswith(".gguf") or HELPER_GGUF.search(base):
            continue
        if quant_label(SHARD.sub("", base).removesuffix(".gguf")).upper() == quant.upper():
            picked.append((name, size))
    picked.sort()
    shards = [SHARD.search(n.rsplit("/", 1)[-1]) for n, _ in picked]
    if any(shards):
        totals = {int(x.group(2)) for x in shards if x}
        if not all(shards) or len(totals) != 1 or len(picked) != totals.pop():
            raise StepError(f"the {quant} shards are incomplete or mixed: {[n for n, _ in picked]}")
    elif len(picked) > 1:
        raise StepError(f"more than one {quant} file, so which one to measure is unclear: {[n for n, _ in picked]}")
    return picked


def tag_for(repo: str, quant: str) -> str:
    return f"snugbench-pub-{re.sub(r'[^a-z0-9._-]+', '-', safe_name(repo).lower())}:{quant.lower()}"


def quant_keys(repo: str, entry: dict, m, q: str) -> list[str]:
    out = [f"pub_download|{repo}|{q}", f"pub_footprint|{repo}|{q}", f"pub_speed|{repo}|{q}|{_signature(m.baseline)}"]
    if entry["quality_reference"]:
        out.append(f"pub_quality|{repo}|{q}")
    if m.ollama_version:
        out.append(f"pub_ollama|{repo}|{q}")
    return out


def keys(repo: str, entry: dict, m) -> list[str]:
    """Every step of one published model; it is complete when all of them have succeeded."""
    out = [k for q in entry["quants"] for k in quant_keys(repo, entry, m, q)]
    if entry["library"]:
        out.append(f"pub_library|{repo}")
        if entry["pull_default"] and m.ollama_version:
            out.append(f"pub_default|{repo}")
    return out


def process(env: Env, repo: str, index: str = "", *, download_only: bool = False) -> bool:
    """Everything for one published model. Returns True when every step succeeded."""
    m = env.manifest
    entry = m.published[repo]
    name = safe_name(repo)
    gdir, logs = env.work / "published" / name, env.results / "logs" / f"published-{name}"
    kld = env.work / "kld" / f"published-{name}.kld"
    ref = entry["quality_reference"]
    env.say(f"{index} {repo} (published GGUF files)")
    ok = True
    listing: dict = {}

    def files() -> tuple[str, list]:
        if not listing:
            revision, found = env.list_files(repo, env.lock.get(repo, {}).get("revision"))
            env.lock.setdefault(repo, {})["revision"] = revision
            env.save_lock()
            listing.update(revision=revision, files=found)
        return listing["revision"], listing["files"]

    def ensure(quant: str) -> Path | None:
        """Local path of the (first) file of this quantization, downloaded when it is not on disk."""
        nonlocal ok
        key = f"pub_download|{repo}|{quant}"
        rec = env.store.get(key) if env.store.done(key) else None
        if rec and all((gdir / n).is_file() for n in rec["files"]):
            return gdir / rec["files"][0]
        if rec:
            key = f"{key}|again-{len(env.store.records)}"  # a finished run removed the files

        def fetch() -> dict:
            revision, found = files()
            chosen = files_for(found, quant)
            if not chosen:
                raise StepError(f"{repo} has no {quant} file")
            size = sum(s for _, s in chosen)
            gdir.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(gdir).free < size + DISK_CUSHION:
                raise StepError(f"not enough free disk: about {(size + DISK_CUSHION) / 2**30:.0f} GiB are needed")
            env.fetch_files(repo, [n for n, _ in chosen], gdir, revision)
            for n, s in chosen:
                p = gdir / n
                if not p.is_file() or (s and p.stat().st_size != s):
                    raise StepError(f"{n} did not download completely")
            from snugllm.io.ollama_layout import parse_gguf_arch
            with open(gdir / chosen[0][0], "rb") as fh:  # the first shard holds the metadata
                arch = parse_gguf_arch(fh.read(8 * 2**20))
            return {"quant": quant, "files": [n for n, _ in chosen], "bytes": size, "revision": revision, "arch": arch}
        rec = step(env, key, "pub_download", repo, fetch)
        if not rec:
            ok = False
            return None
        return gdir / rec["files"][0]

    def record(quant: str) -> dict:
        return next((r for r in reversed(env.store.records) if r.get("ok") and r.get("kind") == "pub_download"
                     and r.get("repo") == repo and r.get("quant") == quant), {})

    def footprint(quant: str, first: Path) -> None:
        nonlocal ok
        b = m.baseline

        def run_it() -> dict:
            cmd = tools.bench_cmd(env.llama["bench"], first, ngl=b["ngl"], flash_attn=b["flash_attn"], kv=b["kv"],
                                  depth=0, prompt=m.speed["prompt_tokens"], gen=16, reps=1)
            result = _run_ok(env, cmd, logs / f"footprint-{quant}.log")
            return {"quant": quant, "rss_bytes": result["rss_bytes"], "wall_seconds": round(result["seconds"], 2),
                    "file_bytes": record(quant).get("bytes"), "cmd": cmd}
        if not step(env, f"pub_footprint|{repo}|{quant}", "pub_footprint", repo, run_it):
            ok = False

    def speed(quant: str, first: Path) -> None:
        nonlocal ok
        b, sp = m.baseline, m.speed

        def run_it() -> dict:
            cmd = tools.bench_cmd(env.llama["bench"], first, ngl=b["ngl"], flash_attn=b["flash_attn"], kv=b["kv"],
                                  depth=b["depth"], prompt=sp["prompt_tokens"], gen=sp["gen_tokens"], reps=sp["repetitions"])
            out = tools.parse_bench_json(tools.read_log(_run_ok(env, cmd, logs / f"speed-{quant}.log")))
            env.sleep(sp["cooldown_seconds"])
            return {"quant": quant, "settings": b, "cmd": cmd, "conditions": tools.conditions(), **out}
        if not step(env, f"pub_speed|{repo}|{quant}|{_signature(b)}", "pub_speed", repo, run_it):
            ok = False

    def quality(quant: str, first: Path, key: str | None = None) -> None:
        nonlocal ok
        q, is_ref = m.quality, quant == ref

        def score() -> dict:
            text = eval_text(env)
            kld.parent.mkdir(parents=True, exist_ok=True)
            if not is_ref and not kld.is_file():
                reference_logits()
            cmd = tools.perplexity_cmd(env.llama["perplexity"], first, text, context=q["context"], chunks=q["chunks"],
                                       ngl=m.baseline["ngl"], kld_base=kld, compare=not is_ref)
            result = _run_ok(env, cmd, logs / f"quality-{quant}.log")
            return {"quant": quant, "reference": ref, "context": q["context"], "chunks": q["chunks"], "cmd": cmd,
                    **tools.parse_perplexity(tools.read_log(result))}
        if not step(env, key or f"pub_quality|{repo}|{quant}", "pub_quality", repo, score):
            ok = False

    def reference_logits() -> None:
        first = ensure(ref)
        if not first:
            raise StepError(f"the reference {ref} could not be downloaded")
        quality(ref, first)
        if not kld.is_file():  # scored earlier, but its saved logits were cleaned up since
            quality(ref, first, key=f"pub_quality|{repo}|{ref}|logits-{len(env.store.records)}")
        if not kld.is_file():
            raise StepError(f"the {ref} reference run saved no logits to compare against")

    def check_ollama() -> str:
        found = env.ollama_version()
        if found != m.ollama_version:
            raise StepError(f"Ollama {found} is running, but the manifest pins {m.ollama_version}")
        return found

    def answer(tag: str) -> dict:
        reply = env.ollama_generate(tag, PROMPT)
        tokens, nanos = reply.get("eval_count") or 0, reply.get("eval_duration") or 0
        if not tokens:
            raise StepError("Ollama loaded the model but generated nothing")
        return {"tokens": tokens, "tg": round(tokens / nanos * 1e9, 2) if nanos else None,
                "reply": str(reply.get("response", ""))[:200]}

    def in_ollama(quant: str, first: Path) -> None:
        """Create the model in Ollama from the published file, make it answer, then measure its memory."""
        nonlocal ok

        def run_it() -> dict:
            version = check_ollama()
            rec = record(quant)
            source, merged = first, None
            if len(rec.get("files", [])) > 1:  # Ollama is given one file: join the shards with llama.cpp's tool
                split = env.llama.get("gguf_split")
                if not split:
                    raise StepError("this llama.cpp build has no llama-gguf-split to join the shards for Ollama")
                merged = gdir / f"{name}-{quant}-joined.gguf"
                _run_ok(env, [str(split), "--merge", str(first), str(merged)], logs / f"join-{quant}.log")
                source = merged
            tag = tag_for(repo, quant)
            modelfile = gdir / f"Modelfile-{quant}"
            modelfile.write_text(f"FROM ./{source.name}\n", encoding="utf-8")
            try:
                _run_ok(env, ["ollama", "create", tag, "-f", str(modelfile.resolve())], logs / f"ollama-create-{quant}.log")
            finally:
                if merged:
                    merged.unlink(missing_ok=True)  # Ollama keeps its own copy
            said = answer(tag)
            arch = rec.get("arch")
            loads = ollama_loads(env, tag, arch, (arch or {}).get("max_context"), rec.get("bytes"))
            return {"quant": quant, "tag": tag, "ollama_version": version, "joined": merged is not None,
                    "file_bytes": rec.get("bytes"), "loads": loads, **said}
        if not step(env, f"pub_ollama|{repo}|{quant}", "pub_ollama", repo, run_it):
            ok = False

    def library() -> None:
        default, prefix = entry["library"][0], (entry["library"][1] if len(entry["library"]) > 1 else None)
        step(env, f"pub_library|{repo}", "pub_library", repo,
             lambda: library_offer(env.library_tags(default.split(":")[0]), default, prefix))  # informative only

    def plain_pull() -> None:
        """What `ollama run <default tag>` gives: pulled from the library, then measured like the files above."""
        nonlocal ok
        default = entry["library"][0]

        def run_it() -> dict:
            version = check_ollama()
            _run_ok(env, ["ollama", "pull", default], logs / "ollama-pull.log")
            full = default if ":" in default else f"{default}:latest"
            local = next((x for x in env.ollama_request("/api/tags", None, timeout=30).get("models", [])
                          if x.get("name") == full or x.get("model") == full), {})
            said = answer(default)
            arch = next((record(q).get("arch") for q in entry["quants"] if record(q).get("arch")), None)
            loads = ollama_loads(env, default, arch, (arch or {}).get("max_context"), local.get("size"))
            return {"tag": default, "ollama_version": version, "file_bytes": local.get("size"),
                    "digest": local.get("digest"), "loads": loads, "estimate_layout": "from the published files", **said}
        if not step(env, f"pub_default|{repo}", "pub_default", repo, run_it):
            ok = False

    try:
        if all(env.store.done(k) for k in keys(repo, entry, m)):
            env.say("  already complete")
            return True
        if download_only:  # safe beside another run: network and disk only, nothing measured, nothing removed
            return all([ensure(q) is not None for q in entry["quants"]])
        if entry["library"] and not env.store.done(f"pub_library|{repo}"):
            library()
        for quant in entry["quants"]:
            if all(env.store.done(k) for k in quant_keys(repo, entry, m, quant)):
                continue
            first = ensure(quant)
            if not first:
                continue
            if not env.store.done(f"pub_footprint|{repo}|{quant}"):
                footprint(quant, first)
            if not env.store.done(f"pub_speed|{repo}|{quant}|{_signature(m.baseline)}"):
                speed(quant, first)
            if ref and not env.store.done(f"pub_quality|{repo}|{quant}"):
                quality(quant, first)
            if m.ollama_version and not env.store.done(f"pub_ollama|{repo}|{quant}"):
                in_ollama(quant, first)
            if quant != ref:
                _remove(gdir, record(quant))  # keep only the reference until the end
        if entry["pull_default"] and m.ollama_version and not env.store.done(f"pub_default|{repo}"):
            plain_pull()
    except (RuntimeError, OSError) as e:
        env.say(f"    FAILED: {e}")
        env.store.add({"key": f"pub_model|{repo}", "kind": "pub_model", "repo": repo, "ok": False, "error": str(e)[:600]})
        ok = False
    if ok:
        kld.unlink(missing_ok=True)
        if ref:
            _remove(gdir, record(ref))
        env.store.add({"key": f"pub_model|{repo}", "kind": "pub_model", "repo": repo, "ok": True})
    return ok


def _remove(gdir: Path, rec: dict) -> None:
    """Free the disk a measured file took; it can be downloaded again from its pinned revision."""
    for n in rec.get("files", []):
        (gdir / n).unlink(missing_ok=True)


def run_all(env: Env, only: list[str] | None = None, *, download_only: bool = False) -> dict:
    from .pipeline import load_lock
    env.lock.update(load_lock(env.results))
    repos = [r for r in (env.manifest.published or {}) if not only or r in only]
    summary = {"ok": [], "failed": [], "ollama_tags": []}
    for i, repo in enumerate(repos, 1):
        good = process(env, repo, f"[{i}/{len(repos)}]", download_only=download_only)
        summary["ok" if good else "failed"].append(repo)
        summary["ollama_tags"] += [r["tag"] for k in keys(repo, env.manifest.published[repo], env.manifest)
                                   if k.startswith(("pub_ollama|", "pub_default|")) and (r := env.store.get(k))
                                   and r.get("ok")]
    return summary
