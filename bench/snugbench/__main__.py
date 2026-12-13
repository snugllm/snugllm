"""python -m snugbench <command> [--manifest bench/manifest.yaml]

  plan       what a full run will do, with rough sizes (changes nothing)
  preflight  check every model on Hugging Face and against the converter (downloads nothing large)
  setup      fetch the pinned llama.cpp tools and the evaluation text
  smoke      run the whole chain on one tiny model to confirm the tools accept our command lines
  run        do everything (resumable; --only REPO to limit it)
  report     write results/report.html, report.md and summary.json from what has been recorded
  showcase   write results/showcase.html: the public page on what SnugLLM gets a reader, from the same records
  published  big new models measured from their published GGUF files (results in results/published/);
             --download-only fetches them and measures nothing, so it is safe beside a running `run`
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import manifest as mf
from . import pipeline, report, tools

HERE = Path(__file__).resolve().parent.parent


def llama_tools(say=print) -> dict:
    """Pinned llama.cpp binaries and converter, fetched (and hash-checked) by SnugLLM's own build code."""
    from snugllm.execution import gguf_build
    quantize = gguf_build.ensure_quantize(lambda f, msg: None)
    python, script = gguf_build.ensure_converter(lambda f, msg: None)
    bin_dir = quantize.parent
    found = {name: gguf_build._find(bin_dir, f"llama-{name}") for name in ("bench", "perplexity")}
    missing = [n for n, p in found.items() if not p]
    if missing:
        raise SystemExit(f"llama.cpp {gguf_build.LLAMA_CPP_TAG} for this computer has no llama-{', llama-'.join(missing)}.")
    split = gguf_build._find(bin_dir, "llama-gguf-split")  # joins sharded files for Ollama (published models)
    return {"quantize": quantize, **found, "converter": (python, script), **({"gguf_split": split} if split else {})}


def check_repo(api, repo: str, supported: set[str]) -> dict:
    """One manifest entry against the Hub: exists, open, safetensors, not pre-quantized, no custom code, known class."""
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    out = {"repo": repo, "ok": False, "problems": []}
    try:
        info = api.model_info(repo, files_metadata=False)
    except RepositoryNotFoundError:
        out["problems"].append("not found")
        return out
    except GatedRepoError:
        out["problems"].append("gated: log in and accept the licence")
        return out
    except Exception as e:  # noqa: BLE001
        out["problems"].append(f"could not be checked: {e}")
        return out
    files = [s.rfilename for s in (info.siblings or [])]
    out.update(revision=info.sha, gated=bool(info.gated), downloads=info.downloads)
    if info.gated:
        out["problems"].append("gated: needs a Hugging Face login and an accepted licence")
    if not any(n.endswith(".safetensors") for n in files):
        out["problems"].append("no safetensors weights")
    if any(n.endswith(".py") for n in files):
        out["problems"].append("ships Python code (SnugLLM will not convert it)")
    config = getattr(info, "config", None) or {}
    archs = config.get("architectures") or []
    out["architectures"] = archs
    if config.get("auto_map"):
        out["problems"].append("config uses custom code (auto_map)")
    if archs and supported and not set(archs) & supported:
        out["problems"].append(f"llama.cpp cannot convert {archs[0]}")
    safetensors = getattr(info, "safetensors", None)
    total = getattr(safetensors, "total", None)
    out["parameters"] = total
    out["ok"] = not [p for p in out["problems"] if not p.startswith("gated")]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("snugbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "preflight", "setup", "smoke", "run", "report", "showcase", "published"])
    ap.add_argument("--manifest", default=str(HERE / "manifest.yaml"))
    ap.add_argument("--work", default=str(HERE / "work"), help="downloads and converted models (large)")
    ap.add_argument("--results", default=str(HERE / "results"), help="job log, raw logs and the report")
    ap.add_argument("--only", action="append", help="limit `run` to this repo (repeatable)")
    ap.add_argument("--site", action="store_true",
                    help="`showcase`: also write docs/site/index.html, the project site's home page (commit it)")
    ap.add_argument("--download-only", action="store_true",
                    help="`published`: only download the files; safe while `run` is measuring")
    a = ap.parse_args(argv)
    m = mf.load(a.manifest)
    work, results = Path(a.work), Path(a.results)

    if a.command == "plan":
        p = mf.plan(m)
        free = shutil.disk_usage(work if work.exists() else HERE).free / 2**30
        print(json.dumps(p, indent=2))
        print(f"Free disk where the work folder lives: {free:.0f} GiB. The 16-bit sources are removed after each model;\n"
              f"keep_ggufs={m.keep_ggufs} decides how many converted files stay. At about 3 to 25 minutes per\n"
              f"quality run and a few minutes per speed run, expect days of runtime. This is a rule of thumb, not a measurement.")
        return 0

    if a.command == "preflight":
        from huggingface_hub import HfApi
        from snugllm.execution import gguf_build
        python, script = gguf_build.ensure_converter(lambda f, msg: None)
        supported = tools.supported_architectures(script.read_text(encoding="utf-8"))
        api, bad = HfApi(), 0
        for repo in m.models:
            r = check_repo(api, repo, supported)
            bad += 0 if r["ok"] else 1
            size = f"{r['parameters'] / 1e9:.1f}B" if r.get("parameters") else "?"
            print(f"{'ok  ' if r['ok'] else 'FAIL'} {repo:<48} {size:>6}  " + "; ".join(r["problems"]))
        print(f"\n{len(m.models) - bad} of {len(m.models)} can run. Remove or replace the others in the manifest.")
        return 1 if bad else 0

    if a.command == "setup":
        t = llama_tools()
        env = pipeline.Env(m, work, results, pipeline.Store(results / "jobs.jsonl"), t)
        env.lock.update(pipeline.load_lock(results))
        pipeline.eval_text(env)
        print("tools ready:", {k: str(v) for k, v in t.items()})
        return 0

    store = pipeline.Store(results / "jobs.jsonl")
    published_store = pipeline.Store(results / "published" / "jobs.jsonl")  # empty when that track has not run
    # extra Ollama loads of the same tags, if they were re-checked (results/published/recheck.json)
    published_records = published_store.records + report.recheck_records(results / "published" / "recheck.json")
    if a.command == "report":
        env_file = results / "environment.json"
        environment = json.loads(env_file.read_text(encoding="utf-8")) if env_file.is_file() else {}
        summary = report.build(store.records, m, environment, pipeline.load_lock(results), results,
                               Path(a.manifest).read_text(encoding="utf-8"), published_records=published_records)
        print(f"wrote {results / 'report.html'} and report.md: {summary}")
        return 0
    if a.command == "showcase":
        from . import showcase
        env_file = results / "environment.json"
        environment = json.loads(env_file.read_text(encoding="utf-8")) if env_file.is_file() else {}
        summary = showcase.build(store.records, m, environment, results / "showcase.html",
                                 published_records=published_records)
        print(f"wrote {results / 'showcase.html'}: {summary}")
        if a.site:
            home = HERE.parent / "docs" / "site" / "index.html"
            showcase.build(store.records, m, environment, home, site=True, published_records=published_records)
            print(f"wrote {home}: commit it, then run the Model pages workflow to publish it")
        return 0

    from huggingface_hub import snapshot_download, HfApi
    from snugllm.execution import gguf_build

    def download(repo, dest, revision):
        sha = revision or HfApi().model_info(repo).sha
        snapshot_download(repo, revision=sha, local_dir=str(dest),
                          allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "tokenizer*"])
        return sha

    if a.command == "published":
        return run_published(m, work, results, a.only, a.download_only, download)

    t = llama_tools()
    results.mkdir(parents=True, exist_ok=True)
    (results / "environment.json").write_text(json.dumps({
        **tools.machine_info(), "llama_cpp_tag": gguf_build.LLAMA_CPP_TAG,
        "llama-bench sha256": tools.file_sha256(t["bench"]), "llama-perplexity sha256": tools.file_sha256(t["perplexity"]),
        "llama-quantize sha256": tools.file_sha256(t["quantize"])}, indent=2, sort_keys=True), encoding="utf-8")
    env = pipeline.Env(m, work, results, store, t, download=download, check_source=gguf_build.check_source)
    only = a.only
    if a.command == "smoke":  # a tiny model, two quantizations, one repetition, its own results folder
        import dataclasses
        tiny = next((r for r in m.models if "135M" in r), next((r for r in m.models if "0.6B" in r), m.models[0]))
        small = dataclasses.replace(m, quants=("Q8_0", "Q4_K_M"), reference_quant="Q4_K_M", sweep={}, keep_ggufs="none",
                                    speed={**m.speed, "repetitions": 1, "cooldown_seconds": 0},
                                    quality={**m.quality, "chunks": 2})
        smoke_results = results / "smoke"
        env = pipeline.Env(small, work, smoke_results, pipeline.Store(smoke_results / "jobs.jsonl"), t,
                           download=download, check_source=gguf_build.check_source)
        print("smoke test on", tiny, "- results in", smoke_results)
        only = [tiny]
    summary = pipeline.run_all(env, only)
    print(json.dumps(summary, indent=2))
    return 1 if summary["failed"] else 0


def run_published(m, work: Path, results: Path, only, download_only: bool, download) -> int:
    """The published-GGUF track. Its own job log, lock and logs live in results/published/, so it never writes
    to the files of a main run that may be going on at the same time."""
    from huggingface_hub import HfApi, snapshot_download
    from . import published
    if not m.published:
        raise SystemExit("The manifest has no `published` section.")
    own = results / "published"

    def list_files(repo, revision):
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        return info.sha, [(s.rfilename, getattr(s, "size", None) or 0) for s in (info.siblings or [])]

    def fetch_files(repo, names, dest, revision):
        snapshot_download(repo, revision=revision, local_dir=str(dest), allow_patterns=list(names))

    t = {} if download_only else llama_tools()
    env = pipeline.Env(m, work, own, pipeline.Store(own / "jobs.jsonl"), t, download=download,
                       list_files=list_files, fetch_files=fetch_files)
    pinned = pipeline.load_lock(results).get("eval_text")  # score with the same text the main run pinned
    if pinned:
        env.lock.setdefault("eval_text", pinned)
    summary = published.run_all(env, only, download_only=download_only)
    print(json.dumps(summary, indent=2))
    if download_only:
        print("Downloaded. Measure them once the main run has finished: python -m snugbench published")
    elif summary["ollama_tags"]:
        print("These models stay in Ollama. Remove them when you no longer need them:\n"
              + "\n".join(f"  ollama rm {tag}" for tag in summary["ollama_tags"]))
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
