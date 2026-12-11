"""Search Hugging Face and download a chosen model (explicit, user-approved network access).

`huggingface_hub` is imported lazily and every function accepts an injected `api` so tests run offline.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Callable

from .io.gguf import SHARD

FORMATS = ("prunable", "mlx", "safetensors", "gguf", "any")
# Tasks SnugLLM cannot analyse or prune (not language-model decoders).
NON_TEXT_TASKS = frozenset({
    "feature-extraction", "sentence-similarity", "text-ranking", "text-to-speech", "text-to-audio",
    "automatic-speech-recognition", "audio-classification", "audio-to-audio", "text-to-image", "image-to-image",
    "image-classification", "object-detection", "image-segmentation", "depth-estimation", "token-classification",
    "text-classification", "fill-mask", "zero-shot-classification", "voice-activity-detection", "text-to-video",
})
MIN_PARAMS = 10_000_000
DTYPE_BYTES = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
               "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "BOOL": 1}
PACKED = ("U32", "U8")  # MLX/compressed weights pack several values per element


def weights_size(safetensors) -> tuple[int | None, bool]:
    """(bytes of safetensors weights, packed?) from the Hub's per-dtype element counts; None if unknown."""
    counts = (safetensors or {}).get("parameters") if isinstance(safetensors, dict) else None
    if not isinstance(counts, dict) or not counts:
        return None, False
    if any(dtype not in DTYPE_BYTES for dtype in counts):
        return None, False
    size = sum(int(n) * DTYPE_BYTES[dtype] for dtype, n in counts.items())
    return size, any(dtype in PACKED for dtype in counts)  # smaller counts from the Hub are metadata glitches, not real models
REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}$")
SMALL_FILES = ("*.json", "tokenizer.model", "*.tiktoken", "*.jinja", "*.txt")  # never *.py: custom code is not run
SAFETENSORS_FILES = ("*.safetensors",) + SMALL_FILES
DISK_MARGIN = 2 * 2**30
_EXPAND = ["downloads", "likes", "lastModified", "tags", "gated", "library_name", "safetensors", "gguf",
           "pipeline_tag"]


class HubError(RuntimeError):
    pass


def _api(api=None):
    if api is not None:
        return api
    try:
        from huggingface_hub import HfApi
    except ImportError as e:
        raise HubError("Searching Hugging Face needs the huggingface_hub package "
                       "(pip install huggingface_hub).") from e
    return HfApi()


def _friendly(e: Exception) -> HubError:
    name = type(e).__name__
    if name in ("GatedRepoError", "RepositoryNotFoundError"):
        return HubError("This repository is gated or private. Accept its terms on huggingface.co and run "
                        "`huggingface-cli login`, then try again.")
    return HubError(f"Hugging Face request failed: {name}: {e}")


def check_repo(repo: str) -> str:
    if not isinstance(repo, str) or not REPO_ID.match(repo) or ".." in repo:
        raise HubError(f"'{repo}' is not a Hugging Face repository id (expected owner/name).")
    return repo


def model_format(tags: list[str], library: str | None) -> str:
    tags = set(tags or [])
    if "gguf" in tags:
        return "gguf"
    if "mlx" in tags or library == "mlx":
        return "mlx"
    if "safetensors" in tags:
        return "safetensors"
    return "other"


def search(query: str, fmt: str = "prunable", limit: int = 15, *, api=None, all_tasks: bool = False) -> list[dict]:
    """Most-downloaded models matching `query`. "prunable" means MLX or safetensors (what the engine can edit)."""
    if fmt not in FORMATS:
        raise HubError(f"Unknown format '{fmt}'.")
    query = (query or "").strip()
    if not query:
        raise HubError("Enter a model name to search for.")
    limit = max(1, min(int(limit), 50))
    client = _api(api)
    filters = {"prunable": ["mlx", "safetensors"], "any": [None]}.get(fmt, [fmt])
    found, seen = [], set()
    for flt in filters:
        kwargs = {"search": query, "sort": "downloads", "limit": limit * 2, "expand": _EXPAND}
        if flt:
            kwargs["filter"] = flt
        try:
            batch = list(client.list_models(**kwargs))
        except HubError:
            raise
        except Exception as e:
            raise _friendly(e) from e
        for m in batch:
            if m.id not in seen:
                seen.add(m.id)
                found.append(m)
    found.sort(key=lambda m: getattr(m, "downloads", None) or 0, reverse=True)
    out = []
    for m in found:
        tags = list(getattr(m, "tags", None) or [])
        task = getattr(m, "pipeline_tag", None)
        if not all_tasks and (task in NON_TEXT_TASKS or NON_TEXT_TASKS.intersection(tags)):
            continue
        kind = model_format(tags, getattr(m, "library_name", None))
        if fmt == "prunable" and kind not in ("mlx", "safetensors"):
            continue
        st = getattr(m, "safetensors", None) or {}
        gg = getattr(m, "gguf", None) or {}
        params = (st.get("total") if isinstance(st, dict) else getattr(st, "total", None)) or \
                 (gg.get("total") if isinstance(gg, dict) else getattr(gg, "total", None))
        size, packed = weights_size(st)
        if packed and kind != "gguf":
            params = None  # packed element counts are not parameter counts
        updated = getattr(m, "last_modified", None)
        out.append({
            "repo": m.id, "format": kind, "downloads": getattr(m, "downloads", None),
            "likes": getattr(m, "likes", None), "params": params if params and params >= MIN_PARAMS else None,
            "updated": updated.date().isoformat() if hasattr(updated, "date") else None,
            "gated": bool(getattr(m, "gated", False)), "task": task, "size_bytes": size,
        })
        if len(out) >= limit:
            break
    return out


_SIZE_CACHE: dict[str, int | None] = {}


def sizes(repos: list[str], *, api=None) -> dict[str, int | None]:
    """Download size of each repo's safetensors weights and configs (None for GGUF or on error). Cached."""
    from concurrent.futures import ThreadPoolExecutor
    wanted = [r for r in dict.fromkeys(repos) if isinstance(r, str) and REPO_ID.match(r) and ".." not in r][:30]

    def one(repo):
        if repo in _SIZE_CACHE:
            return _SIZE_CACHE[repo]
        try:
            files, _ = _siblings(repo, api)
        except HubError:
            return None
        if gguf_groups(files):
            size = None  # depends on the quant file the user picks
        else:
            picked = [(n, s) for n, s in files if _match(n, SAFETENSORS_FILES)]
            size = sum(s for _, s in picked) if any(n.endswith(".safetensors") for n, _ in picked) else None
        _SIZE_CACHE[repo] = size
        return size

    if not wanted:
        return {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(wanted, pool.map(one, wanted)))


def gguf_groups(files: list[tuple[str, int]]) -> list[dict]:
    """Group .gguf files into downloadable quants; sharded files ('-00001-of-00003') form one choice."""
    groups: dict[str, dict] = {}
    for name, size in files:
        if not name.lower().endswith(".gguf"):
            continue
        key = SHARD.sub("", name)
        g = groups.setdefault(key, {"name": key[:-5], "files": [], "bytes": 0})
        g["files"].append(name)
        g["bytes"] += size or 0
    for g in groups.values():
        g["files"].sort()
    return sorted(groups.values(), key=lambda g: g["bytes"])


def _siblings(repo: str, api) -> tuple[list[tuple[str, int]], object]:
    try:
        info = _api(api).model_info(repo, files_metadata=True)
    except HubError:
        raise
    except Exception as e:
        raise _friendly(e) from e
    return [(s.rfilename, getattr(s, "size", None) or 0) for s in (info.siblings or [])], info


def _free_bytes(path: Path | None = None) -> int:
    target = path or cache_dir()
    while not target.exists() and target != target.parent:
        target = target.parent
    return shutil.disk_usage(target).free


def cache_dir() -> Path:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        return Path(HF_HUB_CACHE)
    except ImportError:
        return Path("~/.cache/huggingface/hub").expanduser()


def _match(name: str, patterns) -> bool:
    from fnmatch import fnmatch
    base = name.rsplit("/", 1)[-1]
    return any(fnmatch(base, p) for p in patterns)


def preview(repo: str, *, api=None, free_bytes: int | None = None) -> dict:
    """What a download would fetch: format, choices (GGUF quants) and size, plus a disk check."""
    check_repo(repo)
    files, info = _siblings(repo, api)
    kind = model_format(list(getattr(info, "tags", None) or []), getattr(info, "library_name", None))
    quants = gguf_groups(files)
    free = _free_bytes() if free_bytes is None else free_bytes
    if quants:
        for q in quants:
            q["fits"] = q["bytes"] + DISK_MARGIN <= free
        return {"repo": repo, "format": "gguf", "choices": quants, "free_bytes": free, "bytes": None,
                "gated": bool(getattr(info, "gated", False))}
    chosen = [(n, s) for n, s in files if _match(n, SAFETENSORS_FILES)]
    if not any(n.endswith(".safetensors") for n, _ in chosen):
        raise HubError(f"{repo} has no safetensors or GGUF weights, so SnugLLM cannot analyse it.")
    total = sum(s for _, s in chosen)
    return {"repo": repo, "format": kind, "choices": [], "bytes": total, "free_bytes": free,
            "fits": total + DISK_MARGIN <= free, "gated": bool(getattr(info, "gated", False))}


class _Progress:
    """Reports bytes on disk against the expected total, so the figure can never exceed the total."""

    def __init__(self, total: int, progress: Callable[[float, str], None] | None):
        self.total, self.done, self.progress = max(total, 1), 0, progress

    def set(self, n: int) -> None:
        self.done = max(self.done, min(int(n), self.total))
        if self.progress:
            self.progress(min(self.done / self.total, 0.99),
                          f"downloading {self.done / 2**30:.2f} of {self.total / 2**30:.2f} GiB")

    def add(self, n: int) -> None:
        self.set(self.done + n)


def _blob_bytes(repo: str) -> int:
    """Bytes of this repo's files in the Hugging Face cache, including partial downloads."""
    blobs = cache_dir() / ("models--" + repo.replace("/", "--")) / "blobs"
    total = 0
    for f in blobs.glob("*") if blobs.is_dir() else ():
        try:
            total += f.stat().st_size
        except OSError:
            pass
    return total


_CHILD = ("import json, sys\n"
          "from huggingface_hub import snapshot_download\n"
          "print(json.dumps(snapshot_download(sys.argv[1], allow_patterns=json.loads(sys.argv[2]))))\n")


def _download_in_child(repo: str, patterns: list[str], tracker: _Progress) -> str:
    """Run snapshot_download in a child process: progress comes from bytes on disk, and cancelling kills it."""
    import json
    import os
    import subprocess
    import sys
    import tempfile
    import time

    env = {**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    with tempfile.TemporaryFile("w+") as err:
        proc = subprocess.Popen([sys.executable, "-c", _CHILD, repo, json.dumps(patterns)],
                                stdout=subprocess.PIPE, stderr=err, text=True, env=env)
        try:
            while proc.poll() is None:
                tracker.set(_blob_bytes(repo))  # includes files resumed from an earlier attempt
                time.sleep(1.0)
        except BaseException:
            proc.terminate()  # cancelled or interrupted: stop the download, keep partial files for a retry
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
        out = proc.stdout.read() if proc.stdout else ""
        if proc.returncode != 0:
            err.seek(0)
            lines = [line for line in err.read().strip().splitlines() if line.strip()]
            message = lines[-1] if lines else f"exit code {proc.returncode}"
            if any(k in message for k in ("GatedRepoError", "401", "403", "RepositoryNotFoundError")):
                raise HubError("This repository is gated or private. Accept its terms on huggingface.co and run "
                               "`hf auth login`, then try again.")
            raise HubError(f"Hugging Face download failed: {message}")
    lines = [line for line in out.strip().splitlines() if line.strip()]
    if not lines:
        raise HubError("Hugging Face download finished without reporting a folder.")
    return json.loads(lines[-1])


def download(repo: str, choice: str | None = None, progress: Callable[[float, str], None] | None = None, *,
             api=None, downloader=None, free_bytes: int | None = None) -> dict:
    """Download one repo (or one GGUF quant `choice`). Returns {path, repo, format, bytes}.

    `path` is the snapshot folder for safetensors/MLX models and the first .gguf file for GGUF.
    """
    check_repo(repo)
    files, info = _siblings(repo, api)
    quants = gguf_groups(files)
    if quants:
        group = next((q for q in quants if q["name"] == choice), None)
        if group is None:
            raise HubError(f"Choose a GGUF file to download. Available: {', '.join(q['name'] for q in quants)}")
        patterns, total, fmt = list(group["files"]), group["bytes"], "gguf"
    else:
        picked = [(n, s) for n, s in files if _match(n, SAFETENSORS_FILES)]
        if not any(n.endswith(".safetensors") for n, _ in picked):
            raise HubError(f"{repo} has no safetensors or GGUF weights, so SnugLLM cannot analyse it.")
        patterns, total = list(SAFETENSORS_FILES), sum(s for _, s in picked)
        fmt = model_format(list(getattr(info, "tags", None) or []), getattr(info, "library_name", None))
    free = _free_bytes() if free_bytes is None else free_bytes
    if total + DISK_MARGIN > free:
        raise HubError(f"Not enough disk space: {total / 2**30:.2f} GiB needed plus a "
                       f"{DISK_MARGIN / 2**30:.0f} GiB margin, {free / 2**30:.2f} GiB free.")
    if progress:
        progress(0.0, f"starting download of {total / 2**30:.2f} GiB")
    tracker = _Progress(total, progress)
    try:
        if downloader is None:
            snapshot = _download_in_child(repo, patterns, tracker)
        else:
            snapshot = downloader(repo, allow_patterns=patterns, tracker=tracker)
    except HubError:
        raise
    except Exception as e:
        if type(e).__name__ == "JobCancelled" or isinstance(e, (KeyboardInterrupt, MemoryError)):
            raise
        raise _friendly(e) from e
    snapshot = Path(snapshot)
    path = snapshot / patterns[0] if fmt == "gguf" else snapshot
    if not path.exists():
        raise HubError(f"Download finished but {path} is missing.")
    if progress:
        progress(1.0, "download complete")
    return {"path": str(path), "repo": repo, "format": fmt, "bytes": total, "choice": choice}
