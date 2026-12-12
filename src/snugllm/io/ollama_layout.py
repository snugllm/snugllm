"""Read a model's real layer layout from the Ollama registry, so `snugllm fit` can compute the exact
context (KV cache) memory instead of guessing. Ollama pages on ollama.com do not publish it; the model
file's GGUF header does, and the registry lets us fetch just the first few hundred KB of it.

Everything here is best effort: any failure returns None and the caller falls back to its rule of thumb."""
from __future__ import annotations

import json
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor, wait
from http.client import HTTPException
from typing import Callable
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

REGISTRY = "https://registry.ollama.ai"
HEADER_BYTES = 512 * 1024  # the keys we need come before the (huge) tokenizer data
_MODEL = re.compile(r"[a-z0-9][a-z0-9._-]{0,99}")
_TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_MAX_MANIFEST = 256 * 1024
_FIXED = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_WANTED = {"architecture", "block_count", "head_count", "head_count_kv", "embedding_length", "context_length",
           "key_length"}


class _HttpsOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise URLError("refusing a redirect that is not https")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _get(path: str, headers: dict, limit: int) -> bytes:
    request = Request(REGISTRY + path, headers={"User-Agent": "snugllm", **headers})
    with build_opener(_HttpsOnly).open(request, timeout=5) as response:
        return response.read(limit)


class _Reader:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise EOFError
        chunk = self.data[self.pos:self.pos + n]
        self.pos += n
        return chunk

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.take(self.unpack("<Q")).decode("utf-8", "replace")

    def value(self, kind: int, keep: bool):
        if kind in _FIXED:
            return self.unpack(_FIXED[kind])
        if kind == 8:
            return self.string()
        if kind == 9:
            item, count = self.unpack("<I"), self.unpack("<Q")
            if item in _FIXED:
                raw = self.take(struct.calcsize(_FIXED[item]) * count)
                return list(struct.unpack(f"<{count}{_FIXED[item][1]}", raw)) if keep and count <= 4096 else None
            for _ in range(count):  # arrays of strings are the tokenizer; the buffer ends inside them (EOFError)
                self.value(item, False)
            return None
        raise ValueError(f"unknown GGUF value type {kind}")


def parse_gguf_arch(data: bytes) -> dict | None:
    """Layout from the start of a GGUF file: {layers, kv_heads, head_dim, max_context}, or None."""
    found: dict = {}
    try:
        r = _Reader(data)
        if r.take(4) != b"GGUF" or r.unpack("<I") < 2:
            return None
        r.unpack("<Q")  # tensor count
        for _ in range(r.unpack("<Q")):
            key, kind = r.string(), r.unpack("<I")
            found[key] = r.value(kind, key.rsplit(".", 1)[-1] in _WANTED)  # reads on until the 512 KB buffer ends
    except (EOFError, ValueError, struct.error):
        pass  # truncated or unusual file: use whatever was read before it
    arch = found.get("general.architecture")
    if not isinstance(arch, str):
        return None
    get = lambda k: found.get(f"{arch}.{k}")  # noqa: E731
    layers, heads, hidden = get("block_count"), get("attention.head_count"), get("embedding_length")
    if isinstance(heads, list):  # per-layer head counts
        heads = max(heads, default=0)
    if not all(isinstance(v, int) and v > 0 for v in (layers, heads, hidden)):
        return None
    kv = get("attention.head_count_kv")
    if isinstance(kv, list):
        kv = sum(kv) / len(kv) if kv else None
    key_length = get("attention.key_length")
    context = get("context_length")
    return {"layers": layers, "kv_heads": kv or heads,
            "head_dim": key_length if isinstance(key_length, int) and key_length > 0 else hidden // heads,
            "max_context": context if isinstance(context, int) else None}


def layout(model: str, tag: str, *, get: Callable[[str, dict, int], bytes] = _get) -> dict | None:
    """Layer layout of `model:tag` from the Ollama registry, or None when it cannot be read."""
    if not (_MODEL.fullmatch(model) and _TAG.fullmatch(tag)):
        return None
    try:
        manifest = json.loads(get(f"/v2/library/{model}/manifests/{tag}",
                                  {"Accept": "application/vnd.docker.distribution.manifest.v2+json"}, _MAX_MANIFEST))
        digest = next((layer["digest"] for layer in manifest.get("layers", [])
                       if layer.get("mediaType") == "application/vnd.ollama.image.model"), "")
        if not _DIGEST.fullmatch(str(digest)):
            return None
        head = get(f"/v2/library/{model}/blobs/{digest}", {"Range": f"bytes=0-{HEADER_BYTES - 1}"}, HEADER_BYTES)
        return parse_gguf_arch(head)
    except (OSError, URLError, HTTPException, ValueError, KeyError, AttributeError, TypeError):
        return None


def layouts(model: str, tags: list[str], *, get=_get, deadline: float = 8.0) -> dict[str, dict | None]:
    """Layouts for several tags at once (small requests, in parallel). Whatever has not arrived after
    `deadline` seconds is given up, so a blocked registry costs a few seconds, not a minute.
    Set SNUGLLM_NO_REGISTRY=1 to skip the lookup entirely."""
    if os.environ.get("SNUGLLM_NO_REGISTRY"):
        return {}
    pool = ThreadPoolExecutor(max_workers=6)
    futures = {t: pool.submit(layout, model, t, get=get) for t in tags}
    wait(futures.values(), timeout=deadline)
    pool.shutdown(wait=False, cancel_futures=True)
    return {t: (f.result() if f.done() and not f.cancelled() else None) for t, f in futures.items()}
