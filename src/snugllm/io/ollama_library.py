"""Search the public Ollama library (ollama.com) and pull a tag through the local Ollama service.

ollama.com has no search API, so search and tag listings are read from its HTML pages. The parser
relies only on links: every search result is one `/library/<model>` link and every tag row one
`/library/<model>:<tag>` link, and fields are read from the link text. If the site changes, search
fails with a clear error; pulling uses Ollama's documented local `/api/pull` endpoint.
"""
from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from http.client import HTTPConnection, HTTPException
from typing import Callable, Iterable
from urllib.parse import quote

from .ollama import _TAG, OllamaError, _local_host

SITE = "https://ollama.com"
_MAX_PAGE = 5 * 2**20
CAPABILITIES = ("tools", "thinking", "vision", "embedding", "audio", "cloud")
MLX_HINTS = ("mlx", "nvfp4", "mxfp8", "mxfp4")
_MODEL = re.compile(r"^[a-z0-9][a-z0-9._-]{0,99}$", re.IGNORECASE)
_SIZE = re.compile(r"^(?:\d+x)?\d+(?:\.\d+)?[bm]$|^e\d+(?:\.\d+)?b$")
_PULLS = re.compile(r"^\d+(?:\.\d+)?[KMB]?$")
_AGE = re.compile(r"^\d+\s*(?:y|mo|w|d|h|m|min|years?|months?|weeks?|days?|hours?|minutes?)(?:\s+ago)?$", re.IGNORECASE)


class LibraryError(RuntimeError):
    pass


class _Links(HTMLParser):
    """Collect (href, [text chunks]) for every outermost <a>."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links: list[tuple[str, list[str]]] = []
        self._depth = 0
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "a":
            if self._depth == 0:
                self.links.append((dict(attrs).get("href") or "", []))
            self._depth += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag == "a" and self._depth:
            self._depth -= 1

    def handle_data(self, data):
        if self._depth and not self._skip and data.strip():
            self.links[-1][1].append(" ".join(data.split()))


def _links(html: str) -> list[tuple[str, list[str]]]:
    parser = _Links()
    parser.feed(html)
    return parser.links


def _fetch(path: str) -> str:
    from urllib.error import URLError
    from urllib.request import Request, urlopen
    try:
        with urlopen(Request(SITE + path, headers={"User-Agent": "snugllm/0.1", "Accept": "text/html"}),
                     timeout=15) as response:
            raw = response.read(_MAX_PAGE + 1)
    except (URLError, OSError) as e:
        raise LibraryError(f"Could not reach ollama.com: {e}") from e
    if len(raw) > _MAX_PAGE:
        raise LibraryError("ollama.com returned an oversized page.")
    return raw.decode("utf-8", "replace")


def check_model(name: str) -> str:
    if not isinstance(name, str) or not _MODEL.match(name):
        raise LibraryError(f"'{name}' is not an Ollama library model name.")
    return name


def parse_search(html: str) -> list[dict]:
    results: dict[str, dict] = {}
    for href, chunks in _links(html):
        m = re.fullmatch(r"/library/([^/:?#]+)", href)
        if not m or not chunks:
            continue
        name = m.group(1)
        tokens = [t for chunk in chunks for t in chunk.split(" ")]
        row = results.setdefault(name, {"name": name, "description": "", "capabilities": [], "sizes": [],
                                        "pulls": None, "tags": None, "updated": None})
        for chunk in chunks:
            if len(chunk.split()) >= 4 and len(chunk) > len(row["description"]):
                row["description"] = chunk
            if row["updated"] is None and _AGE.match(chunk):
                row["updated"] = chunk
            if m2 := re.fullmatch(r"(\d+)\s+tags?", chunk, re.IGNORECASE):
                row["tags"] = int(m2.group(1))
        for i, token in enumerate(tokens):
            low = token.lower()
            if low in CAPABILITIES and low not in row["capabilities"]:
                row["capabilities"].append(low)
            elif _SIZE.match(token) and token not in row["sizes"]:  # sizes are lowercase (0.6b); pulls are 46.3M
                row["sizes"].append(token)
            elif row["tags"] is None and low in ("tags", "tag") and i and tokens[i - 1].isdigit():
                row["tags"] = int(tokens[i - 1])
            elif row["pulls"] is None and _PULLS.match(token) and not (i + 1 < len(tokens) and
                                                                      tokens[i + 1].lower() in ("tags", "tag")):
                row["pulls"] = token
            elif row["updated"] is None and _AGE.match(token):
                row["updated"] = token
    return [r for r in results.values() if r["description"] or r["sizes"] or r["capabilities"]]


def parse_tags(html: str, model: str) -> list[dict]:
    rows: dict[str, dict] = {}
    for href, chunks in _links(html):
        m = re.fullmatch(rf"/library/{re.escape(model)}:([^/?#]+)", href)
        if not m:
            continue
        tag = f"{model}:{m.group(1)}"
        text = " ".join(chunks)
        row = rows.setdefault(tag, {"tag": tag, "size": None, "context": None, "input": None, "id": None,
                                    "cloud": "cloud" in m.group(1).lower(),
                                    "mlx_hint": any(h in m.group(1).lower() for h in MLX_HINTS)})
        if row["id"] is None and (d := re.search(r"\b([0-9a-f]{12})\b", text)):
            row["id"] = d.group(1)
        if row["size"] is None and (s := re.search(r"\b(\d+(?:\.\d+)?\s*[KMGT]B)\b", text)):
            row["size"] = s.group(1).replace(" ", "")
        if row["context"] is None and (c := re.search(r"\b(\d+(?:\.\d+)?[KM]?)\s+context", text, re.IGNORECASE)):
            row["context"] = c.group(1)
        if row["input"] is None and (n := re.search(r"([A-Za-z][A-Za-z, ]*?)\s+input\b", text)):
            row["input"] = n.group(1).split("•")[-1].strip()
    return list(rows.values())


def search(query: str, *, fetch: Callable[[str], str] = _fetch) -> list[dict]:
    query = (query or "").strip()
    if not query:
        raise LibraryError("Enter a model name to search for.")
    return parse_search(fetch("/search?q=" + quote(query)))


def tags(model: str, *, fetch: Callable[[str], str] = _fetch) -> list[dict]:
    check_model(model)
    rows = parse_tags(fetch(f"/library/{quote(model)}/tags"), model)
    if not rows:
        raise LibraryError(f"No tags found for '{model}' on ollama.com. The page layout may have changed.")
    return rows


def _pull_stream(tag: str) -> Iterable[dict]:
    host, port = _local_host()
    connection = HTTPConnection(host, port, timeout=120)
    try:
        connection.request("POST", "/api/pull", json.dumps({"model": tag, "stream": True}),
                           {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise OllamaError(f"Ollama pull failed ({response.status}): {response.read(2000).decode('utf-8', 'replace')}")
            for line in response:
                if line.strip():
                    yield json.loads(line)
    except (OSError, HTTPException, ValueError) as e:
        raise OllamaError(f"Cannot pull through Ollama at {host}:{port}: {e}. Is Ollama running?") from e
    finally:
        connection.close()


def pull(tag: str, progress: Callable[[float, str], None] | None = None, *,
         stream: Callable[[str], Iterable[dict]] = _pull_stream) -> dict:
    """Pull `tag` with the local Ollama service. Returns {path, tag}."""
    tag = tag.strip()
    if ":" not in tag.rsplit("/", 1)[-1]:
        tag += ":latest"
    if not _TAG.fullmatch(tag):
        raise LibraryError(f"'{tag}' is not an Ollama tag.")
    if tag.split(":", 1)[1].lower().endswith("cloud"):
        raise LibraryError("Cloud tags run on ollama.com and cannot be downloaded.")
    totals: dict[str, int] = {}
    done: dict[str, int] = {}
    if progress:
        progress(0.0, f"pulling {tag}")
    for event in stream(tag):
        if event.get("error"):
            raise OllamaError(f"Ollama could not pull {tag}: {event['error']}")
        digest = event.get("digest")
        if digest and event.get("total"):
            totals[digest] = int(event["total"])
            done[digest] = int(event.get("completed") or 0)
        status = str(event.get("status") or "")
        if progress:
            total = sum(totals.values())
            fraction = sum(done.values()) / total if total else 0.0
            message = (f"downloading {sum(done.values()) / 2**30:.2f} of {total / 2**30:.2f} GiB" if total
                       else status or "pulling")
            progress(min(fraction, 0.99), message)
        if status == "success":
            if progress:
                progress(1.0, "pull complete")
            return {"path": tag, "tag": tag, "bytes": sum(totals.values())}
    raise OllamaError(f"Ollama stopped before finishing the pull of {tag}.")
