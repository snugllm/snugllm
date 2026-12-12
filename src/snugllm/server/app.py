"""Local dashboard server (stdlib only). Binds to 127.0.0.1 by default; no external network access."""
from __future__ import annotations

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .. import api, jobs
from ..experiments.store import Store
from ..config import reports_dir
from ..core import hardware
from ..io.ollama import cached_models as ollama_models

WEB = Path(__file__).parent / "web"
_queue: "queue.Queue[str]" = queue.Queue()
LIVE: dict[str, dict] = {}  # in-memory progress mirror for fast polling
LOOPBACK = ("127.0.0.1", "localhost", "::1")


def request_allowed(headers, write: bool = False) -> bool:
    """Keep other websites out: a foreign Host means DNS rebinding, and a browser cannot send another
    site's POST as application/json without a preflight this server never approves."""
    host = headers.get("Host") or ""
    if (urlparse("//" + host).hostname or "") not in LOOPBACK:
        return False
    if not write:
        return True
    content = (headers.get("Content-Type") or "").split(";")[0].strip().lower()
    origin = headers.get("Origin")
    return content == "application/json" and (origin is None or urlparse(origin).netloc == host)


def _job_worker() -> None:
    """Jobs run strictly one at a time to respect unified-memory limits (R-18); state persists in SQLite."""
    store = Store()
    while True:
        jid = _queue.get()

        def hook(j, f, msg):
            LIVE[j] = {"progress": round(float(f), 4), "message": msg}

        try:
            jobs.run(store, jid, hook)
        except Exception:
            pass
        finally:
            LIVE.pop(jid, None)


def _job_view(store: Store, jid: str) -> dict | None:
    j = store.get_job(jid)
    if j and jid in LIVE and j["status"] == "running":
        j.update(LIVE[jid])
    return j


def _cached_models() -> list[dict]:
    out = []
    hub = Path("~/.cache/huggingface/hub").expanduser()
    if hub.exists():
        for d in sorted(hub.glob("models--*")):
            for snap in d.glob("snapshots/*"):
                name = d.name[8:].replace("--", "/")
                if (snap / "config.json").exists() and any(snap.glob("*.safetensors")):
                    out.append({"name": name, "path": str(snap), "source": "huggingface"})
                for gg in sorted(snap.rglob("*.gguf")):
                    if "-of-" not in gg.name or "-00001-of-" in gg.name:
                        out.append({"name": f"{name} · {gg.name}", "path": str(gg), "source": "gguf"})
    return out + [{**m, "source": "ollama"} for m in ollama_models()]


class Handler(BaseHTTPRequestHandler):
    server_version = "SnugLLM/0.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")  # no other site may frame the dashboard and trick a click
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'; default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'")
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if not request_allowed(self.headers):
            return self._send(403, {"error": "forbidden"})
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
            if u.path.startswith("/static/"):
                f = (WEB / u.path[len("/static/"):]).resolve()
                if WEB.resolve() not in f.parents or not f.is_file():
                    return self._send(404, {"error": "not found"})
                if f.suffix == ".woff2":
                    return self._send(200, f.read_bytes(), "font/woff2")
                ctype = {"js": "text/javascript", "css": "text/css"}.get(f.suffix[1:], "application/octet-stream")
                return self._send(200, f.read_bytes(), ctype + "; charset=utf-8")
            if u.path == "/api/hardware":
                return self._send(200, hardware().to_dict())
            if u.path == "/api/doctor":
                from ..doctor import doctor
                return self._send(200, doctor(q.get("path")))
            if u.path == "/api/hub/search":
                from .. import hub
                return self._send(200, {"results": hub.search(q.get("q", ""), q.get("format", "prunable"),
                                                              int(q.get("limit", 15)))})
            if u.path == "/api/ollama/search":
                from ..io import ollama_library
                return self._send(200, {"results": ollama_library.search(q.get("q", ""))})
            if u.path == "/api/fit":
                from ..fit import advise
                num = lambda key: float(q[key]) if q.get(key) else None  # noqa: E731
                return self._send(200, advise(q.get("target", ""), context=int(q.get("context") or 4096),
                                              ram_gb=num("ram"), vram_gb=num("vram"), os_name=q.get("os") or None))
            if u.path == "/api/machine":
                from ..fit import machine
                return self._send(200, machine())
            if u.path == "/api/ollama/tags":
                from ..io import ollama_library
                return self._send(200, {"tags": ollama_library.tags(q.get("model", ""))})
            if u.path == "/api/hub/sizes":
                from .. import hub
                return self._send(200, {"sizes": hub.sizes([r for r in q.get("repos", "").split(",") if r])})
            if u.path == "/api/hub/preview":
                from .. import hub
                return self._send(200, hub.preview(q.get("repo", "")))
            if u.path == "/api/models/readiness":
                return self._send(200, api.readiness(q.get("path", ""), q.get("name")))
            if u.path == "/api/models":
                return self._send(200, {"models": _cached_models()})
            if u.path.startswith("/api/jobs/"):
                job = _job_view(Store(), u.path.rsplit("/", 1)[1])
                return self._send(200 if job else 404, job or {"error": "no such job"})
            if u.path == "/api/jobs":
                return self._send(200, {"jobs": Store().list_jobs()})
            if u.path == "/api/experiments":
                return self._send(200, api.experiments(q.get("path")))
            if u.path.startswith("/reports/"):
                f = (reports_dir() / Path(u.path).name).resolve()
                if f.parent != reports_dir().resolve() or not f.exists():
                    return self._send(404, {"error": "not found"})
                return self._send(200, f.read_bytes(), "text/html; charset=utf-8" if f.suffix == ".html"
                                  else "application/json")
            return self._send(404, {"error": "not found"})
        except Exception as e:
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        u = urlparse(self.path)
        if not request_allowed(self.headers, write=True):
            return self._send(403, {"error": "forbidden"})
        try:
            b = self._body()
            if u.path == "/api/inspect":
                return self._send(200, api.inspect(b["path"]))
            if u.path == "/api/estimate":
                return self._send(200, api.estimate(b["path"], b.get("plan", {}), b.get("layer_count")))
            if u.path == "/api/optimize":
                return self._send(200, api.optimize(b["path"], b.get("policy"), b.get("goal", "balanced"),
                                                    bool(b.get("allow_experimental")),
                                                    int(b.get("context_length", 8192)),
                                                    allow_text_only_multimodal=b.get("allow_text_only_multimodal") is True,
                                                    allow_drop_mtp=b.get("allow_drop_mtp") is True))
            if u.path == "/api/jobs":
                jid = jobs.submit(Store(), b["type"], b.get("args", {}))
                _queue.put(jid)
                return self._send(200, {"id": jid})
            if u.path.startswith("/api/jobs/") and u.path.endswith("/resume"):
                jid = jobs.resume(Store(), u.path.split("/")[3])
                _queue.put(jid)
                return self._send(200, {"id": jid})
            if u.path.startswith("/api/jobs/") and u.path.endswith("/cancel"):
                return self._send(200, jobs.cancel(Store(), u.path.split("/")[3]))
            return self._send(404, {"error": "not found"})
        except Exception as e:
            return self._send(400, {"error": f"{type(e).__name__}: {e}"})


def make_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    store = Store()
    store.mark_interrupted()
    for jid in store.queued_job_ids():
        _queue.put(jid)
    threading.Thread(target=_job_worker, daemon=True).start()
    return server


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    import sys
    if host not in LOOPBACK:
        raise ValueError("The dashboard has no authentication; bind to 127.0.0.1 and use an SSH tunnel "
                         "for remote use.")
    with jobs.job_host(Store()), make_server(host, port) as srv:
        sys.stdout.write(f"SnugLLM dashboard → http://{host}:{port}  (Ctrl+C to stop)\n")
        sys.stdout.flush()
        if open_browser:
            import webbrowser
            webbrowser.open(f"http://{host}:{port}")  # False or an error just means the user opens the link
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
