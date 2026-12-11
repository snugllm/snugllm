"""Persistent, resumable jobs shared by the dashboard and the CLI (A6)."""
from __future__ import annotations

import os
import time
import uuid
from contextlib import contextmanager
from typing import Callable

from . import api
from .execution.runner_util import JobCancelled, job_checkpoint, job_control
from .experiments.store import Store

JOB_TYPES = ("analyze", "experiment", "diagnose", "export", "import_ollama", "sweep", "benchmark_ollama",
             "deploy_ollama", "compare", "download_hf", "pull_ollama", "build_gguf")


def _lock(handle) -> None:
    """Exclusive, non-blocking lock, released when the file closes. Raises OSError if held."""
    if os.name == "nt":
        import msvcrt
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def job_host(store: Store):
    """Only a single dashboard or CLI queue runner can own a workspace."""
    with store.path.with_suffix(".jobs.lock").open("a") as lock:
        try:
            _lock(lock)
        except OSError as e:
            raise RuntimeError("A dashboard or CLI job runner already holds this workspace.") from e
        yield


def execute(jtype: str, a: dict, progress: Callable[[float, str], None] | None = None, *, job_id: str | None = None):
    if jtype == "import_ollama":
        from .execution.import_ollama import import_ollama
        return import_ollama(a["tag"], a["out_dir"], progress)
    if jtype == "pull_ollama":
        from .io.ollama_library import pull
        return pull(a["tag"], progress)
    if jtype == "build_gguf":
        from .execution.gguf_build import build
        from .io.checkpoint import resolve_model_path
        return build(resolve_model_path(a["source"]), a.get("quant", "Q4_K_M"), name=a.get("name"),
                     context=a.get("context"), register=a.get("register", True), progress=progress)
    if jtype == "download_hf":
        from . import hub
        return hub.download(a["repo"], a.get("choice"), progress)
    if jtype == "sweep":
        return api.sweep(a["path"], a.get("policy"), **{
            k: a[k] for k in ("goal", "context_length", "allow_experimental", "allow_text_only_multimodal",
                             "allow_drop_mtp", "max_candidates", "max_minutes") if k in a
        }, sweep_id=job_id, progress=progress)
    if jtype == "compare":
        return api.compare_models(a["path"], a["modified_path"], a.get("policy"),
                                  int(a.get("context_length", 8192)), progress=progress)
    if jtype == "benchmark_ollama":
        from .io.ollama import benchmark_ollama
        return benchmark_ollama(a["tag"], repetitions=int(a.get("repetitions", 3)),
                                context_length=int(a.get("context_length", 2048)), progress=progress)
    if jtype == "deploy_ollama":
        from .execution.ollama_deploy import deploy_ollama
        return deploy_ollama(a["path"], a["tag"], approved=a.get("approved") is True, progress=progress)
    if jtype == "analyze":
        return api.analyze(a["path"], a.get("mode", "calibration"), a.get("workload", "general"),
                           int(a.get("max_tokens", 16384)), progress, images=a.get("images"),
                           acknowledge_text_only=bool(a.get("acknowledge_text_only")))
    if jtype == "experiment":
        return api.experiment(a["path"], a["plan"], a.get("policy"), bool(a.get("keep")), progress)
    if jtype == "diagnose":
        return api.diagnose(a["path"], a["plan"], a.get("policy"), a.get("parent_id"), progress)
    if jtype == "export":
        if not a.get("approved"):
            raise PermissionError("Production export requires explicit approval (NN-15).")
        return api.export(a["path"], a["plan"], a["out_dir"], a.get("policy"), approved=True,
                          experiment_id=a.get("experiment_id"), allow_unvalidated=bool(a.get("allow_unvalidated")),
                          progress=progress)
    raise ValueError(f"unknown job type {jtype}")


def submit(store: Store, jtype: str, args: dict) -> str:
    if jtype not in JOB_TYPES:
        raise ValueError(f"unknown job type {jtype}")
    if jtype == "export" and not args.get("approved"):
        raise PermissionError("Production export requires explicit approval (NN-15).")
    if jtype == "deploy_ollama" and args.get("approved") is not True:
        raise PermissionError("Adding an Ollama tag requires explicit approval.")
    if jtype in ("download_hf", "pull_ollama") and args.get("approved") is not True:
        raise PermissionError("Downloading a model requires explicit approval.")
    if jtype == "build_gguf" and args.get("approved") is not True:
        raise PermissionError("Building a GGUF downloads llama.cpp on first use and requires explicit approval.")
    jid = uuid.uuid4().hex[:10]
    store.create_job(jid, jtype, args)
    return jid


def run(store: Store, jid: str, progress_hook: Callable[[str, float, str], None] | None = None) -> dict:
    job = store.get_job(jid)
    if not job:
        raise KeyError(jid)
    if not store.update_job(jid, expected_status="queued", status="running", progress=0.0, message="starting",
                            error=None, attempts=(job.get("attempts") or 0) + 1):
        return store.get_job(jid)
    last = [-1.0]

    def progress(f, msg):
        job_checkpoint()
        if progress_hook:
            progress_hook(jid, f, msg)
        if f - last[0] >= 0.01 or f >= 1:
            last[0] = f
            store.update_job(jid, progress=round(float(f), 4), message=msg)

    last_check = -1.0

    def check():
        nonlocal last_check
        now = time.monotonic()
        if now - last_check < 0.25:
            return
        last_check = now
        if store.get_job(jid)["status"] == "cancelling":
            raise JobCancelled("Cancellation requested.")

    def finish():
        if not store.update_job(jid, expected_status="running", status="finalizing", message="publishing"):
            if store.get_job(jid)["status"] != "finalizing":
                raise JobCancelled("Cancellation requested.")

    try:
        with job_control(check, finish):
            res = execute(job["type"], job["args"], progress, job_id=jid)
            finish()
            if job["type"] == "sweep" and res.get("timed_out"):
                store.update_job(jid, status="interrupted", message=res["stop_reason"], result=res)
            else:
                store.update_job(jid, status="done", progress=1.0, message="done", result=res)
    except JobCancelled:
        store.update_job(jid, status="cancelled", message="cancelled")
    except KeyboardInterrupt:
        store.update_job(jid, status="interrupted", message="interrupted")
        raise
    except Exception as e:
        store.update_job(jid, status="failed", error=f"{type(e).__name__}: {e}")
        raise
    return store.get_job(jid)


def resume(store: Store, jid: str) -> str:
    """Re-queue an interrupted or failed job with its original arguments and fresh staging."""
    job = store.get_job(jid)
    if not job:
        raise KeyError(jid)
    if job["status"] not in ("interrupted", "failed", "cancelled") or not store.update_job(
        jid, expected_status=job["status"], status="queued", progress=0.0, message="queued to retry", error=None,
    ):
        raise ValueError(f"Job {jid} cannot be retried from its current state.")
    return jid


def cancel(store: Store, jid: str) -> dict:
    if store.update_job(jid, expected_status="queued", status="cancelled", message="cancelled before start"):
        return store.get_job(jid)
    if store.update_job(jid, expected_status="running", status="cancelling", message="waiting for a safe stop"):
        return store.get_job(jid)
    job = store.get_job(jid)
    if job is None:
        raise KeyError(jid)
    if job["status"] not in ("cancelling", "cancelled"):
        raise ValueError(f"Job {jid} is {job['status']} and can no longer be cancelled.")
    return job
