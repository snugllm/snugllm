"""Spawn the isolated MLX worker, monitor memory pressure, parse its JSON result (R-18)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

from ..discovery.hardware import memory_available_pct


class WorkerError(RuntimeError):
    pass


class MemoryPressureError(MemoryError):
    pass


class JobCancelled(RuntimeError):
    pass


class DeadlineExceeded(RuntimeError):
    pass


_job = ContextVar("snugllm_job", default=None)
_deadline = ContextVar("snugllm_deadline", default=None)


@contextmanager
def job_control(check, finish):
    token = _job.set((check, finish))
    try:
        yield
    finally:
        _job.reset(token)


@contextmanager
def worker_deadline(seconds):
    previous = _deadline.get()
    deadline = time.monotonic() + seconds
    token = _deadline.set(min(deadline, previous) if previous is not None else deadline)
    try:
        job_checkpoint()
        yield
    finally:
        _deadline.reset(token)


def job_checkpoint():
    if control := _job.get():
        control[0]()
    if (deadline := _deadline.get()) is not None and time.monotonic() >= deadline:
        raise DeadlineExceeded("The experiment time budget expired.")


def finish_job():
    """Seal the cancellation boundary immediately before publishing an irreversible result."""
    job_checkpoint()
    if control := _job.get():
        control[1]()


def _rss_bytes(pid: int) -> int | None:
    try:
        out = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True,
                             timeout=5).stdout.strip()
        return int(out) * 1024 if out.isdigit() else None
    except Exception:
        return None


def run_worker(command: str, payload: dict, timeout: float | None = None, *, min_free_pct: int | None = None,
               max_rss_bytes: int | None = None, poll: float = 1.0) -> dict:
    """Run a worker command. Kills the child if macOS memory availability stays below `min_free_pct`
    (default env SNUGLLM_MIN_FREE_PCT or 5) for 3 consecutive polls, or if its RSS exceeds
    `max_rss_bytes`. Returns {'ok': True, ..., 'monitor': {...}}."""
    job_checkpoint()
    min_free = min_free_pct if min_free_pct is not None else int(os.environ.get("SNUGLLM_MIN_FREE_PCT", "5"))
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        proc = subprocess.Popen([sys.executable, "-m", "snugllm.execution.worker", command, "-"],
                                stdin=subprocess.PIPE, stdout=out, stderr=err, text=True)
        def send_payload():
            try:
                with proc.stdin:
                    proc.stdin.write(json.dumps(payload))
            except BrokenPipeError:
                pass

        writer = threading.Thread(target=send_payload, daemon=True)
        writer.start()
        t0, low, peak_rss, min_seen = time.monotonic(), 0, 0, 100
        try:
            while proc.poll() is None:
                time.sleep(poll)
                job_checkpoint()
                if proc.poll() is not None:
                    break
                pct = memory_available_pct()
                rss = _rss_bytes(proc.pid)
                if rss:
                    peak_rss = max(peak_rss, rss)
                if pct is not None:
                    min_seen = min(min_seen, pct)
                    low = low + 1 if pct < min_free else 0
                if low >= 3:
                    raise MemoryPressureError(f"worker '{command}' stopped: system memory available fell to {pct}% "
                                              f"(< {min_free}%) (R-18)")
                if max_rss_bytes and rss and rss > max_rss_bytes:
                    raise MemoryPressureError(f"worker '{command}' stopped: worker RSS {rss / 2**30:.1f} GiB "
                                              f"exceeded limit {max_rss_bytes / 2**30:.1f} GiB (R-18)")
                if timeout and time.monotonic() - t0 > timeout:
                    raise WorkerError(f"worker '{command}' stopped: timeout after {timeout:.0f}s")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            writer.join()
        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()
    marker = "\n@@RESULT@@"
    if marker not in stdout:
        raise WorkerError(f"worker '{command}' crashed (exit {proc.returncode}): {stderr[-2000:]}")
    res = json.loads(stdout.rsplit(marker, 1)[1])
    if not res.get("ok"):
        raise WorkerError(f"worker '{command}' failed: {res.get('error')}")
    res["monitor"] = {"peak_rss_bytes": peak_rss, "min_memory_available_pct": min_seen,
                      "seconds": round(time.monotonic() - t0, 2)}
    return res
