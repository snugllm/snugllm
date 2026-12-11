"""Readiness checks for the environment in which SnugLLM actually runs."""
from __future__ import annotations

from .config import home_path

import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from .discovery.hardware import detect


def runtime_versions() -> dict:
    versions = {"python": platform.python_version(), "machine": platform.machine(), "system": platform.platform()}
    for name in ("snugllm", "mlx", "mlx-lm", "mlx-vlm"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def doctor(model: str | None = None) -> dict:
    from .api import inspect
    from .io.ollama import _request

    versions = runtime_versions()
    try:
        probe = subprocess.run([sys.executable, "-c", "import mlx.core as mx; print(mx.metal.is_available())"],
                               capture_output=True, text=True, timeout=20)
        metal = probe.returncode == 0 and probe.stdout.strip() == "True"
        detail = "Metal available" if metal else probe.stderr.strip().splitlines()[-1] if probe.stderr.strip() else "Metal unavailable"
    except (OSError, subprocess.TimeoutExpired) as e:
        metal, detail = False, str(e)
    workspace = home_path().resolve()
    existing = next((p for p in (workspace, *workspace.parents) if p.is_dir()), Path.cwd())
    hw = detect(str(existing))
    ollama = _request("/api/version")
    result = {"runtime": versions, "metal": {"available": metal, "detail": detail},
              "ollama": {"cli": shutil.which("ollama"), "available": bool(ollama), "version": ollama.get("version")},
              "workspace": {"path": str(workspace), "free_disk_bytes": hw.free_disk_bytes,
                            "writable_parent": os.access(existing, os.W_OK)},
              "hardware": hw.to_dict()}
    if model:
        try:
            inspected = inspect(model)
        except (OSError, RuntimeError, ValueError) as e:
            result["model"] = {"path": model, "error": str(e)}
        else:
            result["model"] = {
                "path": model,
                "adapter": (inspected.get("adapter") or {}).get("name"),
                "import_blocker": inspected["model"].get("import_blocker"),
                "calibration_blocker": inspected.get("calibration_blocker"),
                "memory": (inspected.get("baseline_estimate") or {}).get("memory"),
                "supported_operations": {
                    key: value["status"] for key, value in (inspected.get("adapter") or {}).get("capabilities", {}).items()
                },
            }
    return result
