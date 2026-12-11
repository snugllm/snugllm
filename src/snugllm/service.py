"""Run the dashboard as an always-on macOS launchd agent (per-user, localhost only)."""
from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path

from .config import home

LABEL = "com.snugllm.dashboard"


def plist_path() -> Path:
    return Path("~/Library/LaunchAgents").expanduser() / f"{LABEL}.plist"


def build_plist(host: str = "127.0.0.1", port: int = 8765) -> dict:
    log = home() / "dashboard.log"
    return {
        "Label": LABEL,
        "ProgramArguments": [sys.executable, "-m", "snugllm.cli", "serve", "--host", host, "--port", str(port)],
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "ProcessType": "Background",
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
        "EnvironmentVariables": {"SNUGLLM_HOME": str(home()), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin"},
        "WorkingDirectory": str(home()),
    }


def _launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["/bin/launchctl", *args], capture_output=True, text=True)


def install(host: str = "127.0.0.1", port: int = 8765, dry_run: bool = False) -> dict:
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("The dashboard has no authentication; bind to 127.0.0.1 and use an SSH tunnel for remote use.")
    data = build_plist(host, port)
    if dry_run:
        return {"plist": str(plist_path()), "content": data, "installed": False}
    p = plist_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        _launchctl("bootout", f"gui/{os.getuid()}/{LABEL}")
    with open(p, "wb") as f:
        plistlib.dump(data, f)
    r = _launchctl("bootstrap", f"gui/{os.getuid()}", str(p))
    return {"plist": str(p), "installed": r.returncode == 0, "stderr": r.stderr.strip(),
            "url": f"http://{host}:{port}", "log": data["StandardOutPath"]}


def uninstall() -> dict:
    r = _launchctl("bootout", f"gui/{os.getuid()}/{LABEL}")
    p = plist_path()
    existed = p.exists()
    if existed:
        p.unlink()  # the agent file this tool created
    return {"removed": existed, "stopped": r.returncode == 0}


def status() -> dict:
    r = _launchctl("print", f"gui/{os.getuid()}/{LABEL}")
    state = next((l.split("=", 1)[1].strip() for l in r.stdout.splitlines() if l.strip().startswith("state =")), None)
    return {"installed": plist_path().exists(), "loaded": r.returncode == 0, "state": state,
            "log": str(home() / "dashboard.log")}
