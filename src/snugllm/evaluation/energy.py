"""Energy measurement via macOS `powermetrics` (C15).

powermetrics requires root. We only use it when passwordless sudo is already
configured for it (`sudo -n`); we never prompt or store credentials. Otherwise
energy is reported as `unknown`. To enable, add a sudoers rule such as:
    <user> ALL=(root) NOPASSWD: /usr/bin/powermetrics
"""
from __future__ import annotations

import re
import subprocess
import tempfile

POWERMETRICS = "/usr/bin/powermetrics"
COMBINED_RE = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\):\s*([\d.]+)\s*mW")
GPU_RE = re.compile(r"GPU Power:\s*([\d.]+)\s*mW")


def available() -> bool:
    try:
        return subprocess.run(["/usr/bin/sudo", "-n", POWERMETRICS, "-n", "1", "-i", "50", "--samplers", "cpu_power"],
                              capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


def parse(text: str) -> dict:
    comb = [float(x) for x in COMBINED_RE.findall(text)]
    gpu = [float(x) for x in GPU_RE.findall(text)]
    return {"samples": len(comb), "avg_combined_mw": sum(comb) / len(comb) if comb else None,
            "avg_gpu_mw": sum(gpu) / len(gpu) if gpu else None}


class PowerSampler:
    def __init__(self, interval_ms: int = 200):
        self.interval_ms = interval_ms
        self.proc = None
        self.out = None
        self.reason = None

    def start(self) -> None:
        if not available():
            self.reason = "powermetrics needs passwordless sudo (see snugllm/evaluation/energy.py)"
            return
        self.out = tempfile.TemporaryFile("w+")
        self.proc = subprocess.Popen(["/usr/bin/sudo", "-n", POWERMETRICS, "--samplers", "cpu_power,gpu_power",
                                      "-i", str(self.interval_ms)], stdout=self.out, stderr=subprocess.DEVNULL,
                                     text=True)

    def stop(self, seconds: float, tokens: int) -> dict:
        if self.proc is None:
            return {"evidence": "unknown", "reason": self.reason}
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.out.seek(0)
        p = parse(self.out.read())
        self.out.close()
        if not p["avg_combined_mw"]:
            return {"evidence": "unknown", "reason": "no power samples captured"}
        joules = p["avg_combined_mw"] / 1000 * seconds
        return {"evidence": "measured", "avg_power_w": round(p["avg_combined_mw"] / 1000, 2),
                "avg_gpu_power_w": round((p["avg_gpu_mw"] or 0) / 1000, 2), "joules": round(joules, 2),
                "joules_per_token": round(joules / max(tokens, 1), 4), "samples": p["samples"]}
