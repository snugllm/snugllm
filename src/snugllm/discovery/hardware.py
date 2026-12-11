"""Host hardware discovery (Apple Silicon aware, safe fallbacks elsewhere)."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass

# Approximate peak unified-memory bandwidth (GB/s). Used only for labelled
# theoretical decode-speed upper bounds, never as a measured number.
BANDWIDTH_GBPS = {
    "M1": 68, "M1 Pro": 200, "M1 Max": 400, "M1 Ultra": 800,
    "M2": 100, "M2 Pro": 200, "M2 Max": 400, "M2 Ultra": 800,
    "M3": 100, "M3 Pro": 150, "M3 Max": 400, "M3 Ultra": 819,
    "M4": 120, "M4 Pro": 273, "M4 Max": 546, "M4 Ultra": 1092,
    "M5": 153, "M5 Pro": 307, "M5 Max": 614,
}
# Binned variants with fewer GPU cores have narrower memory buses.
BINNED_BANDWIDTH = {("M3 Max", 30): 300, ("M4 Max", 32): 410}


def resident_calibration_bytes(weight_bytes: int) -> int:
    return int(weight_bytes * 1.15 + 1.5 * 2**30)


@dataclass
class Hardware:
    chip: str
    gpu_cores: int | None
    memory_bytes: int
    free_disk_bytes: int
    bandwidth_gbps: int | None
    os: str
    reserve_bytes: int  # memory kept free for macOS + apps

    @property
    def usable_bytes(self) -> int:
        return max(self.memory_bytes - self.reserve_bytes, 0)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["usable_bytes"] = self.usable_bytes
        return d


def _sysctl(key: str) -> str | None:
    try:
        return subprocess.run([shutil.which("sysctl") or "/usr/sbin/sysctl", "-n", key], capture_output=True, text=True, timeout=15).stdout.strip() or None
    except Exception:
        return None


def _gpu_cores() -> int | None:
    try:
        out = subprocess.run(["/usr/sbin/system_profiler", "SPDisplaysDataType", "-json"], capture_output=True,
                             text=True, timeout=20).stdout
        import json
        for gpu in json.loads(out).get("SPDisplaysDataType", []):
            if str(gpu.get("sppci_cores", "")).isdigit():
                return int(gpu["sppci_cores"])
    except Exception:
        pass
    return None


def memory_available_pct() -> int | None:
    """macOS kernel estimate of available memory (%), used by the memory-pressure monitor."""
    v = _sysctl("kern.memorystatus_level")
    return int(v) if v and v.isdigit() else None


def detect(work_dir: str = ".", reserve_gb: float | None = None) -> Hardware:
    chip = _sysctl("machdep.cpu.brand_string") or platform.processor() or "unknown"
    mem = _sysctl("hw.memsize")
    if mem and mem.isdigit():
        memory = int(mem)
    elif platform.system() == "Windows":
        from ..fit import _windows_memory
        memory = _windows_memory()
    else:
        try:
            memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            memory = 0
    bw = None
    name = chip.replace("Apple ", "")
    cores = _gpu_cores() if name.startswith("M") else None
    for k in sorted(BANDWIDTH_GBPS, key=len, reverse=True):
        if name.startswith(k):
            bw = BINNED_BANDWIDTH.get((k, cores), BANDWIDTH_GBPS[k])
            break
    try:
        free = shutil.disk_usage(os.path.abspath(work_dir)).free
    except OSError:
        free = 0
    if reserve_gb is None:
        reserve = int(max(6 * 2**30, memory * 0.2))
    else:
        reserve = int(reserve_gb * 2**30)
    return Hardware(chip, cores, memory, free, bw, f"{platform.system()} {platform.mac_ver()[0] or platform.release()}", reserve)
