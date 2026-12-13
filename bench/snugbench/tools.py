"""Command lines for llama.cpp's tools, parsers for their output, and a measured subprocess runner.

Nothing here decides what to measure; it only builds commands and reads results, so it can be tested
without llama.cpp. The flags follow llama.cpp's `llama-bench`, `llama-perplexity` and `llama-quantize`;
run `python -m snugbench smoke` once to confirm the pinned build accepts them."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

_NUM = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
_PM = r"(?:±|\+/-|\+-)"


class ToolError(RuntimeError):
    pass


# ---------------------------------------------------------------- command lines
def bench_cmd(exe, gguf, *, ngl, flash_attn, kv, depth, prompt, gen, reps, threads=None) -> list[str]:
    fa = {"0": "off", "1": "on", "false": "off", "true": "on"}.get(str(flash_attn).lower(), str(flash_attn))  # b12977 takes on|off|auto
    cmd = [str(exe), "-m", str(gguf), "-ngl", str(ngl), "-fa", fa, "-ctk", kv, "-ctv", kv,
           "-d", str(depth), "-p", str(prompt), "-n", str(gen), "-r", str(reps), "-o", "json"]
    return cmd + (["-t", str(threads)] if threads else [])


def perplexity_cmd(exe, gguf, text, *, context, chunks, ngl, kld_base=None, compare=False) -> list[str]:
    """Score `text`. With `kld_base` and not `compare` the logits are saved (run on the 16-bit model);
    with `compare` they are read back to measure how far this model drifts from the 16-bit one."""
    cmd = [str(exe), "-m", str(gguf), "-f", str(text), "-c", str(context), "--chunks", str(chunks), "-ngl", str(ngl)]
    if kld_base:
        cmd += ["--kl-divergence-base", str(kld_base)]
        if compare:
            cmd += ["--kl-divergence"]
    return cmd


def pack_cmd(source) -> list[str]:
    """SnugLLM's packing measurement in its own process, so its peak memory can be read."""
    code = "import json, sys; from snugllm.io import pack; print(json.dumps(pack.measure(sys.argv[1])))"
    return [sys.executable, "-c", code, str(source)]


def parse_pack(text: str) -> dict:
    for line in reversed(text.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise ToolError("the packing measurement printed no result.")


def convert_cmd(python, script, src, out, outtype) -> list[str]:
    return [str(python), str(script), str(src), "--outfile", str(out), "--outtype", outtype]


def quantize_cmd(exe, f16, out, quant) -> list[str]:
    return [str(exe), str(f16), str(out), quant]


# ---------------------------------------------------------------- parsers
def parse_bench_json(text: str) -> dict:
    """{'pp': tokens/s, 'pp_sd', 'tg': tokens/s, 'tg_sd', 'depth'} from `llama-bench -o json`."""
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise ToolError("llama-bench printed no JSON result.")
    try:
        rows = json.loads(text[start:end + 1])
    except ValueError as e:
        raise ToolError(f"llama-bench JSON could not be read: {e}") from e
    out: dict = {}
    for row in rows:
        if not isinstance(row, dict) or "avg_ts" not in row:
            continue
        key = "tg" if row.get("n_gen", 0) else "pp"
        out[key], out[key + "_sd"] = float(row["avg_ts"]), float(row.get("stddev_ts") or 0.0)
        out["depth"] = int(row.get("n_depth") or 0)
    if "pp" not in out and "tg" not in out:
        raise ToolError("llama-bench JSON had no speed rows.")
    return out


def parse_perplexity(text: str) -> dict:
    """PPL, and the drift from the 16-bit model when `--kl-divergence` was used."""
    out: dict = {}
    if m := re.search(rf"Final estimate: PPL\s*=\s*{_NUM}\s*{_PM}\s*{_NUM}", text):
        out["ppl"], out["ppl_err"] = float(m.group(1)), float(m.group(2))
    for key, label in (("kld", r"Mean\s+KLD"), ("kld_median", r"Median\s+KLD"), ("kld_p99", r"99\.0%\s+KLD"),
                       ("same_top_pct", r"Same top p"), ("rms_dp_pct", r"RMS\s+Δp"), ("mean_dp_pct", r"Mean\s+Δp")):
        if m := re.search(rf"{label}\s*:\s*{_NUM}(?:\s*{_PM}\s*{_NUM})?", text):
            out[key] = float(m.group(1))
            if m.group(2) and key in ("kld", "same_top_pct"):
                out[key + "_err"] = float(m.group(2))
    if m := re.search(rf"Mean\s+PPL\(Q\)\s*:\s*{_NUM}", text):
        out["ppl_q"] = float(m.group(1))
    if m := re.search(rf"Mean\s+PPL\(base\)\s*:\s*{_NUM}", text):
        out["ppl_base"] = float(m.group(1))
    if "ppl" not in out and "kld" not in out:
        raise ToolError("llama-perplexity printed no result.")
    return out


def supported_architectures(converter_source: str) -> set[str]:
    """Model classes llama.cpp's converter knows, from its `@ModelBase.register("...")` lines."""
    names: set[str] = set()
    for decorator in re.findall(r"\.register\(([^)]*)\)", converter_source):
        names.update(re.findall(r"""["']([A-Za-z0-9_]+)["']""", decorator))
    return names


# ---------------------------------------------------------------- running things
def run_measured(cmd: list[str], log: Path, *, timeout: float = 3600, cwd: Path | None = None) -> dict:
    """Run `cmd`, write its output to `log`, and report exit code, seconds and the process's own peak memory.

    Peak memory is the resident set of this one process (a lower bound on Apple Silicon, where Metal
    buffers can sit outside it). It is None on Windows."""
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rss = None
    with open(log, "wb") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=cwd)
        deadline = started + timeout
        if hasattr(os, "wait4"):
            while True:
                done, status, usage = os.wait4(proc.pid, os.WNOHANG)
                if done:
                    code = os.waitstatus_to_exitcode(status)
                    rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
                    proc.returncode = code
                    break
                if time.monotonic() > deadline:
                    proc.kill()
                    os.wait4(proc.pid, 0)
                    proc.returncode = None
                    return {"code": None, "seconds": time.monotonic() - started, "rss_bytes": None,
                            "timed_out": True, "log": str(log)}
                time.sleep(0.1)
        else:
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                return {"code": None, "seconds": time.monotonic() - started, "rss_bytes": None,
                        "timed_out": True, "log": str(log)}
    return {"code": code, "seconds": time.monotonic() - started, "rss_bytes": rss, "timed_out": False, "log": str(log)}


def read_log(result: dict) -> str:
    return Path(result["log"]).read_text(encoding="utf-8", errors="replace")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def _sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def machine_info() -> dict:
    info = {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "python": platform.python_version()}
    if platform.system() == "Darwin":
        info["chip"] = _sh(["sysctl", "-n", "machdep.cpu.brand_string"])
        info["memory_bytes"] = int(_sh(["sysctl", "-n", "hw.memsize"]) or 0)
        info["macos"] = _sh(["sw_vers", "-productVersion"])
        info["performance_cores"] = _sh(["sysctl", "-n", "hw.perflevel0.physicalcpu"])
    else:
        info["cpu"] = platform.processor()
    return info


def conditions() -> dict:
    """Power and heat at this moment, so a slow result can be explained later."""
    if platform.system() != "Darwin":
        return {}
    return {"power": _sh(["pmset", "-g", "batt"]).splitlines()[:2], "thermal": _sh(["pmset", "-g", "therm"])[:200]}
