"""Build a GGUF that Ollama can run on Windows, Linux and macOS: safetensors -> 16-bit GGUF -> quantized GGUF
-> `ollama create`. llama.cpp is downloaded on first use: its CPU build for `llama-quantize`, and its source
for `convert_hf_to_gguf.py`, which runs in a separate Python environment because it pins PyTorch and an
older transformers."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from ..config import home
from .runner_util import job_checkpoint

LLAMA_CPP_TAG = "b12977"  # pinned so every user converts with the same llama.cpp
RELEASE_URL = "https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}"
SOURCE_URL = "https://github.com/ggml-org/llama.cpp/archive/refs/tags/{tag}.tar.gz"
CONVERT_REQUIREMENTS = "requirements/requirements-convert_hf_to_gguf.txt"
# SHA-256 of every download for LLAMA_CPP_TAG. Update them together with the tag.
SOURCE_SHA256 = "1c4ba891dd2411e1f09cf1b3c914439a272a0aaffd13f7314a1e1aea1b1e2f8d"
ASSET_SHA256 = {
    "macos-arm64.tar.gz": "3eca6041c3a4e1a42c56136c34b88c55f5dc52028b8947f3e688548de1d7b1c9",
    "macos-x64.tar.gz": "3c8fd1a9910907f13bb47481499222bad2ad47d23772347cb1c16663ace83a0f",
    "ubuntu-arm64.tar.gz": "529eec8ca95e3efda5bfe0adc5d9b14ea034dfeb43d6916028f75e74aa071b8d",
    "ubuntu-x64.tar.gz": "59087e9af2e630a53bc41949c297b69a34d8c2b5aa6b60e1aa1fe11804d0a76b",
    "win-cpu-x64.zip": "1c61e1b217253870cd32b1f8b066c8d9873776b30a3f26720f33468361dd78f8",
}
# Largest to smallest. None of these needs an importance matrix; the snugbench report measures each one.
QUANTS = ("Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "IQ4_XS", "Q4_0", "Q3_K_M", "Q3_K_S", "Q2_K")
OLLAMA_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*(:[a-z0-9][a-z0-9._-]*)?$")
Progress = Callable[[float, str], None]


class BuildError(RuntimeError):
    pass


# ---------------------------------------------------------------- llama.cpp tools
def tools_dir(tag: str = LLAMA_CPP_TAG) -> Path:
    return home() / "llama.cpp" / tag


def asset_name(tag: str = LLAMA_CPP_TAG, system: str | None = None, machine: str | None = None) -> str:
    """The CPU build for this computer. Quantizing runs on the CPU, so no GPU build is needed."""
    system = system or platform.system()
    machine = (machine or platform.machine()).lower()
    arm = machine in ("arm64", "aarch64")
    names = {("Darwin", True): "macos-arm64.tar.gz", ("Darwin", False): "macos-x64.tar.gz",
             ("Windows", False): "win-cpu-x64.zip", ("Linux", False): "ubuntu-x64.tar.gz",
             ("Linux", True): "ubuntu-arm64.tar.gz"}
    suffix = names.get((system, arm))
    if not suffix:
        raise BuildError(f"llama.cpp publishes no CPU build for {system} {machine}.")
    return f"llama-{tag}-bin-{suffix}"


def _get(url: str, timeout: float = 60):
    request = urllib.request.Request(url, headers={"User-Agent": "snugllm", "Accept": "*/*"})
    return urllib.request.urlopen(request, timeout=timeout)  # noqa: S310 (fixed https URLs)


def _download(url: str, dest: Path, progress: Progress | None, label: str, sha256: str | None = None) -> Path:
    digest = hashlib.sha256()
    with _get(url) as response, open(dest, "wb") as out:
        total, done = int(response.headers.get("Content-Length") or 0), 0
        while chunk := response.read(1 << 20):
            job_checkpoint()
            out.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if progress and total:
                progress(min(done / total, 0.99), f"{label}: {done / 2**20:.0f} of {total / 2**20:.0f} MB")
    if sha256 and digest.hexdigest() != sha256:
        dest.unlink()
        raise BuildError(f"{url} failed its SHA-256 check; nothing was installed.")
    return dest


def _extract(archive: Path, dest: Path) -> None:
    """Unpack without letting any entry escape `dest`."""
    root = dest.resolve()
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if not (root / name).resolve().is_relative_to(root):
                    raise BuildError(f"{archive.name} contains an unsafe path: {name}")
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            if hasattr(tarfile, "data_filter"):
                t.extractall(dest, filter="data")  # rejects absolute paths, '..' and links outside dest
                return
            for member in t.getmembers():
                if (member.issym() or member.islnk() or member.isdev()
                        or not (root / member.name).resolve().is_relative_to(root)):
                    raise BuildError(f"{archive.name} contains an unsafe entry: {member.name}")
            t.extractall(dest)


def _find(root: Path, name: str) -> Path | None:
    exe = name + (".exe" if platform.system() == "Windows" else "")
    return next((p for p in sorted(root.rglob(exe)) if p.is_file()), None)


def ensure_quantize(progress: Progress | None = None, tag: str = LLAMA_CPP_TAG) -> Path:
    bin_dir = tools_dir(tag) / "bin"
    if found := (_find(bin_dir, "llama-quantize") if bin_dir.is_dir() else None):
        return found
    name = asset_name(tag)
    sha256 = ASSET_SHA256[name.removeprefix(f"llama-{tag}-bin-")]
    with tempfile.TemporaryDirectory(dir=home()) as work:
        archive = _download(RELEASE_URL.format(tag=tag, name=name), Path(work) / name, progress,
                            "downloading llama.cpp (one-time)", sha256)
        staging = Path(work) / "bin"
        _extract(archive, staging)
        if not _find(staging, "llama-quantize"):
            raise BuildError(f"{name} does not contain llama-quantize.")
        bin_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), bin_dir)
    found = _find(bin_dir, "llama-quantize")
    if platform.system() != "Windows":
        for exe in found.parent.iterdir():
            if exe.is_file() and not exe.suffix:
                exe.chmod(exe.stat().st_mode | 0o111)
    return found


def _venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if platform.system() == "Windows" else "bin/python")


def ensure_converter(progress: Progress | None = None, tag: str = LLAMA_CPP_TAG) -> tuple[Path, Path]:
    """(python, convert_hf_to_gguf.py) in their own environment; installed once."""
    root = tools_dir(tag)
    src, venv, marker = root / "src", root / "venv", root / "venv" / ".snugllm-ready"
    if not (src / "convert_hf_to_gguf.py").is_file():
        with tempfile.TemporaryDirectory(dir=home()) as work:
            archive = _download(SOURCE_URL.format(tag=tag), Path(work) / "src.tar.gz", progress,
                                "downloading the llama.cpp converter (one-time)", SOURCE_SHA256)
            _extract(archive, Path(work) / "x")
            unpacked = next((Path(work) / "x").iterdir())
            if not (unpacked / "convert_hf_to_gguf.py").is_file():
                raise BuildError("The llama.cpp source archive has no convert_hf_to_gguf.py.")
            root.mkdir(parents=True, exist_ok=True)
            shutil.move(str(unpacked), src)
    python = _venv_python(venv)
    if not marker.is_file():
        if progress:
            progress(0.5, "installing the converter's Python packages (one-time, about 1-2 GB)")
        _run([sys.executable, "-m", "venv", "--clear", str(venv)], "creating the converter environment")
        _run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "-r",
              str(src / CONVERT_REQUIREMENTS)], "installing the converter's Python packages", cwd=src)
        marker.write_text(json.dumps({"tag": tag}), encoding="utf-8")
    return python, src / "convert_hf_to_gguf.py"


def _run(cmd: list[str], label: str, *, cwd: Path | None = None, progress: Progress | None = None,
         at: float = 0.0) -> None:
    """Run a tool, keep its last output line as the job message, and stop it if the job is cancelled."""
    log = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    try:
        while proc.poll() is None:
            job_checkpoint()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            if progress:
                progress(at, f"{label}: {_last_line(log)}"[:200])
    except BaseException:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise
    if proc.returncode:
        raise BuildError(f"{label} failed (exit {proc.returncode}): {_last_lines(log)}")


def _last_lines(log, n: int = 6) -> str:
    log.seek(0)
    lines = [line.strip() for line in log.read().splitlines() if line.strip()]
    return " | ".join(lines[-n:])


def _last_line(log) -> str:
    position = log.tell()
    text = _last_lines(log, 1)
    log.seek(position)
    return text


# ---------------------------------------------------------------- build
def check_source(path: str | Path) -> Path:
    src = Path(path).expanduser()
    config_path = src / "config.json"
    if not config_path.is_file() or not any(src.glob("*.safetensors")):
        raise BuildError(f"{src} is not a safetensors model folder (config.json and *.safetensors are needed).")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("quantization") or config.get("quantization_config"):
        raise BuildError("This model is already quantized (MLX, GPTQ, AWQ or similar). llama.cpp needs the "
                         "full-precision original: download the BF16/FP16 version of this model instead.")
    # llama.cpp's converter loads some tokenizers with trust_remote_code=True, which runs the model's code.
    tokenizer = src / "tokenizer_config.json"
    extra = json.loads(tokenizer.read_text(encoding="utf-8")) if tokenizer.is_file() else {}
    remote = "--" in json.dumps([config.get("auto_map"), extra.get("auto_map")])
    if remote or any(p.suffix.lower() == ".py" for p in src.rglob("*")):  # also .PY on macOS and Windows
        raise BuildError(f"{src} brings its own Python code, which the converter could execute. "
                         "SnugLLM does not convert models that need custom code.")
    return src


def model_name(src: Path) -> str:
    """Folder name, or the repo name for a Hugging Face cache snapshot (whose folder is a commit hash)."""
    if src.parent.name == "snapshots" and src.parent.parent.name.startswith("models--"):
        return src.parent.parent.name.split("--")[-1]
    return src.name


def build(source: str | Path, quant: str = "Q4_K_M", *, out_dir: str | Path | None = None, name: str | None = None,
          context: int | None = None, register: bool = True, progress: Progress | None = None,
          runner=None, quantize_tool=None, converter=None, ollama_create=None, tag_exists=None) -> dict:
    """Convert a full-precision safetensors folder to a quantized GGUF and (optionally) add it to Ollama."""
    if quant not in QUANTS:
        raise BuildError(f"Unknown quantization {quant}. Choose one of: {', '.join(QUANTS)}.")
    src = check_source(source)
    model = (name or model_name(src)).lower()
    tag = f"{re.sub(r'[^a-z0-9._-]+', '-', model).strip('-.')}:{quant.lower()}"
    if register and not OLLAMA_NAME.match(tag):
        raise BuildError(f"'{tag}' is not a valid Ollama model name.")
    if context is not None and (type(context) is not int or not 256 <= context <= 1_048_576):
        raise BuildError("Context length must be a whole number from 256 to 1048576.")
    if register and (tag_exists or _tag_exists)(tag):
        raise BuildError(f"Ollama already has '{tag}'. Choose another name; existing models are not replaced.")
    out = Path(out_dir).expanduser() if out_dir else home() / "gguf" / tag.replace(":", "-")
    out.mkdir(parents=True, exist_ok=True)
    weights = sum(p.stat().st_size for p in src.glob("*.safetensors"))
    if shutil.disk_usage(out).free < weights * 1.8 + 2**30:
        raise BuildError(f"Not enough free disk in {out}: about {weights * 1.8 / 2**30:.0f} GB is needed "
                         "for the 16-bit intermediate and the result.")
    run = runner or _run
    report = progress or (lambda f, m: None)
    quantize = quantize_tool or ensure_quantize(lambda f, m: report(0.02 + 0.08 * f, m))
    python, script = converter or ensure_converter(lambda f, m: report(0.10 + 0.10 * f, m))
    f16, gguf = out / f"{tag.replace(':', '-')}-f16.gguf", out / f"{tag.replace(':', '-')}.gguf"
    try:
        report(0.2, "converting safetensors to a 16-bit GGUF")
        run([str(python), str(script), str(src), "--outfile", str(f16), "--outtype", "f16"],
            "converting to GGUF", progress=report, at=0.2)
        report(0.6, f"quantizing to {quant}")
        run([str(quantize), str(f16), str(gguf), quant], f"quantizing to {quant}", progress=report, at=0.6)
    finally:
        f16.unlink(missing_ok=True)  # the intermediate is ours and as large as the original
    result = {"gguf": str(gguf), "bytes": gguf.stat().st_size, "quant": quant, "ollama": None, "modelfile": None}
    if register:
        modelfile = out / "Modelfile"
        modelfile.write_text(f"FROM ./{gguf.name}\n" + (f"PARAMETER num_ctx {context}\n" if context else ""), encoding="utf-8")
        report(0.9, f"adding {tag} to Ollama")
        (ollama_create or _ollama_create)(tag, modelfile, run)
        result.update(ollama=tag, modelfile=str(modelfile))
    report(1.0, f"built {gguf.name}")
    return result


def _tag_exists(tag: str) -> bool:
    if not shutil.which("ollama"):
        return False  # nothing to overwrite; _ollama_create explains how to install it
    from ..io.ollama import installed_tag
    try:
        return installed_tag(tag) is not None
    except Exception as e:
        raise BuildError(f"Could not ask Ollama whether '{tag}' exists. Start Ollama and try again. ({e})") from e


def _ollama_create(tag: str, modelfile: Path, run) -> None:
    exe = shutil.which("ollama")
    if not exe:
        raise BuildError(f"Ollama is not installed. The GGUF is ready at {modelfile.parent}; "
                         f"install Ollama, then run: ollama create {tag} -f {modelfile}")
    run([exe, "create", tag, "-f", str(modelfile)], "adding the model to Ollama", cwd=modelfile.parent)
