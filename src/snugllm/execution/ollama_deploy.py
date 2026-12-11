"""Install a verified standalone export under a new local Ollama tag."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from ..io.integrity import directory_signature, file_sha256
from ..io.ollama import (OllamaError, _TAG, _blob, _generate, _manifest_file, _models_dir,
                         _read_object, installed_tag)
from .runner_util import finish_job, job_checkpoint
from .surgery import _guard_disk


def _verified_export(path: Path) -> dict:
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise OllamaError("Choose a SnugLLM production export directory with a verification manifest.")
    manifest = _read_object(manifest_path)
    policy_verdict = manifest.get("policy_verdict")
    verification = manifest.get("verification")
    if (manifest.get("tool") != "snugllm" or manifest.get("mode") != "production"
            or manifest.get("approved") is not True or manifest.get("status") != "ok"
            or manifest.get("validation") != "validated" or not manifest.get("validated_by_experiment")
            or not isinstance(policy_verdict, dict) or policy_verdict.get("verdict") != "pass"
            or not isinstance(verification, dict) or verification.get("ok") is not True):
        raise OllamaError("Ollama installation requires a production export with a passing verification report.")
    checkpoints = list(path.iterdir())
    if any(p.is_symlink() or not p.is_file() or p.name.startswith(".") for p in checkpoints):
        raise OllamaError("The export contains hidden entries, redirected files or subdirectories.")
    output = manifest.get("output")
    hashes = output.get("file_sha256") if isinstance(output, dict) else None
    files = [p for p in checkpoints if p.name != "manifest.json"]
    if (not isinstance(hashes, dict) or set(hashes) != {p.name for p in files}
            or "config.json" not in hashes or not any(p.suffix == ".safetensors" for p in files)):
        raise OllamaError("The export files do not match the verification manifest.")
    before = directory_signature(path)
    for file in files:
        job_checkpoint()
        if file_sha256(file) != hashes[file.name]:
            raise OllamaError(f"Verified export file changed: {file.name}.")
    if before != directory_signature(path) or manifest != _read_object(manifest_path):
        raise OllamaError("The export changed while checking its verification manifest.")
    return before


def _create_safetensors(ollama: str, checkpoint: Path, tag: str, staging: Path) -> None:
    if not str(checkpoint).isprintable():
        raise ValueError("The checkpoint path contains a control character.")
    modelfile = staging / "Modelfile"
    modelfile.write_text(f'FROM "{checkpoint}"\n', encoding="utf-8")
    # Local safetensors import runs inside the CLI. Hold a bound but non-listening
    # port so a CLI that instead needs the server cannot reach the live store.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as offline:
        offline.bind(("127.0.0.1", 0))
        env = {**os.environ, "OLLAMA_MODELS": str(staging), "OLLAMA_CREATE_REMOTE": "0", "OLLAMA_NO_CLOUD": "1",
               "OLLAMA_HOST": f"http://127.0.0.1:{offline.getsockname()[1]}"}
        with subprocess.Popen([ollama, "create", tag, "-f", str(modelfile)], env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as proc:
            deadline = time.monotonic() + 3600
            try:
                while True:
                    job_checkpoint()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise OllamaError("Ollama timed out preparing the local checkpoint.")
                    try:
                        stdout, stderr = proc.communicate(timeout=min(0.5, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
            if proc.returncode:
                detail = (stderr or stdout).strip()[-1000:]
                raise OllamaError(f"Ollama could not prepare this export in offline safetensors mode: {detail}")


def _install_blobs(root: Path, staging: Path, manifest: dict) -> None:
    config, layers = manifest.get("config"), manifest.get("layers")
    if manifest.get("manifests") or not isinstance(config, dict) or not isinstance(layers, list) or not layers:
        raise OllamaError("Ollama produced an unexpected manifest format for the standalone checkpoint.")
    if any(not isinstance(layer, dict) for layer in layers):
        raise OllamaError("Ollama produced an invalid layer descriptor.")
    blobs = root / "blobs"
    if blobs.resolve() != blobs:
        raise OllamaError("The local Ollama blob directory is redirected.")
    blobs.mkdir(parents=True, exist_ok=True)
    for digest in dict.fromkeys(layer.get("digest") for layer in [config, *layers]):
        job_checkpoint()
        source = _blob(staging, digest)
        expected = digest.removeprefix("sha256:")
        if file_sha256(source) != expected:
            raise OllamaError(f"Staged Ollama blob {digest} failed its content hash.")
        target = blobs / source.name
        try:
            os.link(source, target, follow_symlinks=False)
        except FileExistsError:
            if file_sha256(_blob(root, digest)) != expected:
                raise OllamaError(f"Stored Ollama blob {digest} failed its content hash.")


def deploy_ollama(path: str | Path, tag: str, *, approved: bool = False, progress=None) -> dict:
    """Publish a verified export locally, then require one text generation there."""
    if approved is not True:
        raise PermissionError("Installing a new Ollama tag requires explicit approval.")
    name = _TAG.fullmatch(tag)
    if not name or name["registry"] or tag != tag.lower():
        raise ValueError("Choose a new lowercase local Ollama tag such as qwen4:snug.")
    if installed_tag(tag) is not None:
        raise OllamaError(f"Ollama tag '{tag}' already exists. Choose a new tag.")

    root = _models_dir()
    target = _manifest_file(root, name)
    if target.resolve() != target or target.exists():
        raise OllamaError(f"Ollama tag '{tag}' already exists or its local path is redirected.")
    ollama = shutil.which("ollama")
    if not ollama:
        raise OllamaError("The Ollama CLI is required to install a safetensors checkpoint.")
    checkpoint = Path(path).expanduser().resolve()
    if progress:
        progress(0.05, "checking the production export against its verification manifest")
    source = _verified_export(checkpoint)
    _guard_disk(root / ".snugllm-deploy", sum(item[2] for item in source.values()))

    with tempfile.TemporaryDirectory(prefix=".snugllm-deploy-", dir=root) as work:
        if progress:
            progress(0.2, "preparing the checkpoint in an isolated Ollama store")
        staging = Path(work)
        _create_safetensors(ollama, checkpoint, tag, staging)
        if source != directory_signature(checkpoint):
            raise OllamaError("The verified export changed during installation.")
        staged_manifest = _manifest_file(staging, name)
        if staged_manifest.resolve() != staged_manifest or not staged_manifest.is_file():
            raise OllamaError("Ollama did not write the expected local safetensors manifest.")
        manifest_digest = file_sha256(staged_manifest)
        if progress:
            progress(0.8, "installing immutable blobs and publishing the new tag")
        _install_blobs(root, staging, _read_object(staged_manifest))
        if target.resolve() != target or installed_tag(tag) is not None:
            raise OllamaError(f"Ollama tag '{tag}' already exists or its local path is redirected.")
        target.parent.mkdir(parents=True, exist_ok=True)
        finish_job()
        try:
            os.link(staged_manifest, target, follow_symlinks=False)
        except FileExistsError as e:
            raise OllamaError(f"Ollama tag '{tag}' already exists. Choose a new tag.") from e

    if progress:
        progress(0.9, "checking that the new tag generates text in Ollama")
    try:
        installed = installed_tag(tag)
        if not installed or str(installed.get("digest", "")).removeprefix("sha256:") != manifest_digest:
            raise OllamaError("The running Ollama service did not see the installed manifest. Check OLLAMA_MODELS.")
        smoke = _generate(tag, "Finish this sentence: One plus one equals", context_length=1024, max_tokens=32)
        if not smoke.get("done") or not smoke.get("eval_count") or not str(smoke.get("response") or "").strip():
            raise OllamaError("Ollama returned no completed text.")
    except OllamaError as e:
        raise OllamaError(f"Installed '{tag}', but its Ollama smoke check failed: {e}") from e
    if progress:
        progress(1, "Ollama smoke check passed")
    return {"path": str(checkpoint), "tag": tag, "digest": manifest_digest, "smoke_verified": True,
            "generation_tokens": smoke["eval_count"]}
