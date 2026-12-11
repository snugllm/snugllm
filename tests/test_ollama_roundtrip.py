import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from snugllm.adapters import qwen4
from snugllm.execution import import_ollama, ollama_deploy
from snugllm.execution.surgery import SurgeryError
from snugllm.io import ollama
from snugllm.io.integrity import hash_directory

from .test_ollama import _blob
from .test_qwen4 import _write_store


def test_checkpoint_reuse_has_no_copy_or_runtime_load_and_detects_changed_weights(tmp_path, monkeypatch):
    root, _, _ = _write_store(tmp_path, monkeypatch)
    monkeypatch.setattr(qwen4, "vlm_model_available", lambda model: True)
    ran = []

    def worker(*args, **kwargs):
        ran.append("load")
        return {"generation_tokens": 1}

    monkeypatch.setattr(import_ollama, "run_worker", worker)
    out = tmp_path / "checkpoint"
    assert import_ollama.import_ollama("qwen4:test", out)["reused"] is False
    assert import_ollama.ollama_copy_available("qwen4:test", out)
    assert import_ollama.import_ollama("qwen4:test", out)["reused"] is True
    assert ran == ["load"]

    manifest = root / "manifests" / ollama.REGISTRY / "library" / "qwen4" / "test"
    original = manifest.read_text()
    manifest.write_text(original + "\n")
    with pytest.raises(SurgeryError, match="installed Ollama weights changed"):
        import_ollama.import_ollama("qwen4:test", out)
    manifest.write_text(original)

    copy = next(out.glob("*.safetensors"))
    raw = copy.read_bytes()
    copy.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(SurgeryError, match="differs from its verified receipt"):
        import_ollama.import_ollama("qwen4:test", out)
    assert ran == ["load"]


def test_ollama_benchmark_uses_local_gguf_and_reports_uncached_prompt_rates(monkeypatch):
    calls = []

    def request(endpoint, payload=None, **kwargs):
        calls.append(endpoint)
        if endpoint == "/api/tags":
            return {"models": [{"name": "example:latest"}]}
        if endpoint == "/api/show":
            return {"details": {"format": "gguf"}, "capabilities": ["completion"]}
        assert payload["model"] == "example" and payload["options"]["num_ctx"] == 2048
        return {"done": True, "eval_count": 10, "eval_duration": 500_000_000,
                "prompt_eval_count": 30, "prompt_eval_cached_count": 20, "prompt_eval_duration": 200_000_000}

    monkeypatch.setattr(ollama, "_local_request", request)
    result = ollama.benchmark_ollama("example", repetitions=2)
    assert calls == ["/api/tags", "/api/show", "/api/generate", "/api/generate"]
    assert result["format"] == "gguf"
    assert result["metrics"]["prompt_tps"]["median"] == 50
    assert result["generation_tps"] == 20
    assert result["metrics"]["total_seconds"] is None


def test_ollama_benchmark_refuses_cloud_or_no_local_tag(monkeypatch):
    def request(endpoint, payload=None, **kwargs):
        if endpoint == "/api/tags":
            return {"models": [{"name": "example:cloud"}]}
        if endpoint == "/api/show":
            return {"remote_host": "https://example.invalid", "details": {"format": "gguf"},
                    "capabilities": ["completion"]}
        raise AssertionError("Cloud benchmark reached generation")

    monkeypatch.setattr(ollama, "_local_request", request)
    with pytest.raises(ollama.OllamaError, match="installed in the local Ollama service"):
        ollama.benchmark_ollama("missing:local")
    with pytest.raises(ollama.OllamaError, match="installed GGUF or MLX weights"):
        ollama.benchmark_ollama("example:cloud")


def _export(tmp_path: Path) -> Path:
    export = tmp_path / "verified checkpoint"
    export.mkdir()
    (export / "config.json").write_text("{}")
    (export / "model.safetensors").write_bytes(b"fixture")
    (export / "manifest.json").write_text(json.dumps({
        "tool": "snugllm", "mode": "production", "approved": True, "status": "ok",
        "validation": "validated", "validated_by_experiment": "reference-experiment",
        "policy_verdict": {"verdict": "pass"}, "verification": {"ok": True},
        "output": {"file_sha256": hash_directory(export)},
    }))
    return export


def _ollama_fixture(tmp_path, monkeypatch):
    root = tmp_path / "local-ollama"
    target = root / "manifests" / ollama.REGISTRY / "library" / "example" / "snug"
    monkeypatch.setenv("OLLAMA_MODELS", str(root))
    monkeypatch.setattr(ollama_deploy.shutil, "which", lambda binary: "/fixture/ollama")
    monkeypatch.setattr(ollama_deploy, "installed_tag", lambda tag: (
        {"digest": hashlib.sha256(target.read_bytes()).hexdigest()} if target.exists() else None
    ))

    def create(binary, checkpoint, tag, staging):
        assert binary == "/fixture/ollama" and checkpoint.name == "verified checkpoint" and tag == "example:snug"
        assert staging.parent == root and not target.exists()
        (staging / "blobs").mkdir()
        config = _blob(staging, b"config")
        data = _blob(staging, b"weights")
        manifest = staging / target.relative_to(root)
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({"config": {"digest": config}, "layers": [{"digest": data}]}))

    monkeypatch.setattr(ollama_deploy, "_create_safetensors", create)
    monkeypatch.setattr(ollama_deploy, "_generate", lambda *a, **kw: {"done": True, "eval_count": 3, "response": "Two"})
    return target


def test_deploy_approved_verified_export_installs_new_tag_and_smokes(tmp_path, monkeypatch):
    export = _export(tmp_path)
    target = _ollama_fixture(tmp_path, monkeypatch)
    before = hash_directory(export)
    tag = "example:snug"
    with pytest.raises(PermissionError, match="explicit approval"):
        ollama_deploy.deploy_ollama(export, tag)
    result = ollama_deploy.deploy_ollama(export, tag, approved=True)
    assert result["tag"] == tag and result["smoke_verified"] and result["generation_tokens"] == 3
    assert target.is_file() and hash_directory(export) == before
    with pytest.raises(ollama.OllamaError, match="already exists"):
        ollama_deploy.deploy_ollama(export, tag, approved=True)


def test_deploy_rejects_a_changed_export_before_install(tmp_path, monkeypatch):
    export = _export(tmp_path)
    target = _ollama_fixture(tmp_path, monkeypatch)
    (export / "config.json").write_text('{"changed":true}')
    with pytest.raises(ollama.OllamaError, match="Verified export file changed: config.json"):
        ollama_deploy.deploy_ollama(export, "example:snug", approved=True)
    assert not target.exists()


def test_deploy_never_overwrites_a_tag_created_during_publish(tmp_path, monkeypatch):
    export = _export(tmp_path)
    target = _ollama_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(ollama_deploy, "finish_job", lambda: target.write_text("existing tag"))
    with pytest.raises(ollama.OllamaError, match="already exists"):
        ollama_deploy.deploy_ollama(export, "example:snug", approved=True)
    assert target.read_text() == "existing tag"


def test_cli_conversion_uses_an_offline_endpoint_and_private_store(tmp_path, monkeypatch):
    bound = []
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_MODELS", "/fixture/live-models")
    monkeypatch.setenv("OLLAMA_CREATE_REMOTE", "1")
    sock = SimpleNamespace(bind=bound.append, getsockname=lambda: ("127.0.0.1", 42103))
    monkeypatch.setattr(ollama_deploy.socket, "socket", lambda *args: nullcontext(sock))
    checkpoint = _export(tmp_path)
    staging = tmp_path / "isolated"
    staging.mkdir()

    def popen(argv, **kwargs):
        env = kwargs["env"]
        assert argv == ["/fixture/ollama", "create", "example:snug", "-f", str(staging / "Modelfile")]
        assert (staging / "Modelfile").read_text() == f'FROM "{checkpoint}"\n'
        assert env["OLLAMA_HOST"] == "http://127.0.0.1:42103"
        assert env["OLLAMA_MODELS"] == str(staging) and env["OLLAMA_CREATE_REMOTE"] == "0"
        assert env["OLLAMA_NO_CLOUD"] == "1"
        assert bound == [("127.0.0.1", 0)]
        return nullcontext(SimpleNamespace(communicate=lambda timeout: ("", ""), poll=lambda: 0, returncode=0))

    monkeypatch.setattr(ollama_deploy.subprocess, "Popen", popen)
    ollama_deploy._create_safetensors("/fixture/ollama", checkpoint, "example:snug", staging)


def test_deploy_does_not_install_a_corrupt_staged_blob(tmp_path, monkeypatch):
    export = _export(tmp_path)
    target = _ollama_fixture(tmp_path, monkeypatch)
    create = ollama_deploy._create_safetensors

    def corrupt(binary, checkpoint, tag, staging):
        create(binary, checkpoint, tag, staging)
        next((staging / "blobs").iterdir()).write_bytes(b"changed")

    monkeypatch.setattr(ollama_deploy, "_create_safetensors", corrupt)
    with pytest.raises(ollama.OllamaError, match="Staged Ollama blob .* failed its content hash"):
        ollama_deploy.deploy_ollama(export, "example:snug", approved=True)
    assert not target.exists()
