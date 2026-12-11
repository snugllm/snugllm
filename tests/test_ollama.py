import hashlib
import json
import struct
from types import SimpleNamespace

from snugllm import api
from snugllm.adapters.base import ALL_OPS
from snugllm.io import ollama
from snugllm.io.ollama import JSON_LAYER, TENSOR_LAYER, cached_models
from snugllm.planning.compat import validate
from snugllm.planning.plan import Plan

TAG = "qwen4:35b-a3b-nvfp4"


def _blob(root, contents):
    digest = hashlib.sha256(contents).hexdigest()
    (root / "blobs" / f"sha256-{digest}").write_bytes(contents)
    return f"sha256:{digest}"


def _write_store(tmp_path, *, manifest_list=False):
    root = tmp_path / "models"
    model_dir = root / "manifests" / "registry.ollama.ai" / "library" / "qwen4"
    model_dir.mkdir(parents=True)
    (root / "blobs").mkdir()
    config = {"model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 1}}
    config_digest = _blob(root, json.dumps(config).encode())
    header = json.dumps({"model.layers.0.norm.weight": {
        "dtype": "F32", "shape": [1], "data_offsets": [0, 4],
    }}).encode()
    tensor_digest = _blob(root, struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0))
    layers = [{"mediaType": JSON_LAYER, "name": "config.json", "digest": config_digest},
              {"mediaType": TENSOR_LAYER, "name": "tensor", "digest": tensor_digest}]
    mlx = {"runner": "mlx", "format": "safetensors", "layers": layers + [layers[1]]}
    gguf = {"runner": "llamacpp", "format": "gguf", "layers": []}
    if manifest_list:
        ref = _blob(root, json.dumps(mlx).encode())
        manifest = {"manifests": [gguf, {"runner": "mlx", "format": "safetensors", "digest": ref}]}
    else:
        manifest = mlx
    (model_dir / "35b-a3b-nvfp4").write_text(json.dumps(manifest))
    (model_dir / "35b-a3b-gguf").write_text(json.dumps(gguf))
    return root


def test_local_ollama_mlx_tag_uses_headers_from_existing_blobs(tmp_path, monkeypatch):
    root = _write_store(tmp_path)
    monkeypatch.setenv("OLLAMA_MODELS", str(root))
    monkeypatch.setattr(ollama, "_request", lambda endpoint, payload=None: {})
    monkeypatch.setattr(api, "hardware", lambda: SimpleNamespace(
        usable_bytes=2**30, free_disk_bytes=2**30, bandwidth_gbps=None, to_dict=lambda: {}
    ))
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    result = api.inspect(TAG)
    assert result["model"]["name"] == TAG and result["model"]["path"] == TAG
    assert result["architecture"]["model_type"] == "qwen4_moe"
    assert result["architecture"]["total_bytes"] == 4
    assert result["adapter"]["name"] == "Ollama MLX (inspection-only)"
    capabilities = result["adapter"]["capabilities"]
    assert set(capabilities) == set(ALL_OPS)
    assert capabilities["healing"]["status"] == "inspection-only"
    assert all(cap["status"] == "inspection-only" for cap in capabilities.values())
    model = api.model(TAG)
    assert not validate(Plan(quant_bits=4), model.report, model.adapter).ok
    assert [row["name"] for row in cached_models()] == ["qwen4:35b-a3b-gguf", TAG]
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_ollama_manifest_selects_local_mlx_child_and_explains_gguf(tmp_path, monkeypatch):
    root = _write_store(tmp_path, manifest_list=True)
    monkeypatch.setenv("OLLAMA_MODELS", str(root))
    monkeypatch.setattr(ollama, "_request", lambda endpoint, payload=None: {})
    assert api.model(TAG).report.total_bytes == 4
    try:
        api.model("qwen4:35b-a3b-gguf")
    except ValueError as error:
        assert "no locally installed MLX safetensors variant" in str(error)
    else:
        raise AssertionError("GGUF tag resolved as a safetensors checkpoint.")
    assert api.inspect("qwen4:35b-a3b-gguf")["ollama_metadata"]["format"] == "gguf"


def test_ollama_service_catalog_and_metadata_include_models_without_local_mlx(tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODELS", str(_write_store(tmp_path)))
    requests = []

    def request(endpoint, payload=None):
        requests.append((endpoint, payload))
        if endpoint == "/api/tags":
            return {"models": [{"name": "embedding:latest"}, {"model": "gemma4"}]}
        assert endpoint == "/api/show" and payload == {"model": "embedding:latest"}
        return {"model_info": {"general.architecture": "bert", "general.parameter_count": 1000,
                               "bert.context_length": 512, "bert.embedding_length": 256},
                "details": {"format": "gguf", "quantization_level": "Q4_K_M"}, "capabilities": ["embedding"],
                "licenses": ["Apache License\nVersion 2.0, January 2004\nFull text"]}

    monkeypatch.setattr(ollama, "_request", request)
    assert [row["name"] for row in cached_models()] == [
        "embedding:latest", "gemma4:latest", "qwen4:35b-a3b-gguf", TAG,
    ]
    result = api.inspect("embedding:latest")
    assert result["ollama_metadata"] == {"architecture": "bert", "format": "gguf", "parameters": 1000,
                                        "quantization": "Q4_K_M", "context_length": 512, "embedding_length": 256,
                                        "capabilities": ["embedding"], "reported_by": "Ollama service",
                                        "license": "Apache License Version 2.0"}
    assert requests == [("/api/tags", None), ("/api/show", {"model": "embedding:latest"})]
