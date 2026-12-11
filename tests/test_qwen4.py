import json
import struct
from pathlib import Path

from snugllm import api, jobs
from snugllm.adapters import qwen4
from snugllm.analysis.importance import Importance
from snugllm.core import open_model
from snugllm.discovery.hardware import Hardware
from snugllm.evaluation import benchmark, fingerprint
from snugllm.execution import verify
from snugllm.execution import import_ollama
from snugllm.execution.runner_util import WorkerError
from snugllm.execution.surgery import SurgeryError, execute
from snugllm.experiments.store import Store
from snugllm.io.ollama import JSON_LAYER, TENSOR_LAYER
from snugllm.io.safetensors_io import read_bytes
from snugllm.planning.compat import validate
from snugllm.planning.plan import Plan
from snugllm.planning.policy import WORKLOADS

from .test_inkling import _write
from .test_ollama import _blob


def _write_store(tmp_path, monkeypatch, *, native_mixed=False):
    root = tmp_path / "store"
    manifests = root / "manifests" / "registry.ollama.ai" / "library" / "qwen4"
    manifests.mkdir(parents=True)
    (root / "blobs").mkdir()
    monkeypatch.setenv("OLLAMA_MODELS", str(root))
    prefix = "model.language_model.layers.0.mlp"
    config = {"model_type": "qwen4_moe",
              "text_config": {"num_hidden_layers": 1, "num_experts": 8, "num_experts_per_tok": 2,
                              "layer_types": ["full_attention"], "ngram_vocab_size_base": 10},
              "vision_config": {"hidden_size": 4}}
    weights = {prefix + ".gate.weight": ("F32", [8, 1], struct.pack("<8f", *range(8))),
               "model.visual.patch_embed.proj.weight": ("U8", [1], b"v"),
               "model.language_model.layers.0.ple.ngram_embedding.weight": ("U8", [1], b"n")}
    for projection in ("gate_up_proj", "down_proj"):
        name = prefix + ".experts." + projection
        weights[name] = ("U32", [8, 1, 1], struct.pack("<8I", *range(8)))
        weights[name + "_scales"] = ("F8_E8M0", [8, 1, 1], bytes(range(8)))
        weights[name + "_amax"] = ("F32", [8], struct.pack("<8f", *range(8)))
    if native_mixed:
        config["auto_map"] = {"AutoConfig": "configuration_qwen4.Qwen4Config"}
        config["quantization"] = {"bits": 8, "mode": "mxfp8"}
        config["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}
        shared = prefix + ".shared_expert.down_proj.weight"
        weights[shared] = ("U32", [1, 8], bytes(range(32)))
        weights[shared + ".scale"] = ("F8_E8M0", [1, 1], b"s")
        ple = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"
        weights[ple] = ("U32", [1, 2], bytes(8))
        weights[ple + ".scale"] = ("F8_E4M3", [1, 1], bytes(1))
        weights[ple + ".global_scale"] = ("F32", [], struct.pack("<f", 672))
        for projection, rows in (("gate_up_proj", 2), ("down_proj", 1)):
            name = prefix + ".experts." + projection
            weights[name] = ("U32", [8, rows, 2], bytes(8 * rows * 8))
            weights[name + ".scale"] = ("F8_E4M3", [8, rows, 1], bytes(8 * rows))
            weights[name + ".weight.global_scale"] = ("F32", [8], struct.pack("<8f", *([1344.0] * 8)))
            weights.pop(name + "_scales")
            weights.pop(name + "_amax")
    shard = tmp_path / "source.safetensors"
    _write(shard, weights)
    layers = [
        {"mediaType": JSON_LAYER, "name": "config.json", "digest": _blob(root, json.dumps(config).encode())},
        {"mediaType": JSON_LAYER, "name": "tokenizer.json", "digest": _blob(root, b"{}")},
        {"mediaType": TENSOR_LAYER, "digest": _blob(root, shard.read_bytes())},
    ]
    if native_mixed:
        layers = [layer for layer in layers if layer.get("name") != "tokenizer.json"]
        layers.extend([
            {"mediaType": JSON_LAYER, "name": "processor_config.json", "digest": _blob(root, b'{"auto_map":{"AutoProcessor":"processing_qwen4.Qwen4Processor"},"chat_template":"{{messages}}"}')},
            {"mediaType": JSON_LAYER, "name": "tokenizer-compat/chat_template.jinja", "digest": _blob(root, b"{{ messages }}")},
            {"mediaType": JSON_LAYER, "name": "tokenizer-compat/tokenizer.json", "digest": _blob(root, b'{"version":"1.0"}')},
            {"mediaType": JSON_LAYER, "name": "tokenizer-compat/tokenizer_config.json", "digest": _blob(root, b'{"tokenizer_file":"/old/path","eos_token":"<end>"}')},
        ])
    (manifests / "test").write_text(json.dumps({"layers": layers}))
    return root, prefix, weights


def test_ollama_qwen4_import_writes_valid_mixed_quantization_before_load(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen4, "vlm_model_available", lambda module: True)
    root, prefix, weights = _write_store(tmp_path, monkeypatch, native_mixed=True)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    destination = tmp_path / "normalized"

    def load_check(command, args, timeout):
        assert command == "load_check"
        assert not destination.exists()
        model = open_model(args["path"])
        config = model.ckpt.config
        assert "auto_map" not in config
        staged = Path(args["path"])
        assert json.loads((staged / "processor_config.json").read_text()) == {"chat_template": "{{messages}}"}
        assert (staged / "chat_template.jinja").read_text() == "{{ messages }}"
        assert json.loads((staged / "tokenizer.json").read_text()) == {"version": "1.0"}
        assert json.loads((staged / "tokenizer_config.json").read_text()) == {
            "tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<end>",
        }
        q = config["quantization"]
        assert q["group_size"] == 32 and q["bits"] == 8 and q["mode"] == "mxfp8"
        assert q == config["quantization_config"]
        runtime = "language_model.model.layers.0.mlp"
        for projection in ("gate_proj", "up_proj", "down_proj"):
            assert q[f"{runtime}.switch_mlp.{projection}"] == {"mode": "nvfp4", "bits": 4, "group_size": 16}
        global_scale = model.ckpt.tensors[prefix + ".experts.gate_up_proj.weight_scale_2"]
        assert struct.unpack("<8f", read_bytes(global_scale)) == (0.5,) * 8
        ple_scale = model.ckpt.tensors[
            "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight_scale_2"
        ]
        assert struct.unpack("<f", read_bytes(ple_scale)) == (0.25,)
        assert not any(key.endswith(".weight.global_scale") for key in model.ckpt.tensors)
        assert q[f"{runtime}.shared_expert.down_proj"] == {"mode": "mxfp8", "bits": 8, "group_size": 32}
        for name in (prefix + ".shared_expert.down_proj", prefix + ".experts.gate_up_proj",
                     prefix + ".experts.down_proj"):
            tensor = model.ckpt.tensors[name + ".scales"]
            assert tensor.dtype == "U8"
            original_key = name + (".weight.scale" if "shared_expert" in name else ".scale")
            assert read_bytes(tensor) == weights[original_key][2]
        return {"generation_tokens": 1}

    monkeypatch.setattr(import_ollama, "run_worker", load_check)
    result = import_ollama.import_ollama("qwen4:test", destination)
    assert result["runtime_verified"]
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_ollama_import_and_qwen4_expert_pruning(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen4, "vlm_model_available", lambda module: module == "qwen4_moe")
    root, prefix, weights = _write_store(tmp_path, monkeypatch)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    path = tmp_path / "standalone"
    runtime_checks = []

    def load_check(command, args, timeout):
        assert command == "load_check" and not path.exists()
        assert open_model(args["path"]).report.num_experts == 8
        runtime_checks.append(command)
        return {"sample": "OK", "generation_tokens": 1}

    monkeypatch.setattr(import_ollama, "run_worker", load_check)
    imported = import_ollama.import_ollama("qwen4:test", path)
    assert imported["expert_pruning"]["status"] == "experimental"
    assert imported["runtime_verified"] and runtime_checks == ["load_check"]
    original = open_model(str(path))
    assert original.ckpt.tensors[prefix + ".experts.gate_up_proj_scales"].dtype == "U8"
    plan = Plan(expert_prune_ratio=0.5, allow_text_only_multimodal=True)
    assert validate(plan, original.report, original.adapter).ok
    assert not validate(Plan(expert_prune_ratio=0.5, merge_experts=True, allow_text_only_multimodal=True),
                        original.report, original.adapter).ok
    output = tmp_path / "pruned"
    importance = Importance(original.fingerprint, "heuristic", expert_scores={0: list(range(8))})
    execute(original, plan, output, importance=importance, runtime_check=False)
    pruned = open_model(str(output))
    assert pruned.report.num_experts == 4 and pruned.report.experts_per_token == 2
    assert pruned.ckpt.config["text_config"]["ngram_vocab_size_base"] == 10
    for name in weights:
        source_tensor = original.ckpt.tensors[name]
        result_tensor = pruned.ckpt.tensors[name]
        data = read_bytes(source_tensor)
        assert read_bytes(result_tensor) == (data[len(data) // 2:] if name.startswith(prefix) else data)
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_import_stops_before_copy_when_vlm_is_missing(tmp_path, monkeypatch):
    _write_store(tmp_path, monkeypatch)
    monkeypatch.setattr(qwen4, "vlm_model_available", lambda module: False)
    path = tmp_path / "standalone"
    try:
        import_ollama.import_ollama("qwen4:test", path)
    except SurgeryError as error:
        assert "Install the project's [vlm] extra" in str(error)
    else:
        raise AssertionError("Import succeeded without its required runtime.")
    assert not path.exists() and not list(tmp_path.glob(".snugllm-import-*"))


def test_import_rejects_unrecognized_expert_layout_before_copy(tmp_path, monkeypatch):
    root, prefix, weights = _write_store(tmp_path, monkeypatch)
    monkeypatch.setattr(qwen4, "vlm_model_available", lambda module: True)
    manifest_file = root / "manifests/registry.ollama.ai/library/qwen4/test"
    manifest = json.loads(manifest_file.read_text())
    shard = tmp_path / "unrecognized.safetensors"
    _write(shard, {name: tensor for name, tensor in weights.items() if name != prefix + ".gate.weight"})
    manifest["layers"][-1]["digest"] = _blob(root, shard.read_bytes())
    manifest_file.write_text(json.dumps(manifest))
    problem = api.inspect("qwen4:test")["model"]["import_blocker"]
    assert "Layer 0 uses an unrecognized expert or router layout" in problem
    output = tmp_path / "never-created" / "checkpoint"
    try:
        import_ollama.import_ollama("qwen4:test", output)
    except SurgeryError as error:
        assert str(error) == problem
    else:
        raise AssertionError("Import accepted a missing expert router.")
    assert not output.parent.exists()


def test_import_failure_never_publishes_the_checkpoint(tmp_path, monkeypatch):
    _write_store(tmp_path, monkeypatch)
    monkeypatch.setattr(qwen4, "vlm_model_available", lambda module: True)
    path = tmp_path / "standalone"

    def runtime_failure(command, args, timeout):
        assert command == "load_check" and not path.exists()
        raise WorkerError("strict load rejected the tensors")

    monkeypatch.setattr(import_ollama, "run_worker", runtime_failure)
    try:
        import_ollama.import_ollama("qwen4:test", path)
    except SurgeryError as error:
        assert "strict load rejected the tensors" in str(error)
    else:
        raise AssertionError("Import published a checkpoint that failed to load.")
    assert not path.exists() and not list(tmp_path.glob(".snugllm-import-*"))


def test_qwen4_calibration_uses_the_same_memory_check_in_inspection_and_execution(tmp_path, monkeypatch):
    _write_store(tmp_path, monkeypatch)
    monkeypatch.setattr(qwen4, "vlm_model_available", lambda module: True)
    monkeypatch.setattr(import_ollama, "run_worker", lambda *args, **kwargs: {"generation_tokens": 1})
    path = import_ollama.import_ollama("qwen4:test", tmp_path / "standalone")["path"]
    monkeypatch.setattr(api, "hardware", lambda: Hardware(
        chip="test", gpu_cores=None, memory_bytes=2**30, free_disk_bytes=100 * 2**30,
        bandwidth_gbps=None, os="test", reserve_bytes=2**30 // 5,
    ))
    result = api.inspect(path)
    assert "budget is 0.80 GiB" in result["calibration_blocker"]
    assert result["baseline_estimate"]["memory"]["calibration_bytes"]["value"] > 1.5 * 2**30
    assert "Reload in mlx-vlm" in next(o for o in result["opportunities"] if o["id"] == "experts")["required_validation"]
    try:
        api.analyze(path)
    except ValueError as error:
        assert str(error) == result["calibration_blocker"]
    else:
        raise AssertionError("Calibration started with insufficient memory.")


def test_qwen4_jobs_import_experiment_and_export(tmp_path, monkeypatch):
    _write_store(tmp_path, monkeypatch)
    monkeypatch.setattr(qwen4, "vlm_model_available", lambda module: True)
    monkeypatch.setattr(fingerprint, "needs_streaming", lambda path: False)

    def worker(command, args, **kwargs):
        if command == "load_check":
            return {"sample": "OK", "generation_tokens": 1}
        if command == "benchmark":
            return {"generation_tps": 10.0, "peak_memory_bytes": 1024}
        assert command == "fingerprint"
        if "save_npz" in args:
            Path(args["save_npz"]).write_bytes(b"fixture")
        return {"streamed": False, "categories": {
            name: {"ppl": 2.0, "kl": 0.0, "top1_agreement": 1.0, "probe_pass_rate": 1.0,
                   "text_samples": len(data["texts"]), "compared_samples": len(data["texts"]),
                   "probes": [{"pass": True} for _ in data["probes"]]}
            for name, data in args["categories"].items()
        }}

    for module in (import_ollama, verify, benchmark, fingerprint):
        monkeypatch.setattr(module, "run_worker", worker)

    holdout = tmp_path / "holdout"
    holdout.mkdir()
    for category in WORKLOADS["coding"]:
        entries = [{"text": f"{category} evaluation text {i}."} for i in range(5)]
        entries += [{"prompt": f"{category} evaluation probe {i}?", "expect": ["OK"]} for i in range(3)]
        (holdout / f"{category}.jsonl").write_text("\n".join(map(json.dumps, entries)))
    store = Store()

    def run(kind, args):
        job = jobs.run(store, jobs.submit(store, kind, args))
        assert job["status"] == "done"
        return job["result"]

    imported = run("import_ollama", {"tag": "qwen4:test", "out_dir": str(tmp_path / "copied")})
    source = open_model(imported["path"])
    importance = Importance(source.fingerprint, "heuristic", expert_scores={0: list(range(8))})
    store.save_importance(source.fingerprint, "static", importance.evidence, importance.to_dict())
    args = {"path": imported["path"], "plan": Plan(
        expert_prune_ratio=0.5, allow_text_only_multimodal=True
    ).to_dict(), "policy": {"workload": "coding", "holdout_dir": str(holdout)}}
    experiment = run("experiment", args)
    assert experiment["verdict"] == "pass"
    destination = tmp_path / "production"
    production = run("export", {**args, "out_dir": str(destination), "approved": True,
                                "experiment_id": experiment["id"]})
    assert production["verdict"] == "pass"
    assert (destination / "SNUGLLM_REPORT.html").is_file()
    assert open_model(str(destination)).report.num_experts == 4
