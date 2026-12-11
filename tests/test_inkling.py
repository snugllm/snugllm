import json
import struct
import sys
from types import ModuleType, SimpleNamespace

from snugllm.adapters import inkling
from snugllm.analysis.importance import Importance
from snugllm.core import open_model
from snugllm.execution.surgery import execute
from snugllm.execution.worker import _evaluation_runtime
from snugllm.io.safetensors_io import read_bytes
from snugllm.planning.compat import validate
from snugllm.planning.estimator import estimate
from snugllm.planning.plan import Plan


def _write(path, tensors):
    header, data = {}, bytearray()
    for name, (dtype, shape, contents) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(contents)]}
        data.extend(contents)
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)


def _checkpoint(path, *, incomplete=False):
    path.mkdir()
    loop = {"core_start": 1, "core_end": 2, "num_passes": 3}
    config = {"model_type": "inkling2_loop", "vision_config": {"hidden_size": 4}, "mtp_config": {"num_hidden_layers": 1},
              "text_config": {"model_type": "inkling2_loop_text", "num_hidden_layers": 2, "n_routed_experts": 8,
                              "num_experts_per_tok": 2, "local_layer_ids": [0], "loop_config": loop},
              "quantization": {"mode": "nvfp4", "bits": 4, "group_size": 16}}
    q = config["quantization"]
    weights = {"vision_tower.proj.weight": ("U8", [1], b"v")}
    for i in range(2):
        layer = f"language_model.model.layers.{i}.mlp"
        weights[layer + ".gate_weight"] = ("F32", [8, 1], struct.pack("<8f", *range(8)))
        weights[layer + ".e_score_correction_bias"] = ("F32", [8], struct.pack("<8f", *range(8)))
        for projection in ("gate_proj", "up_proj", "down_proj"):
            name = f"{layer}.switch_mlp.{projection}"
            if i == 1:
                q[name] = {"mode": "mxfp8", "bits": 8, "group_size": 32}
            weights[name + ".weight"] = ("U32", [8, 1, 1], struct.pack("<8I", *range(8)))
            dtype = "F8_E8M0" if i == 1 else "U8"
            shape = [7 if incomplete and i == 0 and projection == "up_proj" else 8, 1, 1]
            weights[name + ".scales"] = (dtype, shape, bytes(range(shape[0])))
            if i == 0:
                weights[name + ".weight_scale_2"] = ("F32", [8], struct.pack("<8f", *range(8)))
    _write(path / "model.safetensors", weights)
    _write(path / "mtp.safetensors", {"mtp.weight": ("U8", [2], b"mt")})
    (path / "config.json").write_text(json.dumps(config))
    return open_model(str(path))


def test_inkling_prunes_expert_axes_and_preserves_loop_vision_and_mtp(tmp_path, monkeypatch):
    monkeypatch.setattr(inkling, "inkling_vlm_available", lambda: True)
    model = _checkpoint(tmp_path / "source")
    assert isinstance(model.adapter, inkling.Inkling2Adapter)
    assert model.report.layer_pattern == "SA"
    assert model.adapter.capability("experts", model.report).status == "experimental"
    plan = Plan(expert_prune_ratio=0.5, allow_text_only_multimodal=True)
    importance = Importance(model.fingerprint, "heuristic", expert_scores={i: list(range(8)) for i in range(2)})
    output = tmp_path / "out"
    manifest = execute(model, plan, output, importance=importance, runtime_check=False)
    candidate = open_model(str(output))
    assert manifest["verification"]["ok"]
    assert candidate.report.num_experts == 4
    assert candidate.report.experts_per_token == model.report.experts_per_token
    assert candidate.ckpt.config["text_config"]["loop_config"] == model.ckpt.config["text_config"]["loop_config"]
    assert candidate.ckpt.quantization == model.ckpt.quantization
    assert candidate.ckpt.total_bytes == estimate(model.ckpt, model.report, plan, model.adapter).final_bytes
    assert (output / "mtp.safetensors").read_bytes() == (model.ckpt.path / "mtp.safetensors").read_bytes()
    assert "mtp.weight" not in json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
    assert read_bytes(candidate.ckpt.tensors["vision_tower.proj.weight"]) == b"v"
    for layer in model.report.moe_layers:
        for name in layer.expert_tensors + layer.router_tensors:
            original, pruned = model.ckpt.tensors[name], candidate.ckpt.tensors[name]
            assert pruned.shape == (4, *original.shape[1:])
            assert pruned.dtype == original.dtype
            assert read_bytes(pruned) == read_bytes(original)[original.nbytes // 2:]


def test_inkling_blocks_missing_runtime_and_unrecognized_expert_layout(tmp_path, monkeypatch):
    model = _checkpoint(tmp_path / "source")
    monkeypatch.setattr(inkling, "inkling_vlm_available", lambda: False)
    assert model.adapter.capability("experts", model.report).status == "unsupported"
    monkeypatch.setattr(inkling, "inkling_vlm_available", lambda: True)
    incomplete = _checkpoint(tmp_path / "incomplete", incomplete=True)
    assert incomplete.adapter.capability("experts", incomplete.report).status == "inspection-only"
    for plan in (Plan(remove_layers=[1]), Plan(expert_prune_ratio=0.5),
                 Plan(expert_prune_ratio=0.5, allow_text_only_multimodal=True, merge_experts=True)):
        assert not validate(plan, model.report, model.adapter).ok


def test_inkling_runtime_uses_local_vlm_and_rejects_legacy_header_fallback(tmp_path, monkeypatch):
    model = _checkpoint(tmp_path / "source")
    mx = ModuleType("mlx.core")
    mx.load = lambda path: {}
    mlx = ModuleType("mlx")
    mlx.core = mx
    vlm = ModuleType("mlx_vlm")
    prompts = ModuleType("mlx_vlm.prompt_utils")
    processor = SimpleNamespace(tokenizer=object())
    calls = []

    def load(path, *, trust_remote_code):
        calls.append((path, trust_remote_code))
        return SimpleNamespace(config={}, language_model=lambda ids: SimpleNamespace(logits=ids)), processor

    vlm.load = load
    vlm.stream_generate = lambda model, processor, prompt, **kwargs: iter((prompt, kwargs))
    prompts.apply_chat_template = lambda processor, cfg, prompt, *, num_images: f"{num_images}:{prompt}"
    for module in (mlx, mx, vlm, prompts):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    path = str(model.ckpt.path)
    forward, tokenizer, stream_prompt = _evaluation_runtime(path)
    assert calls == [(path, False)]
    assert tokenizer is processor.tokenizer and forward([1, 2]) == [1, 2]
    assert list(stream_prompt("prompt", 4)) == ["0:prompt", {"max_tokens": 4, "temperature": 0.0}]

    def unsupported_dtype(path):
        raise RuntimeError("unknown scalar F8_E8M0")

    mx.load = unsupported_dtype
    try:
        _evaluation_runtime(path)
    except RuntimeError as error:
        assert "cannot read E8M0" in str(error)
    else:
        raise AssertionError("An unsupported runtime reached the MLX-VLM loader.")
    assert calls == [(path, False)]
