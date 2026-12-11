import base64
import hashlib
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from snugllm.evaluation import benchmark, fingerprint
from snugllm.evaluation.probes import matches_probe
from snugllm.execution import worker


def test_typed_holdout_loads_and_records_location_independent_image_digest(tmp_path):
    image = tmp_path / "sample.png"
    image.write_bytes(base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a5ioAAAAASUVORK5CYII="
    ))
    fixture = tmp_path / "general.jsonl"
    fixture.write_text("\n".join(json.dumps(p) for p in [
        {"text": "A separate scored text fixture."},
        {"prompt": "Legacy response?", "expect": ["yes"]},
        {"kind": "vision", "prompt": "What color is the sample?", "image": "sample.png", "expect": ["white"]},
        {"kind": "long_context", "prompt": "Find the key in this document.", "expect": ["blue"], "min_prompt_tokens": 64},
    ]))
    categories = fingerprint.eval_payload("general", str(tmp_path))
    assert categories["general"]["texts"] == ["A separate scored text fixture."]
    observed = categories["general"]["probes"][1]
    assert observed["_image_path"] == str(image.resolve())
    payload = fingerprint.holdout_provenance(categories)
    assert "_image_path" not in payload["general"]["probes"][1]
    assert len(payload["general"]["probes"][1]["image_sha256"]) == 64
    assert payload["general"]["probes"][2]["min_prompt_tokens"] == 64

    fixture.write_text(json.dumps({"kind": "vision", "prompt": "image", "image": "../sample.png", "expect": ["x"]}))
    with pytest.raises(ValueError, match="inside the holdout directory"):
        fingerprint.eval_payload("general", str(tmp_path))


def test_structured_and_coding_probes_check_results_without_running_model_code(tmp_path):
    tool = {"kind": "tool", "expect": {"name": "lookup", "arguments": {"id": 42}}}
    assert matches_probe(tool, '{"arguments":{"id":42},"name":"lookup"}')
    assert not matches_probe(tool, '{"name":"lookup","arguments":{"id":42},"explanation":"done"}')
    assert not matches_probe(tool, '{"name":"bad","name":"lookup","arguments":{"id":42}}')
    assert not matches_probe({"kind": "json", "expect": {"ok": True}}, '{"ok":1}')

    code = {"kind": "code", "function": "clamp", "cases": [
        {"args": [-4, 0, 10], "expect": 0},
        {"args": [2, 0, 10], "expect": 2},
        {"args": [14, 0, 10], "expect": 10},
    ]}
    solution = "def clamp(n, lo, hi):\n    return lo if n < lo else (hi if n > hi else n)"
    assert matches_probe(code, solution)
    assert not matches_probe(code, solution.replace("n > hi", "n < hi"))
    marker = tmp_path / "should-never-be-written"
    attempted_write = f"def clamp(n, lo, hi):\n    return open({str(marker)!r}, 'w')"
    assert not matches_probe(code, attempted_write)
    assert not marker.exists()


def test_compare_reports_paired_coverage_and_unavailable_probe_kinds():
    def result(*probes):
        return {"categories": {"general": {"probes": list(probes)}}}

    base = result({"id": 0, "kind": "tool", "pass": True}, {"id": 1, "kind": "vision", "pass": True})
    new = result({"id": 0, "kind": "tool", "pass": False}, {"id": 1, "kind": "vision", "pass": None})
    report = fingerprint.compare(base, new, "general")
    assert report["coverage"]["general"]["probes"] == 1
    assert report["weighted"]["probe_pass_ratio"] == 0.0
    assert report["probe_kinds"]["tool"]["regressions"] == 1
    assert report["probe_kinds"]["vision"]["unavailable"] == 1


def test_generation_probes_require_observed_context_and_skip_unsupported_media():
    tok = SimpleNamespace(encode=lambda text: list(text))
    calls = []

    def generate(prompt, max_tokens):
        calls.append((prompt, max_tokens))
        yield SimpleNamespace(text="blue", generation_tokens=1, prompt_tokens=8)

    results = worker._run_probes([
        {"kind": "long_context", "prompt": "x" * 40, "min_prompt_tokens": 16, "expect": ["blue"]},
        {"kind": "vision", "prompt": "image", "expect": ["yes"]},
        {"prompt": "answer", "expect": ["blue"]},
    ], generate, tok)
    assert results[0]["pass"] is None and results[0]["prompt_tokens"] == 8
    assert "no image input" in results[1]["skipped"]
    assert results[2]["pass"] is True
    assert calls == [("x" * 40, 16), ("answer", 16)]


def test_vision_fixture_passes_verified_image_bytes_to_image_runtime(tmp_path, monkeypatch):
    image = tmp_path / "sample.png"
    raw = b"fixture image bytes"
    image.write_bytes(raw)
    decoded = object()

    class Image:
        width = height = 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def convert(self, mode):
            assert mode == "RGB"
            return decoded

    def open_image(file, formats):
        assert file.read() == raw
        assert formats == ["PNG", "JPEG", "WEBP"]
        return Image()

    pil = ModuleType("PIL")
    pil.Image = SimpleNamespace(open=open_image)
    monkeypatch.setitem(sys.modules, "PIL", pil)

    def generate(prompt, max_tokens, *, image):
        assert image is decoded
        yield SimpleNamespace(text="A blue square", generation_tokens=3, prompt_tokens=16)

    generate.supports_images = True
    tok = SimpleNamespace(encode=list)
    fixture = {"kind": "vision", "prompt": "color?", "expect": ["blue"], "_image_path": str(image),
               "image_sha256": hashlib.sha256(raw).hexdigest()}
    result = worker._run_probes([fixture], generate, tok)
    assert result[0]["pass"] is True
    image.write_bytes(b"changed data")
    with pytest.raises(ValueError, match="changed during evaluation"):
        worker._run_probes([fixture], generate, tok)


def test_benchmark_repeats_only_eligible_contexts_and_uses_observed_timings(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"max_position_embeddings": 768}))
    core = ModuleType("mlx.core")
    core.get_peak_memory = lambda: 42
    core.reset_peak_memory = lambda: None
    mlx = ModuleType("mlx")
    mlx.core = core
    monkeypatch.setitem(sys.modules, "mlx", mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    seen = []

    def stream(prompt, max_tokens):
        seen.append((len(prompt), max_tokens))
        yield SimpleNamespace(text="x", prompt_tokens=len(prompt), generation_tokens=1, prompt_tps=100,
                              generation_tps=[11, 17, 14][(len(seen) - 1) % 3])

    tok = SimpleNamespace(encode=lambda _, **kwargs: [1, 2, 3])
    monkeypatch.setattr(worker, "_evaluation_runtime", lambda _: (None, tok, stream))
    monkeypatch.setattr(fingerprint, "needs_streaming", lambda _: False)
    monkeypatch.setattr(benchmark, "run_worker", lambda name, args, timeout: worker.cmd_benchmark({**args, "energy": False}))

    result = benchmark.benchmark(tmp_path, max_tokens=32, context_tokens=(128, 512, 1024))
    assert seen == [(128, 32)] * 3 + [(512, 32)] * 3
    assert result["method"]["primary_context_tokens"] == 512
    assert result["generation_tps"] == 14
    assert result["contexts"][0]["summary"]["generation_tps"]["samples"] == 3
    assert result["contexts"][1]["summary"]["prompt_tokens"]["min"] == 512
    assert result["contexts"][2]["runs"] == [] and "context limit" in result["contexts"][2]["skipped"]
    unavailable = benchmark.benchmark(tmp_path, max_tokens=32, context_tokens=(128, 1024), primary_context_tokens=1024)
    assert unavailable["contexts"][0]["summary"]["generation_tps"]["samples"] == 3
    assert unavailable["method"]["primary_context_tokens"] == 1024
    assert unavailable["generation_tps"] is None


def test_vlm_benchmark_leaves_room_for_template_tokens():
    tok = SimpleNamespace(encode=lambda text, **kwargs: list(map(ord, text)), decode=lambda ids: "".join(map(chr, ids)))

    def stream(prompt, max_tokens):
        raise AssertionError("The prompt builder does not generate text.")

    stream.formatted_prompt_tokens = lambda prompt: len(prompt) + 5
    assert worker._benchmark_prompt("note", 8, tok, stream) == "not"
    assert worker._benchmark_prompt("note", 4, tok, stream) is None
