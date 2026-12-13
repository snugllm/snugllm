"""GGUF builder: tool selection, safe unpacking, source checks and the build flow (no network, no llama.cpp)."""
import io
import json
import tarfile
import zipfile
from pathlib import Path

import pytest

from snugllm.execution import gguf_build as gb


def model_dir(root: Path, config=None, name="Qwen3-0.6B") -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(config or {"model_type": "qwen3", "torch_dtype": "bfloat16"}))
    (d / "model.safetensors").write_bytes(b"x" * 1000)
    return d


def test_picks_the_cpu_build_for_each_system():
    assert gb.asset_name("b1", "Darwin", "arm64") == "llama-b1-bin-macos-arm64.tar.gz"
    assert gb.asset_name("b1", "Windows", "AMD64") == "llama-b1-bin-win-cpu-x64.zip"
    assert gb.asset_name("b1", "Linux", "x86_64") == "llama-b1-bin-ubuntu-x64.tar.gz"
    assert gb.asset_name("b1", "Linux", "aarch64") == "llama-b1-bin-ubuntu-arm64.tar.gz"
    with pytest.raises(gb.BuildError, match="no CPU build"):
        gb.asset_name("b1", "Windows", "ARM64")


def test_only_full_precision_safetensors_can_be_converted(tmp_path):
    assert gb.check_source(model_dir(tmp_path)) == tmp_path / "Qwen3-0.6B"
    with pytest.raises(gb.BuildError, match="already quantized"):
        gb.check_source(model_dir(tmp_path, {"quantization": {"bits": 4}}, "mlx-4bit"))
    with pytest.raises(gb.BuildError, match="not a safetensors model folder"):
        gb.check_source(tmp_path)


def test_hugging_face_snapshots_are_named_after_the_repo(tmp_path):
    snap = tmp_path / "models--Qwen--Qwen3-0.6B" / "snapshots" / "abc123"
    assert gb.model_name(snap) == "Qwen3-0.6B"
    assert gb.model_name(tmp_path / "my-pruned-model") == "my-pruned-model"


def test_archives_cannot_write_outside_their_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(gb.platform, "system", lambda: "Linux")  # the sample archive holds a Linux binary name
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as z:
        z.writestr("../escape.txt", "x")
    with pytest.raises(gb.BuildError, match="unsafe path"):
        gb._extract(bad_zip, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()
    good = tmp_path / "good.tar.gz"
    with tarfile.open(good, "w:gz") as t:
        data = b"#!/bin/sh\n"
        info = tarfile.TarInfo("build/bin/llama-quantize")
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))
    gb._extract(good, tmp_path / "ok")
    assert gb._find(tmp_path / "ok", "llama-quantize") == tmp_path / "ok/build/bin/llama-quantize"


def test_build_converts_quantizes_and_registers_with_ollama(tmp_path):
    src = model_dir(tmp_path)
    calls, created = [], []

    def runner(cmd, label, **kwargs):
        calls.append(cmd)
        if "--outfile" in cmd:
            Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"f" * 2000)  # the 16-bit intermediate
        elif cmd[0] == str(Path("/tools/llama-quantize")):
            Path(cmd[2]).write_bytes(b"q" * 500)

    seen = []
    r = gb.build(src, "Q4_K_M", out_dir=tmp_path / "out", context=8192, runner=runner,
                 quantize_tool=Path("/tools/llama-quantize"), converter=(Path("/venv/python"), Path("/src/convert.py")),
                 ollama_create=lambda tag, modelfile, run: created.append((tag, modelfile.read_text())),
                 tag_exists=lambda tag: False, progress=lambda f, m: seen.append(f))
    out = tmp_path / "out"
    assert calls[0] == [str(Path("/venv/python")), str(Path("/src/convert.py")), str(src), "--outfile",
                        str(out / "qwen3-0.6b-q4_k_m-f16.gguf"), "--outtype", "f16"]
    assert calls[1] == [str(Path("/tools/llama-quantize")), str(out / "qwen3-0.6b-q4_k_m-f16.gguf"),
                        str(out / "qwen3-0.6b-q4_k_m.gguf"), "Q4_K_M"]
    assert not (out / "qwen3-0.6b-q4_k_m-f16.gguf").exists()  # intermediate removed
    assert r["gguf"] == str(out / "qwen3-0.6b-q4_k_m.gguf") and r["bytes"] == 500
    assert r["ollama"] == "qwen3-0.6b:q4_k_m"
    assert created == [("qwen3-0.6b:q4_k_m", "FROM ./qwen3-0.6b-q4_k_m.gguf\nPARAMETER num_ctx 8192\n")]
    assert seen == sorted(seen) and seen[-1] == 1.0


def test_build_without_ollama_and_bad_choices(tmp_path):
    src = model_dir(tmp_path)

    def runner(cmd, label, **kwargs):
        target = cmd[cmd.index("--outfile") + 1] if "--outfile" in cmd else cmd[2]
        Path(target).write_bytes(b"x")

    r = gb.build(src, "Q8_0", out_dir=tmp_path / "o", register=False, runner=runner,
                 quantize_tool=Path("q"), converter=(Path("p"), Path("c")))
    assert r["ollama"] is None and r["modelfile"] is None and Path(r["gguf"]).name == "qwen3-0.6b-q8_0.gguf"
    with pytest.raises(gb.BuildError, match="Unknown quantization"):
        gb.build(src, "Q1", runner=runner)


def test_every_quantization_the_benchmark_measures_can_be_built(tmp_path):
    """The bench report recommends from these; build-gguf must be able to make each one (none needs an imatrix)."""
    assert set(gb.QUANTS) >= {"IQ4_XS", "Q4_K_S", "Q5_K_S", "Q4_0", "Q3_K_S"}
    src = model_dir(tmp_path)
    calls = []

    def runner(cmd, label, **kwargs):
        calls.append(cmd)
        target = cmd[cmd.index("--outfile") + 1] if "--outfile" in cmd else cmd[2]
        Path(target).write_bytes(b"x")

    r = gb.build(src, "IQ4_XS", out_dir=tmp_path / "o", register=False, runner=runner,
                 quantize_tool=Path("q"), converter=(Path("p"), Path("c")))
    assert calls[1][-1] == "IQ4_XS" and Path(r["gguf"]).name == "qwen3-0.6b-iq4_xs.gguf"
