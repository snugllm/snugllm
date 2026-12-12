import json
import struct

import numpy as np
import pytest

from snugllm.io import gguf, pack


def _zstd_or_skip():
    try:
        return pack._zstd()
    except pack.PackError:
        pytest.skip("needs zstd: pip install 'snugllm[pack]'")


@pytest.fixture(autouse=True)
def zstd():
    return _zstd_or_skip()


def weights(n=200_000):
    return np.random.default_rng(0).normal(0, 0.02, n).astype(np.float32)


def safetensors_file(path, tensors):
    header, blobs, at = {}, [], 0
    for name, (dtype, data, items) in tensors.items():
        header[name] = {"dtype": dtype, "shape": [items], "data_offsets": [at, at + len(data)]}
        blobs.append(data)
        at += len(data)
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))
    return path


def gguf_file(path, tensors):
    """tensors: (name, ggml type id, items, bytes), written with 32-byte alignment like llama.cpp."""
    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + text("general.architecture") + struct.pack("<I", 8) + text("llama")
    at, body = 0, b""
    for name, kind, items, data in tensors:
        head += text(name) + struct.pack("<IQIQ", 1, items, kind, at)
        data += b"\0" * (-len(data) % 32)
        body += data
        at += len(data)
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head + body)
    return path


def model(tmp_path, kind):
    w = weights()
    special = np.array([0.0, -0.0, np.nan, np.inf, -np.inf], dtype=np.float32).tobytes()
    if kind == "safetensors":
        return safetensors_file(tmp_path / "m.safetensors", {
            "a": ("F32", w.tobytes(), w.size), "b": ("BF16", w.view(np.uint16)[1::2].tobytes(), w.size),
            "c": ("F32", special, 5), "d": ("I64", np.arange(9, dtype=np.int64).tobytes(), 9)})
    return gguf_file(tmp_path / "m.gguf", [
        ("a", 0, w.size, w.tobytes()), ("b", 1, 1001, w.astype(np.float16)[:1001].tobytes()),
        ("c", 0, 5, special), ("d", 24, 77, bytes(range(77)))])


@pytest.mark.parametrize("kind", ["safetensors", "gguf"])
def test_round_trip_is_byte_exact_and_smaller_than_plain_zstd(tmp_path, zstd, kind):
    source = model(tmp_path, kind)
    original = source.read_bytes()
    result = pack.pack(source)
    assert source.read_bytes() == original
    assert result["packed"] < result["size"] == len(original)
    assert result["packed"] < len(zstd.compress(original, 3))  # grouping the float bytes must pay off
    restored = pack.unpack(result["archive"], tmp_path / "back.bin")
    assert (tmp_path / "back.bin").read_bytes() == original and restored["size"] == len(original)


def test_gguf_tensor_offsets_point_at_the_data(tmp_path):
    source = model(tmp_path, "gguf")
    header = gguf.read_header(source)
    data = source.read_bytes()
    at = header["data_start"] + header["offsets"][3]
    assert data[at:at + 77] == bytes(range(77))


def test_many_chunks_and_incompressible_data(tmp_path, monkeypatch):
    monkeypatch.setattr(pack, "CHUNK", 4096)
    noise = np.random.default_rng(1).bytes(40_003)
    source = safetensors_file(tmp_path / "n.safetensors", {"x": ("U8", noise, len(noise))})
    result = pack.pack(source)
    assert result["packed"] < len(source.read_bytes()) + 11 * 12 + 60  # raw fallback: only record overhead
    pack.unpack(result["archive"], tmp_path / "n.out")
    assert (tmp_path / "n.out").read_bytes() == source.read_bytes()


def test_damaged_or_hostile_archives_leave_nothing_behind(tmp_path):
    archive = tmp_path / "m.safetensors.snug"
    pack.pack(model(tmp_path, "safetensors"))
    good = archive.read_bytes()
    flipped = bytearray(good)
    flipped[-10] ^= 1  # the stored SHA-256
    huge = pack.MAGIC + struct.pack("<BBII", 1, 1, 2**31, 10) + b"0" * 10
    for bad in (good[:-5], good + b"x", bytes(flipped), huge, b"not an archive", good[:200]):
        (tmp_path / "bad.snug").write_bytes(bad)
        with pytest.raises(pack.PackError):
            pack.unpack(tmp_path / "bad.snug", tmp_path / "out.bin")
        assert not (tmp_path / "out.bin").exists() and not list(tmp_path.glob("*.part"))


def test_refuses_to_overwrite_and_unknown_input(tmp_path):
    source = model(tmp_path, "gguf")
    archive = pack.pack(source)["archive"]
    with pytest.raises(pack.PackError, match="already exists"):
        pack.pack(source)
    with pytest.raises(pack.PackError, match="already exists"):
        pack.unpack(archive)  # the original is still there
    other = tmp_path / "notes.txt"
    other.write_text("x")
    with pytest.raises(pack.PackError, match="only .gguf and .safetensors"):
        pack.pack(other)
    assert not (tmp_path / "notes.txt.snug").exists() and not list(tmp_path.glob("*.part"))


def test_failed_verification_keeps_no_archive(tmp_path, monkeypatch):
    source = model(tmp_path, "safetensors")
    real = pack._records
    monkeypatch.setattr(pack, "_records", lambda f: (b"\0" * len(d) for d in real(f)))
    with pytest.raises(pack.PackError, match="Verification failed"):
        pack.pack(source)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.safetensors"]


def test_cli_pack_and_unpack(tmp_path, capsys):
    from snugllm.cli import main
    source = model(tmp_path, "gguf")
    main(["pack", str(source)])
    main(["unpack", str(source) + ".snug", "-o", str(tmp_path / "copy.gguf")])
    said = capsys.readouterr().out
    assert "Packed and verified" in said and "Restored and verified" in said
    assert (tmp_path / "copy.gguf").read_bytes() == source.read_bytes()


@pytest.mark.parametrize("kind", ["safetensors", "gguf"])
def test_measure_agrees_with_a_real_archive_and_writes_nothing(tmp_path, kind):
    source = model(tmp_path, kind)
    measured = pack.measure(source)
    assert sorted(tmp_path.iterdir()) == [source]
    real = pack.pack(source)
    assert (measured["size"], measured["packed"]) == (real["size"], real["packed"])
