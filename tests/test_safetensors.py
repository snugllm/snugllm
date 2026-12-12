import json
import struct

import numpy as np
import pytest

from snugllm.io.safetensors_io import (MalformedCheckpoint, OutTensor, dequantize_affine, read_header,
                                             to_float32, write_safetensors)


def _write(path, arrays: dict[str, np.ndarray]):
    header, off, blobs = {}, 0, []
    for k, a in arrays.items():
        b = a.tobytes()
        header[k] = {"dtype": {"float32": "F32", "uint32": "U32"}[str(a.dtype)], "shape": list(a.shape),
                     "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def test_select_rows_and_blocks_roundtrip(tmp_path):
    a = np.arange(6 * 8, dtype=np.float32).reshape(6, 8)
    _write(tmp_path / "a.safetensors", {"w": a})
    _, t = read_header(tmp_path / "a.safetensors")
    rows = OutTensor.select_rows(t["w"], [0, 2, 5], "rows")
    cols = OutTensor.select_last_dim_blocks(t["w"], [1, 3], 2, "cols")
    write_safetensors(tmp_path / "b.safetensors", [rows, cols])
    _, o = read_header(tmp_path / "b.safetensors")
    np.testing.assert_array_equal(to_float32(o["rows"]), a[[0, 2, 5]])
    np.testing.assert_array_equal(to_float32(o["cols"]), a[:, [2, 3, 6, 7]])


@pytest.mark.parametrize("bad", [b"\xff" * 8, struct.pack("<Q", 10) + b"{not json}", b"abc"])
def test_malformed_header_rejected(tmp_path, bad):
    p = tmp_path / "bad.safetensors"
    p.write_bytes(bad)
    with pytest.raises(MalformedCheckpoint):
        read_header(p)


def test_out_of_bounds_offsets_rejected(tmp_path):
    h = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode()
    p = tmp_path / "oob.safetensors"
    p.write_bytes(struct.pack("<Q", len(h)) + h + b"\0" * 8)
    with pytest.raises(MalformedCheckpoint):
        read_header(p)


def test_numpy_dequantize_matches_mlx():
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)  # also skips where Metal is unavailable
    w = mx.random.normal((8, 64))
    wq, s, b = mx.quantize(w, group_size=32, bits=4)
    ref = np.array(mx.dequantize(wq, s, b, group_size=32, bits=4))
    got = dequantize_affine(np.array(wq), np.array(s), np.array(b), 4, 32)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
