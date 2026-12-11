"""Framework-free, streaming safetensors reader/writer.

Reads only JSON headers for inspection and copies raw byte ranges for surgery,
so checkpoints far larger than unified memory can be edited with a tiny RAM
footprint. Works for every dtype, including MLX packed-quantized uint32 tensors.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

DTYPE_SIZES = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1,
    "U64": 8, "U32": 4, "U16": 2, "U8": 1,
    "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
}

COPY_CHUNK = 64 * 1024 * 1024


@dataclass
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    file: Path
    start: int  # absolute byte offset in file
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.start

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n


MAX_HEADER_BYTES = 100 * 1024 * 1024


class MalformedCheckpoint(ValueError):
    pass


def read_header(path: str | Path) -> tuple[dict, dict[str, TensorInfo]]:
    """Parse and validate a safetensors header (untrusted input, R-21/R-25)."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise MalformedCheckpoint(f"{path.name}: truncated file")
        (hlen,) = struct.unpack("<Q", raw)
        if hlen <= 0 or hlen > MAX_HEADER_BYTES or 8 + hlen > size:
            raise MalformedCheckpoint(f"{path.name}: invalid header length {hlen}")
        try:
            header = json.loads(f.read(hlen))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise MalformedCheckpoint(f"{path.name}: header is not valid JSON") from e
    if not isinstance(header, dict):
        raise MalformedCheckpoint(f"{path.name}: header is not an object")
    base = 8 + hlen
    meta = header.pop("__metadata__", {}) or {}
    tensors = {}
    for name, h in header.items():
        try:
            s, e = (int(x) for x in h["data_offsets"])
            dtype, shape = str(h["dtype"]), tuple(int(x) for x in h["shape"])
        except (KeyError, TypeError, ValueError) as err:
            raise MalformedCheckpoint(f"{path.name}: bad entry for {name}") from err
        if dtype not in DTYPE_SIZES:
            raise MalformedCheckpoint(f"{path.name}: unknown dtype {dtype} for {name}")
        if s < 0 or e < s or base + e > size:
            raise MalformedCheckpoint(f"{path.name}: offsets out of bounds for {name}")
        numel = 1
        for d in shape:
            if d < 0:
                raise MalformedCheckpoint(f"{path.name}: negative dim for {name}")
            numel *= d
        if numel * DTYPE_SIZES[dtype] != e - s:
            raise MalformedCheckpoint(f"{path.name}: size mismatch for {name}")
        tensors[name] = TensorInfo(name, dtype, shape, path, base + s, base + e)
    return meta, tensors


def read_bytes(info: TensorInfo) -> bytes:
    with open(info.file, "rb") as f:
        f.seek(info.start)
        return f.read(info.nbytes)


def to_float32(info: TensorInfo, raw: bytes | None = None) -> np.ndarray:
    """Decode a float tensor to float32 numpy (BF16/F16/F32 supported)."""
    raw = read_bytes(info) if raw is None else raw
    if info.dtype == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        arr = u.view(np.float32)
    elif info.dtype == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif info.dtype == "F32":
        arr = np.frombuffer(raw, dtype=np.float32)
    else:
        raise TypeError(f"{info.name}: cannot decode dtype {info.dtype} as float")
    return arr.reshape(info.shape)


def dequantize_affine(wq: np.ndarray, scales: np.ndarray, biases: np.ndarray, bits: int, group_size: int) -> np.ndarray:
    """Dequantize MLX affine-quantized weights (bits in 2/4/8) to float32."""
    if bits not in (2, 4, 8):
        raise NotImplementedError(f"numpy dequantization for {bits}-bit not supported")
    per = 32 // bits
    mask = (1 << bits) - 1
    w = wq.astype(np.uint32)
    shifts = (np.arange(per, dtype=np.uint32) * bits)
    q = ((w[..., None] >> shifts) & mask).reshape(*w.shape[:-1], w.shape[-1] * per).astype(np.float32)
    g = q.reshape(*q.shape[:-1], q.shape[-1] // group_size, group_size)
    out = g * scales[..., None] + biases[..., None]
    return out.reshape(q.shape)


def encode_float(arr: np.ndarray, dtype: str) -> bytes:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if dtype == "F32":
        return a.tobytes()
    if dtype == "F16":
        return a.astype(np.float16).tobytes()
    if dtype == "BF16":
        u = a.view(np.uint32).astype(np.uint64)
        u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16  # round to nearest even
        return u.astype(np.uint16).tobytes()
    raise TypeError(f"cannot encode float as {dtype}")


def quantize_affine(w: np.ndarray, bits: int, group_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MLX-compatible affine quantization (bits 2/4/8): returns (packed uint32, scales, biases)."""
    if bits not in (2, 4, 8):
        raise NotImplementedError(f"numpy quantization for {bits}-bit not supported")
    n_bins = (1 << bits) - 1
    g = w.reshape(*w.shape[:-1], w.shape[-1] // group_size, group_size).astype(np.float32)
    wmin, wmax = g.min(-1), g.max(-1)
    scales = np.maximum((wmax - wmin) / n_bins, 1e-7)
    q = np.clip(np.round((g - wmin[..., None]) / scales[..., None]), 0, n_bins).astype(np.uint32)
    q = q.reshape(*w.shape[:-1], -1, 32 // bits)
    shifts = np.arange(32 // bits, dtype=np.uint32) * bits
    packed = (q << shifts).sum(-1, dtype=np.uint64).astype(np.uint32)
    return packed, scales, wmin


@dataclass
class OutTensor:
    """A tensor to be written: raw byte segments copied from a source tensor."""
    name: str
    dtype: str
    shape: tuple[int, ...]
    source: TensorInfo | None
    # list of (relative_start, relative_end) byte ranges within source tensor
    segments: list[tuple[int, int]] = field(default_factory=list)
    data: bytes | None = None  # computed tensors (e.g. merged experts) carry their own bytes

    @property
    def nbytes(self) -> int:
        if self.data is not None:
            return len(self.data)
        return sum(e - s for s, e in self.segments)

    @classmethod
    def from_bytes(cls, name: str, dtype: str, shape: tuple[int, ...], data: bytes) -> "OutTensor":
        n = 1
        for d in shape:
            n *= d
        if n * DTYPE_SIZES[dtype] != len(data):
            raise ValueError(f"{name}: {len(data)} bytes does not match {dtype}{list(shape)}")
        return cls(name, dtype, tuple(shape), None, [], data)

    @classmethod
    def copy(cls, src: TensorInfo, name: str | None = None) -> "OutTensor":
        return cls(name or src.name, src.dtype, src.shape, src, [(0, src.nbytes)])

    @classmethod
    def select_rows(cls, src: TensorInfo, keep: Sequence[int], name: str | None = None) -> "OutTensor":
        """Keep a subset of indices along dim 0 (contiguous row-major layout)."""
        n0 = src.shape[0]
        row = src.nbytes // n0
        segs = _runs(sorted(keep), row)
        return cls(name or src.name, src.dtype, (len(keep),) + tuple(src.shape[1:]), src, segs)

    @classmethod
    def select_last_dim_blocks(cls, src: TensorInfo, keep_blocks: Sequence[int], block_elems: int,
                               name: str | None = None) -> "OutTensor":
        """Keep blocks of `block_elems` elements along the last dim, for every leading row."""
        itemsize = src.nbytes // max(src.numel, 1)
        last = src.shape[-1]
        nrows = src.numel // last
        row_bytes = last * itemsize
        blk = block_elems * itemsize
        runs = _runs(sorted(keep_blocks), blk)
        segs = []
        for r in range(nrows):
            base = r * row_bytes
            segs.extend((base + s, base + e) for s, e in runs)
        segs = _merge(segs)
        new_last = len(keep_blocks) * block_elems
        return cls(name or src.name, src.dtype, tuple(src.shape[:-1]) + (new_last,), src, segs)


def _runs(indices: Sequence[int], unit: int) -> list[tuple[int, int]]:
    segs: list[tuple[int, int]] = []
    for i in indices:
        s, e = i * unit, (i + 1) * unit
        if segs and segs[-1][1] == s:
            segs[-1] = (segs[-1][0], e)
        else:
            segs.append((s, e))
    return segs


def _merge(segs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in segs:
        if out and out[-1][1] == s:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def write_safetensors(path: str | Path, tensors: Iterable[OutTensor], metadata: dict | None = None,
                      on_bytes: Callable[[int], None] | None = None) -> int:
    """Stream tensors to a safetensors file. Returns bytes written."""
    tensors = list(tensors)
    header: dict = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    off = 0
    for t in tensors:
        header[t.name] = {"dtype": t.dtype, "shape": list(t.shape), "data_offsets": [off, off + t.nbytes]}
        off += t.nbytes
    hbytes = json.dumps(header, separators=(",", ":")).encode()
    hbytes += b" " * ((8 - len(hbytes) % 8) % 8)
    path = Path(path)
    written = 0
    handles: dict[Path, object] = {}
    try:
        with open(path, "wb") as out:
            out.write(struct.pack("<Q", len(hbytes)))
            out.write(hbytes)
            for t in tensors:
                if t.data is not None:
                    out.write(t.data)
                    written += len(t.data)
                    if on_bytes:
                        on_bytes(len(t.data))
                    continue
                src = handles.get(t.source.file)
                if src is None:
                    src = handles[t.source.file] = open(t.source.file, "rb")
                for s, e in t.segments:
                    src.seek(t.source.start + s)
                    remaining = e - s
                    while remaining:
                        chunk = src.read(min(COPY_CHUNK, remaining))
                        out.write(chunk)
                        remaining -= len(chunk)
                        written += len(chunk)
                        if on_bytes:
                            on_bytes(len(chunk))
    finally:
        for h in handles.values():
            h.close()
    return written
