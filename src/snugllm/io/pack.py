"""Lossless archives of model weight files (.gguf, .safetensors).

The archive rebuilds the original file byte for byte; nothing is converted. The file header is only used to
find float tensors, whose bytes are grouped by position (all sign/exponent bytes together) before zstd, which
is where weights have redundancy. A chunk that does not shrink is stored as it is.

Layout: MAGIC, then records of <codec, item size, raw length, stored length> + payload, then an end record
followed by the original size and SHA-256. A packed file must be unpacked before any engine can load it, so it
saves disk and download size, not memory.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import struct
import tempfile
import time
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from . import gguf, safetensors_io

MAGIC = b"SNUGPK01"
SUFFIX = ".snug"
CHUNK = 4 * 1024 * 1024  # a multiple of every item size
_RECORD = struct.Struct("<BBII")
_TRAILER = struct.Struct("<Q32s")
_RAW, _ZSTD, _END = 0, 1, 255
_FLOATS = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
Progress = Callable[[float, str], None]


class PackError(ValueError):
    pass


def _zstd():
    try:
        from compression import zstd  # Python 3.14+
    except ImportError:
        try:
            from backports import zstd
        except ImportError as e:
            raise PackError("pack and unpack need zstd on this Python version: pip install 'snugllm[pack]'") from e
    return zstd


def _float_spans(path: Path, size: int) -> list[tuple[int, int, int]]:
    """(start, end, item size) of every float tensor, in file order."""
    kind = path.suffix.lower()
    if kind == ".safetensors":
        _meta, tensors = safetensors_io.read_header(path)
        spans = [(t.start, t.end, _FLOATS[t.dtype]) for t in tensors.values() if t.dtype in _FLOATS]
    elif kind == ".gguf":
        header = gguf.read_header(path)
        spans = []
        for (_name, dims, kind_name), offset in zip(header["tensors"], header["offsets"]):
            if width := _FLOATS.get(kind_name):
                n = width
                for d in dims:
                    n *= d
                start = header["data_start"] + offset
                spans.append((start, start + n, width))
    else:
        raise PackError(f"{path.name}: only .gguf and .safetensors files can be packed.")
    spans.sort()
    last = 0
    for start, end, _width in spans:
        if start < last or end > size:
            raise PackError(f"{path.name}: tensor data overlaps or runs past the end of the file.")
        last = end
    return spans


def _segments(path: Path, size: int) -> Iterator[tuple[int, int]]:
    """(length, item size) pieces that cover the whole file in order."""
    at = 0
    for start, end, width in [*_float_spans(path, size), (size, size, 1)]:
        for length, item in ((start - at, 1), (end - start, width)):
            while length > 0:
                step = min(length, CHUNK)
                yield step, item
                length -= step
        at = end


def _shuffle(data: bytes, width: int, undo: bool = False) -> bytes:
    """Group the i-th byte of every item together (`undo` reverses it). A trailing partial item stays put."""
    n = len(data) - len(data) % width
    if width == 1 or not n:
        return data
    body = np.frombuffer(data, dtype=np.uint8, count=n)
    body = body.reshape((width, -1) if undo else (-1, width))
    return body.T.tobytes() + data[n:]


def _encode(zstd, data: bytes, width: int) -> tuple[int, bytes]:
    """(codec, payload) for one chunk: compressed, or stored as it is when that is not smaller."""
    shaped = _shuffle(data, width)
    packed = zstd.compress(shaped, 3)
    return (_ZSTD, packed) if len(packed) < len(data) else (_RAW, shaped)


def _decode(zstd, codec: int, width: int, raw_len: int, payload: bytes) -> bytes:
    if codec == _ZSTD:
        decoder = zstd.ZstdDecompressor()
        try:
            payload = decoder.decompress(payload, max_length=raw_len)
        except zstd.ZstdError as e:
            raise PackError("The archive is damaged (bad compressed data).") from e
        if not decoder.eof or decoder.unused_data:
            raise PackError("The archive is damaged (bad compressed data).")
    if len(payload) != raw_len:
        raise PackError("The archive is damaged (wrong chunk length).")
    return _shuffle(payload, width, undo=True)


def _write_new(out: Path, like: Path, write: Callable) -> None:
    """Create `out` through a temporary file, so a failed or interrupted run leaves nothing under that name."""
    if out.exists():
        raise PackError(f"{out} already exists; it is not overwritten.")
    handle, name = tempfile.mkstemp(dir=out.parent, prefix=out.name + ".", suffix=".part")
    os.close(handle)
    tmp = Path(name)
    try:
        write(tmp)
        shutil.copymode(like, tmp)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def _records(archive) -> Iterator[bytes]:
    """The original bytes of an open archive, chunk by chunk, checked against its trailer at the end."""
    zstd = _zstd()
    if archive.read(len(MAGIC)) != MAGIC:
        raise PackError("This is not a SnugLLM archive (.snug).")

    def exactly(n: int) -> bytes:
        data = archive.read(n)
        if len(data) != n:
            raise PackError("The archive is cut short.")
        return data

    digest, total = hashlib.sha256(), 0
    while True:
        codec, width, raw_len, stored_len = _RECORD.unpack(exactly(_RECORD.size))
        if codec == _END:
            break
        # Limits come before any allocation: an archive is untrusted input.
        if codec not in (_RAW, _ZSTD) or width not in (1, 2, 4, 8) or not 0 < raw_len <= CHUNK or stored_len > CHUNK:
            raise PackError("The archive is damaged (bad record).")
        data = _decode(zstd, codec, width, raw_len, exactly(stored_len))
        digest.update(data)
        total += len(data)
        yield data
    size, sha256 = _TRAILER.unpack(exactly(_TRAILER.size))
    if archive.read(1) or total != size or digest.digest() != sha256:
        raise PackError("The archive does not match its own checksum; it is damaged.")


def pack(source: str | Path, out: str | Path | None = None, progress: Progress | None = None) -> dict:
    """Pack one model file, then read the archive back and compare it with the source before keeping it."""
    zstd = _zstd()
    source = Path(source).expanduser()
    if not source.is_file():
        raise PackError(f"{source} is not a file.")
    out = Path(out).expanduser() if out else source.with_name(source.name + SUFFIX)
    size = source.stat().st_size
    report = progress or (lambda f, m: None)
    digest = hashlib.sha256()

    def write(tmp: Path) -> None:
        done = 0
        with open(source, "rb") as src, open(tmp, "wb") as dst:
            dst.write(MAGIC)
            for length, width in _segments(source, size):
                data = src.read(length)
                if len(data) != length:
                    raise PackError(f"{source} changed while it was being packed.")
                digest.update(data)
                codec, payload = _encode(zstd, data, width)
                dst.write(_RECORD.pack(codec, width, length, len(payload)))
                dst.write(payload)
                done += length
                report(0.6 * done / size, "packing")
            dst.write(_RECORD.pack(_END, 0, 0, 0))
            dst.write(_TRAILER.pack(done, digest.digest()))
        done = 0
        with open(tmp, "rb") as archive, open(source, "rb") as src:
            for data in _records(archive):
                if src.read(len(data)) != data:
                    raise PackError("Verification failed: the archive does not reproduce the source. Nothing was kept.")
                done += len(data)
                report(0.6 + 0.4 * done / size, "verifying")
            if src.read(1):
                raise PackError(f"{source} changed while it was being packed.")

    _write_new(out, source, write)
    return {"archive": str(out), "size": size, "packed": out.stat().st_size, "sha256": digest.hexdigest()}


def unpack(archive: str | Path, out: str | Path | None = None, progress: Progress | None = None) -> dict:
    """Restore the original file. It only appears under its name if size and SHA-256 both match."""
    archive = Path(archive).expanduser()
    if not archive.is_file():
        raise PackError(f"{archive} is not a file.")
    if out is None:
        if archive.suffix != SUFFIX:
            raise PackError(f"{archive.name} does not end in {SUFFIX}; say where to write it with -o.")
        out = archive.with_suffix("")
    out = Path(out).expanduser()
    report = progress or (lambda f, m: None)
    total = archive.stat().st_size

    def write(tmp: Path) -> None:
        with open(archive, "rb") as src, open(tmp, "wb") as dst:
            for data in _records(src):
                dst.write(data)
                report(src.tell() / total, "unpacking")

    _write_new(out, archive, write)
    return {"file": str(out), "size": out.stat().st_size}


def measure(source: str | Path) -> dict:
    """Packed size and speed of one model file, worked out in memory: nothing is written. Every chunk is
    restored and compared with the original. Times are for the codec alone, without disk reads and writes."""
    zstd = _zstd()
    source = Path(source)
    size = source.stat().st_size
    packed = len(MAGIC) + _RECORD.size + _TRAILER.size
    pack_seconds = unpack_seconds = 0.0
    with open(source, "rb") as src:
        for length, width in _segments(source, size):
            data = src.read(length)
            start = time.perf_counter()
            codec, payload = _encode(zstd, data, width)
            middle = time.perf_counter()
            if _decode(zstd, codec, width, length, payload) != data:
                raise PackError(f"{source.name}: a chunk was not restored byte for byte.")
            pack_seconds += middle - start
            unpack_seconds += time.perf_counter() - middle
            packed += _RECORD.size + len(payload)
    return {"size": size, "packed": packed, "pack_seconds": pack_seconds, "unpack_seconds": unpack_seconds}
