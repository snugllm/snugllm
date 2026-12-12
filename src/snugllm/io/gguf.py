"""Read-only GGUF inspection. Parses only the header (metadata + tensor table), never the tensor data."""
from __future__ import annotations

import re
import struct
from collections import Counter
from pathlib import Path

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
    12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
    29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
}
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9
_MAX_STRING = 1 << 24
_KEEP_ARRAY = 64
SHARD = re.compile(r"-(\d{5})-of-(\d{5})(?=\.gguf$)", re.IGNORECASE)


class GGUFError(ValueError):
    pass


def _read(f, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise GGUFError("Truncated GGUF header.")
    return data


def _string(f) -> str:
    (n,) = struct.unpack("<Q", _read(f, 8))
    if n > _MAX_STRING:
        raise GGUFError("Implausible string length in GGUF header.")
    return _read(f, n).decode("utf-8", "replace")


def _value(f, kind: int, keep: bool = True):
    if kind in _SCALARS:
        fmt = _SCALARS[kind]
        return struct.unpack(fmt, _read(f, struct.calcsize(fmt)))[0]
    if kind == _STRING:
        return _string(f)
    if kind == _ARRAY:
        (inner,) = struct.unpack("<I", _read(f, 4))
        (count,) = struct.unpack("<Q", _read(f, 8))
        if inner in _SCALARS:
            width = struct.calcsize(_SCALARS[inner])
            if count > _KEEP_ARRAY:
                f.seek(count * width, 1)
                return None
            return [_value(f, inner) for _ in range(count)]
        if inner == _STRING:
            if count > _KEEP_ARRAY:  # tokenizer vocabularies: skip, they are large and irrelevant here
                for _ in range(count):
                    (n,) = struct.unpack("<Q", _read(f, 8))
                    f.seek(n, 1)
                return None
            return [_string(f) for _ in range(count)]
        raise GGUFError(f"Unsupported GGUF array element type {inner}.")
    raise GGUFError(f"Unsupported GGUF value type {kind}.")


def read_header(path: str | Path) -> dict:
    """Return {version, metadata, tensors: [(name, dims, type_name)], offsets, data_start} for one GGUF file.

    `offsets` are each tensor's position after `data_start`, in the order of `tensors`."""
    with open(path, "rb") as f:
        if _read(f, 4) != b"GGUF":
            raise GGUFError(f"{path} is not a GGUF file.")
        (version,) = struct.unpack("<I", _read(f, 4))
        if version < 2:
            raise GGUFError(f"GGUF version {version} is not supported.")
        n_tensors, n_kv = struct.unpack("<QQ", _read(f, 16))
        if n_tensors > 10_000_000 or n_kv > 1_000_000:
            raise GGUFError("Implausible GGUF header counts.")
        metadata = {}
        for _ in range(n_kv):
            key = _string(f)
            (kind,) = struct.unpack("<I", _read(f, 4))
            metadata[key] = _value(f, kind)
        tensors, offsets = [], []
        for _ in range(n_tensors):
            name = _string(f)
            (n_dims,) = struct.unpack("<I", _read(f, 4))
            if n_dims > 8:
                raise GGUFError("Implausible tensor rank in GGUF header.")
            dims = struct.unpack(f"<{n_dims}Q", _read(f, 8 * n_dims))
            (ggml_type,) = struct.unpack("<I", _read(f, 4))
            offsets.append(struct.unpack("<Q", _read(f, 8))[0])
            tensors.append((name, dims, GGML_TYPES.get(ggml_type, f"type{ggml_type}")))
        align = metadata.get("general.alignment") or 32
        data_start = (f.tell() + align - 1) // align * align
    return {"version": version, "metadata": metadata, "tensors": tensors, "offsets": offsets, "data_start": data_start}


def resolve(path: str | Path) -> list[Path] | None:
    """Files of a GGUF model: a .gguf file (with sibling shards) or a folder holding only GGUF weights."""
    p = Path(str(path)).expanduser()
    if p.is_file() and p.suffix.lower() == ".gguf":
        m = SHARD.search(p.name)
        if not m:
            return [p]
        pattern = SHARD.sub(lambda s: f"-*-of-{s.group(2)}", p.name)
        return sorted(p.parent.glob(pattern)) or [p]
    if p.is_dir() and not any(p.glob("*.safetensors")):
        files = sorted(x for x in p.glob("*.gguf") if x.is_file())
        if files:
            first = files[0]
            return resolve(first)
    return None


def _gib(n: int) -> str:
    return f"{n / 2**30:.2f} GiB"


def inspect(path: str | Path) -> dict | None:
    """Summary of a GGUF model for the dashboard, or None if `path` is not a GGUF model."""
    files = resolve(path)
    if not files:
        return None
    header = read_header(files[0])
    meta = header["metadata"]
    arch = str(meta.get("general.architecture") or "unknown")

    def get(suffix):
        return meta.get(f"{arch}.{suffix}")

    kinds = Counter()
    params = 0
    for _name, dims, kind in header["tensors"]:
        n = 1
        for d in dims:
            n *= d
        params += n
        kinds[kind] += n
    dominant = kinds.most_common(1)[0][0] if kinds else None
    quant = ", ".join(f"{k} {'<1' if 0 < v / params < 0.005 else format(100 * v / params, '.0f')}%"
                      for k, v in kinds.most_common(3)) if params else None
    size = sum(x.stat().st_size for x in files)
    fields = [
        ["Architecture", arch], ["Format", f"GGUF v{header['version']}" + (f" · {len(files)} shards" if len(files) > 1 else "")],
        ["Parameters", f"{params / 1e9:.3f} B" + (" (first shard)" if len(files) > 1 else "")],
        ["Quantization", quant], ["File size", _gib(size)], ["Layers", get("block_count")],
        ["Context length", get("context_length")], ["Embedding length", get("embedding_length")],
        ["Experts", f"{get('expert_count')} (top-{get('expert_used_count')})" if get("expert_count") else None],
        ["Attention heads", f"{get('attention.head_count')} / {get('attention.head_count_kv')} kv"
         if get("attention.head_count") else None],
        ["License", meta.get("general.license")],
    ]
    return {
        "name": str(meta.get("general.name") or files[0].stem), "path": str(files[0]), "architecture": arch,
        "dominant_type": dominant, "size_bytes": size, "tensor_count": len(header["tensors"]),
        "fields": [[k, str(v)] for k, v in fields if v not in (None, "", "None")],
        "reported_by": "the GGUF file header",
    }
