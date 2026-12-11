"""Fingerprints for provenance (NN-11/NN-12).

* structural fingerprint: sha256 over config + every tensor's name/dtype/shape/size.
  Cheap (headers only) and stable; identifies a model in the experiment DB.
* content hash: streaming sha256 of every file. Used in manifests.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..execution.runner_util import job_checkpoint
from .checkpoint import Checkpoint

CHUNK = 16 * 1024 * 1024


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def structural_fingerprint(ckpt: Checkpoint) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(ckpt.config, sort_keys=True).encode())
    for name in sorted(ckpt.tensors):
        t = ckpt.tensors[name]
        h.update(f"{name}|{t.dtype}|{t.shape}|{t.nbytes}\n".encode())
    return h.hexdigest()[:16]


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            job_checkpoint()
            h.update(chunk)
    return h.hexdigest()


def _checkpoint_files(path: str | Path):
    return (p for p in sorted(Path(path).iterdir())
            if p.is_file() and not p.name.startswith(".") and p.name != "manifest.json")


def hash_directory(path: str | Path) -> dict[str, str]:
    return {p.name: file_sha256(p) for p in _checkpoint_files(path)}


def directory_signature(path: str | Path) -> dict:
    signature = {}
    for p in _checkpoint_files(path):
        st = p.stat()
        signature[p.name] = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return signature
