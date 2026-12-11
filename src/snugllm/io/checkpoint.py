"""Checkpoint loading: config, tensor index, quantization metadata."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .ollama import resolve_tag
from .safetensors_io import TensorInfo, read_header

WEIGHT_SUFFIXES = (".safetensors",)


def looks_like_path(value: str) -> bool:
    """A file path (including a Windows one such as D:\\models\\x), as opposed to an Ollama tag or repo id."""
    return value.startswith(("/", "~", ".", "\\")) or "\\" in value or re.match(r"[A-Za-z]:[\\/]", value) is not None


def cached_weights_snapshot(repo: str, cache: Path | None = None) -> Path | None:
    """Newest cached snapshot of `repo` holding a config and safetensors weights, found without the Hub."""
    if cache is None:
        from huggingface_hub.constants import HF_HUB_CACHE
        cache = Path(HF_HUB_CACHE)
    root = cache / ("models--" + repo.replace("/", "--"))
    snaps = [s for s in (root / "snapshots").glob("*")
             if (s / "config.json").exists() and any(s.glob("*.safetensors"))]
    if not snaps:
        return None
    ref = root / "refs" / "main"
    if ref.exists():
        pinned = root / "snapshots" / ref.read_text(encoding="utf-8").strip()
        if pinned in snaps:
            return pinned
    return max(snaps, key=lambda s: s.stat().st_mtime)


def resolve_model_path(path_or_repo: str) -> Path:
    """Accept a local directory or a Hugging Face repo id already in the local cache."""
    p = Path(os.path.expanduser(path_or_repo))
    if p.exists():
        return p.resolve()
    if "/" in path_or_repo and not looks_like_path(path_or_repo):
        try:
            from huggingface_hub import snapshot_download
            return Path(snapshot_download(path_or_repo, local_files_only=True))
        except Exception as e:  # pragma: no cover - depends on local cache
            if found := cached_weights_snapshot(path_or_repo):
                return found  # weights-only download: the Hub check also wants README/LICENSE
            raise FileNotFoundError(
                f"'{path_or_repo}' is not a local path and is not in the Hugging Face cache "
                f"(download it first, e.g. `huggingface-cli download {path_or_repo}`): {e}"
            ) from e
    raise FileNotFoundError(f"Model path not found: {path_or_repo}")


@dataclass
class Checkpoint:
    path: Path
    config: dict
    tensors: dict[str, TensorInfo]
    weight_files: list[Path]
    other_files: list[Path] = field(default_factory=list)
    ollama_tag: str | None = None

    @classmethod
    def load(cls, path_or_repo: str | Path) -> "Checkpoint":
        tag = str(path_or_repo)
        if not Path(tag).expanduser().exists() and (ollama := resolve_tag(tag)) is not None:
            manifest, config, weight_files = ollama
            tensors = {}
            for wf in weight_files:
                _, header = read_header(wf)
                tensors.update(header)
            if not tensors:
                raise ValueError(f"Ollama tag '{tag}' contains no readable tensors.")
            return cls(manifest, config, tensors, weight_files, ollama_tag=tag)
        path = resolve_model_path(str(path_or_repo))
        cfg_path = path / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"No config.json in {path}")
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        weight_files = sorted(p for p in path.glob("*.safetensors"))
        if not weight_files:
            raise FileNotFoundError(f"No .safetensors files in {path}")
        tensors: dict[str, TensorInfo] = {}
        for wf in weight_files:
            _, t = read_header(wf)
            tensors.update(t)
        other = sorted(
            p for p in path.iterdir()
            if p.is_file() and p.suffix != ".safetensors" and p.name not in ("model.safetensors.index.json",)
            and not p.name.startswith(".")
        )
        return cls(path, config, tensors, weight_files, other)

    @property
    def custom_code_files(self) -> list[str]:
        """Python files shipped with the checkpoint. Reported, never imported (R-25)."""
        return sorted(p.name for p in self.other_files if p.suffix == ".py")

    @property
    def license(self) -> str | None:
        readme = self.path / "README.md"
        if readme.exists():
            text = readme.read_text(errors="ignore", encoding="utf-8")
            if text.startswith("---"):
                for line in text.split("---", 2)[1].splitlines():
                    if line.strip().lower().startswith("license:"):
                        return line.split(":", 1)[1].strip() or None
        return self.config.get("license")

    # ---- config helpers (handle nested text_config for multimodal wrappers) ----
    @property
    def text_config(self) -> dict:
        tc = self.config.get("text_config")
        return tc if isinstance(tc, dict) else self.config

    def cfg(self, *keys, default=None):
        for src in (self.text_config, self.config):
            for k in keys:
                if k in src and src[k] is not None:
                    return src[k]
        return default

    @property
    def quantization(self) -> dict | None:
        q = self.config.get("quantization") or self.config.get("quantization_config")
        if isinstance(q, dict) and "bits" in q:
            return q
        return None

    @property
    def total_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors.values())

    def quant_bits_for(self, weight_name: str) -> int | None:
        """Bits of a quantized weight tensor (honours per-module overrides)."""
        q = self.quantization
        if not q or not weight_name.endswith(".weight"):
            return None
        base = weight_name[: -len(".weight")]
        if base + ".scales" not in self.tensors:
            return None
        override = q.get(base)
        if isinstance(override, dict) and "bits" in override:
            return int(override["bits"])
        return int(q["bits"])

    def group_size_for(self, weight_name: str) -> int | None:
        q = self.quantization
        if not q:
            return None
        base = weight_name[: -len(".weight")]
        override = q.get(base)
        if isinstance(override, dict) and "group_size" in override:
            return int(override["group_size"])
        return int(q.get("group_size", 64))

    def logical_params(self, name: str) -> int:
        """Logical parameter count (unpacks quantized weights; scales/biases count 0)."""
        t = self.tensors[name]
        if name.endswith((".scales", ".biases")) and name.rsplit(".", 1)[0] + ".weight" in self.tensors:
            base_w = name.rsplit(".", 1)[0] + ".weight"
            if self.quant_bits_for(base_w):
                return 0
        bits = self.quant_bits_for(name)
        if bits:
            return t.numel * 32 // bits
        return t.numel
