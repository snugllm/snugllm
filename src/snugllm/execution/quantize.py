"""Quantization through mlx-lm in an isolated subprocess (R-11)."""
from __future__ import annotations

import shutil
from pathlib import Path

from .runner_util import run_worker

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
                   "merges.txt", "added_tokens.json", "tokenizer.model", "chat_template.jinja",
                   "generation_config.json")


def quantize(src: str | Path, dst: str | Path, bits: int, group_size: int = 64, recipe: str | None = None) -> None:
    src, dst = Path(src), Path(dst)
    run_worker("quantize", {"src": str(src), "dst": str(dst), "bits": int(bits), "group_size": int(group_size),
                            "recipe": recipe})
    restore_aux_files(src, dst)


def heal(src: str | Path, dst: str | Path, steps: int, texts: list[str], lr: float = 1e-4, rank: int = 8) -> dict:
    src, dst = Path(src), Path(dst)
    res = run_worker("heal", {"src": str(src), "dst": str(dst), "steps": int(steps), "texts": texts, "lr": lr,
                              "rank": rank})
    restore_aux_files(src, dst)
    return res


def restore_aux_files(src: Path, dst: Path) -> None:
    """mlx-lm re-serialises tokenizer files; restore byte-exact originals (NN-08)."""
    for name in TOKENIZER_FILES:
        if (src / name).exists():
            shutil.copyfile(src / name, dst / name)
    for p in src.iterdir():
        if (p.is_file() and p.suffix != ".safetensors"
                and p.name not in ("config.json", "model.safetensors.index.json", "manifest.json")
                and not (dst / p.name).exists()):
            shutil.copyfile(p, dst / p.name)
