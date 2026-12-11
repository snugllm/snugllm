"""Facade: open a model once and share checkpoint, architecture, adapter, fingerprint."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from .adapters.base import Adapter
from .adapters.families import OllamaInspectionAdapter
from .adapters.registry import get_adapter
from .discovery.architecture import ArchitectureReport, analyze
from .discovery.hardware import Hardware, detect
from .io.checkpoint import Checkpoint
from .io.integrity import file_sha256, structural_fingerprint


@dataclass
class Model:
    ckpt: Checkpoint
    report: ArchitectureReport
    adapter: Adapter

    @cached_property
    def fingerprint(self) -> str:
        if self.ckpt.ollama_tag:
            return file_sha256(self.ckpt.path)[:16]
        return structural_fingerprint(self.ckpt)

    @property
    def name(self) -> str:
        if self.ckpt.ollama_tag:
            return self.ckpt.ollama_tag
        p = self.ckpt.path
        if "snapshots" in p.parts:  # HF cache: models--org--name/snapshots/<sha>
            return p.parents[1].name.replace("models--", "").replace("--", "/")
        return p.name


def open_model(path: str) -> Model:
    ckpt = Checkpoint.load(path)
    report = analyze(ckpt)
    adapter = OllamaInspectionAdapter(report.model_type, ckpt.config) if ckpt.ollama_tag else get_adapter(ckpt.config, report)
    return Model(ckpt, report, adapter)


def hardware(work_dir: str = ".") -> Hardware:
    return detect(work_dir)
