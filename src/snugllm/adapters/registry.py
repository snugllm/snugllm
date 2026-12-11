"""model_type → adapter."""
from __future__ import annotations

from .base import Adapter
from .families import DenseAdapter, GenericAdapter, HybridAdapter, MoEAdapter
from .inkling import Inkling2Adapter
from .qwen4 import Qwen4MoEAdapter

ADAPTERS: list[type[Adapter]] = [Inkling2Adapter, Qwen4MoEAdapter, HybridAdapter, MoEAdapter, DenseAdapter]


def uses_vlm(config: dict) -> bool:
    return isinstance(get_adapter(config), (Inkling2Adapter, Qwen4MoEAdapter))


def vlm_runtime_problem(adapter: Adapter) -> str | None:
    if isinstance(adapter, (Inkling2Adapter, Qwen4MoEAdapter)) and not adapter.runtime_available():
        return (f"{adapter.name} needs a compatible mlx-vlm in SnugLLM's Python environment. "
                "Install the project's [vlm] extra before importing for pruning: "
                "uv pip install -e \".[mlx,vlm,dev]\", then restart snugllm serve.")
    return None


def get_adapter(config: dict, report=None) -> Adapter:
    model_type = str(config.get("model_type", "unknown"))
    candidates = [model_type]
    tc = config.get("text_config")
    if isinstance(tc, dict) and tc.get("model_type"):
        candidates.append(str(tc["model_type"]))
    for mt in candidates:
        for cls in ADAPTERS:
            if mt in cls.families:
                return cls(model_type, config)
    # Structure-based recognition only upgrades to "experimental" via the hybrid/moe/dense
    # adapters when the family is known; unknown families stay inspection-only.
    return GenericAdapter(model_type, config)
