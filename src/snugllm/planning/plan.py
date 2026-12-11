"""Optimization plan model."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

VALID_BITS = (2, 3, 4, 5, 6, 8)
VALID_GROUP_SIZES = (32, 64, 128)
QUANT_RECIPES = {"mixed_2_6": (2, 6), "mixed_3_4": (3, 4), "mixed_3_6": (3, 6), "mixed_4_6": (4, 6)}


@dataclass
class Plan:
    remove_layers: list[int] = field(default_factory=list)
    expert_prune_ratio: float = 0.0
    mlp_prune_ratio: float = 0.0
    attn_group_prune_ratio: float = 0.0  # fraction of GQA key/value groups removed (with their query heads)
    merge_experts: bool = False  # merge pruned experts into similar kept experts instead of deleting
    vocab_corpus: str | None = None  # text file defining which tokens to keep (vocabulary trimming)
    heal_steps: int = 0  # LoRA healing steps after structural pruning (0 = off)
    allow_text_only_multimodal: bool = False  # explicit acknowledgement of R-13 for multimodal expert pruning
    drop_mtp: bool = False
    drop_multimodal: bool = False
    quant_bits: int | None = None
    quant_group_size: int = 64
    quant_recipe: str | None = None  # mixed precision (llama.cpp Q*_K_M-style), low bits = quant_bits
    context_length: int = 8192
    name: str = "custom"

    @classmethod
    def from_dict(cls, d: dict) -> "Plan":
        keys = cls.__dataclass_fields__.keys()
        p = cls(**{k: v for k, v in (d or {}).items() if k in keys})
        p.remove_layers = sorted({int(i) for i in (p.remove_layers or [])})
        p.expert_prune_ratio = float(p.expert_prune_ratio or 0)
        p.mlp_prune_ratio = float(p.mlp_prune_ratio or 0)
        p.attn_group_prune_ratio = float(p.attn_group_prune_ratio or 0)
        p.merge_experts = bool(p.merge_experts)
        p.vocab_corpus = p.vocab_corpus or None
        p.heal_steps = int(p.heal_steps or 0)
        p.allow_text_only_multimodal = bool(p.allow_text_only_multimodal)
        p.quant_bits = int(p.quant_bits) if p.quant_bits not in (None, "", "keep", 0, "0") else None
        p.quant_group_size = int(p.quant_group_size or 64)
        p.quant_recipe = p.quant_recipe or None
        if p.quant_recipe in QUANT_RECIPES:
            p.quant_bits = QUANT_RECIPES[p.quant_recipe][0]
        p.context_length = int(p.context_length or 8192)
        p.drop_mtp = bool(p.drop_mtp)
        p.drop_multimodal = bool(p.drop_multimodal)
        return p

    def to_dict(self) -> dict:
        return asdict(self)

    def operations(self) -> list[str]:
        ops = []
        if self.drop_mtp:
            ops.append("drop_mtp")
        if self.drop_multimodal:
            ops.append("drop_multimodal")
        if self.vocab_corpus:
            ops.append("vocabulary")
        if self.remove_layers:
            ops.append("layers")
        if self.attn_group_prune_ratio:
            ops.append("attention_heads")
        if self.expert_prune_ratio:
            ops.append("experts")
        if self.mlp_prune_ratio:
            ops.append("mlp_neurons")
        if self.heal_steps:
            ops.append("healing")
        if self.quant_bits:
            ops.append("quantization")
        return ops

    def only(self, ops: list[str]) -> "Plan":
        """Sub-plan containing only the given operations (for diagnosis)."""
        return Plan(
            remove_layers=self.remove_layers if "layers" in ops else [],
            expert_prune_ratio=self.expert_prune_ratio if "experts" in ops else 0.0,
            mlp_prune_ratio=self.mlp_prune_ratio if "mlp_neurons" in ops else 0.0,
            attn_group_prune_ratio=self.attn_group_prune_ratio if "attention_heads" in ops else 0.0,
            merge_experts=self.merge_experts and "experts" in ops,
            vocab_corpus=self.vocab_corpus if "vocabulary" in ops else None,
            heal_steps=self.heal_steps if "healing" in ops else 0,
            allow_text_only_multimodal=self.allow_text_only_multimodal,
            drop_mtp=self.drop_mtp and "drop_mtp" in ops,
            drop_multimodal=self.drop_multimodal and "drop_multimodal" in ops,
            quant_bits=self.quant_bits if "quantization" in ops else None,
            quant_recipe=self.quant_recipe if "quantization" in ops else None,
            quant_group_size=self.quant_group_size, context_length=self.context_length,
            name="+".join(ops) or "baseline",
        )

    @property
    def is_noop(self) -> bool:
        return not self.operations()

    def describe(self) -> str:
        parts = []
        if self.expert_prune_ratio:
            parts.append(f"experts-{round(self.expert_prune_ratio * 100)}%")
        if self.remove_layers:
            parts.append(f"layers-{len(self.remove_layers)}")
        if self.merge_experts and self.expert_prune_ratio:
            parts[0] = parts[0].replace("experts", "merge-experts")
        if self.attn_group_prune_ratio:
            parts.append(f"kv-groups-{round(self.attn_group_prune_ratio * 100)}%")
        if self.mlp_prune_ratio:
            parts.append(f"mlp-{round(self.mlp_prune_ratio * 100)}%")
        if self.vocab_corpus:
            parts.append("vocab-trim")
        if self.heal_steps:
            parts.append(f"heal-{self.heal_steps}")
        if self.drop_mtp:
            parts.append("no-mtp")
        if self.drop_multimodal:
            parts.append("text-only")
        if self.quant_recipe:
            parts.append(f"{self.quant_recipe}g{self.quant_group_size}")
        elif self.quant_bits:
            parts.append(f"q{self.quant_bits}g{self.quant_group_size}")
        return " + ".join(parts) or "baseline"
