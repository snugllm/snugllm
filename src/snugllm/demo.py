"""Tiny synthetic MLX checkpoints (dense Llama / Qwen3-MoE) for tests and demos.

They are real mlx-lm models with random weights, so every operation (including
expert pruning) can be exercised end-to-end without downloading large models.
A tokenizer is borrowed from a cached Qwen3 model when available.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

TOKENIZER_SOURCE = "mlx-community/Qwen3-0.6B-4bit"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
                   "merges.txt", "added_tokens.json")


def _tokenizer_dir() -> Path | None:
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(TOKENIZER_SOURCE, local_files_only=True))
    except Exception:
        return None


BASE_CONFIG = dict(
    hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    rms_norm_eps=1e-6, vocab_size=151936, rope_theta=10000.0, tie_word_embeddings=True, max_position_embeddings=2048,
    use_sliding_window=False, num_experts=8, num_local_experts=8, num_experts_per_tok=2, moe_intermediate_size=64,
    shared_expert_intermediate_size=64, decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True,
    query_pre_attn_scalar=16, attn_logit_softcapping=50.0, final_logit_softcapping=30.0, sliding_window=512,
    hidden_act="silu", attention_bias=False, mlp_bias=False, layer_norm_eps=1e-5,
    partial_rotary_factor=1.0, rope_scaling=None,
)
FAMILIES = ("llama", "mistral", "qwen2", "qwen3", "gemma2", "gemma3_text", "phi3", "olmo2",
            "qwen3_moe", "qwen2_moe", "mixtral", "olmoe", "phimoe")
KIND_ALIASES = {"moe": "qwen3_moe", "dense": "llama"}
FAMILY_OVERRIDES = {"gemma3_text": {"sliding_window_pattern": 2}}


def build(out: str | Path, kind: str = "moe", *, layers: int = 6, quant_bits: int | None = None, seed: int = 0,
          **overrides) -> Path:
    """Build a random-weight mlx-lm checkpoint for `kind` (a model_type, or 'moe'/'dense')."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.utils import _get_classes

    model_type = KIND_ALIASES.get(kind, kind)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    mx.random.seed(seed)
    config = dict(BASE_CONFIG, model_type=model_type, num_hidden_layers=layers, max_window_layers=layers,
                  **{**FAMILY_OVERRIDES.get(model_type, {}), **overrides})
    model_cls, args_cls = _get_classes(config)
    model = model_cls(args_cls.from_dict(config))
    model.set_dtype(mx.bfloat16)
    config["architectures"] = [model_cls.__module__.rsplit(".", 1)[-1]]
    if quant_bits:
        nn.quantize(model, group_size=32, bits=quant_bits)
        config["quantization"] = {"group_size": 32, "bits": quant_bits}
        config["quantization_config"] = dict(config["quantization"])
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(out / "model.safetensors"), weights, metadata={"format": "mlx"})
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    tok = _tokenizer_dir()
    if tok:
        for f in TOKENIZER_FILES:
            if (tok / f).exists():
                shutil.copyfile(tok / f, out / f)
    (out / "README.md").write_text("---\nlicense: mit\n---\nSynthetic random-weight model for SnugLLM tests.\n", encoding="utf-8")
    return out


def has_tokenizer() -> bool:
    return _tokenizer_dir() is not None
