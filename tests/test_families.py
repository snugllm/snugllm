"""Family matrix + mathematical equivalence tests for the new operations (B7–B11)."""
import json

import numpy as np
import pytest

from snugllm.core import open_model
from snugllm.execution.surgery import execute
from snugllm.planning import compat
from snugllm.planning.plan import Plan

from .conftest import needs_mlx

FAMILIES = ("llama", "mistral", "qwen2", "qwen3", "gemma2", "gemma3_text", "phi3", "olmo2",
            "qwen3_moe", "qwen2_moe", "mixtral", "olmoe", "phimoe")


def _full_plan(m, merge):
    r, a = m.report, m.adapter
    plan = {"remove_layers": list(range(2, 2 + a.layer_group_size(r)))}
    ok = lambda op: a.capability(op, r).executable
    if ok("experts"):
        plan.update(expert_prune_ratio=0.5, merge_experts=merge)
    if ok("mlp_neurons"):
        plan["mlp_prune_ratio"] = 0.5
    if ok("attention_heads"):
        plan["attn_group_prune_ratio"] = 0.5
    return Plan.from_dict(plan)


@needs_mlx
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("quant", [None, 4])
def test_family_matrix(tmp_path, family, quant, runtime_ok):
    from snugllm.demo import build
    m = open_model(str(build(tmp_path / "src", family, quant_bits=quant, hidden_size=128, head_dim=32)))
    plan = _full_plan(m, merge=quant is None)
    man = execute(m, plan, tmp_path / "out", runtime_check=runtime_ok)
    assert man["verification"]["ok"], man["verification"]["errors"]
    if not plan.merge_experts:
        assert man["estimate"]["sizes"]["final_checkpoint_bytes"]["value"] == man["output"]["bytes"]


def _forward(path, ids):
    import mlx.core as mx
    from mlx_lm.utils import load_model
    model, _ = load_model(path)
    return np.array(model(mx.array([ids])).astype(mx.float32))


def _masked_copy(src, dst, mutate):
    """Copy a float checkpoint and zero out weights in place (reference for equivalence)."""
    import shutil

    import mlx.core as mx
    shutil.copytree(src, dst)
    w = mx.load(str(dst / "model.safetensors"))
    w = {k: np.array(v.astype(mx.float32)) for k, v in w.items()}
    mutate(w)
    mx.save_safetensors(str(dst / "model.safetensors"), {k: mx.array(v).astype(mx.bfloat16) for k, v in w.items()})
    return dst


@needs_mlx
def test_kv_group_pruning_equals_masking(tmp_path):
    """Removing a GQA group must equal zeroing its query heads' o_proj columns in the original."""
    from snugllm.demo import build
    src = build(tmp_path / "src", "llama", hidden_size=128, head_dim=32)
    m = open_model(str(src))
    man = execute(m, Plan(attn_group_prune_ratio=0.5), tmp_path / "pruned", runtime_check=False)
    kept = {int(k): v for k, v in man["selection"]["kv_groups_kept"].items()}
    hd, hq, hkv = 32, m.report.num_attention_heads, m.report.num_kv_heads
    rep = hq // hkv

    def mutate(w):
        for li, groups in kept.items():
            o = w[f"model.layers.{li}.self_attn.o_proj.weight"]
            for g in set(range(hkv)) - set(groups):
                for h in range(g * rep, (g + 1) * rep):
                    o[:, h * hd:(h + 1) * hd] = 0
    ref = _masked_copy(src, tmp_path / "masked", mutate)
    ids = [1, 2, 3, 4, 5, 6, 7, 8]
    np.testing.assert_allclose(_forward(tmp_path / "pruned", ids), _forward(ref, ids), atol=0.08, rtol=0.02)


@needs_mlx
def test_mlp_pruning_equals_masking(tmp_path):
    from snugllm.demo import build
    src = build(tmp_path / "src", "llama", hidden_size=128)
    m = open_model(str(src))
    man = execute(m, Plan(mlp_prune_ratio=0.5), tmp_path / "pruned", runtime_check=False)
    cfg = json.loads((tmp_path / "pruned" / "config.json").read_text())
    assert cfg["intermediate_size"] == m.report.intermediate_size // 2
    from snugllm.execution.surgery import select
    sel = select(m, Plan(mlp_prune_ratio=0.5))
    blk = 64

    def mutate(w):
        for li, blocks in sel.mlp_keep_blocks.items():
            d = w[f"model.layers.{li}.mlp.down_proj.weight"]
            for b in set(range(d.shape[1] // blk)) - set(blocks):
                d[:, b * blk:(b + 1) * blk] = 0
    ref = _masked_copy(src, tmp_path / "masked", mutate)
    ids = [5, 6, 7, 8, 9]
    np.testing.assert_allclose(_forward(tmp_path / "pruned", ids), _forward(ref, ids), atol=0.08, rtol=0.02)


@needs_mlx
def test_numpy_quantize_is_mlx_compatible():
    import mlx.core as mx

    from snugllm.io.safetensors_io import quantize_affine
    w = np.random.default_rng(0).normal(size=(16, 64)).astype(np.float32)
    packed, s, b = quantize_affine(w, 4, 32)
    deq = np.array(mx.dequantize(mx.array(packed), mx.array(s), mx.array(b), group_size=32, bits=4))
    assert np.abs(deq - w).max() <= (s.max() / 2 + 1e-5)


@needs_mlx
def test_vocabulary_trim_roundtrip(tmp_path, runtime_ok):
    from snugllm.demo import build, has_tokenizer
    if not has_tokenizer():
        pytest.skip("needs cached Qwen3 tokenizer")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("def add(a, b):\n    return a + b\nThe quick brown fox jumps over the lazy dog.\n" * 20)
    m = open_model(str(build(tmp_path / "src", "llama", quant_bits=4)))
    man = execute(m, Plan(vocab_corpus=str(corpus)), tmp_path / "out", runtime_check=runtime_ok)
    assert man["verification"]["ok"]
    kept = man["selection"]["vocab_kept"]
    assert 256 < kept < m.report.vocab_size
    assert json.loads((tmp_path / "out" / "config.json").read_text())["vocab_size"] == kept
    assert (tmp_path / "out" / "vocab_map.json").exists()


@needs_mlx
def test_multimodal_expert_pruning_requires_acknowledgement(tmp_path):
    from snugllm.demo import build
    import shutil
    src = build(tmp_path / "src", "qwen3_moe")
    t = src / "model.safetensors"
    import mlx.core as mx
    w = dict(mx.load(str(t)))
    w["vision_tower.patch_embed.proj.weight"] = mx.zeros((8, 8))
    mx.save_safetensors(str(t), w, metadata={"format": "mlx"})
    m = open_model(str(src))
    assert "multimodal" in m.report.kind
    assert not compat.validate(Plan(expert_prune_ratio=0.25), m.report, m.adapter).ok
    assert compat.validate(Plan(expert_prune_ratio=0.25, allow_text_only_multimodal=True), m.report, m.adapter).ok
    shutil.rmtree(src)
