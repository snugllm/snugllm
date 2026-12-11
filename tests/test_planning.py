import json
import shutil

import pytest

from snugllm.adapters.base import INSPECTION, SUPPORTED, UNSUPPORTED
from snugllm.analysis.calibration import assert_disjoint
from snugllm.core import open_model
from snugllm.planning import compat
from snugllm.planning.estimator import estimate
from snugllm.planning.opportunities import discover
from snugllm.planning.optimizer import optimize
from snugllm.planning.plan import Plan
from snugllm.planning.policy import OptimizationPolicy, verdict


def _clone_with_config(src, dst, **changes):
    shutil.copytree(src, dst)
    cfg = json.loads((dst / "config.json").read_text())
    cfg.update(changes)
    (dst / "config.json").write_text(json.dumps(cfg))
    return dst


def test_moe_discovery(models):
    m = open_model(str(models["moe_q4"]))
    r = m.report
    assert r.kind == ["moe"] and r.num_experts == 8 and r.experts_per_token == 2
    assert all(l.router_tensors and len(l.expert_tensors) == 9 for l in r.moe_layers)  # 3 proj x weight/scales/biases
    assert m.adapter.capability("experts", r).status == SUPPORTED


def test_unknown_is_inspection_only(models, tmp_path):
    p = _clone_with_config(models["dense"], tmp_path / "unk", model_type="totally_new_arch")
    m = open_model(str(p))
    for op in ("layers", "mlp_neurons", "drop_mtp"):
        assert not m.adapter.capability(op, m.report).executable
    cr = compat.validate(Plan(remove_layers=[3]), m.report, m.adapter)
    assert not cr.ok


def test_deepseek_group_routing_blocks_expert_pruning(models, tmp_path):
    p = _clone_with_config(models["moe"], tmp_path / "ds", model_type="deepseek_v3", n_group=8)
    m = open_model(str(p))
    assert m.adapter.capability("experts", m.report).status == UNSUPPORTED


def test_hybrid_group_rule(models, tmp_path):
    p = _clone_with_config(models["moe"], tmp_path / "hy", model_type="qwen3_next", full_attention_interval=2)
    m = open_model(str(p))
    bad = compat.validate(Plan(remove_layers=[2]), m.report, m.adapter)
    good = compat.validate(Plan(remove_layers=[2, 3]), m.report, m.adapter)
    assert not bad.ok and any("groups of 2" in e for e in bad.errors)
    assert good.ok and good.statuses["layers"]["status"] == "experimental"


def test_protected_layers_and_joint_validation(models):
    m = open_model(str(models["dense"]))
    assert not compat.validate(Plan(remove_layers=[0]), m.report, m.adapter).ok
    cr = compat.validate(Plan(remove_layers=[3], quant_bits=4), m.report, m.adapter)
    assert cr.ok and cr.requires_joint_validation and cr.order == ["layers", "quantization"]


def test_estimate_labels_and_expert_floor(models):
    m = open_model(str(models["moe"]))
    e = estimate(m.ckpt, m.report, Plan(expert_prune_ratio=0.9), m.adapter)
    assert e.experts_kept == 4  # floor = 2 x top-k
    assert e.sizes["final_checkpoint_bytes"]["evidence"] == "theoretical"
    assert e.risk_confidence == "low" and e.risk_class in ("High", "Severe")


def test_opportunities_cover_all_categories(models):
    m = open_model(str(models["moe"]))
    cats = {o.category for o in discover(m.ckpt, m.report, m.adapter)}
    assert {"Transformer layers", "MoE", "Attention", "MLP", "Vocabulary", "Normalization", "Positional encoding",
            "Quantization", "Auxiliary", "Multimodal", "Storage"} <= cats
    attn = next(o for o in discover(m.ckpt, m.report, m.adapter) if o.id == "attention_heads")
    assert attn.status == SUPPORTED  # qwen3_moe is a validated family for KV-group pruning


def test_optimizer_recommends_within_policy(models):
    m = open_model(str(models["moe"]))
    r = optimize(m.ckpt, m.report, m.adapter, None, OptimizationPolicy(max_risk_class="Moderate"), goal="max_reduction")
    assert r["evaluated"] > 0
    for rec in r["recommendations"]:
        assert rec["estimate"]["risk_class"] in ("None", "Low", "Moderate")


def test_verdict_never_passes_without_measurement():
    assert verdict(OptimizationPolicy(), None)["verdict"] == "unknown"
    comp = {"weighted": {"ppl_delta_pct": 50, "worst_ppl_delta_pct": 50, "kl": 0.1, "top1_agreement": 0.9,
                         "probe_pass_ratio": 1.0}}
    v = verdict(OptimizationPolicy(), comp)
    assert v["verdict"] == "fail" and v["violations"]


def test_calibration_and_holdout_are_disjoint():
    assert_disjoint()
