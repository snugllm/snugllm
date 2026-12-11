import json

import pytest

from snugllm.core import open_model
from snugllm.execution.surgery import SurgeryError, execute
from snugllm.planning.plan import Plan

from .conftest import needs_mlx


def _run(model_dir, plan, out, runtime_ok):
    m = open_model(str(model_dir))
    man = execute(m, plan, out, runtime_check=runtime_ok)
    assert man["status"] == "ok" and man["verification"]["ok"], man["verification"]
    est = man["estimate"]["sizes"]["final_checkpoint_bytes"]["value"]
    if not plan.quant_bits:
        assert est == man["output"]["bytes"], "structural size estimate must be exact"
    assert (out / "manifest.json").exists() and not (out.parent / (out.name + ".partial")).exists()
    return m, open_model(str(out)), man


@needs_mlx
@pytest.mark.parametrize("key", ["moe", "moe_q4"])
def test_prune_experts_loads(models, tmp_path, runtime_ok, key):
    _, new, man = _run(models[key], Plan(expert_prune_ratio=0.5), tmp_path / "out", runtime_ok)
    assert new.report.num_experts == 4
    assert all(new.ckpt.tensors[n].shape[0] == 4 for l in new.report.moe_layers for n in l.expert_tensors)
    assert json.loads((tmp_path / "out" / "config.json").read_text())["num_experts"] == 4
    assert man["selection"]["evidence"]["experts"] == "heuristic"


@needs_mlx
def test_remove_layers_loads(models, tmp_path, runtime_ok):
    old, new, _ = _run(models["dense_q4"], Plan(remove_layers=[2, 3]), tmp_path / "out", runtime_ok)
    assert new.report.num_layers == old.report.num_layers - 2
    assert new.ckpt.config["num_hidden_layers"] == old.report.num_layers - 2


@needs_mlx
@pytest.mark.parametrize("key", ["dense", "dense_q4"])
def test_mlp_prune_loads(models, tmp_path, runtime_ok, key):
    old, new, _ = _run(models[key], Plan(mlp_prune_ratio=0.5), tmp_path / "out", runtime_ok)
    assert new.report.intermediate_size == old.report.intermediate_size // 2


@needs_mlx
def test_quantize_after_structural(models, tmp_path, runtime_ok):
    if not runtime_ok:
        pytest.skip("needs tokenizer for mlx-lm load")
    _, new, man = _run(models["moe"], Plan(expert_prune_ratio=0.25, quant_bits=4), tmp_path / "out", runtime_ok)
    assert new.ckpt.quantization["bits"] == 4 and new.report.num_experts == 6
    assert man["operations_order"] == ["experts", "quantization"]


@needs_mlx
def test_transactional_and_source_protection(models, tmp_path):
    m = open_model(str(models["dense"]))
    with pytest.raises(SurgeryError):
        execute(m, Plan(remove_layers=[3]), models["dense"] / "inside", runtime_check=False)
    out = tmp_path / "exists"
    out.mkdir()
    with pytest.raises(SurgeryError):
        execute(m, Plan(remove_layers=[3]), out, runtime_check=False)
    with pytest.raises(SurgeryError):
        execute(m, Plan(remove_layers=[3]), tmp_path / "prod", mode="production", approved=False)
