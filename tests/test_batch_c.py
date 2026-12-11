"""Batch C: SSD layer streaming, LoRA healing, energy measurement."""
import pytest

from snugllm.core import open_model
from snugllm.planning.plan import Plan

from .conftest import needs_mlx


@needs_mlx
def test_streamed_calibration_matches_resident(models, runtime_ok):
    if not runtime_ok:
        pytest.skip("needs the cached test tokenizer (mlx-community/Qwen3-0.6B-4bit)")
    import numpy as np

    from snugllm.analysis.importance import calibrate
    m = open_model(str(models["moe"]))
    a = calibrate(m, "general", max_tokens=2048, pack=True)  # resident, same packed rows
    b = calibrate(m, "general", max_tokens=2048, stream=True)
    la = np.array([a.layer_scores[i] for i in sorted(a.layer_scores)])
    lb = np.array([b.layer_scores[i] for i in sorted(b.layer_scores)])
    np.testing.assert_allclose(la, lb, rtol=0.05, atol=1e-3)
    assert abs(a.baseline_calibration_ppl - b.baseline_calibration_ppl) / a.baseline_calibration_ppl < 0.02
    assert set(b.expert_scores) == set(a.expert_scores)
    assert any("SSD layer streaming" in w for w in b.warnings)


@needs_mlx
def test_streamed_forward_equals_resident(models, runtime_ok):
    if not runtime_ok:
        pytest.skip("needs the cached test tokenizer (mlx-community/Qwen3-0.6B-4bit)")
    import mlx.core as mx
    import numpy as np
    from mlx_lm.utils import load_model

    from snugllm.analysis.streaming import load_streamed
    path = models["dense_q4"]
    ref, _ = load_model(path)
    st, _, streamer = load_streamed(path)
    x = mx.array([[1, 2, 3, 4, 5, 6]])
    np.testing.assert_allclose(np.array(st(x).astype(mx.float32)), np.array(ref(x).astype(mx.float32)),
                               atol=1e-2, rtol=1e-2)
    assert streamer.reads >= len(st.layers)


@needs_mlx
def test_healing_runs_and_reloads(models, tmp_path, runtime_ok):
    if not runtime_ok:
        pytest.skip("healing needs a tokenizer")
    from snugllm.execution.surgery import execute
    m = open_model(str(models["dense"]))
    man = execute(m, Plan(remove_layers=[3], heal_steps=5), tmp_path / "out", runtime_check=True)
    assert man["verification"]["ok"]
    assert man["healing"]["steps"] == 5 and man["healing"]["data"].startswith("calibration")
    assert man["operations_order"] == ["layers", "healing"]


def test_powermetrics_parse():
    from snugllm.evaluation.energy import parse
    text = ("*** Sampled system activity ***\nCPU Power: 1200 mW\nGPU Power: 8000 mW\n"
            "Combined Power (CPU + GPU + ANE): 9300 mW\n" * 3)
    p = parse(text)
    assert p["samples"] == 3 and p["avg_combined_mw"] == 9300 and p["avg_gpu_mw"] == 8000
