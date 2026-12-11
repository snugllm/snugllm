import importlib.util
import os

import pytest

HAS_MLX = importlib.util.find_spec("mlx") is not None and importlib.util.find_spec("mlx_lm") is not None
needs_mlx = pytest.mark.skipif(not HAS_MLX, reason="mlx / mlx-lm not installed")


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("SNUGLLM_HOME", str(tmp_path / "home"))


@pytest.fixture(autouse=True)
def _fixed_machine(monkeypatch):
    """Results must not depend on the memory or disk of the computer running the tests (CI runners are small)."""
    import importlib
    from snugllm.discovery import hardware

    gib = 2**30

    def detect(work_dir=".", reserve_gb=None):
        reserve = max(6 * gib, int(48 * gib * 0.2)) if reserve_gb is None else int(reserve_gb * gib)
        return hardware.Hardware("Test Mac", None, 48 * gib, 500 * gib, 273, "macOS test", reserve)

    monkeypatch.setattr(hardware, "detect", detect)
    for name in ("snugllm.core", "snugllm.doctor"):
        module = importlib.import_module(name)
        if hasattr(module, "detect"):
            monkeypatch.setattr(module, "detect", detect)


@pytest.fixture(scope="session")
def models(tmp_path_factory):
    if not HAS_MLX:
        pytest.skip("mlx not installed")
    from snugllm.demo import build
    d = tmp_path_factory.mktemp("models")
    return {
        "moe": build(d / "moe", "moe"),
        "moe_q4": build(d / "moe_q4", "moe", quant_bits=4),
        "dense": build(d / "dense", "dense"),
        "dense_q4": build(d / "dense_q4", "dense", quant_bits=4),
    }


@pytest.fixture(scope="session")
def runtime_ok():
    if not HAS_MLX:
        return False
    from snugllm.demo import has_tokenizer
    return has_tokenizer() and not os.environ.get("SNUGLLM_SKIP_RUNTIME")
