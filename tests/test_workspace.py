from pathlib import Path

from snugllm.config import home_path


def test_workspace_default_and_override(monkeypatch, tmp_path):
    monkeypatch.delenv("SNUGLLM_HOME", raising=False)
    assert home_path().name == ".snugllm"
    assert home_path().parent == Path.home()
    monkeypatch.setenv("SNUGLLM_HOME", str(tmp_path / "custom"))
    assert home_path() == tmp_path / "custom"
