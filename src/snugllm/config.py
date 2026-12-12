"""Workspace locations and defaults."""
from __future__ import annotations

import os
from importlib import resources
from pathlib import Path


def home_path() -> Path:
    return Path(os.environ.get("SNUGLLM_HOME", "~/.snugllm")).expanduser()


def home() -> Path:
    p = home_path()
    p.mkdir(parents=True, exist_ok=True)
    return p


def experiments_dir() -> Path:
    p = home() / "experiments"
    p.mkdir(parents=True, exist_ok=True)
    return p


def reports_dir() -> Path:
    p = home() / "reports"
    p.mkdir(parents=True, exist_ok=True)
    return p


def db_path() -> Path:
    return home() / "experiments.db"


def data_dir() -> Path:
    """Built-in calibration/holdout data (repo checkout or installed wheel)."""
    repo = Path(__file__).resolve().parents[2] / "data"
    if repo.exists() and (repo.parent / "pyproject.toml").exists():  # a checkout, not a stray folder near site-packages
        return repo
    return Path(str(resources.files("snugllm") / "_data"))
