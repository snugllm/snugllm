"""Load and check the manifest, and turn it into the list of jobs to run."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
QUANTS = {"Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0", "Q4_K_M", "Q4_K_S", "Q4_0", "Q3_K_L", "Q3_K_M", "Q3_K_S",
          "Q2_K", "IQ4_XS", "IQ4_NL"}
KV_TYPES = {"f16", "q8_0", "q4_0"}


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class Manifest:
    models: tuple[str, ...]
    base_type: str
    quants: tuple[str, ...]
    baseline: dict
    reference_quant: str
    sweep: dict
    speed: dict
    quality: dict
    keep_ggufs: str
    pack: bool = False                  # measure lossless packing of the weights
    ollama_version: str | None = None   # load the reference quantization in exactly this Ollama


def load(path: str | Path) -> Manifest:
    import yaml
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise ManifestError(f"Cannot read the manifest {path}: {e}") from e
    return validate(raw)


def validate(raw) -> Manifest:
    if not isinstance(raw, dict):
        raise ManifestError("The manifest must be a YAML mapping.")
    models = raw.get("models") or []
    if not models or len(set(models)) != len(models):
        raise ManifestError("`models` must be a non-empty list with no repeats.")
    for repo in models:
        if not isinstance(repo, str) or not REPO.fullmatch(repo):
            raise ManifestError(f"'{repo}' is not an owner/name Hugging Face repo.")
    base = raw.get("base_type", "f16")
    if base not in ("f16", "bf16"):
        raise ManifestError("`base_type` must be f16 or bf16.")
    quants = raw.get("quants") or []
    bad = [q for q in quants if q not in QUANTS]
    if not quants or bad or len(set(quants)) != len(quants):
        raise ManifestError(f"`quants` must be a list without repeats from: {', '.join(sorted(QUANTS))}. Bad: {bad}")
    ref = raw.get("reference_quant", "Q4_K_M")
    if ref not in quants:
        raise ManifestError("`reference_quant` must be one of `quants`.")
    baseline = {"ngl": 99, "flash_attn": 1, "kv": "f16", "depth": 0, **(raw.get("baseline") or {})}
    sweep = {k: list(v) for k, v in (raw.get("sweep") or {}).items()}
    if set(sweep) - {"depth", "kv", "flash_attn", "ngl"}:
        raise ManifestError("`sweep` may only contain depth, kv, flash_attn and ngl.")
    for kv in [baseline["kv"], *sweep.get("kv", [])]:
        if kv not in KV_TYPES:
            raise ManifestError(f"KV cache type '{kv}' must be one of {sorted(KV_TYPES)}.")
    speed = {"prompt_tokens": 512, "gen_tokens": 128, "repetitions": 5, "cooldown_seconds": 15, **(raw.get("speed") or {})}
    quality = {"context": 512, "chunks": 32, "max_mean_kld": 0.02, "min_same_top_token_pct": 93,
               **(raw.get("quality") or {})}
    if not str(quality.get("eval_text_url", "")).startswith("https://"):
        raise ManifestError("`quality.eval_text_url` must be an https URL.")
    for name, value in (*[(f"speed.{k}", speed[k]) for k in ("prompt_tokens", "gen_tokens", "repetitions")],
                        ("quality.context", quality["context"]), ("quality.chunks", quality["chunks"])):
        if type(value) is not int or value < 1:
            raise ManifestError(f"{name} must be a whole number above zero.")
    keep = raw.get("keep_ggufs", "all")
    if keep not in ("all", "reference", "none"):
        raise ManifestError("`keep_ggufs` must be all, reference or none.")
    pack = raw.get("pack", False)
    if type(pack) is not bool:
        raise ManifestError("`pack` must be true or false.")
    ollama = raw.get("ollama_version")
    if ollama is not None and not (isinstance(ollama, str) and re.fullmatch(r"\d+\.\d+\.\d+[\w.-]*", ollama)):
        raise ManifestError('`ollama_version` must be a version such as "0.40.21".')
    return Manifest(tuple(models), base, tuple(quants), baseline, ref, sweep, speed, quality, keep, pack, ollama)


def safe_name(repo: str) -> str:
    """Folder-safe model name; repos are unique by owner/name, so keep both."""
    return repo.replace("/", "__")


def sweep_settings(m: Manifest, max_context: int | None) -> list[tuple[str, dict]]:
    """(factor, settings) pairs: the baseline with exactly one thing changed."""
    out = []
    for factor, values in m.sweep.items():
        for value in values:
            if factor == "depth" and max_context and value + m.speed["gen_tokens"] > max_context:
                continue  # the model's context window is shorter than this depth
            out.append((factor, {**m.baseline, factor: value}))
    return out


def plan(m: Manifest) -> dict:
    """What a full run will do, with rough sizes. The estimates are rules of thumb, not measurements."""
    n = len(m.models)
    sweeps = sum(len(v) for v in m.sweep.values())
    speed_jobs = n * (len(m.quants) + 1 + sweeps)       # +1 for the 16-bit model
    quality_jobs = n * (len(m.quants) + 1)
    return {"models": n, "quants": len(m.quants), "conversions": n, "quantizations": n * len(m.quants),
            "speed_jobs": speed_jobs, "quality_jobs": quality_jobs, "sweep_jobs": n * sweeps,
            "pack_jobs": 3 * n if m.pack else 0, "ollama_loads": n if m.ollama_version else 0,
            "total_measurements": speed_jobs + quality_jobs + n * len(m.quants)}
