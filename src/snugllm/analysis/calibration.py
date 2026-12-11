"""Calibration profiles with documented manifests (FR-07, §5)."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..config import data_dir
from ..evaluation.probes import load_probe
from ..planning.policy import WORKLOADS

CATEGORIES = ("general", "code", "math", "reasoning", "multilingual", "long_context")
MIN_TOKENS_PER_CATEGORY = 200
MIN_CHARS_PER_CATEGORY = 1500
BUDGET_CHARS = 30000


@dataclass
class Profile:
    name: str
    version: str
    source: str
    workload: str
    weights: dict[str, float]
    samples: dict[str, int]
    characters: dict[str, int]
    tokens: dict[str, int] = field(default_factory=dict)
    languages: list[str] = field(default_factory=list)
    modalities: list[str] = field(default_factory=lambda: ["text"])
    context_lengths: dict = field(default_factory=dict)
    sampling: str = "stratified by category, weighted by workload, seed 0"
    content_hash: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _split(text: str) -> list[str]:
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in text.splitlines() if p.strip()]
    return parts


def load_texts(workload: str = "general", extra_files: list[str] | None = None) -> tuple[list[tuple[str, str]], Profile]:
    """Return [(category, text)] sampled for the workload and its manifest."""
    weights = dict(WORKLOADS.get(workload, WORKLOADS["general"]))
    cal = data_dir() / "calibration"
    by_cat: dict[str, list[str]] = {}
    for cat in CATEGORIES:
        p = cal / f"{cat}.txt"
        if p.exists():
            by_cat[cat] = _split(p.read_text(encoding="utf-8"))
    source = f"built-in ({cal})"
    for f in extra_files or []:
        by_cat.setdefault("user", []).extend(_split(Path(f).expanduser().read_text(encoding="utf-8")))
        weights["user"] = max(weights.values()) if weights else 1.0
        source += f" + user file {f}"
    rng = random.Random(0)
    total_w = sum(weights.get(c, 0) for c in by_cat) or 1
    picked: list[tuple[str, str]] = []
    for cat, segs in by_cat.items():
        w = weights.get(cat, 0)
        if not w or not segs:
            continue
        target = max(MIN_CHARS_PER_CATEGORY, BUDGET_CHARS * w / total_w)
        pool = segs[:]
        rng.shuffle(pool)
        chars, i = 0, 0
        while chars < target and i < len(pool):  # stratified: every category reaches a minimum coverage
            picked.append((cat, pool[i]))
            chars += len(pool[i])
            i += 1
    h = hashlib.sha256("\n".join(t for _, t in picked).encode()).hexdigest()[:16]
    samples, chars = {}, {}
    for c, t in picked:
        samples[c] = samples.get(c, 0) + 1
        chars[c] = chars.get(c, 0) + len(t)
    langs = ["en"] + (["es", "fr", "de", "it", "pt", "ja", "zh", "hi"] if "multilingual" in samples else [])
    prof = Profile(name=f"builtin-{workload}", version="1", source=source, workload=workload, weights=weights,
                   samples=samples, characters=chars, languages=langs,
                   context_lengths={"segment_chars_max": max((len(t) for _, t in picked), default=0)},
                   content_hash=h)
    return picked, prof


def check_coverage(profile: Profile, report) -> list[str]:
    """Warnings about calibration bias (R-13, R-15)."""
    w = []
    if "multimodal" in report.kind and profile.modalities == ["text"]:
        w.append("Model has vision/audio components but calibration is text-only: experts used by other "
                 "modalities may be ranked as unimportant (R-13).")
    for cat, n in profile.tokens.items():
        if n < MIN_TOKENS_PER_CATEGORY:
            w.append(f"Category '{cat}' has only {n} calibration tokens (<{MIN_TOKENS_PER_CATEGORY}).")
    return w


def holdout(category: str, directory: Path | None = None) -> tuple[list[str], list[dict]]:
    p = (directory if directory is not None else data_dir() / "holdout") / f"{category}.jsonl"
    texts, probes = [], []
    seen = set()
    if p.exists():
        for number, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                if not isinstance(d, dict):
                    raise ValueError("expected an object")
                if set(d) == {"text"} and isinstance(d["text"], str) and d["text"].strip():
                    sample = (d["text"].strip(), None)
                    if sample not in seen:
                        texts.append(sample[0])
                elif "prompt" in d:
                    probe = load_probe(d, p.parent)
                    sample = probe["prompt"], probe.get("image_sha256")
                    if sample not in seen:
                        probes.append(probe)
                else:
                    raise ValueError("expected a nonempty text or a prompt with expected answers")
                seen.add(sample)
            except (OSError, ValueError) as e:
                raise ValueError(f"{p}:{number}: {e}") from e
    return texts, probes


def assert_disjoint(categories: dict | None = None) -> None:
    """Calibration and holdout must never overlap (NN-05, R-14)."""
    cal = set()
    for p in (data_dir() / "calibration").glob("*.txt"):
        cal.update(hashlib.sha256(s.encode()).hexdigest() for s in _split(p.read_text(encoding="utf-8")))
    if categories is None:
        categories = {}
        for cat in CATEGORIES:
            texts, probes = holdout(cat)
            categories[cat] = {"texts": texts, "probes": probes}
    for cat, payload in categories.items():
        for s in payload["texts"] + [p["prompt"] for p in payload["probes"]]:
            if hashlib.sha256(s.strip().encode()).hexdigest() in cal:
                raise ValueError(f"Holdout sample in '{cat}' also appears in calibration data.")
