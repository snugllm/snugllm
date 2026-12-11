"""Scalar damage metric shared by diagnosis and ranking."""
from __future__ import annotations


def damage(comparison: dict | None) -> float:
    w = (comparison or {}).get("weighted") or {}
    return round(max(w.get("ppl_delta_pct") or 0.0, 0.0) + 100 * (w.get("kl") or 0.0), 4)
