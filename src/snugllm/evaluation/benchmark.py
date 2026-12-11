"""Measured speed/memory benchmarks (FR-13, NN-06, §8)."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..execution.runner_util import run_worker
from .probes import MAX_CONTEXT_TOKENS

STANDARD_PROMPT = ("Explain, step by step, how a hash map handles collisions, and compare chaining with open "
                   "addressing. ") * 8
DEFAULT_CONTEXTS = (128, 512, 2048)
PRIMARY_CONTEXT = 512
DEFAULT_REPETITIONS = 3
BENCHMARK_VERSION = 2


def benchmark(path: str | Path, max_tokens: int = 128, timeout: float | None = 1800, *,
              context_tokens: Sequence[int] = DEFAULT_CONTEXTS, repetitions: int = DEFAULT_REPETITIONS,
              primary_context_tokens: int = PRIMARY_CONTEXT) -> dict:
    """Compare repeated greedy runs at each requested prompt length."""
    if not context_tokens or len(context_tokens) > 8 or any(
        type(n) is not int or not 1 <= n <= MAX_CONTEXT_TOKENS for n in context_tokens
    ):
        raise ValueError(f"Benchmark needs 1 to 8 prompt lengths in 1..{MAX_CONTEXT_TOKENS}.")
    if type(repetitions) is not int or not 1 <= repetitions <= 10:
        raise ValueError("Benchmark repetitions must be an integer in 1..10.")
    if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
        raise ValueError("Benchmark generation length must be an integer in 1..4096.")
    if type(primary_context_tokens) is not int or not 1 <= primary_context_tokens <= MAX_CONTEXT_TOKENS:
        raise ValueError(f"Primary benchmark prompt length must be in 1..{MAX_CONTEXT_TOKENS}.")
    contexts = sorted(set(context_tokens))
    method = {
        "version": BENCHMARK_VERSION, "prompt_chars": len(STANDARD_PROMPT), "max_tokens": max_tokens,
        "sampling": "greedy", "target_prompt_tokens": contexts, "repetitions": repetitions,
        "primary_context_tokens": primary_context_tokens,
    }
    from .fingerprint import needs_streaming
    if needs_streaming(path):
        return {"ok": True, "skipped": "checkpoint exceeds the memory budget; only streamed evaluation is possible, "
                                       "so interactive speed cannot be measured", "evidence": "unknown",
                "generation_tps": None, "peak_memory_bytes": None, "contexts": [], "method": method}
    res = run_worker(
        "benchmark", {"path": str(path), "prompt": STANDARD_PROMPT, "max_tokens": max_tokens,
                      "context_tokens": contexts, "repetitions": repetitions,
                      "primary_context_tokens": primary_context_tokens},
        timeout=timeout,
    )
    res["evidence"] = "unknown" if res.get("skipped") else "measured"
    res["method"] = method
    return res
