"""`snugllm fit-report`: estimate vs the memory Ollama really used (fake Ollama, no network)."""
from urllib.parse import parse_qs, urlparse

import pytest

from snugllm import report

GIB = 2**30
MACHINE = {"os": "Windows", "memory_bytes": 16 * GIB, "gpu": "NVIDIA GPU", "vram_bytes": 8 * GIB}


def fake_estimate(total, kv=1):
    def estimate(tag, context):
        estimate.calls.append((tag, context))
        return {"machine": MACHINE, "rows": [{"label": tag, "weights_bytes": 5 * GIB, "total_bytes": total,
                                              "kv_bytes": kv, "tier": "fast"}]}
    estimate.calls = []
    return estimate


def fake_ollama(models):
    def request(endpoint, payload=None, timeout=2):
        request.calls.append((endpoint, payload, timeout))
        return {"models": models} if endpoint == "/api/ps" else {"done": True}
    request.calls = []
    return request


def test_compares_the_estimate_with_ollama_ps_and_builds_a_prefilled_issue_link():
    request = fake_ollama([{"name": "qwen3:8b", "size": 6 * GIB, "size_vram": 6 * GIB, "context_length": 8192}])
    estimate = fake_estimate(int(6.3 * GIB))
    r = report.build_report("qwen3:8b", request=request, estimate=estimate)
    assert estimate.calls == [("qwen3:8b", 8192)]  # the estimate uses the context Ollama actually loaded
    assert round(r["error_pct"]) == 5 and r["context"] == 8192
    assert r["fields"]["command"] == "snugllm fit qwen3:8b --context 8192"
    assert "6.00 GiB loaded, 6.00 GiB on the GPU (100%)" in r["fields"]["happened"]
    assert "estimate was 5% high" in r["fields"]["happened"]
    assert r["fields"]["computer"] == "Windows, 16 GiB RAM, NVIDIA GPU 8.00 GiB"
    query = parse_qs(urlparse(r["url"]).query)
    assert urlparse(r["url"]).netloc == "github.com" and query["template"] == ["fit_report.yml"]
    assert query["command"] == [r["fields"]["command"]] and query["happened"] == [r["fields"]["happened"]]


def test_a_bare_name_matches_the_latest_tag_and_unknown_context_is_flagged():
    request = fake_ollama([{"name": "qwen3:latest", "size": 4 * GIB, "size_vram": 0}])
    estimate = fake_estimate(int(3 * GIB), kv=None)
    r = report.build_report("qwen3", context=2048, request=request, estimate=estimate)
    assert estimate.calls == [("qwen3:latest", 2048)]
    assert r["context"] is None and "Use --load for an exact comparison" in r["fields"]["happened"]
    assert "estimate was 25% low" in r["fields"]["happened"]
    assert "rule of thumb" in r["fields"]["output"]


def test_load_asks_ollama_to_load_at_the_chosen_context_without_generating():
    request = fake_ollama([{"name": "qwen3:8b", "size": 6 * GIB, "size_vram": 6 * GIB}])
    r = report.build_report("qwen3:8b", 16384, do_load=True, request=request, estimate=fake_estimate(6 * GIB))
    endpoint, payload, timeout = request.calls[0]
    assert endpoint == "/api/generate" and timeout == report.LOAD_TIMEOUT
    assert payload == {"model": "qwen3:8b", "prompt": "", "stream": False, "keep_alive": "10m",
                       "options": {"num_ctx": 16384}}
    assert r["context"] == 16384


def test_a_model_that_is_not_loaded_is_explained():
    with pytest.raises(report.ReportError, match="not loaded in Ollama"):
        report.build_report("qwen3:8b", request=fake_ollama([]), estimate=fake_estimate(GIB))


def test_printed_report_says_nothing_is_sent():
    lines = []
    request = fake_ollama([{"name": "qwen3:8b", "size": 6 * GIB, "size_vram": 6 * GIB, "context_length": 4096}])
    report.print_report(report.build_report("qwen3:8b", request=request, estimate=fake_estimate(6 * GIB)), lines.append)
    text = "\n".join(lines)
    assert "nothing is sent until you press Submit" in text and "https://github.com/snugllm/snugllm/issues/new?" in text


def test_every_cli_command_name_is_unique():
    """Python 3.12+ refuses duplicate subcommands, which breaks every command; `report` was already taken."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    out = subprocess.run([sys.executable, "-m", "snugllm.cli", "--help"], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert "fit-report" in out.stdout
