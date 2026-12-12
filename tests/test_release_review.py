"""Regressions for the pre-release review: dashboard origin checks, Ollama safety and honest fit estimates."""
import json

import pytest

from snugllm import fit
from snugllm.execution import gguf_build as gb
from snugllm.server.app import request_allowed, serve

JSON = "application/json"


def test_dashboard_rejects_other_websites():
    local = {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765", "Content-Type": JSON}
    assert request_allowed(local) and request_allowed(local, write=True)
    assert request_allowed({"Host": "localhost:9000", "Content-Type": JSON}, write=True)  # tunnel, no browser
    assert not request_allowed({"Host": "attacker.example:8765"})  # DNS rebinding
    assert not request_allowed({})
    assert not request_allowed({**local, "Origin": "https://evil.example"}, write=True)
    assert not request_allowed({**local, "Content-Type": "text/plain"}, write=True)


def test_dashboard_only_binds_to_this_computer():
    with pytest.raises(ValueError, match="no authentication"):
        serve("0.0.0.0")


def source(tmp_path):
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (d / "model.safetensors").write_bytes(b"x")
    return d


@pytest.mark.parametrize("context", ["4096\nSYSTEM hi", 0, True, 10**9])
def test_build_refuses_modelfile_injection(tmp_path, context):
    with pytest.raises(gb.BuildError, match="Context length"):
        gb.build(source(tmp_path), context=context, out_dir=tmp_path / "o", tag_exists=lambda tag: False)


def test_build_never_replaces_an_ollama_model(tmp_path):
    with pytest.raises(gb.BuildError, match="already has"):
        gb.build(source(tmp_path), out_dir=tmp_path / "o", tag_exists=lambda tag: True)


def test_build_refuses_models_that_bring_code(tmp_path):
    d = source(tmp_path)
    (d / "tokenizer_config.json").write_text(json.dumps({"auto_map": {"AutoTokenizer": ["a/b--t.T", None]}}),
                                             encoding="utf-8")
    with pytest.raises(gb.BuildError, match="Python code"):
        gb.check_source(d)
    (d / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (d / "tokenization_x.PY").write_text("", encoding="utf-8")
    with pytest.raises(gb.BuildError, match="Python code"):
        gb.check_source(d)


def pc():
    return fit.machine(ram_gb=16, vram_gb=8, os_name="windows")


def test_longer_context_costs_memory_when_the_layout_is_unknown():
    options = [{"label": "m:8b", "weights_bytes": 5 * fit.GIB, "max_context": 40960}]
    short, long = fit.assess(options, None, pc(), 4096), fit.assess(options, None, pc(), 131072)
    assert long["context"] == 40960  # clamped to what the model supports
    assert long["rows"][0]["total_bytes"] > short["rows"][0]["total_bytes"] + 4 * fit.GIB
    assert short["rows"][0]["tier"] == "fast" and long["rows"][0]["tier"] != "fast"
    assert fit.parse_context("40K") == 40960 and fit.parse_context(None) is None


def test_small_models_are_not_assumed_to_have_a_tiny_context_cache():
    assert fit.total_bytes(523_000_000, None, 40960) > 4.5 * fit.GIB


def test_full_precision_is_not_recommended_over_a_quantization():
    options = [{"label": "Q8_0", "weights_bytes": fit.GIB}, {"label": "F16", "weights_bytes": 2 * fit.GIB}]
    assert fit.assess(options, None, pc())["recommended"] == "Q8_0"
    assert fit.assess(options[1:], None, pc())["recommended"] == "F16"


def test_vram_on_a_mac_host_needs_an_explicit_os(monkeypatch):
    monkeypatch.setattr(fit.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(fit.platform, "machine", lambda: "arm64")
    with pytest.raises(fit.FitError, match="--os windows"):
        fit.machine(ram_gb=16, vram_gb=8)


@pytest.mark.parametrize("value", ["D:\\models\\x", "D:/models/x", "\\\\server\\share", "./m"])
def test_windows_and_unix_paths_are_not_mistaken_for_ollama_tags(value):
    from snugllm.io.checkpoint import looks_like_path
    assert looks_like_path(value)
    assert not looks_like_path("qwen3:8b") and not looks_like_path("hf.co/org/name:Q4_K_M")


def test_a_missing_windows_path_is_an_error_not_an_ollama_tag():
    from snugllm import api
    assert api.readiness("D:\\no\\such\\model")["status"] == "error"


def test_serve_opens_the_browser_only_when_asked(monkeypatch):
    import contextlib
    import webbrowser
    from snugllm.server import app

    class Stub(contextlib.nullcontext):
        def serve_forever(self):
            raise KeyboardInterrupt

    opened = []
    monkeypatch.setattr(app, "make_server", lambda host, port: Stub(Stub()))
    monkeypatch.setattr(app, "Store", lambda: None)
    monkeypatch.setattr(app.jobs, "job_host", lambda store: contextlib.nullcontext())
    monkeypatch.setattr(webbrowser, "open", opened.append)
    app.serve("127.0.0.1", 8765)
    assert opened == []
    app.serve("127.0.0.1", 8765, open_browser=True)
    assert opened == ["http://127.0.0.1:8765"]


def test_dashboard_refuses_framing_and_directory_requests():
    import threading
    import urllib.error
    import urllib.request
    from snugllm.server import app
    try:
        srv = app.make_server("127.0.0.1", 0)
    except PermissionError:
        pytest.skip("this sandbox does not allow listening on a local port")
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/")
        assert r.headers["X-Frame-Options"] == "DENY" and "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/static/fonts")
        assert e.value.code == 404
    finally:
        srv.shutdown()
        srv.server_close()
