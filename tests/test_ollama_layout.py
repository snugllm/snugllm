"""Real layer layouts from the Ollama registry: GGUF header parsing and its use by `fit` (no network)."""
import json
import struct

from snugllm import fit
from snugllm.io import ollama_layout

GIB = 2**30


def s(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def kv_u32(key, value):
    return s(key) + struct.pack("<II", 4, value)


def gguf(arch="phi3", layers=32, heads=32, kv_heads=32, hidden=3072, context=131072, extra=b"", count_extra=0,
         kv_array=None):
    items = [s("general.architecture") + struct.pack("<I", 8) + s(arch)]
    items += [kv_u32(f"{arch}.block_count", layers), kv_u32(f"{arch}.attention.head_count", heads)]
    if kv_array:
        items.append(s(f"{arch}.attention.head_count_kv") + struct.pack("<IIQ", 9, 4, len(kv_array))
                     + struct.pack(f"<{len(kv_array)}I", *kv_array))
    else:
        items.append(kv_u32(f"{arch}.attention.head_count_kv", kv_heads))
    items += [kv_u32(f"{arch}.embedding_length", hidden), kv_u32(f"{arch}.context_length", context)]
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(items) + count_extra) + b"".join(items) + extra


def test_reads_the_layout_from_a_gguf_header():
    assert ollama_layout.parse_gguf_arch(gguf()) == {"layers": 32, "kv_heads": 32, "head_dim": 96, "max_context": 131072}


def test_per_layer_kv_heads_are_averaged_and_key_length_wins():
    data = gguf(arch="gemma3", layers=4, heads=8, hidden=2048, kv_array=[4, 4, 2, 2],
                extra=kv_u32("gemma3.attention.key_length", 256), count_extra=1)
    arch = ollama_layout.parse_gguf_arch(data)
    assert arch["kv_heads"] == 3 and arch["layers"] == 4
    # a tokenizer array of strings after the keys we need must not matter, even when the buffer is cut inside it
    cut = gguf(extra=s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 100000) + s("hello"), count_extra=1)
    assert ollama_layout.parse_gguf_arch(cut)["layers"] == 32


def test_junk_and_truncated_files_give_none():
    assert ollama_layout.parse_gguf_arch(b"") is None
    assert ollama_layout.parse_gguf_arch(b"GGUF") is None
    assert ollama_layout.parse_gguf_arch(b"NOPE" + b"\0" * 64) is None
    assert ollama_layout.parse_gguf_arch(gguf()[:60]) is None


def registry_get(blob):
    digest = "sha256:" + "a" * 64
    calls = []

    def get(path, headers, limit):
        calls.append((path, headers))
        if "/manifests/" in path:
            return json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": digest}]}).encode()
        assert path.endswith(digest) and headers["Range"].startswith("bytes=0-")
        return blob
    return get, calls


def test_layout_follows_the_manifest_to_the_model_blob():
    get, calls = registry_get(gguf())
    assert ollama_layout.layout("phi3", "3.8b", get=get)["layers"] == 32
    assert [c[0].split("/")[4] for c in calls] == ["manifests", "blobs"]


def test_layout_refuses_odd_names_and_survives_errors():
    get, calls = registry_get(gguf())
    assert ollama_layout.layout("../etc", "x", get=get) is None and ollama_layout.layout("phi3", "a b", get=get) is None
    assert not calls

    def broken(path, headers, limit):
        raise OSError("offline")
    assert ollama_layout.layout("phi3", "3.8b", get=broken) is None
    bad = lambda path, headers, limit: json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model",
                                                               "digest": "sha256:../../x"}]}).encode()
    assert ollama_layout.layout("phi3", "3.8b", get=bad) is None


def machine_16gb_pc():
    ram = 16 * GIB - 4 * GIB
    return {"os": "Windows", "apple_silicon": False, "memory_bytes": 16 * GIB, "gpu": None, "vram_bytes": None,
            "ram_budget_bytes": ram, "tight_budget_bytes": 16 * GIB - int(2.4 * GIB), "gpu_budget_bytes": 0}


def test_a_model_without_grouped_query_attention_is_no_longer_underestimated(monkeypatch):
    html = '<a href="/library/phi3:3.8b">phi3:3.8b aaaaaaaaaaaa 2.2GB 128K context</a>'
    monkeypatch.setattr(fit, "machine", lambda *a: machine_16gb_pc())
    guess = fit.advise("phi3", context=32768, fetch=lambda path: html)  # offline: rule of thumb
    real = fit.advise("phi3", context=32768, fetch=lambda path: html,
                      registry=lambda name, tags: {t: {"layers": 32, "kv_heads": 32, "head_dim": 96,
                                                       "max_context": 131072} for t in tags})
    assert not guess["context_known"] and real["context_known"]
    assert real["rows"][0]["kv_bytes"] > 6 * GIB  # 12 GiB at f16, 6.4 GiB with the q8_0 cache it suggests
    assert real["rows"][0]["total_bytes"] > guess["rows"][0]["total_bytes"] + GIB  # even with the smaller cache


def test_registry_trouble_falls_back_to_the_rule_of_thumb(monkeypatch):
    html = '<a href="/library/phi3:3.8b">phi3:3.8b aaaaaaaaaaaa 2.2GB 128K context</a>'
    monkeypatch.setattr(fit, "machine", lambda *a: machine_16gb_pc())

    def down(name, tags):
        raise OSError("offline")
    r = fit.advise("phi3", fetch=lambda path: html, registry=down)
    assert r["rows"] and not r["context_known"]
    partial = fit.advise("phi3", fetch=lambda path: html, registry=lambda name, tags: {t: None for t in tags})
    assert not partial["context_known"]


def test_key_length_after_the_other_keys_still_sets_the_head_size():
    # Qwen3-0.6B shape: hidden 1024 / 16 heads would give 64, but the file says 128
    data = gguf(arch="qwen3", layers=28, heads=16, kv_heads=8, hidden=1024, context=40960,
                extra=kv_u32("qwen3.attention.key_length", 128), count_extra=1)
    assert ollama_layout.parse_gguf_arch(data)["head_dim"] == 128


def test_one_http_error_does_not_lose_the_other_layouts():
    from http.client import IncompleteRead
    get, _ = registry_get(gguf())

    def flaky(path, headers, limit):
        if "/bad/" in path or path.endswith("/manifests/bad"):
            raise IncompleteRead(b"")
        return get(path, headers, limit)
    out = ollama_layout.layouts("phi3", ["ok", "bad"], get=flaky)
    assert out["ok"]["layers"] == 32 and out["bad"] is None


def test_a_hung_registry_costs_the_deadline_not_a_minute():
    import time

    def hang(path, headers, limit):
        time.sleep(3)
        return b""
    started = time.time()
    out = ollama_layout.layouts("phi3", ["a", "b"], get=hang, deadline=0.2)
    assert out == {"a": None, "b": None} and time.time() - started < 2


def test_the_lookup_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("SNUGLLM_NO_REGISTRY", "1")
    get, calls = registry_get(gguf())
    assert ollama_layout.layouts("phi3", ["3.8b"], get=get) == {} and not calls


def test_some_sizes_with_a_layout_still_get_the_compressed_cache_suggestion(monkeypatch):
    html = ('<a href="/library/phi3:3.8b">phi3:3.8b aaaaaaaaaaaa 2.2GB 128K context</a>'
            '<a href="/library/phi3:14b">phi3:14b bbbbbbbbbbbb 7.9GB 128K context</a>')
    monkeypatch.setattr(fit, "machine", lambda *a: machine_16gb_pc())
    arch = {"layers": 32, "kv_heads": 32, "head_dim": 96, "max_context": 131072}
    r = fit.advise("phi3", context=32768, fetch=lambda path: html,
                   registry=lambda name, tags: {"3.8b": arch} if "3.8b" in tags else {})
    assert r["context_partial"] and not r["context_known"]
    assert r["recommended"] == "phi3:3.8b" and r.get("kv_suggested")


def test_variants_of_one_size_with_different_bases_are_looked_up_separately(monkeypatch):
    html = ('<a href="/library/dr:8b-0528-qwen3-q4_K_M">dr:8b-0528-qwen3-q4_K_M aaaaaaaaaaaa 5GB 128K context</a>'
            '<a href="/library/dr:8b-llama-distill-q4_K_M">dr:8b-llama-distill-q4_K_M bbbbbbbbbbbb 5GB 128K context</a>'
            '<a href="/library/dr:8b-llama-distill-q8_0">dr:8b-llama-distill-q8_0 cccccccccccc 9GB 128K context</a>')
    asked = []
    fit.advise("dr", fetch=lambda path: html, registry=lambda name, tags: asked.append(tags) or {})
    assert sorted(asked[0]) == ["8b-0528-qwen3-q4_K_M", "8b-llama-distill-q4_K_M"]  # one lookup per base model


def test_nan_and_infinity_are_refused():
    import pytest
    for bad in ({"ram_gb": float("nan")}, {"ram_gb": float("inf")}, {"vram_gb": float("nan")}):
        with pytest.raises(fit.FitError):
            fit.advise("qwen3", fetch=lambda path: "", **bad)
