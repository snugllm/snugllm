"""Hugging Face search/download and GGUF inspection, fully offline (fake Hub API, synthetic GGUF)."""
import struct
from datetime import datetime
from types import SimpleNamespace as NS

import pytest

from snugllm import hub, jobs
from snugllm.experiments.store import Store
from snugllm.io import gguf

GiB = 2**30


def _s(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path, *, experts=None):
    kv = [("general.architecture", 8, _s("qwen3moe" if experts else "llama")), ("general.name", 8, _s("Tiny")),
          ("llama.block_count" if not experts else "qwen3moe.block_count", 4, struct.pack("<I", 2)),
          ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 3) + _s("a") + _s("b") + _s("c"))]
    if experts:
        kv.append(("qwen3moe.expert_count", 4, struct.pack("<I", experts)))
    body = b"".join(_s(k) + struct.pack("<I", t) + v for k, t, v in kv)
    tensors = [("token_embd.weight", (4, 8), 12), ("blk.0.ffn_down.weight", (8, 8), 0)]
    table = b"".join(_s(n) + struct.pack("<I", len(d)) + struct.pack(f"<{len(d)}Q", *d) + struct.pack("<IQ", t, 0)
                     for n, d, t in tensors)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + body + table + b"\0" * 64)
    return path


def test_gguf_header_summary(tmp_path):
    f = write_gguf(tmp_path / "tiny-Q4_K_M.gguf", experts=8)
    s = gguf.inspect(f)
    fields = dict(s["fields"])
    assert s["name"] == "Tiny" and fields["Architecture"] == "qwen3moe"
    assert fields["Layers"] == "2" and fields["Experts"].startswith("8")
    assert fields["Parameters"] == "0.000 B" and "Q4_K" in fields["Quantization"]


def test_gguf_rejects_other_files(tmp_path):
    bad = tmp_path / "x.gguf"
    bad.write_bytes(b"NOPE" + b"\0" * 32)
    with pytest.raises(gguf.GGUFError):
        gguf.inspect(bad)
    empty = tmp_path / "empty"
    empty.mkdir()
    assert gguf.inspect(empty) is None  # folder without GGUF


def test_gguf_folder_with_safetensors_is_not_gguf(tmp_path):
    write_gguf(tmp_path / "a.gguf")
    (tmp_path / "m.safetensors").write_bytes(b"")
    assert gguf.resolve(tmp_path) is None


def test_shards_group_into_one_choice():
    groups = hub.gguf_groups([("m-Q8_0-00001-of-00002.gguf", 5), ("m-Q8_0-00002-of-00002.gguf", 5),
                              ("m-Q4_K_M.gguf", 3), ("README.md", 1)])
    assert [(g["name"], g["bytes"], len(g["files"])) for g in groups] == [("m-Q4_K_M", 3, 1), ("m-Q8_0", 10, 2)]


class FakeApi:
    def __init__(self, siblings, tags=("safetensors",), library=None):
        self.siblings, self.tags, self.library = siblings, list(tags), library

    def list_models(self, **kw):
        self.kw = kw
        self.calls = getattr(self, "calls", []) + [kw.get("filter")]
        rows = [NS(id="o/m-mlx", downloads=10, likes=2, tags=["mlx"], library_name="mlx", gated=False,
                   safetensors={"total": 8_000_000_000, "parameters": {"BF16": 8_000_000_000}}, gguf=None, last_modified=datetime(2026, 1, 2),
                   pipeline_tag="text-generation"),
                NS(id="o/m-GGUF", downloads=5, likes=1, tags=["gguf"], library_name=None, gated="auto",
                   safetensors=None, gguf={"total": 7_000_000_000}, last_modified=None, pipeline_tag=None),
                NS(id="o/m-tts", downloads=50, likes=1, tags=["safetensors"], library_name=None, gated=False,
                   safetensors={"total": 900_000_000}, gguf=None, last_modified=None, pipeline_tag="text-to-speech"),
                NS(id="o/m-st", downloads=7, likes=0, tags=["safetensors"], library_name=None, gated=False,
                   safetensors={"total": 3}, gguf=None, last_modified=None, pipeline_tag="text-generation")]
        wanted = kw.get("filter")
        return [r for r in rows if wanted is None or wanted in r.tags]

    def model_info(self, repo, files_metadata=False):
        return NS(siblings=[NS(rfilename=n, size=s) for n, s in self.siblings], tags=self.tags,
                  library_name=self.library, gated=False)


def test_search_gguf_filters_by_format():
    api = FakeApi([])
    rows = hub.search("m", "gguf", api=api)
    assert api.kw["filter"] == "gguf" and api.kw["sort"] == "downloads"
    assert [(r["repo"], r["format"], r["params"], r["gated"]) for r in rows] == [
        ("o/m-GGUF", "gguf", 7_000_000_000, True)]


def test_default_search_is_prunable_text_models_only():
    api = FakeApi([])
    rows = hub.search("m", api=api)
    assert sorted(api.calls) == ["mlx", "safetensors"]
    assert [r["repo"] for r in rows] == ["o/m-mlx", "o/m-st"]  # no GGUF, no text-to-speech, ordered by downloads
    assert rows[0]["params"] == 8_000_000_000 and rows[1]["params"] is None  # a 3-parameter glitch is dropped
    assert rows[0]["size_bytes"] == 16_000_000_000 and rows[1]["size_bytes"] is None
    assert "o/m-tts" in [r["repo"] for r in hub.search("m", api=FakeApi([]), all_tasks=True)]


def test_search_any_does_not_filter():
    api = FakeApi([])
    assert {r["repo"] for r in hub.search("m", "any", api=api)} == {"o/m-mlx", "o/m-GGUF", "o/m-st"}
    assert "filter" not in api.kw


def test_search_validates_input():
    with pytest.raises(hub.HubError):
        hub.search("  ", api=FakeApi([]))
    with pytest.raises(hub.HubError):
        hub.search("x", "onnx", api=FakeApi([]))


@pytest.mark.parametrize("repo", ["../etc/passwd", "noslash", "a/b/c", "a/..", ""])
def test_repo_id_is_validated(repo):
    with pytest.raises(hub.HubError):
        hub.preview(repo, api=FakeApi([]))


def test_preview_safetensors_and_gguf():
    st = hub.preview("o/m", api=FakeApi([("model-00001.safetensors", 4 * GiB), ("config.json", 10), ("x.py", 99)]),
                     free_bytes=100 * GiB)
    assert st["format"] == "safetensors" and st["bytes"] == 4 * GiB + 10 and st["fits"]
    gg = hub.preview("o/m-GGUF", api=FakeApi([("a-Q4.gguf", 4 * GiB), ("a-Q8.gguf", 8 * GiB)], tags=["gguf"]),
                     free_bytes=7 * GiB)
    assert [(c["name"], c["fits"]) for c in gg["choices"]] == [("a-Q4", True), ("a-Q8", False)]
    with pytest.raises(hub.HubError, match="no safetensors or GGUF"):
        hub.preview("o/m", api=FakeApi([("pytorch_model.bin", 1)]))


def test_download_checks_disk_and_requires_a_gguf_choice(tmp_path):
    api = FakeApi([("a-Q4.gguf", 4 * GiB)], tags=["gguf"])
    with pytest.raises(hub.HubError, match="Choose a GGUF"):
        hub.download("o/m-GGUF", None, api=api, free_bytes=100 * GiB)
    with pytest.raises(hub.HubError, match="Not enough disk"):
        hub.download("o/m-GGUF", "a-Q4", api=api, free_bytes=GiB)


def test_download_returns_gguf_file_and_snapshot_folder(tmp_path):
    seen = []

    def fake(repo, allow_patterns, tracker):
        seen.append(allow_patterns)
        tracker.add(2 * GiB)
        (tmp_path / "a-Q4.gguf").write_bytes(b"x")
        (tmp_path / "model.safetensors").write_bytes(b"x")
        return str(tmp_path)

    progress = []
    r = hub.download("o/m-GGUF", "a-Q4", lambda f, m: progress.append(f),
                     api=FakeApi([("a-Q4.gguf", 2 * GiB)], tags=["gguf"]), downloader=fake, free_bytes=100 * GiB)
    assert r["path"] == str(tmp_path / "a-Q4.gguf") and r["format"] == "gguf" and seen == [["a-Q4.gguf"]]
    assert progress[0] == 0.0 and progress[-1] == 1.0 and max(progress[1:-1]) < 1.0
    r = hub.download("o/m", None, api=FakeApi([("model.safetensors", 2 * GiB)]), downloader=fake,
                     free_bytes=100 * GiB)
    assert r["path"] == str(tmp_path) and "*.py" not in seen[-1]


def test_download_job_needs_approval():
    store = Store()
    with pytest.raises(PermissionError):
        jobs.submit(store, "download_hf", {"repo": "o/m"})
    assert jobs.submit(store, "download_hf", {"repo": "o/m", "approved": True})


def test_weights_only_snapshot_is_found_without_the_hub(tmp_path):
    from snugllm.io.checkpoint import cached_weights_snapshot
    root = tmp_path / "models--o--m"
    snap = root / "snapshots" / "abc"
    snap.mkdir(parents=True)
    assert cached_weights_snapshot("o/m", tmp_path) is None
    (snap / "config.json").write_text("{}")
    assert cached_weights_snapshot("o/m", tmp_path) is None  # no weights yet
    (snap / "model.safetensors").write_bytes(b"")
    (root / "refs").mkdir()
    (root / "refs" / "main").write_text("abc")
    assert cached_weights_snapshot("o/m", tmp_path) == snap


def test_weights_size_from_dtype_counts():
    assert hub.weights_size({"parameters": {"BF16": 10, "F32": 2}}) == (28, False)
    assert hub.weights_size({"parameters": {"U32": 100, "BF16": 10}}) == (420, True)  # MLX 4-bit packing
    assert hub.weights_size({"parameters": {"F4_UNKNOWN": 10}}) == (None, False)  # never guess a width
    assert hub.weights_size(None) == (None, False)


def test_sizes_sum_weights_skip_gguf_and_cache():
    hub._SIZE_CACHE.clear()
    api = FakeApi([("model.safetensors", 100), ("config.json", 5), ("x.py", 50)])
    assert hub.sizes(["o/a", "o/a", "../bad"], api=api) == {"o/a": 105}
    api.siblings = [("m-Q4.gguf", 7)]
    assert hub.sizes(["o/a", "o/g"], api=api) == {"o/a": 105, "o/g": None}  # o/a served from the cache


def test_non_text_models_filtered_by_tag_too():
    class Api(FakeApi):
        def list_models(self, **kw):
            return [NS(id="o/tts", downloads=9, likes=0, tags=["safetensors", "text-to-speech"], library_name=None,
                       gated=False, safetensors={"total": 2_000_000_000}, gguf=None, last_modified=None,
                       pipeline_tag=None)]
    assert hub.search("q", api=Api([])) == []


def test_readiness_explains_gguf_and_suggests_the_safetensors_original(tmp_path):
    from snugllm import api
    f = write_gguf(tmp_path / "Qwen3-0.6B-Q8_0.gguf")
    r = api.readiness(str(f), "Qwen/Qwen3-0.6B-GGUF · Qwen3-0.6B-Q8_0.gguf")
    assert r["status"] == "inspect" and "GGUF" in r["reason"] and r["next"] == "find"
    assert r["query"] == "Qwen3-0.6B"
    assert api._search_hint("qwen3:8b") == "qwen3 8b"
    assert api._search_hint("hf.co/bartowski/Qwen3-GGUF:Q4_K_M") == "Qwen3"
    assert api.readiness(str(tmp_path / "missing"))["status"] == "error"
    embed = api.readiness("nomic-embed-text:latest")  # no "find a prunable version" for an embedding model
    assert embed["status"] == "inspect" and embed["next"] is None


def test_progress_never_exceeds_the_total():
    seen = []
    tracker = hub._Progress(100, lambda f, m: seen.append((f, m)))
    tracker.add(80)
    tracker.add(80)  # a library reporting the same bytes twice must not push past the total
    tracker.set(50)  # and progress never moves backwards
    assert [round(f, 2) for f, _ in seen] == [0.8, 0.99, 0.99]
    assert seen[-1][1] == "downloading 0.00 of 0.00 GiB"


def test_blob_bytes_counts_partial_files(tmp_path, monkeypatch):
    blobs = tmp_path / "models--o--m" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "a").write_bytes(b"x" * 10)
    (blobs / "b.incomplete").write_bytes(b"x" * 5)
    monkeypatch.setattr(hub, "cache_dir", lambda: tmp_path)
    assert hub._blob_bytes("o/m") == 15
    assert hub._blob_bytes("o/missing") == 0
