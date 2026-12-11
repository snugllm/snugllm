"""Ollama library search/tags parsing and pull progress, offline."""
import pytest

from snugllm.io import ollama_library as lib
from snugllm.io.ollama import OllamaError

SEARCH = """<html><body><a href="/search">Search</a><ul>
<li><a href="/library/qwen3"><div><h2><span>qwen3</span></h2>
<p>Qwen3 is the latest generation of large language models in Qwen series.</p>
<div><span>tools</span><span>thinking</span><span>0.6b</span><span>30b</span><span>235b</span></div>
<p><span>46.3M</span> <span>Pulls</span> <span>58</span> <span>Tags</span> <span>1y</span></p></div></a></li>
<li><a href="/library/gemma3"><span>gemma3</span><p>The most capable model that runs on a single GPU.</p>
<span>vision</span><span>4b</span><span>12.1M</span><span>Pulls</span></a></li>
</ul><script>var x = '<a href="/library/fake">fake model with a long description</a>'</script></body></html>"""

TAGS = """<a href="/library/qwen3:8b">qwen3:8b latest 500a1f067a9f • 5.2GB • 40K context window • Text input • 1 year ago</a>
<a href="/library/qwen3:8b">qwen3:8b</a><span>5.2GB</span>
<a href="/library/qwen3:30b-a3b-nvfp4">qwen3:30b-a3b-nvfp4 abc • 19GB • 256K context window • Text input</a>
<a href="/library/qwen3:480b-cloud">qwen3:480b-cloud • 256K context window • Text input</a>
<a href="/library/other:1b">other</a>"""


def test_parse_search_reads_links_only():
    rows = lib.search("qwen", fetch=lambda path: SEARCH)
    assert [r["name"] for r in rows] == ["qwen3", "gemma3"]
    q = rows[0]
    assert q["capabilities"] == ["tools", "thinking"] and q["sizes"] == ["0.6b", "30b", "235b"]
    assert q["pulls"] == "46.3M" and q["tags"] == 58 and q["updated"] == "1y"
    assert q["description"].startswith("Qwen3 is the latest")
    assert rows[1]["capabilities"] == ["vision"] and rows[1]["pulls"] == "12.1M"


def test_parse_tags_merges_rows_and_flags_cloud_and_mlx():
    rows = {t["tag"]: t for t in lib.tags("qwen3", fetch=lambda path: TAGS)}
    assert rows["qwen3:8b"]["id"] == "500a1f067a9f" and rows["qwen3:480b-cloud"]["id"] is None
    assert set(rows) == {"qwen3:8b", "qwen3:30b-a3b-nvfp4", "qwen3:480b-cloud"}
    assert rows["qwen3:8b"]["size"] == "5.2GB" and rows["qwen3:8b"]["context"] == "40K"
    assert rows["qwen3:8b"]["input"] == "Text" and not rows["qwen3:8b"]["mlx_hint"]
    assert rows["qwen3:30b-a3b-nvfp4"]["mlx_hint"] and rows["qwen3:480b-cloud"]["cloud"]


def test_tags_reject_bad_names_and_empty_pages():
    with pytest.raises(lib.LibraryError):
        lib.tags("../etc", fetch=lambda path: TAGS)
    with pytest.raises(lib.LibraryError, match="No tags"):
        lib.tags("qwen3", fetch=lambda path: "<html></html>")
    with pytest.raises(lib.LibraryError):
        lib.search(" ", fetch=lambda path: SEARCH)


def test_pull_reports_byte_progress_and_returns_tag():
    events = [{"status": "pulling manifest"},
              {"status": "pulling a", "digest": "a", "total": 100, "completed": 50},
              {"status": "pulling b", "digest": "b", "total": 100, "completed": 100},
              {"status": "pulling a", "digest": "a", "total": 100, "completed": 100},
              {"status": "success"}]
    seen = []
    result = lib.pull("qwen3", lambda f, m: seen.append(f), stream=lambda tag: iter(events))
    assert result == {"path": "qwen3:latest", "tag": "qwen3:latest", "bytes": 200}
    assert seen[0] == 0.0 and seen[-1] == 1.0 and 0.74 < seen[3] < 0.76


def test_pull_errors_are_clear():
    with pytest.raises(OllamaError, match="not found"):
        lib.pull("qwen3:8b", stream=lambda tag: iter([{"error": "model not found"}]))
    with pytest.raises(OllamaError, match="stopped"):
        lib.pull("qwen3:8b", stream=lambda tag: iter([{"status": "pulling manifest"}]))
    with pytest.raises(lib.LibraryError, match="Cloud"):
        lib.pull("qwen3:480b-cloud", stream=lambda tag: iter([]))
    with pytest.raises(lib.LibraryError):
        lib.pull("bad tag!", stream=lambda tag: iter([]))
