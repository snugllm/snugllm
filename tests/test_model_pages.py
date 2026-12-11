import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "build_model_pages", Path(__file__).parents[1] / "scripts" / "build_model_pages.py")
pages = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pages)

TAGS = ('<a href="/library/tiny:1b">tiny:1b aaaaaaaaaaaa 1.0GB 4K context</a>'
        '<a href="/library/tiny:70b">tiny:70b bbbbbbbbbbbb 40GB 4K context</a>')


def fetch(path):
    if "/tiny/" not in path:
        raise OSError("not found")
    return TAGS


def test_builds_pages_index_and_sitemap(tmp_path):
    assert pages.build(["tiny", "missing"], tmp_path, "https://example.org/site/", fetch=fetch) == ["tiny"]
    page = (tmp_path / "tiny" / "index.html").read_text(encoding="utf-8")
    assert "tiny:70b" in page and "snugllm fit tiny" in page
    assert 'href="https://example.org/site/tiny/"' in page
    assert "tiny/</loc>" in (tmp_path / "sitemap.xml").read_text(encoding="utf-8")
    assert not (tmp_path / "missing").exists()


def test_fails_when_nothing_builds(tmp_path):
    with pytest.raises(SystemExit):
        pages.build(["missing"], tmp_path, "https://example.org", fetch=fetch)
