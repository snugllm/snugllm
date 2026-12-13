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


def test_a_home_page_takes_the_front_and_the_list_moves_to_models(tmp_path):
    home = tmp_path / "home.html"
    home.write_text("<!DOCTYPE html><title>showcase</title>", encoding="utf-8")
    out = tmp_path / "site"
    assert pages.build(["tiny"], out, "https://example.org/site", fetch=fetch, home=home) == ["tiny"]
    assert (out / "index.html").read_text(encoding="utf-8") == home.read_text(encoding="utf-8")
    listing = (out / "models" / "index.html").read_text(encoding="utf-8")
    assert 'href="../tiny/"' in listing and 'href="https://example.org/site/models/"' in listing  # canonical
    assert 'href="https://example.org/site/models/">All models' in (out / "tiny" / "index.html").read_text(encoding="utf-8")
    assert "site/models/</loc>" in (out / "sitemap.xml").read_text(encoding="utf-8")
    assert (out / "fonts").is_dir()  # the front page loads these


def test_pages_beside_the_home_page_are_published_with_it(tmp_path):
    home = tmp_path / "src" / "index.html"
    (tmp_path / "src" / "how-it-works").mkdir(parents=True)
    home.write_text("<!DOCTYPE html><title>showcase</title>", encoding="utf-8")
    (tmp_path / "src" / "how-it-works" / "index.html").write_text("<!DOCTYPE html><title>diagram</title>", encoding="utf-8")
    (tmp_path / "src" / "how-it-works" / "LICENSE-archify.txt").write_text("Apache", encoding="utf-8")
    out = tmp_path / "site"
    pages.build(["tiny"], out, "https://example.org/site", fetch=fetch, home=home)
    assert (out / "how-it-works" / "index.html").read_text(encoding="utf-8") == "<!DOCTYPE html><title>diagram</title>"
    assert (out / "how-it-works" / "LICENSE-archify.txt").is_file()
    assert "site/how-it-works/</loc>" in (out / "sitemap.xml").read_text(encoding="utf-8")
    (tmp_path / "src" / "tiny").mkdir()
    (tmp_path / "src" / "tiny" / "index.html").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="would replace"):
        pages.build(["tiny"], tmp_path / "site2", "https://example.org/site", fetch=fetch, home=home)


def chrome(text):
    """The header and footer of a page: the nav bar and the <footer> element."""
    import re
    return (re.search(r'<div class="top">.*?</nav></div>', text, re.S).group(0),
            re.search(r"<footer.*?</footer>", text, re.S).group(0))


def test_every_page_has_the_same_header_and_footer_and_its_links_lead_somewhere(tmp_path):
    import re
    marked = ("<!DOCTYPE html><title>{}</title><!--site:header-->old header<!--/site:header-->"
              "<main>{}</main><!--site:footer-->old footer<!--/site:footer-->")
    src = tmp_path / "src"
    (src / "how-it-works").mkdir(parents=True)
    (src / "index.html").write_text(marked.format("home", "front"), encoding="utf-8")
    (src / "how-it-works" / "index.html").write_text(marked.format("how", "diagram"), encoding="utf-8")
    out = tmp_path / "site"
    pages.build(["tiny"], out, "https://example.org/site", fetch=fetch, home=src / "index.html")
    built = {name: (out / name / "index.html").read_text(encoding="utf-8")
             for name in ("", "how-it-works", "models", "tiny")}
    assert "old header" not in built[""] + built["how-it-works"]
    assert "old footer" not in built[""] + built["how-it-works"]
    assert "<main>diagram</main>" in built["how-it-works"]  # only the marked parts change

    def normal(name):  # the header and footer with links written from the root and no "you are here" mark
        return [part.replace('href="../', 'href="').replace('href="./"', 'href=""').replace(" aria-current=page", "")
                for part in chrome(built[name])]
    for name in ("how-it-works", "models", "tiny"):
        assert normal(name) == normal(""), name
    for name, text in built.items():
        header, footer = chrome(text)
        for label in ("How it works", "Models", "GitHub"):
            assert f">{label}</a>" in header, (name, label)
        for label in ("Home", "How SnugLLM works", "All models", "Star on GitHub", "PyPI"):
            assert label in footer, (name, label)
        for href in re.findall(r'href="([^"]*)"', header + footer):  # every link within the site resolves
            if not href.startswith("http"):
                target = (out / name / href.split("#")[0]).resolve()
                assert (target / "index.html").is_file(), (name, href)
    assert 'href="#how-it-works">How it works' in built[""]  # a section of the front page
    assert 'href="../#how-it-works">How it works' in built["tiny"]
    assert 'href="../models/" aria-current=page' in built["models"]


def structured_data(text):
    import json
    import re
    found = re.findall(r'<script type="application/ld\+json">(.*?)</script>', text, re.S)
    return [item for block in found for item in json.loads(block)["@graph"]]


def test_every_page_tells_search_engines_and_link_previews_what_it_is(tmp_path):
    import re
    src = tmp_path / "src"
    src.mkdir()
    (src / "index.html").write_text('<!DOCTYPE html><html lang="en"><head><title>SnugLLM: the best model</title>'
                                    '<link rel="icon" href="x.svg"></head><body><h1>Front</h1></body></html>',
                                    encoding="utf-8")
    out = tmp_path / "site"
    base = "https://example.org/site"
    pages.build(["tiny"], out, base, fetch=fetch, home=src / "index.html")
    built = {name: (out / name).read_text(encoding="utf-8")
             for name in ("index.html", "models/index.html", "tiny/index.html", "404.html")}
    for name, text in built.items():
        assert text.count("<title>") == 1 and text.count('<meta name="description"') == 1, name
        assert text.count('rel="icon"') == 1, name  # the front page keeps its own and gets no second one
        assert f'<meta property="og:image" content="{base}/social-preview.png">' in text, name
        assert '<meta name="twitter:card" content="summary_large_image">' in text, name
    for name, url in (("index.html", f"{base}/"), ("models/index.html", f"{base}/models/"),
                      ("tiny/index.html", f"{base}/tiny/")):
        assert f'<link rel="canonical" href="{url}">' in built[name] and f'content="{url}">' in built[name]
    assert "canonical" not in built["404.html"] and '<meta name="robots" content="noindex">' in built["404.html"]
    assert f'href="{base}/models/">All models' in built["404.html"]  # absolute: shown at any depth

    front = {item["@type"]: item for item in structured_data(built["index.html"])}
    from snugllm import __version__
    app = front["SoftwareApplication"]
    assert app["softwareVersion"] == __version__ and app["offers"]["price"] == "0"
    assert "aggregateRating" not in app and "review" not in app  # nothing the site cannot back up
    assert front["WebSite"]["url"] == f"{base}/"
    trail = structured_data(built["tiny/index.html"])[0]["itemListElement"]
    assert [(t["name"], t["item"]) for t in trail] == [("Home", f"{base}/"), ("Models", f"{base}/models/"),
                                                       ("tiny", f"{base}/tiny/")]

    sitemap = (out / "sitemap.xml").read_text(encoding="utf-8")
    assert f"<loc>{base}/</loc></url>" in sitemap  # the front page is copied, so it carries no made-up date
    assert re.search(rf"<loc>{base}/tiny/</loc><lastmod>\d{{4}}-\d\d-\d\d</lastmod>", sitemap)
    assert not (out / "robots.txt").exists()  # under a path search engines would never read it
    pages.build(["tiny"], tmp_path / "root", "https://snugllm.example", fetch=fetch)
    assert "Sitemap: https://snugllm.example/sitemap.xml" in (tmp_path / "root" / "robots.txt").read_text(encoding="utf-8")


def test_without_a_home_page_all_models_still_points_at_the_front(tmp_path):
    pages.build(["tiny"], tmp_path, "https://example.org/site", fetch=fetch)
    assert 'href="https://example.org/site/">All models' in (tmp_path / "tiny" / "index.html").read_text(encoding="utf-8")
    assert not (tmp_path / "models").exists()


def test_a_missing_home_page_stops_before_anything_is_built(tmp_path):
    with pytest.raises(SystemExit, match="snugbench showcase --site"):
        pages.build(["tiny"], tmp_path / "site", "https://example.org", fetch=fetch, home=tmp_path / "nope.html")
    assert not (tmp_path / "site").exists()
