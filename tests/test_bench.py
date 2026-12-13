"""The benchmark harness (bench/snugbench): manifest, parsers, command lines, resumable pipeline, report.
llama.cpp and Hugging Face are replaced by fakes, so this runs anywhere in a second."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))

from snugbench import manifest as mf  # noqa: E402
from snugbench import pipeline, report, tools  # noqa: E402

BENCH_JSON = """build: abc (1)
[
  {"model_filename": "m.gguf", "n_prompt": 512, "n_gen": 0, "n_depth": 0, "avg_ts": 1450.5, "stddev_ts": 12.25},
  {"model_filename": "m.gguf", "n_prompt": 0, "n_gen": 128, "n_depth": 0, "avg_ts": 62.75, "stddev_ts": 0.5}
]
"""
PPL_OUT = "perplexity: calculating\nFinal estimate: PPL = 9.5000 +/- 0.12000\n"
KLD_OUT = """Final estimate: PPL = 9.7000 +/- 0.12500
====== Perplexity statistics ======
Mean PPL(Q)                   :   9.700000 ±   0.125000
Mean PPL(base)                :   9.500000 ±   0.120000
====== KL divergence statistics ======
Mean    KLD:   0.012345 ±   0.000100
99.0%   KLD:   0.150000
Median  KLD:   0.004000
====== Token probability statistics ======
Mean    Δp: -0.150 ± 0.010 %
RMS Δp    :  4.100 ± 0.050 %
Same top p: 95.250 ± 0.100 %
"""


def small_manifest(**over):
    raw = {"models": ["o/tiny", "o/other"], "quants": ["Q8_0", "Q4_K_M", "Q2_K"], "reference_quant": "Q4_K_M",
           "sweep": {"depth": [2048, 8192], "kv": ["q8_0"]},
           "speed": {"repetitions": 1, "cooldown_seconds": 0},
           "quality": {"eval_text_url": "https://example.org/x.zip", "chunks": 2}, **over}
    return mf.validate(raw)


# ---------------------------------------------------------------- manifest
def test_the_shipped_manifest_is_valid_and_has_24_distinct_models_none_of_them_gated():
    m = mf.load(ROOT / "bench" / "manifest.yaml")
    assert len(m.models) == len(set(m.models)) == 24 and m.reference_quant in m.quants
    assert not any(r.startswith(("meta-llama/", "google/gemma")) for r in m.models)  # gated: dropped 2026-12-13
    p = mf.plan(m)
    assert p["quantizations"] == 24 * len(m.quants) and p["conversions"] == 24


@pytest.mark.parametrize("change", [
    {"models": []}, {"models": ["no-slash"]}, {"models": ["a/b", "a/b"]}, {"models": ["../x/y"]},
    {"quants": ["Q9_Z"]}, {"reference_quant": "Q5_0"}, {"base_type": "f32"}, {"keep_ggufs": "some"},
    {"sweep": {"bogus": [1]}}, {"sweep": {"kv": ["q5_1"]}}, {"speed": {"repetitions": 0}},
    {"quality": {"eval_text_url": "http://insecure.example/x.zip"}}])
def test_bad_manifests_are_refused(change):
    with pytest.raises(mf.ManifestError):
        small_manifest(**change)


def test_depth_sweeps_skip_what_the_context_window_cannot_hold():
    m = small_manifest()
    assert [s["depth"] for f, s in mf.sweep_settings(m, 4096) if f == "depth"] == [2048]
    assert [s["depth"] for f, s in mf.sweep_settings(m, None) if f == "depth"] == [2048, 8192]
    only = [(f, s) for f, s in mf.sweep_settings(m, 40000) if f == "kv"]
    assert only[0][1]["kv"] == "q8_0" and only[0][1]["depth"] == 0  # one thing changed, the rest is baseline


# ---------------------------------------------------------------- tools
def test_parsers_read_llama_cpp_output():
    assert tools.parse_bench_json(BENCH_JSON) == {"pp": 1450.5, "pp_sd": 12.25, "tg": 62.75, "tg_sd": 0.5, "depth": 0}
    assert tools.parse_perplexity(PPL_OUT) == {"ppl": 9.5, "ppl_err": 0.12}
    k = tools.parse_perplexity(KLD_OUT)
    assert k["kld"] == 0.012345 and k["same_top_pct"] == 95.25 and k["ppl_base"] == 9.5 and k["kld_p99"] == 0.15
    for junk in ("", "no json here", "[1, 2"):
        with pytest.raises(tools.ToolError):
            tools.parse_bench_json(junk)
    with pytest.raises(tools.ToolError):
        tools.parse_perplexity("nothing useful")


def test_command_lines():
    cmd = tools.bench_cmd("bench", "m.gguf", ngl=99, flash_attn=1, kv="q8_0", depth=2048, prompt=512, gen=128, reps=5)
    assert cmd[:3] == ["bench", "-m", "m.gguf"] and cmd[cmd.index("-ctk") + 1] == "q8_0" and cmd[cmd.index("-d") + 1] == "2048"
    assert "-t" not in cmd and cmd[-2:] == ["-o", "json"]
    assert cmd[cmd.index("-fa") + 1] == "on"
    off = tools.bench_cmd("bench", "m.gguf", ngl=0, flash_attn=0, kv="f16", depth=0, prompt=512, gen=128, reps=5)
    assert off[off.index("-fa") + 1] == "off"
    save = tools.perplexity_cmd("ppl", "b.gguf", "t.txt", context=512, chunks=2, ngl=99, kld_base="b.kld")
    assert "--kl-divergence-base" in save and "--kl-divergence" not in save
    compare = tools.perplexity_cmd("ppl", "q.gguf", "t.txt", context=512, chunks=2, ngl=99, kld_base="b.kld", compare=True)
    assert "--kl-divergence" in compare
    assert tools.supported_architectures('@ModelBase.register("Qwen3ForCausalLM", "Qwen3Model")\n@ModelBase.register("X")') \
        == {"Qwen3ForCausalLM", "Qwen3Model", "X"}


def test_run_measured_reports_memory_and_stops_runaway_commands(tmp_path):
    ok = tools.run_measured([sys.executable, "-c", "x = bytearray(20 * 2**20); print('hi')"], tmp_path / "ok.log")
    assert ok["code"] == 0 and "hi" in tools.read_log(ok)
    if hasattr(__import__("os"), "wait4"):
        assert ok["rss_bytes"] > 15 * 2**20
    bad = tools.run_measured([sys.executable, "-c", "raise SystemExit(3)"], tmp_path / "bad.log")
    assert bad["code"] == 3
    slow = tools.run_measured([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path / "slow.log", timeout=0.5)
    assert slow["timed_out"] and slow["code"] is None and slow["seconds"] < 10


# ---------------------------------------------------------------- pipeline with fakes
class Fakes:
    def __init__(self, fail_quant=None):
        self.calls = []
        self.fail_quant = fail_quant
        self.downloads = []

    def run(self, cmd, log, timeout=0):
        self.calls.append(cmd)
        log.parent.mkdir(parents=True, exist_ok=True)
        text, code = "", 0
        name = "convert" if "--outtype" in cmd else Path(cmd[0]).name
        if name == "convert":
            Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"x" * 2000)
        elif name == "quantize":
            if cmd[-1] == self.fail_quant:
                text, code = "quantize: unsupported tensor\n", 1
            else:
                Path(cmd[2]).write_bytes(b"x" * {"Q8_0": 1100, "Q4_K_M": 650, "Q2_K": 400}[cmd[-1]])
        elif name == "bench":
            text = BENCH_JSON
        elif name == "ppl":
            if "--kl-divergence" in cmd:
                text = KLD_OUT
            else:
                text = PPL_OUT
                Path(cmd[cmd.index("--kl-divergence-base") + 1]).write_bytes(b"logits")
        log.write_text(text, encoding="utf-8")
        return {"code": code, "seconds": 0.01, "rss_bytes": 123 * 2**20, "timed_out": False, "log": str(log)}

    def download(self, repo, dest, revision):
        self.downloads.append((repo, revision))
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "config.json").write_text(json.dumps({"max_position_embeddings": 4096}), encoding="utf-8")
        (dest / "model.safetensors").write_bytes(b"w" * 1000)
        return "rev-" + repo.split("/")[1]


def make_env(tmp_path, fakes, manifest=None):
    store = pipeline.Store(tmp_path / "results" / "jobs.jsonl")
    eval_file = tmp_path / "work" / "eval" / "wiki.test.raw"
    eval_file.parent.mkdir(parents=True, exist_ok=True)
    eval_file.write_text("some text", encoding="utf-8")
    env = pipeline.Env(manifest or small_manifest(), tmp_path / "work", tmp_path / "results", store,
                       {"bench": Path("bench"), "perplexity": Path("ppl"), "quantize": Path("quantize"),
                        "converter": (Path("py"), Path("convert"))},
                       run=fakes.run, sleep=lambda s: None, download=fakes.download, check_source=lambda p: p,
                       say=lambda *a: None)
    import hashlib
    env.lock["eval_text"] = {"sha256": hashlib.sha256(b"some text").hexdigest()}
    return env


def test_a_full_run_records_every_step_and_cleans_up(tmp_path):
    fakes = Fakes()
    env = make_env(tmp_path, fakes)
    summary = pipeline.run_all(env)
    assert summary == {"ok": ["o/tiny", "o/other"], "failed": []}
    keys = {r["key"] for r in env.store.records if r["ok"]}
    for repo in ("o/tiny", "o/other"):
        for q in ("Q8_0", "Q4_K_M", "Q2_K"):
            assert {f"quantize|{repo}|{q}", f"footprint|{repo}|{q}", f"quality|{repo}|{q}"} <= keys
            assert f"speed|{repo}|{q}|ngl99-fa1-kvf16-d0" in keys
        assert f"speed|{repo}|F16|ngl99-fa1-kvf16-d0" in keys and f"quality|{repo}|F16" in keys
        # the sweep ran on the reference quantization only, and skipped the 8192 depth (context window is 4096)
        assert f"speed|{repo}|Q4_K_M|ngl99-fa1-kvf16-d2048" in keys
        assert f"speed|{repo}|Q4_K_M|ngl99-fa1-kvf16-d8192" not in keys
        assert f"speed|{repo}|Q4_K_M|ngl99-fa1-kvq8_0-d0" in keys
        assert f"speed|{repo}|Q8_0|ngl99-fa1-kvq8_0-d0" not in keys
    # cleanup: sources, the 16-bit file and the logits are gone; the converted models stay (keep_ggufs=all)
    assert not (tmp_path / "work" / "src" / "o__tiny").exists() and not list((tmp_path / "work" / "kld").glob("*"))
    kept = sorted(p.name for p in (tmp_path / "work" / "gguf" / "o__tiny").glob("*.gguf"))
    assert kept == ["o__tiny-Q2_K.gguf", "o__tiny-Q4_K_M.gguf", "o__tiny-Q8_0.gguf"]
    # revisions are pinned for the next run
    assert json.loads((tmp_path / "results" / "models.lock.json").read_text(encoding="utf-8"))["o/tiny"]["revision"] == "rev-tiny"


def test_a_second_run_does_nothing_and_an_interrupted_one_resumes(tmp_path):
    fakes = Fakes()
    pipeline.run_all(make_env(tmp_path, fakes))
    first = len(fakes.calls)
    again = Fakes()
    env = make_env(tmp_path, again)
    assert pipeline.run_all(env)["failed"] == [] and again.calls == [] and again.downloads == []
    assert first > 20

    # drop the last records, as if the run had been killed part-way through the second model
    lines = (tmp_path / "results" / "jobs.jsonl").read_text(encoding="utf-8").splitlines()
    cut = [i for i, line in enumerate(lines) if '"key": "speed|o/other|Q4_K_M|ngl99-fa1-kvq8_0-d0"' in line][0]
    (tmp_path / "results" / "jobs.jsonl").write_text("\n".join(lines[:cut]) + "\n{broken", encoding="utf-8")
    resumed = Fakes()
    env = make_env(tmp_path, resumed)
    env.lock["o/other"] = {"revision": "rev-other"}
    assert pipeline.run_all(env)["failed"] == []
    assert resumed.downloads == [] or resumed.downloads == [("o/other", "rev-other")]  # the pinned revision is reused
    assert env.store.done("speed|o/other|Q4_K_M|ngl99-fa1-kvq8_0-d0")
    assert not any(Path(c[0]).name == "quantize" for c in resumed.calls)  # finished work was not redone


def test_one_failing_step_is_recorded_and_does_not_stop_the_rest(tmp_path):
    fakes = Fakes(fail_quant="Q2_K")
    env = make_env(tmp_path, fakes)
    summary = pipeline.run_all(env)
    assert summary["failed"] == ["o/tiny", "o/other"] and summary["ok"] == []
    failed = env.store.get("quantize|o/tiny|Q2_K")
    assert failed["ok"] is False and "unsupported tensor" in failed["error"]
    assert env.store.done("quality|o/tiny|Q8_0") and env.store.done("quality|o/other|Q4_K_M")  # others carried on
    assert (tmp_path / "work" / "gguf" / "o__tiny").exists()  # a failed model keeps its files for inspection
    # fix the cause and run again: only the failed step is repeated
    healed = Fakes()
    env2 = make_env(tmp_path, healed)
    assert pipeline.run_all(env2)["failed"] == []
    quantized = [c for c in healed.calls if Path(c[0]).name == "quantize"]
    assert len(quantized) == 2 and all(c[-1] == "Q2_K" for c in quantized)


def test_refuses_a_model_when_the_disk_is_too_small(tmp_path, monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10, 10, 0))
    env = make_env(tmp_path, Fakes())
    assert pipeline.run_all(env, ["o/tiny"])["failed"] == ["o/tiny"]
    assert "not enough free disk" in env.store.get("model|o/tiny")["error"]


# ---------------------------------------------------------------- report
def test_report_has_every_section_and_escapes_untrusted_text(tmp_path):
    fakes = Fakes(fail_quant="Q2_K")
    env = make_env(tmp_path, fakes)
    pipeline.run_all(env)
    env.store.add({"key": "download|o/tiny|evil", "kind": "download", "repo": "o/tiny", "ok": False,
                   "error": "<script>alert(1)</script> | pipe"})
    env.store.add({"key": "download|o/dropped", "kind": "download", "repo": "o/dropped", "ok": False,
                   "error": "a model no longer in the manifest"})
    summary = report.build(env.store.records, env.manifest, {"chip": "Test <chip>"}, env.lock, tmp_path / "out",
                           "models: [o/tiny]")
    html = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    md = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert summary["models"] == 2 and summary["failures"] >= 1
    for needle in ("How to read this", "Results by quantization", "o/tiny", "Settings sweep", "Steps that failed",
                   "Model revisions", "Manifest", "Same top".lower()):
        assert needle.lower() in html.lower()
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html and "Test &lt;chip&gt;" in html
    assert "o/dropped" not in html and "no longer in the manifest" not in md  # removed models' failures do not count
    assert "\\| pipe" in md
    data = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    tiny = data["models"]["o/tiny"]
    rows = {r["quant"]: r for r in tiny["rows"]}
    assert rows["Q8_0"]["bytes"] == 1100 and abs(rows["Q8_0"]["bpw"] - 1100 * 8 / 1000) < 1e-9
    assert rows["Q4_K_M"]["same_top"] == 95.25 and rows["Q4_K_M"]["tg"] == 62.75
    # the gate (KLD <= 0.02 and same-top >= 93) passes the fake numbers; the smallest passing file is recommended
    assert tiny["recommended"] == "Q4_K_M"  # Q2_K failed to build in this run


def test_a_model_that_never_passes_the_gate_gets_no_recommendation(tmp_path):
    m = small_manifest(quality={"eval_text_url": "https://example.org/x.zip", "chunks": 2, "max_mean_kld": 0.001})
    env = make_env(tmp_path, Fakes(), m)
    pipeline.run_all(env)
    data = report.collect(env.store.records, m)
    assert data["models"]["o/tiny"]["recommended"] is None


# ---------------------------------------------------------------- packing and Ollama
class MoreFakes(Fakes):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.packed = []
        self.version = "0.40.21"
        self.tokens = 7

    def run(self, cmd, log, timeout=0):
        if cmd[0] == sys.executable:
            text = json.dumps({"size": 1000, "packed": 800, "pack_seconds": 0.5, "unpack_seconds": 0.25})
            self.packed.append(Path(cmd[-1]).name)
        elif cmd[0] == "ollama":
            text = "success"
        else:
            return super().run(cmd, log, timeout)
        self.calls.append(cmd)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(text, encoding="utf-8")
        return {"code": 0, "seconds": 0.01, "rss_bytes": 50 * 2**20, "timed_out": False, "log": str(log)}


class FakeOllama:
    """/api/generate loads or unloads, /api/ps lists what is loaded. Ollama picks 32768 tokens by itself."""

    def __init__(self, default_context=32768):
        self.loaded, self.calls, self.default_context = {}, [], default_context

    def __call__(self, endpoint, payload=None, timeout=0):
        self.calls.append((endpoint, payload))
        if endpoint == "/api/ps":
            return {"models": [{"name": t, "model": t, "size": 1000 + ctx * 10, "size_vram": 1000 + ctx * 10,
                                "context_length": ctx} for t, ctx in self.loaded.items()]}
        tag = payload["model"]
        if payload.get("keep_alive") == 0:
            self.loaded.pop(tag, None)
        else:
            self.loaded[tag] = (payload.get("options") or {}).get("num_ctx", self.default_context)
        return {}


def extra_env(tmp_path, fakes, **over):
    m = small_manifest(**{"pack": True, "ollama_version": "0.40.21", "models": ["o/tiny"], **over})
    env = make_env(tmp_path, fakes, m)
    env.ollama_version = lambda: fakes.version
    env.ollama_generate = lambda tag, prompt: {"response": "Paris.", "eval_count": fakes.tokens, "eval_duration": 10**9}
    env.ollama_request = FakeOllama()
    return env


@pytest.mark.parametrize("change", [{"pack": "yes"}, {"ollama_version": "latest"}, {"ollama_version": 4}])
def test_bad_packing_and_ollama_settings_are_refused(change):
    with pytest.raises(mf.ManifestError):
        small_manifest(**change)


def test_packing_and_ollama_are_measured_once_and_reported(tmp_path):
    fakes = MoreFakes()
    env = extra_env(tmp_path, fakes)
    assert pipeline.run_all(env)["failed"] == []
    assert fakes.packed == ["model.safetensors", "o__tiny-F16.gguf", "o__tiny-Q4_K_M.gguf"]
    loaded = env.store.get("ollama|o/tiny|Q4_K_M")
    assert loaded["tag"] == "snugbench-o__tiny:q4_k_m" and loaded["tg"] == 7.0 and loaded["reply"] == "Paris."
    again = MoreFakes()
    assert pipeline.run_all(extra_env(tmp_path, again))["failed"] == [] and again.calls == []
    report.build(env.store.records, env.manifest, {}, env.lock, tmp_path / "out")
    md = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Lossless packing" in md and "80.0%" in md and "Loaded in Ollama" in md and "0.40.21" in md


def test_wrong_ollama_version_or_silent_model_fails_that_step_only(tmp_path):
    fakes = MoreFakes()
    fakes.version = "0.1.0"
    env = extra_env(tmp_path, fakes)
    assert pipeline.run_all(env)["failed"] == ["o/tiny"]
    assert "manifest pins 0.40.21" in env.store.get("ollama|o/tiny|Q4_K_M")["error"]
    assert env.store.done("pack|o/tiny|Q4_K_M") and env.store.done("quality|o/tiny|Q2_K")
    silent = MoreFakes()
    silent.tokens = 0
    env = extra_env(tmp_path, silent)
    assert pipeline.run_all(env)["failed"] == ["o/tiny"]
    assert "generated nothing" in env.store.get("ollama|o/tiny|Q4_K_M")["error"]


def test_steps_added_to_a_finished_run_rebuild_only_the_files_they_need(tmp_path):
    first = MoreFakes()
    env = extra_env(tmp_path, first, pack=False, ollama_version=None, keep_ggufs="none")
    assert pipeline.run_all(env)["failed"] == []
    assert not list((tmp_path / "work" / "gguf" / "o__tiny").glob("*.gguf"))
    later = MoreFakes()
    env = extra_env(tmp_path, later, keep_ggufs="none")
    assert pipeline.run_all(env)["failed"] == []
    assert later.packed == ["model.safetensors", "o__tiny-F16.gguf", "o__tiny-Q4_K_M.gguf"]
    assert [c[-1] for c in later.calls if Path(c[0]).name == "quantize"] == ["Q4_K_M"]
    assert not any(Path(c[0]).name in ("bench", "ppl") for c in later.calls)
    assert env.store.done("ollama|o/tiny|Q4_K_M")


def test_the_real_packing_command_runs_and_parses(tmp_path):
    from snugllm.io import pack
    try:
        pack._zstd()
    except pack.PackError:
        pytest.skip("needs zstd: pip install 'snugllm[pack]'")
    source = tmp_path / "m.safetensors"
    header = json.dumps({"a": {"dtype": "F32", "shape": [1000], "data_offsets": [0, 4000]}}).encode()
    source.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4000))
    result = tools.run_measured(tools.pack_cmd(source), tmp_path / "pack.log")
    out = tools.parse_pack(tools.read_log(result))
    assert result["code"] == 0 and out["size"] == source.stat().st_size and 0 < out["packed"] < out["size"]


# ---------------------------------------------------------------- report: the decision sections
def _model(repo, rows, arch=None):
    return {"repo": repo, "rows": rows, "sweeps": [], "f16_bytes": None, "arch": arch, "ollama": None, "packs": []}


def _row(quant, gb, kld, tg=10.0, same_top=90.0):
    return {"quant": quant, "bytes": int(gb * 2**30), "kld": kld, "bpw": 4.0, "tg": tg, "same_top": same_top,
            "ratio": 0.3, "tg_vs_base": 2.0}


def test_grades_follow_the_printed_cut_offs():
    assert report.grade(0.005)[0] == "Excellent" and report.grade(0.05)[0] == "Very good"
    assert report.grade(0.0501)[0] == "Good" and report.grade(0.2)[0] == "Fair"
    assert report.grade(0.9)[0] == "Poor" and report.grade(2.6)[0] == "Unusable" and report.grade(None) is None


def test_model_size_comes_from_its_name_before_its_file():
    assert report.params({"repo": "Qwen/Qwen3-1.7B", "f16_bytes": 4 * 10**9}) == 1.7e9
    assert report.params({"repo": "HuggingFaceTB/SmolLM2-135M-Instruct"}) == 135e6
    assert report.params({"repo": "01-ai/Yi-1.5-6B-Chat"}) == 6e9
    assert report.params({"repo": "o/tiny", "f16_bytes": 3 * 10**9}) == 1.5e9
    assert report.fmt_params(135e6) == "135M" and report.fmt_params(8e9) == "8B"


def test_each_memory_size_gets_the_most_faithful_file_that_fits_and_a_star_for_the_largest_good_model():
    arch = {"layers": 32, "kv_heads": 8, "head_dim": 128, "max_context": 131072}  # 1 GiB of KV cache at 8K
    big = _model("o/big-8B", [_row("Q8_0", 8.0, 0.001), _row("Q4_K_M", 3.8, 0.05), _row("Q2_K", 2.5, 2.0)], arch)
    small = _model("o/small-1B", [_row("Q8_0", 1.0, 0.001), _row("Q4_K_M", 0.6, 0.12)], arch)
    mx = report.fit_matrix({"o/big-8B": big, "o/small-1B": small}, 8192)
    assert mx["order"] == ["o/big-8B", "o/small-1B"]
    # 8 GB leaves 6 GiB, less 10% headroom (5.4): Q8_0 needs 9.5 and does not fit, Q4_K_M needs 5.3 and does;
    # Q2_K would fit but is never offered
    assert mx["cells"]["o/big-8B"][8]["quant"] == "Q4_K_M" and mx["cells"]["o/big-8B"][16]["quant"] == "Q8_0"
    assert mx["star"][8] == "o/big-8B" and mx["cells"]["o/small-1B"][8]["quant"] == "Q8_0"
    only_poor = _model("o/huge-70B", [_row("Q2_K", 20.0, 2.0)])
    assert report.pick(only_poor, 32, 8192) is None


def test_the_report_leads_with_decisions_and_keeps_every_number_in_the_appendix(tmp_path):
    env = make_env(tmp_path, Fakes())
    pipeline.run_all(env)
    report.build(env.store.records, env.manifest, {"chip": "Test chip", "memory_bytes": 48 * 2**30}, env.lock,
                 tmp_path / "out")
    html = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    order = [html.index(h) for h in ("What fits on your computer", "Which quantization to choose",
                                     "Each model in detail", "All numbers, method and sources", "How to read this")]
    assert order == sorted(order)
    assert 'id="ctx8192" checked' in html and "Test chip, 48 GB" in html


def test_a_model_without_quality_numbers_is_not_called_too_big():
    pending = _model("o/new-3B", [{"quant": "Q8_0", "bytes": 3 * 2**30, "kld": None, "bpw": 8.5}])
    assert report.pick(pending, 32, 8192) is None and report.empty_cell(pending) == "not measured yet"
    too_big = _model("o/huge-70B", [_row("Q4_K_M", 40.0, 0.05)])
    assert report.empty_cell(too_big) == "does not fit"


def test_the_report_says_what_snugllm_does_with_evidence_from_the_run(tmp_path):
    fakes = MoreFakes()
    env = extra_env(tmp_path, fakes)
    pipeline.run_all(env)
    report.build(env.store.records, env.manifest, {}, env.lock, tmp_path / "out")
    html = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    md = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert html.index("How SnugLLM gets you there") < html.index("What fits on your computer")
    for command in ("snugllm fit ", "snugllm build-gguf", "snugllm pack", "snugllm fit-report"):
        assert command in html and command in md
    assert "1 of 1 models checked loaded and answered in Ollama 0.40.21" in html
    assert "20% smaller" in md  # the fake packer turns 1000 bytes into 800


def test_the_headline_numbers_come_from_the_run():
    big = _model("o/big-8B", [_row("Q4_K_M", 3.8, 0.05)],
                 {"layers": 32, "kv_heads": 8, "head_dim": 128, "max_context": 131072})
    m = small_manifest()
    guide = [{"quant": "Q4_K_M", "ratio": 0.3, "tg_vs_base": 2.5, "n": 1, "kld": 0.05, "groups": {}}]
    calib = [{"ratio": 0.8}, {"ratio": 1.1}]
    packs = [{"label": "source", "bytes": 1000, "packed_bytes": 700}, {"label": "Q4_K_M", "bytes": 1000, "packed_bytes": 990}]
    items = dict(report.headline({"o/big-8B": big}, guide, calib, packs, m))
    assert "big-8B on 8 GB" in items and "70% smaller" in items
    assert "1 of 2" in items and "30% less disk" in items  # quantized files are left out of the disk figure



# ---------------------------------------------------------------- what Ollama really uses, and what its library offers
def test_ollama_memory_is_measured_at_its_own_default_and_fixed_contexts(tmp_path):
    fakes = MoreFakes()
    env = extra_env(tmp_path, fakes)
    assert pipeline.run_all(env)["failed"] == []
    rec = env.store.get("ollama_memory|o/tiny|Q4_K_M")
    assert rec["ok"] and rec["tag"] == "snugbench-o__tiny:q4_k_m"
    # Ollama's own choice (32768 here) is recorded as it is; a fixed 32768 is skipped, past the fake model's window
    assert [(x["asked"], x["context"], x["size"]) for x in rec["loads"]] == \
        [(None, 32768, 1000 + 327680), (4096, 4096, 1000 + 40960)]
    assert all(x["estimate"] for x in rec["loads"]) and env.ollama_request.loaded == {}  # unloaded at the end
    again = MoreFakes()
    env2 = extra_env(tmp_path, again)
    assert pipeline.run_all(env2)["failed"] == [] and env2.ollama_request.calls == []


def test_tag_names_become_quantizations():
    assert pipeline.tag_quant("q4_K_M") == "Q4_K_M" and pipeline.tag_quant("fp16") == "F16"
    assert pipeline.tag_quant("iq4_xs") == "IQ4_XS" and pipeline.tag_quant("v0.2-q4_0") is None
    assert pipeline.tag_quant("instruct") is None


def test_library_offer_reads_the_versions_of_one_release_and_the_default():
    rows = [{"tag": "qwen3:4b", "size": "2.5GB", "id": "aaa"},          # the default is a newer release
            {"tag": "qwen3:4b-thinking-2507-q4_K_M", "size": "2.5GB", "id": "aaa"},
            {"tag": "qwen3:4b-q4_K_M", "size": "2.6GB", "id": "bbb"}, {"tag": "qwen3:4b-q8_0", "size": "4.4GB", "id": "ccc"},
            {"tag": "qwen3:4b-fp16", "size": "8.1GB", "id": "ddd"}]
    o = pipeline.library_offer(rows, "qwen3:4b", "qwen3:4b-")
    assert o["offered"] == ["F16", "Q4_K_M", "Q8_0"] and o["default_quant"] is None and not o["default_is_this_release"]
    rows[0]["id"] = "bbb"
    o = pipeline.library_offer(rows, "qwen3:4b", "qwen3:4b-")
    assert o["default_quant"] == "Q4_K_M" and o["default_is_this_release"]
    with pytest.raises(pipeline.StepError):
        pipeline.library_offer(rows, "qwen3:9b", "qwen3:9b-")


def test_the_library_step_is_recorded_and_a_missing_model_is_not_an_error(tmp_path):
    fakes = MoreFakes()
    env = extra_env(tmp_path, fakes, ollama_library={"o/tiny": None})
    assert pipeline.run_all(env)["failed"] == []
    assert env.store.get("library|o/tiny")["in_library"] is False
    env = extra_env(tmp_path / "b", MoreFakes(), ollama_library={"o/tiny": ["tiny:1b", "tiny:1b-"]})
    env.library_tags = lambda name: [{"tag": "tiny:1b", "size": "1GB", "id": "x"},
                                     {"tag": "tiny:1b-q4_K_M", "size": "1GB", "id": "x"}]
    assert pipeline.run_all(env)["failed"] == []
    rec = env.store.get("library|o/tiny")
    assert rec["offered"] == ["Q4_K_M"] and rec["default_quant"] == "Q4_K_M"


def test_bad_library_entries_are_refused():
    for bad in ({"o/other": None}, {"o/tiny": "tiny:1b"}, {"o/tiny": ["Tiny 1b"]}, []):
        with pytest.raises(mf.ManifestError):
            small_manifest(models=["o/tiny"], ollama_library=bad)


def test_plain_pull_is_compared_with_snugllms_pick():
    arch = {"layers": 32, "kv_heads": 8, "head_dim": 128, "max_context": 131072}
    lib = {"in_library": True, "default_tag": "big:8b", "default_quant": "Q4_K_M", "default_is_this_release": True,
           "offered": ["Q4_K_M", "Q8_0"]}
    big = _model("o/big-8B", [_row("Q8_0", 8.0, 0.001, tg=30), _row("Q4_K_M", 4.6, 0.05, tg=50),
                              _row("Q3_K_S", 3.4, 0.2, tg=55)], arch)
    big["library"] = lib
    rows = {g: report.default_vs_pick({"o/big-8B": big}, g)[0] for g in (8, 16)}
    # 8 GB: Q4_K_M needs 6.1 GiB of the 5.4 free, so the default is too big; only the unlisted Q3_K_S fits
    assert rows[8]["kind"] == "rescue" and "too big" in rows[8]["verdict"] and rows[8]["pick"]["quant"] == "Q3_K_S"
    assert report.only_snugllm(big, "Q3_K_S") and not report.only_snugllm(big, "Q8_0")
    # 16 GB: the default fits, and the 8-bit file fits too: more faithful, 40% slower, and the page says so
    assert rows[16]["kind"] == "better" and rows[16]["verdict"] == "fits; Q8_0 also fits: Excellent instead of Very good, -40% speed"
    absent = _model("o/new-3B", [_row("Q4_K_M", 1.8, 0.05)], arch)
    absent["library"] = {"in_library": False}
    r = report.default_vs_pick({"o/new-3B": absent}, 8)[0]
    assert r["kind"] == "only" and report.only_snugllm(absent, "Q4_K_M")
    assert report.in_library(_model("o/x", []), "Q4_K_M") is None  # unknown is not claimed either way


def test_quality_lists_run_from_excellent_down_wherever_they_are_shown():
    guide = [{"quant": "Q4_0", "kld": 0.12, "ratio": 0.30}, {"quant": "IQ4_XS", "kld": 0.08, "ratio": 0.27},
             {"quant": "Q8_0", "kld": 0.001, "ratio": 0.53}, {"quant": "X", "kld": None, "ratio": 0.4}]
    assert [q["quant"] for q in report.best_first(guide)] == ["Q8_0", "IQ4_XS", "Q4_0", "X"]  # smaller but better goes up
    assert [q["quant"] for q in guide][:2] == ["Q4_0", "IQ4_XS"]  # the guide itself is left in file-size order
    arch = {"layers": 32, "kv_heads": 8, "head_dim": 128, "max_context": 131072}
    lib = {"in_library": False}
    models = {"o/big-8B": _model("o/big-8B", [_row("Q3_K_S", 3.4, 0.2)], arch),
              "o/small-1B": _model("o/small-1B", [_row("Q8_0", 1.0, 0.001)], arch),
              "o/mid-3B": _model("o/mid-3B", [_row("Q8_0", 3.0, 0.001)], arch)}
    for d in models.values():
        d["library"] = lib
    order = [r["repo"] for r in report.default_vs_pick(models, 8)]
    assert order == ["o/mid-3B", "o/small-1B", "o/big-8B"]  # Excellent before Fair; the bigger model first on a tie


def test_a_16_bit_default_counts_as_the_original_and_an_unscored_one_is_not_compared():
    arch = {"layers": 30, "kv_heads": 3, "head_dim": 64, "max_context": 8192}
    lib = {"in_library": True, "default_tag": "small:360m", "default_quant": "F16", "default_is_this_release": True}
    f16 = {**_row("F16", 0.7, None), "is_base": True}  # the original has no drift score against itself
    small = _model("o/small-360M", [f16, _row("Q8_0", 0.4, 0.001)], arch)
    small["library"] = lib
    r = report.default_vs_pick({"o/small-360M": small}, 8)[0]
    assert (r["kind"], r["verdict"]) == ("same", "fits, and is already the best choice")
    small["rows"][0] = {**f16, "is_base": False}  # a quantized default whose quality was never measured
    r = report.default_vs_pick({"o/small-360M": small}, 8)[0]
    assert r["kind"] == "unknown" and "not measured" in r["verdict"]


def test_memory_rows_put_the_biggest_surprise_first_and_lead_the_headline():
    small = _model("o/s-1B", [_row("Q4_K_M", 0.5, 0.05)])
    small["memory"] = {"file_bytes": 2**29, "quant": "Q4_K_M", "loads": [
        {"asked": None, "context": 32768, "size": 4 * 2**30, "estimate": int(4.4 * 2**30)},
        {"asked": 4096, "context": 4096, "size": 2**30, "estimate": 2**30}]}
    other = _model("o/b-8B", [_row("Q4_K_M", 4.6, 0.05)])
    other["memory"] = {"file_bytes": 5 * 2**30, "quant": "Q4_K_M",
                       "loads": [{"asked": None, "context": 4096, "size": 6 * 2**30, "estimate": 6 * 2**30}]}
    rows = report.memory_rows({"o/s-1B": small, "o/b-8B": other})
    assert [r["repo"] for r in rows] == ["o/s-1B", "o/b-8B"] and rows[0]["at32k"] is None
    big, text = report.headline({"o/s-1B": small, "o/b-8B": other}, [], [], [], small_manifest())[0]
    assert big == "0.50 GiB file, 4.00 GiB used" and "32,768-token context" in text and "8.0×" in text


# ---------------------------------------------------------------- the showcase page
def test_showcase_is_built_from_the_records_and_cannot_be_broken_by_them(tmp_path):
    from snugbench import showcase
    fakes = MoreFakes()
    env = extra_env(tmp_path, fakes)
    pipeline.run_all(env)
    data = showcase.payload(env.store.records, env.manifest, {"chip": "Chip </script><b>x", "memory_bytes": 48 * 2**30})
    assert data["measured"] == 1 and data["total"] == 1 and data["ollama_ok"] == 1
    assert set(data["picks"]) == {"4096", "8192", "16384", "32768", "65536", "131072"}
    assert set(data["picks"]["8192"]) == {"8", "16", "24", "32"}
    assert data["short"]["4096"] == [] and data["short"]["8192"] == ["tiny"]  # the fake model reads 4096 tokens
    assert len(data["picks"]["4096"]["32"]["options"]) == 1 and data["picks"]["8192"]["32"]["options"] == []
    out = tmp_path / "showcase.html"
    showcase.build(env.store.records, env.manifest, {"chip": "Chip </script><b>x"}, out)
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and "__DATA__" not in html
    assert "</script><b>x" not in html and "Chip \\u003c/script\\u003e" in html  # recorded text stays data
    assert html.count("<script>") == 1


def test_the_site_version_of_the_showcase_uses_the_sites_own_fonts(tmp_path):
    from snugbench import showcase
    env = extra_env(tmp_path, MoreFakes())
    pipeline.run_all(env)
    showcase.build(env.store.records, env.manifest, {}, tmp_path / "alone.html")
    showcase.build(env.store.records, env.manifest, {}, tmp_path / "site.html", site=True)
    alone, site = (tmp_path / "alone.html").read_text(encoding="utf-8"), (tmp_path / "site.html").read_text(encoding="utf-8")
    assert "fonts.googleapis.com" in alone and 'href="models/"' not in alone
    assert "fonts.googleapis.com" not in site and "url(fonts/ibm-plex-sans-latin-400-normal.woff2)" in site
    assert 'href="models/">Models' in site and "__" not in site.split("<script>")[0]


# ---------------------------------------------------------------- published GGUF files (big new models)
from snugbench import published  # noqa: E402

QWEN4_FILES = [(f"Big-{q}-0000{i}-of-00003.gguf", n) for q in ("Q2_K", "Q4_K", "Q4_K_M") for i, n in ((1, 10), (2, 300), (3, 90))] + [
    ("mmproj-Big-Q8_0.gguf", 5), ("mtp-Big-Q4_0.gguf", 7), ("imatrix.gguf", 3), ("README.md", 1)]


def test_published_files_are_picked_by_exact_name_with_every_shard_and_no_helpers():
    assert [n for n, _ in published.files_for(QWEN4_FILES, "Q4_K_M")] == [
        "Big-Q4_K_M-00001-of-00003.gguf", "Big-Q4_K_M-00002-of-00003.gguf", "Big-Q4_K_M-00003-of-00003.gguf"]
    assert published.files_for(QWEN4_FILES, "Q4_0") == []  # only the multi-token-prediction draft has that name
    assert published.files_for([("I-NVFP4.gguf", 4), ("imatrix.gguf", 1)], "NVFP4") == [("I-NVFP4.gguf", 4)]
    with pytest.raises(pipeline.StepError):
        published.files_for(QWEN4_FILES[:2], "Q2_K")  # a shard is missing


@pytest.mark.parametrize("entry", [{"quants": []}, {"quants": ["Q4_K_M"], "quality_reference": "Q8_0"},
                                   {"quants": ["q4 k m"]}, {"quants": ["Q4_K_M"], "pull_default": True},
                                   {"quants": ["Q4_K_M"], "extra": 1}, {"quants": ["Q4_K_M"], "library": ["Not A Tag"]}])
def test_bad_published_entries_are_refused(entry):
    with pytest.raises(mf.ManifestError):
        small_manifest(published={"o/big-GGUF": entry})


class PublishedOllama(FakeOllama):
    def __call__(self, endpoint, payload=None, timeout=0):
        if endpoint == "/api/tags":
            return {"models": [{"name": "big:35b", "model": "big:35b", "size": 420, "digest": "abc"}]}
        return super().__call__(endpoint, payload, timeout)


def published_env(tmp_path, fakes):
    entry = {"quants": ["Q2_K", "Q4_K_M"], "quality_reference": "Q4_K_M", "library": ["big:35b", "big:35b-"],
             "pull_default": True, "model": "o/Big"}
    env = extra_env(tmp_path, fakes, published={"o/big-GGUF": entry})
    env.llama["gguf_split"] = Path("gguf-split")
    env.ollama_request = PublishedOllama()
    env.library_tags = lambda model: [{"tag": "big:35b", "size": "36GB", "id": "d1"},
                                      {"tag": "big:35b-q4_K_M", "size": "37GB", "id": "d2"}]
    fetched = []

    def fetch(repo, names, dest, revision):
        fetched.append(tuple(names))
        for n in names:
            (dest / n).write_bytes(b"g" * dict(QWEN4_FILES)[n])
    env.list_files = lambda repo, revision: ("rev-big", QWEN4_FILES)
    env.fetch_files = fetch
    return env, fetched


def test_a_published_model_is_downloaded_measured_in_ollama_and_cleaned_up(tmp_path):
    fakes = MoreFakes()
    env, fetched = published_env(tmp_path, fakes)
    summary = published.run_all(env)
    assert summary["failed"] == [] and summary["ok"] == ["o/big-GGUF"]
    assert fetched[0] == tuple(n for n, _ in published.files_for(QWEN4_FILES, "Q4_K_M"))  # the reference first
    assert all(env.store.done(k) for k in published.keys("o/big-GGUF", env.manifest.published["o/big-GGUF"], env.manifest))
    q2 = env.store.get("pub_quality|o/big-GGUF|Q2_K")
    assert q2["reference"] == "Q4_K_M" and q2["kld"] == 0.012345
    run = env.store.get("pub_ollama|o/big-GGUF|Q2_K")
    assert run["joined"] and run["file_bytes"] == 400 and [x["asked"] for x in run["loads"]] == [None, 4096, 32768]
    assert any(c[0] == "gguf-split" and c[1] == "--merge" for c in fakes.calls)
    pulled = env.store.get("pub_default|o/big-GGUF")
    assert pulled["file_bytes"] == 420 and ["ollama", "pull", "big:35b"] in fakes.calls
    assert env.store.get("pub_library|o/big-GGUF")["default_size"] == "36GB"
    assert sorted(summary["ollama_tags"]) == ["big:35b", "snugbench-pub-o__big-gguf:q2_k", "snugbench-pub-o__big-gguf:q4_k_m"]
    assert not list((tmp_path / "work" / "published").rglob("*.gguf"))  # downloads freed once measured
    assert published.run_all(env)["ok"] == ["o/big-GGUF"] and len(fetched) == 2  # nothing runs twice


def test_download_only_measures_nothing_and_the_later_run_reuses_the_files(tmp_path):
    fakes = MoreFakes()
    env, fetched = published_env(tmp_path, fakes)
    assert published.run_all(env, download_only=True)["failed"] == []
    assert len(fetched) == 2 and fakes.calls == [] and env.ollama_request.calls == []
    assert {r["kind"] for r in env.store.records} == {"pub_download"}
    published.run_all(env)
    assert len(fetched) == 2  # measured from the files already on disk
    assert env.store.done("pub_ollama|o/big-GGUF|Q4_K_M")


def test_published_models_get_their_own_section_in_the_report_and_the_showcase(tmp_path):
    from snugbench import showcase
    fakes = MoreFakes()
    env, _ = published_env(tmp_path, fakes)
    published.run_all(env)
    big = report.collect_published(env.store.records, env.manifest)
    assert [r["quant"] for r in big[0]["rows"]] == ["Q4_K_M", "Q2_K"]
    q2 = big[0]["rows"][1]
    assert q2["same_top"] == 95.25 and q2["own"]["context"] == 32768 and big[0]["default"]["tag"] == "big:35b"
    rows = report.published_rows(big[0])
    assert rows[0][-1] == "reference" and rows[1][-1].startswith("95% same next word as Q4_K_M")
    assert rows[-1][0] == "ollama pull big:35b" and rows[-1][-1] == "not measured"
    out = tmp_path / "report"
    report.build([], env.manifest, {}, {}, out, published_records=env.store.records)
    page = (out / "report.html").read_text(encoding="utf-8")
    assert "The newest big models, from their published files" in page and "ollama pull big:35b" in page
    assert "## Big (from its published files)" in (out / "report.md").read_text(encoding="utf-8")
    data = showcase.payload([], env.manifest, {}, env.store.records)
    assert [r["label"] for r in data["big"][0]["rows"]] == ["Q4_K_M", "Q2_K"]
    assert data["big"][0]["pull"]["label"] == "ollama pull big:35b" and data["big"][0]["rows"][0]["is_ref"]
    assert showcase.payload([], env.manifest, {})["big"] == []  # the section hides itself without records


def test_ollama_readings_that_cannot_be_true_are_left_out_and_disagreeing_ones_shown_as_a_range(tmp_path):
    G = 1024 ** 3
    load = lambda asked, ctx, gb, tag="t": {"tag": tag, "asked": asked, "context": ctx, "size": int(gb * G)}
    # below the weights (an imported model once reported 2 GB for 20 GB of weights): left out and counted
    u = report.ollama_used([load(None, 32768, 2), load(32768, 32768, 20), load(4096, 4096, 19)], 32768, weights=21 * G)
    assert (u["loads"], len(u["dropped"]), u["low"], u["varies"]) == (2, 1, 20 * G, False)
    assert report.used_text(u) == "20.00 GiB; 1 of 2 readings were below the weights and are left out"
    assert report.used_text(report.ollama_used([load(None, 32768, 2)], 32768, weights=21 * G)).startswith("not usable")
    # the same tag at the same context, 5 GB apart on another day: a range, not one of the two
    u = report.ollama_used([load(None, 32768, 20.5), load(32768, 32768, 25.5)], 32768, weights=17 * G)
    assert u["varies"] and report.used_text(u) == "20.50–25.50 GiB (changed between loads)"
    # close readings are one figure, the higher one, since that is what a computer must hold
    assert report.used_text(report.ollama_used([load(None, 32768, 30), load(None, 32768, 30.5)], 32768)) == "30.50 GiB"
    # a library tag whose figure does not move with the context is flagged
    mem = report.memory([load(None, 32768, 22), load(4096, 4096, 22), load(32768, 32768, 22)])
    assert mem["flat"] and mem["chosen"]["context"] == 32768
    assert not report.memory([load(None, 32768, 22), load(4096, 4096, 18)])["flat"]
    # re-check loads join the record of the same tag, and only that tag
    path = tmp_path / "recheck.json"
    assert report.recheck_records(path) == []
    path.write_text(json.dumps({"ts": "x", "loads": [load(None, 32768, 25, "t"), load(None, 32768, 9, "other")]}), encoding="utf-8")
    extra = report.recheck_records(path)
    assert [x["size"] for x in report._readings({"tag": "t", "loads": [load(None, 32768, 20)]}, extra)] == [20 * G, 25 * G]


def test_the_showcase_footer_invites_a_star_and_feedback_without_an_email_address(tmp_path):
    from snugbench import showcase
    m = small_manifest()
    for site in (False, True):
        out = tmp_path / f"page-{site}.html"
        showcase.build([], m, {}, out, site=site)
        page = out.read_text(encoding="utf-8")
        assert 'aria-label="Star SnugLLM on GitHub"' in page and "issues/new?template=fit_report.yml" in page
        assert "issues/new?template=model_request.yml" in page and "issues/new?template=bug_report.yml" in page
        assert "mailto:" not in page and "__FOOTNAV__" not in page
        assert ('href="#how-it-works">How SnugLLM works' in page) is site
        assert '<section class="band" id="how-it-works">' in page and "__HOW__" not in page


def test_the_how_it_works_diagram_is_our_own_and_moves_only_when_motion_is_welcome():
    from snugbench import how_it_works as hw
    html = hw.section()
    assert "archify" not in html.lower() and "<script" not in html
    for x, y, w, h, kind, label, command, times in hw.BOXES.values():
        assert hw.escape(label) in html and kind in hw.KINDS
        assert all(0 <= t < hw.CYCLE - 1 for t in times)  # each glow fades out before the loop starts again
    for d, style, label, windows in hw.ARROWS.values():
        assert f'd="{d}" marker-end="url(#hw-head-{style})"' in html
        assert all(start + length < hw.CYCLE for start, length in windows)
    assert html.count('class="hw-glow"') == len(hw.BOXES) and html.count('class="hw-travel"') == len(hw.ARROWS)
    motion = html[html.index("@media(prefers-reduced-motion:no-preference){"):]
    assert "animation:" not in html[:html.index("@media(prefers-reduced-motion:no-preference){")]
    assert motion.count("infinite") == len(hw.BOXES) + len(hw.ARROWS)
    assert '<title id="hw-title">' in html and '<desc id="hw-desc">' in html  # read out by screen readers


def test_a_model_is_never_offered_for_more_context_than_it_can_read():
    short_model = _model("o/Tiny-1B", [_row("Q4_K_M", 0.6, 0.02)], arch={"layers": 22, "kv_heads": 4, "head_dim": 64,
                                                                         "max_context": 2048})
    assert report.pick(short_model, 32, 2048) is not None and report.pick(short_model, 32, 4096) is None
    assert report.empty_cell(short_model, 4096) == "reads at most 2K tokens"
    assert report.fit_matrix({"o/Tiny-1B": short_model}, 4096)["cells"]["o/Tiny-1B"][32] is None
