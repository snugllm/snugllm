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
def test_the_shipped_manifest_is_valid_and_has_thirty_distinct_models():
    m = mf.load(ROOT / "bench" / "manifest.yaml")
    assert len(m.models) == 30 and m.reference_quant in m.quants
    p = mf.plan(m)
    assert p["quantizations"] == 30 * len(m.quants) and p["conversions"] == 30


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
    assert json.loads((tmp_path / "results" / "models.lock.json").read_text())["o/tiny"]["revision"] == "rev-tiny"


def test_a_second_run_does_nothing_and_an_interrupted_one_resumes(tmp_path):
    fakes = Fakes()
    pipeline.run_all(make_env(tmp_path, fakes))
    first = len(fakes.calls)
    again = Fakes()
    env = make_env(tmp_path, again)
    assert pipeline.run_all(env)["failed"] == [] and again.calls == [] and again.downloads == []
    assert first > 20

    # drop the last records, as if the run had been killed part-way through the second model
    lines = (tmp_path / "results" / "jobs.jsonl").read_text().splitlines()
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
    env.store.add({"key": "download|o/evil", "kind": "download", "repo": "o/evil", "ok": False,
                   "error": "<script>alert(1)</script> | pipe"})
    summary = report.build(env.store.records, env.manifest, {"chip": "Test <chip>"}, env.lock, tmp_path / "out",
                           "models: [o/tiny]")
    html = (tmp_path / "out" / "report.html").read_text()
    md = (tmp_path / "out" / "report.md").read_text()
    assert summary["models"] == 2 and summary["failures"] >= 1
    for needle in ("How to read this", "Results by quantization", "o/tiny", "Settings sweep", "Steps that failed",
                   "Model revisions", "Manifest", "Same top".lower()):
        assert needle.lower() in html.lower()
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html and "Test &lt;chip&gt;" in html
    assert "\\| pipe" in md
    data = json.loads((tmp_path / "out" / "summary.json").read_text())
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


def extra_env(tmp_path, fakes, **over):
    m = small_manifest(**{"pack": True, "ollama_version": "0.40.21", "models": ["o/tiny"], **over})
    env = make_env(tmp_path, fakes, m)
    env.ollama_version = lambda: fakes.version
    env.ollama_generate = lambda tag, prompt: {"response": "Paris.", "eval_count": fakes.tokens, "eval_duration": 10**9}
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
    md = (tmp_path / "out" / "report.md").read_text()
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
