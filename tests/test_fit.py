"""Fit advisor: memory estimates, tiers, recommendations and Ollama setup commands (no network, no MLX)."""
import json
from types import SimpleNamespace

import pytest

from snugllm import fit

GIB = 2**30
LLAMA_8B = {"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 4096,
            "max_position_embeddings": 8192}
TAGS = """<a href="/library/qwen3:latest">qwen3:latest 500a1f067a9f • 5.2GB • 40K context window • Text input</a>
<a href="/library/qwen3:0.6b">qwen3:0.6b 7df6b6e09427 • 523MB • 40K context window • Text input</a>
<a href="/library/qwen3:8b">qwen3:8b 500a1f067a9f • 5.2GB • 40K context window • Text input</a>
<a href="/library/qwen3:8b-q4_K_M">qwen3:8b-q4_K_M 500a1f067a9f • 5.2GB • 40K context window • Text input</a>
<a href="/library/qwen3:32b">qwen3:32b • 20GB • 40K context window • Text input</a>
<a href="/library/qwen3:30b-a3b-nvfp4">qwen3:30b-a3b-nvfp4 • 19GB • 256K context window • Text input</a>
<a href="/library/qwen3:480b-cloud">qwen3:480b-cloud • 256K context window • Text input</a>"""


def machine(memory_gb, vram_gb=None, apple=False, os="Windows"):
    memory = int(memory_gb * GIB)
    ram = memory - max(2 * GIB, int(memory * 0.25))
    tight = memory - max(int(1.5 * GIB), int(memory * 0.15))
    gpu = ram if apple else max(int((vram_gb or 0) * GIB) - int(0.5 * GIB), 0)
    return {"os": os, "apple_silicon": apple, "memory_bytes": memory, "gpu": "GPU" if vram_gb else None,
            "vram_bytes": int(vram_gb * GIB) if vram_gb else None, "ram_budget_bytes": ram,
            "tight_budget_bytes": tight, "gpu_budget_bytes": gpu}


def test_kv_cache_matches_the_known_llama3_8b_figure():
    arch = fit.arch_from_config(LLAMA_8B)
    assert arch == {"layers": 32, "kv_heads": 8, "head_dim": 128, "max_context": 8192}
    assert fit.kv_cache_bytes(arch, 4096) == 512 * 2**20  # 2 x 32 layers x 8 heads x 128 x 4096 x 2 bytes
    assert fit.kv_cache_bytes(arch, 4096, "q8_0") == 272 * 2**20
    assert fit.kv_cache_bytes(None, 4096) is None
    nested = fit.arch_from_config({"text_config": LLAMA_8B})
    assert nested == arch and fit.arch_from_config({"model_type": "x"}) is None


def test_sizes_and_quant_names():
    assert fit.parse_size("5.2GB") == 5_200_000_000 and fit.parse_size("523MB") == 523_000_000
    assert fit.parse_size(None) is None and fit.parse_size("big") is None
    assert fit.quant_label("Qwen3-8B-Q4_K_M") == "Q4_K_M"
    assert fit.quant_label("qwen3-8b-iq3_xxs.gguf") == "IQ3_XXS"
    assert fit.quant_label("Qwen3-8B-BF16") == "BF16"
    assert fit.quant_label("Inkling-2-Mini-NVFP4") == "NVFP4"


def test_tiers_for_mac_cpu_only_pc_and_nvidia_pc():
    assert fit.tier(10 * GIB, machine(16, apple=True, os="macOS")) == "fast"
    assert fit.tier(13 * GIB, machine(16, apple=True, os="macOS")) == "tight"  # 13.6 GiB with other apps closed
    assert fit.tier(14 * GIB, machine(16, apple=True, os="macOS")) == "no"
    assert fit.tier(10 * GIB, machine(16)) == "cpu"  # no GPU: runs on the CPU
    assert fit.tier(5 * GIB, machine(16, vram_gb=8)) == "fast"
    assert fit.tier(15 * GIB, machine(16, vram_gb=8)) == "split"  # split between GPU and CPU
    assert fit.tier(30 * GIB, machine(16, vram_gb=8)) == "no"


def test_machine_override_plans_for_another_computer():
    m = fit.machine(ram_gb=8)
    assert m["memory_bytes"] == 8 * GIB and m["ram_budget_bytes"] == 6 * GIB
    pc = fit.machine(ram_gb=16, vram_gb=8, os_name="windows")
    assert pc["os"] == "Windows" and not pc["apple_silicon"] and pc["vram_bytes"] == 8 * GIB
    assert fit.machine(ram_gb=8, os_name="linux")["gpu"] is None  # no GPU unless one is given
    mac = fit.machine(ram_gb=16, vram_gb=8, os_name="mac")
    assert mac["apple_silicon"] and mac["vram_bytes"] is None
    with pytest.raises(fit.FitError, match="Unknown OS"):
        fit.machine(ram_gb=8, os_name="amiga")


def test_recommends_the_largest_model_that_runs_fast(monkeypatch):
    monkeypatch.setattr(fit, "machine", lambda ram, vram, os_name: machine(16, vram_gb=8))
    r = fit.advise("qwen3", fetch=lambda path: TAGS)
    labels = [row["label"] for row in r["rows"]]
    assert labels == ["qwen3:8b", "qwen3:0.6b", "qwen3:32b"]  # cloud and MLX-only tags are not offered
    assert r["rows"][0]["aliases"] == ["8b-q4_K_M", "latest"]  # one download, three names
    assert r["recommended"] == "qwen3:8b" and r["setup"]["run"] == "ollama run qwen3:8b"
    assert not r["context_known"]  # Ollama sizes come without a model layout, so a margin is used
    assert [row["tier"] for row in r["rows"]] == ["fast", "fast", "no"]


def test_an_8gb_pc_without_gpu_gets_a_safe_pick_and_the_tight_option(monkeypatch):
    monkeypatch.setattr(fit, "machine", lambda ram, vram, os_name: machine(8))
    r = fit.advise("qwen3", fetch=lambda path: TAGS)
    assert [row["tier"] for row in r["rows"]] == ["tight", "cpu", "no"]
    assert r["recommended"] == "qwen3:0.6b" and r["tight_alternative"] == "qwen3:8b"


def test_nothing_fits_on_a_tiny_machine(monkeypatch):
    monkeypatch.setattr(fit, "machine", lambda ram, vram, os_name: machine(2.5))
    r = fit.advise("qwen3:32b", fetch=lambda path: TAGS)
    assert [row["label"] for row in r["rows"]] == ["qwen3:32b"]
    assert r["recommended"] is None and r["setup"]["run"] is None


class FakeApi:
    def __init__(self, tmp_path, siblings, config=None, base=None, safetensors=None):
        self.tmp, self.siblings, self.config, self.base, self.st = tmp_path, siblings, config, base, safetensors

    def model_info(self, repo, files_metadata=False):
        return SimpleNamespace(siblings=[SimpleNamespace(rfilename=n, size=s) for n, s in self.siblings],
                               tags=[], library_name=None, gated=False, card_data={"base_model": self.base},
                               safetensors=self.st)

    def hf_hub_download(self, repo, filename):
        if repo != (self.base or "org/model") or self.config is None:
            raise FileNotFoundError(filename)
        path = self.tmp / f"{repo.replace('/', '_')}.json"
        path.write_text(json.dumps(self.config))
        return str(path)


def test_gguf_repo_uses_real_file_sizes_and_the_base_model_layout(tmp_path, monkeypatch):
    monkeypatch.setattr(fit, "machine", lambda ram, vram, os_name: machine(8, apple=True, os="macOS"))
    api = FakeApi(tmp_path, [("m-Q4_K_M.gguf", int(4.6 * GIB)), ("m-Q8_0.gguf", int(8 * GIB)), ("README.md", 1)],
                  config=LLAMA_8B, base="org/base")
    r = fit.advise("org/m-GGUF", api=api)
    assert r["context_known"] and r["source"] == "huggingface-gguf"
    q4 = next(row for row in r["rows"] if row["label"] == "Q4_K_M")
    assert q4["total_bytes"] == int(4.6 * GIB) + 512 * 2**20 + fit.OVERHEAD
    assert r["recommended"] == "Q4_K_M" and r["setup"]["run"] == "ollama run hf.co/org/m-GGUF:Q4_K_M"
    assert r["setup"]["modelfile"] == "FROM hf.co/org/m-GGUF:Q4_K_M\nPARAMETER num_ctx 4096\n"


def test_gguf_repo_skips_helper_files_and_duplicate_k_names(tmp_path, monkeypatch):
    # The file list of ggml-org/Qwen4-35B-A3B-GGUF and ggml-org/Inkling-2-Mini-GGUF (December 2026), sizes rounded.
    monkeypatch.setattr(fit, "machine", lambda ram, vram, os_name: machine(48, apple=True, os="macOS"))
    shards = [(f"Qwen4-35B-A3B-{q}-0000{i}-of-00003.gguf", int(gib * GIB))
              for q, parts in (("Q2_K", (0.01, 21.85, 4.09)), ("Q4_K", (0.01, 26.07, 4.56)),
                               ("Q4_K_M", (0.01, 26.07, 4.56)), ("Q8_0", (0.01, 39.69, 5.94)))
              for i, gib in enumerate(parts, 1)]
    helpers = [("mmproj-Qwen4-35B-A3B-Q8_0.gguf", int(0.57 * GIB)), ("mtp-Qwen4-35B-A3B-BF16.gguf", int(3.5 * GIB)),
               ("mtp-Qwen4-35B-A3B-Q4_0.gguf", int(1.0 * GIB)), ("mtp-Qwen4-35B-A3B-Q8_0.gguf", int(1.9 * GIB))]
    r = fit.advise("org/q-GGUF", api=FakeApi(tmp_path, shards + helpers, config=LLAMA_8B))
    assert [row["label"] for row in r["rows"]] == ["Q2_K", "Q4_K_M", "Q8_0"]
    q4 = next(row for row in r["rows"] if row["label"] == "Q4_K_M")
    assert q4["run"] == "ollama run hf.co/org/q-GGUF:Q4_K_M"  # the three shards count as one choice
    assert q4["weights_bytes"] == sum(size for name, size in shards if "-Q4_K_M-" in name)
    files = [("Inkling-2-Mini-BF16.gguf", int(48.6 * GIB)), ("Inkling-2-Mini-IQ4_NL.gguf", int(16.4 * GIB)),
             ("Inkling-2-Mini-NVFP4.gguf", int(16.4 * GIB)), ("Inkling-2-Mini-Q8_0.gguf", int(25.9 * GIB)),
             ("imatrix.gguf", int(0.08 * GIB)), ("mmproj-Inkling-2-Mini-BF16.gguf", int(0.6 * GIB))]
    r = fit.advise("org/i-GGUF", api=FakeApi(tmp_path, files, config=LLAMA_8B))
    assert sorted(row["label"] for row in r["rows"]) == ["BF16", "IQ4_NL", "NVFP4", "Q8_0"]


def test_compressed_context_cache_is_suggested_when_it_makes_the_difference(tmp_path, monkeypatch):
    long_context = dict(LLAMA_8B, max_position_embeddings=131072)
    monkeypatch.setattr(fit, "machine", lambda ram, vram, os_name: machine(16, apple=True, os="Windows"))
    api = FakeApi(tmp_path, [("m-Q4_K_M.gguf", int(4.6 * GIB))], config=long_context)
    # 64K context: the f16 cache (8 GiB) pushes past the 12 GiB budget, the q8_0 cache (4.25 GiB) does not.
    r = fit.advise("org/model", api=api, context=65536)
    assert r["kv_suggested"] and r["kv_type"] == "q8_0" and r["recommended"] == "Q4_K_M"
    assert r["setup"]["env"][:2] == ["setx OLLAMA_FLASH_ATTENTION 1", "setx OLLAMA_KV_CACHE_TYPE q8_0"]


def test_safetensors_repo_is_estimated_per_quant_and_has_no_run_command(tmp_path, monkeypatch):
    monkeypatch.setattr(fit, "machine", lambda ram, vram, os_name: machine(16, vram_gb=12))
    api = FakeApi(tmp_path, [("model.safetensors", 16 * GIB)], config=LLAMA_8B,
                  safetensors=SimpleNamespace(parameters={"BF16": 8_000_000_000}, total=8_000_000_000))
    r = fit.advise("org/model", api=api)
    q4 = next(row for row in r["rows"] if row["label"] == "Q4_K_M")
    assert not q4["exact"] and q4["weights_bytes"] == int(8e9 * 4.9 / 8)
    assert r["recommended"] == "Q8_0" and r["setup"]["run"] is None


def test_repo_without_parameter_count_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(fit, "machine", lambda ram, vram, os_name: machine(16))
    with pytest.raises(fit.FitError, match="no parameter count"):
        fit.advise("org/model", api=FakeApi(tmp_path, [("model.safetensors", 1)]))


def option(label, gib, **extra):
    return {"label": label, "weights_bytes": int(gib * GIB), "exact": True, "run": f"ollama run {label}", **extra}


def test_recommendation_keeps_ten_percent_of_memory_spare():
    m = machine(48, apple=True)  # 36 GB usable
    r = fit.assess([option("m:20b", 20), option("m:30b", 30)], None, m)
    assert [row["tier"] for row in r["rows"]] == ["fast", "fast"]  # both run, but the second leaves ~1%
    assert r["recommended"] == "m:20b" and r["tight_alternative"] == "m:30b"
    only = fit.assess([option("m:30b", 30)], None, m)
    assert only["recommended"] == "m:30b"  # nothing roomier exists, so the snug one is still offered


def test_fit_list_hides_full_precision_and_dated_builds_until_all(capsys):
    from snugllm import cli
    m = machine(48, apple=True)
    r = fit.assess([option("m:8b", 5), option("m:20b", 20), option("m:8b-fp16", 15), option("m:8b-instruct-2507-q8_0", 8),
                    option("m:70b", 80)], None, m)
    r.update(target="m", setup=fit.setup_commands(r, "m", "ollama"))
    cli.print_fit(r)
    shown = capsys.readouterr().out
    assert "m:8b " in shown and "-> m:20b" in shown and "fp16" not in shown and "2507" not in shown and "m:70b" not in shown
    assert "--all lists everything" in shown
    cli.print_fit(r, show_all=True)
    everything = capsys.readouterr().out
    assert "fp16" in everything and "2507" in everything and "m:70b" in everything


def test_a_snug_gpu_fit_beats_a_roomy_split_between_gpu_and_cpu():
    m = machine(32, vram_gb=8, os="Linux")
    r = fit.assess([option("Q4_K_M", 6), option("Q8_0", 10)], None, m)
    assert [row["tier"] for row in r["rows"]] == ["fast", "split"]
    assert r["recommended"] == "Q4_K_M"


def test_impossible_inputs_are_refused():
    for bad in ({"context": 0}, {"context": -1}, {"ram_gb": 0}, {"ram_gb": -8}, {"vram_gb": -1}):
        with pytest.raises(fit.FitError):
            fit.advise("qwen3", fetch=lambda path: TAGS, **bad)


def test_a_rosetta_python_on_an_apple_silicon_mac_is_still_apple_silicon(monkeypatch):
    import subprocess
    monkeypatch.setattr(fit.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(fit.platform, "system", lambda: "Darwin")
    run = lambda out: lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=out)  # noqa: E731
    monkeypatch.setattr(fit.subprocess, "run", run("1\n"))
    assert fit._is_apple_silicon()
    monkeypatch.setattr(fit.subprocess, "run", run(""))  # an Intel Mac: the key does not exist
    assert not fit._is_apple_silicon()

    def broken(*a, **k):
        raise OSError("no sysctl")
    monkeypatch.setattr(fit.subprocess, "run", broken)
    assert not fit._is_apple_silicon()


def test_messages_name_the_right_next_step(capsys):
    from snugllm import cli
    m = machine(16, vram_gb=8)
    for source, fragment in (("huggingface", "snugllm build-gguf org/m --quant Q4_K_M"), ("ollama", "Search for a GGUF")):
        r = fit.assess([{**option("Q4_K_M", 4), "run": None}], None, m)
        r.update(target="org/m", source=source, setup=fit.setup_commands(r, "org/m", source))
        cli.print_fit(r)
        assert fragment in capsys.readouterr().out
    mac = fit.setup_commands({"machine": {"os": "macOS"}, "rows": [], "recommended": None, "context": 4096,
                              "kv_suggested": True, "kv_type": "q8_0"}, "m", "ollama")
    assert any("until you restart the Mac" in line for line in mac["env"])


def test_version_flag_matches_the_package(capsys):
    import pytest as _pytest
    from snugllm import __version__, cli
    with _pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0 and f"snugllm {__version__}" in capsys.readouterr().out
