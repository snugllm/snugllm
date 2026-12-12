# 🩺 SnugLLM

**An evidence-driven model inspection, optimization and pruning laboratory for Apple Silicon (MLX).**

> Inspect first. Discover every compression opportunity. Estimate the consequences. Let the user choose.
> Validate on disposable copies. Only then create a verified production checkpoint.

The tool measures success as **maximum verified compression under explicit quality, memory, performance and
compatibility constraints**. A smaller model on paper doesn't count.

## What it does

| Stage | What you get |
|---|---|
| **Inspect** (read-only, any size) | Architecture graph: layers, attention type (full/sliding/linear), dense vs MoE, experts & routers, MTP heads, vision/audio towers, quantization, tied weights, license, custom-code warning. Reads only safetensors headers, so a 200+ GB checkpoint uses a few MB of RAM. |
| **What can I safely remove?** | 12 categories (layers, MoE experts, attention heads, MLP neurons, embeddings, vocabulary, normalization, positional, quantization, MTP, multimodal, storage). Each one is marked **supported / experimental / inspection-only / unsupported** by an architecture adapter and shows size, max saving, affected capabilities, required validation and risks. |
| **Importance** | Calibration with MLX: layer block influence, REAP-style expert scores, router frequency and MLP channel activations. Without MLX it falls back to static weight proxies, which are labelled *heuristic*. |
| **Planner** | Live, exact estimates: checkpoint size, params, load / runtime / KV-cache / calibration memory, temp disk, bandwidth-bound tok/s, plus a **risk class with evidence and confidence**. The tool never invents a quality percentage. |
| **Optimizer** | Searches plan combinations within your memory budget and risk limit, and shows a theoretical Pareto frontier with a reason for each recommendation. |
| **Experiments** | Applies the plan to a disposable copy, verifies the result, then measures a capability fingerprint on **held-out** data (per-category perplexity, KL vs baseline, top-1 agreement, task probes). It also benchmarks speed and memory and gives a policy verdict: pass / fail / unknown. |
| **Diagnosis** | Runs single-operation and cumulative experiments to find which operation caused a regression, and detects interactions between operations. |
| **Export** | Production export needs your explicit approval, a matching passing experiment, and a passing policy check on the staged checkpoint. An explicit override is recorded in the manifest. Each run stages in its own directory and publishes atomically with hashes and a report. |

The original checkpoint is **never** modified.

## Quick start

```bash
git clone https://github.com/snugllm/snugllm && cd snugllm
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[mlx,dev]"

# Dashboard (main interface)
.venv/bin/snugllm serve            # → http://127.0.0.1:8765

# CLI
.venv/bin/snugllm report  <model-dir-or-hf-id>          # "What can I safely remove?"
.venv/bin/snugllm analyze <model> --workload coding       # calibration importance
.venv/bin/snugllm plan    <model> --experts 0.25 --quant 4
.venv/bin/snugllm optimize <model> --goal max_reduction --budget-gb 28
.venv/bin/snugllm experiment <model> --experts 0.25 --quant 4 --workload coding --holdout-dir /path/to/holdout
.venv/bin/snugllm diagnose   <model> --experts 0.25 --quant 4
.venv/bin/snugllm export <model> --experts 0.25 --quant 4 --workload coding --holdout-dir /path/to/holdout --experiment-id <id> --out ~/Models/pruned
.venv/bin/snugllm wizard  <model>                          # guided, asks before every step

# Try every operation (including MoE expert pruning) on a tiny synthetic model:
.venv/bin/snugllm demo-model /tmp/tiny-moe --kind moe
.venv/bin/snugllm report /tmp/tiny-moe
```

Models can be local directories or Hugging Face ids that are **already in your local cache**. Downloads only
happen after you approve them, either in the dashboard or with `snugllm download <repo>`.

### Will a model run on my computer?

`fit` checks a model against this computer's memory before anything downloads. It works on macOS,
Windows and Linux and does not need MLX.

```bash
snugllm fit qwen3                      # every size in the Ollama library
snugllm fit Qwen/Qwen3-0.6B-GGUF        # every GGUF quantization on Hugging Face
snugllm fit qwen3 --os windows --ram 8   # plan for a Windows PC with 8 GB RAM and no GPU
snugllm fit qwen3 --os windows --ram 16 --vram 8 --context 8192
```

For each size or quantization it shows the download size, the memory needed (weights, context cache and
runtime overhead) and a verdict: runs on the GPU, runs on GPU + CPU, runs on the CPU, fits only with other
apps closed, or does not fit. Options that don't fit are counted rather than listed (`--all` lists
them), and Ollama tags that name the same download are shown once. It recommends the largest option that runs well and prints the
`ollama run` command, a Modelfile that keeps the chosen context length, and, when only a compressed
context cache makes the model fit, the commands that turn on `OLLAMA_FLASH_ATTENTION` and
`OLLAMA_KV_CACHE_TYPE=q8_0`.

All figures are estimates. RAM is detected on all three systems, GPU memory for NVIDIA cards (via
`nvidia-smi`); AMD and Intel GPUs are not detected yet. Ollama library pages don't publish the model
layout, so their context memory is estimated with a 15% margin; Hugging Face models use the real layout
from `config.json`. The dashboard's first screen offers the same check as **Will it run?** on every
search result.

### Check an estimate against reality

```bash
snugllm fit-report qwen3:8b                         # the model is loaded (ollama run qwen3:8b)
snugllm fit-report qwen3:8b --load --context 8192   # load it at this context first, without generating
```

`fit-report` reads the memory Ollama really uses for a loaded model (`ollama ps`: total and the part on the GPU),
runs the same estimate as `fit` for that tag and context, and prints both with the difference in percent.
It also prints a link that opens a pre-filled fit report on GitHub. Nothing leaves your computer unless you
open the link and press Submit. If Ollama doesn't report the loaded context length, the report says so; use
`--load` for an exact comparison. Models that are neither in the Ollama library nor on Hugging Face can't be
estimated.

### Build a GGUF for Ollama

```bash
snugllm download Qwen/Qwen3-0.6B                  # a full-precision safetensors model
snugllm build-gguf Qwen/Qwen3-0.6B --quant Q4_K_M
```

The first run asks before downloading llama.cpp and its converter (about 1-2 GB). An existing Ollama model is
never replaced. Models that need their own Python code, and already quantized models, are refused.

Every quantization `build-gguf` makes is lossy: the weights are approximated, not identical to the original.

### Pack a model file without loss

```bash
pip install 'snugllm[pack]'          # adds zstd; not needed on Python 3.14 or newer
snugllm pack model.safetensors       # writes model.safetensors.snug and checks that it restores exactly
snugllm unpack model.safetensors.snug -o restored.safetensors
```

`pack` takes one `.gguf` or `.safetensors` file (pack each shard of a sharded model). The restored file is
identical to the original, byte for byte, and `unpack` refuses a damaged archive. Neither command overwrites a
file or changes its input. How much smaller the archive is depends on the model; already quantized weights
barely shrink. Ollama and llama.cpp cannot load a `.snug` file, so this saves disk space and download size,
not memory.

### Find and download a model

The dashboard opens with **Find a model on Hugging Face**: search by name, filter by format (MLX, safetensors
or GGUF), pick a result, check its size against your free disk, and approve the download. A safetensors or
MLX model is then inspected and given a static importance analysis automatically, and you continue to the
planner, an experiment, and a verified pruned export. The CLI equivalent:

```bash
.venv/bin/snugllm search "qwen3 moe" --format safetensors
.venv/bin/snugllm download <owner/name>              # GGUF repos: add --file <quant> (listed when omitted)
.venv/bin/snugllm report <owner/name>
```

**GGUF:** GGUF models can be searched, downloaded (one quant file, with sharded files grouped) and inspected
from the file header (architecture, layers, experts, quantization mix, size). They cannot be pruned: the
pruning engine reads and writes safetensors. To prune a model you found as GGUF, search for its safetensors or
MLX version. Gated repos need `huggingface-cli login` first. Downloads fetch weights and tokenizer/config
files only; repository Python files are never downloaded or run.

The dashboard lists local Ollama models alongside cached Hugging Face checkpoints. Enter an Ollama tag in
the dashboard or pass it to `snugllm report`. For MLX tags such as `qwen4:35b-a3b-nvfp4`, Model
SnugLLM reads local safetensors headers when available. GGUF and other tags show metadata reported by
Ollama, or basic manifest information if Ollama is offline. Set `OLLAMA_MODELS` for a custom model store
and `OLLAMA_HOST` for a custom local service port. Transformations and runtime calibration use standalone
checkpoints with compatible adapters.

On Apple Silicon, run `snugllm doctor <model>` to check Metal, the installed runtime versions,
the local Ollama service, disk space, and model-specific import and calibration readiness. Include
the `[vlm]` extra when installing for Qwen4 MoE and Inkling 2 Mini.

To try pruning an Ollama MLX model, use **Create checkpoint copy** in the dashboard or run
`snugllm import-ollama qwen4:35b-a3b-nvfp4 --out ~/Models/qwen4-snug`. This copies the
existing blobs, so allow disk space for the standalone copy. Open that copy and check its expert-pruning
status. Qwen4 MoE and Inkling 2 Mini have experimental expert-pruning adapters for recognized layouts
and use an installed `mlx-vlm` with the relevant architecture (the `[vlm]` extra). For these models,
import checks the runtime dependency before copying and publishes the copy after a load and text-generation
check. The pruning experiment still has to pass runtime and held-out checks before you can export a verified
checkpoint.

After importing, use **Run measured sweep** to test a small set of candidates with an evaluation
workload and a time budget. The Jobs panel reconnects after refresh. A stopped sweep can retry and
reuse completed candidates tied to the same source, holdout, policy, and runtime.

```bash
.venv/bin/snugllm benchmark-ollama qwen4:35b-a3b-nvfp4
.venv/bin/snugllm sweep ~/Models/qwen4-snug --allow-experimental --allow-text-only \
  --workload coding --holdout-dir /path/to/holdout --max-candidates 2 --max-minutes 60
```

For a passing production export, use **Install and test exported checkpoint in Ollama** or
`snugllm deploy-ollama <export-directory> <new-tag> --yes`. Installation requires a supported
local Ollama CLI, validates export hashes, and creates a fresh tag. Ollama GGUF tags can be
inspected and benchmarked when they support text generation.

The bundled holdout is a smoke suite. For production, supply representative workload examples with
`--holdout-dir` or the dashboard's **Held-out JSONL directory** field. Each active workload category needs
five evaluated texts and three evaluated probes by default, depending on which metrics the policy requires.
Missing coverage gives an `unknown` verdict unless a measured constraint already fails. An oversized
baseline can be evaluated by streaming layers from SSD. Generation probes and interactive benchmarks remain
unknown for checkpoints that cannot run resident. See the [evaluation guide](05-EVALUATION.md) for the
JSONL format, policy settings, and export behavior.

## Evidence classes

Every number carries one of these labels:
`theoretical` (exact arithmetic / physical bound) · `heuristic` (rule of thumb) · `calibration` (model run on
calibration data) · `measured` (held-out evaluation on a disposable copy) · `verified` (re-measured on the
exported checkpoint) · `unknown`.

## Project layout

```
docs/      01-APPROACH · 02-ARCHITECTURE · 03-REQUIREMENTS · 04-RISK-REGISTER · 05-EVALUATION · 06-ROADMAP · 07-UI-SPEC · decisions/
data/      calibration/ (importance only)  ·  holdout/ (evaluation only — never used for pruning decisions)
src/snugllm/
  io/ discovery/ adapters/ planning/ analysis/ execution/ evaluation/ experiments/ reporting/ server/ cli.py api.py
tests/     synthetic dense + MoE checkpoints, end-to-end reload tests
```

Workspace (experiment DB, baselines, reports, disposable copies): `~/.snugllm` (override with `SNUGLLM_HOME`).

## Operations

| Operation | CLI flag | Notes |
|---|---|---|
| Layer pruning | `--layers N` / `--remove-layers 20,21` | calibration-ranked; hybrid stacks are removed in whole groups |
| Expert pruning / merging | `--experts 0.25 [--merge-experts]` | REAP-style ranking; merging folds removed experts into similar kept ones |
| KV-group attention pruning | `--kv-groups 0.25` | removes whole GQA groups; also shrinks the KV cache |
| MLP neuron pruning | `--mlp 0.1` | group-aligned blocks |
| Vocabulary trimming | `--vocab-corpus my_text.txt` | byte-level BPE; tokenizer, embeddings and ids remapped and recorded |
| LoRA healing | `--heal 200` | calibration data only; fused before quantization |
| Quantization | `--quant 4` / `--quant-recipe mixed_4_6` | mixed recipes keep sensitive layers at higher bits |
| Drop MTP / multimodal | `--drop-mtp` / `--drop-multimodal` | |

Models larger than memory are calibrated and evaluated with **SSD layer streaming** automatically. Use
`analyze --images DIR` for image calibration (multimodal models). Energy per token is measured when
`powermetrics` has passwordless sudo. Run the dashboard as a service with `snugllm service install`,
and list or resume interrupted work with `snugllm jobs` and `snugllm resume <id>`.

## Validated families

- **supported** (surgery + reload tested in float and 4-bit, `tests/test_families.py`): dense `llama`, `mistral`,
  `qwen2`, `qwen3`, `gemma2`, `gemma3_text`, `olmo2`, `phi3`; MoE `qwen3_moe`, `qwen2_moe`, `mixtral`, `olmoe`,
  `phimoe`. MLP, vocabulary and healing remain **experimental** in every family.
- **experimental**: other known dense, MoE and hybrid families (Qwen3-Next / Qwen3.5, Nemotron-H, Jamba, …),
  plus multimodal wrappers.
- **inspection-only**: unknown architectures, fused-QKV attention (e.g. phi3 heads) and hybrid-stack attention.
- **unsupported** (blocked, with reason): e.g. DeepSeek group-limited routing (`n_group>1`) for expert pruning,
  and `decoder_sparse_step>1` for layer removal.

### Inkling 2 Mini

The `inkling2_loop` adapter supports experimental routed-expert pruning for standalone native MLX
NVFP4/MXFP8 checkpoints. It slices expert weights, all per-expert scales and router rows together,
and keeps the loop layout, vision weights and standalone draft file intact. Use an installed
`mlx-vlm` with Inkling 2 Mini support and enough memory to load the source model. Runtime checks and
held-out evaluation cover text. Start with `snugllm report <checkpoint-directory>`; for an
experiment with text evaluation, use `--experts 0.125 --allow-text-only --holdout-dir <suite>`.
Ollama tags are stored separately from the standalone checkpoint format.

See `docs/06-ROADMAP.md` for the plan for the Qwen4-35B-A3B and Inkling-Small targets.
