# SnugLLM benchmark pipeline

Downloads 24 models, converts each to GGUF at 11 quantizations, loads every file and measures speed, memory and
quality, then writes an evidence report. It lives outside the published package; nothing here ships to PyPI.

## What it measures, per model and quantization

| Measure | Tool | Meaning |
|---|---|---|
| Prompt and generation tokens/s | `llama-bench` | median of the repetitions, with the spread |
| Peak resident memory, start-up time | `llama-bench`, measured by this harness | lower bound on Apple Silicon (GPU buffers) |
| Perplexity | `llama-perplexity` | only comparable within one model |
| Mean KL divergence, same-top-token rate | `llama-perplexity --kl-divergence` | how far a quantization drifts from the 16-bit model |
| File size, bits per weight | the file itself | |
| Lossless packing: size, time, memory | `snugllm` pack code, in memory | source weights, 16-bit file and Q4_K_M; no extra disk |
| Loads and generates in Ollama | `ollama create` and the local API | Q4_K_M only, in the version pinned by `ollama_version` |
| Memory Ollama really uses | `/api/ps` after loading with no settings, then at 4K and 32K context | Q4_K_M; compared with the file size and SnugLLM's estimate |
| What the Ollama library offers | the model's tags page on ollama.com (`ollama_library` in the manifest) | the default tag's version and every version of the same release |

One-factor-at-a-time sweeps run on the reference quantization (Q4_K_M) of every model: context depth, KV cache type,
flash attention on/off, GPU vs CPU. A full grid of every setting would take months.

The report also compares what `snugllm fit` predicts with the memory actually measured, per file.

## Run it

Needs the SnugLLM package (`pip install -e '.[pack]'` from the repo root), a running Ollama and a few hundred GB of free
disk for a full run. A gated model added to `manifest.yaml` (Llama, Gemma) also needs `huggingface-cli login` and its
licence accepted on Hugging Face.

```bash
cd bench
python -m snugbench plan         # sizes and counts, changes nothing
python -m snugbench preflight    # every model against the Hub and the converter (small downloads only)
python -m snugbench setup        # pinned llama.cpp tools + the evaluation text (hash-pinned)
python -m snugbench smoke        # one tiny model, two quantizations: confirms the tools accept our command lines
python -m snugbench run          # everything; safe to stop and start again
python -m snugbench report       # results/report.html, report.md, summary.json
```

Run `smoke` before `run`. The command lines follow llama.cpp's documented flags, but they have been exercised
only against fakes in the test suite, never against the real binaries.

Close other apps, plug the Mac in, and keep it cool. Conditions are recorded with each speed job, but they still
change the numbers.

The Ollama check leaves one `snugbench-*` model per manifest entry in Ollama (roughly the Q4_K_M file size each);
`ollama list` shows them. Remove `ollama_version` from the manifest to skip it, or set it to your own version.

## Big new models from their published files

Models too big to convert on the test computer (Qwen4-35B-A3B is about 106 GiB at 16 bits) are listed under
`published` in the manifest and measured from the GGUF files published on Hugging Face:

```bash
python -m snugbench published --download-only   # downloads only; safe while `run` is measuring
python -m snugbench published                   # measure them once `run` has finished
```

For each file: speed and peak memory in llama.cpp, whether Ollama loads it and answers, the memory Ollama reports
at its own default context and at 4K and 32K next to SnugLLM's estimate, and (with `pull_default`) the same for the
library's default tag. Sharded files are joined with llama.cpp's `llama-gguf-split` for Ollama. Quality is only
compared with `quality_reference`, another published file, because no 16-bit original fits; the report says so and
does not grade it. This track keeps its own job log and lock in `results/published/`, so it never writes to the
main run's files. It leaves its models in Ollama and prints the `ollama rm` commands at the end.

## Resuming and auditing

Every step is one line in `results/jobs.jsonl` (command, seconds, result, power and heat). Stop the run any time;
the next `run` repeats only what is missing. Raw tool output is in `results/logs/<model>/`. Model revisions and the
evaluation text's hash are pinned in `results/models.lock.json` on first use and checked afterwards, so a repeat run
measures the same inputs.

Work files (`work/`) and results (`results/`) are git-ignored. The 16-bit source and intermediate files are deleted
after each finished model; `keep_ggufs` in the manifest controls how many converted models stay.

## Limits

- Numbers hold for this machine, these settings and this llama.cpp build. They are not a ranking of the models.
- Perplexity and KL divergence measure change from the 16-bit model, not usefulness on your task.
- Models that ship custom Python code are not converted (SnugLLM's safety rule). Gated models need a login.
- The "pass" gate (maximum mean KLD, minimum same-top-token rate) is a policy in the manifest, not a standard.
