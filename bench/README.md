# SnugLLM benchmark pipeline

Downloads 30 models, converts each to GGUF at 11 quantizations, loads every file and measures speed, memory and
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

One-factor-at-a-time sweeps run on the reference quantization (Q4_K_M) of every model: context depth, KV cache type,
flash attention on/off, GPU vs CPU. A full grid of every setting would take months.

The report also compares what `snugllm fit` predicts with the memory actually measured, per file.

## Run it

Needs the SnugLLM package (`pip install -e '.[pack]'` from the repo root), a running Ollama, a Hugging Face login for the gated models
(`huggingface-cli login`, or remove them from `manifest.yaml`), and a few hundred GB of free disk for a full run.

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
