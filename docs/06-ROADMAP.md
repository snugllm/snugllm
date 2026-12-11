# 06 — Roadmap

| Phase | Scope | Exit criteria | v0.1 status |
|---|---|---|---|
| 1 Foundation | Checkpoint discovery, architecture inspection, tensor explorer, memory estimator, hardware detection, read-only UI | `inspect`/`report` on dense, MoE, hybrid, multimodal checkpoints; RAM < 200 MB | ✅ |
| 2 Analysis | Layer influence, REAP expert importance, MLP channel importance, calibration profiles, workload profiles | Importance cached per model × profile; coverage report | ✅ (attention/embedding analysis: inspection-only) |
| 3 Planning | Opportunities, estimator, risk classification, plan builder, compatibility graph, policy | Plans validated; blocked ops explained | ✅ |
| 4 Controlled transformations | Quantization, expert pruning, MLP pruning, layer pruning, component drops, transactional export | Outputs reload in mlx-lm for validated families | ✅ |
| 5 Validation | Capability fingerprint, benchmarks, regression detection, diagnosis, recovery | Policy verdict from measurements | ✅ |
| 6 Intelligent optimization | Candidate generation, theoretical + measured Pareto, shadow experiments, approved export | `optimize` → `experiment` → `export` end-to-end | ✅ (single-machine sequential) |
| 7 Architecture expansion | KV-group attention pruning, vocabulary reduction with tokenizer surgery, expert merging, 13 validated families, image calibration (mlx-vlm) | Families promoted only after `tests/test_families.py` passes (float + 4-bit) | ✅ (audio calibration, DeepSeek/Qwen3-Next validation, Inkling custom runtime: ⏳) |
| 8 Large-model & recovery | SSD layer streaming (calibration, held-out evaluation, load check), LoRA healing, energy via powermetrics, mixed-precision quantization, launchd service, resumable jobs, memory-pressure monitor | Streamed results match resident results (tests) | ✅ |
| 9 Native shell | Native macOS app around the dashboard | — | ⏸ skipped by decision |

## Release validation on Apple Silicon

The release cases are `qwen4:35b-a3b-nvfp4`, `inkling-2-mini:26b-a5b-nvfp4`, and a local dense
MLX checkpoint suitable for 4-bit quantization. Run from an Apple Silicon terminal with Metal
available, the `[mlx,vlm,dev]` extras installed, and the Ollama tags already pulled.

```bash
.venv/bin/snugllm doctor qwen4:35b-a3b-nvfp4
.venv/bin/snugllm validate-release --out ~/Models/snugllm-validation \
  --holdout-dir /path/to/representative-holdout --dense /path/to/dense-mlx --yes
```

Use `--only qwen4`, `--only inkling`, or `--only dense` for a single case. An explicit
`--ollama-tag-prefix` also installs passing exports under new local tags and smoke-tests them
in Ollama. The JSON report records environment versions, source identity, experiments, and
reload results. A failed case exits nonzero and retains the evidence. Portable CI covers
synthetic transformations and the dashboard. Record real-model support from a live validation
report for the exact tag and runtime.
