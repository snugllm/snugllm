# 04 — Risk Register

Likelihood (L) and Impact (I) use H/M/L. "Source §" refers to sections of the user's risk assessment.

| ID | Source § | Risk | L | I | Mitigation | Control in code | Verification |
|---|---|---|---|---|---|---|---|
| R-01 | 3.1 | Layer removal disrupts residual stream / long-range processing | H | H | Calibration block-influence ranking, ablation on disposable copies, holdout eval; importance never auto-authorizes deletion | `analysis.importance.layer_influence`, `experiments.runner`, policy gate | `tests/test_surgery.py::test_remove_layers_loads` |
| R-02 | 3.1 | Hybrid / patterned stacks broken by layer removal | M | H | Adapter enforces whole-group removal or blocks (`full_attention_interval`, `decoder_sparse_step>1`, `first_k_dense_replace`) | `adapters.families` | `tests/test_planning.py::test_hybrid_group_rule` |
| R-03 | 3.2 | Rare-but-critical experts removed | H | H | REAP-style score + router frequency over stratified, workload-weighted calibration; min experts ≥ 2×top-k; per-category holdout eval | `importance.calibrate`, `estimator` floor | fingerprint per category |
| R-04 | 3.2 | Inconsistent expert surgery (router vs experts vs config) | M | H | Single op rewrites stacked experts, router rows, bias vectors, `num_experts`; verify shapes + reload | `surgery`, `verify` | `test_prune_experts_loads` |
| R-05 | 3.2 | Group-limited routing (DeepSeek `n_group`) broken | M | H | Expert pruning blocked when `n_group>1` | adapter constraint | unit test |
| R-06 | 3.3 | Attention head removal breaks GQA / RoPE / kernels | H | H | Only whole KV groups are removed, uniformly; blocked when the family derives head_dim; per-head norms sliced; quantized o_proj needs head_dim % group == 0 | `adapters.families._attention_capability`, `surgery` | `test_kv_group_pruning_equals_masking`, family matrix |
| R-07 | 3.4 | MLP channel pruning removes important features; misaligned quantized blocks | M | M | Activation-aware ranking, group-aligned blocks, uniform per-layer count, experimental status | `surgery._mlp_ops` | `test_mlp_prune_loads` |
| R-08 | 3.5 | Vocabulary edits break tokenizer | M | H | Opt-in only. Byte-level BPE only, merge closure, every id remapped, round-trip verified, vocab_map.json recorded | `execution.vocab` | `test_vocabulary_trim_roundtrip` |
| R-09 | 3.6 | Auxiliary removal loses functionality (spec decoding, modalities) | M | M | Explain impact (`affects`), MTP supported, multimodal experimental, untested capabilities disclosed | opportunities `affects` | report |
| R-10 | 4.1 | Quantization degrades maths/code/long-context | H | M | Per-category fingerprint; bits choice measured | `fingerprint` | experiment |
| R-11 | 4.2 | Unsupported quantization scheme | M | M | Only mlx-lm affine bits {2,3,4,5,6,8}; group size {32,64,128}; load test | `quantize`, `verify` | `test_quantize` |
| R-12 | 4.3 / 7 | Pruning × quantization interaction | H | H | `requires_joint_validation`; experiments evaluate combined plan; diagnosis attributes regressions | `compat`, `diagnosis` | `test_compat` |
| R-13 | 5.1 | Calibration bias (text-only removes vision/audio experts) | H | H | Workload profiles, modality warning when model is multimodal and profile is text-only | `calibration.check_coverage` | unit test |
| R-14 | 5.2 | Benchmark contamination | M | H | Physically separate calibration/holdout; loader refuses crossover; content hash overlap check | `calibration.assert_disjoint` | unit test |
| R-15 | 5.3 | Insufficient calibration coverage | M | M | Profile manifest reports tokens per category; warning under threshold | `calibration.Profile.coverage` | — |
| R-16 | 6 | Over-confident quality predictions | H | H | Risk *class* only, evidence + confidence labels; no fabricated %; unknown stays unknown | `evidence`, `estimator` | UI badges |
| R-17 | 8 | Smaller ≠ faster | M | M | Theoretical bound labelled; real benchmark measured | `benchmark` | — |
| R-18 | 9 | OOM on 36 GB during load/calibration/experiments | H | H | Budget check before load; SSD layer streaming above budget; sequential runs; worker killed when macOS memory availability stays < 5%; separate memory figures | `runner._guard_memory`, `runner_util.run_worker`, `analysis.streaming` | `test_streamed_*` |
| R-19 | 9.3 | Disk exhaustion from experiments | M | M | Free-space check; disposable copies cleaned; max storage policy | `surgery._guard_disk`, policy | — |
| R-20 | 10 | Unknown architecture silently pruned | M | H | Generic adapter is inspection-only | `adapters.registry` | `test_unknown_is_inspection_only` |
| R-21 | 11 | Non-standard serialization / malformed headers | M | M | Header validation, missing-index tolerance, tied-weight detection | `safetensors_io.read_header` | `test_malformed_header` |
| R-22 | 12 | Interrupted export leaves broken checkpoint | M | H | Private staging, staged verification and policy checks, atomic rename. A retry gets new staging. | `experiments.runner.export` | `test_export_checks_staged_checkpoint_before_publish` |
| R-23 | 13 | Single benchmark masks capability loss | H | M | Multi-category fingerprint, relevant categories only, consistent sampling (greedy) | `fingerprint` | — |
| R-24 | 14 | Autonomous optimizer chooses misleading configuration | M | H | Explicit policy; experiments on copies; approval required | `policy`, NN-15 | — |
| R-25 | 15 | Malicious checkpoints / remote code | L | H | No `trust_remote_code`, no import of repo `*.py`, header bounds checking, offline default | `checkpoint`, `safetensors_io` | unit test |
| R-26 | 15 | Data leakage / unwanted network | L | H | Local-only data; no network calls except explicit download | — | code review |
| R-27 | 15 | License violation on redistribution | M | M | License recorded in report + reminder | `report` | — |
| R-28 | 16 | UI presents uncertain recommendation as guaranteed | M | H | Every value badge-labelled with evidence; "why recommended" text; review screen before execution | web UI | manual |
