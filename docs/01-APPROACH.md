# 01 — Final Approach

**Product:** SnugLLM: a universal MLX model inspection, optimization and pruning laboratory.
**Initial target:** Apple Silicon Macs with limited unified memory.
**Backends:** Apple MLX / MLX-LM (optional at install time; inspection works without them).

## 1. Objective

> Maximum **verified** compression under explicit quality, memory, performance and compatibility constraints.

An optimization is successful **only** when measured results satisfy the user's declared policy.
Reducing parameters, checkpoint size or memory is not success on its own. When the choice is between a
slightly larger model with proven capability and a much smaller unproven one, the tool prefers the
larger model.

## 2. Sources this plan consolidates

| Source | Content |
|---|---|
| Original design discussion | Qwen4-35B-A3B / Inkling-Small analysis, 36 GB constraints, REAP expert scoring, 6 analysis engines, pruning planner UI, tech stack |
| User risk assessment (sections 1–21 + additional recommendations) | Risks, limitations, mitigations, non-negotiable requirements, roadmap. Every item is traced in `04-RISK-REGISTER.md` and `03-REQUIREMENTS.md` |

## 3. Guiding principles

1. **Inspect before you modify.** Discovery runs read-only by parsing safetensors headers and `config.json`.
   No destructive action is offered until architecture discovery and adapter compatibility checks finish.
2. **Three separate modes:**
   - **Inspect:** read-only.
   - **Experiment:** disposable copies inside the workspace, measured and recorded.
   - **Production export:** needs explicit approval, is transactional, and is verified.
3. **Originals are read-only forever.** Each operation writes a new checkpoint. Inputs get fingerprints,
   and the full transformation history is recorded in a manifest and the experiment database.
4. **Every number is labelled with where it came from.** Evidence classes:
   `theoretical` → `heuristic` → `calibration` → `measured` → `verified`.
   Unknown values stay unknown. No made-up quality percentages.
5. **Adapters, not guesses.** An operation is `supported` only for architectures it has been validated on.
   Otherwise it is `experimental`, `inspection-only` or `unsupported`. Unknown models fall back to
   inspection only and are never pruned with a generic method.
6. **Combined operations must be validated together.** A compatibility graph puts operations in order and
   flags combinations that need a joint experiment.
7. **Workload-driven.** The user declares a workload profile (coding, reasoning, multilingual, long-context,
   multimodal, …). That profile drives both the calibration data and the evaluation weighting.
8. **Offline and safe by default.** No downloads without explicit consent, no remote code execution,
   and model files are treated as untrusted input.

## 4. End-to-end pipeline (18 steps)

| # | Step | Module | Mode | Evidence produced |
|---|---|---|---|---|
| 1 | Discover model, fingerprint inputs | `io.checkpoint`, `io.integrity` | Inspect | — |
| 2 | Build architecture graph | `discovery.architecture` | Inspect | theoretical |
| 3 | Find every opportunity | `planning.opportunities` | Inspect | theoretical |
| 4 | Classify compatibility using the adapter | `adapters.registry` | Inspect | — |
| 5 | Collect calibration statistics | `analysis.calibration`, `analysis.importance` | Experiment | calibration |
| 6 | Rank candidate transformations | `analysis.importance` | Experiment | heuristic / calibration |
| 7 | Estimate theoretical savings | `planning.estimator` | Inspect | theoretical |
| 8 | Generate candidate plans | `planning.optimizer` | Inspect | theoretical / heuristic |
| 9 | Test candidates on disposable copies | `experiments.runner` | Experiment | measured |
| 10 | Measure quality changes (capability fingerprint) | `evaluation.fingerprint` | Experiment | measured |
| 11 | Measure memory and speed | `evaluation.benchmark` | Experiment | measured |
| 12 | Compare configurations | `experiments.store` | Experiment | measured |
| 13 | Build Pareto frontier (measured) | `planning.optimizer` | Experiment | measured |
| 14 | Recommend under policy | `planning.policy` | Experiment | measured |
| 15 | Request user approval | CLI / dashboard | — | — |
| 16 | Execute final plan transactionally | `execution.surgery`, `execution.quantize` | Production | — |
| 17 | Verify final checkpoint (reload, shapes, fingerprint) | `execution.verify` | Production | verified |
| 18 | Produce auditable report | `reporting.report` | Production | — |

## 5. What the user sees first: "What can I safely remove?"

Before anything is modified, the dashboard and the CLI `report` command show:

- The architecture summary and per-layer map (attention type, dense or MoE, bytes).
- Every opportunity, with its status, affected tensors, possible savings, dependencies, reversibility
  and required validation.
- Hardware fit: checkpoint size, load memory, runtime memory, KV cache, calibration memory and working
  disk space, each calculated separately.
- Recommended plans with the reason for each recommendation and its evidence class.

## 6. Scope decisions for v0.1 (this repository)

| Area | v0.1 status |
|---|---|
| Inspection of any safetensors checkpoint (dense / MoE / hybrid / multimodal / MTP) | Implemented |
| Layer pruning | Implemented. Supported on validated dense and MoE families; hybrid stacks are experimental and removed in whole groups |
| MoE expert pruning (REAP-style calibration, static proxy fallback) | Implemented. DeepSeek group-limited routing is blocked |
| MLP neuron pruning (group-aligned, quantization-safe) | Implemented, experimental |
| Quantization (2/3/4/5/6/8-bit, affine) | Implemented through mlx-lm |
| MTP / multimodal component removal | Implemented. MTP is supported; multimodal is experimental |
| Attention head pruning, vocabulary reduction, expert merging | Inspection only (reported, never executed) |
| Capability fingerprinting, regression diagnosis, shadow experiments, experiment DB | Implemented |
| Native desktop shell | Deferred. v0.1 ships a local browser dashboard plus CLI |

## 7. Definition of done for any optimization

1. The output was written transactionally (`*.partial` → atomic rename) and its headers were re-read.
2. Every tensor shape matches the expected transformation and `config.json` is consistent with the weights.
3. The model loads with its intended runtime (mlx-lm) and generates text.
4. The capability fingerprint was measured on **held-out** data (never calibration data) and meets the policy.
5. The report lists measured vs. estimated values, rejected transformations and untested capabilities.
