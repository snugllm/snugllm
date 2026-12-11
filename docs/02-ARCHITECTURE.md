# 02 — Architecture

## 1. Package layout

```
SnugLLM/
├── README.md
├── pyproject.toml                    # core: numpy only; extra [mlx]: mlx, mlx-lm
├── docs/                             # approach, architecture, requirements, risks, evaluation, roadmap, UI, ADRs
├── data/
│   ├── calibration/<category>.txt    # used ONLY for importance measurement
│   └── holdout/<category>.jsonl      # used ONLY for evaluation (never for pruning decisions)
├── src/snugllm/
│   ├── evidence.py                   # Evidence classes, Confidence, Labelled values
│   ├── config.py                     # workspace paths, defaults
│   ├── io/
│   │   ├── safetensors_io.py         # header parsing, byte-range streaming writer, numpy decode/dequant
│   │   ├── checkpoint.py             # Checkpoint: config, tensors, quantization, logical params
│   │   └── integrity.py              # structural + content fingerprints (sha256)
│   ├── discovery/
│   │   ├── architecture.py           # architecture graph: layers, experts, routers, attention, components
│   │   └── hardware.py               # chip, unified memory, bandwidth, disk
│   ├── adapters/
│   │   ├── base.py                   # Adapter contract: families, op status, config rewrites, validators
│   │   ├── families.py               # dense / MoE / hybrid / generic adapters
│   │   └── registry.py               # model_type → adapter; unknown → GenericAdapter (inspection-only)
│   ├── planning/
│   │   ├── opportunities.py          # 12 categories, status per adapter
│   │   ├── plan.py                   # Plan model
│   │   ├── compat.py                 # transformation compatibility / dependency graph
│   │   ├── estimator.py              # exact byte math, memory, KV cache, speed upper bound, risk class
│   │   ├── policy.py                 # OptimizationPolicy (user constraints) + evaluation against measurements
│   │   └── optimizer.py              # candidate generation, theoretical + measured Pareto frontier
│   ├── analysis/
│   │   ├── calibration.py            # calibration profiles (documented manifests), workload profiles
│   │   ├── importance.py             # static + calibration: layer influence, REAP experts, MLP channels, KV groups;
│   │   │                             #   image calibration via mlx-vlm; class-patched probes
│   │   └── streaming.py              # SSD layer streaming for checkpoints larger than memory
│   ├── execution/
│   │   ├── surgery.py                # structural transformations, transactional export, manifest
│   │   ├── merge.py                  # expert merging (router-similarity, numpy re-quantization)
│   │   ├── vocab.py                  # vocabulary trimming + tokenizer surgery
│   │   ├── quantize.py               # mlx-lm (mixed-precision) quantization and LoRA healing
│   │   ├── worker.py / runner_util.py# isolated MLX subprocess + memory-pressure monitor
│   │   └── verify.py                 # reopen, shape/config checks, runtime (or streamed) load test
│   ├── evaluation/
│   │   ├── fingerprint.py            # capability fingerprint: per-category held-out PPL, KL, task probes
│   │   ├── benchmark.py              # TTFT, prompt tok/s, generation tok/s, peak memory, load time
│   │   └── diagnosis.py              # regression attribution across single-op / cumulative checkpoints
│   ├── experiments/
│   │   ├── store.py                  # SQLite experiment database (reproducible provenance)
│   │   └── runner.py                 # shadow experiments on disposable copies, policy gating
│   ├── reporting/report.py           # JSON + HTML auditable reports
│   ├── jobs.py                       # persistent, resumable jobs (SQLite)
│   ├── service.py                    # launchd agent for the dashboard
│   ├── demo.py                       # synthetic checkpoints for 13 families (tests / demos)
│   ├── server/app.py + web/          # local dashboard (stdlib HTTP, JSON API, background jobs)
│   └── cli.py                        # `snugllm` command + interactive wizard
└── tests/                            # synthetic dense + MoE checkpoints, end-to-end load tests
```

## 2. Data flow

```
model dir ──► io.checkpoint ──► discovery.architecture ──► adapters.registry
                                     │                         │ (op status, rewrites)
                                     ▼                         ▼
                           planning.opportunities ◄────── compat graph
                                     │
          analysis.importance ◄──────┤ (optional, MLX calibration on calibration/ data)
                                     ▼
                planning.estimator ──► planning.optimizer (theoretical Pareto)
                                     │
                                     ▼
       experiments.runner ──► execution.surgery (+quantize) ──► execution.verify
               │                                                      │
               ├──► evaluation.fingerprint (holdout/) ◄───────────────┘
               ├──► evaluation.benchmark
               └──► experiments.store (SQLite) ──► planning.policy ──► measured Pareto
                                     │
                     user approval ──► production export ──► verify ──► reporting.report
```

## 3. Key components

### 3.1 Streaming safetensors engine
- It reads only the JSON header of each shard. Inspecting a 276B-parameter checkpoint uses a few MB of RAM.
- Surgery copies **byte ranges**: drop a tensor, select rows on dim 0 (experts, routers, MLP rows), or select
  column blocks on the last dim (MLP `down_proj`, group-aligned for packed quantized weights).
  Every dtype works, including packed `uint32` MLX quantization, and the bits are never re-encoded.
- Peak RAM during structural surgery is one 64 MB copy buffer, independent of model size.

### 3.2 Adapter registry
Each adapter declares:
`families`, `validated_families`, tensor patterns, per-operation status, config rewrite rules (layer
re-indexing, `num_experts`, `intermediate_size`, `layer_types`, `mlp_only_layers`), blocking constraints
(e.g. `decoder_sparse_step > 1`, DeepSeek `n_group > 1`, `first_k_dense_replace`), and validators.
Status rule: an operation is `supported` only if `model_type ∈ validated_families`. If the structure is
recognized but the family has not been validated, the operation is `experimental`. If it can only be
read, it is `inspection-only`. If it can't be identified at all, it is `unsupported`.

### 3.3 Compatibility graph
The graph has nodes `drop_mtp`, `drop_multimodal`, `layers`, `experts`, `mlp_neurons` and `quantization`.
- **Order edges.** Component drops run first, then layers, then experts, then MLP, then quantization.
  Quantization is always last, which follows the design conversation.
- **Requirement edges.** `quantization` requires mlx-lm. Calibration-ranked selection requires mlx.
- **Interaction flags.** Any plan with ≥2 lossy operations is marked `requires_joint_validation`.
  It cannot be exported to production without a measured joint experiment.
- **Conflicts.** For example, `mlp_neurons` on a quantized source requires group-aligned blocks, and
  `experts` is invalid if the remaining experts would be fewer than 2 × top-k.

### 3.4 Experiment database (SQLite, `~/.snugllm/experiments.db`)
| Table | Contents |
|---|---|
| `models` | structural fingerprint, path, model_type, size, license |
| `experiments` | id, model fp, plan JSON, mode, status, output path + fingerprint, estimate JSON, measurements JSON, policy verdict, timestamps |
| `fingerprints` | model fp × eval profile → capability fingerprint JSON |
| `importance` | model fp × calibration profile → importance JSON |

Each row is reproducible because it records the plan, the calibration profile manifest, the evaluation
profile, the tool version and the input fingerprints.

### 3.5 Memory design for 36 GB
- Inspection and structural surgery stream data, so neither ever loads the full model.
- Calibration runs one model at a time with lazy weights. The tool refuses to start if estimated load
  memory exceeds the policy budget (default: unified memory minus max(6 GB, 20%)).
- The tool reports six numbers separately: checkpoint size, load memory, runtime memory, KV cache,
  calibration memory and temporary disk.
- Experiments run one after another, and disposable copies are cleaned up unless the user keeps them.

### 3.6 Security
- Model resolution runs with `local_files_only=True`. Downloads need the explicit `download` command.
- The tool never uses `trust_remote_code`, and it never imports `*.py` files shipped with a checkpoint
  (their presence is reported).
- Before parsing, it checks headers: header size bounds, offset monotonicity and that offsets fall inside
  the file.
- Calibration and evaluation data stay local, and the tool makes no network calls during analysis.
- License info (README front-matter `license:`, config) is recorded in every report, with a reminder to
  review it before redistributing.
