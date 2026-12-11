# 03 — Requirements

IDs are referenced from code comments, tests and the risk register.

## Non-negotiable requirements (from §20 of the risk assessment)

| ID | Requirement | Enforced in |
|---|---|---|
| NN-01 | Never overwrite the original checkpoint | `execution.surgery._guard_paths` (output may not equal, contain, or be inside the source) |
| NN-02 | Never execute unsupported structural transformations | `adapters` op status + `planning.compat.validate` (unsupported/inspection-only blocks) |
| NN-03 | Never report theoretical savings as measured | `evidence.Labelled` on every reported value; UI badges |
| NN-04 | Never claim quality preservation without evaluation | `planning.policy.verdict` returns `unknown` without measured fingerprint |
| NN-05 | Never use calibration data as the sole quality benchmark | separate `data/calibration` vs `data/holdout`; fingerprint loader refuses calibration files |
| NN-06 | Never assume fewer params ⇒ faster | speed shown as `theoretical` upper bound until `benchmark` measures it |
| NN-07 | Never assume disk-fit ⇒ memory-fit | estimator reports load / runtime / KV / calibration memory separately |
| NN-08 | Never silently change tokenizer or vocabulary | vocabulary ops are inspection-only; tokenizer files copied byte-exact and hashed |
| NN-09 | Never combine transformations without validating their interaction | `compat.requires_joint_validation` blocks production export without a joint experiment |
| NN-10 | Publish checkpoints only after staged verification and a policy verdict | private staging, pre-publication checks, recorded override if applicable, atomic rename |
| NN-11 | Always maintain experiment provenance | manifest.json + SQLite store |
| NN-12 | Always support rollback to the original | original untouched; manifest records source fingerprint and path |
| NN-13 | Always identify architecture-specific limitations | adapter `limitations` surfaced in report and opportunities |
| NN-14 | Always disclose untested capabilities | report section `untested_capabilities` derived from eval profile vs. model modalities |
| NN-15 | Always require explicit authorization before production export | `export(..., approved=True)` required; CLI confirmation / `--yes`; UI typed confirmation |

## Functional requirements

| ID | Requirement |
|---|---|
| FR-01 | Inspect any safetensors checkpoint: architecture, family, params, layers, attention, experts, dims, norms, RoPE, vocab, quantization, tied weights, auxiliary/multimodal components, files, shapes |
| FR-02 | Discover opportunities in 12 categories (layers, MoE, attention, MLP, embeddings, normalization, positional, quantization, vocabulary, auxiliary, multimodal, storage) with status supported / experimental / inspection-only / unsupported |
| FR-03 | For every opportunity show: affected tensors, estimated savings, runtime impact, memory implications, risk class, evidence class, compatibility, dependencies, reversibility, required validation |
| FR-04 | Plan builder: user selects individual components or groups (specific layers, expert ratio, MLP ratio, quant bits/group size, drop MTP, drop multimodal) |
| FR-05 | Estimator: exact checkpoint bytes, params, active bytes/token, KV cache by context length, load/runtime/calibration memory, temp disk, theoretical decode tok/s |
| FR-06 | Importance: static proxies (weight norms) and calibration (layer block influence, REAP-style expert score, router frequency, MLP channel activation) |
| FR-07 | Calibration profiles documented with source, version, samples, tokens, task/language/modality distribution, sampling method |
| FR-08 | Workload profiles (general, coding, reasoning, multilingual, long-context, vision, audio) weight calibration and evaluation |
| FR-09 | Optimization policy: max quality regression, max checkpoint size, max memory, min category scores, min tok/s, max experiment time, max storage |
| FR-10 | Optimizer: candidate generation, theoretical Pareto frontier, measured Pareto frontier, recommendation with reasons |
| FR-11 | Shadow experiments on disposable copies, sequential, resource-guarded |
| FR-12 | Capability fingerprint: per-category held-out perplexity, KL divergence vs. baseline, deterministic task probes |
| FR-13 | Benchmarks: load time, TTFT, prompt tok/s, generation tok/s, peak memory |
| FR-14 | Regression diagnosis: attribute a regression to the responsible operation via single-op and cumulative checkpoints |
| FR-15 | Production export: approval, transactional write, verify (headers, shapes, config, reload, generate), fingerprint vs. policy |
| FR-16 | Reports (JSON + HTML) with all §18 fields |
| FR-17 | Interfaces: CLI (inspect, report, plan, optimize, analyze, experiment, diagnose, export, verify, serve, wizard) and local browser dashboard |
| FR-18 | KV-group attention pruning that keeps the GQA ratio, slices per-projection q/k norms, and is blocked where mlx-lm derives head_dim |
| FR-19 | Expert merging into the most similar kept expert (router cosine), usage-weighted, MLX-compatible re-quantization |
| FR-20 | Vocabulary trimming for byte-level BPE with merge closure, consistent id remap everywhere, round-trip verification, vocab_map.json |
| FR-21 | Image calibration through mlx-vlm; expert pruning on multimodal models blocked unless images were calibrated or text-only is acknowledged |
| FR-22 | SSD layer streaming for calibration, held-out evaluation and load checks on checkpoints larger than memory |
| FR-23 | LoRA healing on calibration data (never holdout), fused before quantization |
| FR-24 | Mixed-precision quantization recipes (mixed_2_6, 3_4, 3_6, 4_6) with per-tensor size estimates |
| FR-25 | Energy per token via powermetrics when passwordless sudo exists, otherwise `unknown` |
| FR-26 | Persistent, resumable jobs; launchd service; memory-pressure kill switch for workers |

## Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-01 | Inspection RAM < 200 MB regardless of model size |
| NFR-02 | Structural surgery peak RAM ≈ one copy buffer (64 MB) + header |
| NFR-03 | Core inspection/planning has no ML-framework dependency |
| NFR-04 | Works offline; network only on explicit `download` |
| NFR-05 | Memory budget enforced before calibration / experiments |
| NFR-06 | Disk-space check before any write |
| NFR-07 | All outputs reproducible from the experiment DB row |
