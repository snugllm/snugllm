# Architecture Decision Records

## ADR-001 — Byte-range safetensors surgery instead of framework load/save
**Decision:** Structural edits parse headers and copy byte ranges.
**Why:** Memory stays independent of model size (it works on Inkling-sized checkpoints on a 36 GB Mac),
any dtype is preserved bit-exact (including packed quantized weights), and no ML framework is needed.
**Trade-off:** Only transformations expressible as dim-0 row selection or last-dim block selection are
possible. Others, such as merging, need numeric code paths.

## ADR-002 — MLX-LM as the reference runtime for validation and quantization
**Decision:** Verification, calibration, fingerprints and quantization use mlx-lm.
**Why:** It is the intended inference implementation, and "loads in the target runtime" is the
compatibility test that matters.

## ADR-003 — Adapter registry with validated families
**Decision:** An operation is `supported` only for families with passing end-to-end tests. Recognized
structure in other families is `experimental`, and unknown models are inspection-only.

## ADR-004 — Risk classes, not quality percentages
**Decision:** Before measurement the tool shows `Low/Moderate/High/Severe` plus evidence and confidence.
An internal score is used only for ranking.
**Why:** Section 6 of the risk assessment forbids made-up confidence percentages.

## ADR-005 — Local browser dashboard before a native shell
**Decision:** v0.1 ships a stdlib HTTP server with a single-page UI, and a PySide6/SwiftUI shell
follows in Phase 8.
**Why:** No extra dependencies, it can be used immediately, and the same JSON API can serve a future
native app.

## ADR-006 — SQLite experiment database
**Decision:** Provenance is stored in `~/.snugllm/experiments.db`.
**Why:** It is reproducible, queryable and has zero setup.
