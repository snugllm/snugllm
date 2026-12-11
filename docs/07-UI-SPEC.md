# 07 — UI Specification (local dashboard)

The dashboard is a single-page app served by `snugllm serve` (default `http://127.0.0.1:8765`),
built only on the Python standard library.

## Screens / panels

1. **Model & hardware bar**
   - Contains the model path input (local directory or cached Hugging Face id) and the Inspect button.
   - Shows chip, unified memory, usable budget, free disk and bandwidth.
2. **Model Intelligence Dashboard** (cards)
   - Cards: parameters, checkpoint size, architecture kind, layers, experts (top-k), quantization,
     adapter + validation status, license.
3. **Architecture explorer**
   - Shows one cell per layer, colour-coded by attention type (full / sliding / linear) with an MoE marker.
   - Hovering a cell shows its bytes and importance score (when available).
   - Cells selected for removal are highlighted.
4. **"What can I safely remove?" report**
   - Shows the opportunity table: category, operation, status badge, component size, max savings,
     risk notes, affects, reversibility and required validation.
   - Inspection-only and unsupported rows are visible but cannot be selected.
5. **Importance analysis**
   - Lets the user pick a workload profile and run calibration as a background job with progress.
   - Shows charts of layer influence and expert score distribution, each with an evidence badge.
6. **Pruning planner**
   - Controls: layer count with auto-select (or click cells), expert reduction slider, MLP reduction
     slider, quantization radio (keep/8/6/5/4/3/2), group size, drop MTP, drop multimodal, and
     context length for the KV estimate.
   - A live estimate panel shows: size before and after, savings, active bytes per token, load and
     runtime memory, KV cache, fit badge, theoretical tok/s, risk class with confidence, warnings,
     blocking errors, and the compatibility-graph execution order.
7. **Optimizer**
   - Inputs: goal (max reduction / balanced / quality), memory budget and risk tolerance.
   - Shows the theoretical Pareto table with a "Use this plan" button and the reason for the recommendation.
8. **Policy & experiments**
   - Policy form. "Run experiment" creates a disposable copy, verifies it, fingerprints it, benchmarks
     it and records the result.
   - The experiment table shows the verdict per experiment, and a diagnosis button appears for failures.
9. **Production export**
   - Available only for an experiment with verdict `pass`, or with an explicit override confirmation.
   - The user must type the model name to approve. Then the tool runs export → verify → report link.

Every number is shown with an evidence badge: `theoretical`, `heuristic`, `calibration`, `measured`
or `verified`.
