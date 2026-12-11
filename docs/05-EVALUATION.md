# 05 — Calibration, Evaluation & Evidence

## 1. Evidence classes (shown on every value)

| Class | Meaning | Example |
|---|---|---|
| `theoretical` | Exact arithmetic from shapes/config, or a physical bound | checkpoint bytes, KV cache, bandwidth-bound tok/s |
| `heuristic` | Rule-of-thumb or literature prior, no model-specific data | "deep-middle layers are usually redundant", weight-norm expert proxy |
| `calibration` | Derived from running the model on calibration data | REAP expert scores, block influence |
| `measured` | Measured on a disposable experiment checkpoint with held-out data | holdout PPL delta, measured tok/s |
| `verified` | Measured again on the final exported checkpoint after reload | final report values |

Confidence is attached to quality conclusions only:
**High** = verified on representative held-out evaluation · **Medium** = calibration + limited validation ·
**Low** = heuristic · **Unknown** = insufficient evidence. No percentages.

## 2. Calibration profiles (`data/calibration/`)

Each profile has a manifest (`analysis.calibration.Profile`) that records: name, version, source, sample count,
token count, per-category distribution, language list, modality list, context-length distribution,
sampling method (stratified by category, fixed seed), and a content hash.

Built-in categories: `general`, `code`, `math`, `reasoning`, `multilingual`, `long_context`.
Users can add `--calibration-file my.txt` or a directory per category. Workload profiles weight the categories:

| Workload | Weights |
|---|---|
| general | general 0.4, reasoning 0.2, code 0.1, math 0.1, multilingual 0.1, long_context 0.1 |
| coding | code 0.6, reasoning 0.2, general 0.1, math 0.1 |
| reasoning | math 0.35, reasoning 0.35, general 0.15, code 0.15 |
| multilingual | multilingual 0.6, general 0.3, reasoning 0.1 |
| long_context | long_context 0.6, general 0.2, reasoning 0.2 |

If the model has vision or audio components and the profile is text-only, the tool **warns** and
blocks expert pruning by default. Text-only calibration can remove experts that the other
modalities depend on (risk R-13).

## 3. Holdout evaluation

The 30 bundled records in `data/holdout/` are a smoke suite. For production, collect examples from the intended
workload and supply their directory with `--holdout-dir` or the dashboard's **Held-out JSONL directory** field.
Use the same data and policy for experiment and export. Supported filenames are `general.jsonl`, `code.jsonl`,
`math.jsonl`, `reasoning.jsonl`, `multilingual.jsonl`, and `long_context.jsonl`. Only categories weighted by
the selected workload are evaluated.

Each line is either `{"text":"A representative document excerpt"}` for scoring or
`{"prompt":"A representative task","expect":["acceptable answer"]}` for a greedy generation probe.
The loader counts each repeated input once per category and rejects exact overlaps with bundled calibration.
Keep your own holdout separate from any custom data used to choose pruning, trim the vocabulary, or train.

Custom probes can also request structured responses, code, image understanding, or long-context retrieval.
Use a category selected by the workload. These examples are individual JSONL records.

```jsonl
{"kind":"json","prompt":"Return JSON with boolean key ok set to true.","expect":{"ok":true}}
{"kind":"tool","prompt":"Return the JSON call to lookup using id 42, with fields name and arguments.","expect":{"name":"lookup","arguments":{"id":42}}}
{"kind":"code","prompt":"Write a single Python function clamp(n,lo,hi) with one return expression.","function":"clamp","cases":[{"args":[-2,0,3],"expect":0},{"args":[2,0,3],"expect":2},{"args":[8,0,3],"expect":3}]}
{"kind":"vision","prompt":"What color is the traffic light in the image?","image":"images/light.jpg","expect":["green"]}
```

For `long_context`, include the complete document and question in `prompt` and set `min_prompt_tokens`
to the context length the task should exercise. The runtime must report at least that many prompt tokens
for the result to count. Image paths are relative to the holdout folder. PNG, JPEG, and WebP fixtures
are supported on checkpoints with an image-capable evaluation runtime. Image digests are part of the
holdout identity.

Tool probes check emitted JSON call shape and argument values. Native tool-call protocol needs a deployment
runtime test. Code probes interpret a bounded Python expression over the supplied cases. The function body
may contain one return expression using values, arithmetic, comparisons, indexing, lists, and conditional
expressions.

The policy file can set `holdout_max_tokens` (512 by default), `min_holdout_texts` (5), and
`min_holdout_probes` (3). Counts are per weighted category and apply when the associated metric is enabled.
The text-scoring token cap is separate from the complete prompt used by a long-context generation probe.

## 4. Capability fingerprint

To audit two existing standalone checkpoints, run:

```bash
snugllm compare /path/to/original /path/to/modified \
  --workload coding --holdout-dir /path/to/holdout --context 8192 --budget-gb 38.4
```

The same comparison is available from **Experiments** in the dashboard after inspecting the original
and entering the modified checkpoint directory. The command writes HTML and JSON reports for both
passing and failing comparisons. Run a coding suite for coding-heavy use or a general suite for all
six text categories. Add typed probes to the applicable category files to include structured output,
tool-call outputs, vision, bounded coding exercises, or long-context retrieval. The candidate must
pass the typed fixtures and the paired measurements must be available for a passing verdict.
Benchmarks repeat each prompt length and reserve generation tokens within the requested primary context.
The two checkpoints are benchmarked during the same comparison run. If tokenizer hashes differ, the
report marks token-level deltas unavailable and retains task outcomes and measured performance.

For each relevant category the fingerprint records:

| Metric | Definition |
|---|---|
| `ppl` | held-out perplexity |
| `ppl_delta_pct` | relative change vs. baseline |
| `kl` | mean token KL(baseline ‖ candidate) on the same held-out texts (baseline logits cached as top-k) |
| `top1_agreement` | fraction of positions where argmax matches baseline |
| `probe_pass_rate` | proportion of evaluated generation probes that pass their fixture |

Baseline reuse is keyed by checkpoint content, holdout content, token limit, and streaming mode. The
report includes the holdout digest and the number of samples actually evaluated per category. KL and top-1
need matching token IDs. If vocabulary changes make scores incomparable, those text comparisons are unknown.
SSD-streamed evaluation scores texts. Required generation probes or benchmarks with missing results remain unknown.
Probe comparisons count the same fixture on both checkpoints. Results report attempted and paired coverage,
unavailable fixtures, and baseline-to-candidate regressions by probe kind.

## Interactive benchmark

The default benchmark loads each checkpoint once and makes three independent greedy requests at each target
prompt length of 128, 512, and 2048 tokens. It records actual prompt and generated token counts, time to first
token, prompt processing and decode throughput, and peak allocated memory. Each measured range reports its
median, minimum, maximum, population standard deviation, and sample count. Requested lengths that exceed the
checkpoint limit are skipped. An observation more than 5% from its target (with a two-token minimum tolerance)
remains visible but is excluded from that context's summary.

The primary context is 512 tokens by default. The policy's scalar decode throughput uses that context's
median and remains unknown if no run there reported matching throughput. Peak memory uses the largest
observed allocation across loading and all completed requests.

## 5. Policy verdict

`planning.policy.OptimizationPolicy` constraints (all optional):

- `max_ppl_increase_pct` (per category, weighted by workload), `max_kl`, `min_top1_agreement`
- `min_probe_pass_ratio` (vs. baseline)
- `max_checkpoint_gb`, `max_runtime_memory_gb`, `min_decode_tps`
- `max_experiment_minutes`, `max_storage_gb`, `require_approval` (always true for production)

Possible verdicts:
- `pass` — all constraints met, with measured evidence.
- `fail` — lists each violated constraint.
- `unknown` — required measurements are missing. Without measurement the verdict is never `pass`.

Export checks that the passing experiment used the same source contents, pruning selection, policy, and
holdout data. Experiments created before build provenance was recorded must be rerun to qualify.
The staged checkpoint is measured again before it is published. A failed or unknown final verdict requires
an explicit override, and the manifest records the reason.
If the process is killed during staging, an unpublished `.snugllm-*` directory can remain beside the
destination. A retry uses a fresh directory.

## 6. Benchmarks

The benchmark uses the same prompt, sampling (greedy), context length and max tokens for every
candidate. It measures load seconds, TTFT, prompt tok/s, generation tok/s and peak memory
(`mx.get_peak_memory`). Energy is not measured in v0.1 and is reported as `unknown`.

## 7. Regression diagnosis

When a combined plan fails the policy:

1. Build single-operation checkpoints (each operation alone) and cumulative checkpoints, in the order
   set by the compatibility graph.
2. Fingerprint each one.
3. Attribute the regression to the operation with the largest marginal delta in the failing category.
   Interaction is reported when the combined delta exceeds the sum of the single-operation deltas.
