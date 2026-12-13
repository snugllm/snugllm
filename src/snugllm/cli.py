"""`snugllm` command line interface (FR-17)."""
from __future__ import annotations

import argparse
import json
import re
import sys

GiB = 2**30


def _say(*parts, sep: str = " ", end: str = "\n") -> None:
    sys.stdout.write(sep.join(str(p) for p in parts) + end)


BADGE = {"supported": "✅ supported", "experimental": "🧪 experimental", "inspection-only": "🔍 inspection-only",
         "unsupported": "⛔ unsupported", "not-applicable": "·  n/a"}


def gb(x) -> str:
    if isinstance(x, dict):
        x = x.get("value")
    return f"{x / GiB:.2f} GB" if isinstance(x, (int, float)) else "unknown"


def _progress(f: float, msg: str) -> None:
    sys.stderr.write(f"\r[{'#' * int(f * 30):<30}] {f * 100:5.1f}%  {msg[:70]:<70}")
    sys.stderr.flush()
    if f >= 1:
        sys.stderr.write("\n")


def _plan_from_args(a) -> tuple[dict, int | None]:
    plan = json.load(open(a.plan_file, encoding="utf-8")) if getattr(a, "plan_file", None) else {}
    if a.remove_layers:
        plan["remove_layers"] = [int(x) for x in a.remove_layers.split(",") if x.strip()]
    if a.experts is not None:
        plan["expert_prune_ratio"] = a.experts
    if a.mlp is not None:
        plan["mlp_prune_ratio"] = a.mlp
    if a.quant is not None:
        plan["quant_bits"] = a.quant
    if getattr(a, "kv_groups", None) is not None:
        plan["attn_group_prune_ratio"] = a.kv_groups
    if getattr(a, "merge_experts", False):
        plan["merge_experts"] = True
    if getattr(a, "vocab_corpus", None):
        plan["vocab_corpus"] = a.vocab_corpus
    if getattr(a, "heal", None):
        plan["heal_steps"] = a.heal
    if getattr(a, "allow_text_only", False):
        plan["allow_text_only_multimodal"] = True
    if getattr(a, "quant_recipe", None):
        plan["quant_recipe"] = a.quant_recipe
    if a.group_size:
        plan["quant_group_size"] = a.group_size
    if a.drop_mtp:
        plan["drop_mtp"] = True
    if a.drop_multimodal:
        plan["drop_multimodal"] = True
    if a.context:
        plan["context_length"] = a.context
    return plan, a.layers


def _policy_from_args(a) -> dict:
    pol = json.load(open(a.policy_file, encoding="utf-8")) if getattr(a, "policy_file", None) else {}
    if getattr(a, "workload", None):
        pol["workload"] = a.workload
    if getattr(a, "budget_gb", None):
        pol["max_runtime_memory_gb"] = a.budget_gb
    if getattr(a, "max_risk", None):
        pol["max_risk_class"] = a.max_risk
    if getattr(a, "holdout_dir", None):
        pol["holdout_dir"] = a.holdout_dir
    return pol


# ------------------------------------------------------------------ printers
def print_inspect(d: dict) -> None:
    if d.get("gguf_metadata"):
        g = d["gguf_metadata"]
        _say(f"\n{g['name']}  [read from {g['reported_by']}]")
        for key, value in g["fields"]:
            _say(f"    {key}: {value}")
        _say("    GGUF models can be inspected only. Pruning needs a safetensors checkpoint "
             "(search with --format safetensors or mlx).")
        return
    metadata = d.get("ollama_metadata")
    if metadata:
        _say(f"\n🩺  {d['model']['name']}  [{metadata['reported_by']}]")
        for key, value in metadata.items():
            if key != "reported_by":
                value = ", ".join(value) if isinstance(value, list) else value
                _say(f"    {key.replace('_', ' ')}: {value if value else 'unknown'}")
        _say("    Tensor operations require a standalone checkpoint and a compatible adapter.")
        return
    m, a, hw = d["model"], d["architecture"], d["hardware"]
    ollama = m.get("source") == "ollama"
    _say(f"\n🩺  {m['name']}   [{m['fingerprint']}]")
    _say(f"    path: {m['path']}")
    _say(f"    type: {a['model_type']}  kind: {', '.join(a['kind'])}  adapter: {d['adapter']['name']}"
          f"{' (validated)' if d['adapter']['validated'] else ''}")
    reported = m.get("reported") or {}
    params = reported.get("parameters")
    count = "params (Ollama)" if params else "stored tensor elements" if ollama else "params"
    number = f"{params / 1e9:.3f} B" if isinstance(params, (int, float)) else params or f"{a['total_params'] / 1e9:.3f} B"
    _say(f"    {count}: {number}   checkpoint: {gb(a['total_bytes'])}   files: {a['num_files']}")
    _say(f"    layers: {a['num_layers']}  pattern: {a['layer_pattern'][:80]}")
    if a["num_experts"]:
        _say(f"    experts: {a['num_experts']} routed, top-{a['experts_per_token']}")
    _say(f"    hidden {a['hidden_size']}  intermediate {a['intermediate_size']}  heads {a['num_attention_heads']}/"
          f"{a['num_kv_heads']} kv  head_dim {a['head_dim']}  vocab {a['vocab_size']}  tied {a['tied_embeddings']}")
    quantization = reported.get("quantization") or ("unknown" if ollama else a["quantization"] or "none (float)")
    _say(f"    quantization: {quantization}   license: {m['license'] or 'unknown'}")
    if m["custom_code_files"]:
        _say(f"    ⚠ custom code shipped (never executed): {', '.join(m['custom_code_files'])}")
    for n in a["notes"] + d["adapter"]["limitations"]:
        _say(f"    • {n}")
    _say(f"\n💻  {hw['chip']}  memory {gb(hw['memory_bytes'])} (usable {gb(hw['usable_bytes'])})  "
          f"free disk {gb(hw['free_disk_bytes'])}  bandwidth {hw['bandwidth_gbps'] or '?'} GB/s")
    mem = d["baseline_estimate"]["memory"]
    _say(f"    as-is: load {gb(mem['load_bytes'])}, runtime@8k {gb(mem['runtime_bytes'])}, "
          f"fits: {mem['fits_in_memory']['value']}  [theoretical]")


def print_report(d: dict) -> None:
    print_inspect(d)
    if d.get("ollama_metadata") or d.get("gguf_metadata"):
        return
    _say("\n🔎  What can I safely remove?  (sizes theoretical, exact from tensor shapes)\n")
    _say(f"    {'operation':<38}{'status':<22}{'component':>12}{'max saving':>12}  notes")
    for o in d["opportunities"]:
        note = (o["status_reason"] or "")[:70]
        _say(f"    {o['title'][:37]:<38}{BADGE.get(o['status'], o['status']):<22}{gb(o['component_bytes']):>12}"
              f"{gb(o['max_savings_bytes']):>12}  {note}")
    imp = d.get("importance")
    if imp:
        _say(f"\n    importance data: {imp['evidence']} ({imp['profile'].get('name', 'static')})")
    else:
        analyze = "analyze --static" if d["model"].get("source") == "ollama" else "analyze"
        _say(f"\n    importance data: none — run `snugllm {analyze}`")


def print_estimate(d: dict) -> None:
    e, c, p = d["estimate"], d["compat"], d["plan"]
    s, m, sp = e["sizes"], e["memory"], e["speed"]
    _say(f"\n📐  Plan: {p['name']}")
    if p["remove_layers"]:
        _say(f"    layers to remove: {p['remove_layers']}  (selection basis: {d.get('layer_selection_basis')})")
    _say(f"    execution order: {' → '.join(c['order']) or '—'}")
    _say(f"    checkpoint: {gb(s['original_checkpoint_bytes'])} → {gb(s['final_checkpoint_bytes'])}  "
          f"(−{s['savings_pct']['value']}%)  params {s['original_params']['value'] / 1e9:.3f}B → "
          f"{s['final_params']['value'] / 1e9:.3f}B   [theoretical]")
    _say(f"    memory: load {gb(m['load_bytes'])}, KV {gb(m['kv_cache_bytes'])}, runtime {gb(m['runtime_bytes'])}, "
          f"calibration {gb(m['calibration_bytes'])}, temp disk {gb(m['temp_disk_bytes'])}, "
          f"fits: {m['fits_in_memory']['value']}   [theoretical]")
    tps, otps = sp["decode_tps_upper_bound"]["value"], sp["original_decode_tps_upper_bound"]["value"]
    if tps:
        _say(f"    decode upper bound: {otps} → {tps} tok/s   [theoretical bound — measure with `experiment`]")
    _say(f"    quality risk: {e['risk_class']}  (confidence: {e['risk_confidence']}; not a measured quality loss)")
    for it in e["risk_items"]:
        _say(f"      - {it['operation']}: {it['risk_class']} [{it['evidence']}] {it['rationale']}")
    for w in c["warnings"] + e["warnings"]:
        _say(f"    ⚠ {w}")
    for err in c["errors"] + e["errors"]:
        _say(f"    ⛔ {err}")
    if c["requires_joint_validation"]:
        _say("    ℹ requires a joint experiment before production export (NN-09)")


def print_experiment(row: dict) -> None:
    meas = row.get("measurements") or {}
    v = meas.get("verdict") or {}
    _say(f"\n🧪  experiment {row['id']}  status {row['status']}  verdict: {row.get('verdict', '?').upper()}")
    comp = meas.get("comparison") or {}
    for cat, dd in (comp.get("categories") or {}).items():
        _say(f"    {cat:<14} ppl {dd.get('baseline_ppl') or 0:8.2f} → {dd.get('candidate_ppl') or 0:8.2f} "
              f"({dd.get('ppl_delta_pct')}%)  KL {dd.get('kl')}  top1 {dd.get('top1_agreement')}  "
              f"probes {dd.get('baseline_probe_pass')} → {dd.get('candidate_probe_pass')}")
    if comp:
        _say(f"    weighted: {comp['weighted']}   [measured, held-out]")
    if meas.get("holdout"):
        _say(f"    holdout: {meas['holdout']['source']}, up to {meas['holdout']['max_tokens']} tokens per text")
    b, bb = meas.get("benchmark") or {}, meas.get("baseline_benchmark") or {}
    if b:
        _say(f"    speed: gen {bb.get('generation_tps')} → {b.get('generation_tps')} tok/s, peak mem "
              f"{gb(bb.get('peak_memory_bytes'))} → {gb(b.get('peak_memory_bytes'))}   [measured]")
    en = (b or {}).get("energy") or {}
    if en.get("evidence") == "measured":
        _say(f"    energy: {en['avg_power_w']} W avg, {en['joules_per_token']} J/token   [measured]")
    elif b:
        _say(f"    energy: unknown ({en.get('reason', 'not measured')})")
    if (meas.get("fingerprint") or {}).get("streamed"):
        _say("    evaluated with SSD layer streaming (model larger than memory); generation probes unknown")
    for x in v.get("violations", []):
        _say(f"    ✗ {x}")
    for x in v.get("missing_measurements", []):
        _say(f"    insufficient evidence: {x}")
    validation = (row.get("manifest") or {}).get("validation")
    if validation:
        _say(f"    validation: {validation}")
    if row.get("error"):
        _say(f"    error: {row['error']}")


# ------------------------------------------------------------------- wizard
def _ask(prompt: str, default: str = "") -> str:
    r = input(f"{prompt} [{default}]: ").strip()
    return r or default


def wizard(path: str) -> None:
    from . import api
    d = api.inspect(path)
    if d.get("ollama_metadata") or d.get("gguf_metadata"):
        print_inspect(d)
        return
    print_report(d)
    caps = d["adapter"]["capabilities"]
    plan: dict = {}
    _say("\n🧭  Build your plan (Enter = default). Only executable operations are offered.\n")
    if caps["experts"]["status"] in ("supported", "experimental"):
        plan["expert_prune_ratio"] = float(_ask("  Fraction of routed experts to remove (0-0.6)", "0.25"))
    if caps["layers"]["status"] in ("supported", "experimental"):
        n = int(_ask(f"  Number of layers to remove (0-{d['architecture']['num_layers'] // 4})", "0"))
        if n:
            plan["remove_layers"] = api.estimate(path, {}, layer_count=n)["plan"]["remove_layers"]
            custom = _ask(f"  Proposed layers {plan['remove_layers']} — edit? (comma list or Enter)", "")
            if custom:
                plan["remove_layers"] = [int(x) for x in custom.split(",")]
    if caps["mlp_neurons"]["status"] in ("supported", "experimental"):
        plan["mlp_prune_ratio"] = float(_ask("  Fraction of MLP neurons to remove (experimental, 0-0.3)", "0"))
    if caps["drop_mtp"]["status"] in ("supported", "experimental"):
        plan["drop_mtp"] = _ask("  Drop MTP heads? (y/n)", "y").lower().startswith("y")
    if caps["drop_multimodal"]["status"] in ("supported", "experimental"):
        plan["drop_multimodal"] = _ask("  Drop vision/audio towers? (y/n)", "n").lower().startswith("y")
    if caps["quantization"]["status"] == "supported":
        q = _ask("  Quantize to bits (keep/8/6/5/4/3/2)", "keep")
        plan["quant_bits"] = None if q == "keep" else int(q)
    est = api.estimate(path, plan)
    print_estimate(est)
    if est["compat"]["errors"] or est["estimate"]["errors"]:
        _say("\nPlan is blocked; adjust and retry.")
        return
    workload = _ask("\n  Workload profile (general/coding/reasoning/multilingual/long_context)", "general")
    if _ask("  Run a shadow experiment on a disposable copy now? (y/n)", "y").lower().startswith("y"):
        holdout_dir = _ask("  Held-out JSONL directory (empty uses the built-in smoke suite)", "")
        policy = {"workload": workload, "holdout_dir": holdout_dir or None}
        row = api.experiment(path, est["plan"], policy, progress=_progress)
        print_experiment(row)
        if row["verdict"] == "pass":
            out = _ask("\n  Export production checkpoint to directory (empty = skip)", "")
            if out and _ask(f"  Type the model name '{d['model']['name']}' to approve", "") == d["model"]["name"]:
                res = api.export(path, est["plan"], out, policy, approved=True,
                                 experiment_id=row["id"], progress=_progress)
                _say(f"\n✅ exported to {out}; verdict {res['verdict']}; report {res['report']['html']}")
        elif row["verdict"] == "fail":
            if _ask("  Diagnose which operation caused the regression? (y/n)", "y").lower().startswith("y"):
                diag = api.diagnose(path, est["plan"], policy, parent_id=row["id"],
                                    progress=_progress)
                _say(json.dumps({k: diag[k] for k in ("primary_cause", "marginal_damage", "interaction_detected")
                                  if k in diag}, indent=2))


# --------------------------------------------------------------------- main
def _status_line():
    """Progress on one terminal line that is rewritten in place."""
    def show(fraction: float, message: str) -> None:
        sys.stderr.write(f"\r[{fraction:4.0%}] {message[:110]:<110}")
        sys.stderr.flush()
    return show


TIER_TEXT = {"fast": "runs on the GPU", "split": "runs on GPU + CPU: slower", "cpu": "runs on the CPU: slower",
             "tight": "only with other apps closed", "no": "does not fit"}


def print_fit(r: dict, show_all: bool = False) -> None:
    from .fit import FULL_PRECISION
    m = r["machine"]
    gb = lambda b: f"{b / 2**30:.1f} GiB"  # noqa: E731
    gpu = f", GPU {m['gpu']}" + (f" {gb(m['vram_bytes'])}" if m["vram_bytes"] else "") if m["gpu"] else ", no supported GPU"
    _say(f"{'Planning for' if m.get('planned') else 'This computer'}: {m['os']}, {gb(m['memory_bytes'])} RAM{gpu}. "
         f"About {gb(m['ram_budget_bytes'])} of RAM is left for a model after the system and apps.")
    context = f"with {r['context']} tokens of context ({r['kv_type']} cache)" if r["context_known"] else \
        "(context memory estimated for some sizes: their layout could not be read)" if r.get("context_partial") else \
        "(context memory estimated: the model layout isn't published)"
    _say(f"{r['target']}: memory needed {context}:")
    rows = sorted(r["rows"], key=lambda row: row["weights_bytes"])
    keep = {r["recommended"], r.get("tight_alternative")}
    # Full precision and dated builds (…-2507-…) bury the useful sizes; --all brings them back.
    noisy = [row for row in rows if row["tier"] != "no" and row["label"] not in keep and
             (FULL_PRECISION.search(row["label"]) or re.search(r"-\d{4}(?:-|$)", row["label"]))]
    too_big = [row for row in rows if row["tier"] == "no"]
    hidden = [] if show_all else too_big + noisy
    width = max((len(row["label"]) for row in rows if row not in hidden), default=10)
    for row in rows:
        if row in hidden:
            continue
        mark = "->" if row["label"] == r["recommended"] else "  "
        size = ("" if row["exact"] else "~") + gb(row["weights_bytes"])
        also = f"  (same as {', '.join(row['aliases'])})" if row.get("aliases") else ""
        _say(f" {mark} {row['label']:<{width}}  weights {size:>8}  total ~{gb(row['total_bytes']):>8}  "
             f"{TIER_TEXT[row['tier']]}{also}")
    if too_big and hidden:
        _say(f"    {len(too_big)} larger option{'s do' if len(too_big) > 1 else ' does'} not fit "
             f"(the smallest needs ~{gb(too_big[0]['total_bytes'])}).")
    if noisy and hidden:
        _say(f"    {len(noisy)} full-precision or dated build{'s' if len(noisy) > 1 else ''} not shown.")
    if hidden:
        _say("    --all lists everything.")
    if not r["recommended"]:
        _say("Nothing fits. Try a smaller model, a shorter --context, or prune it to fewer experts or layers.")
        return
    _say(f"Recommended: {r['recommended']}" + (f" (context up to {r['max_context']} fits)" if r["max_context"] else ""))
    if r["tight_alternative"]:
        _say(f"Also possible if you close other apps first: {r['tight_alternative']}")
    setup = r["setup"]
    if r.get("kv_suggested"):
        _say("It fits only with a compressed context cache. Turn that on, then restart Ollama:")
        for line in setup["env"]:
            _say("    " + line)
    if setup["run"]:
        _say("Run it:\n    " + setup["run"])
    else:
        if r.get("source") == "huggingface":
            from .execution.gguf_build import QUANTS
            quant = r["recommended"] if r["recommended"] in QUANTS else "Q8_0"
            _say(f"This repository has no GGUF file. Build one for Ollama with: snugllm build-gguf {r['target']} --quant {quant}")
        else:
            _say("Ollama cannot run this one directly (its name has characters a command cannot carry). "
                 "Search for a GGUF version.")
    if setup["modelfile"]:
        _say(f"To keep the {r['context']}-token context, save this as Modelfile and run `ollama create my-model -f Modelfile`:")
        for line in setup["modelfile"].splitlines():
            _say("    " + line)


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):  # a legacy Windows code page must not crash on a symbol
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser("snugllm", description="Find the biggest LLM your computer can run, and shrink models to fit.")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    from . import __version__
    ap.add_argument("--version", action="version", version=f"snugllm {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def model_arg(p):
        p.add_argument("model", help="model directory, cached Hugging Face ID, or local Ollama MLX tag (inspection only)")

    def plan_args(p):
        p.add_argument("--plan-file")
        p.add_argument("--remove-layers", help="comma-separated layer indices")
        p.add_argument("--layers", type=int, help="number of layers to remove (auto-selected)")
        p.add_argument("--experts", type=float, help="fraction of routed experts to remove")
        p.add_argument("--mlp", type=float, help="fraction of MLP neurons to remove (experimental)")
        p.add_argument("--kv-groups", type=float, help="fraction of GQA key/value groups to remove (experimental)")
        p.add_argument("--merge-experts", action="store_true", help="merge pruned experts into similar kept ones")
        p.add_argument("--vocab-corpus", help="text file defining which tokens to keep (vocabulary trimming)")
        p.add_argument("--heal", type=int, help="LoRA healing steps after structural pruning")
        p.add_argument("--allow-text-only", action="store_true",
                       help="acknowledge text-only calibration for expert pruning on multimodal models (R-13)")
        p.add_argument("--quant", type=int, choices=[2, 3, 4, 5, 6, 8])
        p.add_argument("--quant-recipe", choices=["mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"],
                       help="mixed precision: sensitive v/down/lm_head layers at higher bits")
        p.add_argument("--group-size", type=int, choices=[32, 64, 128])
        p.add_argument("--drop-mtp", action="store_true")
        p.add_argument("--drop-multimodal", action="store_true")
        p.add_argument("--context", type=int, help="context length for KV-cache estimate")

    def policy_args(p):
        p.add_argument("--policy-file")
        p.add_argument("--workload", choices=["general", "coding", "reasoning", "multilingual", "long_context"])
        p.add_argument("--budget-gb", type=float)
        p.add_argument("--max-risk", choices=["Low", "Moderate", "High", "Severe"])

    def evaluation_args(p):
        p.add_argument("--holdout-dir", help="directory with held-out category JSONL files")

    for name, hlp in (("inspect", "read-only architecture discovery"),
                      ("report", "'What can I safely remove?' report")):
        model_arg(sub.add_parser(name, help=hlp))
    p = sub.add_parser("plan", help="estimate consequences of a plan (no modification)")
    model_arg(p), plan_args(p)
    p = sub.add_parser("optimize", help="search plans, theoretical Pareto + recommendation")
    model_arg(p), policy_args(p)
    sweep = sub.add_parser("sweep", help="run and rank measured candidate experiments")
    model_arg(sweep), policy_args(sweep), evaluation_args(sweep)
    for search in (p, sweep):
        search.add_argument("--goal", choices=["max_reduction", "balanced", "quality"], default="balanced")
        search.add_argument("--allow-experimental", action="store_true")
        search.add_argument("--allow-text-only", action="store_true", help="allow expert pruning without image calibration")
        search.add_argument("--allow-drop-mtp", action="store_true", help="consider dropping speculative decoding tensors")
        search.add_argument("--context", type=int, default=8192)
    sweep.add_argument("--max-candidates", type=int, default=3)
    sweep.add_argument("--max-minutes", type=float, default=60.0)
    p = sub.add_parser("analyze", help="importance analysis (calibration or static)")
    model_arg(p)
    p.add_argument("--static", action="store_true", help="weight-only proxies, no MLX run")
    p.add_argument("--images", help="directory of images for multimodal calibration (needs mlx-vlm)")
    p.add_argument("--stream", action="store_true", help="force SSD layer streaming")
    p.add_argument("--workload", default="general")
    p.add_argument("--max-tokens", type=int, default=16384)
    p = sub.add_parser("experiment", help="shadow experiment on a disposable copy")
    model_arg(p), plan_args(p), policy_args(p)
    evaluation_args(p)
    p.add_argument("--keep", action="store_true", help="keep the disposable checkpoint")
    p = sub.add_parser("compare", help="compare two existing checkpoints and write HTML and JSON reports")
    p.add_argument("model", help="original standalone checkpoint directory or cached Hugging Face ID")
    p.add_argument("modified", help="modified standalone checkpoint directory")
    policy_args(p), evaluation_args(p)
    p.add_argument("--context", type=int, default=8192)
    p = sub.add_parser("diagnose", help="attribute a regression to individual operations")
    model_arg(p), plan_args(p), policy_args(p)
    evaluation_args(p)
    p = sub.add_parser("export", help="approved production export (validated)")
    model_arg(p), plan_args(p), policy_args(p)
    evaluation_args(p)
    p.add_argument("--out", required=True)
    p.add_argument("--experiment-id")
    p.add_argument("--allow-unvalidated", action="store_true")
    p.add_argument("--yes", action="store_true", help="approve without interactive confirmation")
    p = sub.add_parser("experiments", help="list experiments")
    p.add_argument("model", nargs="?")
    p = sub.add_parser("serve", help="start the local dashboard")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--no-browser", action="store_true", help="do not open the dashboard in a browser")
    model_arg(sub.add_parser("wizard", help="interactive guided workflow"))
    p = sub.add_parser("search", help="search Hugging Face for MLX, safetensors or GGUF models (network)")
    p.add_argument("query")
    p.add_argument("--format", choices=("prunable", "mlx", "safetensors", "gguf", "any"), default="prunable",
                   help="prunable = MLX or safetensors (default)")
    p.add_argument("--limit", type=int, default=15)
    p.add_argument("--all-tasks", action="store_true", help="include embedding, speech and image models")
    sub.add_parser("models", help="list models on this Mac and whether each can be pruned")
    p = sub.add_parser("fit", help="will a model run in Ollama on this computer? memory per quantization "
                       "and the commands to run it (network)")
    p.add_argument("target", help="Ollama library model (qwen3, qwen3:8b) or Hugging Face repo (org/name)")
    p.add_argument("--context", type=int, default=4096, help="context length to plan for (default 4096)")
    p.add_argument("--ram", type=float, help="plan for another computer: its RAM in GB")
    p.add_argument("--vram", type=float, help="plan for another computer: its NVIDIA GPU memory in GB")
    p.add_argument("--os", choices=("windows", "mac", "linux"), help="plan for another kind of computer (needs --ram)")
    p.add_argument("--all", action="store_true", help="also list the options that do not fit")
    p = sub.add_parser("fit-report", help="compare SnugLLM's estimate with the memory Ollama really used for a loaded "
                       "model, ready to paste into a fit report")
    p.add_argument("tag", help="Ollama tag that is loaded (see `ollama ps`), e.g. qwen3:8b")
    p.add_argument("--context", type=int, default=4096, help="context length (used with --load; default 4096)")
    p.add_argument("--load", action="store_true", help="load the model in Ollama at --context first")
    p = sub.add_parser("build-gguf", help="turn a full-precision safetensors model into a quantized GGUF and add it "
                       "to Ollama (downloads llama.cpp and its converter on first use)")
    p.add_argument("source", help="model folder, or a downloaded Hugging Face repo (org/name)")
    from .execution.gguf_build import QUANTS as GGUF_QUANTS
    p.add_argument("--quant", default="Q4_K_M", choices=GGUF_QUANTS)
    p.add_argument("--name", help="Ollama model name (default: the model's name)")
    p.add_argument("--context", type=int, help="context length to store in the Ollama Modelfile")
    p.add_argument("--no-ollama", action="store_true", help="only build the GGUF file")
    p.add_argument("--yes", action="store_true", help="skip the first-use download confirmation")
    for name, hlp in (("pack", "losslessly compress a .gguf or .safetensors file for storage or transfer "
                       "(it must be unpacked before use, so it saves disk space, not memory)"),
                      ("unpack", "restore the original file from a .snug archive")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("file")
        p.add_argument("-o", "--out", help="output file (default: next to the input)")
    p = sub.add_parser("search-ollama", help="search the ollama.com library (network)")
    p.add_argument("query")
    p = sub.add_parser("pull-ollama", help="pull an Ollama tag with the local Ollama service (network)")
    p.add_argument("tag", help="model or model:tag; run with a bare model name to list its tags")
    p = sub.add_parser("download", help="explicitly download a model from Hugging Face (network)")
    p.add_argument("repo")
    p.add_argument("--file", help="GGUF repos: the quant to download (see the list printed when omitted)")
    p = sub.add_parser("import-ollama", help="copy a local Ollama MLX model into a standalone checkpoint")
    p.add_argument("tag")
    p.add_argument("--out", required=True)
    p = sub.add_parser("benchmark-ollama", help="measure generation on an installed tag")
    p.add_argument("tag")
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--repetitions", type=int, default=3)
    p = sub.add_parser("deploy-ollama", help="install a verified local export under a new Ollama tag")
    p.add_argument("path")
    p.add_argument("tag")
    p.add_argument("--yes", action="store_true", required=True)
    p = sub.add_parser("doctor", help="check Metal, Ollama, disk space, and model readiness")
    p.add_argument("model", nargs="?")
    p = sub.add_parser("validate-release", help="exercise real models on Apple Silicon and write a validation report")
    p.add_argument("--out", required=True)
    p.add_argument("--holdout-dir", required=True)
    p.add_argument("--dense", help="standalone dense MLX checkpoint")
    p.add_argument("--only", choices=["qwen4", "inkling", "dense"])
    p.add_argument("--ollama-tag-prefix", help="optionally install and test each verified export under a new local tag")
    p.add_argument("--yes", action="store_true", required=True)
    sub.add_parser("jobs", help="list persistent jobs (dashboard + CLI)")
    p = sub.add_parser("resume", help="resume an interrupted or failed job")
    p.add_argument("job_id")
    p = sub.add_parser("cancel", help="request a safe stop for a dashboard job")
    p.add_argument("job_id")
    p = sub.add_parser("service", help="run the dashboard as an always-on launchd agent")
    p.add_argument("action", choices=["install", "uninstall", "status"])
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("demo-model", help="create a tiny synthetic MLX model (moe or dense) to try every operation")
    p.add_argument("out")
    p.add_argument("--kind", default="moe", help="moe, dense, or a model_type such as qwen2_moe, mixtral, gemma2")
    p.add_argument("--quant", type=int, choices=[4, 8])

    a = ap.parse_args(argv)
    from . import api

    def out(d, printer=None):
        if a.json or printer is None:
            _say(json.dumps(d, indent=2, default=str))
        else:
            printer(d)

    try:
        if a.cmd == "inspect":
            out(api.inspect(a.model), print_inspect)
        elif a.cmd == "report":
            out(api.inspect(a.model), print_report)
        elif a.cmd == "plan":
            plan, n = _plan_from_args(a)
            out(api.estimate(a.model, plan, layer_count=n), print_estimate)
        elif a.cmd == "optimize":
            r = api.optimize(a.model, _policy_from_args(a), a.goal, a.allow_experimental, a.context,
                             allow_text_only_multimodal=a.allow_text_only, allow_drop_mtp=a.allow_drop_mtp)
            if a.json:
                out(r)
            else:
                _say(f"\nevaluated {r['evaluated']} candidates, rejected {r['rejected']}  [theoretical]")
                for i, rec in enumerate(r["recommendations"]):
                    _say(f"\n{'⭐' if i == 0 else '•'} {rec['why']}")
                    print_estimate({"plan": rec["plan"], "estimate": rec["estimate"], "compat": rec["compat"]})
                if r["reason"]:
                    _say(r["reason"])
        elif a.cmd == "doctor":
            from .doctor import doctor
            out(doctor(a.model))
        elif a.cmd == "validate-release":
            from . import jobs
            from .experiments.store import Store
            from .validation import validate_release
            with jobs.job_host(Store()):
                result = validate_release(a.out, a.holdout_dir, dense=a.dense, only=a.only, approved=a.yes,
                                          ollama_tag_prefix=a.ollama_tag_prefix, progress=_progress)
            out(result)
            if not result["ok"]:
                sys.exit(1)
        elif a.cmd == "analyze":
            r = api.analyze(a.model, "static" if a.static else "calibration", a.workload, a.max_tokens,
                            progress=_progress, images=a.images, stream=a.stream)
            if a.json:
                out(r)
            else:
                _say(f"evidence: {r['evidence']}  seconds: {r['seconds']}  methods: {r['methods']}")
                if r["layer_scores"]:
                    ranked = sorted(r["layer_scores"].items(), key=lambda kv: kv[1])[:8]
                    _say("least influential layers:", [(int(k), round(v, 4)) for k, v in ranked])
                for w in r["warnings"]:
                    _say("⚠", w)
        elif a.cmd == "experiment":
            plan, n = _plan_from_args(a)
            if n:
                plan = api.estimate(a.model, plan, layer_count=n)["plan"]
            out(api.experiment(a.model, plan, _policy_from_args(a), a.keep, progress=_progress), print_experiment)
        elif a.cmd == "diagnose":
            plan, n = _plan_from_args(a)
            if n:
                plan = api.estimate(a.model, plan, layer_count=n)["plan"]
            out(api.diagnose(a.model, plan, _policy_from_args(a), progress=_progress))
        elif a.cmd == "export":
            plan, n = _plan_from_args(a)
            if n:
                plan = api.estimate(a.model, plan, layer_count=n)["plan"]
            name = api.model(a.model).name
            approved = a.yes or input(f"Type the model name '{name}' to approve production export: ").strip() == name
            if not approved:
                sys.exit("Not approved.")
            r = api.export(a.model, plan, a.out, _policy_from_args(a), approved=True, experiment_id=a.experiment_id,
                           allow_unvalidated=a.allow_unvalidated, progress=_progress)
            print_experiment(r) if not a.json else out(r)
            if not a.json:
                _say(f"report: {r['report']['html']}")
        elif a.cmd == "experiments":
            out(api.experiments(a.model))
        elif a.cmd == "serve":
            from .server.app import serve
            serve(a.host, a.port, open_browser=not a.no_browser)
        elif a.cmd == "wizard":
            wizard(a.model)
        elif a.cmd == "jobs":
            from .experiments.store import Store
            out(Store().list_jobs())
        elif a.cmd in ("resume", "sweep", "benchmark-ollama", "deploy-ollama", "compare"):
            from . import jobs
            from .experiments.store import Store
            st = Store()
            with jobs.job_host(st):
                st.mark_interrupted()
                if a.cmd == "resume":
                    jid = jobs.resume(st, a.job_id)
                elif a.cmd == "sweep":
                    jid = jobs.submit(st, "sweep", {
                        "path": a.model, "policy": _policy_from_args(a), "goal": a.goal,
                        "context_length": a.context, "allow_experimental": a.allow_experimental,
                        "allow_text_only_multimodal": a.allow_text_only, "allow_drop_mtp": a.allow_drop_mtp,
                        "max_candidates": a.max_candidates, "max_minutes": a.max_minutes,
                    })
                elif a.cmd == "benchmark-ollama":
                    jid = jobs.submit(st, "benchmark_ollama", {"tag": a.tag, "context_length": a.context,
                                                              "repetitions": a.repetitions})
                elif a.cmd == "compare":
                    jid = jobs.submit(st, "compare", {"path": a.model, "modified_path": a.modified,
                                                      "context_length": a.context, "policy": _policy_from_args(a)})
                else:
                    jid = jobs.submit(st, "deploy_ollama", {"path": a.path, "tag": a.tag, "approved": a.yes})
                sys.stderr.write(f"Job {jid}\n")
                result = jobs.run(st, jid, lambda j, f, m: _progress(f, m))
            if a.cmd == "compare" and not a.json and result.get("result"):
                comparison = result["result"]
                _say(f"Comparison {comparison['id']} · {comparison['verdict']}")
                for key, value in (comparison.get("report") or {}).items():
                    _say(f"{key}: {value}")
            else:
                out(result)
            if result["status"] == "cancelled":
                sys.exit(130)
            if a.cmd == "compare" and (result.get("result") or {}).get("status") == "failed":
                sys.exit(1)
        elif a.cmd == "cancel":
            from . import jobs
            from .experiments.store import Store
            out(jobs.cancel(Store(), a.job_id))
        elif a.cmd == "service":
            from . import service
            if a.action == "install":
                out(service.install(port=a.port, dry_run=a.dry_run))
            elif a.action == "uninstall":
                out(service.uninstall())
            else:
                out(service.status())
        elif a.cmd == "demo-model":
            from .demo import build
            _say(build(a.out, a.kind, quant_bits=a.quant))
        elif a.cmd == "download":
            from . import hub
            pv = hub.preview(a.repo)
            if pv["choices"] and not a.file:
                _say(f"{a.repo} is a GGUF repo. Re-run with --file <name>:")
                for c in pv["choices"]:
                    _say(f"  {c['name']:<60} {c['bytes'] / GiB:7.2f} GiB" + ("" if c["fits"] else "  (not enough disk)"))
                sys.exit(2)
            out(hub.download(a.repo, a.file, progress=_progress))
        elif a.cmd == "models":
            from .server.app import _cached_models
            icon = {"ready": "can prune", "copy": "copy first", "blocked": "blocked", "inspect": "inspect only",
                    "error": "error"}
            for entry in _cached_models():
                r = api.readiness(entry["path"], entry["name"])
                _say(f"{entry['name'][:58]:<58} {icon[r['status']]:<13} {r['reason']}")
                if r.get("query"):
                    _say(f"{'':<58} {'':<13} prunable version: snugllm search \"{r['query']}\"")
        elif a.cmd == "fit":
            from .fit import advise
            print_fit(advise(a.target, context=a.context, ram_gb=a.ram, vram_gb=a.vram, os_name=a.os), show_all=a.all)
        elif a.cmd == "fit-report":
            from .report import build_report, print_report
            print_report(build_report(a.tag, a.context, do_load=a.load), say=_say)
        elif a.cmd == "build-gguf":
            from .execution import gguf_build
            from .io.checkpoint import resolve_model_path
            source = resolve_model_path(a.source)
            gguf_build.check_source(source)
            if not (gguf_build.tools_dir() / "venv" / ".snugllm-ready").is_file() and not a.yes:
                _say(f"First use: this downloads llama.cpp {gguf_build.LLAMA_CPP_TAG} and installs its converter "
                     f"(PyTorch CPU and others, about 1-2 GB) into {gguf_build.tools_dir()}.")
                if input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
                    sys.exit(1)
            r = gguf_build.build(source, a.quant, name=a.name, context=a.context, register=not a.no_ollama,
                                 progress=_status_line())
            sys.stderr.write("\n")
            _say(f"GGUF: {r['gguf']} ({r['bytes'] / 2**30:.2f} GiB)")
            _say(f"Note: {r['quant']} is lossy. The weights are approximated, not identical to the original.")
            if r["ollama"]:
                _say(f"Added to Ollama. Run it:\n    ollama run {r['ollama']}")
        elif a.cmd in ("pack", "unpack"):
            from .io import pack
            r = getattr(pack, a.cmd)(a.file, a.out, progress=_status_line())
            sys.stderr.write("\n")
            if a.cmd == "pack":
                _say(f"Packed and verified: {r['archive']}")
                _say(f"{r['size'] / 2**30:.2f} GiB -> {r['packed'] / 2**30:.2f} GiB "
                     f"({100 * r['packed'] / r['size']:.1f}% of the original, which was not changed)")
            else:
                _say(f"Restored and verified: {r['file']} ({r['size'] / 2**30:.2f} GiB)")
        elif a.cmd == "search-ollama":
            from .io import ollama_library
            for r in ollama_library.search(a.query):
                _say(f"{r['name']:<28} {r['pulls'] or '?':>7} pulls  {' '.join(r['sizes'])[:40]:<40} "
                     f"{','.join(r['capabilities'])}")
        elif a.cmd == "pull-ollama":
            from .io import ollama_library
            if ":" not in a.tag:
                for t in ollama_library.tags(a.tag):
                    hint = "  (cloud only)" if t["cloud"] else "  (MLX build: can be imported for pruning)" if t["mlx_hint"] else ""
                    _say(f"  {t['tag']:<40} {t['size'] or '?':>8}  context {t['context'] or '?':<6}{hint}")
                _say("Re-run with one of the tags above.")
                sys.exit(2)
            out(ollama_library.pull(a.tag, progress=_progress))
        elif a.cmd == "search":
            from . import hub
            for r in hub.search(a.query, a.format, a.limit, all_tasks=a.all_tasks):
                params = f"{r['params'] / 1e9:6.1f}B" if r["params"] else "      ?"
                size = f"{r['size_bytes'] / GiB:7.2f} GiB" if r.get("size_bytes") else "      ? GiB"
                _say(f"{r['repo']:<60} {r['format']:<12} {params} {size} {r['downloads'] or 0:>10,} downloads")
        elif a.cmd == "import-ollama":
            from .execution.import_ollama import import_ollama
            out(import_ollama(a.tag, a.out, progress=_progress))
    except (KeyboardInterrupt, EOFError):
        sys.exit(130)
    except Exception as e:  # concise error for users; full trace with SNUGLLM_DEBUG=1
        import os
        if os.environ.get("SNUGLLM_DEBUG"):
            raise
        sys.exit(f"error: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
