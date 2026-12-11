"""Isolated MLX worker (subprocess) for load/generate, quantize, fingerprint and benchmark.

Running MLX work in a child process releases unified memory reliably between
experiments on a 36 GB machine (R-18) and isolates crashes from the dashboard.
Usage: python -m snugllm.execution.worker <command> <json-args>
"""
from __future__ import annotations

import json
import math
import sys
import time


def _evaluation_runtime(path: str):
    from pathlib import Path
    from snugllm.adapters.registry import uses_vlm

    config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    if uses_vlm(config):
        import mlx.core as mx
        from mlx_vlm import load, stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template
        from snugllm.io.checkpoint import Checkpoint

        # Older MLX-VLM loaders may retry E8M0 by editing the file header.
        # Confirm that MLX can read the source directly before invoking that loader.
        ckpt = Checkpoint.load(path)
        for shard in {t.file for t in ckpt.tensors.values() if t.dtype == "F8_E8M0"}:
            if shard.name != "mtp.safetensors":
                try:
                    mx.load(str(shard))
                except RuntimeError as e:
                    raise RuntimeError("This MLX runtime cannot read E8M0 scales directly. Upgrade MLX.") from e

        if config.get("model_type") in ("qwen4_moe", "qwen4_moe_text"):
            from types import SimpleNamespace
            from unittest.mock import patch
            from mlx_vlm import utils
            from mlx_vlm.models.qwen4.processing_qwen4 import Qwen4Processor

            def load_qwen4(model_path, **kwargs):
                def builtin_processor(processor_path, **options):
                    options.update(trust_remote_code=False, local_files_only=True,
                                   tokenizer_file=str(Path(processor_path) / "tokenizer.json"))
                    return Qwen4Processor.from_pretrained(processor_path, **options)

                with patch.object(utils, "AutoProcessor", SimpleNamespace(from_pretrained=builtin_processor)):
                    return load(model_path, **kwargs)

            checkpoint_loader = load_qwen4
        else:
            checkpoint_loader = load

        if any(".ngram_embedding." in key and key.endswith(".weight_scale_2") for key in ckpt.tensors):
            from snugllm.execution.ollama_qwen4 import load_with_scaled_embeddings
            model, processor = load_with_scaled_embeddings(checkpoint_loader, path)
        else:
            model, processor = checkpoint_loader(path, trust_remote_code=False)

        def forward(ids):
            return model.language_model(ids).logits

        def stream_prompt(prompt, max_tokens, *, image=None):
            prompt = apply_chat_template(processor, model.config, prompt, num_images=int(image is not None))
            media = {"image": [image]} if image is not None else {}
            return stream_generate(model, processor, prompt, max_tokens=max_tokens, temperature=0.0, **media)

        stream_prompt.supports_images = bool(config.get("vision_config"))
        stream_prompt.formatted_prompt_tokens = lambda prompt: len(
            getattr(processor, "tokenizer", processor).encode(
                apply_chat_template(processor, model.config, prompt, num_images=0)
            )
        )
        return forward, getattr(processor, "tokenizer", processor), stream_prompt

    from mlx_lm import load, stream_generate

    model, tokenizer = load(path)  # trust_remote_code stays False (R-25)
    return model, tokenizer, lambda prompt, max_tokens: stream_generate(model, tokenizer, prompt, max_tokens=max_tokens)


def cmd_load_check(args: dict) -> dict:
    import mlx.core as mx
    t0 = time.time()
    _, _, stream_prompt = _evaluation_runtime(args["path"])
    load_s = time.time() - t0
    responses = list(stream_prompt(args.get("prompt", "The capital of France is"), 8))
    tokens = responses[-1].generation_tokens if responses else 0
    return {"ok": True, "load_seconds": round(load_s, 2), "sample": "".join(r.text for r in responses),
            "generation_tokens": tokens,
            "peak_memory_bytes": int(mx.get_peak_memory())}


def cmd_quantize(args: dict) -> dict:
    from mlx_lm.utils import dequantize_model, load, quantize_model, save
    model, tok, config = load(args["src"], lazy=True, return_config=True)
    if config.get("quantization"):
        model = dequantize_model(model)
        config.pop("quantization", None)
        config.pop("quantization_config", None)
    pred = None
    if args.get("recipe"):
        from mlx_lm.convert import mixed_quant_predicate_builder
        pred = mixed_quant_predicate_builder(args["recipe"], model, args["group_size"])
    model, config = quantize_model(model, config, args["group_size"], args["bits"], quant_predicate=pred)
    save(args["dst"], args["src"], model, tok, config)
    return {"ok": True}


def cmd_heal(args: dict) -> dict:
    """LoRA healing on calibration text (never held-out data), then fuse adapters into the weights."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_unflatten
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import load, save

    model, tok, config = load(args["src"], return_config=True)
    model.freeze()
    linear_to_lora_layers(model, len(model.layers), {"rank": int(args.get("rank", 8)), "scale": 20.0,
                                                    "dropout": 0.0})
    seq_len = int(args.get("seq_len", 256))
    seqs = [ids[:seq_len] for ids in (tok.encode(t) for t in args["texts"]) if len(ids) > 8]
    if not seqs:
        raise ValueError("no calibration text long enough for healing")
    opt = optim.Adam(learning_rate=float(args.get("lr", 1e-4)))

    def loss_fn(m, x):
        logits = m(x[:, :-1]).astype(mx.float32)
        return nn.losses.cross_entropy(logits, x[:, 1:]).mean()

    step_fn = nn.value_and_grad(model, loss_fn)
    losses = []
    for step in range(int(args["steps"])):
        x = mx.array(seqs[step % len(seqs)])[None]
        loss, grads = step_fn(model, x)
        opt.update(model, grads)
        mx.eval(model.trainable_parameters(), opt.state, loss)
        losses.append(float(loss.item()))
    fused = [(n, m.fuse()) for n, m in model.named_modules() if hasattr(m, "fuse")]
    if fused:
        model.update_modules(tree_unflatten(fused))
    save(args["dst"], args["src"], model, tok, config, donate_model=False)
    k = max(1, min(10, len(losses) // 4))
    return {"ok": True, "steps": len(losses), "loss_start": sum(losses[:k]) / k, "loss_end": sum(losses[-k:]) / k,
            "peak_memory_bytes": int(mx.get_peak_memory())}


def _nll_tokens(model, ids):
    import mlx.core as mx
    x = mx.array(ids)[None]
    logits = model(x)[0, :-1].astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return logp, x[0, 1:]


def _context_limit(path: str) -> int | None:
    from pathlib import Path

    config = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config") or config
    for source in (text, config):
        if isinstance(source, dict):
            for key in ("max_position_embeddings", "n_positions", "max_seq_len", "model_max_length"):
                value = source.get(key)
                if type(value) is int and value > 0:
                    return value
    return None


def _run_probes(probes, stream_prompt, tok, *, probe_tokens=16, context_limit=None):
    from snugllm.evaluation.probes import matches_probe

    results = []
    for index, probe in enumerate(probes):
        kind = probe.get("kind", "text")
        prompt = probe["prompt"]
        row = {"id": index, "kind": kind, "prompt": prompt[-60:], "pass": None}
        results.append(row)
        if stream_prompt is None:
            row["skipped"] = "Generation requires a resident checkpoint."
            continue
        max_tokens = max(probe_tokens, {"json": 128, "tool": 128, "code": 256}.get(kind, 0))
        prompt_tokens = getattr(stream_prompt, "formatted_prompt_tokens", lambda p: len(tok.encode(p)))(prompt)
        if kind == "long_context" and prompt_tokens < probe["min_prompt_tokens"]:
            row.update(skipped="Prompt is shorter than the fixture's required context.", prompt_tokens=prompt_tokens)
            continue
        if context_limit and prompt_tokens + max_tokens > context_limit:
            row.update(skipped="Prompt and generation exceed the checkpoint's context limit.", prompt_tokens=prompt_tokens)
            continue
        media = {}
        if kind == "vision":
            if not getattr(stream_prompt, "supports_images", False):
                row["skipped"] = "The evaluation runtime has no image input for this checkpoint."
                continue
            import hashlib
            from io import BytesIO
            from pathlib import Path
            from PIL import Image
            from snugllm.evaluation.probes import image_bytes

            raw = image_bytes(Path(probe["_image_path"]))
            if hashlib.sha256(raw).hexdigest() != probe["image_sha256"]:
                raise ValueError("A vision holdout fixture changed during evaluation.")
            with Image.open(BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as image:
                if image.width * image.height > 16_000_000:
                    raise ValueError("Vision holdout fixture exceeds 16 million pixels.")
                media["image"] = image.convert("RGB")
        text_parts, last = [], None
        for last in stream_prompt(prompt, max_tokens, **media):
            text_parts.append(last.text)
        if last is None or getattr(last, "generation_tokens", 0) < 1:
            row["skipped"] = "The runtime did not generate a token."
            continue
        observed = getattr(last, "prompt_tokens", None)
        row["prompt_tokens"] = observed
        if kind == "long_context" and (observed is None or observed < probe["min_prompt_tokens"]):
            row["skipped"] = "The runtime did not report the fixture's required context length."
            continue
        output = "".join(text_parts)
        row.update(output=output[:120], **{"pass": matches_probe(probe, output)})
    return results


def cmd_fingerprint(args: dict) -> dict:
    """Held-out capability fingerprint. If baseline top-k file is given, also KL / top-1 agreement."""
    import mlx.core as mx
    import numpy as np
    streamed = bool(args.get("streamed"))
    if streamed:
        from snugllm.analysis.streaming import batch_ids, load_streamed
        model, tok, _ = load_streamed(args["path"])
        stream_prompt = None
    else:
        model, tok, stream_prompt = _evaluation_runtime(args["path"])
    topk = int(args.get("topk", 20))
    base = np.load(args["baseline_npz"], allow_pickle=False) if args.get("baseline_npz") else None
    save_to = args.get("save_npz")
    saved = {}
    out = {}
    context_limit = _context_limit(args["path"])
    for cat, payload in args["categories"].items():
        nll = cnt = 0.0
        kl_sum = agree = pos = 0.0
        compared_samples = 0
        tokenizer_changed = False
        max_len = int(args.get("max_len", 512))
        if context_limit is not None:
            max_len = min(max_len, context_limit)
        id_lists = [(ti, tok.encode(t)[:max_len]) for ti, t in enumerate(payload["texts"])]
        id_lists = [(ti, ids) for ti, ids in id_lists if len(ids) >= 2]
        def rows():
            if streamed:
                # Bound padded logits as custom holdout suites grow.
                for start in range(0, len(id_lists), 4):
                    batch = id_lists[start : start + 4]
                    x, _ = batch_ids([ids for _, ids in batch])
                    logits = model(x).astype(mx.float32)
                    lp_all = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                    for r, (ti, ids) in enumerate(batch):
                        yield ti, ids, lp_all[r, : len(ids) - 1], mx.array(ids[1:])
            else:
                for ti, ids in id_lists:
                    yield ti, ids, *_nll_tokens(model, ids)

        for ti, ids, logp, tgt in rows():
            nll += float(-mx.take_along_axis(logp, tgt[:, None], axis=-1).sum())
            cnt += len(ids) - 1
            key = f"{cat}__{ti}"
            if save_to:
                k = min(topk, logp.shape[-1])
                idx = mx.argpartition(-logp, kth=k - 1, axis=-1)[:, :k]
                saved[key + "__idx"] = np.array(idx)
                saved[key + "__lp"] = np.array(mx.take_along_axis(logp, idx, axis=-1))
                saved[key + "__ids"] = np.array(ids)
                saved[key + "__width"] = np.asarray(logp.shape[-1])
            if base is not None and key + "__idx" in base:
                if (key + "__width" not in base or int(base[key + "__width"]) != logp.shape[-1]
                        or not np.array_equal(base[key + "__ids"], np.array(ids))):
                    tokenizer_changed = True
                    continue
                bidx = mx.array(base[key + "__idx"])
                blp = mx.array(base[key + "__lp"])
                p = mx.softmax(blp, axis=-1)  # renormalised top-k baseline distribution
                q = mx.take_along_axis(logp, bidx, axis=-1)
                q = q - mx.logsumexp(q, axis=-1, keepdims=True)
                kl_sum += float((p * (mx.log(p + 1e-12) - q)).sum())
                agree += float((mx.argmax(logp, axis=-1) == bidx[mx.arange(bidx.shape[0]), mx.argmax(blp, axis=-1)]).sum())
                pos += bidx.shape[0]
                compared_samples += 1
        results = _run_probes(payload["probes"], stream_prompt, tok, probe_tokens=int(args.get("probe_tokens", 16)),
                              context_limit=context_limit)
        evaluated = [r["pass"] for r in results if r["pass"] is not None]
        out[cat] = {
            "ppl": math.exp(nll / cnt) if cnt else None, "tokens": int(cnt),
            "text_samples": len(id_lists), "compared_samples": compared_samples,
            "tokenizer_changed": tokenizer_changed,
            "kl": kl_sum / pos if pos else None, "top1_agreement": agree / pos if pos else None,
            "probe_pass_rate": sum(evaluated) / len(evaluated) if evaluated else None,
            "probes": results,
        }
    if save_to:
        np.savez(save_to, **saved)
    return {"ok": True, "categories": out, "peak_memory_bytes": int(mx.get_peak_memory()), "streamed": streamed,
            "note": "streamed: generation probes skipped (unknown)" if streamed else None}


def cmd_stream_check(args: dict) -> dict:
    """Load check for checkpoints larger than memory: one streamed forward pass, no generation."""
    import mlx.core as mx
    from pathlib import Path
    from snugllm.adapters.registry import uses_vlm
    from snugllm.analysis.streaming import load_streamed
    if uses_vlm(json.loads((Path(args["path"]) / "config.json").read_text(encoding="utf-8"))):
        raise MemoryError("This architecture requires a resident MLX-VLM checkpoint for verification.")
    t0 = time.time()
    model, tok, st = load_streamed(args["path"])
    x = mx.array([tok.encode(args.get("prompt", "The capital of France is"))])
    y = model(x)
    mx.eval(y)
    nxt = tok.decode([int(mx.argmax(y[0, -1]).item())])
    return {"ok": True, "load_seconds": round(time.time() - t0, 2), "sample": nxt, "streamed": True,
            "peak_memory_bytes": int(mx.get_peak_memory()), "layer_reloads": st.reads}


def _benchmark_prompt(prompt, target, tok, stream_prompt):
    ids = tok.encode(prompt, add_special_tokens=False)
    if not ids:
        raise ValueError("The benchmark prompt produced no tokens.")
    formatter = getattr(stream_prompt, "formatted_prompt_tokens", None)
    if formatter is None:
        return (ids * math.ceil(target / len(ids)))[:target]
    ids = ids * math.ceil(target / len(ids))
    # Decode content and leave room for the VLM's chat template.
    low, high, selected = 1, target, None
    while low <= high:
        mid = (low + high) // 2
        text = tok.decode(ids[:mid])
        count = formatter(text)
        if count <= target:
            selected, low = text, mid + 1
        else:
            high = mid - 1
    return selected


def _benchmark_run(mx, stream_prompt, prompt, max_tokens, *, energy=False):
    from snugllm.evaluation.energy import PowerSampler
    mx.reset_peak_memory()
    sampler = PowerSampler() if energy else None
    if sampler:
        sampler.start()
    start = time.perf_counter()
    ttft = last = power = None
    try:
        for last in stream_prompt(prompt, max_tokens):
            if ttft is None and last.generation_tokens > 0:
                ttft = time.perf_counter() - start
    finally:
        if sampler:
            power = sampler.stop(time.perf_counter() - start, last.generation_tokens + last.prompt_tokens if last else 0)
    if last is None or not last.generation_tokens:
        return {"skipped": "The runtime did not generate a token."}
    return {"ttft_seconds": round(ttft, 6),
            "prompt_tokens": last.prompt_tokens, "prompt_tps": round(last.prompt_tps, 2),
            "generation_tokens": last.generation_tokens, "generation_tps": round(last.generation_tps, 2),
            "peak_memory_bytes": int(mx.get_peak_memory()), "energy": power}


def cmd_benchmark(args: dict) -> dict:
    from statistics import median, pstdev
    import mlx.core as mx

    context_limit = _context_limit(args["path"])
    max_tokens = int(args.get("max_tokens", 128))
    reference = int(args.get("primary_context_tokens", 512))
    contexts = args.get("context_tokens", [reference])
    repetitions = int(args.get("repetitions", 1))
    prompt = args.get("prompt") or "Explain, step by step, how a hash map handles collisions."
    mx.reset_peak_memory()
    start = time.perf_counter()
    _, tok, stream_prompt = _evaluation_runtime(args["path"])
    load_seconds = round(time.perf_counter() - start, 3)
    load_peak = int(mx.get_peak_memory())
    choices, rows = {}, []
    for target in contexts:
        row = {"target_prompt_tokens": target, "runs": [], "summary": {}}
        rows.append(row)
        if context_limit and target + max_tokens > context_limit:
            row["skipped"] = "Target plus generation exceeds the checkpoint's context limit."
            continue
        prepared = _benchmark_prompt(prompt, target, tok, stream_prompt)
        if prepared is None:
            row["skipped"] = "The minimum formatted prompt exceeds the target length."
            continue
        choices[target] = prepared

    metrics = ("ttft_seconds", "prompt_tokens", "prompt_tps", "generation_tokens", "generation_tps", "peak_memory_bytes")
    for row in rows:
        target = row["target_prompt_tokens"]
        if target not in choices:
            continue
        row["runs"] = [
            _benchmark_run(mx, stream_prompt, choices[target], max_tokens,
                           energy=bool(args.get("energy", True) and target == reference and repeat == 0))
            for repeat in range(repetitions)
        ]
        valid = []
        for run in row["runs"]:
            actual = run.get("prompt_tokens")
            if (actual is not None and abs(actual - target) <= max(2, target // 20)
                    and (context_limit is None or actual + max_tokens <= context_limit)):
                valid.append(run)
            elif actual is not None:
                run["outside_target"] = True
        for metric in metrics:
            values = [value for r in valid if (value := r.get(metric)) is not None and math.isfinite(value)]
            if values:
                row["summary"][metric] = {
                    "median": median(values), "min": min(values), "max": max(values),
                    "stdev": round(pstdev(values), 6), "samples": len(values),
                }
        completed = row["summary"].get("generation_tps", {}).get("samples", 0)
        if completed < repetitions:
            row["incomplete"] = f"{completed}/{repetitions} runs reported decode throughput."
    chosen = next((row for row in rows if row["target_prompt_tokens"] == reference), {})
    summary = chosen.get("summary", {})
    scalar = {metric: summary.get(metric, {}).get("median") for metric in metrics}
    peak = max((run.get("peak_memory_bytes", 0) for row in rows for run in row["runs"]), default=0)
    scalar["peak_memory_bytes"] = max(load_peak, peak) if peak else None
    result = {"ok": True, "load_seconds": load_seconds, **scalar, "contexts": rows,
              "model_context_limit": context_limit, "primary_context_tokens": reference,
              "energy": next((r["energy"] for r in chosen.get("runs", []) if r.get("energy") is not None), None)}
    if scalar["generation_tps"] is None:
        result["skipped"] = "No decode throughput was measured at the primary context."
    return result


COMMANDS = {"load_check": cmd_load_check, "stream_check": cmd_stream_check, "quantize": cmd_quantize, "heal": cmd_heal, "fingerprint": cmd_fingerprint,
            "benchmark": cmd_benchmark}


def main() -> None:
    cmd = sys.argv[1]
    payload = json.loads(sys.stdin.read()) if len(sys.argv) < 3 or sys.argv[2] == "-" else json.loads(sys.argv[2])
    try:
        res = COMMANDS[cmd](payload)
    except Exception as e:  # report, never crash silently
        from pathlib import Path
        from traceback import extract_tb
        frame = extract_tb(e.__traceback__)[-1]
        location = f"{Path(frame.filename).name}:{frame.lineno} in {frame.name}"
        res = {"ok": False, "error": f"{type(e).__name__}: {e} ({location})"}
    sys.stdout.write("\n@@RESULT@@" + json.dumps(res, default=str))


if __name__ == "__main__":
    main()
