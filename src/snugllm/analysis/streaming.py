"""SSD layer-streaming for checkpoints larger than unified memory (C12).

The model's own mlx-lm forward pass is used unchanged (masks, embedding scaling,
routing all stay correct). Each decoder layer is wrapped: after it computes, its
weights are swapped for fresh *lazy* arrays from the memory-mapped safetensors,
so the materialised buffers are freed. Peak memory ≈ embeddings + lm_head + one
layer + activations, at the cost of re-reading the weights from SSD each pass.
Batching all calibration/evaluation sequences into one pass amortises that cost.
"""
from __future__ import annotations

import glob
from pathlib import Path


def _layers_prefix(model) -> str:
    from mlx.utils import tree_flatten
    for k, _ in tree_flatten(model.parameters()):
        if ".layers.0." in k:
            return k.split(".layers.0.")[0] + ".layers."
    raise ValueError("Cannot locate decoder layers for streaming.")


class LayerStreamer:
    def __init__(self, model, path: str | Path):
        self.model = model
        self.path = Path(path)
        self.files = sorted(glob.glob(str(self.path / "*.safetensors")))
        self.prefix = _layers_prefix(model)
        self.reads = 0

    def _lazy_weights(self, idx: int) -> list:
        import mlx.core as mx
        p = f"{self.prefix}{idx}."
        out = []
        for f in self.files:
            for k, v in mx.load(f).items():  # lazy: nothing is read until evaluated
                if k.startswith(p):
                    out.append((k[len(p):], v))
        if not out:
            raise ValueError(f"no weights for layer {idx} under '{p}' (non-MLX naming?)")
        return out

    def release(self, layer, idx: int) -> None:
        import mlx.core as mx
        from mlx.utils import tree_unflatten
        layer.update(tree_unflatten(self._lazy_weights(idx)))
        self.reads += 1
        mx.clear_cache()

    def enable(self, layers: list) -> None:
        """After each layer computes, evaluate its output and swap its weights back to lazy arrays."""
        import mlx.core as mx
        for i in range(len(layers)):
            def after(a, y, i=i):
                mx.eval(y[0] if isinstance(y, tuple) else y)
                self.release(layers[i], i)
            patch_after(layers[i], after)


def patch_after(module, after) -> None:
    """Run `after(args, output)` after `module.__call__` without changing its parameter tree.
    Implemented by swapping the instance's class for a one-off subclass."""
    cls = module.__class__

    def __call__(self, *args, **kwargs):
        out = cls.__call__(self, *args, **kwargs)
        after(args, out)
        return out

    module.__class__ = type(cls.__name__, (cls,), {"__call__": __call__})


def load_streamed(path: str | Path):
    """Load an mlx-lm model lazily with layer streaming enabled. Returns (model, tokenizer, streamer)."""
    from mlx_lm.utils import load_model, load_tokenizer
    model, config = load_model(Path(path), lazy=True)
    tok = load_tokenizer(Path(path), eos_token_ids=config.get("eos_token_id"))
    streamer = LayerStreamer(model, path)
    streamer.enable(model.layers)
    return model, tok, streamer


def resident_bytes_estimate(ckpt, report) -> int:
    """Peak memory for streamed passes: non-layer weights + 2 largest layers + activations headroom."""
    non_layer = sum(c.bytes for c in report.components.values())
    biggest = sorted((l.bytes for l in report.layers), reverse=True)[:2]
    return int(non_layer + sum(biggest) + 1.5 * 2**30)


def batch_ids(seqs: list[list[int]], pad: int = 0):
    """Right-pad sequences into one batch (causal attention keeps padding from affecting real tokens)."""
    import mlx.core as mx
    L = max(len(s) for s in seqs)
    arr = [s + [pad] * (L - len(s)) for s in seqs]
    return mx.array(arr), [len(s) for s in seqs]
