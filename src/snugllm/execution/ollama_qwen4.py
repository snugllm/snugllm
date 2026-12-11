"""Translate native Ollama Qwen4 packed tensor metadata for MLX-VLM."""
from __future__ import annotations

import re
import struct

from ..io.safetensors_io import OutTensor, TensorInfo, read_bytes

_FLOAT_FORMATS = {"mxfp8": (8, 32), "mxfp4": (4, 32), "nvfp4": (4, 16)}
_NVFP4_MAX_PRODUCT = 6 * 448


def convert_global_scale(tensor: TensorInfo, target: str) -> OutTensor:
    if tensor.dtype != "F32":
        raise ValueError(f"Expected F32 NVFP4 global scale for '{tensor.name}'.")
    data = b"".join(struct.pack("<f", value / _NVFP4_MAX_PRODUCT)
                    for (value,) in struct.iter_unpack("<f", read_bytes(tensor)))
    return OutTensor.from_bytes(target, "F32", tensor.shape, data)


def load_with_scaled_embeddings(load, path):
    """Extend the isolated MLX-VLM loader to apply global scales to PLE lookups."""
    from unittest.mock import patch

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map_with_path
    from mlx_vlm import utils

    replace_linears = utils.replace_scaled_quantized_linears

    class ScaledEmbedding(nn.QuantizedEmbedding):
        def __init__(self, embedding, scale):
            nn.Module.__init__(self)
            for key in ("weight", "scales", "biases", "group_size", "bits", "mode", "num_embeddings", "dims"):
                setattr(self, key, getattr(embedding, key))
            self.weight_scale_2 = scale
            self.freeze()

        def __call__(self, tokens):
            scale = self.weight_scale_2
            factor = scale.reshape(()) if scale.size == 1 else scale.reshape(-1)[tokens][..., None]
            values = super().__call__(tokens)
            return (values.astype(mx.float32) * factor).astype(values.dtype)

    def replace_modules(model, weights):
        def replace_embedding(name, module):
            scale = weights.get(name + ".weight_scale_2")
            if scale is None or ".ngram_embedding.shards." not in name:
                return module
            if (not isinstance(module, nn.QuantizedEmbedding) or module.mode != "nvfp4"
                    or scale.size not in (1, module.weight.shape[0])):
                raise ValueError(f"Invalid NVFP4 global scale on embedding '{name}'.")
            return ScaledEmbedding(module, scale)

        model.update_modules(tree_map_with_path(replace_embedding, model.leaf_modules(), is_leaf=nn.Module.is_module))
        replace_linears(model, {key: value for key, value in weights.items()
                                if not (".ngram_embedding.shards." in key and key.endswith(".weight_scale_2"))})

    with patch.object(utils, "replace_scaled_quantized_linears", replace_modules):
        return load(path, trust_remote_code=False)


def _runtime_modules(module: str) -> tuple[str, ...]:
    # Match the paths produced by MLX-VLM's Qwen4 sanitizer.
    for source, target in (("model.language_model.visual.", "vision_tower."),
                           ("model.language_model.", "language_model.model."),
                           ("model.visual.", "vision_tower.")):
        if module.startswith(source):
            module = target + module.removeprefix(source)
            break
    else:
        if module == "lm_head":
            module = "language_model.lm_head"
        elif module.startswith("model.layers."):
            module = "language_model.model." + module.removeprefix("model.")
    module = re.sub(r"\.ngram_embedding\.shard_(\d+)$", r".ngram_embedding.shards.\1", module)
    if module.endswith(".experts.gate_up_proj"):
        prefix = module.removesuffix("experts.gate_up_proj")
        return prefix + "switch_mlp.gate_proj", prefix + "switch_mlp.up_proj"
    return (module.replace(".experts.down_proj", ".switch_mlp.down_proj"),)


def normalize_qwen4_quantization(config: dict, tensors: dict[str, TensorInfo]) -> tuple[dict | None, dict[str, str]]:
    """Return a native MLX config and sidecar renames for the Ollama-packed layout.

    The packed payload stays byte-identical. Packed columns and block-scale
    columns distinguish MXFP8, MXFP4 and NVFP4 even when Ollama's top-level
    quantization entry only describes the default used for ordinary linears.
    """
    source = config.get("quantization")
    if not isinstance(source, dict):
        return None, {}
    mode = source.get("mode")
    if mode not in _FLOAT_FORMATS:
        return None, {}
    default_bits, default_group = _FLOAT_FORMATS[mode]
    if source.get("bits", default_bits) != default_bits or source.get("group_size", default_group) not in (
        None, default_group
    ):
        raise ValueError(f"Inconsistent Ollama {mode} quantization defaults.")
    native = {**source, "mode": mode, "bits": default_bits, "group_size": default_group}
    renames = {}
    for name, weight in tensors.items():
        if weight.dtype != "U32" or len(weight.shape) < 2 or name.startswith(("mtp.", "draft.")):
            continue
        module = name.removesuffix(".weight")
        scales = {key for key in (module + ".scales", name + ".scale", name + "_scale",
                                  name + "_scales", module + ".weight_scale") if key in tensors}
        if not scales:
            continue
        if len(scales) != 1:
            raise ValueError(f"Ollama lists conflicting block scales for '{name}'.")
        scale_name = scales.pop()
        scale = tensors[scale_name]
        if scale.shape[:-1] != weight.shape[:-1] or not scale.shape or scale.shape[-1] <= 0:
            raise ValueError(f"Ollama block scales for '{name}' do not match the packed tensor shape.")

        quant = None
        if scale.dtype in {"U8", "F8_E8M0", "F8_E4M3"}:
            for candidate, (bits, group) in _FLOAT_FORMATS.items():
                if weight.shape[-1] * 32 == scale.shape[-1] * group * bits:
                    quant = {"mode": candidate, "bits": bits, "group_size": group}
                    break
        else:
            override = source.get(module)
            if (isinstance(override, dict) and override.get("mode", "affine") == "affine"
                    and type(override.get("group_size")) is int and override["group_size"] > 0
                    and type(override.get("bits")) is int and override["bits"] > 0
                    and weight.shape[-1] * 32 == scale.shape[-1] * override["group_size"] * override["bits"]):
                quant = override
        if quant is None:
            raise ValueError(f"No compatible MLX quantization settings for Ollama tensor '{name}'.")
        for target in _runtime_modules(module):
            native[target] = quant
        renames[scale_name] = module + ".scales"
        global_scales = {key for key in (name + ".global_scale", module + ".weight.global_scale") if key in tensors}
        if global_scales:
            if quant.get("mode") != "nvfp4":
                raise ValueError(f"Unexpected NVFP4 global scale on '{name}'.")
            if len(global_scales) != 1:
                raise ValueError(f"Ollama lists conflicting global scales for '{name}'.")
            renames[global_scales.pop()] = module + ".weight_scale_2"
        for bias_name in (name + "_qbias", name + ".bias"):
            if bias_name in tensors and bias_name != module + ".bias":
                renames[bias_name] = module + ".biases"
    return {**config, "quantization": native, "quantization_config": native}, renames
