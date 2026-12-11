"""Architecture intelligence: discovers structure of any safetensors checkpoint.

Nothing here assumes a specific model family. Everything is derived from tensor
names/shapes plus config hints, and unknown components fall back to generic
"inspection only" groups rather than unsafe automatic surgery.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field

from ..adapters.inkling import is_inkling2
from ..io.checkpoint import Checkpoint

MULTIMODAL_KEYS = (
    "vision_tower", "vision_model", "vision_encoder", "visual.", "image_encoder", "image_newline",
    "multi_modal_projector", "mm_projector", "audio_tower", "audio_encoder", "audio_model",
    "embed_vision", "embed_audio", "vision_embed", "patch_embed", "merger.", "aligner",
)
MTP_KEYS = ("mtp.", "mtp_", ".nextn", "multi_token", "eh_proj", "enorm", "hnorm")
EMBED_KEYS = ("embed_tokens", "wte.", "tok_embeddings", "word_embeddings", "embedding.weight")
HEAD_KEYS = ("lm_head", "output.weight", "embed_out")
LINEAR_ATTN_KEYS = ("linear_attn", "mamba", "mixer", "ssm", "delta", "conv1d", "recurrent", "rwkv", "time_mix")
FULL_ATTN_KEYS = ("self_attn", "attention", "attn")
EXPERT_KEYS = ("switch_mlp", ".experts.", "block_sparse_moe.experts", "experts.")
SHARED_EXPERT_KEYS = ("shared_expert", "shared_experts", "shared_mlp")
NORM_KEYS = ("norm", "ln_", "layernorm")

LAYER_RE = re.compile(r"^(?P<prefix>.*?)(?P<kw>layers|h|blocks|block)\.(?P<idx>\d+)\.(?P<rest>.*)$")


@dataclass
class LayerInfo:
    index: int
    attention: str = "none"  # full | sliding | linear | none
    mlp: str = "none"  # dense | moe | none
    has_shared_expert: bool = False
    params: int = 0
    bytes: int = 0
    expert_bytes: int = 0
    tensors: list[str] = field(default_factory=list)
    expert_tensors: list[str] = field(default_factory=list)  # stacked: dim0 == num_experts
    unstacked_expert_tensors: dict[int, list[str]] = field(default_factory=dict)
    router_tensors: list[str] = field(default_factory=list)
    mlp_tensors: dict[str, str] = field(default_factory=dict)  # gate/up/down -> weight name
    attn_tensors: dict[str, str] = field(default_factory=dict)  # q/k/v/o -> weight name


@dataclass
class ComponentGroup:
    name: str
    category: str
    params: int = 0
    bytes: int = 0
    tensors: list[str] = field(default_factory=list)


@dataclass
class ArchitectureReport:
    model_path: str
    model_type: str
    architectures: list[str]
    kind: list[str]
    num_layers: int
    layer_prefix: str
    hidden_size: int | None
    intermediate_size: int | None
    moe_intermediate_size: int | None
    num_attention_heads: int | None
    num_kv_heads: int | None
    head_dim: int | None
    vocab_size: int | None
    num_experts: int
    experts_per_token: int
    tied_embeddings: bool
    quantization: dict | None
    total_params: int
    total_bytes: int
    num_files: int
    layers: list[LayerInfo]
    components: dict[str, ComponentGroup]
    layer_pattern: str
    full_attention_interval: int | None
    layer_types: list[str] | None
    max_context: int | None
    notes: list[str] = field(default_factory=list)

    def to_dict(self, include_tensors: bool = False) -> dict:
        d = asdict(self)
        if not include_tensors:
            for layer in d["layers"]:
                for k in ("tensors", "expert_tensors", "unstacked_expert_tensors", "router_tensors", "mlp_tensors",
                          "attn_tensors"):
                    layer.pop(k, None)
            for c in d["components"].values():
                c["num_tensors"] = len(c.pop("tensors"))
        return d

    # convenient aggregates
    @property
    def expert_bytes(self) -> int:
        return sum(layer.expert_bytes for layer in self.layers)

    @property
    def moe_layers(self) -> list[LayerInfo]:
        return [layer for layer in self.layers if layer.mlp == "moe"]

    @property
    def attention_layers(self) -> list[LayerInfo]:
        return [layer for layer in self.layers if layer.attention in ("full", "sliding")]


def _has(name: str, keys) -> bool:
    return any(k in name for k in keys)


def _find_layer_prefix(ckpt: Checkpoint, declared: int | None) -> tuple[str, str]:
    """Return (prefix, keyword) for the decoder stack (e.g. 'model.', 'layers')."""
    counts: dict[tuple[str, str], set[int]] = defaultdict(set)
    for name in ckpt.tensors:
        m = LAYER_RE.match(name)
        if not m or _has(m.group("prefix"), MULTIMODAL_KEYS) or _has(m.group("prefix"), MTP_KEYS):
            continue
        counts[(m.group("prefix"), m.group("kw"))].add(int(m.group("idx")))
    if not counts:
        return "", ""
    if declared:
        exact = [k for k, v in counts.items() if len([i for i in v if i < declared]) == declared]
        if exact:
            return max(exact, key=lambda k: len(counts[k]))
    return max(counts, key=lambda k: len(counts[k]))


def analyze(ckpt: Checkpoint) -> ArchitectureReport:
    inkling = is_inkling2(ckpt.config)
    declared_layers = ckpt.cfg("num_hidden_layers", "n_layer", "num_layers", "n_layers")
    prefix, kw = _find_layer_prefix(ckpt, declared_layers)
    num_experts = int(ckpt.cfg("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts", default=0) or 0)
    top_k = int(ckpt.cfg("num_experts_per_tok", "num_experts_per_token", "moe_top_k", "top_k", default=0) or 0)

    layer_re = re.compile(rf"^{re.escape(prefix)}{kw}\.(\d+)\.(.*)$") if kw else None
    layers: dict[int, LayerInfo] = {}
    components: dict[str, ComponentGroup] = {}

    def comp(key: str, category: str) -> ComponentGroup:
        if key not in components:
            components[key] = ComponentGroup(key, category)
        return components[key]

    declared = int(declared_layers) if declared_layers else None
    for name, t in ckpt.tensors.items():
        params = ckpt.logical_params(name)
        m = layer_re.match(name) if layer_re else None
        idx = int(m.group(1)) if m else None
        if inkling and t.file.name == "mtp.safetensors":
            g = comp("mtp", "auxiliary")
        elif m and declared is not None and idx >= declared:
            # extra decoder layers beyond num_hidden_layers are MTP / next-n predictors (DeepSeek-style)
            g = comp("mtp", "auxiliary")
        elif m:
            layer = layers.setdefault(idx, LayerInfo(idx))
            rest = m.group(2)
            layer.tensors.append(name)
            layer.params += params
            layer.bytes += t.nbytes
            _classify_layer_tensor(ckpt, layer, name, rest, t.shape, num_experts)
            continue
        elif _has(name, MTP_KEYS):
            g = comp("mtp", "auxiliary")
        elif _has(name, MULTIMODAL_KEYS):
            key = "audio" if "audio" in name else "vision"
            g = comp(key, "multimodal")
        elif _has(name, HEAD_KEYS):
            g = comp("lm_head", "embeddings")
        elif _has(name, EMBED_KEYS):
            g = comp("token_embeddings", "embeddings")
        elif "embed" in name or "ngram" in name or "engram" in name:
            g = comp("auxiliary_embeddings", "embeddings")
        elif _has(name, NORM_KEYS):
            g = comp("final_norm", "normalization")
        else:
            g = comp("other", "other")
        g.tensors.append(name)
        g.params += params
        g.bytes += t.nbytes

    layer_list = [layers[i] for i in sorted(layers)]
    for layer in layer_list:
        layer.expert_bytes = sum(ckpt.tensors[n].nbytes for n in layer.expert_tensors) + sum(
            ckpt.tensors[n].nbytes for ns in layer.unstacked_expert_tensors.values() for n in ns
        )
        if layer.expert_tensors or layer.unstacked_expert_tensors:
            layer.mlp = "moe"
        if num_experts == 0 and layer.unstacked_expert_tensors:
            num_experts = len(layer.unstacked_expert_tensors)

    layer_types = ckpt.cfg("layer_types")
    fai = ckpt.cfg("full_attention_interval")
    if isinstance(layer_types, list) and len(layer_types) == len(layer_list):
        for layer, lt in zip(layer_list, layer_types):
            lt = str(lt)
            if "linear" in lt or "mamba" in lt or "delta" in lt:
                layer.attention = "linear"
            elif "sliding" in lt or "local" in lt:
                layer.attention = "sliding"
            elif layer.attention == "none":
                layer.attention = "full"
    if inkling and isinstance((local_ids := ckpt.cfg("local_layer_ids")), list):
        for layer in layer_list:
            layer.attention = "sliding" if layer.index in local_ids else "full"

    kind = []
    if any(layer.mlp == "moe" for layer in layer_list):
        kind.append("moe")
    else:
        kind.append("dense")
    if any(layer.attention == "linear" for layer in layer_list):
        kind.append("hybrid")
    if any(c.category == "multimodal" for c in components.values()) or (inkling and "vision_config" in ckpt.config):
        kind.append("multimodal")
    if "mtp" in components:
        kind.append("mtp")

    pattern = "".join(
        {"full": "A", "sliding": "S", "linear": "L", "none": "-"}[layer.attention] for layer in layer_list
    )
    tied = bool(ckpt.cfg("tie_word_embeddings", default=False)) or "lm_head" not in components

    notes = []
    if not kw:
        notes.append("No repeated decoder stack detected: falling back to generic tensor inspection.")
    if declared and len(layer_list) != declared:
        notes.append(f"config declares {declared} layers but {len(layer_list)} found in weights.")
    if ckpt.quantization and not ckpt.ollama_tag:
        q = ckpt.quantization
        notes.append(f"Checkpoint is quantized ({q.get('bits')}-bit, group size {q.get('group_size')}, "
                     f"mode {q.get('mode', 'affine')}).")

    return ArchitectureReport(
        model_path=str(ckpt.path),
        model_type=str(ckpt.config.get("model_type", "unknown")),
        architectures=list(ckpt.config.get("architectures", []) or []),
        kind=kind,
        num_layers=len(layer_list),
        layer_prefix=f"{prefix}{kw}" if kw else "",
        hidden_size=ckpt.cfg("hidden_size", "d_model", "n_embd", "dim"),
        intermediate_size=ckpt.cfg("intermediate_size", "ffn_dim", "n_inner"),
        moe_intermediate_size=ckpt.cfg("moe_intermediate_size", "expert_intermediate_size"),
        num_attention_heads=ckpt.cfg("num_attention_heads", "n_head", "n_heads"),
        num_kv_heads=ckpt.cfg("num_key_value_heads", "n_kv_heads", "num_kv_heads",
                              default=ckpt.cfg("num_attention_heads", "n_head", "n_heads")),
        head_dim=ckpt.cfg("head_dim") or _safe_div(ckpt.cfg("hidden_size"), ckpt.cfg("num_attention_heads")),
        vocab_size=ckpt.cfg("vocab_size"),
        num_experts=num_experts,
        experts_per_token=top_k,
        tied_embeddings=tied,
        quantization=ckpt.quantization,
        total_params=sum(ckpt.logical_params(n) for n in ckpt.tensors),
        total_bytes=ckpt.total_bytes,
        num_files=len(ckpt.weight_files),
        layers=layer_list,
        components=components,
        layer_pattern=pattern,
        full_attention_interval=int(fai) if fai else None,
        layer_types=layer_types if isinstance(layer_types, list) else None,
        max_context=ckpt.cfg("max_position_embeddings", "n_positions", "max_seq_len", "model_max_length"),
        notes=notes,
    )


def _safe_div(a, b):
    try:
        return int(a) // int(b)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _classify_layer_tensor(ckpt: Checkpoint, layer: LayerInfo, name: str, rest: str, shape, num_experts: int):
    if _has(rest, LINEAR_ATTN_KEYS):
        layer.attention = "linear"
    elif _has(rest, FULL_ATTN_KEYS) and layer.attention != "linear":
        layer.attention = "full"

    am = re.match(r"^(self_attn|attention|attn)\.(q|k|v|o)_proj\.weight$", rest)
    if am:
        layer.attn_tensors[am.group(2)] = name
    if _has(rest, SHARED_EXPERT_KEYS):
        layer.has_shared_expert = True
        return
    unstacked = re.search(r"experts\.(\d+)\.", rest)
    if unstacked:
        layer.unstacked_expert_tensors.setdefault(int(unstacked.group(1)), []).append(name)
        return
    if _has(rest, EXPERT_KEYS) and num_experts and shape and shape[0] == num_experts:
        layer.expert_tensors.append(name)
        return
    if is_inkling2(ckpt.config):
        if rest in {"mlp.gate_weight", "mlp.e_score_correction_bias"} and shape and shape[0] == num_experts:
            layer.router_tensors.append(name)
            return
    leaf = rest.rsplit(".", 1)[0]
    if num_experts and shape and shape[0] == num_experts and ("gate" in leaf or "router" in leaf) \
            and "gate_proj" not in leaf and "gate_up" not in leaf:
        layer.router_tensors.append(name)
        return
    if name.endswith(".weight") and ("mlp" in rest or "feed_forward" in rest or "ffn" in rest):
        for role, keys in (("gate", ("gate_proj", "w1")), ("up", ("up_proj", "w3")), ("down", ("down_proj", "w2"))):
            if any(f".{k}." in f".{rest}" for k in keys):
                layer.mlp_tensors[role] = name
                if layer.mlp == "none":
                    layer.mlp = "dense"
    elif ("mlp" in rest or "feed_forward" in rest) and layer.mlp == "none":
        layer.mlp = "dense"
