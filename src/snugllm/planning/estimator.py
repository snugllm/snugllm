"""Consequence estimator: exact sizes, separate memory figures, labelled risk class.

Sizes are `theoretical` (exact arithmetic from tensor shapes). Speed is a
bandwidth-bound `theoretical` upper bound (NN-06). Quality is a risk *class*
with evidence + confidence, never a fabricated percentage (R-16, ADR-004).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from ..adapters.base import Adapter
from ..adapters.registry import uses_vlm
from ..discovery.architecture import ArchitectureReport
from ..discovery.hardware import Hardware, resident_calibration_bytes
from ..evidence import Confidence, Evidence, labelled
from ..io.checkpoint import Checkpoint
from .plan import Plan

QUANT_RISK = {8: 2, 6: 4, 5: 7, 4: 12, 3: 35, 2: 70}
GiB = 2**30


@dataclass
class RiskItem:
    operation: str
    risk_class: str
    rationale: str
    evidence: str
    confidence: str
    score: float  # internal ranking score only — not a quality percentage


@dataclass
class Estimate:
    sizes: dict
    memory: dict
    speed: dict
    risk_class: str
    risk_confidence: str
    risk_items: list[RiskItem]
    experts_kept: int | None
    mlp_neurons_removed: int
    new_intermediate_size: int | None
    layers_removed: list[int]
    kv_heads_kept: int | None = None
    vocab_kept: int | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    _score: float = 0.0

    # flat accessors used by optimizer / policy
    @property
    def final_bytes(self) -> int:
        return self.sizes["final_checkpoint_bytes"]["value"]

    @property
    def runtime_bytes(self) -> int:
        return self.memory["runtime_bytes"]["value"]

    @property
    def score(self) -> float:
        return self._score

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("_score", None)
        return d


def risk_class(score: float) -> str:
    if score < 10:
        return "Low"
    if score < 25:
        return "Moderate"
    if score < 50:
        return "High"
    return "Severe"


# ------------------------------------------------------------ selection helpers
def experts_to_keep(report: ArchitectureReport, ratio: float) -> int | None:
    if not report.num_experts or not report.moe_layers or not ratio:
        return None
    E, k = report.num_experts, report.experts_per_token or 1
    floor = min(E, max(2 * k, k + 1))
    return max(min(E - int(round(E * ratio)), E), floor)


def kv_groups_to_keep(report: ArchitectureReport, ratio: float) -> int | None:
    kv = report.num_kv_heads or 0
    if not ratio or kv < 2:
        return None
    return max(1, kv - int(round(kv * ratio)))


def attn_norm_rows(ckpt: Checkpoint, report: ArchitectureReport, layer) -> dict[str, str]:
    """Attention-side 1-D tensors laid out per head (e.g. OLMo2 q_norm over all heads): name -> 'q' | 'kv'."""
    hd, hq, hkv = report.head_dim or 0, report.num_attention_heads or 0, report.num_kv_heads or 0
    aux = {n for w in layer.attn_tensors.values() for n in attn_aux(ckpt, w)}
    out = {}
    for n in layer.tensors:
        t = ckpt.tensors[n]
        if n in aux or ".self_attn." not in n or len(t.shape) != 1:
            continue
        if t.shape[0] == hq * hd:
            out[n] = "q"
        elif t.shape[0] == hkv * hd:
            out[n] = "kv"
    return out


def attn_aux(ckpt: Checkpoint, wname: str) -> list[str]:
    base = wname[: -len(".weight")]
    return [base + s for s in (".weight", ".scales", ".biases", ".bias") if base + s in ckpt.tensors]


def mlp_block(ckpt: Checkpoint, report: ArchitectureReport) -> int:
    for layer in report.layers:
        down = layer.mlp_tensors.get("down")
        if down and ckpt.quant_bits_for(down):
            return ckpt.group_size_for(down) or 64
    return 64 if (report.intermediate_size or 0) % 64 == 0 else 1


def mlp_neurons_to_remove(ckpt: Checkpoint, report: ArchitectureReport, ratio: float) -> int:
    inter = report.intermediate_size
    if not ratio or not inter:
        return 0
    blk = mlp_block(ckpt, report)
    n = int(round(inter * ratio / blk)) * blk
    return max(0, min(n, inter - blk))


def select_layers(report: ArchitectureReport, adapter: Adapter, count: int, importance=None) -> list[int]:
    """Choose `count` layers to remove. Uses calibration scores when present, otherwise the
    deep-middle-redundancy heuristic (ShortGPT). Selection is a *proposal*: it never authorizes
    deletion by itself (R-01)."""
    if count <= 0:
        return []
    n = report.num_layers
    g = adapter.layer_group_size(report)
    protected = adapter.protected_layers(report)
    scores = importance.layer_scores if importance is not None and importance.layer_scores else None
    if g > 1:
        groups = [k for k in range(n // g) if not any((k * g + j) in protected for j in range(g))]
        if scores:
            key = lambda k: sum(scores.get(k * g + j, 0.0) for j in range(g))
        else:
            tgt = 0.72 * (n // g - 1)
            key = lambda k: abs(k - tgt)
        chosen = sorted(groups, key=key)[: max(1, round(count / g))]
        return sorted(k * g + j for k in chosen for j in range(g))
    cands = [i for i in range(n) if i not in protected and i >= 2]
    if scores:
        cands.sort(key=lambda i: scores.get(i, float("inf")))
    else:
        tgt = 0.72 * (n - 1)
        cands.sort(key=lambda i: abs(i - tgt))
    return sorted(cands[:count])


def recipe_bits(name: str, report: ArchitectureReport, recipe: str | None, default_bits: int) -> int:
    """Replicates mlx-lm's mixed_quant_predicate (Q*_K_M-style) to estimate per-tensor bits."""
    from .plan import QUANT_RECIPES
    if not recipe or recipe not in QUANT_RECIPES:
        return default_bits
    low, high = QUANT_RECIPES[recipe]
    n = report.num_layers
    m = re.search(r"layers\.(\d+)\.", name)
    idx = int(m.group(1)) if m else 0
    more = idx < n // 8 or idx >= 7 * n // 8 or (idx - n // 8) % 3 == 2
    if ("v_proj" in name or "down_proj" in name) and more:
        return high
    if "lm_head" in name:
        return high
    return low


def quantizable(ckpt: Checkpoint, name: str, group_size: int) -> bool:
    if not name.endswith(".weight"):
        return False
    if ckpt.quant_bits_for(name):
        return True
    t = ckpt.tensors[name]
    if len(t.shape) < 2 or t.dtype not in ("BF16", "F16", "F32"):
        return False
    return "norm" not in name and t.shape[-1] % group_size == 0


# ------------------------------------------------------------------- estimate
def estimate(ckpt: Checkpoint, report: ArchitectureReport, plan: Plan, adapter: Adapter,
             hw: Hardware | None = None, importance=None) -> Estimate:
    warnings: list[str] = []
    errors: list[str] = []
    removed = set(i for i in plan.remove_layers if 0 <= i < report.num_layers)
    keep_e = experts_to_keep(report, plan.expert_prune_ratio)
    if plan.expert_prune_ratio and keep_e is None:
        errors.append("Expert pruning requested but no routed experts exist.")
    E = report.num_experts or 1
    e_frac = keep_e / E if keep_e else 1.0

    has_dense_mlp = any(l.mlp == "dense" and len(l.mlp_tensors) == 3 for l in report.layers)
    rm_neurons = mlp_neurons_to_remove(ckpt, report, plan.mlp_prune_ratio) if has_dense_mlp else 0
    if plan.mlp_prune_ratio and not has_dense_mlp:
        errors.append("MLP pruning requested but no dense gated MLP exists.")
    m_frac = 1 - rm_neurons / report.intermediate_size if rm_neurons else 1.0
    keep_kv = kv_groups_to_keep(report, plan.attn_group_prune_ratio)
    a_frac = keep_kv / report.num_kv_heads if keep_kv else 1.0
    vocab_kept = None
    if plan.vocab_corpus:
        try:
            from ..execution.vocab import plan_vocabulary
            vocab_kept = len(plan_vocabulary(ckpt.path, plan.vocab_corpus)["keep_ids"])
        except Exception as e:  # reported, never silently ignored
            errors.append(f"vocabulary: {e}")
    v_frac = vocab_kept / report.vocab_size if vocab_kept and report.vocab_size else 1.0

    src_bits = int(report.quantization["bits"]) if report.quantization else None
    if plan.quant_bits and src_bits and plan.quant_bits > src_bits:
        warnings.append(f"Target {plan.quant_bits}-bit > source {src_bits}-bit: size grows, lost precision is not "
                        "recovered.")

    drop: set[str] = set()
    if plan.drop_mtp and "mtp" in report.components:
        drop.update(report.components["mtp"].tensors)
    if plan.drop_multimodal:
        for c in report.components.values():
            if c.category == "multimodal":
                drop.update(c.tensors)

    frac: dict[str, float] = {}
    expert_names: set[str] = set()
    for layer in report.layers:
        if layer.index in removed:
            for t in layer.tensors:
                frac[t] = 0.0
            continue
        unstacked = [t for ts in layer.unstacked_expert_tensors.values() for t in ts]
        expert_names.update(layer.expert_tensors, unstacked)
        if keep_e:
            for t in layer.expert_tensors + layer.router_tensors + unstacked:
                frac[t] = e_frac
        if keep_kv and len(layer.attn_tensors) == 4:
            for w in layer.attn_tensors.values():
                for nm in attn_aux(ckpt, w):
                    if not nm.endswith(".bias") or not nm.startswith(layer.attn_tensors["o"][:-len("weight")]):
                        frac[nm] = a_frac
            for nm in attn_norm_rows(ckpt, report, layer):
                frac[nm] = a_frac
        if rm_neurons and len(layer.mlp_tensors) == 3:
            for w in layer.mlp_tensors.values():
                base = w[: -len(".weight")]
                for suf in (".weight", ".scales", ".biases", ".bias"):
                    if base + suf in ckpt.tensors:
                        frac[base + suf] = m_frac
    for t in drop:
        frac[t] = 0.0
    if vocab_kept:
        for key in ("token_embeddings", "lm_head"):
            c = report.components.get(key)
            if c:
                for t in c.tensors:
                    if ckpt.tensors[t].shape and ckpt.tensors[t].shape[0] == report.vocab_size:
                        frac[t] = v_frac

    bits, gs = plan.quant_bits, plan.quant_group_size
    top_k = report.experts_per_token or E
    struct_b = final_b = final_p = active = orig_active = 0.0
    for name, t in ckpt.tensors.items():
        f = frac.get(name, 1.0)
        p = ckpt.logical_params(name)
        struct_b += t.nbytes * f
        final_p += p * f
        is_qaux = name.endswith((".scales", ".biases")) and ckpt.quant_bits_for(name.rsplit(".", 1)[0] + ".weight")
        if bits and is_qaux:
            b = 0.0
        elif bits and quantizable(ckpt, name, gs):
            b = p * f * (recipe_bits(name, report, plan.quant_recipe, bits) / 8 + 4 / gs)
        else:
            b = t.nbytes * f
        final_b += b
        base_w = name.rsplit(".", 1)[0] + ".weight"
        if name in expert_names or base_w in expert_names:
            active += b * min(top_k / max(keep_e or E, 1), 1.0)
            orig_active += t.nbytes * min(top_k / E, 1.0)
        else:
            active += b
            orig_active += t.nbytes

    kept_attn = [l for l in report.layers if l.index not in removed and l.attention in ("full", "sliding")]
    kv_heads = keep_kv or report.num_kv_heads or report.num_attention_heads or 0
    kv = 2 * len(kept_attn) * kv_heads * (report.head_dim or 0) * 2 * plan.context_length
    load_mem = final_b + 0.3 * GiB
    runtime = load_mem + kv + 0.5 * GiB
    largest = max((t.nbytes for t in ckpt.tensors.values()), default=0)
    surgery_mem = 64 * 2**20 + 32 * 2**20
    quant_mem = struct_b * 0.25 + largest * 4 if bits else 0
    calib_mem = (resident_calibration_bytes(ckpt.total_bytes) if uses_vlm(ckpt.config)
                 else ckpt.total_bytes + 1.0 * GiB + (report.hidden_size or 0) * 2048 * 4 * 8)
    temp_disk = struct_b + (final_b if bits else 0)

    usable = hw.usable_bytes if hw else None
    fits = runtime <= usable if usable else None
    if usable and not fits:
        warnings.append(f"Runtime memory ≈{runtime / GiB:.1f} GB exceeds the usable budget {usable / GiB:.1f} GB "
                        "(checkpoint fitting on disk does not mean it fits in memory — NN-07).")
    if hw and temp_disk > hw.free_disk_bytes:
        errors.append(f"Not enough free disk: needs ≈{temp_disk / GiB:.1f} GB.")

    # ---------------------------------------------------------------- risk
    items: list[RiskItem] = []

    def add(op, score, why, basis):
        ev = Evidence(basis)
        items.append(RiskItem(op, risk_class(score), why, ev.value,
                              (Confidence.MEDIUM if ev == Evidence.CALIBRATION else Confidence.LOW).value, score))

    n = report.num_layers
    if removed:
        f = len(removed) / n
        s, basis = f * 250, "heuristic"
        if importance is not None and importance.layer_scores:
            tot = sum(importance.layer_scores.values()) or 1
            share = sum(importance.layer_scores.get(i, 0) for i in removed) / tot
            s *= min(max(share / f, 0.3), 2.0)
            basis = importance.evidence
        add("layers", s, f"Removing {len(removed)}/{n} decoder layers ({f:.0%}).", basis)
        if f > 0.25:
            warnings.append("More than 25% of layers removed: large quality loss is likely without healing.")
    if keep_e:
        f = 1 - e_frac
        s, basis = f * 120, "heuristic"
        if importance is not None and importance.expert_scores:
            shares = []
            for scores in importance.expert_scores.values():
                srt = sorted(scores)
                shares.append(sum(srt[: E - keep_e]) / (sum(srt) or 1))
            share = sum(shares) / max(len(shares), 1)
            s *= min(max(share / max(f, 1e-6), 0.2), 2.0)
            basis = importance.evidence
        if keep_e <= 2 * (report.experts_per_token or 1):
            s += 25
            warnings.append("Very few experts remain relative to experts-per-token.")
        add("experts", s, f"Keeping {keep_e}/{E} routed experts in each MoE layer.", basis)
        if "multimodal" in report.kind:
            warnings.append("Multimodal model: text-only calibration can remove experts needed for vision/audio "
                            "(R-13).")
    if keep_kv:
        f = 1 - a_frac
        basis = importance.evidence if importance is not None and getattr(importance, "head_scores", None) \
            else "heuristic"
        add("attention_heads", f * 160, f"Keeping {keep_kv}/{report.num_kv_heads} key/value groups "
            f"({keep_kv * (report.num_attention_heads // report.num_kv_heads)} query heads) per attention layer.", basis)
    if vocab_kept:
        add("vocabulary", (1 - v_frac) * 40, f"Keeping {vocab_kept}/{report.vocab_size} tokens; removed tokens are "
            "spelled with shorter pieces (longer sequences, possible quality change on unseen text).", "heuristic")
        warnings.append("Vocabulary trimming changes the tokenizer: it is recorded and reversible only by using "
                        "the original checkpoint (NN-08).")
    if plan.heal_steps:
        add("healing", 3, f"{plan.heal_steps} LoRA healing steps on calibration data; effect is only known "
            "after measurement.", "heuristic")
    if rm_neurons:
        f = rm_neurons / report.intermediate_size
        basis = importance.evidence if importance is not None and importance.mlp_scores else "heuristic"
        add("mlp_neurons", f * 150, f"Removing {rm_neurons}/{report.intermediate_size} MLP neurons per layer.", basis)
    if bits:
        s = QUANT_RISK.get(bits, 20)
        if plan.quant_recipe:
            s *= 0.7
        if src_bits and bits >= src_bits:
            s = 1.0
        add("quantization", s, (f"mixed {plan.quant_recipe} (sensitive v/down/lm_head at higher bits)"
                                if plan.quant_recipe else f"{bits}-bit affine quantization") + f", group size {gs}"
            + (f" (source is {src_bits}-bit)" if src_bits else "") + ".", "heuristic")
    if plan.drop_mtp and "mtp" in report.components:
        add("drop_mtp", 0, "MTP heads only affect speculative decoding.", "heuristic")
    if plan.drop_multimodal and drop:
        add("drop_multimodal", 0, "Text quality unaffected; image/audio capability removed.", "heuristic")

    survive = 1.0
    for it in items:
        survive *= 1 - min(it.score, 100) / 100
    score = (1 - survive) * 100
    confs = {it.confidence for it in items}
    overall_conf = (Confidence.LOW if Confidence.LOW.value in confs else
                    Confidence.MEDIUM if items else Confidence.HIGH).value

    bw = hw.bandwidth_gbps if hw else None
    tps = bw * 1e9 / active if bw and active else None
    otps = bw * 1e9 / orig_active if bw and orig_active else None
    T = Evidence.THEORETICAL
    return Estimate(
        sizes={
            "original_checkpoint_bytes": labelled(ckpt.total_bytes, T),
            "structural_bytes": labelled(int(struct_b), T),
            "final_checkpoint_bytes": labelled(int(final_b), T),
            "savings_bytes": labelled(int(ckpt.total_bytes - final_b), T),
            "savings_pct": labelled(round(100 * (1 - final_b / ckpt.total_bytes), 2) if ckpt.total_bytes else 0, T),
            "original_params": labelled(report.total_params, T),
            "final_params": labelled(int(final_p), T),
        },
        memory={
            "load_bytes": labelled(int(load_mem), T, "weights + runtime overhead"),
            "kv_cache_bytes": labelled(int(kv), T, f"fp16 K/V for {plan.context_length} tokens, "
                                                     f"{len(kept_attn)} attention layers"),
            "runtime_bytes": labelled(int(runtime), T, "load + KV cache + activations"),
            "calibration_bytes": labelled(int(calib_mem), T, "baseline model + activation capture"),
            "surgery_peak_bytes": labelled(int(max(surgery_mem, quant_mem)), T, "streaming copy buffer"
                                           + (" + quantization working set" if bits else "")),
            "temp_disk_bytes": labelled(int(temp_disk), T),
            "usable_memory_bytes": labelled(usable, T),
            "fits_in_memory": labelled(fits, T),
        },
        speed={
            "active_bytes_per_token": labelled(int(active), T),
            "decode_tps_upper_bound": labelled(round(tps, 1) if tps else None, T,
                                               "memory-bandwidth bound; real speed must be measured (NN-06)"),
            "original_decode_tps_upper_bound": labelled(round(otps, 1) if otps else None, T),
        },
        risk_class=risk_class(score) if items else "None",
        risk_confidence=overall_conf if items else Confidence.HIGH.value,
        risk_items=items,
        experts_kept=keep_e,
        mlp_neurons_removed=rm_neurons,
        new_intermediate_size=(report.intermediate_size - rm_neurons) if rm_neurons else None,
        layers_removed=sorted(removed),
        kv_heads_kept=keep_kv,
        vocab_kept=vocab_kept,
        warnings=warnings,
        errors=errors,
        _score=score,
    )
