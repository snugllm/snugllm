"""Vocabulary trimming with consistent tokenizer surgery (B9, NN-08, R-08).

Supported: byte-level BPE tokenizers (tokenizer.json), e.g. Qwen, Llama-3, GPT-style.
Kept tokens = tokens used by the user's corpus + all special/added tokens + the byte
alphabet + the merge-closure (both parents of every kept merged token). Because
every byte stays representable, *any* text still tokenizes; removed tokens are
spelled with shorter pieces. All ids are remapped consistently in the vocabulary,
merges, added tokens, post-processor, tokenizer_config, generation_config and
config.json, and the old→new id map is written to `vocab_map.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

ID_KEYS = ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id", "sep_token_id", "cls_token_id",
           "decoder_start_token_id", "image_token_id", "video_token_id", "audio_token_id")


def supported(model_path: str | Path) -> tuple[bool, str]:
    p = Path(model_path) / "tokenizer.json"
    if not p.exists():
        return False, "No tokenizer.json (only byte-level BPE tokenizer.json is supported)."
    t = json.loads(p.read_text(encoding="utf-8"))
    m = t.get("model", {})
    if m.get("type") != "BPE":
        return False, f"Tokenizer model type {m.get('type')} is not BPE."
    if "ByteLevel" not in json.dumps(t.get("pre_tokenizer")) and "ByteLevel" not in json.dumps(t.get("decoder")):
        return False, "Not a byte-level BPE tokenizer: removing tokens could make text unrepresentable."
    if m.get("byte_fallback"):
        return False, "byte_fallback tokenizers are not supported."
    return True, "byte-level BPE"


def _merges(model: dict) -> list[tuple[str, str]]:
    out = []
    for m in model.get("merges", []):
        a, b = (m.split(" ", 1) if isinstance(m, str) else m)
        out.append((a, b))
    return out


def plan_vocabulary(model_path: str | Path, corpus: str | Path, extra_keep: int = 0) -> dict:
    from tokenizers import Tokenizer

    model_path = Path(model_path)
    ok, why = supported(model_path)
    if not ok:
        raise ValueError(why)
    tj = json.loads((model_path / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: dict[str, int] = tj["model"]["vocab"]
    id2tok = {i: t for t, i in vocab.items()}
    merges = _merges(tj["model"])
    parents = {a + b: (a, b) for a, b in merges}
    tok = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    text = Path(corpus).expanduser().read_text(errors="ignore", encoding="utf-8")
    used: set[int] = set()
    for chunk in [text[i:i + 200_000] for i in range(0, len(text), 200_000)] or [""]:
        used.update(tok.encode(chunk, add_special_tokens=False).ids)
    keep = {i for i in used if i in id2tok}
    keep |= {i for t, i in vocab.items() if t not in parents}  # byte alphabet / base tokens
    added = {a["id"] for a in tj.get("added_tokens", [])}
    cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    for sec in (cfg, cfg.get("text_config") or {}):
        for k in ID_KEYS:
            v = sec.get(k)
            for x in (v if isinstance(v, list) else [v]):
                if isinstance(x, int):
                    added.add(x)
    stack = [id2tok[i] for i in keep]
    while stack:  # merge closure
        t = stack.pop()
        if t in parents:
            for p in parents[t]:
                pid = vocab.get(p)
                if pid is not None and pid not in keep:
                    keep.add(pid)
                    stack.append(p)
    keep_ids = sorted(keep | added)
    return {"keep_ids": keep_ids, "old_to_new": {o: n for n, o in enumerate(keep_ids)},
            "original_vocab_size": cfg.get("vocab_size") or (cfg.get("text_config") or {}).get("vocab_size"),
            "corpus": str(Path(corpus).expanduser()), "corpus_tokens_used": len(used)}


def _remap(v, m):
    if isinstance(v, list):
        return [m.get(x, x) if isinstance(x, int) else x for x in v]
    return m.get(v, v) if isinstance(v, int) else v


def rewrite_config_ids(cfg: dict, plan: dict) -> None:
    m = {int(k): v for k, v in plan["old_to_new"].items()}
    for sec in (cfg, cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}):
        if "vocab_size" in sec:
            sec["vocab_size"] = len(plan["keep_ids"])
        for k in ID_KEYS:
            if k in sec:
                sec[k] = _remap(sec[k], m)


def write_tokenizer(src: Path, out: Path, plan: dict) -> None:
    m = {int(k): v for k, v in plan["old_to_new"].items()}
    tj = json.loads((src / "tokenizer.json").read_text(encoding="utf-8"))
    model = tj["model"]
    old_vocab = model["vocab"]
    new_vocab = {t: m[i] for t, i in old_vocab.items() if i in m}
    kept_tokens = set(new_vocab)
    raw = model.get("merges", [])
    new_merges = []
    for entry, (a, b) in zip(raw, _merges(model)):
        if a in kept_tokens and b in kept_tokens and (a + b) in kept_tokens:
            new_merges.append(entry)
    model["vocab"] = dict(sorted(new_vocab.items(), key=lambda kv: kv[1]))
    model["merges"] = new_merges
    tj["added_tokens"] = [dict(a, id=m[a["id"]]) for a in tj.get("added_tokens", []) if a["id"] in m]
    pp = tj.get("post_processor")

    def fix_pp(node):
        if isinstance(node, dict):
            if node.get("type") == "TemplateProcessing":
                for spec in node.get("special_tokens", {}).values():
                    spec["ids"] = [m.get(i, i) for i in spec.get("ids", [])]
            for k in ("sep", "cls"):
                if isinstance(node.get(k), list) and len(node[k]) == 2:
                    node[k][1] = m.get(node[k][1], node[k][1])
            for v in node.get("processors", []) or []:
                fix_pp(v)
    fix_pp(pp)
    (out / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")
    tc = out / "tokenizer_config.json"
    if tc.exists():
        c = json.loads(tc.read_text(encoding="utf-8"))
        if isinstance(c.get("added_tokens_decoder"), dict):
            c["added_tokens_decoder"] = {str(m[int(k)]): v for k, v in c["added_tokens_decoder"].items()
                                         if int(k) in m}
        tc.write_text(json.dumps(c, indent=2, ensure_ascii=False), encoding="utf-8")
    gc = out / "generation_config.json"
    if gc.exists():
        g = json.loads(gc.read_text(encoding="utf-8"))
        for k in ID_KEYS:
            if k in g:
                g[k] = _remap(g[k], m)
        gc.write_text(json.dumps(g, indent=2), encoding="utf-8")
    if (out / "vocab.json").exists():
        (out / "vocab.json").write_text(json.dumps(model["vocab"], ensure_ascii=False), encoding="utf-8")
    if (out / "merges.txt").exists():
        lines = ["#version: 0.2"] + [e if isinstance(e, str) else " ".join(e) for e in new_merges]
        (out / "merges.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "vocab_map.json").write_text(json.dumps({"new_to_old": plan["keep_ids"], "corpus": plan["corpus"],
                                                     "original_vocab_size": plan["original_vocab_size"]}), encoding="utf-8")


def verify_tokenizer(out_dir: str | Path, plan: dict) -> tuple[bool, str]:
    from tokenizers import Tokenizer

    from ..analysis.calibration import CATEGORIES, holdout
    out_dir = Path(out_dir)
    tok = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    n = len(plan["keep_ids"])
    samples = [t for c in CATEGORIES for t in holdout(c)[0]]
    samples.append(Path(plan["corpus"]).read_text(errors="ignore", encoding="utf-8")[:5000])
    for s in samples:
        ids = tok.encode(s, add_special_tokens=False).ids
        if any(i >= n for i in ids):
            return False, "token id beyond new vocab size"
        if tok.decode(ids, skip_special_tokens=False) != s:
            return False, f"round-trip mismatch on: {s[:40]!r}"
    tj = json.loads((out_dir / "tokenizer.json").read_text(encoding="utf-8"))
    for a in tj.get("added_tokens", []):
        if tok.token_to_id(a["content"]) != a["id"] or a["id"] >= n:
            return False, f"special token {a['content']!r} id inconsistent"
    return True, f"{len(samples)} texts round-trip exactly; vocab {plan['original_vocab_size']} → {n}"
