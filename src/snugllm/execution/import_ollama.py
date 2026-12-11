"""Copy a local Ollama MLX model into a standalone checkpoint directory."""
import json
import shutil
import tempfile
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ..adapters.qwen4 import Qwen4MoEAdapter
from ..adapters.registry import get_adapter, uses_vlm, vlm_runtime_problem
from ..discovery.architecture import analyze
from ..io.checkpoint import Checkpoint
from ..io.integrity import digest, file_sha256
from ..io.ollama import JSON_LAYER, TENSOR_LAYER, _blob, _read_object, mlx_manifest
from ..io.safetensors_io import OutTensor, read_header, write_safetensors
from .ollama_qwen4 import convert_global_scale, normalize_qwen4_quantization
from .runner_util import WorkerError, finish_job, job_checkpoint, run_worker
from .surgery import SurgeryError, _guard_disk, _guard_paths, _publish

RECEIPT = "ollama-import.json"


def _signature(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _source_key(manifest: Path, layers: list[dict]) -> str:
    return digest({"manifest": file_sha256(manifest), "layers": layers})


def _runtime_versions() -> dict:
    result = {}
    for package in ("mlx", "mlx-vlm"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def _copy_hashes(checkpoint: Path) -> dict[str, str]:
    paths = sorted(p for p in checkpoint.iterdir() if p.name != RECEIPT)
    if any(p.is_symlink() or not p.is_file() for p in paths):
        raise SurgeryError("Checkpoint copy contains redirected files or subdirectories.")
    before = [_signature(p) for p in paths]
    hashes = {}
    for path in paths:
        job_checkpoint()
        hashes[path.name] = file_sha256(path)
    if paths != sorted(p for p in checkpoint.iterdir() if p.name != RECEIPT) or before != [_signature(p) for p in paths]:
        raise SurgeryError("Checkpoint copy changed while calculating its hashes.")
    return hashes


def _read_receipt(tag: str, out: Path) -> dict:
    receipt_path = out / RECEIPT
    if out.is_symlink() or not out.is_dir() or receipt_path.is_symlink():
        raise SurgeryError("Existing checkpoint directory is redirected or unavailable.")
    try:
        receipt = _read_object(receipt_path)
    except (OSError, ValueError) as e:
        raise SurgeryError("Existing directory has no reusable Ollama import receipt. Choose another destination.") from e
    if (receipt.get("source") != tag or receipt.get("runtime_verified") is not True
            or not isinstance(receipt.get("source_identity"), dict) or not isinstance(receipt.get("file_sha256"), dict)
            or receipt.get("runtime_versions") != _runtime_versions()):
        raise SurgeryError("Existing directory has no verified receipt for this tag and runtime. Choose another destination.")
    return receipt


def ollama_copy_available(tag: str, destination: str | Path) -> bool:
    """Check whether an existing copy is a candidate for verified reuse."""
    try:
        _read_receipt(tag, Path(destination).expanduser())
    except SurgeryError:
        return False
    return True


def _prepare(tag: str):
    info = mlx_manifest(tag)
    if info is None:
        raise ValueError("Enter an Ollama model tag such as qwen4:35b-a3b-nvfp4.")
    root, manifest, layers = info
    manifest_key = _source_key(manifest, layers)
    assets = {}
    weights = {}
    compat_tokenizer = {}
    for layer in layers:
        media, name = layer.get("mediaType"), layer.get("name")
        if media == TENSOR_LAYER:
            source = _blob(root, layer.get("digest"))
            weights.setdefault(source, name)
        elif media == JSON_LAYER and isinstance(name, str) and name in {
            "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json",
            "tokenizer-compat/chat_template.jinja", "tokenizer-compat/special_tokens_map.json",
        }:
            compat_tokenizer[Path(name).name] = _blob(root, layer.get("digest"))
        elif (media == JSON_LAYER and isinstance(name, str) and name == Path(name).name
              and name.endswith((".json", ".jinja", ".txt", ".model"))
              and not name.startswith(".") and name not in {"model.safetensors.index.json", "manifest.json", RECEIPT}):
            assets[name] = _blob(root, layer.get("digest"))
    if "config.json" not in assets:
        raise ValueError("The Ollama model has no standalone config.json.")
    config = _read_object(assets["config.json"])
    adapter = get_adapter(config)
    if isinstance(adapter, Qwen4MoEAdapter):
        if "tokenizer.json" in compat_tokenizer:
            assets.update(compat_tokenizer)
        elif "chat_template.jinja" in compat_tokenizer:
            assets.setdefault("chat_template.jinja", compat_tokenizer["chat_template.jinja"])
        if "tokenizer.json" not in assets:
            raise ValueError("The Ollama Qwen4 model is missing tokenizer.json, including under tokenizer-compat/.")
    elif not any(key.startswith("tokenizer") for key in assets):
        raise ValueError("The Ollama model has no standalone tokenizer files.")
    if problem := vlm_runtime_problem(adapter):
        raise SurgeryError(problem)

    headers = {source: read_header(source) for source in weights}
    translated, renames = None, {}
    if isinstance(adapter, Qwen4MoEAdapter):
        recorded = {name: tensor for _, header in headers.values() for name, tensor in header.items()}
        translated, renames = normalize_qwen4_quantization(config, recorded)

    tensors, shards = {}, {}
    for i, (source, layer_name) in enumerate(weights.items(), 1):
        metadata, header = headers[source]
        shard = "mtp.safetensors" if layer_name == "mtp.safetensors" else f"model-{i:05d}.safetensors"
        if shard in shards:
            raise ValueError(f"Ollama lists multiple blobs for {shard}.")
        outputs, rewrite = [], False
        for name, tensor in header.items():
            target = renames.get(name, name)
            if name.startswith("model.llm.layers.") and name.endswith(
                (".mlp.experts.w13_weight.scale", ".mlp.experts.w2_weight.scale")
            ):
                target = name.removesuffix(".scale") + "_scale"
            if target in tensors:
                raise ValueError(f"Ollama contains conflicting tensor layouts for '{target}'.")
            # MLX-VLM interprets E8M0 scale bytes through a U8 view.
            packed_scale = name in renames and target.endswith(".scales")
            dtype = ("U8" if tensor.dtype == "F8_E8M0" or (packed_scale and tensor.dtype == "F8_E4M3")
                     else tensor.dtype)
            rewrite |= target != name or dtype != tensor.dtype
            tensors[target] = replace(tensor, name=target, dtype=dtype, file=Path(shard))
            if name in renames and name.endswith(".global_scale"):
                outputs.append(convert_global_scale(tensor, target))
            else:
                outputs.append(replace(OutTensor.copy(tensor, target), dtype=dtype))
        shards[shard] = (source, metadata, outputs if rewrite else None)
    config = translated if translated is not None else config
    report = analyze(Checkpoint(manifest, config, tensors, list(map(Path, shards))))
    capability = get_adapter(config, report).capability("experts", report)
    vlm = uses_vlm(config)
    if vlm and not capability.executable:
        raise SurgeryError(f"This Ollama tensor layout cannot be pruned: {capability.reason}")
    weight_map = {name: tensor.file.name for name, tensor in tensors.items() if tensor.file.name != "mtp.safetensors"}
    if not weight_map:
        raise ValueError("The Ollama model has no main checkpoint tensors.")
    return root, assets, shards, weight_map, report.model_type, capability, vlm, manifest_key, translated


def ollama_import_problem(tag: str) -> str | None:
    try:
        _prepare(tag)
    except (OSError, SurgeryError, ValueError) as e:
        return str(e)
    return None


def import_ollama(tag: str, destination: str | Path, progress=None) -> dict:
    if progress:
        progress(0.0, "checking the Ollama tensor layout and MLX runtime")
    root, assets, shards, weight_map, model_type, capability, vlm, manifest_key, translated = _prepare(tag)
    source_files = {*assets.values(), *(source for source, _, _ in shards.values())}

    def source_identity(key=manifest_key):
        return {"manifest": key, "blobs": {str(p.relative_to(root)): _signature(p) for p in source_files}}

    source_snapshot = source_identity()

    def assert_same_source():
        current_root, manifest, layers = mlx_manifest(tag)
        if current_root != root or source_identity(_source_key(manifest, layers)) != source_snapshot:
            raise SurgeryError("The installed Ollama model changed during this job. Re-open the tag and retry.")

    out = Path(destination).expanduser()
    out = out.parent.resolve() / out.name
    response = {"path": str(out), "model_type": model_type, "expert_pruning": capability.to_dict()}
    if out.exists() and not out.is_symlink():
        receipt = _read_receipt(tag, out)
        if receipt["source_identity"] != source_snapshot:
            raise SurgeryError("The installed Ollama weights changed since this copy was verified. Choose another destination.")
        if progress:
            progress(0.1, "verifying existing checkpoint copy against its receipt")
        if _copy_hashes(out) != receipt["file_sha256"]:
            raise SurgeryError("The existing checkpoint copy differs from its verified receipt. Choose another destination.")
        assert_same_source()
        return {**response, "runtime_verified": True, "reused": True}
    _guard_paths(root, out)
    _guard_disk(out, sum(source.stat().st_size for source in assets.values()) +
                sum(source.stat().st_size for source, _, _ in shards.values()))
    with tempfile.TemporaryDirectory(prefix=".snugllm-import-", dir=out.parent) as work:
        stage = Path(work) / "checkpoint"
        stage.mkdir()
        for name, source in assets.items():
            if model_type in ("qwen4_moe", "qwen4_moe_text") and name in {
                "config.json", "processor_config.json", "preprocessor_config.json",
                "video_preprocessor_config.json", "tokenizer_config.json",
            }:
                data = translated if name == "config.json" and translated is not None else _read_object(source)
                data.pop("auto_map", None)
                if name == "tokenizer_config.json":
                    data.pop("tokenizer_file", None)
                    data["tokenizer_class"] = "PreTrainedTokenizerFast"
                (stage / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            else:
                shutil.copyfile(source, stage / name)
        for i, (shard, (source, metadata, outputs)) in enumerate(shards.items(), 1):
            if outputs is not None:
                write_safetensors(stage / shard, outputs, metadata)
            else:
                shutil.copyfile(source, stage / shard)
            if progress:
                progress(0.02 + 0.88 * i / len(shards), f"copying tensor blob {i}/{len(shards)}")
        (stage / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}, indent=2), encoding="utf-8")
        runtime_verified = False
        if vlm:
            if progress:
                progress(0.95, "checking that the standalone checkpoint loads and generates text")
            try:
                result = run_worker("load_check", {"path": str(stage)}, timeout=1800)
            except (WorkerError, MemoryError) as e:
                raise SurgeryError(f"Standalone runtime check failed for '{tag}': {e}") from e
            if not result.get("generation_tokens"):
                raise SurgeryError(f"Standalone runtime check for '{tag}' generated no tokens.")
            runtime_verified = True
        if progress:
            progress(0.97, "recording verified checkpoint file hashes" if runtime_verified else "finalizing checkpoint copy")
        stored_hashes = _copy_hashes(stage) if runtime_verified else {}
        assert_same_source()
        (stage / RECEIPT).write_text(json.dumps({
            "source": tag, "model_type": model_type, "expert_pruning": capability.to_dict(),
            "source_identity": source_snapshot, "file_sha256": stored_hashes,
            "runtime_versions": _runtime_versions(), "runtime_verified": runtime_verified,
        }, indent=2), encoding="utf-8")
        finish_job()
        _publish(stage, out)
    return {**response, "runtime_verified": runtime_verified, "reused": False}
