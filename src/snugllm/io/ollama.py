"""Discovery and inference measurements for installed local Ollama models."""
from __future__ import annotations

import json
import os
import re
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit

REGISTRY = "registry.ollama.ai"
TENSOR_LAYER = "application/vnd.ollama.image.tensor"
JSON_LAYER = "application/vnd.ollama.image.json"
_PART = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
_TAG = re.compile(rf"(?:(?P<registry>{_PART}(?::[0-9]+)?)/(?={_PART}/))?"
                  rf"(?:(?P<namespace>{_PART})/)?(?P<model>{_PART}):(?P<tag>{_PART})")
_DIGEST = re.compile(r"sha256:([a-f0-9]{64})")
_MAX_METADATA_BYTES = 16 * 1024 * 1024
BENCHMARK_PROMPT = "Explain how a hash table stores and retrieves a key when two keys map to the same bucket."


class OllamaError(RuntimeError):
    pass


def _models_dir() -> Path:
    return Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models").expanduser().resolve()


def _local_host() -> tuple[str, int]:
    address = os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
    try:
        address = urlsplit(address if "://" in address else "//" + address)
        host, port = address.hostname, address.port or 11434
    except ValueError as e:
        raise OllamaError("OLLAMA_HOST does not name a valid local HTTP service.") from e
    if (host not in {"127.0.0.1", "localhost", "::1"} or address.scheme not in {"", "http"}
            or address.username is not None or address.path not in {"", "/"} or address.query or address.fragment):
        raise OllamaError("SnugLLM requires a loopback HTTP Ollama service.")
    return host, port


def _local_request(endpoint: str, payload: dict | None = None, *, timeout: float = 2) -> dict:
    host, port = _local_host()
    connection = HTTPConnection(host, port, timeout=timeout)
    try:
        method = "POST" if payload is not None else "GET"
        connection.request(method, endpoint, json.dumps(payload) if payload is not None else None,
                           {"Content-Type": "application/json"})
        with connection.getresponse() as response:
            raw = response.read(_MAX_METADATA_BYTES + 1)
            if len(raw) > _MAX_METADATA_BYTES:
                raise OllamaError("Ollama returned an oversized response.")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise OllamaError("Ollama returned invalid response data.")
            if response.status != 200 or data.get("error"):
                raise OllamaError(f"Ollama {endpoint} failed ({response.status}): {str(data.get('error') or response.reason)[:500]}")
            return data
    except (OSError, HTTPException, ValueError) as e:
        raise OllamaError(f"Cannot read Ollama {endpoint} at {host}:{port}: {e}") from e
    finally:
        connection.close()


def _request(endpoint: str, payload: dict | None = None) -> dict:
    try:
        return _local_request(endpoint, payload)
    except OllamaError:
        return {}


def _tag_key(value: str) -> tuple[str, str, str, str] | None:
    tag = value if ":" in value.rsplit("/", 1)[-1] else value + ":latest"
    name = _TAG.fullmatch(tag)
    if name is None:
        return None
    return tuple(part.casefold() for part in (name["registry"] or REGISTRY, name["namespace"] or "library",
                                               name["model"], name["tag"]))


def installed_tag(value: str) -> dict | None:
    key = _tag_key(value)
    if not key:
        raise ValueError("Enter an Ollama model tag.")
    for row in _local_request("/api/tags").get("models") or []:
        name = (row.get("name") or row.get("model")) if isinstance(row, dict) else None
        if isinstance(name, str) and _tag_key(name) == key:
            return row
    return None


def _local_completion(value: str) -> dict:
    if installed_tag(value) is None:
        raise OllamaError(f"'{value}' is not installed in the local Ollama service.")
    data = _local_request("/api/show", {"model": value})
    model_format = (data.get("details") or {}).get("format")
    if data.get("remote_model") or data.get("remote_host") or model_format not in {"gguf", "safetensors", "mlx"}:
        raise OllamaError("Ollama inference requires installed GGUF or MLX weights.")
    if "completion" not in (data.get("capabilities") or []):
        raise OllamaError("This Ollama model does not report text completion support.")
    return data


def _generate(value: str, prompt: str, *, context_length: int, max_tokens: int) -> dict:
    return _local_request("/api/generate", {
        "model": value, "prompt": prompt, "stream": False, "think": False,
        "options": {"num_ctx": context_length, "num_predict": max_tokens, "temperature": 0, "seed": 42},
    }, timeout=600)


def benchmark_ollama(tag: str, *, repetitions: int = 3, context_length: int = 2048,
                     max_tokens: int = 96, prompt: str = BENCHMARK_PROMPT, progress=None) -> dict:
    """Measure generation and uncached prompt processing through Ollama."""
    if not 1 <= repetitions <= 10 or not 256 <= context_length <= 131072 or not 1 <= max_tokens < context_length:
        raise ValueError("Choose 1–10 repetitions, a 256–131072 token context and an output limit below context length.")
    if not prompt.strip() or len(prompt.encode()) > 2 * 1024 * 1024:
        raise ValueError("Enter a benchmark prompt of 1 byte to 2 MiB.")
    metadata = _local_completion(tag)
    samples = []

    def count(result: dict, field: str) -> int:
        value = result.get(field)
        return value if type(value) is int and value > 0 else 0

    for index in range(repetitions):
        if progress:
            progress(index / repetitions, f"Ollama generation {index + 1}/{repetitions}")
        result = _generate(tag, prompt, context_length=context_length, max_tokens=max_tokens)
        output_tokens = count(result, "eval_count")
        if not result.get("done") or not output_tokens:
            raise OllamaError(f"Ollama generation {index + 1} returned no completed output.")
        prompt_tokens = count(result, "prompt_eval_count")
        cached = count(result, "prompt_eval_cached_count")
        prefill_ns, decode_ns, total_ns = (count(result, field) for field in
                                           ("prompt_eval_duration", "eval_duration", "total_duration"))
        samples.append({
            "prompt_tokens": prompt_tokens, "cached_prompt_tokens": cached, "generation_tokens": output_tokens,
            "prompt_tps": max(prompt_tokens - cached, 0) * 1e9 / prefill_ns if prefill_ns and prompt_tokens > cached else None,
            "generation_tps": output_tokens * 1e9 / decode_ns if decode_ns else None,
            "load_seconds": count(result, "load_duration") / 1e9 if "load_duration" in result else None,
            "total_seconds": total_ns / 1e9 if total_ns else None,
        })

    metrics = {}
    for metric in ("prompt_tps", "generation_tps", "load_seconds", "total_seconds"):
        present = [row[metric] for row in samples if row[metric] is not None]
        metrics[metric] = ({"median": round(median(present), 3), "min": round(min(present), 3),
                            "max": round(max(present), 3), "samples": len(present)} if present else None)
    if progress:
        progress(1, "Ollama benchmark complete")
    return {"tag": tag, "runtime": "ollama", "format": metadata["details"]["format"], "evidence": "measured",
            "method": {"context_length": context_length, "prompt_chars": len(prompt), "max_tokens": max_tokens,
                       "repetitions": repetitions, "sampling": "greedy"},
            "samples": samples, "metrics": metrics,
            "generation_tps": metrics["generation_tps"]["median"] if metrics["generation_tps"] else None}


def _manifest_file(models_dir: Path, name: re.Match) -> Path:
    return (models_dir / "manifests" / (name["registry"] or REGISTRY) / (name["namespace"] or "library")
            / name["model"] / name["tag"])


def _read_object(path: Path) -> dict:
    with path.open("rb") as file:
        raw = file.read(_MAX_METADATA_BYTES + 1)
    if len(raw) > _MAX_METADATA_BYTES:
        raise ValueError(f"Ollama metadata {path.name} exceeds the size limit.")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in Ollama metadata {path.name}.")
    return data


def _blob(models_dir: Path, digest: str) -> Path:
    match = _DIGEST.fullmatch(digest) if isinstance(digest, str) else None
    if match is None:
        raise ValueError(f"Invalid Ollama blob digest: {digest!r}.")
    directory = models_dir / "blobs"
    path = directory / f"sha256-{match[1]}"
    if path.resolve() != path or not path.is_file():
        raise FileNotFoundError(f"Ollama blob {digest} is missing or redirected. Check the local Ollama model store.")
    return path


def _has_tensors(manifest: dict) -> bool:
    layers = manifest.get("layers")
    return isinstance(layers, list) and any(
        isinstance(layer, dict) and layer.get("mediaType") == TENSOR_LAYER for layer in layers
    )


def _select_mlx(manifest: dict, models_dir: Path) -> dict | None:
    # Some tags reference a platform-specific MLX child alongside a GGUF build.
    children = manifest.get("manifests")
    if isinstance(children, list):
        for child in children:
            if not isinstance(child, dict) or not (
                child.get("runner") == "mlx" or child.get("format") == "safetensors"
            ):
                continue
            if _has_tensors(child):
                return child
            if child.get("digest"):
                selected = _read_object(_blob(models_dir, child["digest"]))
                if _has_tensors(selected):
                    return selected
        return None
    return manifest if _has_tensors(manifest) else None


def mlx_manifest(value: str) -> tuple[Path, Path, list[dict]] | None:
    name = _TAG.fullmatch(value)
    if not name:
        return None
    models_dir = _models_dir()
    manifest_file = _manifest_file(models_dir, name)
    if manifest_file.resolve() != manifest_file:
        raise ValueError(f"Ollama manifest for '{value}' is redirected.")
    try:
        data = _read_object(manifest_file)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Ollama tag '{value}' was not found in {models_dir}. "
                                "Check the tag in `ollama list` and the OLLAMA_MODELS setting.") from e
    manifest = _select_mlx(data, models_dir)
    if manifest is None:
        raise ValueError(f"Ollama tag '{value}' has no locally installed MLX safetensors variant.")
    return models_dir, manifest_file, [layer for layer in manifest["layers"] if isinstance(layer, dict)]


def resolve_tag(value: str) -> tuple[Path, dict, list[Path]] | None:
    info = mlx_manifest(value)
    if info is None:
        return None
    models_dir, manifest_file, layers = info
    config_layer = next((layer for layer in layers if layer.get("mediaType") == JSON_LAYER
                         and layer.get("name") == "config.json"), None)
    if config_layer is None:
        raise ValueError(f"Ollama tag '{value}' is missing its MLX config.json layer.")
    config = _read_object(_blob(models_dir, config_layer.get("digest")))
    weights = dict.fromkeys(_blob(models_dir, layer.get("digest")) for layer in layers
                            if layer.get("mediaType") == TENSOR_LAYER)
    return manifest_file, config, list(weights)


def cached_models() -> list[dict]:
    root = _models_dir() / "manifests"
    names = set()
    for path in root.glob("*/*/*/*"):
        registry, namespace, model, tag = path.relative_to(root).parts
        prefix = f"{registry}/{namespace}/" if registry != REGISTRY else ("" if namespace == "library" else f"{namespace}/")
        name = f"{prefix}{model}:{tag}"
        if _TAG.fullmatch(name) and path.resolve() == path and path.is_file():
            names.add(name)
    rows = _request("/api/tags").get("models") or []
    for row in rows:
        value = (row.get("name") or row.get("model")) if isinstance(row, dict) else None
        if isinstance(value, str) and value:
            names.add(value if ":" in value.rsplit("/", 1)[-1] else value + ":latest")
    return [{"name": name, "path": name} for name in sorted(names)]


def inspect_metadata(value: str) -> dict | None:
    name = _TAG.fullmatch(value)
    if not name or Path(value).expanduser().exists():
        return None
    data = _request("/api/show", {"model": value})
    if data:
        info = data.get("model_info") or {}
        details = data.get("details") or {}
        architecture = info.get("general.architecture") or details.get("family")
        licenses = data.get("licenses") or [data.get("license")]
        titles = []
        for license_text in licenses:
            if not isinstance(license_text, str) or not license_text.strip():
                continue
            lines = license_text.strip().splitlines()
            title = lines[0].strip()
            if len(lines) > 1 and lines[1].strip().startswith("Version "):
                title += " " + lines[1].strip().split(",", 1)[0]
            titles.append(title[:100])
        return {"architecture": architecture, "format": details.get("format"),
                "parameters": info.get("general.parameter_count") or details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
                "context_length": info.get(f"{architecture}.context_length"),
                "embedding_length": info.get(f"{architecture}.embedding_length"),
                "capabilities": data.get("capabilities") or [], "reported_by": "Ollama service",
                **({"license": " / ".join(dict.fromkeys(titles))} if titles else {})}

    models_dir = _models_dir()
    path = _manifest_file(models_dir, name)
    if path.resolve() != path:
        return None
    try:
        manifest = _read_object(path)
    except FileNotFoundError:
        return None
    config = {}
    descriptor = manifest.get("config")
    if isinstance(descriptor, dict) and descriptor.get("digest"):
        try:
            config = _read_object(_blob(models_dir, descriptor["digest"]))
        except (OSError, ValueError):
            pass
    formats = {child["format"] for child in manifest.get("manifests") or []
               if isinstance(child, dict) and isinstance(child.get("format"), str)}
    return {"architecture": config.get("model_family"),
            "format": config.get("model_format") or manifest.get("format") or (", ".join(sorted(formats)) or None),
            "parameters": config.get("model_type"), "quantization": config.get("file_type"),
            "context_length": None, "embedding_length": None, "capabilities": config.get("capabilities") or [],
            "reported_by": "local Ollama manifest"}
