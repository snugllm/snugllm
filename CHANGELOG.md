# Changelog

## 0.1.1

- `fit` recommends an option with 10% of memory to spare, not one that only just fits.
- `fit` hides full-precision and dated builds by default; `--all` lists everything.
- `snugllm serve` opens the dashboard in your browser (`--no-browser` to turn that off).
- The dashboard and the model pages use the new design.
- Hugging Face support is installed with SnugLLM.

## 0.1.0

First public release.

- `fit`: memory estimates per quantization, a recommendation and the Ollama commands.
- Local dashboard to search, check and download models.
- `build-gguf`: quantized GGUF builds for Ollama.
- Pruning lab for Apple Silicon: plan, experiment, diagnose and export.