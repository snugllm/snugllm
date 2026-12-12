# Changelog

## 0.2.0

- `snugllm fit-report`: compare the estimate with the memory Ollama really used for a loaded model, and open a
  pre-filled fit report. Nothing is sent until you submit it.
- `snugllm pack` and `unpack`: lossless archives of `.gguf` and `.safetensors` files, checked byte for byte.
  Needs the `pack` extra on Python older than 3.14.
- `build-gguf` and the dashboard say that a quantized build is lossy.
- `fit` reads the real layer layout of Ollama library models from Ollama's registry, so long-context memory is
  exact for older models too. It falls back to the rule of thumb when the registry cannot be read.
- `fit` picks the best verdict first (a snug fit on the GPU beats a roomy GPU+CPU split) and rejects impossible
  values for `--context`, `--ram` and `--vram`.
- Memory is shown in GiB, matching Ollama and llama.cpp.
- `fit` detects Apple Silicon under a Rosetta Python, and gives the right next step for Hugging Face repos
  without a GGUF (`snugllm build-gguf`).
- The dashboard sends anti-framing and content-type headers; a directory under `/static/` is a 404, not a 500.
- `snugllm --version`; the package reports its installed version.
- CI builds the wheel, checks it contains the dashboard and fonts, installs it in a clean environment and starts it.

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