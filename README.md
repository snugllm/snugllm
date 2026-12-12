# SnugLLM

**Find the biggest LLM that fits your computer, and get the Ollama command to run it.**

[![Tests](https://github.com/snugllm/snugllm/actions/workflows/tests.yml/badge.svg)](https://github.com/snugllm/snugllm/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/snugllm)](https://pypi.org/project/snugllm/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/snugllm/snugllm/blob/main/LICENSE)

Will it run in 8 GB? Which quantization? How much context can you afford? SnugLLM answers before you
download anything.

## Install

```bash
pipx install snugllm
```

Needs Python 3.10 or newer. It checks both the Ollama library and Hugging Face repositories.

## Use

```bash
snugllm fit qwen3                       # every size in the Ollama library, on this computer
snugllm fit Qwen/Qwen3-0.6B-GGUF        # every GGUF quantization of a Hugging Face repo
snugllm fit qwen3 --os windows --ram 8  # plan for another computer
snugllm fit qwen3 --os windows --ram 16 --vram 8 --context 8192
```

For each option you get the download size, the memory needed and a verdict: runs on the GPU, on GPU + CPU,
on the CPU, only with other apps closed, or not at all. SnugLLM recommends the largest option that runs well
and prints the `ollama run` command and a Modelfile with your context length. When only a compressed context
cache makes a model fit, it prints the Ollama settings that turn it on.

## How far to trust the numbers

They are estimates: weights, plus context (KV) cache, plus runtime overhead. Sizes are in GiB (1024³ bytes), the
unit Ollama and llama.cpp report, so they run about 7% below the decimal "GB" on ollama.com.

- Hugging Face models use the real layer layout from `config.json`.
- Ollama library models: SnugLLM reads the real layout from Ollama's registry (a few hundred KB per size). If
  that fails, for example offline, it falls back to a rule of thumb (a 15% margin up to 4096 tokens, plus an
  allowance for longer contexts) and says so. The rule is too low for older models without grouped-query
  attention at long context, so trust it less. Set `SNUGLLM_NO_REGISTRY=1` to skip the registry lookup.
- The recommendation keeps 10% of memory spare, because the estimate can be a few percent off.
- On a Mac the GPU limit is assumed to be 75% of RAM, which is unverified for Macs with 36 GB or less.
- RAM is detected on macOS, Windows and Linux. GPU memory is detected for NVIDIA cards only; for others,
  pass `--ram` and `--vram`.

Real reports are how the estimates get better, and right estimates help as much as wrong ones. Load a model
in Ollama, then run:

```bash
snugllm fit-report qwen3:8b                         # model already loaded (ollama run qwen3:8b)
snugllm fit-report qwen3:8b --load --context 8192   # load it at this context first
```

It compares SnugLLM's estimate with the memory Ollama really used (`ollama ps`) and prints a link that opens a
pre-filled [fit report](https://github.com/snugllm/snugllm/issues/new?template=fit_report.yml). Nothing is sent
until you press Submit.

## Prefer clicking? Use the dashboard

```bash
snugllm serve
```

Your browser opens at `http://127.0.0.1:8765`. Press Ctrl+C in the terminal to stop it.

- Search the Ollama library and Hugging Face in one box.
- Press **Will it run?** on any result to see every size, the memory it needs on this computer, and the exact
  Ollama command. Type another computer's RAM and GPU to plan for it.
- Build a GGUF for Ollama from a Hugging Face repo, with a progress bar.
- Everything runs on your computer. The dashboard listens on `127.0.0.1` only, and nothing is uploaded.

Use `--port 9000` for another port, or `--no-browser` if you do not want the browser to open.

## More than a calculator

| Feature | Works on |
|---|---|
| `snugllm serve`: the dashboard above | macOS, Windows, Linux |
| `snugllm build-gguf`: turn a full-precision model into a quantized GGUF in Ollama | see the guide |
| `snugllm pack` / `unpack`: smaller weight files that restore byte for byte (saves disk, not memory) | macOS, Windows, Linux |
| Pruning lab: remove layers or MoE experts on a disposable copy, measure the quality loss, export only if it passes | Apple Silicon (MLX) |

For the pruning lab, install the extra: `pipx install 'snugllm[mlx]'`. For `pack` on Python older than 3.14:
`pipx install 'snugllm[pack]'`.

The original checkpoint is never modified. See the [full guide](https://github.com/snugllm/snugllm/blob/main/docs/GUIDE.md) for every command.

## Contributing

Good places to start: AMD and Intel GPU detection, and reports comparing estimates with real memory use.
See [CONTRIBUTING.md](https://github.com/snugllm/snugllm/blob/main/CONTRIBUTING.md).

## License

[MIT](https://github.com/snugllm/snugllm/blob/main/LICENSE)
