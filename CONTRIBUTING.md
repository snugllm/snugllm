# Contributing to SnugLLM

Thanks for helping. Bug reports, memory reports and small focused pull requests are all welcome.

## Set up

```bash
git clone https://github.com/snugllm/snugllm
cd snugllm
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # Apple Silicon pruning work: ".[mlx,dev]"
pytest -q
node --test tests/dashboard.test.cjs
```

Tests that need MLX are skipped on other systems.

## Pull requests

- One change per pull request, with a test that fails without it.
- Don't present an estimate as a measurement. Every number needs a source.
- New dependencies need a short reason.
- Never commit model weights, tokens or personal paths.
