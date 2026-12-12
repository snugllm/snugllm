"""SnugLLM: find the biggest LLM your computer can run, and shrink models to fit."""
try:
    from importlib.metadata import version as _version
    __version__ = _version("snugllm")
except Exception:  # running from a source checkout that was never installed
    __version__ = "0.1.1"
