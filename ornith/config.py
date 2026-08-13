"""Configuration for the Ornith harness.

Defaults follow the Ornith-1.0-9B model card: temperature 0.6, top_p 0.95,
top_k 20, 262144-token context. Every value can be overridden by environment
variable so the same code runs against vLLM, SGLang, llama.cpp or Ollama.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


@dataclass
class Config:
    # --- model endpoint -------------------------------------------------
    base_url: str = field(default_factory=lambda: _env("ORNITH_BASE_URL", "http://127.0.0.1:8000/v1"))
    api_key: str = field(default_factory=lambda: _env("ORNITH_API_KEY", "EMPTY"))
    model: str = field(default_factory=lambda: _env("ORNITH_MODEL", "Ornith-1.0-9B"))

    # --- sampling (model card recommended production values) ------------
    temperature: float = field(default_factory=lambda: _env_float("ORNITH_TEMPERATURE", 0.6))
    top_p: float = field(default_factory=lambda: _env_float("ORNITH_TOP_P", 0.95))
    top_k: int = field(default_factory=lambda: _env_int("ORNITH_TOP_K", 20))

    # --- context management ---------------------------------------------
    # Ornith-1.0-9B advertises 262144 tokens. We budget well under that: a 9B
    # model's *effective* reasoning window is far shorter than its maximum, and
    # research output is the main thing that threatens to flood it.
    max_context_tokens: int = field(default_factory=lambda: _env_int("ORNITH_MAX_CONTEXT", 262144))
    soft_context_budget: int = field(default_factory=lambda: _env_int("ORNITH_SOFT_CONTEXT", 96000))
    max_response_tokens: int = field(default_factory=lambda: _env_int("ORNITH_MAX_TOKENS", 8192))

    # --- agent loop -------------------------------------------------------
    max_steps: int = field(default_factory=lambda: _env_int("ORNITH_MAX_STEPS", 60))
    request_timeout: float = field(default_factory=lambda: _env_float("ORNITH_TIMEOUT", 600.0))

    # --- web -------------------------------------------------------------
    # Self-hosted SearXNG: unlimited queries, no API key, no rate limit.
    searxng_url: str = field(default_factory=lambda: _env("ORNITH_SEARXNG_URL", "http://127.0.0.1:8888"))
    search_results: int = field(default_factory=lambda: _env_int("ORNITH_SEARCH_RESULTS", 8))
    fetch_max_chars: int = field(default_factory=lambda: _env_int("ORNITH_FETCH_MAX_CHARS", 20000))

    # --- workspace --------------------------------------------------------
    workspace: str = field(default_factory=lambda: _env("ORNITH_WORKSPACE", os.getcwd()))
    shell_timeout: float = field(default_factory=lambda: _env_float("ORNITH_SHELL_TIMEOUT", 180.0))

    def sampling_kwargs(self) -> dict:
        """Sampling params, with top_k routed through extra_body.

        top_k is not part of the OpenAI schema; vLLM and SGLang both accept it
        as an extra field on /v1/chat/completions.
        """
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_response_tokens,
            "extra_body": {"top_k": self.top_k},
        }


CONFIG = Config()
