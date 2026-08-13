"""Configuration for the Ornith 9B Harness.

Defaults follow the Ornith-1.0-9B model card (temperature 0.6, top_p 0.95,
top_k 20, 262144-token context) and are then tightened by what a 9B actually
does well: a smaller working context than the maximum, a smaller tool menu, a
shorter leash on repetition. Every value is environment-overridable so the same
code runs against vLLM, SGLang, llama.cpp or Ollama.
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


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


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
    # Deliberately 1.0 (off). Token-level repetition penalties are actively
    # harmful on code -- indentation, closing braces and boilerplate identifiers
    # are *supposed* to repeat. A 9B's real repetition problem shows up one level
    # up, as the same tool call issued over and over, and the agent loop breaks
    # that mechanically instead (see Agent._loop_guard).
    repetition_penalty: float = field(default_factory=lambda: _env_float("ORNITH_REPETITION_PENALTY", 1.0))

    # --- context management ---------------------------------------------
    # Ornith-1.0-9B advertises 262144 tokens. We budget well under that: a 9B's
    # *effective* reasoning window is far shorter than its maximum, and tool
    # output is what threatens to flood it.
    max_context_tokens: int = field(default_factory=lambda: _env_int("ORNITH_MAX_CONTEXT", 262144))
    # High-water mark: compaction starts here.
    soft_context_budget: int = field(default_factory=lambda: _env_int("ORNITH_SOFT_CONTEXT", 96000))
    # Low-water mark: compaction keeps going until it gets under this. The gap
    # between the two is what makes compaction rare -- and compaction is what
    # invalidates the server's prefix cache, so rare-and-large beats often-and-small.
    context_low_water: int = field(default_factory=lambda: _env_int("ORNITH_CONTEXT_LOW_WATER", 60000))
    keep_recent_messages: int = field(default_factory=lambda: _env_int("ORNITH_KEEP_RECENT", 8))
    max_response_tokens: int = field(default_factory=lambda: _env_int("ORNITH_MAX_TOKENS", 8192))
    # No single tool result may take more than this much of the window.
    max_tool_result_chars: int = field(default_factory=lambda: _env_int("ORNITH_MAX_TOOL_CHARS", 20000))

    # --- agent loop -------------------------------------------------------
    max_steps: int = field(default_factory=lambda: _env_int("ORNITH_MAX_STEPS", 60))
    # How many times the identical call may be repeated with nothing having
    # changed in between before the harness stops running it and steers instead.
    max_repeat_calls: int = field(default_factory=lambda: _env_int("ORNITH_MAX_REPEAT", 2))
    # Fraction of the step budget after which the model is told to start landing.
    wrapup_fraction: float = field(default_factory=lambda: _env_float("ORNITH_WRAPUP_FRACTION", 0.8))
    request_timeout: float = field(default_factory=lambda: _env_float("ORNITH_TIMEOUT", 600.0))

    # --- tool surface -----------------------------------------------------
    # Tool count is a real cost for a 9B: every schema is prompt tokens on every
    # turn, and every extra option is another way to pick wrong.
    tool_profile: str = field(default_factory=lambda: _env("ORNITH_TOOLS", "full"))

    # --- safety -----------------------------------------------------------
    read_only: bool = field(default_factory=lambda: _env_bool("ORNITH_READ_ONLY", False))
    confine_to_workspace: bool = field(default_factory=lambda: _env_bool("ORNITH_CONFINE", True))

    # --- web -------------------------------------------------------------
    # Self-hosted SearXNG: unlimited queries, no API key, no rate limit.
    searxng_url: str = field(default_factory=lambda: _env("ORNITH_SEARXNG_URL", "http://127.0.0.1:8888"))
    search_results: int = field(default_factory=lambda: _env_int("ORNITH_SEARCH_RESULTS", 8))
    fetch_max_chars: int = field(default_factory=lambda: _env_int("ORNITH_FETCH_MAX_CHARS", 20000))

    # --- workspace / observability ---------------------------------------
    workspace: str = field(default_factory=lambda: _env("ORNITH_WORKSPACE", os.getcwd()))
    shell_timeout: float = field(default_factory=lambda: _env_float("ORNITH_SHELL_TIMEOUT", 180.0))
    trace_path: str = field(default_factory=lambda: _env("ORNITH_TRACE", ""))

    def sampling_kwargs(self, profile: str = "code") -> dict:
        """Sampling params for one phase of work.

        Two profiles, because the harness asks the model for two different kinds
        of output and the same knobs are wrong for both:

          code    -- generation. The model card profile, unmodified.
          extract -- distillation and summarisation (research_api's brief). This
                     is copying facts out of sources, not inventing anything, so
                     the sampling is tightened; at 0.6 a 9B will paraphrase a
                     signature into something that no longer type-checks.

        top_k and repetition_penalty are not part of the OpenAI schema; vLLM and
        SGLang both accept them as extra fields on /v1/chat/completions.
        """
        extra: dict = {"top_k": self.top_k}
        if self.repetition_penalty != 1.0:
            extra["repetition_penalty"] = self.repetition_penalty

        if profile == "extract":
            return {
                "temperature": 0.2,
                "top_p": 0.8,
                "max_tokens": min(self.max_response_tokens, 4096),
                "extra_body": extra,
            }
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_response_tokens,
            "extra_body": extra,
        }


CONFIG = Config()
