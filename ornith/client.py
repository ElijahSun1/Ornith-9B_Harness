"""OpenAI-compatible client, specialised for Ornith-1.0-9B.

Ornith-1.0-9B is served behind an OpenAI-compatible endpoint, but four
model-specific details break naive clients:

1. Reasoning blocks. Ornith opens an assistant turn with `<think>...</think>`.
   When vLLM runs `--reasoning-parser qwen3` the thinking is split off into a
   non-standard `reasoning_content` field. Backends without a reasoning parser
   (llama.cpp, Ollama) leave it inline in `content`. We handle both, and we
   never feed prior thinking back into history -- Qwen-lineage models degrade
   when their own stale reasoning is replayed at them.

2. Tool calls arrive via the `qwen3_xml` parser, which occasionally emits
   argument payloads that are *almost* JSON (trailing commas, single quotes,
   a bare string where an object was declared). We repair rather than crash,
   because a hard failure costs a whole agent step.

3. top_k is required for the recommended sampling profile but is not in the
   OpenAI schema, so it travels in extra_body.

4. The same sampling settings are wrong for every phase of work. Generating
   code and extracting a signature out of a doc page are different jobs;
   `profile=` selects between them (see Config.sampling_kwargs).

Every call is timed, because latency per step is the number that decides
whether an agent loop is usable, and it is invisible unless you record it.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI
from openai import APIConnectionError, APIStatusError

from .config import Config, CONFIG

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_OPEN_THINK_RE = re.compile(r"<think>.*", re.DOTALL)


def strip_thinking(text: str | None) -> str:
    """Remove inline <think> blocks from content.

    Also drops an unterminated trailing <think> (happens when generation hits
    the token cap mid-thought).
    """
    if not text:
        return ""
    text = _THINK_RE.sub("", text)
    text = _OPEN_THINK_RE.sub("", text)
    return text.strip()


def repair_json_args(raw: str) -> dict[str, Any]:
    """Best-effort parse of a tool-call argument payload.

    Returns {} rather than raising: a malformed call should be reported back to
    the model as a tool error it can retry, not kill the run.
    """
    if raw is None:
        return {}
    raw = raw.strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        pass

    # Strip markdown fencing the XML parser sometimes leaves behind.
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, re.DOTALL)
    if fenced:
        raw = fenced.group(1)

    repaired = re.sub(r",\s*([}\]])", r"\1", raw)  # trailing commas
    try:
        parsed = json.loads(repaired)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        pass

    # Last resort: pull out the outermost {...} span.
    start, end = repaired.find("{"), repaired.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(repaired[start : end + 1])
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            pass
    return {}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str


@dataclass
class Turn:
    """One assistant turn, normalised."""

    content: str
    reasoning: str
    tool_calls: list[ToolCall]
    raw_message: dict[str, Any]
    finish_reason: str
    usage: dict[str, int]
    latency_s: float = 0.0
    retries: int = 0

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


class OrnithClient:
    def __init__(self, config: Config | None = None) -> None:
        self.config = config or CONFIG
        self._client = OpenAI(
            base_url=self.config.base_url,
            api_key=self.config.api_key,
            timeout=self.config.request_timeout,
            max_retries=0,  # we retry ourselves, with visible backoff
        )

    # ------------------------------------------------------------------
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        profile: str = "code",
        temperature: float | None = None,
        max_tokens: int | None = None,
        attempts: int = 3,
    ) -> Turn:
        kwargs = self.config.sampling_kwargs(profile)
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        last_err: Exception | None = None
        started = time.monotonic()
        for attempt in range(attempts):
            try:
                resp = self._client.chat.completions.create(
                    model=self.config.model,
                    messages=messages,
                    **kwargs,
                )
                turn = self._normalise(resp)
                turn.latency_s = time.monotonic() - started
                turn.retries = attempt
                return turn
            except (APIConnectionError, APIStatusError) as exc:
                last_err = exc
                status = getattr(exc, "status_code", None)
                if status is not None and 400 <= status < 500 and status != 429:
                    raise  # our bug, not a flake -- surface it immediately
                if attempt < attempts - 1:
                    time.sleep(1.5 * (2**attempt))
        raise RuntimeError(
            f"Ornith endpoint at {self.config.base_url} failed after {attempts} attempts: {last_err}"
        ) from last_err

    # ------------------------------------------------------------------
    def _normalise(self, resp: Any) -> Turn:
        choice = resp.choices[0]
        msg = choice.message
        raw = msg.model_dump() if hasattr(msg, "model_dump") else dict(msg)

        # Backends with --reasoning-parser qwen3 populate reasoning_content;
        # others leave <think> inline. Cover both.
        reasoning = (raw.get("reasoning_content") or raw.get("reasoning") or "") or ""
        content_raw = raw.get("content") or ""
        if not reasoning:
            found = _THINK_RE.search(content_raw)
            if found:
                reasoning = found.group(0)[len("<think>") : -len("</think>")].strip()
        content = strip_thinking(content_raw)

        tool_calls: list[ToolCall] = []
        for tc in raw.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or ""
            tool_calls.append(
                ToolCall(
                    id=tc.get("id") or f"call_{len(tool_calls)}",
                    name=fn.get("name") or "",
                    arguments=repair_json_args(raw_args),
                    raw_arguments=raw_args,
                )
            )

        usage = {}
        if getattr(resp, "usage", None):
            u = resp.usage
            usage = {
                "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
                "total_tokens": getattr(u, "total_tokens", 0) or 0,
            }

        return Turn(
            content=content,
            reasoning=reasoning.strip(),
            tool_calls=tool_calls,
            raw_message=raw,
            finish_reason=choice.finish_reason or "stop",
            usage=usage,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def assistant_message(turn: Turn) -> dict[str, Any]:
        """Build the history entry for an assistant turn.

        Deliberately omits reasoning_content: replaying a Qwen-lineage model's
        own prior thinking back into context degrades subsequent turns and
        burns the context budget for no gain.
        """
        msg: dict[str, Any] = {"role": "assistant", "content": turn.content}
        if turn.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.raw_arguments},
                }
                for tc in turn.tool_calls
            ]
        return msg
