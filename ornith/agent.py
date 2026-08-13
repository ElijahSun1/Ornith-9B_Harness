"""The agent loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from . import tools
from .client import OrnithClient, Turn
from .config import Config, CONFIG
from .prompts import SYSTEM_PROMPT

Listener = Callable[[str, dict[str, Any]], None]


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Cheap character-based estimate.

    Deliberately not a real tokenizer: this only needs to decide *when* to
    compact, and loading a tokenizer to answer that is not worth the dependency.
    ~3.5 chars/token is close enough for Qwen-lineage vocabularies on code.
    """
    total = 0
    for m in messages:
        total += len(str(m.get("content") or ""))
        for tc in m.get("tool_calls") or []:
            total += len(str(tc.get("function", {}).get("arguments", "")))
    return int(total / 3.5)


@dataclass
class RunResult:
    answer: str
    steps: int
    messages: list[dict[str, Any]]
    tool_calls_made: int = 0
    compactions: int = 0
    stopped_because: str = "completed"
    usage: dict[str, int] = field(default_factory=dict)


class Agent:
    def __init__(
        self,
        config: Config | None = None,
        client: OrnithClient | None = None,
        system_prompt: str | None = None,
        tool_names: list[str] | None = None,
        listener: Listener | None = None,
    ) -> None:
        self.config = config or CONFIG
        self.client = client or OrnithClient(self.config)
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        tools.load_all()
        self.tool_names = tool_names or list(tools.REGISTRY)
        self.schemas = tools.schemas(self.tool_names)
        self.listener = listener or (lambda event, data: None)

    # ------------------------------------------------------------------
    def _compact(self, messages: list[dict[str, Any]]) -> int:
        """Elide the bodies of old tool results.

        Tool output is what actually floods context -- fetched pages, long test
        logs, big file reads. The assistant's own reasoning about them is what
        carries forward, so we keep the conversation shape and drop the bulk of
        stale payloads. The most recent exchanges are left untouched.
        """
        keep_recent = 8
        elided = 0
        cutoff = len(messages) - keep_recent
        for i, msg in enumerate(messages):
            if i >= cutoff:
                break
            if msg.get("role") == "tool" and not msg.get("_elided"):
                body = str(msg.get("content") or "")
                if len(body) > 1200:
                    msg["content"] = (
                        body[:600]
                        + f"\n\n... [{len(body) - 600} chars elided to reclaim context; "
                        "re-run the tool if you need this again] ..."
                    )
                    msg["_elided"] = True
                    elided += 1
        return elided

    # ------------------------------------------------------------------
    def run(self, task: str, messages: list[dict[str, Any]] | None = None) -> RunResult:
        if messages is None:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": task},
            ]

        totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        tool_calls_made = 0
        compactions = 0

        for step in range(1, self.config.max_steps + 1):
            if estimate_tokens(messages) > self.config.soft_context_budget:
                if self._compact(messages):
                    compactions += 1
                    self.listener("compact", {"step": step, "tokens": estimate_tokens(messages)})

            self.listener("thinking", {"step": step})
            turn: Turn = self.client.complete(self._for_wire(messages), self.schemas)

            for k in totals:
                totals[k] += turn.usage.get(k, 0)

            if turn.reasoning:
                self.listener("reasoning", {"step": step, "text": turn.reasoning})
            if turn.content:
                self.listener("assistant", {"step": step, "text": turn.content})

            messages.append(OrnithClient.assistant_message(turn))

            if not turn.wants_tools:
                if turn.finish_reason == "length":
                    # Truncated mid-answer: nudge rather than silently accept it.
                    messages.append(
                        {
                            "role": "user",
                            "content": "Your reply was cut off by the token limit. Continue from where you stopped.",
                        }
                    )
                    continue
                return RunResult(
                    answer=turn.content,
                    steps=step,
                    messages=messages,
                    tool_calls_made=tool_calls_made,
                    compactions=compactions,
                    usage=totals,
                )

            for call in turn.tool_calls:
                tool_calls_made += 1
                tool = tools.get(call.name)
                self.listener("tool_start", {"step": step, "name": call.name, "args": call.arguments})

                if tool is None:
                    result = (
                        f"ERROR: no tool named {call.name!r}. "
                        f"Available tools: {', '.join(sorted(self.tool_names))}"
                    )
                elif not call.arguments and tool.required:
                    result = (
                        f"ERROR: could not parse arguments for {call.name}. "
                        f"Raw payload was: {call.raw_arguments[:400]!r}\n"
                        f"Re-issue the call with valid JSON containing: {tool.required}"
                    )
                else:
                    result = tool.run(call.arguments)

                self.listener("tool_end", {"step": step, "name": call.name, "result": result})
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": result}
                )

        return RunResult(
            answer="Step limit reached before the task completed.",
            steps=self.config.max_steps,
            messages=messages,
            tool_calls_made=tool_calls_made,
            compactions=compactions,
            stopped_because="max_steps",
            usage=totals,
        )

    @staticmethod
    def _for_wire(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Strip harness-internal bookkeeping keys before sending."""
        return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]
