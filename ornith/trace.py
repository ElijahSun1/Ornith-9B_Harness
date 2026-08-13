"""Run traces.

Harness engineering is guesswork without a record of what the loop actually
did. The agent emits events to listeners; this module turns those events into a
JSONL file you can diff between harness versions, and into a summary that
answers the questions that come up first:

  where did the steps go, where did the context go, and where did the time go.

One line per event, flushed as it happens, so a run that dies mid-way still
leaves a usable trace.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

Listener = Callable[[str, dict[str, Any]], None]

#: Truncation for values written to the trace file. Big enough to debug from,
#: small enough that a long run does not produce a gigabyte of JSONL.
_MAX_FIELD = 4000


def _shrink(value: Any) -> Any:
    if isinstance(value, str) and len(value) > _MAX_FIELD:
        return value[:_MAX_FIELD] + f"... [{len(value) - _MAX_FIELD} chars omitted from trace]"
    if isinstance(value, dict):
        return {k: _shrink(v) for k, v in value.items()}
    return value


def jsonl_listener(path: str | Path) -> Listener:
    """Append every event to a JSONL file."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = target.open("a", encoding="utf-8")
    started = time.time()

    def listener(event: str, data: dict[str, Any]) -> None:
        record = {"t": round(time.time() - started, 3), "event": event, **_shrink(data)}
        handle.write(json.dumps(record, default=str) + "\n")
        handle.flush()

    return listener


def fan_out(*listeners: Listener | None) -> Listener:
    """Combine listeners; a failing one must never take the run down with it."""
    live = [ln for ln in listeners if ln is not None]

    def listener(event: str, data: dict[str, Any]) -> None:
        for ln in live:
            try:
                ln(event, data)
            except Exception:  # noqa: BLE001 - observability is not worth a crash
                pass

    return listener


def summarise(path: str | Path) -> str:
    """Human-readable digest of a trace file."""
    target = Path(path).expanduser()
    if not target.exists():
        return f"no trace at {target}"

    events: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    tool_errors: Counter[str] = Counter()
    latency = 0.0
    steps = 0
    last_t = 0.0

    for line in target.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        events[rec.get("event", "?")] += 1
        last_t = max(last_t, float(rec.get("t") or 0))
        if rec.get("event") == "tool_start":
            tools[rec.get("name", "?")] += 1
        elif rec.get("event") == "tool_end":
            result = str(rec.get("result") or "")
            if result.startswith(("ERROR", "FAILED", "REFUSED")):
                tool_errors[rec.get("name", "?")] += 1
        elif rec.get("event") == "turn":
            steps += 1
            latency += float(rec.get("latency_s") or 0)

    lines = [
        f"trace: {target}",
        f"wall clock: {last_t:.1f}s over {steps} model turns "
        f"({latency:.1f}s of it waiting on the model)",
        f"tool calls: {sum(tools.values())} "
        f"({', '.join(f'{n}×{c}' for n, c in tools.most_common()) or 'none'})",
    ]
    if tool_errors:
        lines.append(
            "tool failures: " + ", ".join(f"{n}×{c}" for n, c in tool_errors.most_common())
        )
    for key in ("compact", "loop_break", "wrapup"):
        if events.get(key):
            lines.append(f"{key}: {events[key]}")
    return "\n".join(lines)
