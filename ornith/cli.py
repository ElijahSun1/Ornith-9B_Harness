"""Command line interface."""

from __future__ import annotations

import argparse
import sys
from typing import Any

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

from . import tools
from .agent import Agent
from .config import CONFIG

console = Console()

_SHORT_ARG_PREVIEW = 110


def _preview(args: dict[str, Any]) -> str:
    parts = []
    for k, v in args.items():
        text = str(v).replace("\n", " ")
        if len(text) > _SHORT_ARG_PREVIEW:
            text = text[:_SHORT_ARG_PREVIEW] + "…"
        parts.append(f"{k}={text}")
    return ", ".join(parts)


def make_listener(verbose: bool):
    def listener(event: str, data: dict[str, Any]) -> None:
        if event == "tool_start":
            console.print(f"[bold cyan]→ {data['name']}[/]([dim]{_preview(data['args'])}[/])")
        elif event == "tool_end":
            result = str(data["result"])
            first = result.splitlines()[0] if result else ""
            style = "red" if result.startswith(("ERROR", "FAILED")) else "green"
            console.print(f"  [{style}]{first[:160]}[/] [dim]({len(result)} chars)[/]")
            if verbose and len(result) > 160:
                console.print(Panel(result[:4000], border_style="dim", expand=False))
        elif event == "reasoning" and verbose:
            console.print(Panel(data["text"][:2000], title="thinking", border_style="dim yellow"))
        elif event == "assistant" and data.get("text"):
            console.print(data["text"])
        elif event == "compact":
            console.print(f"[dim yellow]· compacted context → ~{data['tokens']} tokens[/]")

    return listener


def doctor() -> int:
    """Check that everything the harness depends on is actually reachable."""
    ok = True

    console.print("[bold]Model endpoint[/]")
    console.print(f"  url:   {CONFIG.base_url}")
    console.print(f"  model: {CONFIG.model}")
    try:
        resp = httpx.get(CONFIG.base_url.rstrip("/") + "/models", timeout=10.0)
        resp.raise_for_status()
        served = [m.get("id") for m in resp.json().get("data", [])]
        console.print(f"  [green]reachable[/]; serving: {', '.join(served) or '(none listed)'}")
        if served and CONFIG.model not in served:
            console.print(
                f"  [yellow]warning: ORNITH_MODEL={CONFIG.model!r} is not in that list[/]"
            )
    except Exception as exc:  # noqa: BLE001
        ok = False
        console.print(f"  [red]unreachable[/]: {exc}")
        console.print("  [dim]start it: see README 'Serving Ornith-1.0-9B'[/]")

    console.print("\n[bold]SearXNG (web search)[/]")
    console.print(f"  url: {CONFIG.searxng_url}")
    try:
        resp = httpx.get(
            CONFIG.searxng_url.rstrip("/") + "/search",
            params={"q": "test", "format": "json"},
            timeout=15.0,
        )
        if resp.status_code == 403:
            ok = False
            console.print("  [red]403[/]: JSON format not enabled in settings.yml")
            console.print("  [dim]add `search: {formats: [html, json]}` and restart[/]")
        else:
            resp.raise_for_status()
            console.print(f"  [green]reachable[/]; {len(resp.json().get('results', []))} results for 'test'")
    except Exception as exc:  # noqa: BLE001
        ok = False
        console.print(f"  [red]unreachable[/]: {exc}")
        console.print("  [dim]docker compose -f deploy/searxng/docker-compose.yml up -d[/]")

    console.print("\n[bold]Introspection target[/]")
    from .tools.introspect import target_python

    console.print(f"  python: {target_python()}")
    console.print(f"  workspace: {CONFIG.workspace}")

    tools.load_all()
    console.print(f"\n[bold]Tools[/]: {', '.join(sorted(tools.REGISTRY))}")

    console.print(f"\n{'[green]all checks passed[/]' if ok else '[red]some checks failed[/]'}")
    return 0 if ok else 1


def list_tools() -> int:
    tools.load_all()
    for name in sorted(tools.REGISTRY):
        t = tools.REGISTRY[name]
        flag = " [yellow](mutating)[/]" if t.mutating else ""
        console.print(f"[bold]{name}[/]{flag}")
        console.print(f"  {t.description}")
        console.print(f"  [dim]params: {', '.join(t.properties)} | required: {t.required or '-'}[/]\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ornith", description="Coding agent harness for DeepReinforce Ornith-1.0-9B"
    )
    parser.add_argument("task", nargs="*", help="Task to run. Omit for an interactive session.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show reasoning and full tool output")
    parser.add_argument("--doctor", action="store_true", help="Check endpoint, search and tools")
    parser.add_argument("--list-tools", action="store_true", help="Print the tool catalogue")
    parser.add_argument("--max-steps", type=int, help="Override the step limit")
    parser.add_argument("--workspace", help="Directory the agent operates in")
    args = parser.parse_args(argv)

    if args.workspace:
        CONFIG.workspace = args.workspace
    if args.max_steps:
        CONFIG.max_steps = args.max_steps

    if args.doctor:
        return doctor()
    if args.list_tools:
        return list_tools()

    agent = Agent(listener=make_listener(args.verbose))

    if args.task:
        result = agent.run(" ".join(args.task))
        console.print(
            f"\n[dim]{result.steps} steps · {result.tool_calls_made} tool calls · "
            f"{result.usage.get('total_tokens', 0)} tokens · {result.stopped_because}[/]"
        )
        return 0 if result.stopped_because == "completed" else 1

    # Interactive: history persists across turns.
    console.print(
        Panel(
            f"[bold]Ornith harness[/] · {CONFIG.model} @ {CONFIG.base_url}\n"
            f"workspace: {CONFIG.workspace}\n"
            "[dim]Ctrl-D or 'exit' to quit[/]",
            border_style="cyan",
        )
    )
    history: list[dict[str, Any]] | None = None
    while True:
        try:
            task = console.input("\n[bold cyan]›[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]bye[/]")
            return 0
        if not task:
            continue
        if task in {"exit", "quit"}:
            return 0
        if history is None:
            result = agent.run(task)
        else:
            history.append({"role": "user", "content": task})
            result = agent.run(task, messages=history)
        history = result.messages
        console.print(
            f"[dim]{result.steps} steps · {result.tool_calls_made} tool calls · "
            f"{result.usage.get('total_tokens', 0)} tokens[/]"
        )


if __name__ == "__main__":
    sys.exit(main())
