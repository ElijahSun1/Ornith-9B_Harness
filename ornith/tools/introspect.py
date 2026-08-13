"""The local API oracle.

The premise of this tool: for any library that is actually installed on this
machine, the *installed code* outranks every blog post, tutorial and model
memory about that library. Signatures obtained here are true for this exact
version, today. Signatures obtained from the web are true for whatever version
the author happened to have, whenever they wrote it.

This is the reason the harness can safely let a 9B model work with libraries it
has never seen: it does not have to recall the API, it can look it up.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from ..config import CONFIG
from . import tool

_CHILD = Path(__file__).with_name("_introspect_child.py")


def target_python() -> str:
    """The interpreter the generated code will actually run under.

    Defaults to a .venv in the workspace if one exists, because that -- not the
    harness's own interpreter -- is where the user's packages live.
    """
    explicit = os.environ.get("ORNITH_PYTHON")
    if explicit:
        return explicit
    for candidate in (
        Path(CONFIG.workspace) / ".venv" / "bin" / "python",
        Path(CONFIG.workspace) / "venv" / "bin" / "python",
    ):
        if candidate.exists():
            return str(candidate)
    return sys.executable


def _run_child(module: str, symbol: str = "", max_source_lines: int = 60) -> dict:
    try:
        proc = subprocess.run(
            [target_python(), str(_CHILD), module, symbol, str(max_source_lines)],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=CONFIG.workspace,
        )
    except subprocess.TimeoutExpired:
        return {"error": f"importing {module} timed out after 120s"}
    if proc.returncode != 0:
        return {"error": f"introspection subprocess failed: {proc.stderr.strip()[:1000]}"}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": f"could not parse introspection output: {proc.stdout[:500]}"}


def _render(data: dict) -> str:
    if "error" in data and not data.get("installed", True):
        return (
            f"NOT INSTALLED: {data['module']}\n"
            f"  interpreter: {data.get('executable')}\n"
            f"  import error: {data['error']}\n"
            "  -> Install it first (run_shell), then introspect again. "
            "Do not write code against a package you have not verified is present."
        )

    lines = [
        f"MODULE: {data.get('module')}",
        f"VERSION: {data.get('version', 'unknown')}   <-- pin any documentation you read to THIS version",
        f"INTERPRETER: {data.get('executable')} (Python {data.get('python')})",
    ]
    if data.get("module_file"):
        lines.append(f"SOURCE: {data['module_file']}")

    if "error" in data:
        lines.append(f"\nERROR: {data['error']}")
        return "\n".join(lines)

    sym = data.get("symbol")
    if sym:
        lines.append(f"\n--- {sym['name']} ({sym['kind']}) ---")
        if sym.get("signature"):
            lines.append(f"SIGNATURE: {sym['signature']}")
        if sym.get("defined_in"):
            lines.append(f"DEFINED AT: {sym['defined_in']}")
        if sym.get("doc"):
            lines.append(f"\nDOCSTRING:\n{sym['doc']}")
        if sym.get("methods"):
            lines.append("\nMETHODS:\n  " + "\n  ".join(sym["methods"]))
        if sym.get("source"):
            lines.append(f"\nSOURCE:\n```python\n{sym['source']}\n```")
            if sym.get("source_truncated"):
                lines.append(f"[{sym['source_truncated']} more lines]")
        return "\n".join(lines)

    if data.get("exports"):
        marker = "__all__" if data.get("uses_dunder_all") else "public names"
        lines.append(f"\nEXPORTS ({marker}):\n  " + "\n  ".join(data["exports"]))
    if data.get("submodules"):
        lines.append("\nSUBMODULES:\n  " + ", ".join(data["submodules"]))
    lines.append(
        "\nNext: call inspect_api again with `symbol` set to drill into the exact "
        "function or class you intend to call."
    )
    return "\n".join(lines)


@tool(
    name="inspect_api",
    description=(
        "Ground truth for an INSTALLED Python package: real version, real signatures, "
        "real docstrings, real source, from the interpreter the code will run under. "
        "This OUTRANKS web search and your own memory for any question of the form "
        "'what arguments does X take' or 'does X exist'. Call it before writing code "
        "against any library you are not certain about, and again if a call raises "
        "TypeError or AttributeError. Omit `symbol` to list a module's exports, then "
        "call again with `symbol` to drill in."
    ),
    properties={
        "module": {"type": "string", "description": "Importable module name, e.g. 'mlx_lm'."},
        "symbol": {
            "type": "string",
            "description": "Dotted path within the module, e.g. 'tuner.train' or 'load'.",
        },
        "max_source_lines": {
            "type": "integer",
            "description": "How much source to show for functions (default 60).",
        },
    },
    required=["module"],
    profiles=("core", "offline", "full"),
)
def inspect_api(module: str, symbol: str = "", max_source_lines: int = 60) -> str:
    return _render(_run_child(module, symbol, max_source_lines))


@tool(
    name="cli_help",
    description=(
        "Capture the real --help text of an installed command-line tool. Use this "
        "for anything you intend to invoke from the shell (e.g. 'mlx_lm.lora'). "
        "CLI flags drift between versions faster than almost anything else, and "
        "tutorials online are frequently a major version behind."
    ),
    properties={
        "command": {
            "type": "string",
            "description": "Command to probe, e.g. 'mlx_lm.lora' or 'python -m mlx_lm.lora'.",
        },
        "help_flag": {"type": "string", "description": "Defaults to '--help'."},
    },
    required=["command"],
    profiles=("offline", "full"),
)
def cli_help(command: str, help_flag: str = "--help") -> str:
    full = f"{command} {help_flag}"
    try:
        proc = subprocess.run(
            full,
            shell=True,
            capture_output=True,
            text=True,
            timeout=90,
            cwd=CONFIG.workspace,
        )
    except subprocess.TimeoutExpired:
        return f"ERROR: `{full}` timed out"
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    if not out:
        return f"`{full}` produced no output (exit {proc.returncode}). Is the command installed?"
    return f"$ {full}\nexit_code={proc.returncode}\n\n{out[:20000]}"
