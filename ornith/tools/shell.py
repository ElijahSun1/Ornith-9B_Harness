"""Shell execution."""

from __future__ import annotations

import subprocess

from ..config import CONFIG
from . import tool

MAX_OUTPUT = 30000


def _truncate(text: str, limit: int = MAX_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    tail = text[-limit // 2 :]
    return f"{head}\n\n... [{len(text) - limit} chars truncated] ...\n\n{tail}"


@tool(
    name="run_shell",
    description=(
        "Run a shell command in the workspace and return combined stdout/stderr "
        "plus the exit code. Use this to build, test, install packages, and to "
        "execute verification scripts. Non-zero exit codes are returned, not raised."
    ),
    properties={
        "command": {"type": "string", "description": "The shell command to run."},
        "cwd": {
            "type": "string",
            "description": "Working directory. Defaults to the workspace root.",
        },
        "timeout": {
            "type": "number",
            "description": "Seconds before the command is killed.",
        },
    },
    required=["command"],
    mutating=True,
)
def run_shell(command: str, cwd: str | None = None, timeout: float | None = None) -> str:
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=cwd or CONFIG.workspace,
            capture_output=True,
            text=True,
            timeout=timeout or CONFIG.shell_timeout,
        )
    except subprocess.TimeoutExpired:
        return f"ERROR: command timed out after {timeout or CONFIG.shell_timeout}s: {command}"

    out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    return f"exit_code={proc.returncode}\n{_truncate(out.strip()) or '(no output)'}"
