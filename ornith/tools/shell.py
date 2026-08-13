"""Shell execution.

The shell is the tool with the widest blast radius, so it is the one place the
harness applies a hard block rather than a prompt-level request. The deny list
below is short and specific on purpose: it catches the handful of commands that
destroy an unrecoverable amount of state, and it does not try to be a sandbox.
Anything stronger belongs in a container, and pretending otherwise in a regex
would be worse than saying so plainly.
"""

from __future__ import annotations

import re
import subprocess

from ..config import CONFIG
from . import PolicyViolation, tool

MAX_OUTPUT = 30000

#: (pattern, why). Matched against the raw command string.
DENIED = (
    (re.compile(r"\brm\s+(-[a-zA-Z]*\s+)*-[a-zA-Z]*[rR][a-zA-Z]*f?\s+/(\s|$)"), "recursive delete of /"),
    (re.compile(r"\brm\s+-[a-zA-Z]*[rR][a-zA-Z]*\s+(~|\$HOME)(/\s*)?(\s|$)"), "recursive delete of the home directory"),
    (re.compile(r"\bmkfs(\.\w+)?\b"), "filesystem format"),
    (re.compile(r"\bdd\b[^|]*\bof=/dev/"), "raw write to a block device"),
    (re.compile(r":\(\)\s*\{.*\|.*&\s*\}\s*;?\s*:"), "fork bomb"),
    (re.compile(r"\b(shutdown|reboot|halt)\b"), "host power state"),
    (re.compile(r"\bgit\s+push\b.*(--force|-f)\b"), "force push"),
)


def _truncate(text: str, limit: int = MAX_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    tail = text[-limit // 2 :]
    return f"{head}\n\n... [{len(text) - limit} chars truncated] ...\n\n{tail}"


def check_command(command: str) -> None:
    for pattern, why in DENIED:
        if pattern.search(command):
            raise PolicyViolation(
                f"this command is blocked by the harness ({why}). "
                "If you genuinely need it, tell the user what to run and why -- do not "
                "try to reach the same effect by another route."
            )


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
    profiles=("core", "offline", "full"),
)
def run_shell(command: str, cwd: str | None = None, timeout: float | None = None) -> str:
    check_command(command)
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
        return (
            f"ERROR: command timed out after {timeout or CONFIG.shell_timeout}s: {command}\n"
            "Nothing about the command's success is known. Re-run a smaller slice of it, "
            "or raise the timeout if it is genuinely long-running."
        )

    out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    return f"exit_code={proc.returncode}\n{_truncate(out.strip()) or '(no output)'}"
