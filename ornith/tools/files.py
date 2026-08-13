"""File tools: read, write, edit, glob, grep."""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path

from ..config import CONFIG
from . import POLICY, PolicyViolation, tool

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", "dist", "build"}


def _resolve(path: str, *, write: bool = False) -> Path:
    """Workspace-relative path resolution, with confinement on writes.

    Reads are deliberately unconfined: introspecting an installed package means
    reading site-packages, which is outside the workspace by definition, and
    that is the whole point of the grounding tools. Writes are confined, because
    a model that has misunderstood a relative path should scribble inside the
    workspace and nowhere else.
    """
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = Path(CONFIG.workspace) / p
    p = Path(os.path.normpath(p))

    if write and POLICY.confine_to_workspace:
        root = Path(os.path.normpath(Path(POLICY.workspace or CONFIG.workspace).expanduser()))
        if not (p == root or root in p.parents):
            raise PolicyViolation(
                f"{p} is outside the workspace ({root}), and this run is confined to it. "
                "Write inside the workspace, or use a workspace-relative path."
            )
    return p


@tool(
    name="read_file",
    description="Read a UTF-8 text file. Returns numbered lines so you can cite exact locations.",
    properties={
        "path": {"type": "string", "description": "File path, absolute or workspace-relative."},
        "offset": {"type": "integer", "description": "1-indexed first line to read."},
        "limit": {"type": "integer", "description": "Maximum number of lines (default 800)."},
    },
    required=["path"],
    profiles=("core", "offline", "full"),
)
def read_file(path: str, offset: int = 1, limit: int = 800) -> str:
    p = _resolve(path)
    if not p.exists():
        return f"ERROR: no such file: {p}"
    if p.is_dir():
        return f"ERROR: {p} is a directory. Use glob_files or run_shell('ls')."
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"ERROR: cannot read {p}: {exc}"

    start = max(offset - 1, 0)
    chunk = lines[start : start + limit]
    if not chunk:
        return f"(file has {len(lines)} lines; offset {offset} is past the end)"
    body = "\n".join(f"{start + i + 1}\t{line}" for i, line in enumerate(chunk))
    footer = ""
    if start + limit < len(lines):
        footer = f"\n... [{len(lines) - start - limit} more lines; re-read with offset={start + limit + 1}]"
    return body + footer


@tool(
    name="write_file",
    description="Create or overwrite a file with the given content. Parent directories are created.",
    properties={
        "path": {"type": "string", "description": "File path, absolute or workspace-relative."},
        "content": {"type": "string", "description": "Full file content."},
    },
    required=["path", "content"],
    mutating=True,
    profiles=("core", "offline", "full"),
)
def write_file(path: str, content: str) -> str:
    p = _resolve(path, write=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    existed = p.exists()
    p.write_text(content, encoding="utf-8")
    verb = "Overwrote" if existed else "Created"
    return f"{verb} {p} ({len(content)} chars, {content.count(chr(10)) + 1} lines)"


@tool(
    name="edit_file",
    description=(
        "Replace an exact string in a file. old_string must appear exactly once "
        "unless replace_all is true. Prefer this over rewriting whole files."
    ),
    properties={
        "path": {"type": "string", "description": "File path."},
        "old_string": {"type": "string", "description": "Exact text to replace."},
        "new_string": {"type": "string", "description": "Replacement text."},
        "replace_all": {"type": "boolean", "description": "Replace every occurrence."},
    },
    required=["path", "old_string", "new_string"],
    mutating=True,
    profiles=("core", "offline", "full"),
)
def edit_file(path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    p = _resolve(path, write=True)
    if not p.exists():
        return f"ERROR: no such file: {p}"
    text = p.read_text(encoding="utf-8")
    count = text.count(old_string)
    if count == 0:
        return (
            f"ERROR: old_string not found in {p}. "
            "Read the file again -- whitespace and indentation must match exactly."
        )
    if count > 1 and not replace_all:
        return (
            f"ERROR: old_string appears {count} times in {p}. "
            "Include more surrounding context to make it unique, or pass replace_all=true."
        )
    p.write_text(text.replace(old_string, new_string), encoding="utf-8")
    return f"Edited {p} ({count if replace_all else 1} replacement(s))"


@tool(
    name="glob_files",
    description="Find files by glob pattern (e.g. '**/*.py'), newest first.",
    properties={
        "pattern": {"type": "string", "description": "Glob pattern, e.g. '**/*.py'."},
        "root": {"type": "string", "description": "Directory to search from. Defaults to workspace."},
    },
    required=["pattern"],
    profiles=("core", "offline", "full"),
)
def glob_files(pattern: str, root: str | None = None) -> str:
    base = _resolve(root) if root else Path(CONFIG.workspace)
    if not base.exists():
        return f"ERROR: no such directory: {base}"
    hits = [
        p
        for p in base.glob(pattern)
        if p.is_file() and not any(part in SKIP_DIRS for part in p.parts)
    ]
    if not hits:
        return f"No files matching {pattern!r} under {base}"
    hits.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    listing = "\n".join(str(p) for p in hits[:200])
    extra = f"\n... [{len(hits) - 200} more]" if len(hits) > 200 else ""
    return listing + extra


@tool(
    name="grep",
    description="Search file contents with a regular expression. Returns path:line:text matches.",
    properties={
        "pattern": {"type": "string", "description": "Python regular expression."},
        "root": {"type": "string", "description": "Directory to search. Defaults to workspace."},
        "glob": {"type": "string", "description": "Filename filter, e.g. '*.py'."},
        "max_results": {"type": "integer", "description": "Cap on matches (default 100)."},
    },
    required=["pattern"],
    profiles=("core", "offline", "full"),
)
def grep(pattern: str, root: str | None = None, glob: str = "*", max_results: int = 100) -> str:
    try:
        rx = re.compile(pattern)
    except re.error as exc:
        return f"ERROR: invalid regex {pattern!r}: {exc}"

    base = _resolve(root) if root else Path(CONFIG.workspace)
    results: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fname in filenames:
            if not fnmatch.fnmatch(fname, glob):
                continue
            fpath = Path(dirpath) / fname
            try:
                with fpath.open("r", encoding="utf-8", errors="ignore") as fh:
                    for lineno, line in enumerate(fh, 1):
                        if rx.search(line):
                            results.append(f"{fpath}:{lineno}: {line.rstrip()[:300]}")
                            if len(results) >= max_results:
                                return "\n".join(results) + f"\n... [stopped at {max_results} matches]"
            except OSError:
                continue
    return "\n".join(results) if results else f"No matches for {pattern!r} under {base}"
