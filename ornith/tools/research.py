"""Ground -> Distill -> Verify.

This is the harness's answer to the hard case: the model is asked to use a
library it does not know (MLX, a fresh CUDA binding, a 3-month-old SDK).

The naive approach is "search a lot, read a lot, then write the code". It fails
for three measurable reasons:

  1. Search ranks by popularity, and popularity lags versions. The top-ranked
     MLX fine-tuning guides still say `--adapter-file adapters.npz`; the shipped
     CLI takes `--adapter-path` and writes `adapters.safetensors`. A model that
     trusts the consensus writes broken code confidently.

  2. Raw pages are ~90% navigation, and a 9B model's *effective* reasoning
     window is far shorter than its 262K maximum. Ten fetched pages in the main
     context makes the model worse at the coding task, not better.

  3. "The model is now sufficiently confident" is the single least reliable
     signal a small model produces. Confidence is not calibrated; execution is.

So: ground the facts in the installed artifact, distil the web down to a compact
brief in a side context, and gate on a smoke test that actually runs.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from ..config import CONFIG
from . import tool
from .introspect import cli_help, inspect_api, target_python
from .web import web_fetch, web_search, _search_raw, SearxUnavailable

# Sources whose content tracks the shipped code. Ranked first.
AUTHORITATIVE = (
    "github.com",
    "raw.githubusercontent.com",
    "readthedocs.io",
    "docs.rs",
    "pypi.org",
    "huggingface.co",
    "developer.apple.com",
    "docs.python.org",
    "ml-explore.github.io",
)

# Sources that are frequently a major version behind. Ranked last, never dropped
# entirely -- they are often the only place a full worked example exists.
LAGGING = ("medium.com", "towardsdatascience.com", "dzone.com", "geeksforgeeks.org", "w3schools.com")

DISTILL_PROMPT = """You are compiling an API BRIEF for another engineer who will \
immediately write production code from it. They cannot see the sources you were given.

TASK THEY ARE DOING: {topic}

VERIFIED LOCAL GROUND TRUTH (from the installed package on this machine -- this \
OVERRIDES anything in the web sources; where they disagree, the local facts win \
and you must say so explicitly):
{ground}

WEB SOURCES:
{sources}

Produce a brief with exactly these sections:

## Version
The installed version, and an explicit warning naming any web source that \
describes a different/older API.

## Verified API
Only signatures confirmed by the local ground truth. Mark anything that comes \
from the web but is NOT locally confirmed as [UNVERIFIED].

## Minimal working example
The shortest correct code for the task. Every symbol used must appear in the \
Verified API section.

## Pitfalls
Concrete, specific gotchas -- wrong-version flags, required setup, silent \
failure modes.

## Open questions
What you could NOT confirm, and the exact command that would confirm it.

Be dense and specific. No preamble, no filler, no restating the task. \
If sources conflict, say which you trust and why."""


def _rank(results: list[dict]) -> list[dict]:
    def key(r: dict) -> tuple[int, int]:
        url = (r.get("url") or "").lower()
        if any(d in url for d in AUTHORITATIVE):
            tier = 0
        elif any(d in url for d in LAGGING):
            tier = 2
        else:
            tier = 1
        return (tier, -int(r.get("score", 0) * 100))

    return sorted(results, key=key)


@tool(
    name="research_api",
    description=(
        "Research an unfamiliar library or API and return a dense, version-pinned "
        "API BRIEF. This is the tool to use when you do not already know how to call "
        "something -- do NOT guess, and do NOT paste raw documentation into your own "
        "context. It grounds itself in the installed package, searches and reads the "
        "web in a separate context, and returns only the distilled result with the "
        "local facts taking precedence. Follow the brief with verify_snippet before "
        "writing the real implementation."
    ),
    properties={
        "topic": {
            "type": "string",
            "description": "What you are trying to do, specifically. e.g. 'LoRA fine-tune a Qwen model with mlx_lm from Python, not the CLI'.",
        },
        "module": {
            "type": "string",
            "description": "Python module to ground against, e.g. 'mlx_lm'. Strongly recommended.",
        },
        "symbols": {
            "type": "string",
            "description": "Comma-separated dotted symbols to introspect, e.g. 'load,tuner.train'.",
        },
        "cli": {
            "type": "string",
            "description": "Command-line entrypoint to capture --help from, e.g. 'mlx_lm.lora'.",
        },
        "pages": {"type": "integer", "description": "How many pages to read (default 5, max 10)."},
    },
    required=["topic"],
)
def research_api(
    topic: str,
    module: str = "",
    symbols: str = "",
    cli: str = "",
    pages: int = 5,
) -> str:
    pages = max(1, min(int(pages or 5), 10))

    # --- 1. GROUND -----------------------------------------------------
    ground_parts: list[str] = []
    version_hint = ""
    if module:
        overview = inspect_api(module)
        ground_parts.append(overview)
        for line in overview.splitlines():
            if line.startswith("VERSION:"):
                version_hint = line.split("VERSION:")[1].split("<--")[0].strip()
                break
        for sym in [s.strip() for s in symbols.split(",") if s.strip()]:
            ground_parts.append(inspect_api(module, sym))
    if cli:
        ground_parts.append(cli_help(cli))

    ground = "\n\n".join(ground_parts) if ground_parts else (
        "(none -- no module or cli supplied, so NOTHING here is locally verified)"
    )

    # --- 2. SEARCH -----------------------------------------------------
    queries = [topic]
    if module:
        queries.append(f"{module} {topic}")
        queries.append(f"{module} documentation API reference")
        if version_hint and version_hint != "unknown":
            queries.append(f"{version_hint} changelog release notes")
    if cli:
        queries.append(f"{cli} usage example")

    seen: set[str] = set()
    candidates: list[dict] = []
    errors: list[str] = []
    for q in queries:
        try:
            for r in _search_raw(q, CONFIG.search_results, None, 1):
                url = r.get("url") or ""
                if url and url not in seen:
                    seen.add(url)
                    candidates.append(r)
        except SearxUnavailable as exc:
            errors.append(str(exc))
            break
        except Exception as exc:  # noqa: BLE001
            errors.append(f"query {q!r}: {exc}")

    if not candidates and errors:
        return (
            "ERROR: research could not search the web.\n"
            + "\n".join(errors)
            + "\n\nLocal ground truth was still collected:\n\n"
            + ground
        )

    # --- 3. FETCH ------------------------------------------------------
    ranked = _rank(candidates)[:pages]
    sources: list[str] = []
    citations: list[str] = []
    per_page = max(4000, 40000 // max(len(ranked), 1))
    for r in ranked:
        url = r["url"]
        body = web_fetch(url, max_chars=per_page)
        citations.append(url)
        sources.append(f"### SOURCE: {url}\n{body}")

    if not sources:
        return "ERROR: no readable sources found.\n\nLocal ground truth:\n\n" + ground

    # --- 4. DISTIL (in a side context, so raw pages never reach the main loop)
    from ..client import OrnithClient

    prompt = DISTILL_PROMPT.format(
        topic=topic,
        ground=ground[:30000],
        sources="\n\n".join(sources)[:120000],
    )
    try:
        turn = OrnithClient().complete(
            [{"role": "user", "content": prompt}],
            profile="extract",  # copying facts out of sources, not writing new ones
        )
        brief = turn.content
    except Exception as exc:  # noqa: BLE001
        return (
            f"WARNING: distillation call failed ({exc}). Returning raw ground truth only; "
            "trust these local facts and use inspect_api for anything else.\n\n" + ground
        )

    cite_block = "\n".join(f"  - {u}" for u in citations)
    return (
        f"{brief}\n\n---\nSOURCES READ:\n{cite_block}\n"
        f"\nREMINDER: the Verified API section is safe to use. Anything marked "
        f"[UNVERIFIED] must be confirmed with inspect_api or verify_snippet before "
        f"it goes into real code."
    )


@tool(
    name="verify_snippet",
    description=(
        "Execute a short snippet against the real installed libraries and report "
        "exactly what happened. This is how you establish that an API call is correct -- "
        "not by being confident about it. Run this on the smallest possible slice "
        "(imports resolve, signature accepts these kwargs, one tiny forward pass) "
        "BEFORE writing the full implementation. A failure here is cheap; the same "
        "failure inside 300 lines of new code is not."
    ),
    properties={
        "code": {"type": "string", "description": "Python snippet to execute."},
        "description": {"type": "string", "description": "What this is meant to prove."},
        "timeout": {"type": "number", "description": "Seconds (default 120)."},
    },
    required=["code"],
    profiles=("offline", "full"),
)
def verify_snippet(code: str, description: str = "", timeout: float = 120.0) -> str:
    with tempfile.NamedTemporaryFile(
        "w", suffix=".py", delete=False, dir=tempfile.gettempdir(), encoding="utf-8"
    ) as fh:
        fh.write(code)
        path = fh.name

    try:
        proc = subprocess.run(
            [target_python(), path],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=CONFIG.workspace,
        )
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {timeout}s. Claim NOT verified: {description or '(unspecified)'}"
    finally:
        Path(path).unlink(missing_ok=True)

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    header = f"CLAIM: {description or '(unspecified)'}\ninterpreter: {target_python()}"

    if proc.returncode == 0:
        return f"VERIFIED (exit 0)\n{header}\n\nstdout:\n{stdout[:8000] or '(empty)'}"

    hint = ""
    if "ModuleNotFoundError" in stderr:
        hint = "\nHINT: the package is not installed in this interpreter. Install it, then re-verify."
    elif "TypeError" in stderr and "argument" in stderr:
        hint = "\nHINT: wrong signature. Call inspect_api on this symbol to get the real one -- do not guess again."
    elif "AttributeError" in stderr:
        hint = "\nHINT: that symbol does not exist in this version. Call inspect_api on the module to list what does."

    return (
        f"FAILED (exit {proc.returncode}) -- claim is NOT established.\n{header}\n\n"
        f"stdout:\n{stdout[:3000] or '(empty)'}\n\nstderr:\n{stderr[:8000]}{hint}"
    )
