"""Web tools backed by a self-hosted SearXNG instance.

SearXNG is a metasearch aggregator you run locally: no API key, no quota, no
per-query billing. That is what makes "search a lot" affordable as a default
behaviour rather than a rationed one.
"""

from __future__ import annotations

import json

import httpx
from selectolax.parser import HTMLParser

from ..config import CONFIG
from . import tool

_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"

_STRIP_TAGS = ("script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg")


class SearxUnavailable(RuntimeError):
    pass


def _search_raw(query: str, count: int, categories: str | None, pageno: int) -> list[dict]:
    params: dict[str, str | int] = {"q": query, "format": "json", "pageno": pageno}
    if categories:
        params["categories"] = categories
    url = CONFIG.searxng_url.rstrip("/") + "/search"
    try:
        resp = httpx.get(url, params=params, timeout=30.0, headers={"User-Agent": _UA})
    except httpx.HTTPError as exc:
        raise SearxUnavailable(
            f"Could not reach SearXNG at {CONFIG.searxng_url} ({exc}). "
            "Start it with: docker compose -f deploy/searxng/docker-compose.yml up -d"
        ) from exc

    if resp.status_code == 403:
        raise SearxUnavailable(
            f"SearXNG at {CONFIG.searxng_url} returned 403 for format=json. "
            "The JSON output format is disabled by default -- add\n"
            "  search:\n    formats:\n      - html\n      - json\n"
            "to settings.yml and restart."
        )
    resp.raise_for_status()
    return (resp.json().get("results") or [])[:count]


@tool(
    name="web_search",
    description=(
        "Search the web through the local SearXNG metasearch instance. Unmetered: "
        "run as many queries as the task needs, and prefer several narrow queries "
        "over one broad one. Returns title, URL and snippet per result. "
        "Snippets are for triage only -- never write code from a snippet, fetch the page first."
    ),
    properties={
        "query": {"type": "string", "description": "Search query."},
        "count": {"type": "integer", "description": "Number of results (default 8)."},
        "categories": {
            "type": "string",
            "description": "Optional SearXNG category filter, e.g. 'it', 'science', 'news'.",
        },
        "page": {"type": "integer", "description": "Result page, 1-indexed."},
    },
    required=["query"],
)
def web_search(query: str, count: int | None = None, categories: str | None = None, page: int = 1) -> str:
    count = count or CONFIG.search_results
    try:
        results = _search_raw(query, count, categories, page)
    except SearxUnavailable as exc:
        return f"ERROR: {exc}"
    except httpx.HTTPError as exc:
        return f"ERROR: search failed: {exc}"

    if not results:
        return f"No results for {query!r}. Try different keywords or drop the category filter."

    lines = [f"{len(results)} results for {query!r}:\n"]
    for i, r in enumerate(results, 1):
        title = (r.get("title") or "(untitled)").strip()
        url = (r.get("url") or "").strip()
        snippet = " ".join((r.get("content") or "").split())[:300]
        engines = ",".join(r.get("engines") or [])
        lines.append(f"[{i}] {title}\n    {url}\n    {snippet}\n    (via {engines})")
    return "\n".join(lines)


def _html_to_text(html: str) -> str:
    tree = HTMLParser(html)
    for tag in _STRIP_TAGS:
        for node in tree.css(tag):
            node.decompose()

    # Prefer the main content region when the page marks one.
    root = None
    for selector in ("article", "main", '[role="main"]', "#content", ".markdown-body"):
        found = tree.css_first(selector)
        if found is not None:
            root = found
            break
    root = root or tree.body or tree.root
    if root is None:
        return ""

    # Keep code blocks intact -- they are the highest-value part of API docs.
    for pre in root.css("pre"):
        text = pre.text(deep=True)
        pre.replace_with(f"\n```\n{text.strip()}\n```\n")

    text = root.text(separator="\n", deep=True)
    lines = [ln.strip() for ln in text.splitlines()]
    out: list[str] = []
    blank = 0
    for ln in lines:
        if ln:
            out.append(ln)
            blank = 0
        else:
            blank += 1
            if blank < 2:
                out.append("")
    return "\n".join(out).strip()


@tool(
    name="web_fetch",
    description=(
        "Fetch a URL and return its readable text with code blocks preserved. "
        "Use this on official documentation, source files and release notes. "
        "For GitHub blob URLs the raw file is fetched automatically."
    ),
    properties={
        "url": {"type": "string", "description": "URL to fetch."},
        "max_chars": {"type": "integer", "description": "Truncation limit (default 20000)."},
    },
    required=["url"],
)
def web_fetch(url: str, max_chars: int | None = None) -> str:
    max_chars = max_chars or CONFIG.fetch_max_chars
    if url.startswith("http://"):
        url = "https://" + url[len("http://") :]
    elif not url.startswith("https://"):
        url = "https://" + url

    # GitHub HTML pages are mostly chrome; the raw file is what matters.
    if "github.com" in url and "/blob/" in url:
        url = url.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/", 1)

    try:
        resp = httpx.get(url, timeout=45.0, follow_redirects=True, headers={"User-Agent": _UA})
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        return f"ERROR: fetch failed for {url}: {exc}"

    ctype = resp.headers.get("content-type", "")
    if "application/json" in ctype:
        try:
            body = json.dumps(resp.json(), indent=2)[:max_chars]
            return f"# {url}\n\n```json\n{body}\n```"
        except ValueError:
            pass

    body = _html_to_text(resp.text) if "html" in ctype else resp.text

    truncated = ""
    if len(body) > max_chars:
        body = body[:max_chars]
        truncated = f"\n\n... [truncated at {max_chars} chars]"
    return f"# {url}\n\n{body}{truncated}"
