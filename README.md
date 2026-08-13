# Ornith 9B Harness

A coding agent harness built for [DeepReinforce Ornith-1.0-9B](https://huggingface.co/deepreinforce-ai/Ornith-1.0-9B) — a 9B dense coding model with a 262K context, served over an OpenAI-compatible endpoint.

It is designed around one problem: **making a 9B model correct on libraries it was never trained on.**

---

## The design decision

The obvious approach is: search the web a lot, read until the model is confident, then write the code.

That approach fails, and it fails in a way that is easy to demonstrate. Ask any search engine how to LoRA fine-tune with Apple's MLX. The top-ranked guides tell you to use `--adapter-file` and that weights land in `adapters.npz`. The shipped tool takes `--adapter-path` and writes `adapters.safetensors`. The guides are not wrong — they were right in 2024. Search ranks by popularity, popularity accrues over time, and time is exactly what makes an API guide stale. **On fast-moving libraries, search reliably returns the confident, well-written, obsolete answer.**

Two more failures compound it:

- **Context dilution.** A 262K window is not 262K of *effective* reasoning. Fetched pages are ~90% navigation chrome, and ten of them in a 9B's context makes it worse at the coding task, not better.
- **Uncalibrated confidence.** "Ornith is absolutely sure it has collected sufficient information" is the least reliable signal a small model emits. Small models are confidently wrong at roughly the same fluency they are confidently right.

So this harness does not gate on searching enough, or on the model feeling ready. It gates on three things in order:

### Ground → Distill → Verify

**1. Ground in the installed artifact.** For any library actually on the machine, the installed code outranks every blog post and every model memory. `inspect_api` imports the module in the target interpreter and reports the real version, real signatures, real docstrings, real source. Those facts are true for *this version, today*. No web page can make that claim.

```
$ inspect_api("httpx", "Client")
VERSION: httpx==0.28.1   <-- pin any documentation you read to THIS version
SIGNATURE: httpx.Client(*, auth=None, params=None, ..., proxy=None, ...)
```

That single call settles a question search would have gotten wrong (`proxies=` was removed in 0.28).

**2. Distill in a side context.** `research_api` still searches heavily — search is unmetered here, that part of the plan was right. But it runs the searching and reading in a *separate* model context and returns a compact, version-pinned API brief. Raw HTML never touches the main agent loop. Sources are ranked so official repos and docs outrank tutorial farms, and the brief must mark anything not locally confirmed as `[UNVERIFIED]`.

**3. Verify by execution.** `verify_snippet` runs the smallest slice that would prove the API call correct — do the imports resolve, does the call accept these kwargs, does one tiny step run — against the real installed libraries. A five-line snippet that executes is worth more than five pages that were read. This replaces model confidence with a mechanical gate.

**Web search is retained and used aggressively — it is just demoted from *the* answer to one of three evidence sources, and it loses every tie to the installed package.**

The system prompt makes the precedence explicit:

```
1. verify_snippet   — code you ran, that worked
2. inspect_api      — the installed package's real signatures
3. official docs for the MATCHING version
4. blog posts, tutorials, StackOverflow
5. your own recollection
```

Recollection is last on purpose.

---

## Install

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

## Serving Ornith-1.0-9B

vLLM, with the tool and reasoning parsers the model card specifies:

```bash
vllm serve deepreinforce-ai/Ornith-1.0-9B --served-model-name Ornith-1.0-9B --max-model-len 262144 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3
```

SGLang:

```bash
python -m sglang.launch_server --model-path deepreinforce-ai/Ornith-1.0-9B --context-length 262144 --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

The harness also works against llama.cpp and Ollama; those lack a reasoning parser, so `<think>` blocks arrive inline in `content` and are stripped client-side.

## Unlimited local search

SearXNG is a metasearch aggregator you self-host: no API key, no quota, no per-query cost. That is what makes "search a lot" a default behaviour rather than a rationed one.

```bash
python -c "import secrets; print(secrets.token_hex(32))"   # paste into settings.yml
docker compose -f deploy/searxng/docker-compose.yml up -d
```

The one setting that matters is already in `deploy/searxng/settings.yml`:

```yaml
search:
  formats:
    - html
    - json
```

SearXNG enables only HTML by default and returns **403 Forbidden** for `format=json` without it — far and away the most common reason `web_search` looks broken.

## Run

```bash
.venv/bin/ornith --doctor
```

```bash
.venv/bin/ornith "Write an MLX LoRA fine-tuning script for Qwen3-4B on this Mac"
```

Omit the task for an interactive session. `-v` shows reasoning and full tool output.

---

## Tools

| Tool | Purpose |
|---|---|
| `inspect_api` | **Ground truth**: real version, signatures, docstrings, source from the installed package |
| `cli_help` | Real `--help` output for an installed command (flags drift fastest) |
| `research_api` | Ground → search → read → distil into a version-pinned API brief, in a side context |
| `verify_snippet` | Execute a claim against real libraries; pass/fail with diagnostic hints |
| `web_search` | Unmetered SearXNG metasearch |
| `web_fetch` | URL → readable text, code blocks preserved, GitHub blobs auto-rewritten to raw |
| `run_shell` | Build, test, install, execute |
| `read_file` / `write_file` / `edit_file` | File operations, `edit_file` is exact-string |
| `glob_files` / `grep` | Find files and search contents |

## Configuration

Everything is environment-overridable; defaults follow the model card.

| Variable | Default | Notes |
|---|---|---|
| `ORNITH_BASE_URL` | `http://127.0.0.1:8000/v1` | |
| `ORNITH_MODEL` | `Ornith-1.0-9B` | |
| `ORNITH_TEMPERATURE` / `ORNITH_TOP_P` / `ORNITH_TOP_K` | `0.6` / `0.95` / `20` | model card production profile |
| `ORNITH_SOFT_CONTEXT` | `96000` | compaction threshold, well under the 262K max |
| `ORNITH_SEARXNG_URL` | `http://127.0.0.1:8888` | |
| `ORNITH_PYTHON` | auto-detects `.venv` | **the interpreter introspected and verified against** |
| `ORNITH_WORKSPACE` | cwd | |

`ORNITH_PYTHON` is the important one: it must point at the interpreter the generated code will actually run under, since that is what makes introspection ground truth rather than a guess.

## Implementation notes

- **Reasoning is never replayed.** Ornith's own `<think>` output is stripped from history. Qwen-lineage models degrade when their stale reasoning is fed back, and it burns context for nothing.
- **Tool arguments are repaired, not rejected.** The `qwen3_xml` parser occasionally emits near-JSON (trailing commas, markdown fences). A hard parse failure costs a whole agent step, so the client repairs what it can and returns an actionable error otherwise.
- **Compaction elides old tool payloads**, not conversation structure — fetched pages and test logs are what flood context; the model's conclusions about them are what must survive.
- **Tool errors are written for the model.** A wrong signature returns "call `inspect_api` on this symbol — do not guess again," not a bare traceback.

## Tests

```bash
.venv/bin/pytest tests/ -q
```

25 tests, no live model or search backend required — the agent loop is exercised against a scripted client.
