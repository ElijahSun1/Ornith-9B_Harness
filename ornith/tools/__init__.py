"""Tool registry, tool profiles, and the execution policy.

Tools are plain functions decorated with @tool. The decorator records an
OpenAI-style JSON schema so the set can be handed straight to
/v1/chat/completions, where vLLM's qwen3_xml parser turns Ornith's XML emission
back into structured tool_calls.

Three things here are design decisions rather than plumbing:

* **Profiles.** Every tool schema is prompt tokens on *every* turn, and every
  extra tool is another way for a 9B to pick wrong. The full set is ~13 tools;
  `core` is 8. Handing a small model only the tools its task needs measurably
  reduces flailing, so the profile is a first-class knob, not a hidden constant.

* **Policy.** `mutating` is enforced, not decorative. Read-only mode refuses
  writes at the registry boundary -- one gate, not a promise repeated in every
  tool's docstring -- and returns a *model-readable* refusal so the run can
  continue instead of dying.

* **Errors are instructions.** A tool that fails tells the model what to do
  next. This matters far more for a 9B than for a frontier model: it cannot
  reliably infer the fix from a bare traceback.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

Handler = Callable[..., str]


class PolicyViolation(RuntimeError):
    """Raised by a tool when the policy forbids what was asked.

    Carries a message written for the model: what was refused, and what to do
    instead. Surfaced verbatim, without a traceback -- a stack trace here is
    noise that teaches the model nothing.
    """


@dataclass
class Policy:
    """What the tool layer is allowed to do to the machine."""

    read_only: bool = False
    confine_to_workspace: bool = True
    workspace: str = ""

    @classmethod
    def from_config(cls, config: Any) -> "Policy":
        return cls(
            read_only=config.read_only,
            confine_to_workspace=config.confine_to_workspace,
            workspace=config.workspace,
        )


# Module-level singleton: tools are plain functions and reach for this directly.
POLICY = Policy()


def set_policy(policy: Policy) -> None:
    global POLICY
    POLICY = policy


@dataclass
class Tool:
    name: str
    description: str
    properties: dict[str, Any]
    required: list[str]
    handler: Handler
    # Tools that change the world. Gated by Policy.read_only, and used by the
    # agent loop to decide whether an identical repeated call is a genuine
    # no-op (see Agent._loop_guard).
    mutating: bool = False
    profiles: tuple[str, ...] = field(default_factory=tuple)

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.properties,
                    "required": self.required,
                },
            },
        }

    def run(self, arguments: dict[str, Any]) -> str:
        if self.mutating and POLICY.read_only:
            return (
                f"REFUSED: {self.name} modifies the machine and this run is read-only. "
                "Describe the change you would make instead, or ask the user to re-run "
                "without --read-only. Read-only tools still work."
            )
        try:
            return self.handler(**arguments)
        except PolicyViolation as exc:
            return f"REFUSED: {exc}"
        except TypeError as exc:
            # Almost always a bad/missing argument from the model. Tell it
            # exactly what the tool expects so the retry can succeed.
            return (
                f"ERROR: bad arguments for {self.name}: {exc}\n"
                f"Expected properties: {list(self.properties)}; required: {self.required}"
            )
        except Exception as exc:  # noqa: BLE001 - tool errors are model-visible data
            return f"ERROR: {self.name} raised {type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"


REGISTRY: dict[str, Tool] = {}


def tool(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str] | None = None,
    mutating: bool = False,
    profiles: tuple[str, ...] = ("full",),
) -> Callable[[Handler], Handler]:
    def decorate(fn: Handler) -> Handler:
        REGISTRY[name] = Tool(
            name=name,
            description=description,
            properties=properties,
            required=required or [],
            handler=fn,
            mutating=mutating,
            profiles=tuple(profiles),
        )
        return fn

    return decorate


def load_all() -> None:
    """Import every tool module so the registry is populated."""
    from . import files, introspect, plan, research, shell, web  # noqa: F401


#: What each profile is for. `full` is everything; `core` is a file/shell agent
#: with the local API oracle and nothing else; `offline` drops anything that
#: touches the network, which is also the fastest way to test the harness
#: without SearXNG running.
PROFILE_DESCRIPTIONS = {
    "core": "files, shell, local introspection, plan. Smallest schema block; best on a 9B for well-specified tasks.",
    "offline": "core + verification and CLI help, no network tools.",
    "full": "every tool, including unmetered web search and grounded research.",
}


def profile_names(profile: str = "full") -> list[str]:
    load_all()
    if profile not in PROFILE_DESCRIPTIONS:
        known = ", ".join(PROFILE_DESCRIPTIONS)
        raise ValueError(f"unknown tool profile {profile!r}; known profiles: {known}")
    return sorted(n for n, t in REGISTRY.items() if profile in t.profiles)


def schemas(names: list[str] | None = None) -> list[dict[str, Any]]:
    load_all()
    items = REGISTRY.values() if names is None else [REGISTRY[n] for n in names]
    return [t.schema() for t in items]


def get(name: str) -> Tool | None:
    load_all()
    return REGISTRY.get(name)
