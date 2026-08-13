"""Tool registry.

Tools are plain functions decorated with @tool. The decorator records an
OpenAI-style JSON schema so the set can be handed straight to
/v1/chat/completions, where vLLM's qwen3_xml parser turns Ornith's XML emission
back into structured tool_calls.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

Handler = Callable[..., str]


@dataclass
class Tool:
    name: str
    description: str
    properties: dict[str, Any]
    required: list[str]
    handler: Handler
    # Tools that change the world; the loop can gate these in read-only mode.
    mutating: bool = False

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
        try:
            return self.handler(**arguments)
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
) -> Callable[[Handler], Handler]:
    def decorate(fn: Handler) -> Handler:
        REGISTRY[name] = Tool(
            name=name,
            description=description,
            properties=properties,
            required=required or [],
            handler=fn,
            mutating=mutating,
        )
        return fn

    return decorate


def load_all() -> None:
    """Import every tool module so the registry is populated."""
    from . import files, introspect, research, shell, web  # noqa: F401


def schemas(names: list[str] | None = None) -> list[dict[str, Any]]:
    load_all()
    items = REGISTRY.values() if names is None else [REGISTRY[n] for n in names]
    return [t.schema() for t in items]


def get(name: str) -> Tool | None:
    load_all()
    return REGISTRY.get(name)
