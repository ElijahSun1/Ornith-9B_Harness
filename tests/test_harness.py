"""Tests that run without a live model or a live search backend."""

from __future__ import annotations

import json

import pytest

from ornith import tools
from ornith.agent import Agent, estimate_tokens
from ornith.client import OrnithClient, ToolCall, Turn, repair_json_args, strip_thinking
from ornith.tools.introspect import inspect_api
from ornith.tools.research import _rank
from ornith.tools.research import verify_snippet


# --- client normalisation -------------------------------------------------

def test_strip_thinking_removes_closed_block():
    assert strip_thinking("<think>plan plan</think>Answer") == "Answer"


def test_strip_thinking_removes_unterminated_block():
    # Happens when generation hits max_tokens mid-thought.
    assert strip_thinking("Partial<think>never closed") == "Partial"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"a": 1}', {"a": 1}),
        ('{"a": 1,}', {"a": 1}),                      # trailing comma
        ('```json\n{"a": 1}\n```', {"a": 1}),          # fenced
        ('noise {"a": 1} noise', {"a": 1}),            # embedded
        ("", {}),
        ("not json at all", {}),
    ],
)
def test_repair_json_args(raw, expected):
    assert repair_json_args(raw) == expected


def test_assistant_message_drops_reasoning():
    turn = Turn(
        content="done",
        reasoning="secret chain of thought",
        tool_calls=[],
        raw_message={},
        finish_reason="stop",
        usage={},
    )
    msg = OrnithClient.assistant_message(turn)
    assert msg == {"role": "assistant", "content": "done"}
    assert "secret" not in json.dumps(msg)


def test_assistant_message_preserves_raw_tool_arguments():
    turn = Turn(
        content="",
        reasoning="",
        tool_calls=[ToolCall(id="c1", name="run_shell", arguments={"command": "ls"},
                             raw_arguments='{"command": "ls"}')],
        raw_message={},
        finish_reason="tool_calls",
        usage={},
    )
    msg = OrnithClient.assistant_message(turn)
    assert msg["tool_calls"][0]["function"]["arguments"] == '{"command": "ls"}'


# --- tool registry --------------------------------------------------------

def test_all_tools_expose_valid_openai_schemas():
    schemas = tools.schemas()
    assert len(schemas) >= 10
    for s in schemas:
        fn = s["function"]
        assert fn["name"] and fn["description"]
        params = fn["parameters"]
        assert params["type"] == "object"
        # every required arg must be declared as a property
        assert set(params["required"]) <= set(params["properties"])


def test_tool_run_reports_bad_arguments_instead_of_raising():
    t = tools.get("read_file")
    out = t.run({"wrong_kwarg": 1})
    assert out.startswith("ERROR")
    assert "path" in out  # tells the model what it should have sent


# --- introspection (the ground-truth oracle) ------------------------------

def test_inspect_api_reports_version_and_signature_for_stdlib():
    out = inspect_api("json", "dumps")
    assert "SIGNATURE: json.dumps(" in out
    assert "obj" in out


def test_inspect_api_lists_exports_without_symbol():
    out = inspect_api("json")
    assert "EXPORTS" in out and "dumps" in out


def test_inspect_api_suggests_alternatives_for_missing_symbol():
    out = inspect_api("json", "definitely_not_real")
    assert "no attribute" in out
    assert "dumps" in out  # lists what does exist


def test_inspect_api_handles_missing_module_without_crashing():
    out = inspect_api("a_module_that_does_not_exist_xyz")
    assert "NOT INSTALLED" in out


# --- verification gate ----------------------------------------------------

def test_verify_snippet_passes_on_working_code():
    out = verify_snippet("print('hello')", "print works")
    assert out.startswith("VERIFIED")
    assert "hello" in out


def test_verify_snippet_fails_and_hints_on_missing_module():
    out = verify_snippet("import nonexistent_pkg_xyz", "package present")
    assert out.startswith("FAILED")
    assert "not installed" in out


def test_verify_snippet_hints_at_introspection_on_typeerror():
    out = verify_snippet("dict(1, 2, 3)", "signature ok")
    assert out.startswith("FAILED")


# --- source ranking -------------------------------------------------------

def test_ranking_puts_official_sources_above_lagging_tutorials():
    ranked = _rank([
        {"url": "https://medium.com/@someone/mlx-guide"},
        {"url": "https://github.com/ml-explore/mlx-lm/blob/main/README.md"},
        {"url": "https://example.com/notes"},
    ])
    urls = [r["url"] for r in ranked]
    assert "github.com" in urls[0]
    assert "medium.com" in urls[-1]


# --- agent loop -----------------------------------------------------------

class FakeClient:
    """Scripted client so the loop can be tested without a served model."""

    def __init__(self, turns):
        self._turns = list(turns)
        self.seen_messages = []

    def complete(self, messages, tools=None, **kwargs):
        self.seen_messages.append(messages)
        return self._turns.pop(0)


def _turn(content="", calls=None, finish="stop"):
    return Turn(
        content=content,
        reasoning="",
        tool_calls=calls or [],
        raw_message={},
        finish_reason=finish,
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )


def test_agent_executes_tool_then_returns_answer(tmp_path):
    target = tmp_path / "hi.txt"
    call = ToolCall(
        id="c1",
        name="write_file",
        arguments={"path": str(target), "content": "hello"},
        raw_arguments="{}",
    )
    client = FakeClient([_turn(calls=[call], finish="tool_calls"), _turn("all done")])
    result = Agent(client=client).run("make a file")

    assert result.answer == "all done"
    assert result.tool_calls_made == 1
    assert target.read_text() == "hello"
    assert result.usage["total_tokens"] == 30
    # the tool result was fed back with the matching id
    tool_msgs = [m for m in result.messages if m.get("role") == "tool"]
    assert tool_msgs[0]["tool_call_id"] == "c1"


def test_agent_reports_unknown_tool_back_to_model():
    call = ToolCall(id="c1", name="no_such_tool", arguments={"x": 1}, raw_arguments="{}")
    client = FakeClient([_turn(calls=[call], finish="tool_calls"), _turn("ok")])
    result = Agent(client=client).run("try it")

    tool_msg = [m for m in result.messages if m.get("role") == "tool"][0]
    assert "no tool named" in tool_msg["content"]
    assert "run_shell" in tool_msg["content"]  # lists real options


def test_agent_stops_at_step_limit():
    call = ToolCall(id="c", name="glob_files", arguments={"pattern": "*.none"}, raw_arguments="{}")
    client = FakeClient([_turn(calls=[call], finish="tool_calls") for _ in range(10)])
    agent = Agent(client=client)
    agent.config.max_steps = 3
    result = agent.run("loop forever")
    assert result.stopped_because == "max_steps"
    agent.config.max_steps = 60


def test_compaction_elides_old_tool_output_but_keeps_recent():
    agent = Agent(client=FakeClient([]))
    messages = [{"role": "system", "content": "s"}]
    messages += [{"role": "tool", "tool_call_id": f"c{i}", "content": "x" * 5000} for i in range(12)]

    before = estimate_tokens(messages)
    assert agent._compact(messages) > 0
    assert estimate_tokens(messages) < before
    assert messages[-1]["content"] == "x" * 5000       # recent preserved
    assert "elided" in messages[1]["content"]          # oldest trimmed


def test_wire_messages_strip_internal_keys():
    wire = Agent._for_wire([{"role": "tool", "content": "c", "_elided": True}])
    assert "_elided" not in wire[0]
