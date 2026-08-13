"""Externalised task state.

A 9B does not hold a six-step plan reliably across forty turns of tool output.
It does not forget the plan so much as get *pulled off* it: a long test log or a
fetched page dominates the recent context, and the next turn optimises for that
instead of for the task. The failure looks like competence -- each individual
step is sensible -- which is what makes it expensive.

The fix is not a longer prompt. It is to keep the plan out of the model's
memory entirely: the model rewrites it here, the harness stores it, and the
harness re-pins it at the *end* of context on every single turn, where recency
works for us instead of against us (see Agent._pinned_state).

The tool takes one argument on purpose. Diff-style plan updates ("mark step 3
done") are a second thing to get right, and a small model gets them wrong often
enough that the stored plan drifts from reality. Rewriting the whole checklist
is more tokens and fewer bugs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import tool


@dataclass
class PlanState:
    text: str = ""
    revision: int = 0
    updated_at_step: int = 0
    history: list[str] = field(default_factory=list)

    def render(self) -> str:
        if not self.text:
            return ""
        return f"CURRENT PLAN (revision {self.revision}):\n{self.text}"

    def clear(self) -> None:
        self.text = ""
        self.revision = 0
        self.updated_at_step = 0
        self.history.clear()


PLAN = PlanState()


def _summarise(text: str) -> str:
    done = text.count("[x]") + text.count("[X]")
    todo = text.count("[ ]")
    active = text.count("[>]")
    return f"{done} done, {active} in progress, {todo} remaining"


@tool(
    name="update_plan",
    description=(
        "Record your plan for this task as a checklist, and rewrite it whenever "
        "something changes. The harness keeps the latest version pinned in front of "
        "you at all times, so this is how you avoid losing the thread across long "
        "tool output. Write the WHOLE checklist every time -- one step per line, each "
        "marked [ ] not started, [>] in progress, or [x] done. Call it once early to "
        "lay out the work, then again as steps complete or the approach changes. "
        "Keep steps concrete and verifiable ('run pytest and get a clean exit'), not "
        "vague ('handle testing')."
    ),
    properties={
        "plan": {
            "type": "string",
            "description": (
                "The complete checklist, one step per line, e.g.\n"
                "[x] inspect_api on mlx_lm.tuner to get the real train() signature\n"
                "[>] verify a 2-step training run on a tiny model\n"
                "[ ] write the full script and run it"
            ),
        },
    },
    required=["plan"],
    profiles=("core", "offline", "full"),
)
def update_plan(plan: str) -> str:
    text = (plan or "").strip()
    if not text:
        return "ERROR: plan was empty. Send the full checklist, one step per line."

    if text == PLAN.text:
        return (
            f"Plan unchanged ({_summarise(text)}). It is already pinned in your context -- "
            "do not re-send it; do the next unfinished step instead."
        )

    PLAN.history.append(PLAN.text)
    PLAN.text = text
    PLAN.revision += 1
    return (
        f"Plan recorded (revision {PLAN.revision}: {_summarise(text)}). "
        "It is now pinned at the end of your context every turn -- you do not need to "
        "repeat it in your replies. Start the next unfinished step."
    )
