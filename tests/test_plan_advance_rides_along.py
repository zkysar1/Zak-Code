"""ADR-0237, ADR-0416: a plan advance rides with the next step's first call, never alone.

A response that only updates the plan costs a whole model call, and on a slow backend it is the
most expensive kind (measured 2026-09-23 on the 131k P40 pod: 17.8 and 22.3 percent of the two
worker sessions' model time). ADR-0237 asked the model to pair the update with the work in one
response; ADR-0416 moved the close inside the call itself, as its ``step_done`` argument (pinned
in test_plan_step_done.py). These tests pin the one sentence that says so on every surface the
model reads about the plan (``PLAN_ADVANCE``), the batch mechanics of a response that still pairs
update_plan with work (the plan runs first, so the work is credited to the step it starts), and
the one exception: a paged skill's section, whose next section arrives only in the reply to the
update.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from zakcode.agent.loop import (
    _MIDTURN_SAY_FRAME,
    _OBSERVATION_FRAME,
    _PLAN_JUST_UPDATED,
    _SESSION_START_FRAME,
    AgentLoop,
    _control_rail,
)
from zakcode.agent.prompt import SystemPromptBuilder
from zakcode.config import PermissionTier, load_settings
from zakcode.messages import Message, ToolResultBlock, ToolUseBlock
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.session.store import Session
from zakcode.tasks import Task, skill_pages
from zakcode.tools.base import (
    ConcurrencyClass,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    ToolSpec,
)
from zakcode.tools.builtins.update_plan import PLAN_ADVANCE, UpdatePlanTool
from zakcode.usage import Usage


class _Scripted(Provider):
    def __init__(self, results: list[LLMResult]) -> None:
        self._results = results
        self.calls = 0

    async def acomplete(self, messages, *, system=None, tools=None, **kw) -> LLMResult:
        i = min(self.calls, len(self._results) - 1)
        self.calls += 1
        return self._results[i]

    def count_tokens(self, messages, *, system=None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)


class _Write(Tool):
    spec = ToolSpec(
        name="write_file",
        description="fake write",
        required_permission=PermissionTier.WORKSPACE_WRITE,
        concurrency=ConcurrencyClass.NEVER_PARALLEL,
    )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok("written")


def _batch(*calls: ToolCall) -> LLMResult:
    return LLMResult(text="", tool_calls=list(calls), usage=Usage(total_tokens=1))


def _plan(a: str, b: str = "pending") -> ToolCall:
    return ToolCall(
        id="p",
        name="update_plan",
        arguments={"tasks": [{"title": "a", "status": a}, {"title": "b", "status": b}]},
    )


def _write() -> ToolCall:
    return ToolCall(id="w", name="write_file", arguments={"path": "b.txt"})


def _judge_ok() -> LLMResult:
    # The decomposition judge (ADR-0050) reads one scorecard when the plan is first laid out.
    return LLMResult(
        text='{"scores": {"coverage": 0.9, "granularity": 0.9, "ordering": 0.9, "soundness": 0.9}}',
        usage=Usage(total_tokens=2),
    )


def _done() -> LLMResult:
    return LLMResult(text="stopping here", usage=Usage(total_tokens=1))


def test_the_sentence_is_on_every_surface_that_says_how_the_plan_moves(tmp_path: Path) -> None:
    assert PLAN_ADVANCE in UpdatePlanTool.spec.description
    assert PLAN_ADVANCE in SystemPromptBuilder().build(load_settings(workspace_root=tmp_path))

    loop = AgentLoop(_Scripted([_done()]), ToolRegistry(), Session(cwd=str(tmp_path), model="t"))
    network = loop.session.task_network
    network.tasks = [Task(title="a", status="in_progress"), Task(title="b")]
    network.normalize()
    reminder = loop._plan_reminder()
    assert reminder is not None and PLAN_ADVANCE in reminder.text


async def test_the_receipt_of_a_plan_update_says_it_too() -> None:
    from zakcode.tasks import TaskNetwork

    network = TaskNetwork()
    ctx = ToolContext(workspace_root=Path("/tmp"), task_network=network)
    res = await UpdatePlanTool().execute(
        {"tasks": [{"title": "a", "status": "in_progress"}, {"title": "b"}]}, ctx
    )
    assert not res.is_error
    assert res.hint is not None and PLAN_ADVANCE in res.hint  # the rail after the receipt


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("order", "credited"),
    [
        pytest.param("plan first", "b", id="the plan first credits the step it starts"),
        pytest.param("work first", "a", id="the work first credits the step it closes"),
    ],
)
async def test_a_paired_response_credits_the_work_to_the_step_the_batch_leaves_current(
    tmp_path: Path, streaming: bool, order: str, credited: str
) -> None:
    # Why a response that pairs update_plan with work sends the plan first, as the system prompt
    # still says of the first plan: a call's evidence belongs to the step that is current when it
    # runs (ADR-0110), and a batch runs in order.
    advance, work = _plan("done", "in_progress"), _write()
    paired = _batch(advance, work) if order == "plan first" else _batch(work, advance)
    registry = ToolRegistry()
    registry.register(_Write())
    registry.register(UpdatePlanTool())
    session = Session(cwd=str(tmp_path), model="t")
    loop = AgentLoop(
        _Scripted([_batch(_plan("in_progress")), _judge_ok(), paired, _done()]),
        registry,
        session,
        max_iterations=8,
    )
    if streaming:
        async for _event in loop.astream_turn("do a then b"):
            pass
    else:
        await loop.arun_turn("do a then b")

    steps = {step.title: step for step in session.task_network.leaves()}
    assert steps["a"].status == "done" and steps["b"].status == "in_progress"
    holders = [
        title
        for title, step in steps.items()
        if any("write_file" in line for line in step.evidence)
    ]
    assert holders == [credited]


def test_a_paged_section_says_its_update_goes_alone_and_the_last_section_does_not() -> None:
    body = "# S\n\nfront\n\n## Phase 1\n" + "a " * 4000 + "\n\n## Phase 2\n" + "b " * 4000 + "\n"
    pages = skill_pages(body, skill="demo")
    assert pages is not None and pages.count == 2
    assert "update_plan, alone in its response" in pages.render(1)
    assert "section 2 of 2 arrives in the reply to that call" in pages.render(1)
    assert "alone in its response" not in pages.render(2)


# ── ADR-0371: the plan line after a response that only updated the plan ────────────────


def _after(
    tmp_path: Path, *responses: tuple[str, ...], tasks: list[Task] | None = None
) -> AgentLoop:
    """A loop whose session holds ``responses``, each the tool names of one assistant response."""
    loop = AgentLoop(_Scripted([_done()]), ToolRegistry(), Session(cwd=str(tmp_path), model="t"))
    network = loop.session.task_network
    network.tasks = tasks or [Task(title="a", status="in_progress"), Task(title="b")]
    network.normalize()
    for i, names in enumerate(responses):
        blocks = [ToolUseBlock(id=f"c{i}{name}", name=name, input={}) for name in names]
        message = (
            Message(role="assistant", blocks=blocks) if blocks else Message.assistant_text("x")
        )
        loop.session.messages.append(message)
        results = [ToolResultBlock(tool_use_id=block.id, output="ok") for block in blocks]
        if results:
            loop.session.messages.append(Message.tool_results(results))
    return loop


def _line(loop: AgentLoop) -> str:
    reminder = loop._plan_reminder()
    assert reminder is not None
    return reminder.text


def test_after_a_response_that_only_planned_the_line_says_do_the_step(tmp_path: Path) -> None:
    # Measured 2026-11-06: 2,054 of 2,062 update_plan calls alone in their response, 57.5 model
    # hours in 24 hours on ten sessions, a third changing nothing. The line rides last on every
    # call, and it said to keep the plan current right after the model had.
    text = _line(_after(tmp_path, ("update_plan",)))

    assert text.startswith(_PLAN_JUST_UPDATED)
    assert PLAN_ADVANCE not in text
    assert "<- current" in text  # the step it names is on the board it shows


@pytest.mark.parametrize(
    "response",
    [("bash",), ("update_plan", "bash"), ("bash", "update_plan"), ()],
    ids=["work", "plan with work", "work with plan", "text"],
)
def test_after_any_other_response_the_line_keeps_the_plan_current(
    tmp_path: Path, response: tuple[str, ...]
) -> None:
    text = _line(_after(tmp_path, response))

    assert PLAN_ADVANCE in text and _PLAN_JUST_UPDATED not in text


def test_with_no_response_yet_the_line_keeps_the_plan_current(tmp_path: Path) -> None:
    assert PLAN_ADVANCE in _line(_after(tmp_path))


def test_the_last_response_decides_not_an_earlier_plan_call(tmp_path: Path) -> None:
    assert PLAN_ADVANCE in _line(_after(tmp_path, ("update_plan",), ("bash",)))
    assert _line(_after(tmp_path, ("bash",), ("update_plan",))).startswith(_PLAN_JUST_UPDATED)


def test_with_no_current_step_the_line_keeps_the_plan_current(tmp_path: Path) -> None:
    # It would name a step the board does not mark.
    tasks = [Task(title="a", status="blocked", note="waiting on x")]

    assert PLAN_ADVANCE in _line(_after(tmp_path, ("update_plan",), tasks=tasks))


def test_an_undecomposed_step_still_asks_for_a_plan_update(tmp_path: Path) -> None:
    tasks = [Task(title="a", kind="compound", status="in_progress"), Task(title="b")]

    text = _line(_after(tmp_path, ("update_plan",), tasks=tasks))

    assert PLAN_ADVANCE in text and "decompose them" in text


def test_the_quality_note_waits_until_there_is_work_to_show(tmp_path: Path) -> None:
    # Its receipt's twin was followed by another plan call 56 percent of the time, a clean receipt
    # 30 percent.
    assert "Plan quality" in _line(_after(tmp_path, ("bash",)))
    assert "Plan quality" not in _line(_after(tmp_path, ("update_plan",)))


def test_the_line_says_the_plan_was_called_and_asks_for_the_step_in_words(tmp_path: Path) -> None:
    # A third of the calls change nothing, so the line says the tool was called, not that the plan
    # was updated. The words are read here, not the constant, so a line that loses its instruction
    # fails this test.
    text = _line(_after(tmp_path, ("update_plan",)))

    assert text.startswith(
        "[plan] Harness-tracked plan for the current goal. Your last response called update_plan "
        "and nothing else. "
    )
    assert "updated in your last response" not in text
    assert (
        "Do not call update_plan in this response: do the step marked '<- current' now with a "
        "tool call.\n\n" in text
    )


@pytest.mark.parametrize(
    "said",
    [
        "do x instead",
        _MIDTURN_SAY_FRAME.format(text="look at y first"),
        _OBSERVATION_FRAME.format(envelope_id="e1", text="the door opened"),
        _SESSION_START_FRAME.format(why="a new session is starting", text="goal g in flight"),
    ],
    ids=["new turn", "operator note", "perception", "hook"],
)
def test_input_after_the_plan_call_keeps_the_plan_current(tmp_path: Path, said: str) -> None:
    # The model has not answered what spoke after its plan call, and "do the step now" would talk
    # over it.
    loop = _after(tmp_path, ("update_plan",))
    loop.session.messages.append(Message.user(said))

    text = _line(loop)

    assert PLAN_ADVANCE in text and _PLAN_JUST_UPDATED not in text


def test_a_harness_rail_after_the_plan_call_still_says_do_the_step(tmp_path: Path) -> None:
    # The next section of a paged skill arrives as a [harness] rail right after the update that
    # closed a section. That is the harness, not input, and the step it brings is the one to do.
    loop = _after(tmp_path, ("update_plan",))
    loop.session.messages.append(Message.user(_control_rail("Section 2 of 3 of skill 'w'.")))

    assert _line(loop).startswith(_PLAN_JUST_UPDATED)


class _Recording(_Scripted):
    def __init__(self, results: list[LLMResult]) -> None:
        super().__init__(results)
        self.requests: list[list[Any]] = []

    async def acomplete(self, messages, *, system=None, tools=None, **kw) -> LLMResult:
        self.requests.append(list(messages))
        return await super().acomplete(messages, system=system, tools=tools, **kw)


@pytest.mark.parametrize("streaming", [False, True], ids=["run", "stream"])
async def test_a_turn_reads_the_line_on_the_call_after_a_plan_call_and_not_after_work(
    tmp_path: Path, streaming: bool
) -> None:
    registry = ToolRegistry()
    registry.register(_Write())
    registry.register(UpdatePlanTool())
    provider = _Recording(
        [
            _batch(_plan("in_progress")),
            _judge_ok(),
            _batch(_write()),
            _batch(_plan("done", "in_progress")),
            _batch(_write()),
            _done(),
        ]
    )
    loop = AgentLoop(provider, registry, Session(cwd=str(tmp_path), model="t"), max_iterations=8)
    if streaming:
        async for _event in loop.astream_turn("do a then b"):
            pass
    else:
        await loop.arun_turn("do a then b")

    shown = [
        any(_PLAN_JUST_UPDATED in message.text for message in request)
        for request in provider.requests
        if any("[plan]" in message.text for message in request)
    ]
    assert shown[:4] == [True, False, True, False]  # the plan gate's nudges follow
