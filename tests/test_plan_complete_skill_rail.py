"""ADR-0447: a plan finished in a typed ``/<skill>`` turn names the skill on all three of its
finished-plan rails, and a plan finished in a loop session names the loop on all three.

A typed skill turn anchors its plan's request as "/<skill> (typed skill turn)" (ADR-0112), so
ADR-0108's rails told the model to answer a command. An unattended session opened by a typed
skill finished a plan, was told to answer the original request, answered that the skill had
succeeded and ended its turn, with the work the skill had handed it undone. ADR-0392 had given a
loop session its own rail, but only on update_plan's receipt: the loop's per-call plan line and
its bare-status rail still asked for the verdict.

Hermetic: the tool is driven directly for the receipt, and a scripted provider (tier 1, no
network) drives both turn paths for the per-call plan line and the bare-status rail.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_plan_verdict import (
    BARE_STATUS,
    _completing_script,
    _done,
    _harness_nudges,
    _loop,
    _plan_call,
    _review_ok,
    _Scripted,
)
from tests.test_refused_stop_silences_answer_now import _run
from zakcode.agent.loop import _VERDICT_NUDGE, _verdict_nudge
from zakcode.providers.base import LLMResult
from zakcode.tasks import PlanContext, TaskNetwork
from zakcode.tools.base import ToolContext
from zakcode.tools.builtins.update_plan import (
    _COMPLETE_HINT,
    _LOOP_PASS,
    _PLAN_COMPLETE,
    _SKILL_PASS,
    UpdatePlanTool,
    finished_plan_pass,
)

DONE = [{"title": "a", "status": "done"}, {"title": "b", "status": "done"}]
SKILL_TURN = (
    "<command-message>triage is running</command-message>\n"
    "<command-name>/triage</command-name>\n\n"
    "Sort the open reports."
)
SKILL_SENTENCE = _SKILL_PASS.format(skill="triage")
LOOP_SENTENCE = _LOOP_PASS.format(skill="cycle")
NEXT = "Sorted both reports; the duplicate is closed."
STATUS_RAIL = "ended on the plan's status"


def _network(skill: str = "") -> TaskNetwork:
    network = TaskNetwork()
    request = f"/{skill} (typed skill turn)" if skill else "why does the build flake?"
    network.context = PlanContext(request=request, skill=skill)
    return network


def _ctx(*, skill: str = "", loop_skill: str = "") -> ToolContext:
    return ToolContext(
        workspace_root=Path("/tmp"), task_network=_network(skill), loop_skill=lambda: loop_skill
    )


def _skill_script(*completions: str) -> list[LLMResult]:
    """A finished plan, then the given completions. A typed skill turn calls no decomposition
    judge, so unlike :func:`_completing_script` there is no scorecard to script."""
    return [
        _plan_call([{"title": "A", "status": "done"}, {"title": "B", "status": "done"}]),
        *(_done(t) for t in completions),
        _review_ok(),
    ]


def _plan_lines(provider: _Scripted) -> list[str]:
    """Every per-call "plan complete" line the turn sent (ADR-0108's ephemeral line)."""
    return [m.text for seen in provider.seen for m in seen if "[plan] Plan complete" in m.text]


# ── the one reading all three rails share ────────────────────────────────────


@pytest.mark.parametrize(
    ("loop_skill", "skill", "said"),
    [
        ("", "triage", SKILL_SENTENCE),
        ("cycle loop", "", LOOP_SENTENCE),
        ("cycle loop", "triage", LOOP_SENTENCE),
        ("", "", ""),
        ("   ", "", ""),
    ],
    ids=["typed-skill", "loop", "a-named-loop-wins", "request", "blank-loop"],
)
def test_whose_pass_a_finished_plan_was(loop_skill: str, skill: str, said: str) -> None:
    assert finished_plan_pass(loop_skill, _network(skill)) == said


def test_without_a_network_only_the_loop_is_read() -> None:
    assert finished_plan_pass("", None) == ""
    assert finished_plan_pass("cycle loop", None) == LOOP_SENTENCE


def test_the_bare_status_rail_keeps_its_verdict_form_for_a_request() -> None:
    assert _verdict_nudge("") == _VERDICT_NUDGE
    assert _verdict_nudge(SKILL_SENTENCE).endswith(SKILL_SENTENCE)
    assert "request" not in _verdict_nudge(SKILL_SENTENCE)


# ── the receipt ──────────────────────────────────────────────────────────────


async def test_a_plan_finished_in_a_typed_skill_turn_gets_the_skill_rail() -> None:
    result = await UpdatePlanTool().execute({"tasks": DONE}, _ctx(skill="triage"))
    assert result.hint == _PLAN_COMPLETE + SKILL_SENTENCE
    assert "This turn runs the /triage skill" in result.hint
    assert "or the skill it handed over to" in result.hint
    # The words the session acted on are gone, not reworded around (ADR-0392's reason).
    assert "request" not in result.hint and "verdict" not in result.hint


async def test_a_named_loop_wins_over_the_typed_skill_on_the_receipt() -> None:
    ctx = _ctx(skill="triage", loop_skill="cycle loop")
    result = await UpdatePlanTool().execute({"tasks": DONE}, ctx)
    assert result.hint == _PLAN_COMPLETE + LOOP_SENTENCE


async def test_a_plain_request_keeps_the_verdict_rail_on_the_receipt() -> None:
    result = await UpdatePlanTool().execute({"tasks": DONE}, _ctx())
    assert result.hint == _COMPLETE_HINT


# ── the seam: what the loop anchors and sends ────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_a_typed_skill_turn_anchors_its_skill(streamed: bool) -> None:
    loop, session = _loop(_Scripted(_skill_script(NEXT)))
    assert await _run(loop, SKILL_TURN, streamed=streamed) == "completed"
    assert session.task_network.context.skill == "triage"
    assert session.task_network.context.request == "/triage (typed skill turn)"


@pytest.mark.asyncio
async def test_a_plain_turn_anchors_no_skill() -> None:
    loop, session = _loop(_Scripted(_completing_script(NEXT)))
    assert (await loop.arun_turn("why does the build flake?")).stop_reason == "completed"
    assert session.task_network.context.skill == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_the_plan_line_after_a_typed_skill_plan_finishes_names_the_skill(
    streamed: bool,
) -> None:
    provider = _Scripted(_skill_script(NEXT))
    loop, _ = _loop(provider)
    assert await _run(loop, SKILL_TURN, streamed=streamed) == "completed"
    (line,) = _plan_lines(provider)
    assert SKILL_SENTENCE in line
    assert "original request" not in line.lower() and "verdict" not in line.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_a_bare_status_in_a_typed_skill_turn_is_sent_on_with_the_skill(
    streamed: bool,
) -> None:
    provider = _Scripted(_skill_script(BARE_STATUS, NEXT))
    loop, session = _loop(provider)
    assert await _run(loop, SKILL_TURN, streamed=streamed) == "completed"
    (nudge,) = [t for t in _harness_nudges(session) if STATUS_RAIL in t]
    assert _verdict_nudge(SKILL_SENTENCE) in nudge
    assert "original request" not in nudge.lower()
    assert all(SKILL_SENTENCE in line for line in _plan_lines(provider))


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_a_loop_session_names_its_loop_on_the_plan_line_and_the_status_rail(
    streamed: bool,
) -> None:
    provider = _Scripted(_completing_script(BARE_STATUS, NEXT))
    loop, session = _loop(provider)
    session.loop_skill = "cycle loop"  # a hook named the loop on an earlier turn (ADR-0187)
    assert await _run(loop, "next pass", streamed=streamed) == "completed"
    lines = _plan_lines(provider)
    assert lines and all(LOOP_SENTENCE in line for line in lines)
    (nudge,) = [t for t in _harness_nudges(session) if STATUS_RAIL in t]
    assert _verdict_nudge(LOOP_SENTENCE) in nudge


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_a_plain_turn_keeps_the_request_on_the_plan_line_and_the_status_rail(
    streamed: bool,
) -> None:
    provider = _Scripted(_completing_script(BARE_STATUS, NEXT))
    loop, session = _loop(provider)
    assert await _run(loop, "why does the build flake?", streamed=streamed) == "completed"
    lines = _plan_lines(provider)
    assert lines and all("original request" in line.lower() for line in lines)
    (nudge,) = [t for t in _harness_nudges(session) if STATUS_RAIL in t]
    assert _VERDICT_NUDGE in nudge
