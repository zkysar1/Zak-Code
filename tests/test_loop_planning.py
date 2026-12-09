"""Integration tests for the task-network planning wired into the agent loop.

Hermetic: a scripted :class:`Provider` (no network) drives ``update_plan`` calls and
completions, and we assert the loop (1) re-injects the live plan into later provider calls,
(2) nudges before finishing with open plan steps and then completes gracefully (degraded), and
(3) emits a ``task_update`` event on the streaming path. The same script drives both the
buffered and streaming paths (the base ``astream`` wraps ``acomplete``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from zakcode.agent.loop import _MAX_PLAN_IDLE_TURNS, AgentLoop
from zakcode.config import PermissionTier, Settings
from zakcode.events import AgentTaskUpdate
from zakcode.messages import ToolResultBlock
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.session.store import Session
from zakcode.tasks import Task, TaskNetwork
from zakcode.tools.base import (
    ConcurrencyClass,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    ToolSpec,
)
from zakcode.tools.builtins.default_registry import default_registry
from zakcode.tools.builtins.schedule_wakeup import ScheduleWakeupTool
from zakcode.tools.builtins.update_plan import UpdatePlanTool
from zakcode.usage import Usage


class _Scripted(Provider):
    """Returns a fixed sequence of completions and records the messages it was handed."""

    def __init__(self, results: list[LLMResult]) -> None:
        self._results = results
        self.calls = 0
        self.seen: list[list] = []
        self.keys: list[str | None] = []  # each call's affinity key, in call order

    async def acomplete(self, messages, *, system=None, tools=None, **kw) -> LLMResult:
        self.seen.append(list(messages))
        self.keys.append(kw.get("prompt_cache_key"))
        i = min(self.calls, len(self._results) - 1)
        self.calls += 1
        return self._results[i]

    def count_tokens(self, messages, *, system=None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)


def _plan_call(tasks: list[dict]) -> LLMResult:
    return LLMResult(
        text="",
        tool_calls=[ToolCall(id="p1", name="update_plan", arguments={"tasks": tasks})],
        usage=Usage(total_tokens=1),
    )


def _judge_ok() -> LLMResult:
    """A strong scorecard for the always-on decomposition judge (ADR-0050): the judge fires
    once per turn on the first structural plan authoring, so every fixture that authors a
    plan feeds it one canned verdict — strong, so the critique stays silent."""
    import json as _json

    return LLMResult(
        text=_json.dumps(
            {"scores": {"coverage": 0.9, "granularity": 0.9, "ordering": 0.9, "soundness": 0.9}}
        ),
        usage=Usage(total_tokens=2),
    )


def _done(text: str = "all done") -> LLMResult:
    return LLMResult(text=text, tool_calls=[], usage=Usage(total_tokens=1))


def _review_ok() -> LLMResult:
    """The fresh-eyes plan review (ADR-0117): one judge call when a COMPLETED plan tries to
    finish. Scripts whose plan completes carry this approval as their last result."""
    return LLMResult(text='{"approved": true, "issues": ""}', usage=Usage(total_tokens=2))


def _loop(provider: Provider) -> tuple[AgentLoop, Session]:
    session = Session(cwd="/tmp", model="test/model")
    loop = AgentLoop(provider, default_registry(), session, max_iterations=20)
    return loop, session


@pytest.mark.asyncio
async def test_plan_is_persisted_and_reinjected_into_later_calls() -> None:
    provider = _Scripted(
        [_plan_call([{"title": "A", "status": "in_progress"}, {"title": "B"}]), _judge_ok()]
    )
    loop, session = _loop(provider)
    # Provider only ever asks for the plan, then keeps "finishing"; the gate will run.
    provider._results.append(_done())
    await loop.arun_turn("do a two-step thing")

    # The plan is stored on the session (survives the turn / would survive /resume).
    assert [t.title for t in session.task_network.tasks] == ["A", "B"]
    assert session.task_network.tasks[0].id == "1"

    # A provider call AFTER the update_plan saw the live plan re-injected (ephemeral tail),
    # but it was NOT persisted into the durable message history. seen[1] is the judge's own
    # scoring prompt (ADR-0050); seen[2] is the next real completion.
    later = provider.seen[2]
    assert any("[plan]" in m.text and "Current plan" in m.text for m in later)
    assert not any("[plan]" in m.text for m in session.messages)


@pytest.mark.asyncio
async def test_completion_gate_nudges_then_completes_degraded() -> None:
    # Lay out a plan with an open step, then keep trying to finish without resolving it.
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "done"}, {"title": "B", "status": "pending"}]),
            _judge_ok(),
        ]
        + [_done()] * 6
    )
    loop, _ = _loop(provider)
    result = await loop.arun_turn("two steps")

    # call1 plan; call2 the decomposition judge (ADR-0050, silent); calls 3 and 4 are each
    # nudged — two CONSECUTIVE nudges that earned no progress spend the budget (ADR-0115) —
    # and call 5 completes despite the open step, saying how many were left.
    assert result.stop_reason == "completed"
    assert result.degraded is True  # finished with an unresolved plan step
    assert result.open_steps == 1
    assert provider.calls == 5


@pytest.mark.asyncio
async def test_completion_gate_keeps_nudging_while_the_plan_advances() -> None:
    """The no-progress guard only stops REPEATED nudges: a model that advances its plan
    between nudges (here: B pending -> in_progress) earns the full nudge cap."""
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "done"}, {"title": "B", "status": "pending"}]),
            _judge_ok(),
            _done(),
            _plan_call([{"title": "A", "status": "done"}, {"title": "B", "status": "in_progress"}]),
            _done(),
            _done(),
        ]
    )
    loop, _ = _loop(provider)
    result = await loop.arun_turn("two steps")
    assert result.stop_reason == "completed"
    assert result.degraded is True
    # plan, judge, nudged done, plan update (focus moved, nothing CLOSED — churn, not
    # progress, so it still spends the budget), nudged done, final done
    assert provider.calls == 6


@pytest.mark.asyncio
async def test_blocked_step_does_not_hold_up_the_turn() -> None:
    """A step marked status=blocked (waiting on a person / external event) is exempt from
    the completion gate — the escape hatch the nudge text names."""
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "done"}, {"title": "B", "status": "blocked"}]),
            _judge_ok(),
            _done("waiting on the operator"),
        ]
    )
    loop, _ = _loop(provider)
    result = await loop.arun_turn("two steps")
    assert result.stop_reason == "completed"
    assert result.degraded is False  # no nudge at all: blocked is a legitimate wait state
    assert provider.calls == 3  # plan, judge (ADR-0050), done


@pytest.mark.asyncio
async def test_completion_gate_is_inert_when_plan_is_complete() -> None:
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "done"}, {"title": "B", "status": "done"}]),
            _judge_ok(),
            _done(),
            _review_ok(),
        ]
    )
    loop, session = _loop(provider)
    result = await loop.arun_turn("two steps")

    assert result.stop_reason == "completed"
    assert result.degraded is False  # nothing left open -> no nudge, clean finish
    assert provider.calls == 4  # plan, judge (ADR-0050), done, plan review (ADR-0117)
    assert session.task_network.is_complete()


@pytest.mark.asyncio
async def test_no_plan_means_no_gate() -> None:
    provider = _Scripted([_done("just a quick answer")])
    loop, _ = _loop(provider)
    result = await loop.arun_turn("hi")
    assert result.stop_reason == "completed"
    assert result.degraded is False
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_completed_plan_is_reset_at_next_turn_start() -> None:
    # Turn 1 completes a plan; turn 2 (unrelated) must start clean — the finished checklist is
    # neither carried forward nor re-injected.
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "done"}, {"title": "B", "status": "done"}]),
            _judge_ok(),
            _done("turn one finished"),
            _done("turn two answer"),
        ]
    )
    loop, session = _loop(provider)
    await loop.arun_turn("first goal")
    assert session.task_network.is_complete()

    await loop.arun_turn("a different question")
    assert session.task_network.is_empty()  # the completed plan was reset at turn start
    # The new turn's provider call saw no plan re-injected.
    assert not any("[plan]" in m.text for m in provider.seen[-1])


@pytest.mark.asyncio
async def test_incomplete_plan_persists_across_turns() -> None:
    # An UNFINISHED plan carries forward and is re-injected on the next turn (multi-turn work).
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "done"}, {"title": "B", "status": "pending"}]),
            _judge_ok(),
        ]
        + [_done()] * 8
    )
    loop, session = _loop(provider)
    await loop.arun_turn("start the work")
    assert not session.task_network.is_empty() and not session.task_network.is_complete()

    n_calls_after_turn1 = provider.calls
    await loop.arun_turn("keep going")
    # The first provider call of turn 2 re-injected the still-open plan.
    assert any("[plan]" in m.text for m in provider.seen[n_calls_after_turn1])


@pytest.mark.asyncio
async def test_update_plan_rejects_all_malformed_without_wiping_existing_plan() -> None:
    net = TaskNetwork(tasks=[Task(title="keep me", status="in_progress")])
    net.normalize()
    ctx = ToolContext(workspace_root=Path("/tmp"), task_network=net)
    res = await UpdatePlanTool().execute({"tasks": [1, "nope", None]}, ctx)
    assert res.is_error
    assert [t.title for t in net.tasks] == ["keep me"]  # untouched by the bad call


@pytest.mark.asyncio
async def test_streaming_emits_task_update_event() -> None:
    plan = _plan_call([{"title": "A", "status": "in_progress"}, {"title": "B"}])
    provider = _Scripted([plan, _judge_ok()] + [_done()] * 5)
    loop, _ = _loop(provider)
    events = [ev async for ev in loop.astream_turn("two steps")]
    updates = [ev for ev in events if isinstance(ev, AgentTaskUpdate)]
    assert updates, "expected a task_update event after update_plan"
    last = updates[-1]
    assert "Current plan" in last.plan
    assert last.total == 2 and [t["title"] for t in last.tasks] == ["A", "B"]


# R3 (capability-triggered decomposition on stuck) is pinned in tests/test_stuck_decompose.py:
# since ADR-0057 the harness splices investigative steps into the plan itself.


# ── R5: opt-in plan-first gate (plan before you mutate) ───────────────────────


class _FakeWrite(Tool):
    spec = ToolSpec(
        name="write_file",
        description="fake write",
        required_permission=PermissionTier.WORKSPACE_WRITE,
        concurrency=ConcurrencyClass.NEVER_PARALLEL,
    )

    def __init__(self) -> None:
        self.runs = 0

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.runs += 1
        return ToolResult.ok("written")


def _plan_first_loop(provider: Provider, write: _FakeWrite) -> tuple[AgentLoop, Session]:
    reg = ToolRegistry()
    reg.register(write)
    reg.register(UpdatePlanTool())
    session = Session(cwd="/tmp", model="t/m")
    loop = AgentLoop(
        provider, reg, session, settings=Settings(require_plan=True), max_iterations=20
    )
    return loop, session


def _write_call() -> LLMResult:
    return LLMResult(
        text="",
        tool_calls=[ToolCall(id="w", name="write_file", arguments={"path": "a.txt"})],
        usage=Usage(total_tokens=1),
    )


@pytest.mark.asyncio
async def test_plan_first_withholds_a_mutation_until_a_plan_exists() -> None:
    write = _FakeWrite()
    # write (withheld) -> plan -> write (now allowed) -> done
    provider = _Scripted(
        [
            _write_call(),
            _plan_call([{"title": "a"}, {"title": "b"}]),
            _judge_ok(),
            _write_call(),
            _done(),
        ]
    )
    loop, _ = _plan_first_loop(provider, write)
    result = await loop.arun_turn("edit something")
    assert result.stop_reason == "completed"
    assert write.runs == 1  # the write ran only AFTER a plan existed


@pytest.mark.asyncio
async def test_plan_first_fails_open_after_the_cap() -> None:
    write = _FakeWrite()
    # model never plans, just keeps trying to write; after the cap the write goes through
    provider = _Scripted([_write_call()] * 6)
    loop, _ = _plan_first_loop(provider, write)
    result = await loop.arun_turn("edit something")
    assert write.runs >= 1  # not deadlocked — fails open and the write eventually executes
    assert result.stop_reason in {"completed", "max_iterations", "doom_loop"}


@pytest.mark.asyncio
async def test_plan_first_is_off_by_default() -> None:
    write = _FakeWrite()
    reg = ToolRegistry()
    reg.register(write)
    reg.register(UpdatePlanTool())
    loop = AgentLoop(
        _Scripted([_write_call(), _done()]),
        reg,
        Session(cwd="/tmp", model="t/m"),
        max_iterations=20,
    )
    await loop.arun_turn("edit something")
    assert write.runs == 1  # no gate -> the write runs immediately, no plan required


# ── ADR-0231: a batch that plans before it changes anything is not withheld ───────


def _batch(*calls: ToolCall) -> LLMResult:
    return LLMResult(text="", tool_calls=list(calls), usage=Usage(total_tokens=1))


def _plan(tasks: list[Any], name: str = "update_plan", key: str = "tasks") -> ToolCall:
    return ToolCall(id="p1", name=name, arguments={key: tasks})


def _write() -> ToolCall:
    return ToolCall(id="w", name="write_file", arguments={"path": "a.txt"})


def _plan_first_refusals(session: Session) -> int:
    return sum(
        1
        for message in session.messages
        for block in message.blocks
        if str(getattr(block, "output", "") or "").startswith(
            "Not executed: this is multi-step work"
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_a_batch_that_plans_before_its_first_change_runs_whole(streaming: bool) -> None:
    """Field 2026-09-23: a 27B sent update_plan and its first command in one response, and
    the gate refused both, telling it to call update_plan. The batch runs in order, so the
    plan is on the board before the write runs."""
    write = _FakeWrite()
    provider = _Scripted(
        [_batch(_plan([{"title": "a"}, {"title": "b"}]), _write()), _judge_ok(), _done()]
    )
    loop, session = _plan_first_loop(provider, write)
    if streaming:
        async for _event in loop.astream_turn("edit something"):
            pass
    else:
        await loop.arun_turn("edit something")
    assert write.runs == 1
    assert _plan_first_refusals(session) == 0
    assert [t.title for t in session.task_network.leaves()] == ["a", "b"]


@pytest.mark.asyncio
async def test_the_todowrite_alias_plans_a_batch_too() -> None:
    write = _FakeWrite()
    reg = ToolRegistry()
    reg.register(write)
    reg.register(UpdatePlanTool(), aliases=["TodoWrite"])
    session = Session(cwd="/tmp", model="t/m")
    todos = [{"content": "a", "status": "pending"}, {"content": "b", "status": "pending"}]
    provider = _Scripted(
        [_batch(_plan(todos, "TodoWrite", "todos"), _write()), _judge_ok(), _done()]
    )
    loop = AgentLoop(
        provider, reg, session, settings=Settings(require_plan=True), max_iterations=20
    )
    await loop.arun_turn("edit something")
    assert write.runs == 1
    assert _plan_first_refusals(session) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "batch",
    [
        pytest.param([_write(), _plan([{"title": "a"}])], id="the change comes before the plan"),
        pytest.param([_plan([]), _write()], id="an empty plan clears the board"),
        pytest.param([_plan(["a", "b"]), _write()], id="steps that are not objects"),
    ],
)
async def test_a_batch_without_a_plan_ahead_of_its_change_is_still_withheld(
    batch: list[ToolCall],
) -> None:
    write = _FakeWrite()
    loop, session = _plan_first_loop(_Scripted([_batch(*batch), _done()]), write)
    await loop.arun_turn("edit something")
    assert write.runs == 0
    assert _plan_first_refusals(session) == len(batch)


# ── issue #32: bounded auto-clear of a stale / abandoned incomplete plan ───────


def test_stale_incomplete_plan_is_dropped_after_idle_turn_threshold() -> None:
    # Unit: an unfinished plan left byte-identical across turn-starts accrues idle turns and is
    # dropped once it stalls, so it cannot re-inject + re-nudge + degrade every turn forever.
    loop, session = _loop(_Scripted([_done()]))
    session.task_network = TaskNetwork(
        tasks=[Task(title="A", status="done"), Task(title="B", status="pending")]
    )
    session.task_network.normalize()

    loop._reset_stale_or_completed_plan()  # first sighting -> record signature, counter 0
    assert not session.task_network.is_empty()
    assert session.plan_idle_turns == 0
    for k in range(1, _MAX_PLAN_IDLE_TURNS):  # unchanged turn-starts accrue idle turns
        loop._reset_stale_or_completed_plan()
        assert not session.task_network.is_empty(), f"dropped too early at idle turn {k}"
        assert session.plan_idle_turns == k
    loop._reset_stale_or_completed_plan()  # crosses the threshold -> dropped
    assert session.task_network.is_empty()
    assert session.plan_idle_turns == 0 and session.plan_signature == ""


def test_active_plan_is_never_dropped_because_each_edit_resets_the_counter() -> None:
    # Unit: any change (advance or edit) resets the idle counter, so genuine multi-turn work is
    # never auto-cleared no matter how many turns pass.
    loop, session = _loop(_Scripted([_done()]))
    net = TaskNetwork(tasks=[Task(title="A", status="pending"), Task(title="B", status="pending")])
    session.task_network = net
    net.normalize()
    for _ in range(_MAX_PLAN_IDLE_TURNS + 5):
        # advance the plan a little before each turn-start so the signature keeps changing
        net.tasks[0].status = "in_progress" if net.tasks[0].status == "pending" else "pending"
        net.normalize()
        loop._reset_stale_or_completed_plan()
        assert not session.task_network.is_empty()
        assert session.plan_idle_turns == 0  # reset by the change every turn


def test_plan_gate_nudge_offers_to_clear_the_plan() -> None:
    # The completion nudge names the escape hatch (clear the plan) for an abandoned goal.
    loop, session = _loop(_Scripted([_done()]))
    session.task_network = TaskNetwork(
        tasks=[Task(title="A", status="pending"), Task(title="B", status="pending")]
    )
    session.task_network.normalize()
    nudge = loop._plan_gate_nudge()
    assert nudge is not None
    assert "clear the whole plan with update_plan" in nudge


@pytest.mark.asyncio
async def test_abandoned_plan_stops_haunting_across_real_turns() -> None:
    # Integration (buffered): a plan left incomplete and untouched is dropped within a bounded
    # number of real turns instead of re-injecting + nudging + degrading forever.
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "done"}, {"title": "B", "status": "pending"}]),
            _judge_ok(),
        ]
        + [_done()] * 80
    )
    loop, session = _loop(provider)
    await loop.arun_turn("lay out a plan")
    assert not session.task_network.is_empty()

    cleared = False
    for _ in range(_MAX_PLAN_IDLE_TURNS + 3):
        await loop.arun_turn("an unrelated message")
        if session.task_network.is_empty():
            cleared = True
            break
    assert cleared, "abandoned plan kept haunting across turns"
    # Once dropped, a later turn sees no plan re-injected.
    await loop.arun_turn("later still")
    assert not any("[plan]" in m.text for m in provider.seen[-1])


@pytest.mark.asyncio
async def test_abandoned_plan_auto_clear_holds_on_streaming_path() -> None:
    # Parity: the same staleness guard fires on astream_turn (the reset runs at turn start on
    # both the buffered and streaming paths).
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "done"}, {"title": "B", "status": "pending"}]),
            _judge_ok(),
        ]
        + [_done()] * 80
    )
    loop, session = _loop(provider)
    async for _ in loop.astream_turn("lay out a plan"):
        pass
    assert not session.task_network.is_empty()

    cleared = False
    for _ in range(_MAX_PLAN_IDLE_TURNS + 3):
        async for _ in loop.astream_turn("unrelated"):
            pass
        if session.task_network.is_empty():
            cleared = True
            break
    assert cleared, "abandoned plan kept haunting on the streaming path"


# ── judged decomposition (ADR-0050): score_plan wired at plan authoring ───────


def _judge(scores: dict[str, float], notes: str = "") -> LLMResult:
    import json as _json

    return LLMResult(
        text=_json.dumps({"scores": scores, "notes": notes}), usage=Usage(total_tokens=2)
    )


_JUDGE_WEAK = {"coverage": 0.4, "granularity": 0.9, "ordering": 0.8, "soundness": 0.6}
_JUDGE_STRONG = {"coverage": 0.9, "granularity": 0.9, "ordering": 0.9, "soundness": 0.9}


def _plan_result_outputs(session: Session) -> list[str]:
    from zakcode.messages import ToolResultBlock

    return [b.output for m in session.messages for b in m.blocks if isinstance(b, ToolResultBlock)]


@pytest.mark.asyncio
async def test_weak_plan_gets_the_judged_critique_inside_the_tool_result() -> None:
    provider = _Scripted(
        [
            _plan_call(
                [{"title": "A", "status": "in_progress", "note": "x"}, {"title": "B", "note": "y"}]
            ),
            _judge(_JUDGE_WEAK, "misses the deploy half"),
            _done(),
        ]
    )
    loop, session = _loop(provider)
    result = await loop.arun_turn("build and deploy the thing")
    assert result.stop_reason == "completed"
    outputs = _plan_result_outputs(session)
    critiqued = [o for o in outputs if "[plan critique]" in o]
    assert len(critiqued) == 1
    body = critiqued[0]
    assert "% against the goal" in body
    assert "coverage 40%" in body and "soundness 60%" in body  # the two weakest, named
    assert "misses the deploy half" in body


@pytest.mark.asyncio
async def test_weak_plan_critique_re_redacts_credential_shaped_judge_notes() -> None:
    # ADR-0116 (g-378-17417): the critique is APPENDED to the tool output after the
    # redaction pass ran, and ``notes`` is model-generated — a credential-shaped value in
    # the judge's notes must not reach the transcript. Without the re-redaction this fails.
    secret = "sk-live-" + "a" * 24
    provider = _Scripted(
        [
            _plan_call(
                [{"title": "A", "status": "in_progress", "note": "x"}, {"title": "B", "note": "y"}]
            ),
            _judge(_JUDGE_WEAK, f"the deploy half wants {secret} in it"),
            _done(),
        ]
    )
    loop, session = _loop(provider)
    result = await loop.arun_turn("build and deploy the thing")
    assert result.stop_reason == "completed"
    outputs = _plan_result_outputs(session)
    critiqued = [o for o in outputs if "[plan critique]" in o]
    assert len(critiqued) == 1
    assert secret not in critiqued[0]
    assert "[REDACTED]" in critiqued[0]


@pytest.mark.asyncio
async def test_strong_plan_judge_stays_silent() -> None:
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "done", "note": "x"}]),
            _judge(_JUDGE_STRONG),
            _done(),
            _review_ok(),
        ]
    )
    loop, session = _loop(provider)
    await loop.arun_turn("small thing")
    assert not any("[plan critique]" in o for o in _plan_result_outputs(session))
    assert provider.calls == 4  # plan, judge, done, plan review — the judge ran, silently


@pytest.mark.asyncio
async def test_the_judges_records_are_tagged_so_each_reply_pairs_with_its_own() -> None:
    # ADR-0243: the plan judge and the plan review have no reply of their own. Tagged, their
    # records stay out of `zakcode throughput`'s pairing; untagged, the plan reply was paired
    # with the done call's record and the done reply with the review's.
    from zakcode.cli.throughput import _paired

    plan = LLMResult(
        text="",
        tool_calls=[
            ToolCall(
                id="p1",
                name="update_plan",
                arguments={"tasks": [{"title": "A", "status": "done", "note": "x"}]},
            )
        ],
        usage=Usage(prompt_tokens=100, total_tokens=101),
    )
    done = LLMResult(text="all done", usage=Usage(prompt_tokens=200, total_tokens=201))
    provider = _Scripted([plan, _judge(_JUDGE_STRONG), done, _review_ok()])
    loop, session = _loop(provider)
    await loop.arun_turn("small thing")
    assert [u.side_call for u in session.usages] == ["", "plan_critique", "", "critic"]
    assert [u.prompt_tokens for _, u in _paired(session)] == [100, 200]


@pytest.mark.asyncio
async def test_the_judges_ride_the_sessions_affinity_key() -> None:
    # ADR-0257: sent keyless, a judge call was keyed by the pod on its fixed system prompt, so
    # every session's judge calls shared one engine and queued ahead of the conversation that
    # engine served. Each side call carries its own session's key, like the conversation's calls.
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "done", "note": "x"}]),
            _judge(_JUDGE_STRONG),
            _done(),
            _review_ok(),
        ]
    )
    loop, session = _loop(provider)
    await loop.arun_turn("small thing")
    assert [u.side_call for u in session.usages] == ["", "plan_critique", "", "critic"]
    assert provider.keys == [f"zakcode/{session.id}"] * 4


@pytest.mark.asyncio
async def test_the_judges_show_in_the_status_file_as_side_calls(tmp_path: Path) -> None:
    # ADR-0276: each judge call shows in the status file as a model_call naming its kind, then
    # the file goes back to what is still open. The plan critique runs inside the plan tool, so
    # it returns to that tool; the plan review runs between steps, so it returns to working.
    from unittest.mock import patch

    from zakcode.session.status_file import StatusFileWriter

    class _Snapshots(StatusFileWriter):
        def __init__(self) -> None:
            super().__init__()
            self.snaps: list[tuple[Any, Any, Any]] = []

        def _write(self) -> None:
            call = self._data.get("call") or {}
            tool = self._data.get("tool") or {}
            self.snaps.append((self._data.get("state"), call.get("kind"), tool.get("name")))
            super()._write()

    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "done", "note": "x"}]),
            _judge(_JUDGE_STRONG),
            _done(),
            _review_ok(),
        ]
    )
    loop, session = _loop(provider)
    writer = _Snapshots()
    writer.start(session_id=session.id, workspace=str(tmp_path), model="test/model", build="b")
    try:
        with patch("zakcode.agent.loop._status_writer", return_value=writer):
            await loop.arun_turn("small thing")
    finally:
        writer._stop_event.set()
    assert [u.side_call for u in session.usages] == ["", "plan_critique", "", "critic"]
    snaps = writer.snaps
    critique = snaps.index(("model_call", "plan_critique", "update_plan"))
    assert snaps[critique + 1] == ("tool", None, "update_plan")
    review = snaps.index(("model_call", "critic", None))
    assert snaps[review + 1] == ("working", None, None)


class _PlanSnapshots:
    """A status writer that keeps the ``plan`` object of every write (ADR-0277 tests)."""

    def __init__(self, tmp_path: Path, session_id: str) -> None:
        from zakcode.session.status_file import StatusFileWriter

        plans: list[dict[str, Any] | None] = []
        self.plans = plans

        class _Writer(StatusFileWriter):
            def _write(self) -> None:
                plan = self._data.get("plan")
                plans.append(dict(plan) if plan else None)
                super()._write()

        self.writer = _Writer()
        self.writer.start(
            session_id=session_id, workspace=str(tmp_path), model="test/model", build="b"
        )

    def changes(self) -> list[dict[str, Any] | None]:
        """The plan objects in the order the file took them, repeats dropped."""
        out: list[dict[str, Any] | None] = []
        for plan in self.plans:
            if not out or out[-1] != plan:
                out.append(plan)
        return out


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streamed"])
async def test_where_the_plan_stands_shows_in_the_status_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    # ADR-0277: once the plan tool moves a step, the status file names the step to work on and
    # when the plan last moved, on both ways into a turn (`zakcode cli` streams). The plan
    # stamps its events a minute apart here, so each move is told from the one before. A step's
    # title never reaches the file, only its id.
    import itertools
    from datetime import UTC, datetime, timedelta
    from unittest.mock import patch

    clock = itertools.count()
    start = datetime(2026, 10, 3, 4, 0, tzinfo=UTC)
    monkeypatch.setattr(
        "zakcode.tasks._now", lambda: (start + timedelta(minutes=next(clock))).isoformat()
    )
    secret = "TITLE_SECRET_q7Zr"
    provider = _Scripted(
        [
            _plan_call(
                [
                    {"title": f"read {secret}", "status": "in_progress", "note": "x"},
                    {"title": "fix it", "note": "y"},
                ]
            ),
            _judge(_JUDGE_STRONG),
            _plan_call(
                [
                    {"title": f"read {secret}", "status": "done", "note": "x"},
                    {"title": "fix it", "status": "in_progress", "note": "y"},
                ]
            ),
            _plan_call(
                [
                    {"title": f"read {secret}", "status": "done", "note": "x"},
                    {"title": "fix it", "status": "done", "note": "y"},
                ]
            ),
            _done(),
            _review_ok(),
        ]
    )
    loop, session = _loop(provider)
    status = _PlanSnapshots(tmp_path, session.id)
    try:
        with patch("zakcode.agent.loop._status_writer", return_value=status.writer):
            if streamed:
                async for _event in loop.astream_turn("small thing"):
                    pass
            else:
                await loop.arun_turn("small thing")
        path = status.writer._path
        assert path is not None
        raw = path.read_text(encoding="utf-8")
    finally:
        status.writer._stop_event.set()

    changes = status.changes()
    assert changes[0] is None  # the turn started with no plan
    assert [p["active"] if p else None for p in changes] == [None, "1", "2", None]
    stamps = [p["moved_at"] for p in changes[1:] if p]
    assert all(s.endswith("Z") for s in stamps)
    assert stamps == sorted(stamps) and len(set(stamps)) == 3  # each move is later
    last = datetime.fromisoformat(session.task_network.moved_at())
    assert stamps[-1] == last.strftime("%Y-%m-%dT%H:%M:%SZ")
    assert secret not in raw


@pytest.mark.asyncio
async def test_a_turn_with_no_plan_leaves_the_status_files_plan_empty(tmp_path: Path) -> None:
    from unittest.mock import patch

    loop, session = _loop(_Scripted([_done()]))
    status = _PlanSnapshots(tmp_path, session.id)
    try:
        with patch("zakcode.agent.loop._status_writer", return_value=status.writer):
            await loop.arun_turn("small thing")
    finally:
        status.writer._stop_event.set()
    assert status.plans  # the turn wrote the file
    assert status.changes() == [None]


@pytest.mark.asyncio
async def test_judge_runs_once_per_turn_even_across_structural_edits() -> None:
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "in_progress", "note": "x"}]),
            _judge(_JUDGE_WEAK),
            # Second structural edit (adds B) that also finishes the plan, so the
            # completion gate stays out of the call count.
            _plan_call(
                [
                    {"title": "A", "status": "done", "note": "x"},
                    {"title": "B", "status": "done", "note": "y"},
                ]
            ),
            _done(),
            _review_ok(),
        ]
    )
    loop, session = _loop(provider)
    await loop.arun_turn("two structural edits")
    critiqued = [o for o in _plan_result_outputs(session) if "[plan critique]" in o]
    assert len(critiqued) == 1  # second structural edit did NOT re-judge
    assert provider.calls == 5  # plan, judge, plan, done, plan review — no second judge call


@pytest.mark.asyncio
async def test_status_tick_never_triggers_the_judge() -> None:
    step = {"title": "A", "note": "x"}
    provider = _Scripted(
        [
            _plan_call([dict(step, status="in_progress")]),
            _judge(_JUDGE_STRONG),
            _plan_call([dict(step, status="done")]),  # same shape, new status
            _done(),
            _review_ok(),
        ]
    )
    loop, session = _loop(provider)
    await loop.arun_turn("tick")
    assert provider.calls == 5  # plan, judge (first authoring), plan tick, done, plan review
    assert not any("[plan critique]" in o for o in _plan_result_outputs(session))


@pytest.mark.asyncio
async def test_judge_failure_is_fail_open() -> None:
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "in_progress"}]),
            _done("not json at all"),  # the judge cannot parse this -> empty scores -> silent
            _done(),
        ]
    )
    loop, session = _loop(provider)
    result = await loop.arun_turn("thing")
    assert result.stop_reason == "completed"
    assert not any("[plan critique]" in o for o in _plan_result_outputs(session))


@pytest.mark.asyncio
async def test_composed_skill_turn_is_never_judged() -> None:
    # ADR-0059: a /skill turn's "goal" is the skill body, and the plan is a phase checklist
    # that tracks it — a six-step /start plan scored 12% coverage against ~65 KB of
    # ceremony. No judge call at all: the scripted provider sees plan, then done.
    provider = _Scripted(
        [_plan_call([{"title": "Phase 1", "status": "done", "note": "x"}]), _done()]
    )
    loop, session = _loop(provider)
    frame = (
        "<command-message>start is running</command-message>\n"
        "<command-name>/start</command-name>\n<command-args>coach</command-args>\n\n"
    )
    body = "Phase 1: initialise the session.\nPhase 2: run the loop.\n" * 40
    result = await loop.arun_turn(frame + body)
    assert result.stop_reason == "completed"
    assert provider.calls == 2  # plan, done — the judge never ran
    assert not any("[plan critique]" in o for o in _plan_result_outputs(session))


# ── ADR-0115: the plan gate's budget is charged by progress, and silence mid-plan is a give-up ──


def _closing_script(n: int) -> list[LLMResult]:
    """A model that stops to narrate after EVERY step of an ``n``-step plan, and closes the
    next step each time it is nudged: plan, judge, then (done, plan-with-one-more-closed) x n,
    then the final answer. Under the old flat cap of two nudges this ended "done — struggled"
    with ``n - 2`` steps open (the field incident, 2026-09-08)."""
    titles = [f"S{i}" for i in range(n)]

    def plan(closed: int) -> LLMResult:
        tasks = []
        for i, title in enumerate(titles):
            status = "done" if i < closed else ("in_progress" if i == closed else "pending")
            tasks.append({"title": title, "status": status, "note": "ok"})
        return _plan_call(tasks)

    script = [plan(0), _judge_ok()]
    for closed in range(1, n + 1):
        script += [_done("on it"), plan(closed)]
    script.append(_done("all six done: here is the answer"))
    script.append(_review_ok())  # the fresh-eyes review of the finished plan (ADR-0117)
    return script


@pytest.mark.asyncio
async def test_a_plan_that_keeps_closing_steps_is_nudged_to_the_end_never_finished_early() -> None:
    provider = _Scripted(_closing_script(6))
    loop, session = _loop(provider)
    result = await loop.arun_turn("six steps")
    assert result.stop_reason == "completed"
    assert result.degraded is False  # six nudges, every one earned a closed step
    assert result.open_steps == 0
    assert session.task_network.is_complete()
    assert provider.calls == 2 + 2 * 6 + 1 + 1


@pytest.mark.asyncio
async def test_progress_charged_budget_holds_on_the_streaming_path() -> None:
    provider = _Scripted(_closing_script(5))
    loop, session = _loop(provider)
    events = [ev async for ev in loop.astream_turn("five steps")]
    done = events[-1]
    assert done.event == "done"
    assert done.stop_reason == "completed" and done.degraded is False
    assert done.open_steps == 0
    assert session.task_network.is_complete()
    assert provider.calls == 2 + 2 * 5 + 1 + 1


@pytest.mark.asyncio
async def test_churning_the_plan_without_closing_a_step_spends_the_budget() -> None:
    """Moving the focus, retitling, re-sending — a changed plan is not progress unless the count
    of open steps FELL. Two consecutive nudges without a close end the turn (degraded)."""
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "in_progress"}, {"title": "B"}]),
            _judge_ok(),
            _done("thinking"),
            _plan_call([{"title": "A"}, {"title": "B", "status": "in_progress"}]),
            _done("still thinking"),
            _plan_call([{"title": "A", "status": "in_progress"}, {"title": "B"}]),
            _done("done, I suppose"),
        ]
    )
    loop, _ = _loop(provider)
    result = await loop.arun_turn("two steps")
    assert result.stop_reason == "completed"
    assert result.degraded is True
    assert result.open_steps == 2
    assert provider.calls == 7


@pytest.mark.asyncio
async def test_empty_completion_mid_plan_ends_gave_up_not_done() -> None:
    """The turn saw text earlier, so the empty-completion gate used to stay quiet and the plan
    gate (its budget spent) let the turn finish "done — struggled" mid-plan. Silence with open
    steps is a give-up: retried, then ended honestly as ``gave_up``."""
    provider = _Scripted(
        [
            _plan_call([{"title": "A", "status": "done"}, {"title": "B", "status": "pending"}]),
            _judge_ok(),
            _done("working on B now"),
            _done(""),
        ]
    )
    loop, _ = _loop(provider)
    result = await loop.arun_turn("two steps")
    assert result.stop_reason == "gave_up"
    assert result.degraded is True
    assert result.open_steps == 1


@pytest.mark.asyncio
async def test_a_withheld_batch_still_runs_its_wakeup_call() -> None:
    """ADR-0247: the plan-first gate refuses the write, and the ScheduleWakeup beside it runs.

    Measured 2026-09-24: a stale loop sentinel fired into a session whose stop
    had just completed, the model batched its cancel with one Bash call, and the whole batch
    came back "Not executed" — the cancel included. The wake-up slot is session state, not
    the workspace, and a cancel that waits a round trip is a net that fires meanwhile."""
    write = _FakeWrite()
    reg = ToolRegistry()
    reg.register(write)
    reg.register(UpdatePlanTool())
    reg.register(ScheduleWakeupTool())
    session = Session(cwd="/tmp", model="t/m")
    provider = _Scripted(
        [
            # Arm alone first: a batch with no mutation is never gated.
            LLMResult(
                text="",
                tool_calls=[
                    ToolCall(
                        id="a",
                        name="ScheduleWakeup",
                        arguments={"prompt": "check the build later", "delaySeconds": 60},
                    )
                ],
                usage=Usage(total_tokens=1),
            ),
            # A write and the cancel in ONE batch: the write is withheld, the cancel runs.
            LLMResult(
                text="",
                tool_calls=[
                    ToolCall(id="w0", name="write_file", arguments={"path": "a.txt"}),
                    ToolCall(id="c", name="ScheduleWakeup", arguments={"stop": True}),
                ],
                usage=Usage(total_tokens=1),
            ),
            _plan_call([{"title": "a"}, {"title": "b"}]),
            _judge_ok(),
            _write_call(),
            _done(),
        ]
    )
    loop = AgentLoop(
        provider, reg, session, settings=Settings(require_plan=True), max_iterations=20
    )
    result = await loop.arun_turn("edit something")
    assert result.stop_reason == "completed"
    assert write.runs == 1  # the write ran only AFTER a plan existed
    assert loop.wakeup_slot.pending() is None  # the cancel inside the withheld batch RAN
    results = {
        b.tool_use_id: b
        for m in session.messages
        for b in m.blocks
        if isinstance(b, ToolResultBlock)
    }
    assert results["w0"].is_error and (results["w0"].data or {}).get("plan_first")
    assert not results["c"].is_error and "cancelled" in str(results["c"].output).lower()
