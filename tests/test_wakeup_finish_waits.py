"""ADR-0452: a finish right after a batch that armed a wake-up is a wait, not an early stop.

A worker loop that parks arms its re-poll wake-up and ends its turn. The plan gate read that
finish as quitting with open steps and nudged it, and each nudge sent the model on through
steps it was not meant to run while parked. Now the batch that leaves the wake-up armed lets
the one finish after it through, as a blocked step would, and says so on the trace.

Hermetic: scripted providers (no network), both turn paths where the gate has a twin.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from zakcode.agent.loop import AgentLoop
from zakcode.config import load_settings
from zakcode.events import AgentDone
from zakcode.hooks import TurnEndPayload, TurnEndResult
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.session.store import Session
from zakcode.tasks import Task
from zakcode.tools.base import Tool, ToolContext, ToolResult, ToolSpec
from zakcode.tools.builtins.default_registry import default_registry
from zakcode.usage import Usage


class _Scripted(Provider):
    """Returns a fixed sequence of completions (the last one repeats)."""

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


class _Echo(Tool):
    spec = ToolSpec(name="echo", description="Echo back the provided text.")

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(output=str(args.get("text", "")))


class _Hook:
    """A TURN_END hook scripted with one result per call (None lets the turn end)."""

    def __init__(self, results: list[TurnEndResult | None]) -> None:
        self._results = list(results)
        self.payloads: list[TurnEndPayload] = []

    def __call__(self, payload: TurnEndPayload) -> TurnEndResult | None:
        self.payloads.append(payload)
        return self._results.pop(0) if self._results else None


def _batch(*calls: ToolCall) -> LLMResult:
    return LLMResult(text="", tool_calls=list(calls), usage=Usage(total_tokens=1))


def _arm(call_id: str = "w1", prompt: str = "re-poll, then resume") -> ToolCall:
    return ToolCall(
        id=call_id, name="ScheduleWakeup", arguments={"prompt": prompt, "delaySeconds": 3600}
    )


def _cancel(call_id: str = "w2") -> ToolCall:
    return ToolCall(id=call_id, name="ScheduleWakeup", arguments={"stop": True})


def _echo(call_id: str = "e1") -> ToolCall:
    return ToolCall(id=call_id, name="echo", arguments={"text": "work"})


def _plan(tasks: list[dict]) -> ToolCall:
    return ToolCall(id="p1", name="update_plan", arguments={"tasks": tasks})


def _judge_ok() -> LLMResult:
    """The always-on decomposition judge's strong verdict (ADR-0050), silent."""
    scores = {"coverage": 0.9, "granularity": 0.9, "ordering": 0.9, "soundness": 0.9}
    return LLMResult(text=json.dumps({"scores": scores}), usage=Usage(total_tokens=2))


def _done(text: str = "Parked: waiting on the coordinator; the wake-up re-polls.") -> LLMResult:
    return LLMResult(text=text, tool_calls=[], usage=Usage(total_tokens=1))


def _registry():
    reg = default_registry()
    reg.register(_Echo())
    return reg


def _loop(provider: Provider, tmp_path: Path) -> AgentLoop:
    return AgentLoop(
        provider,
        _registry(),
        Session(cwd=str(tmp_path), model="test/model"),
        settings=load_settings(workspace_root=tmp_path),
        max_iterations=20,
        turn_end_vetoable=True,
    )


def _seed_steps(loop: AgentLoop) -> None:
    """Three harness steps, the first done: the shape a skill's seeded sections take."""
    steps = [Task(title="1. Poll"), Task(title="2. Select"), Task(title="3. Execute")]
    for step in steps:
        step.origin = "harness"
    loop.session.task_network.insert_before(None, steps, reason="/loop: 3 sections")
    steps[0].status = "done"


def _gates(loop: AgentLoop) -> list[str]:
    kinds = ("plan_gate", "plan_gate_wait", "plan_unresolved")
    events = loop._trace.of_kind("intervention")
    return [e.data["kind"] for e in events if e.data.get("kind") in kinds]


def _nudges(loop: AgentLoop) -> int:
    return sum(1 for m in loop.session.messages if "Your plan still has" in m.text)


async def _run(loop: AgentLoop, text: str, streaming: bool) -> tuple[str, bool, int]:
    """(stop_reason, degraded, open_steps) from either turn path."""
    if not streaming:
        result = await loop.arun_turn(text)
        return result.stop_reason, result.degraded, result.open_steps
    done = None
    async for event in loop.astream_turn(text):
        if isinstance(event, AgentDone):
            done = event
    assert done is not None
    return done.stop_reason, done.degraded, done.open_steps


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_a_finish_right_after_an_armed_wakeup_is_not_nudged(
    tmp_path: Path, streaming: bool
) -> None:
    """The park shape: a plan with open steps, a batch that arms the re-poll, then text."""
    provider = _Scripted(
        [
            _batch(
                _plan(
                    [
                        {"title": "Poll", "status": "done"},
                        {"title": "Select", "status": "pending"},
                        {"title": "Execute", "status": "pending"},
                    ]
                )
            ),
            _judge_ok(),
            _batch(_arm()),
            _done(),
        ]
    )
    loop = _loop(provider, tmp_path)
    stop, degraded, open_steps = await _run(loop, "run the loop", streaming)
    assert stop == "completed"
    assert degraded is False  # a wait, as a blocked step is, not a finish past the cap
    assert open_steps == 2  # the open steps stay in the plan for the turn the wake-up opens
    assert provider.calls == 4  # plan, judge, arm, finish: no nudge between
    assert _nudges(loop) == 0
    assert _gates(loop) == ["plan_gate_wait"]
    wait = next(
        e for e in loop._trace.of_kind("intervention") if e.data["kind"] == "plan_gate_wait"
    )
    assert wait.data["open_steps"] == 2
    assert loop.wakeup_slot.pending() is not None  # the wait has its wake-up


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_harness_steps_wait_on_an_armed_wakeup_too(tmp_path: Path, streaming: bool) -> None:
    provider = _Scripted([_batch(_arm()), _done()])
    loop = _loop(provider, tmp_path)
    _seed_steps(loop)
    stop, degraded, open_steps = await _run(loop, "run the loop", streaming)
    assert (stop, degraded, open_steps) == ("completed", False, 2)
    assert provider.calls == 2
    assert _gates(loop) == ["plan_gate_wait"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_a_wakeup_armed_beside_other_calls_counts(tmp_path: Path, streaming: bool) -> None:
    provider = _Scripted([_batch(_echo(), _arm()), _done()])
    loop = _loop(provider, tmp_path)
    _seed_steps(loop)
    await _run(loop, "run the loop", streaming)
    assert provider.calls == 2
    assert _gates(loop) == ["plan_gate_wait"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_a_cancelled_wakeup_is_no_wait(tmp_path: Path, streaming: bool) -> None:
    """Control: the batch before the finish cancelled the wake-up, so nothing waits."""
    provider = _Scripted([_batch(_arm()), _batch(_cancel()), _done()])
    loop = _loop(provider, tmp_path)
    _seed_steps(loop)
    stop, degraded, _ = await _run(loop, "run the loop", streaming)
    assert loop.wakeup_slot.pending() is None
    assert _gates(loop) == ["plan_gate", "plan_gate", "plan_unresolved"]
    assert (stop, degraded) == ("completed", True)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_work_after_the_arm_is_gated_again(tmp_path: Path, streaming: bool) -> None:
    """Control: only the batch right before the finish counts. A wake-up armed earlier in the
    turn is still held, but the model went on working after it, so its finish is gated."""
    provider = _Scripted([_batch(_arm()), _batch(_echo()), _done()])
    loop = _loop(provider, tmp_path)
    _seed_steps(loop)
    await _run(loop, "run the loop", streaming)
    assert loop.wakeup_slot.pending() is not None
    assert _gates(loop) == ["plan_gate", "plan_gate", "plan_unresolved"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_a_refused_arm_is_no_wait_even_with_a_wakeup_held(
    tmp_path: Path, streaming: bool
) -> None:
    """Control: an arm that errored ran nothing, whatever the slot already held."""
    bad = ToolCall(id="w3", name="ScheduleWakeup", arguments={"prompt": "", "delaySeconds": 60})
    provider = _Scripted([_batch(_arm()), _batch(_echo()), _batch(bad), _done()])
    loop = _loop(provider, tmp_path)
    _seed_steps(loop)
    await _run(loop, "run the loop", streaming)
    assert loop.wakeup_slot.pending() is not None  # held from the first batch
    assert _gates(loop) == ["plan_gate", "plan_gate", "plan_unresolved"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_the_wait_is_read_once_when_a_hook_sends_the_turn_on(
    tmp_path: Path, streaming: bool
) -> None:
    """A turn-end hook that refuses the wait sends the turn on, and the next finish, with no
    new arm, is gated as before: one arm lets one finish through."""
    provider = _Scripted([_batch(_arm()), _done()])
    loop = _loop(provider, tmp_path)
    _seed_steps(loop)
    hook = _Hook([TurnEndResult(vetoed=True, continuation_prompt="Not parked: go on."), None])
    loop.hook_manager.register_turn_end(hook)
    stop, degraded, _ = await _run(loop, "run the loop", streaming)
    assert _gates(loop) == ["plan_gate_wait", "plan_gate", "plan_gate", "plan_unresolved"]
    assert len(hook.payloads) == 2
    assert (stop, degraded) == ("completed", True)
