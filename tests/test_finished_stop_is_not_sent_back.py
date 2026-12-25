"""ADR-0464: a reply that ends an operator's finished stop is not sent back to work.

An operator's stop saves, then stands the session's loop down: ``ScheduleWakeup`` with
``stop: true``. The reply after it was judged like any other finish. The stop's page seeds plan
steps the model seldom ticks off, and its farewell says what is left for next time, so the plan gate
and the deferral rail sent the model back to work on a run that was over. These tests pin when a
finish is the end of a stop, and every case where it is not, on both turn paths.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.test_plan_review_operator_command import (
    _body,
    _call,
    _compose,
    _done,
    _run,
    _SayWhileRunning,
    _Scripted,
)
from zakcode.agent.loop import AgentLoop
from zakcode.config import load_settings
from zakcode.hooks import HookManager, TurnEndPayload, TurnEndResult
from zakcode.providers.base import LLMResult
from zakcode.session.say_inbox import nudge_path, say_path
from zakcode.session.store import Session
from zakcode.tools.base import Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec
from zakcode.tools.builtins.schedule_wakeup import ScheduleWakeupTool
from zakcode.tools.builtins.update_plan import UpdatePlanTool

#: Trips the deferral rail, and leaves the stop page's seeded steps open for the plan gate.
FAREWELL = _done("Saved. The remaining work is left for a future session.")
STAND_DOWN = _call("ScheduleWakeup", {"stop": True})
ARM = _call("ScheduleWakeup", {"prompt": "go on", "delaySeconds": 600})
SAY_STOP = _call("say_stop")

both_paths = pytest.mark.parametrize("streaming", [False, True])


class _Refused(Tool):
    """A cancel the host's own gate refuses, as while its loop still runs."""

    spec = ToolSpec(name="ScheduleWakeup", description="Refuses.")

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.error("the loop still runs")


class _Work(Tool):
    spec = ToolSpec(name="work", description="One step.")

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(output="did it")


def _loop(
    tmp_path: Path,
    script: list[LLMResult],
    *,
    wakeup: Callable[[], Tool] = ScheduleWakeupTool,
    hooks: HookManager | None = None,
) -> tuple[AgentLoop, _Scripted]:
    registry = ToolRegistry()
    registry.register(UpdatePlanTool())
    registry.register(wakeup())
    registry.register(_Work())
    for name, slot, text in (
        ("say_stop", say_path(tmp_path), "/stop"),
        ("say_more", say_path(tmp_path), "one more thing, please"),
        ("suggest", nudge_path(tmp_path), "look at the roses"),
    ):
        tool = _SayWhileRunning(slot, text)
        tool.spec = ToolSpec(name=name, description="Someone writes to the workspace.")
        registry.register(tool)
    provider = _Scripted(script)
    loop = AgentLoop(
        provider,
        registry,
        Session(cwd=str(tmp_path), model="test/model"),
        settings=load_settings(workspace_root=tmp_path),
        max_iterations=12,
        consume_say_inbox=True,
        compose_skill=_compose,
        hook_manager=hooks,
        turn_end_vetoable=hooks is not None,
    )
    loop._user_only_skills = lambda: {"stop"}  # type: ignore[method-assign]
    return loop, provider


@both_paths
@pytest.mark.parametrize("last", [FAREWELL, _done("")], ids=["farewell", "empty"])
async def test_the_reply_after_a_finished_stop_ends_the_turn(
    tmp_path: Path, streaming: bool, last: LLMResult
) -> None:
    loop, provider = _loop(tmp_path, [SAY_STOP, STAND_DOWN, last])
    assert await _run(loop, streaming, "keep working on the queue") == "completed"
    assert loop.session.task_network.actionable_remaining(), "the premise: steps are open"
    assert provider.calls == 3, "the finished stop was sent back to work"


@both_paths
async def test_a_turn_the_stop_itself_opened_ends_too(tmp_path: Path, streaming: bool) -> None:
    loop, provider = _loop(tmp_path, [STAND_DOWN, FAREWELL])
    assert await _run(loop, streaming, _body("stop")) == "completed"
    assert provider.calls == 2


@both_paths
async def test_a_stop_that_is_not_done_is_still_asked_for_its_steps(
    tmp_path: Path, streaming: bool
) -> None:
    """The gates bring back a model that ends its turn in the middle of the save."""
    loop, provider = _loop(tmp_path, [SAY_STOP, FAREWELL, STAND_DOWN, FAREWELL])
    assert await _run(loop, streaming, "keep working on the queue") == "completed"
    assert provider.calls == 4


@both_paths
@pytest.mark.parametrize(
    ("script", "wakeup"),
    [
        ([SAY_STOP, STAND_DOWN], _Refused),
        ([SAY_STOP, STAND_DOWN, ARM, _call("work")], ScheduleWakeupTool),
        ([SAY_STOP, STAND_DOWN, _call("say_more")], ScheduleWakeupTool),
        ([SAY_STOP, STAND_DOWN, _call("suggest")], ScheduleWakeupTool),
        ([STAND_DOWN], ScheduleWakeupTool),
    ],
    ids=["refused", "armed again", "a person spoke", "a suggestion came", "no stop command"],
)
async def test_every_other_finish_is_judged_as_before(
    tmp_path: Path, streaming: bool, script: list[LLMResult], wakeup: Callable[[], Tool]
) -> None:
    loop, provider = _loop(tmp_path, [*script, FAREWELL], wakeup=wakeup)
    await _run(loop, streaming, "keep working on the queue")
    assert provider.calls > len(script) + 1, "a finish that owed work was let through"


@both_paths
async def test_the_next_turn_is_judged_again(tmp_path: Path, streaming: bool) -> None:
    loop, _ = _loop(tmp_path, [SAY_STOP, STAND_DOWN, FAREWELL])
    await _run(loop, streaming, "keep working on the queue")
    loop.provider = again = _Scripted([_call("work"), FAREWELL])  # type: ignore[assignment]
    await _run(loop, streaming, "one more thing")
    assert again.calls > 2


@both_paths
async def test_the_turn_end_hook_still_decides(tmp_path: Path, streaming: bool) -> None:
    """A host whose loop still runs keeps its say: its hook sends the finish back once."""
    hooks = HookManager()
    asked: list[str] = []

    def on_end(payload: TurnEndPayload) -> TurnEndResult | None:
        asked.append(payload.stop_reason)
        if len(asked) > 1:
            return None
        return TurnEndResult(vetoed=True, continuation_prompt="go on")

    hooks.register_turn_end(on_end)
    loop, provider = _loop(tmp_path, [SAY_STOP, STAND_DOWN, FAREWELL], hooks=hooks)
    assert await _run(loop, streaming, "keep working on the queue") == "completed"
    assert asked == ["completed", "completed"]
    assert provider.calls == 4
