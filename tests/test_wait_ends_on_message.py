"""A message waiting for the loop ends a TaskOutput wait (ADR-0433).

A served mind's run is one turn, and a message written to the say inbox reaches it at an
iteration boundary (ADR-0051), which a tool call still in flight holds off. TaskOutput waits up
to MAX_BLOCK_MS for a background command that is still running, so an ending line queued during
such a wait was read only when the wait ran out, up to ten minutes later (one hour is the most
since ADR-0482), and a graceful stop
that needs most of a short window lost the window to the wait. The wait now asks the loop on
every poll whether a message is waiting (the question the boundary asks, so a message the loop
leaves in the slot never ends one) and returns the moment one is.

Hermetic: scripted providers (no network) and real background commands in a tmp workspace.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.test_loop_say import _DONE, _loop, _Recording
from zakcode.agent.loop import AgentLoop
from zakcode.background import MAX_BLOCK_MS, BackgroundTasks
from zakcode.providers.base import LLMResult, ToolCall
from zakcode.session.say_inbox import say_path, say_pending, served_path, write_say
from zakcode.session.store import Session
from zakcode.tools.base import WAITED_ON_RUNNING, Tool, ToolContext, ToolResult, ToolSpec
from zakcode.tools.builtins.task_output import TaskOutputTool

#: The line a run's ending queues into the say inbox.
ENDING = "The run is ending now: run your graceful stop."
#: The ceiling for taking the ending. The wait it interrupts runs an hour and one poll is
#: 0.2 s, so this sits far under the first and far over the second: a slow runner cannot flap it.
TAKEN_WITHIN_S = 10.0


def _table(tmp_path: Path) -> BackgroundTasks:
    return BackgroundTasks(Session(cwd=str(tmp_path), model="test"), tasks_dir=tmp_path / "tasks")


def _ctx(tmp_path: Path, tasks: BackgroundTasks, waiting: Callable[[], bool] | None) -> ToolContext:
    return ToolContext(workspace_root=tmp_path, background_tasks=tasks, message_waiting=waiting)


async def _long_wait(task_id: str, ctx: ToolContext) -> tuple[ToolResult, float]:
    """The longest wait of a model, bounded here so a wait that never ends fails fast."""
    args = {"task_id": task_id, "timeout": MAX_BLOCK_MS}
    began = time.monotonic()
    try:
        res = await asyncio.wait_for(TaskOutputTool().execute(args, ctx), timeout=TAKEN_WITHIN_S)
    except TimeoutError:
        pytest.fail(f"the wait ran on for {TAKEN_WITHIN_S:.0f} s with a message waiting")
    return res, time.monotonic() - began


# ── the tool: the wait ends on a message, and only on one ───────────────────────


async def test_a_wait_with_no_message_waiting_runs_its_whole_timeout(tmp_path: Path) -> None:
    tasks = _table(tmp_path)
    task = await tasks.start("sleep 30", cwd=str(tmp_path))
    try:
        ctx = _ctx(tmp_path, tasks, lambda: False)
        began = time.monotonic()
        res = await TaskOutputTool().execute({"task_id": task.id, "timeout": 1000}, ctx)
        waited = time.monotonic() - began
    finally:
        await tasks.stop(task.id)
    # The lower bound is the control: a wait that returned at once would pass every test below.
    assert waited >= 0.95
    assert res.data is not None and res.data["status"] == "running"
    assert "wait_cut_short" not in res.data
    assert "ended early" not in res.output


async def test_a_message_that_arrives_mid_wait_ends_it_within_a_poll(tmp_path: Path) -> None:
    tasks = _table(tmp_path)
    task = await tasks.start("sleep 60", cwd=str(tmp_path))
    state = {"waiting": False}
    asyncio.get_running_loop().call_later(0.4, state.update, {"waiting": True})
    try:
        ctx = _ctx(tmp_path, tasks, lambda: state["waiting"])
        res, waited = await _long_wait(task.id, ctx)
        arrived = state["waiting"]  # read before the next await, where a pending timer could run
        still = tasks.status(task)[0]
    finally:
        await tasks.stop(task.id)
    # Not before the message, and nowhere near the hour the call asked for. The first half
    # reads the flag, not the clock: asyncio runs a timer that falls due within one clock tick
    # (https://github.com/python/cpython/blob/3.11/Lib/asyncio/base_events.py), so on a coarse
    # clock such as Windows' a 0.4 s lower bound on the elapsed time can read 0.39.
    assert arrived
    assert waited < 3.0
    assert still == "running"  # the wait ended; the command it waited on did not
    assert res.data is not None and res.data["status"] == "running"
    assert res.data["wait_cut_short"] == "message"
    assert "the wait ended early: a message is waiting for you" in res.output
    # A whole wait on a running task is marked (ADR-0410); a wait a message cut short is not.
    assert WAITED_ON_RUNNING not in res.data


async def test_a_message_already_waiting_ends_the_wait_at_the_first_poll(tmp_path: Path) -> None:
    tasks = _table(tmp_path)
    task = await tasks.start("sleep 60", cwd=str(tmp_path))
    try:
        res, waited = await _long_wait(task.id, _ctx(tmp_path, tasks, lambda: True))
    finally:
        await tasks.stop(task.id)
    assert waited < 1.0
    assert res.data is not None and res.data["wait_cut_short"] == "message"


async def test_a_command_that_exited_reads_completed_whatever_is_waiting(tmp_path: Path) -> None:
    tasks = _table(tmp_path)
    task = await tasks.start("echo done", cwd=str(tmp_path))
    await tasks.wait(task, 10.0)  # until it has exited
    ctx = _ctx(tmp_path, tasks, lambda: True)
    res = await TaskOutputTool().execute({"task_id": task.id, "timeout": MAX_BLOCK_MS}, ctx)
    assert res.data is not None and res.data["status"] == "completed"
    assert "wait_cut_short" not in res.data
    assert "ended early" not in res.output


async def test_a_look_is_never_read_as_a_wait_a_message_cut_short(tmp_path: Path) -> None:
    tasks = _table(tmp_path)
    task = await tasks.start("sleep 30", cwd=str(tmp_path))
    try:
        ctx = _ctx(tmp_path, tasks, lambda: True)
        res = await TaskOutputTool().execute({"task_id": task.id, "block": False}, ctx)
    finally:
        await tasks.stop(task.id)
    assert res.data is not None and res.data["status"] == "running"
    assert "wait_cut_short" not in res.data
    assert "ended early" not in res.output


async def test_a_bare_context_waits_as_it_always_did(tmp_path: Path) -> None:
    tasks = _table(tmp_path)
    task = await tasks.start("sleep 30", cwd=str(tmp_path))
    try:
        ctx = ToolContext(workspace_root=tmp_path, background_tasks=tasks)
        began = time.monotonic()
        res = await TaskOutputTool().execute({"task_id": task.id, "timeout": 1000}, ctx)
        waited = time.monotonic() - began
    finally:
        await tasks.stop(task.id)
    assert waited >= 0.95
    assert res.data is not None and "wait_cut_short" not in res.data


# ── the loop: what counts as a message waiting is what the boundary would take ──


def test_a_say_in_the_slot_the_loop_consumes_is_waiting(tmp_path: Path) -> None:
    loop, _ = _loop(_Recording([_DONE]), tmp_path)
    assert loop._message_waiting() is False
    assert write_say(say_path(tmp_path), "check the logs")
    assert loop._message_waiting() is True


def test_a_loop_that_does_not_consume_the_inbox_never_has_a_message_waiting(
    tmp_path: Path,
) -> None:
    # A sub-agent: the say is meant for the main loop, and its wait must not end for it.
    loop, _ = _loop(_Recording([_DONE]), tmp_path, consume=False)
    assert write_say(say_path(tmp_path), "meant for the main loop")
    assert loop._message_waiting() is False


def test_a_say_another_process_serves_is_not_waiting_for_this_loop(tmp_path: Path) -> None:
    loop, _ = _loop(_Recording([_DONE]), tmp_path)
    assert write_say(say_path(tmp_path), "written for the served chat")
    marker = {"pid": os.getpid() + 100_000, "session": "served", "since": time.time()}
    served_path(tmp_path).write_text(json.dumps(marker) + "\n", encoding="utf-8")
    assert loop._message_waiting() is False
    assert say_pending(say_path(tmp_path))  # and the slot is left as it was


def test_a_line_typed_at_this_sessions_repl_is_waiting(tmp_path: Path) -> None:
    loop, _ = _loop(_Recording([_DONE]), tmp_path, consume=False)
    assert loop._message_waiting() is False
    loop.inject_user_line("a line typed while the turn runs")
    assert loop._message_waiting() is True


# ── the whole path: an ending queued inside the longest wait ────────────────────


class _GracefulStop(Tool):
    """Stands in for the graceful stop: its last file effect, the handoff, is the proof it ran."""

    spec = ToolSpec(name="graceful_stop", description="Write the handoff.")

    def __init__(self, handoff: Path) -> None:
        self._handoff = handoff

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self._handoff.write_text("handoff: written\n", encoding="utf-8")
        return ToolResult.ok(output="stopped")


def _call(call_id: str, name: str, **args: Any) -> LLMResult:
    return LLMResult(text="", tool_calls=[ToolCall(id=call_id, name=name, arguments=dict(args))])


async def _queue_ending_after(delay_s: float, inbox: Path) -> None:
    await asyncio.sleep(delay_s)
    assert write_say(inbox, ENDING)


async def _stream(loop: AgentLoop, text: str) -> None:
    async for _event in loop.astream_turn(text):
        pass


@pytest.mark.parametrize("streamed", [False, True], ids=["buffered turn", "streamed turn"])
async def test_an_ending_queued_inside_the_longest_wait_is_taken_and_the_stop_completes(
    tmp_path: Path, streamed: bool
) -> None:
    handoff = tmp_path / "handoff.yaml"
    script: list[LLMResult] = []
    provider = _Recording(script)
    loop, _session = _loop(provider, tmp_path, tools=[TaskOutputTool(), _GracefulStop(handoff)])
    # The run's work: a command that outlasts the turn, and the model's longest wait on it.
    task = await loop.background_tasks.start("sleep 600", cwd=str(tmp_path))
    script += [
        _call("w1", "TaskOutput", task_id=task.id, block=True, timeout=MAX_BLOCK_MS),
        _call("s1", "graceful_stop"),
        _DONE,
    ]
    queued = asyncio.create_task(_queue_ending_after(0.5, say_path(tmp_path)))
    began = time.monotonic()
    try:
        turn = _stream(loop, "start the run") if streamed else loop.arun_turn("start the run")
        try:
            await asyncio.wait_for(turn, timeout=TAKEN_WITHIN_S)
        except TimeoutError:
            pytest.fail(
                f"the turn was still inside its longest wait {TAKEN_WITHIN_S:.0f} s after "
                "the ending was queued"
            )
        elapsed = time.monotonic() - began
        status = loop.background_tasks.status(task)[0]
    finally:
        await queued
        await loop.background_tasks.stop(task.id)
    assert elapsed < TAKEN_WITHIN_S
    # The graceful stop ran to its last file effect, inside the window the wait would have used.
    assert handoff.read_text(encoding="utf-8") == "handoff: written\n"
    # The ending reached the model's NEXT call, the one that follows the wait, and was consumed.
    after_the_wait = [m.text for m in provider.seen[1] if m.role == "user"]
    assert any(ENDING in text for text in after_the_wait)
    assert not say_pending(say_path(tmp_path))
    # The wait ended; the command it waited on is the model's to keep or stop.
    assert status == "running"
