"""A delegation shows its sub-agents' model calls in the parent's status file (ADR-0444).

These run the real runner and a real child loop on a scripted provider, so the registration in
``SubAgentRunner.run`` and the loop's own status transitions are both on the path. The writer's
own counting is covered in ``test_status_file.py``.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from zakcode.agent.budget import IterationBudget
from zakcode.agent.subagent import GENERAL_PURPOSE, SubAgentRunner
from zakcode.config import Settings
from zakcode.messages import Message
from zakcode.providers.base import Capabilities, LLMResult, Provider
from zakcode.session.status_file import StatusFileWriter
from zakcode.tools.base import ToolRegistry
from zakcode.usage import Usage

PARENT = "parent-session"


class _WatchedProvider(Provider):
    """Answers once, and records what the parent's status file says while that call is out.

    With a ``gate``, the answer waits until every call that shares it is out, so the last to
    arrive reads the file with all of them in flight.
    """

    def __init__(self, writer: StatusFileWriter, gate: asyncio.Barrier | None = None) -> None:
        self.writer = writer
        self.gate = gate
        self.seen: list[dict[str, Any]] = []

    async def acomplete(
        self, messages: list, *, tools: list | None = None, system: str | None = None, **kw: Any
    ) -> LLMResult:
        assert self.writer._path is not None
        self.seen.append(json.loads(self.writer._path.read_text(encoding="utf-8")))
        if self.gate is not None:
            await self.gate.wait()
        return LLMResult(text="done", usage=Usage(total_tokens=1))

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)


def _parent_in_the_task_tool(tmp_path: Path) -> StatusFileWriter:
    """A writer for the top-level session, in a turn and inside the ``task`` tool, as it is
    whenever a delegation runs."""
    writer = StatusFileWriter()
    writer.start(session_id=PARENT, workspace=str(tmp_path), model="parent-model", build="b")
    writer.set_turn_start(PARENT)
    writer.set_tool_start(PARENT, "task")
    return writer


def _runner(tmp_path: Path, provider: Provider) -> SubAgentRunner:
    return SubAgentRunner(
        provider=provider,
        registry=ToolRegistry(),
        settings=Settings(
            default_model="scripted/test", context_window=8192, workspace_root=tmp_path
        ),
        budget=IterationBudget(10),
        workspace_root=tmp_path,
    )


def _read(writer: StatusFileWriter) -> dict[str, Any]:
    assert writer._path is not None
    return json.loads(writer._path.read_text(encoding="utf-8"))


async def test_a_sub_agents_model_call_shows_in_the_parents_file_while_it_is_out(
    tmp_path: Path,
) -> None:
    writer = _parent_in_the_task_tool(tmp_path)
    provider = _WatchedProvider(writer)
    try:
        with (
            patch("zakcode.agent.subagent._status_writer", return_value=writer),
            patch("zakcode.agent.loop._status_writer", return_value=writer),
        ):
            result = await _runner(tmp_path, provider).run(GENERAL_PURPOSE, "go")
        after = _read(writer)
    finally:
        writer._stop_event.set()
    assert result.summary == "done"
    (during,) = provider.seen
    assert during["delegation"]["running"] == 1
    assert during["delegation"]["model_calls"] == 1
    assert during["delegation"]["in_flight"] == 1
    assert during["delegation"]["last_call_started_at"] is not None
    assert during["delegation"]["last_call_ended_at"] is None
    # The file is still the parent's: in the task tool, with no model call of its own out.
    assert (during["state"], during["tool"]["name"], during["call"]) == ("tool", "task", None)
    # The call came back and the delegation ended: the field is empty again.
    assert after["delegation"] is None
    assert after["state"] == "tool"


async def test_the_sub_agents_of_one_batch_are_counted_together(tmp_path: Path) -> None:
    writer = _parent_in_the_task_tool(tmp_path)
    provider = _WatchedProvider(writer, gate=asyncio.Barrier(2))
    runner = _runner(tmp_path, provider)
    try:
        with (
            patch("zakcode.agent.subagent._status_writer", return_value=writer),
            patch("zakcode.agent.loop._status_writer", return_value=writer),
        ):
            await asyncio.gather(
                runner.run(GENERAL_PURPOSE, "first"), runner.run(GENERAL_PURPOSE, "second")
            )
        after = _read(writer)
    finally:
        writer._stop_event.set()
    # The second call to arrive read the file with both out. The first read it with its own call
    # out, and the other sub-agent registered or not, whichever the scheduler ran first.
    first, second = provider.seen
    assert first["delegation"]["in_flight"] >= 1
    assert second["delegation"]["running"] == 2
    assert second["delegation"]["in_flight"] == 2
    assert second["delegation"]["model_calls"] == 2
    assert after["delegation"] is None


async def test_a_cancelled_delegation_leaves_no_field_behind(tmp_path: Path) -> None:
    # A /stop or an interrupt cancels the delegation while a call is out. The loop ends that call
    # in a ``finally`` and the runner's block ends with the sub-agent, and the field must keep
    # neither: the file goes back to the parent's own state.
    writer = _parent_in_the_task_tool(tmp_path)
    provider = _WatchedProvider(writer, gate=asyncio.Barrier(2))  # one party: the call never ends
    runner = _runner(tmp_path, provider)
    try:
        with (
            patch("zakcode.agent.subagent._status_writer", return_value=writer),
            patch("zakcode.agent.loop._status_writer", return_value=writer),
        ):
            run = asyncio.create_task(runner.run(GENERAL_PURPOSE, "go"))
            for _ in range(1000):
                if provider.seen:
                    break
                await asyncio.sleep(0)
            out = _read(writer)["delegation"]
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
        after = _read(writer)
    finally:
        writer._stop_event.set()
    assert out is not None
    assert (out["running"], out["in_flight"]) == (1, 1)
    assert after["delegation"] is None
    # The child's unwinding ends the child's turn, never the parent's: the file still reads the
    # parent in its own turn, inside the task tool.
    assert (after["state"], after["tool"]["name"]) == ("tool", "task")
    assert after["turn"] is not None
