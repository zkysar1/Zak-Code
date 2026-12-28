"""One wait on a background command may last an hour (ADR-0482).

A program that waits for events runs in the background, and the model waits for it with
``TaskOutput``. Ten minutes was the longest such wait, and each one that ends is a model call over
the whole conversation. The longer wait must change nothing else: the default, the harness's own
wait for a project check, how fast a stop ends a wait, and that waits in a row are no stall. That
a message ends the longest wait too is pinned in ``tests/test_wait_ends_on_message.py``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

from tests.test_a_stop_ends_the_turn import _app, _running  # noqa: E402
from tests.test_bash_timeout_background import _until  # noqa: E402
from tests.test_loop_say import _DONE, _loop, _Recording  # noqa: E402
from tests.test_server_complete import _answer, _Answers  # noqa: E402
from tests.test_stuck_decompose import _c, _drain, _rails, _ScriptByCallProvider  # noqa: E402
from tests.test_stuck_poll import _shell_loop  # noqa: E402
from tests.test_wait_on_running_task import _table  # noqa: E402
from zakcode import Agent  # noqa: E402
from zakcode.background import BackgroundTask, BackgroundTasks  # noqa: E402
from zakcode.config import Settings  # noqa: E402
from zakcode.events import AgentDone  # noqa: E402
from zakcode.messages import ToolResultBlock  # noqa: E402
from zakcode.providers.base import LLMResult, ToolCall  # noqa: E402
from zakcode.session.say_inbox import say_path, write_say  # noqa: E402
from zakcode.session.store import Session, SessionStore  # noqa: E402
from zakcode.tools.base import ToolContext  # noqa: E402
from zakcode.tools.builtins.task_output import TaskOutputTool  # noqa: E402

HOUR_MS = 3_600_000


async def test_a_wait_lasts_as_long_as_it_asks_up_to_an_hour(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    says = TaskOutputTool.spec.parameters["properties"]["timeout"]["description"]
    assert "in milliseconds (default 30000, max 3600000)" in says
    tasks = _table(tmp_path, [1_000_000.0])
    task = await tasks.start("true", cwd=str(tmp_path))
    waited: list[float] = []

    async def wait(_task: BackgroundTask, seconds: float, **_: Any) -> tuple[str, int | None]:
        waited.append(seconds)
        return "running", None

    monkeypatch.setattr(tasks, "wait", wait)
    ctx = ToolContext(workspace_root=tmp_path, background_tasks=tasks)
    for asked in ({}, {"timeout": 600_000}, {"timeout": HOUR_MS}, {"timeout": HOUR_MS + 1}):
        assert not (await TaskOutputTool().execute({"task_id": task.id, **asked}, ctx)).is_error
    assert waited == [30, 600, 3600, 3600]


def test_the_harness_itself_still_waits_ten_minutes_for_a_check(tmp_path: Path) -> None:
    loop, _ = _loop(_Recording([_DONE]), tmp_path, tools=[TaskOutputTool()])
    call = loop._harness_wait_call("bg-1", "c1")
    assert call is not None and call.arguments == {"task_id": "bg-1", "timeout": 600_000}


@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
def test_hourly_waits_in_a_row_are_not_taken_for_a_stall(tmp_path: Path, streamed: bool) -> None:
    """The real tool and the real guards, for a command that ends in its sixth hour. The clock
    moves on by what each wait asked for."""
    now, waited, started = [1_000_000.0], [], []

    def script(n: int) -> LLMResult:
        if n > 6:
            return LLMResult(text="The program has news.")
        return LLMResult(
            tool_calls=[_c(f"c{n}", "TaskOutput", task_id=started[0].id, timeout=HOUR_MS)]
        )

    loop = _shell_loop(_ScriptByCallProvider(script), tmp_path, also=TaskOutputTool())
    tasks = _table(tmp_path, now)
    loop.background_tasks = tasks

    async def wait(_task: BackgroundTask, seconds: float, **_: Any) -> tuple[str, int | None]:
        now[0] += seconds
        waited.append(seconds)
        return ("completed", 0) if len(waited) == 6 else ("running", None)

    tasks.wait = wait  # type: ignore[method-assign]
    started.append(asyncio.run(tasks.start("true", cwd=str(tmp_path))))
    if streamed:
        events = _drain(loop, "wait for the program")
        stop_reason = next(e for e in events if isinstance(e, AgentDone)).stop_reason
    else:
        stop_reason = asyncio.run(loop.arun_turn("wait for the program")).stop_reason

    answers = [
        block.output or ""
        for message in loop.session.messages
        for block in message.blocks
        if isinstance(block, ToolResultBlock)
    ]
    assert waited == [3600] * 6  # not one was refused
    assert ["status: running" in answer for answer in answers] == [True] * 5 + [False]
    assert [rail for rail in _rails(loop) if rail.startswith("[harness]")] == []
    assert stop_reason == "completed"


@pytest.mark.parametrize(
    ("stop", "cut_short"), [("/interrupt", ["interrupted"]), ("/run/stop", [])]
)
async def test_a_stop_ends_an_hours_wait_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str, cut_short: list[str]
) -> None:
    """The real agent waits on a real command. ``/interrupt`` ends the turn in the middle of the
    wait. ``/run/stop`` sends the run's ending line, a message, so the wait ends, the turn goes on
    to its own end and the run is over, long before the window for the ending closes."""
    real_wait, waited = BackgroundTasks.wait, []

    async def wait(self: BackgroundTasks, task: BackgroundTask, seconds: float, **how: Any) -> Any:
        waited.append((self, task, seconds))
        return await real_wait(self, task, seconds, **how)

    monkeypatch.setattr(BackgroundTasks, "wait", wait)
    settings = Settings(
        default_model="scripted/test",
        context_window=100_000,
        workspace_root=tmp_path,
        permission_mode="allow",
    )
    store = SessionStore(base_dir=tmp_path / "sessions")
    sessions: list[Session] = []

    class _Waits(_Answers):
        async def acomplete(self, messages: Any, **kw: Any) -> LLMResult:
            answer = await super().acomplete(messages, **kw)
            for call in answer.tool_calls:
                if call.name == "TaskOutput":
                    call.arguments["task_id"] = sessions[0].background_tasks[0].id
            return answer

    def agent_for(session: Session, prompter: Any) -> Agent:
        sessions.append(session)
        run = {"command": "sleep 60", "run_in_background": True}
        calls = [
            ToolCall(id="c1", name="Bash", arguments=run),
            ToolCall(id="c2", name="TaskOutput", arguments={"timeout": HOUR_MS}),
        ]
        answers = [_answer("", 1, tool_calls=[call]) for call in calls]
        return Agent(
            settings=settings,
            provider=_Waits("scripted/test", *answers, _answer("bye", 1)),
            session=session,
            session_store=store,
            prompter=prompter,
        )

    app, _ = _app(tmp_path, agent_for, window=60.0)
    assert write_say(say_path(tmp_path), "work")
    async with _running(app) as (client, run):
        await _until(lambda: bool(waited), 30.0, "the wait")
        tasks, task, seconds = waited[0]
        assert seconds == 3600 and not sessions[0].turn_ends and not run.done()
        await client.post(stop)
        await _until(lambda: bool(sessions[0].turn_ends) or run.done(), 5.0, "the end")
        assert tasks.status(task)[0] == "running"  # the wait ended, not the command
        await tasks.stop(task.id)

    assert [end.stop_reason for end in sessions[0].turn_ends] == cut_short
