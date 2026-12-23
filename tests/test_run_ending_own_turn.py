"""A run's ending rests on the turn that took its line, whichever door that turn came by (ADR-0457).

``run_stop_message`` is queued like a message, and the run waits for it inside a window. ADR-0264
says when it is done: the turn that took the line ended ``completed``. The server kept the stop
reason of a turn on two of the roads one can end by, so an earlier turn's ``completed`` could stand
in for a turn that crashed or never ran, and a ``/chat`` turn that did the work was waited for until
the window closed.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from tests.test_run_stop_message import STOP_LINE, _post_stop, _until
from zakcode.agent.loop import TurnResult
from zakcode.config import PermissionTier, Settings
from zakcode.events import AgentDone, AgentEvent
from zakcode.messages import Message
from zakcode.permissions import PermissionRequest
from zakcode.server.app import create_app
from zakcode.session.say_inbox import read_say, say_path, say_pending, write_say
from zakcode.session.store import Session, SessionStore
from zakcode.usage import Usage

CHAT = pytest.mark.parametrize("door", ["/chat", "/chat/stream"])

#: A window that a run waiting for its close would not get through before ``PATIENCE``.
LONG = 60.0
PATIENCE = 10.0


class _Agent:
    """Every turn completes at once, but the one that gets the ending's line, which goes the way
    ``then`` says. A turn asked to "work" goes on until it finds a line in the inbox, as the loop
    reads one between two of its steps, and one asked to "ask" first asks for a permission.
    ``refuses`` are the commands it may not run, each once."""

    def __init__(
        self,
        session: Session,
        prompter: Any,
        workspace: Path,
        log: list[str],
        then: str,
        refuses: list[str],
    ) -> None:
        self.session = session
        self._prompter = prompter
        self._inbox = say_path(workspace)
        self._log = log
        self._then = then
        self._refuses = refuses

    async def compose_skill_turn(self, name: str, args: str = "", **_: Any) -> Any:
        line = f"/{name} {args}".strip()
        if line not in self._refuses:
            return SimpleNamespace(invoked=False)
        self._refuses.remove(line)
        self._log.append(f"refused {line}")
        return SimpleNamespace(
            invoked=True, name=name, error=None, denied_reason="not yours to run", turn_text=None
        )

    async def _turn(self, text: str) -> None:
        self.session.add_message(Message.user(text))
        self._log.append(text)
        if text == "work":
            while (line := read_say(self._inbox)) is None:
                await asyncio.sleep(0.02)
            self._log.append(text := line)
        if text == "ask":
            asked = PermissionRequest(tool_name="bash", tier=PermissionTier.WORKSPACE_WRITE)
            self._log.append(await self._prompter.confirm(asked))
        if text == STOP_LINE and self._then == "crash":
            raise RuntimeError("the turn broke")
        if text == STOP_LINE and self._then == "wait":
            await asyncio.Event().wait()
        self.session.add_message(Message.assistant_text("ok"))

    async def arun_turn(self, user_text: str, **_: Any) -> TurnResult:
        await self._turn(user_text)
        return TurnResult(stop_reason="completed", iterations=1)

    async def astream_turn(self, user_text: str, **_: Any) -> AsyncIterator[AgentEvent]:
        await self._turn(user_text)
        yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())


@pytest.fixture(autouse=True)
def _quick_beats(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", 0.05)
    caplog.set_level(logging.INFO, logger="zakcode.server")


def _ending(caplog: pytest.LogCaptureFixture) -> list[str]:
    """What the log says of the ending, each line up to its number."""
    lines = [record.getMessage() for record in caplog.records]
    own = [line.removeprefix("run ending: ") for line in lines if line.startswith("run ending")]
    return [line.split(" after ")[0] for line in own]


def _served(
    tmp_path: Path, window: float, log: list[str], then: str = "", refuses: tuple[str, ...] = ()
) -> Any:
    """A server whose run ends by the line, within ``window`` seconds."""
    refused = list(refuses)
    return create_app(
        settings=Settings(
            default_model="scripted/test",
            workspace_root=tmp_path,
            run_consolidation_reserve=window,
            run_stop_message=STOP_LINE,
        ),
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _Agent(
            session, prompter, tmp_path, log, then, refused
        ),
    )


def _a_run_that_ends(
    tmp_path: Path,
    window: float,
    *,
    first: str | None = "hello",
    then_said: str | None = None,
    door: str | None = None,
    then: str = "",
    refuses: tuple[str, ...] = (),
) -> list[str]:
    """A run is given its ``first`` message, then ``door`` a turn that works, then it is asked to
    end. Returns what the turns were given, and what was refused, in order. ``then_said`` is said
    while the first message's turn waits for a permission, ahead of the ending's line."""
    log: list[str] = []
    inbox = say_path(tmp_path)
    app = _served(tmp_path, window, log, then, refuses)

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            chat = (await client.post("/sessions")).json()["id"]
            run = asyncio.create_task(app.state.consume_say_loop())
            posted = None
            try:
                if first is not None:
                    assert write_say(inbox, first)
                    await _until(lambda: bool(log))
                    await asyncio.sleep(0.1)  # its turn is over, or waits for an answer
                if door is not None:
                    body = {"message": "work", "session_id": chat}
                    posted = asyncio.create_task(client.post(door, json=body))
                    await _until(lambda: "work" in log)
                if then_said is not None:
                    assert write_say(inbox, then_said)
                    await _until(lambda: not say_pending(inbox))
                await _post_stop(app)
                if first == "ask":
                    await _until(lambda: not say_pending(inbox))  # the prompt holds the line
                    await asyncio.sleep(0.2)  # and the watcher has seen the slot empty
                    assert write_say(inbox, "y")
                if then == "wait":
                    await _until(lambda: STOP_LINE in log)
                    stopped = await client.post("/interrupt", json={"session_id": chat})
                    assert stopped.json() == {"requested": True}
                await asyncio.wait_for(run, PATIENCE)
            finally:
                run.cancel()
                if posted is not None:
                    with contextlib.suppress(RuntimeError):  # the turn's own error, for its client
                        await posted

    asyncio.run(scenario())
    return log


def test_a_line_whose_turn_crashed_is_not_a_completed_ending(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log = _a_run_that_ends(tmp_path, 1.0, then="crash")

    assert log == ["hello", STOP_LINE], "premise"
    assert "taken" in _ending(caplog)
    assert "completed" not in _ending(caplog)


@CHAT
def test_a_chat_turn_that_did_the_work_ends_the_wait(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, door: str
) -> None:
    log = _a_run_that_ends(tmp_path, LONG, first=None, door=door)

    assert log == ["work", STOP_LINE], "premise"
    assert _ending(caplog).count("completed") == 1


@CHAT
@pytest.mark.parametrize("then", ["crash", "wait"], ids=["crashed", "stopped"])
def test_a_chat_turn_that_did_not_do_the_work_is_not_a_completed_ending(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, door: str, then: str
) -> None:
    log = _a_run_that_ends(tmp_path, 1.0, door=door, then=then)

    assert log == ["hello", "work", STOP_LINE], "premise"
    assert "taken" in _ending(caplog)
    assert "completed" not in _ending(caplog)


def test_a_refused_line_ends_the_wait_and_says_why(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """No turn will ever act on it, so there is nothing to wait for, and nothing was completed."""
    log = _a_run_that_ends(tmp_path, LONG, refuses=(STOP_LINE,))

    assert log == ["hello", f"refused {STOP_LINE}"], "premise"
    assert "completed" not in _ending(caplog)
    assert "the configured line was refused (not yours to run)" in _ending(caplog)


def test_the_same_line_refused_before_the_ending_opened_does_not_end_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log = _a_run_that_ends(tmp_path, LONG, first=STOP_LINE, refuses=(STOP_LINE,))

    assert log == [f"refused {STOP_LINE}", STOP_LINE]
    assert _ending(caplog).count("completed") == 1


def test_another_line_refused_inside_the_window_does_not_end_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A person's message is in the slot when the run is asked to end, so it goes first."""
    log: list[str] = []
    app = _served(tmp_path, LONG, log, refuses=("/other",))
    assert write_say(say_path(tmp_path), "/other")

    async def scenario() -> None:
        await _post_stop(app)  # before the first beat, so nothing has taken the message yet
        await asyncio.wait_for(app.state.consume_say_loop(), PATIENCE)

    asyncio.run(scenario())
    assert log == ["refused /other", STOP_LINE]
    assert _ending(caplog).count("completed") == 1


@pytest.mark.parametrize("ahead", [None, "later"], ids=["alone", "behind another message"])
def test_a_line_that_a_permission_prompt_held_is_still_to_be_taken(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    ahead: str | None,
) -> None:
    """The prompt reads its answer from the same slot. What is no answer it holds, and puts back
    one by one once it has one: the turn that asked never saw the line, whatever it ended with."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.05)
    log = _a_run_that_ends(tmp_path, LONG, first="ask", then_said=ahead)

    assert log == ["ask", "allow_once", *([ahead] if ahead else []), STOP_LINE]
    assert _ending(caplog).count("completed") == 1
