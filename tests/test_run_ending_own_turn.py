"""A run's ending rests on the turn that took its line, whichever door that turn came by (ADR-0457).

``run_stop_message`` is queued like a message, and the run waits for it inside a window. ADR-0264
says when it is done: the turn that took the line ended ``completed``. The server kept the stop
reason of a turn on two of the roads one can end by, so an earlier turn's ``completed`` could stand
in for a turn that crashed or never ran, and a ``/chat`` turn that did the work was waited for until
the window closed. The turn of another chat says nothing about it either way.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from collections.abc import AsyncIterator, Iterator
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from tests.test_run_stop_message import STOP_LINE, _post_stop, _until
from zakcode import Agent
from zakcode.agent.loop import TurnResult
from zakcode.config import PermissionTier, Settings
from zakcode.events import AgentDone, AgentEvent
from zakcode.messages import Message
from zakcode.permissions import PermissionRequest
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.providers.spend_gate import SpendGate, get_gate, reset_gate_for_tests
from zakcode.server.app import SayInboxPrompter, create_app
from zakcode.session.say_inbox import read_say, say_path, say_pending, write_say
from zakcode.session.store import Session, SessionStore
from zakcode.usage import Usage

CHAT = pytest.mark.parametrize("door", ["/chat", "/chat/stream"])

#: A window that a run waiting for its close would not get through before ``PATIENCE``.
LONG = 60.0
PATIENCE = 10.0


class _Agent:
    """Every turn completes at once, but for one whose text ``then`` gives another end ("crash"
    breaks it) or ``gates`` an event to wait for. A turn asked to "work" goes on until it finds a
    line in the inbox, as the loop reads one between two of its steps, and is about that line from
    there. One asked to "ask" first asks for a permission. ``refuses`` are the commands it may not
    run, each once."""

    def __init__(
        self,
        session: Session,
        prompter: Any,
        workspace: Path,
        log: list[str],
        then: dict[str, str],
        gates: dict[str, asyncio.Event],
        refuses: list[str],
    ) -> None:
        self.session = session
        self.loop = SimpleNamespace(on_say_taken=None, aclose=self._close)
        self._prompter = prompter
        self._inbox = say_path(workspace)
        self._log = log
        self._then = then
        self._gates = gates
        self._refuses = refuses

    async def compose_skill_turn(self, name: str, args: str = "", **_: Any) -> Any:
        line = f"/{name} {args}".strip()
        if line not in self._refuses:
            return SimpleNamespace(invoked=False)
        self._log.append(f"composing {line}")
        await self._wait(line)
        self._refuses.remove(line)
        self._log.append(f"refused {line}")
        return SimpleNamespace(
            invoked=True, name=name, error=None, denied_reason="not yours to run", turn_text=None
        )

    async def _wait(self, text: str) -> None:
        if text in self._gates:
            await self._gates[text].wait()

    async def _close(self) -> None:
        if "close" in self._gates:
            self._log.append("closing")
        await self._wait("close")

    async def _turn(self, text: str) -> str:
        self.session.add_message(Message.user(text))
        self._log.append(text)
        if text == "work":
            while (line := read_say(self._inbox)) is None:
                await asyncio.sleep(0.02)
            self.loop.on_say_taken(line)
            self._log.append(text := line)
        if text == "ask":
            asked = PermissionRequest(tool_name="bash", tier=PermissionTier.WORKSPACE_WRITE)
            self._log.append(await self._prompter.confirm(asked))
        await self._wait(text)
        stop_reason = self._then.get(text, "completed")
        if stop_reason == "crash":
            raise RuntimeError("the turn broke")
        self.session.add_message(Message.assistant_text("ok"))
        return stop_reason

    async def arun_turn(self, user_text: str, **_: Any) -> TurnResult:
        return TurnResult(stop_reason=await self._turn(user_text), iterations=1)

    async def astream_turn(self, user_text: str, **_: Any) -> AsyncIterator[AgentEvent]:
        yield AgentDone(stop_reason=await self._turn(user_text), iterations=1, usage=Usage())


@pytest.fixture(autouse=True)
def _quick_beats(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", 0.05)
    caplog.set_level(logging.INFO, logger="zakcode.server")


def _ending(caplog: pytest.LogCaptureFixture) -> list[str]:
    """What the log says of the ending, each line without its time."""
    lines = [record.getMessage() for record in caplog.records]
    own = [line.removeprefix("run ending: ") for line in lines if line.startswith("run ending")]
    return [re.sub(r" after [\d.]+s", "", line) for line in own]


def _served(
    tmp_path: Path,
    window: float,
    log: list[str],
    *,
    then: dict[str, str] | None = None,
    gates: dict[str, asyncio.Event] | None = None,
    refuses: tuple[str, ...] = (),
    digest: str | None = None,
    resume: str | None = None,
) -> Any:
    """A server whose run ends by the line, within ``window`` seconds."""
    refused = list(refuses)
    then, gates = {} if then is None else then, {} if gates is None else gates
    return create_app(
        settings=Settings(
            default_model="scripted/test",
            workspace_root=tmp_path,
            run_consolidation_reserve=window,
            run_consolidation_message=digest,
            run_stop_message=STOP_LINE,
        ),
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _Agent(
            session, prompter, tmp_path, log, then, gates, refused
        ),
        resume_turn=resume,
    )


@contextlib.asynccontextmanager
async def _running(app: Any) -> AsyncIterator[_Run]:
    """A run under way."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        chats = [(await client.post("/sessions")).json()["id"] for _ in range(2)]
        beats = asyncio.create_task(app.state.consume_say_loop())
        run = _Run(app, client, *chats, beats)
        try:
            yield run
        finally:
            for task in (beats, *run.posts):
                task.cancel()
            await asyncio.gather(*run.posts, return_exceptions=True)  # a crashed turn's error


class _Run:
    """``chat`` is the current one, which the messages in the inbox go to; ``other`` is not."""

    def __init__(
        self, app: Any, client: httpx.AsyncClient, chat: str, other: str, beats: asyncio.Task[None]
    ) -> None:
        self.app, self.client, self.chat, self.other, self.beats = app, client, chat, other, beats
        self.posts: list[asyncio.Task[httpx.Response]] = []

    def post(self, door: str, message: str, chat: str) -> asyncio.Task[httpx.Response]:
        body = {"message": message, "session_id": chat}
        self.posts.append(asyncio.create_task(self.client.post(door, json=body)))
        return self.posts[-1]

    async def ends(self) -> None:
        await asyncio.wait_for(asyncio.shield(self.beats), PATIENCE)


def _a_run_that_ends(
    tmp_path: Path,
    window: float,
    *,
    first: str | None = "hello",
    then_said: str | None = None,
    door: str | None = None,
    then: str = "completed",
    refuses: tuple[str, ...] = (),
) -> list[str]:
    """A run is given its ``first`` message, then ``door`` a turn that works, then it is asked to
    end, by a turn that ends as ``then`` says. Returns what the turns were given, and what was
    refused, in order. ``then_said`` is said while the first message's turn waits for a permission,
    ahead of the ending's line."""
    log: list[str] = []
    inbox = say_path(tmp_path)
    gates = {STOP_LINE: asyncio.Event()} if then == "wait" else {}
    app = _served(tmp_path, window, log, then={STOP_LINE: then}, gates=gates, refuses=refuses)

    async def scenario() -> None:
        async with _running(app) as run:
            if first is not None:
                assert write_say(inbox, first)
                await _until(lambda: bool(log))
                await asyncio.sleep(0.1)  # its turn is over, or waits for an answer
            if door is not None:
                run.post(door, "work", run.chat)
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
                stopped = await run.client.post("/interrupt", json={"session_id": run.chat})
                assert stopped.json() == {"requested": True}
            await run.ends()

    asyncio.run(scenario())
    return log


@pytest.mark.parametrize("then", ["crash", "max_iterations"])
def test_a_line_whose_turn_did_not_complete_is_not_a_completed_ending(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, then: str
) -> None:
    log = _a_run_that_ends(tmp_path, 1.0, then=then)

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
@pytest.mark.parametrize("then", ["crash", "wait", "max_iterations"])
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

    assert log == ["hello", f"composing {STOP_LINE}", f"refused {STOP_LINE}"], "premise"
    assert "completed" not in _ending(caplog)
    assert "the configured line was refused (not yours to run)" in _ending(caplog)


def test_the_same_line_refused_before_the_ending_opened_does_not_end_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log = _a_run_that_ends(tmp_path, LONG, first=STOP_LINE, refuses=(STOP_LINE,))

    assert log == [f"composing {STOP_LINE}", f"refused {STOP_LINE}", STOP_LINE]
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
    assert log == ["composing /other", "refused /other", STOP_LINE]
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


@pytest.mark.parametrize(
    ("then", "refuses", "completed"),
    [("completed", (), 1), ("crash", (), 0), ("completed", (STOP_LINE,), 0)],
    ids=["completed", "crashed", "refused"],
)
def test_the_digest_turn_behind_the_ending_does_not_complete_it(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    then: str,
    refuses: tuple[str, ...],
    completed: int,
) -> None:
    log: list[str] = []
    app = _served(tmp_path, 1.0, log, then={STOP_LINE: then}, refuses=refuses, digest="sum up")

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            await run.ends()

    asyncio.run(scenario())
    assert log[-1] == "sum up", "premise"
    assert _ending(caplog).count("completed") == completed


# ── two chats ────────────────────────────────────────────────────────────────


@CHAT
@pytest.mark.parametrize("then", ["crash", "max_iterations"])
def test_another_chats_turn_does_not_complete_the_ending(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, door: str, then: str
) -> None:
    log: list[str] = []
    app = _served(tmp_path, 1.0, log, then={STOP_LINE: then})

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            await _until(lambda: STOP_LINE in log)
            assert (await run.post(door, "hello", run.other)).status_code == 200
            await run.ends()

    asyncio.run(scenario())
    assert log == [STOP_LINE, "hello"], "premise"
    assert "taken" in _ending(caplog)
    assert "completed" not in _ending(caplog)


def test_nor_does_a_turn_in_the_chat_that_a_person_opened_next(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    log: list[str] = []
    app = _served(tmp_path, 1.0, log, then={STOP_LINE: "max_iterations"})

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            await _until(lambda: STOP_LINE in log)
            await asyncio.sleep(0.1)  # its turn is over
            opened = await run.client.put("/sessions/current", json={"session_id": run.other})
            assert opened.status_code == 200
            assert write_say(say_path(tmp_path), "hello")
            await run.ends()

    asyncio.run(scenario())
    assert log == [STOP_LINE, "hello"], "premise"
    assert "completed" not in _ending(caplog)


@CHAT
def test_nor_does_a_chat_that_took_another_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, door: str
) -> None:
    log: list[str] = []
    app = _served(tmp_path, 1.0, log, then={STOP_LINE: "max_iterations"})

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            await _until(lambda: STOP_LINE in log)
            await asyncio.sleep(0.1)  # its turn is over
            reply = run.post(door, "work", run.other)
            await _until(lambda: "work" in log)
            assert write_say(say_path(tmp_path), "hello")
            assert (await reply).status_code == 200
            await run.ends()

    asyncio.run(scenario())
    assert log == [STOP_LINE, "work", "hello"], "premise"
    assert "completed" not in _ending(caplog)


@CHAT
def test_a_later_turn_of_the_same_chat_completes_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, door: str
) -> None:
    """ADR-0264: the run stays open until a clean turn. This one has the line in its chat."""
    log: list[str] = []
    app = _served(tmp_path, LONG, log, then={STOP_LINE: "max_iterations"})

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            await _until(lambda: STOP_LINE in log)
            await asyncio.sleep(0.1)  # its turn is over
            assert (await run.post(door, "go on", run.chat)).status_code == 200
            await run.ends()

    asyncio.run(scenario())
    assert log == [STOP_LINE, "go on"], "premise"
    assert _ending(caplog).count("completed") == 1


@CHAT
def test_a_completed_ending_waits_for_another_chats_turn_however_that_ends(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, door: str
) -> None:
    log: list[str] = []
    gates = {STOP_LINE: asyncio.Event(), "long": asyncio.Event()}
    app = _served(tmp_path, LONG, log, then={"long": "max_iterations"}, gates=gates)

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            await _until(lambda: STOP_LINE in log)
            run.post(door, "long", run.other)
            await _until(lambda: "long" in log)
            gates[STOP_LINE].set()
            await asyncio.sleep(0.3)
            assert not run.beats.done()  # the other chat's reply is not cut off
            assert "completed" not in _ending(caplog)
            gates["long"].set()
            await run.ends()

    asyncio.run(scenario())
    assert _ending(caplog).count("completed") == 1


@CHAT
@pytest.mark.parametrize("then", ["crash", "stop"])
@pytest.mark.parametrize(
    ("chat_took_it", "beat"),
    [(False, 0.05), (True, 0.05), (True, 0.5)],
    ids=["from the inbox", "seen by a beat", "within one beat"],
)
def test_a_later_turn_does_not_undo_a_completed_ending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    door: str,
    then: str,
    chat_took_it: bool,
    beat: float,
) -> None:
    """The stop's work is done, and the run waits for another chat's reply only."""
    monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", beat)
    log: list[str] = []
    gates = {text: asyncio.Event() for text in (STOP_LINE, "long", "next")}
    app = _served(tmp_path, LONG, log, then={"next": then}, gates=gates)

    async def scenario() -> None:
        async with _running(app) as run:
            taker = run.other if chat_took_it else run.chat
            if chat_took_it:
                turn = run.post(door, "work", taker)
                await _until(lambda: "work" in log)
            await _post_stop(app)
            await _until(lambda: STOP_LINE in log)
            run.post(door, "long", run.chat if chat_took_it else run.other)
            await _until(lambda: "long" in log)
            gates[STOP_LINE].set()
            await (turn if chat_took_it else asyncio.sleep(0.1))  # the line's turn is over
            if beat < 0.1:
                await asyncio.sleep(4 * beat)
            run.post(door, "next", taker)
            await _until(lambda: "next" in log)
            if then == "stop":
                await run.client.post("/interrupt", json={"session_id": taker})
            gates["next"].set()
            await asyncio.sleep(0.1)  # that turn is over
            gates["long"].set()
            await run.ends()

    asyncio.run(scenario())
    assert log == ["work"] * chat_took_it + [STOP_LINE, "long", "next"], "premise"
    assert _ending(caplog).count("completed") == 1


@pytest.mark.parametrize("said", [None, "work"], ids=["its own turn", "between two steps"])
def test_a_line_that_a_turn_works_on_was_taken_while_another_chat_waits_for_an_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, said: str
) -> None:
    """The waiting prompt reads the same slot, so the empty slot alone tells nothing."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.5)
    log: list[str] = []
    app = _served(tmp_path, 1.0, log, gates={STOP_LINE: asyncio.Event()})

    async def scenario() -> list[str]:
        async with _running(app) as run:
            if said is not None:
                assert write_say(say_path(tmp_path), said)
                await _until(lambda: said in log)
            await _post_stop(app)
            await _until(lambda: STOP_LINE in log)
            run.post("/chat", "ask", run.other)
            await _until(lambda: any("window" in line for line in _ending(caplog)))
            return [line for line in _ending(caplog) if "window" in line]

    (overrun,) = asyncio.run(scenario())
    assert "(taken)" in overrun


@CHAT
def test_so_was_one_that_a_chat_turn_works_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, door: str
) -> None:
    prompter = partial(SayInboxPrompter, poll=LONG)  # it looks once, and leaves us the line
    monkeypatch.setattr("zakcode.server.app.SayInboxPrompter", prompter)
    log: list[str] = []
    app = _served(tmp_path, LONG, log, gates={STOP_LINE: asyncio.Event()})

    async def scenario() -> None:
        async with _running(app) as run:
            run.post("/chat", "ask", run.other)
            await _until(lambda: "ask" in log)
            run.post(door, "work", run.chat)
            await _until(lambda: "work" in log)
            await _post_stop(app)
            await _until(lambda: "taken" in _ending(caplog))

    asyncio.run(scenario())
    assert log == ["ask", "work", STOP_LINE], "premise"


def test_what_a_completed_ending_says_of_its_turn_is_not_renamed_by_a_later_one(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The model ended the line's turn itself, with a script unchecked (ADR-0455)."""
    log: list[str] = []
    gates = {STOP_LINE: asyncio.Event(), "long": asyncio.Event()}
    app = _served(tmp_path, LONG, log, then={STOP_LINE: "recipe_stalled"}, gates=gates)

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            await _until(lambda: STOP_LINE in log)
            run.post("/chat", "long", run.other)
            await _until(lambda: "long" in log)
            gates[STOP_LINE].set()
            await asyncio.sleep(0.1)  # its turn is over
            assert (await run.post("/chat", "next", run.chat)).status_code == 200
            gates["long"].set()
            await run.ends()

    asyncio.run(scenario())
    assert log == [STOP_LINE, "long", "next"], "premise"
    assert [line for line in _ending(caplog) if line.startswith("completed")] == [
        "completed (its turn ended recipe_stalled)"
    ]


# ── a person sends the same line ─────────────────────────────────────────────


@pytest.mark.parametrize("over", [True, False], ids=["is over", "still works"])
@pytest.mark.parametrize("copy", ["fills the slot", "is in a turn"])
def test_a_copy_that_a_person_sent_before_does_not_answer_for_the_run_s_own(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    copy: str,
    over: bool,
) -> None:
    """Its turn completes. The run's own line goes to another chat's turn, before or after that,
    which works on it for some beats and then crashes."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.05)
    log: list[str] = []
    then: dict[str, str] = {}
    copy_ends, own_ends, long_ends = asyncio.Event(), asyncio.Event(), asyncio.Event()
    gates = {STOP_LINE: copy_ends, "long": long_ends}
    app = _served(tmp_path, 3.0, log, then=then, gates=gates)

    async def scenario() -> None:
        if copy == "fills the slot":
            assert write_say(say_path(tmp_path), STOP_LINE)
            await _post_stop(app)  # before the first beat
        async with _running(app) as run:
            if copy == "is in a turn":
                run.post("/chat/stream", "work", run.chat)
                await _until(lambda: "work" in log)
                assert write_say(say_path(tmp_path), STOP_LINE)
            await _until(lambda: STOP_LINE in log)
            if copy == "is in a turn":
                await _post_stop(app)
            await _until(lambda: say_pending(say_path(tmp_path)))  # the run's own
            gates[STOP_LINE] = own_ends
            third = (await run.client.post("/sessions")).json()["id"]
            run.post("/chat", "long", third)  # while it runs, no beat reads the inbox
            await _until(lambda: "long" in log)
            if over:
                copy_ends.set()
                await asyncio.sleep(0.1)
            run.post("/chat/stream", "work", run.other)
            await _until(lambda: "taken" in _ending(caplog))
            copy_ends.set()
            await asyncio.sleep(0.2)  # some beats have looked how the ending stands
            then[STOP_LINE] = "crash"
            own_ends.set()
            long_ends.set()
            await run.ends()

    asyncio.run(scenario())
    assert log[-4:] == [STOP_LINE, "long", "work", STOP_LINE], "premise"
    assert "completed" not in _ending(caplog)


@pytest.mark.parametrize("crashed", [False, True], ids=["still works", "has crashed"])
def test_a_copy_that_a_person_sends_later_counts_once_the_run_s_own_has_failed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, crashed: bool
) -> None:
    """The copy's turn completes in another chat. While the turn with the run's own line works on,
    that says nothing about it. Once that one has crashed, the copy did what the run asked for."""
    log: list[str] = []
    then: dict[str, str] = {}
    gates = {text: asyncio.Event() for text in (STOP_LINE, "long")}
    app = _served(tmp_path, LONG if crashed else 1.0, log, then=then, gates=gates)

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            await _until(lambda: STOP_LINE in log)
            over = gates.pop(STOP_LINE)  # the copy's turn does not wait for it
            third = (await run.client.post("/sessions")).json()["id"]
            run.post("/chat", "long", third)  # while it runs, no beat reads the inbox
            await _until(lambda: "long" in log)
            if crashed:
                then[STOP_LINE] = "crash"
                over.set()
                await asyncio.sleep(0.1)
                del then[STOP_LINE]
            reply = run.post("/chat/stream", "work", run.other)
            await _until(lambda: "work" in log)
            assert write_say(say_path(tmp_path), STOP_LINE)
            await reply
            then[STOP_LINE] = "crash"
            over.set()
            gates["long"].set()
            await run.ends()

    asyncio.run(scenario())
    assert log == [STOP_LINE, "long", "work", STOP_LINE], "premise"
    assert _ending(caplog).count("completed") == int(crashed)


def test_a_line_that_the_process_before_this_one_left_does_not_hide_the_run_s_own(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The start drops it. The run's own line is taken and done like any other."""
    assert write_say(say_path(tmp_path), STOP_LINE)
    log: list[str] = []
    app = _served(tmp_path, LONG, log)

    async def scenario() -> None:
        await app.state.start_consumer()
        await _post_stop(app)
        await _until(lambda: "completed" in _ending(caplog))

    asyncio.run(scenario())
    assert log == [STOP_LINE]


@pytest.mark.parametrize("then", ["completed", "max_iterations"])
def test_a_line_that_nobody_here_took_rests_on_what_the_current_chat_did_last(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, then: str
) -> None:
    """Another process on the workspace took it. The current chat stands in for the one that did,
    and what its older turn ended with is not kept while another chat's reply holds the run open."""
    log: list[str] = []
    completes = then == "completed"
    gates = {"long": asyncio.Event()}
    window = LONG if completes else 1.0
    app = _served(tmp_path, window, log, then={"later": then}, gates=gates)

    async def scenario() -> None:
        async with _running(app) as run:
            assert (await run.post("/chat", "hello", run.chat)).status_code == 200
            reply = run.post("/chat", "long", run.other)
            await _until(lambda: "long" in log)
            await _post_stop(app)
            assert read_say(say_path(tmp_path)) == STOP_LINE
            await _until(lambda: "taken" in _ending(caplog))
            assert (await run.post("/chat", "later", run.chat)).status_code == 200
            gates["long"].set()
            await reply
            await run.ends()

    asyncio.run(scenario())
    assert log == ["hello", "long", "later"]
    assert _ending(caplog).count("completed") == completes


def test_a_line_whose_chat_cannot_be_read_just_now_waits_for_the_next_beat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """No turn ran, so the one before it says nothing about the ending."""
    log: list[str] = []
    app = _served(tmp_path, LONG, log)
    load, loads = SessionStore.load, []

    def load_now_and_then(self: SessionStore, session_id: str) -> Session:
        if log == ["hello"]:
            loads.append(session_id)
            if len(loads) < 4 or len(loads) % 2:
                raise PermissionError("another program holds the file")
        return load(self, session_id)

    async def scenario() -> None:
        async with _running(app) as run:
            assert write_say(say_path(tmp_path), "hello")
            await _until(lambda: "hello" in log)
            await asyncio.sleep(0.1)  # its turn is over
            monkeypatch.setattr(SessionStore, "load", load_now_and_then)
            await _post_stop(app)
            await run.ends()

    asyncio.run(scenario())
    assert log == ["hello", STOP_LINE]
    assert _ending(caplog).count("completed") == 1
    assert len(loads) > 3, "premise"


@CHAT
@pytest.mark.parametrize(
    ("then", "elsewhere"), [("completed", "max_iterations"), ("max_iterations", "completed")]
)
def test_a_line_that_another_chat_took_rests_on_that_chat(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, door: str, then: str, elsewhere: str
) -> None:
    """The workspace has one slot, so the first turn that looks gets the line. Until its turn is
    over nobody knows which it was, and the current chat's older turn does not stand in for good."""
    log: list[str] = []
    completes = then == "completed"
    gates = {STOP_LINE: asyncio.Event()}
    app = _served(
        tmp_path,
        LONG if completes else 1.0,
        log,
        then={STOP_LINE: then, "hello": elsewhere},
        gates=gates,
    )

    async def scenario() -> None:
        async with _running(app) as run:
            assert write_say(say_path(tmp_path), "hello")
            await _until(lambda: "hello" in log)
            await asyncio.sleep(0.1)
            run.post(door, "work", run.other)
            await _until(lambda: "work" in log)
            await _post_stop(app)
            await _until(lambda: "taken" in _ending(caplog))
            await asyncio.sleep(0.1)  # and a beat has looked how the ending stands
            gates[STOP_LINE].set()
            await run.ends()

    asyncio.run(scenario())
    assert log == ["hello", "work", STOP_LINE], "premise"
    assert _ending(caplog).count("completed") == int(completes)


class _Works(Provider):
    """A model that looks around until the ending's line is in the inbox, then says it is done."""

    def __init__(self, workspace: Path, log: list[str]) -> None:
        self._inbox = say_path(workspace)
        self._log = log

    async def acomplete(self, messages: list[Message], **_: Any) -> LLMResult:
        if any(STOP_LINE in message.text for message in messages):
            return LLMResult(text="Stopped.", usage=Usage())
        self._log.append("looks around")
        await _until(lambda: say_pending(self._inbox))
        look = ToolCall(id="look", name="glob", arguments={"pattern": "*"})
        return LLMResult(text="", tool_calls=[look], usage=Usage())

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:  # noqa: ARG002
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=200_000)


@CHAT
def test_a_real_loop_says_that_it_took_the_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, door: str
) -> None:
    settings = Settings(
        default_model="scripted/test",
        workspace_root=tmp_path,
        run_consolidation_reserve=LONG,
        run_stop_message=STOP_LINE,
    )
    store = SessionStore(base_dir=tmp_path / "sessions")
    log: list[str] = []
    app = create_app(
        settings=settings,
        store=store,
        agent_factory=lambda session, model, prompter: Agent(
            session=session, settings=settings, provider=_Works(tmp_path, log), session_store=store
        ),
    )

    async def scenario() -> str:
        async with _running(app) as run:
            run.post(door, "work", run.other)
            await _until(lambda: bool(log))
            await _post_stop(app)
            await run.ends()
            return run.other

    other = asyncio.run(scenario())
    assert store.load(other).messages[-1].text == "Stopped.", "premise"
    assert _ending(caplog).count("completed") == 1


@CHAT
def test_a_refused_line_does_not_cut_off_another_chats_reply(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, door: str
) -> None:
    log: list[str] = []
    gates = {STOP_LINE: asyncio.Event(), "long": asyncio.Event()}
    app = _served(tmp_path, LONG, log, gates=gates, refuses=(STOP_LINE,))

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            await _until(lambda: f"composing {STOP_LINE}" in log)
            reply = run.post(door, "long", run.other)
            await _until(lambda: "long" in log)
            gates[STOP_LINE].set()
            await _until(lambda: f"refused {STOP_LINE}" in log)
            await asyncio.sleep(0.3)
            assert not run.beats.done()
            gates["long"].set()
            assert (await reply).status_code == 200
            await run.ends()

    asyncio.run(scenario())
    assert "completed" not in _ending(caplog)


# ── what the disk and the client do meanwhile ────────────────────────────────


@pytest.fixture
def broken(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """While it holds True the inbox can't be looked at."""
    broken = [False]

    def pending(path: Path) -> bool:
        if broken[0]:
            raise OSError("the disk does not answer")
        return say_pending(path)

    monkeypatch.setattr("zakcode.server.app.say_pending", pending)
    return broken


@CHAT
def test_an_inbox_that_cannot_be_read_as_a_chat_turn_ends_does_not_hold_its_chat(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, broken: list[bool], door: str
) -> None:
    """Such a turn looks at the inbox on its way out."""
    log: list[str] = []
    gates = {text: asyncio.Event() for text in (STOP_LINE, "long")}
    app = _served(tmp_path, LONG, log, gates=gates)

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            await _until(lambda: STOP_LINE in log)
            reply = run.post(door, "long", run.other)
            await _until(lambda: "long" in log)
            broken[0] = True
            gates["long"].set()
            assert (await reply).status_code == 200
            broken[0] = False
            assert (await run.post(door, "again", run.other)).status_code == 200
            gates[STOP_LINE].set()
            await run.ends()

    asyncio.run(scenario())
    assert _ending(caplog).count("completed") == 1


def test_a_message_in_an_inbox_that_cannot_be_looked_at_does_not_keep_the_run_from_ending(
    tmp_path: Path, broken: list[bool]
) -> None:
    """It fills the slot as the ending opens, so each beat looks whether the line can go in."""
    log: list[str] = []
    app = _served(tmp_path, LONG, log)

    async def scenario() -> None:
        async with _running(app) as run:
            broken[0] = True
            assert write_say(say_path(tmp_path), "hello")
            await _post_stop(app)
            await asyncio.sleep(0.2)
            assert log == []
            broken[0] = False
            await run.ends()

    asyncio.run(scenario())
    assert log == ["hello", STOP_LINE]


def test_an_inbox_that_cannot_be_looked_at_does_not_end_the_watcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: list[bool]
) -> None:
    """While a turn is at work it looks, and it is what ends the turn as the window closes."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.05)
    log: list[str] = []
    app = _served(tmp_path, 1.0, log, gates={"hello": asyncio.Event()})

    async def scenario() -> None:
        async with _running(app) as run:
            assert write_say(say_path(tmp_path), "hello")
            await _until(lambda: log == ["hello"])
            assert write_say(say_path(tmp_path), "and then")
            await _post_stop(app)
            broken[0] = True
            await asyncio.sleep(0.3)
            broken[0] = False
            await run.ends()

    asyncio.run(scenario())
    assert read_say(say_path(tmp_path)) == "and then"


def test_a_line_waits_while_the_inbox_cannot_be_read(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, broken: list[bool]
) -> None:
    """Every beat looks whether the line was taken, and can't tell."""
    log: list[str] = []
    app = _served(tmp_path, LONG, log)

    async def scenario() -> None:
        async with _running(app) as run:
            broken[0] = True
            await _post_stop(app)
            await asyncio.sleep(0.2)
            assert _ending(caplog) == ["queued the configured line into the say inbox"]
            broken[0] = False
            await run.ends()

    asyncio.run(scenario())
    assert log == [STOP_LINE]
    assert _ending(caplog).count("completed") == 1


@pytest.mark.parametrize("text", [True, False], ids=["an error", "no text"])
def test_a_run_ends_although_what_is_in_the_inbox_cannot_be_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    broken: list[bool],
    text: bool,
) -> None:
    """While a turn runs the watcher looks, which has to end that turn when the window closes.
    It takes back the run's own line only, so what somebody else left there stays."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.05)
    log: list[str] = []
    app = _served(tmp_path, 0.5, log, gates={STOP_LINE: asyncio.Event()})

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            await _until(lambda: STOP_LINE in log)
            say_path(tmp_path).write_bytes(b"later" if text else b"\xff later")
            broken[0] = text
            await run.ends()

    asyncio.run(scenario())
    assert log == [STOP_LINE]
    assert "completed" not in _ending(caplog)
    assert say_path(tmp_path).read_bytes().endswith(b"later")


@CHAT
def test_a_client_that_leaves_while_its_turn_is_released_does_not_hold_the_chat(
    tmp_path: Path, door: str
) -> None:
    log: list[str] = []
    gates = {"close": asyncio.Event()}
    app = _served(tmp_path, LONG, log, gates=gates)

    async def scenario() -> None:
        async with _running(app) as run:
            reply = run.post(door, "hello", run.other)
            await _until(lambda: "closing" in log)
            reply.cancel()
            await asyncio.gather(reply, return_exceptions=True)
            gates["close"].set()
            assert (await run.post(door, "again", run.other)).status_code == 200

    asyncio.run(scenario())


# ── a spent cap ──────────────────────────────────────────────────────────────

UNPAID = "not completed (its turn ended provider_error, and the spend cap refuses every other)"


@pytest.fixture
def gate() -> Iterator[SpendGate]:
    """The gate belongs to the process, so no other test may find the budget pushed here."""
    reset_gate_for_tests(SpendGate())
    yield get_gate()
    reset_gate_for_tests(None)


@pytest.mark.parametrize("door", [None, "/chat", "/chat/stream"])
def test_a_failed_ending_is_not_waited_for_once_the_cap_is_spent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, gate: SpendGate, door: str | None
) -> None:
    """Every later turn is refused too, so the window would be waited out for nothing."""
    log: list[str] = []
    app = _served(tmp_path, LONG, log, then={STOP_LINE: "provider_error"})

    async def scenario() -> None:
        async with _running(app) as run:
            if door is not None:
                run.post(door, "work", run.chat)
                await _until(lambda: "work" in log)
            await _post_stop(app)
            gate.set_budget(cap_usd=1.0, reserve_usd=0.0, floor_usd=1.0)
            await run.ends()

    asyncio.run(scenario())
    assert log[-1] == STOP_LINE, "premise"
    assert _ending(caplog).count(UNPAID) == 1
    assert "completed" not in _ending(caplog)


def test_a_spent_cap_does_not_unmake_a_completed_ending(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, gate: SpendGate
) -> None:
    log: list[str] = []
    app = _served(tmp_path, LONG, log)

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            gate.set_budget(cap_usd=1.0, reserve_usd=0.0, floor_usd=1.0)
            await run.ends()

    asyncio.run(scenario())
    assert _ending(caplog).count("completed") == 1
    assert UNPAID not in _ending(caplog)


def test_a_failed_ending_is_waited_for_while_the_cap_leaves_something(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, gate: SpendGate
) -> None:
    """Past the line where the ending begins and short of the cap: a later turn can do the work."""
    log: list[str] = []
    app = _served(tmp_path, LONG, log, then={STOP_LINE: "provider_error"})

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            gate.set_budget(cap_usd=2.0, reserve_usd=1.0, floor_usd=1.5)
            await _until(lambda: STOP_LINE in log)
            await asyncio.sleep(0.3)  # its turn is over, and some beats behind it
            assert not run.beats.done()
            assert write_say(say_path(tmp_path), "go on")
            await run.ends()

    asyncio.run(scenario())
    assert log == [STOP_LINE, "go on"]
    assert _ending(caplog).count("completed") == 1
    assert UNPAID not in _ending(caplog)


@pytest.mark.parametrize("ledger", ["unreadable", "old cap"])
def test_a_failed_ending_is_waited_for_until_the_budget_is_known(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, gate: SpendGate, ledger: str
) -> None:
    """After a restart the gate refuses calls that the first push may allow."""
    path = tmp_path / "spend.json"
    if ledger == "unreadable":
        path.write_text("{not json", encoding="utf-8")
    else:
        SpendGate(path).set_budget(cap_usd=1.0, reserve_usd=0.0, floor_usd=1.0)
    reset_gate_for_tests(SpendGate(path))
    assert get_gate().snapshot()["tripped"], "premise"
    log: list[str] = []
    app = _served(tmp_path, LONG, log, then={STOP_LINE: "provider_error"})

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            await _until(lambda: STOP_LINE in log)
            await asyncio.sleep(0.3)  # its turn is over, and some beats behind it
            assert not run.beats.done()
            get_gate().set_budget(cap_usd=2.0, reserve_usd=0.0, floor_usd=1.0)
            assert write_say(say_path(tmp_path), "go on")
            await run.ends()

    asyncio.run(scenario())
    assert log == [STOP_LINE, "go on"]
    assert _ending(caplog).count("completed") == 1
    assert UNPAID not in _ending(caplog)


@CHAT
def test_a_spent_cap_does_not_cut_off_another_chats_reply(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, gate: SpendGate, door: str
) -> None:
    """Its last call was admitted before the cap was reached."""
    log: list[str] = []
    gates = {STOP_LINE: asyncio.Event(), "long": asyncio.Event()}
    app = _served(tmp_path, LONG, log, then={STOP_LINE: "provider_error"}, gates=gates)

    async def scenario() -> None:
        async with _running(app) as run:
            await _post_stop(app)
            await _until(lambda: STOP_LINE in log)
            reply = run.post(door, "long", run.other)
            await _until(lambda: "long" in log)
            gate.set_budget(cap_usd=1.0, reserve_usd=0.0, floor_usd=1.0)
            gates[STOP_LINE].set()
            await asyncio.sleep(0.3)
            assert not run.beats.done()
            gates["long"].set()
            await run.ends()
            assert (await reply).status_code == 200

    asyncio.run(scenario())
    assert _ending(caplog).count(UNPAID) == 1


def test_a_line_that_another_process_took_is_waited_for_although_our_cap_is_spent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, gate: SpendGate
) -> None:
    """How the current chat's newest turn ended says nothing about a line that it never had."""
    log: list[str] = []
    gates = {"long": asyncio.Event()}
    app = _served(tmp_path, 1.5, log, then={"later": "provider_error"}, gates=gates)

    async def scenario() -> None:
        async with _running(app) as run:
            reply = run.post("/chat", "long", run.other)
            await _until(lambda: "long" in log)
            await _post_stop(app)
            assert read_say(say_path(tmp_path)) == STOP_LINE
            await _until(lambda: "taken" in _ending(caplog))
            gate.set_budget(cap_usd=1.0, reserve_usd=0.0, floor_usd=1.0)
            assert (await run.post("/chat", "later", run.chat)).status_code == 200
            gates["long"].set()
            await reply
            await run.ends()

    asyncio.run(scenario())
    assert log == ["long", "later"], "premise"
    assert "taken" in _ending(caplog)
    assert UNPAID not in _ending(caplog)
