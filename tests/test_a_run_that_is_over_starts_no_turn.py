"""A run that is over starts no new turn (ADR-0465).

When a run has ended, the server writes its digest, hands over the ending and exits. It lets the
requests that are open finish first. A ``POST /chat`` turn that was posted while the digest ran was
one of them, and nothing was left to end it: neither the cap's clock nor the ending's window looks
at a turn any more. So the server stayed up for as long as that turn took.

The turns that a chat starts here end only when something cancels them.

The digest runs on the current chat. A turn that the run's end stops there saves the chat first.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from zakcode.agent.loop import TurnResult
from zakcode.config import Settings
from zakcode.events import AgentDone, AgentEvent
from zakcode.messages import Message
from zakcode.providers.spend_gate import reset_gate_for_tests
from zakcode.server.app import create_app
from zakcode.session.say_inbox import say_path, write_say
from zakcode.session.store import Session, SessionStore
from zakcode.usage import Usage

#: How long a test waits for something that should come at once.
PATIENCE = 5.0
LINE, DIGEST = "wrap up", "sum it up"


@pytest.fixture(autouse=True)
def _fresh_gate() -> Iterator[None]:
    """A cut holds for the life of the process's spend gate, so each test gets a new one after."""
    yield
    reset_gate_for_tests(None)


class _Agent:
    """A say's turn ends by itself, the digest's once ``finish`` is set, a chat's never."""

    def __init__(self, session: Session, log: list[str], finish: asyncio.Event) -> None:
        self.session, self.log, self.finish = session, log, finish

    async def _turn(self, text: str) -> None:
        self.log.append(text)
        try:
            if text == DIGEST:
                await self.finish.wait()
            elif text != LINE:
                await asyncio.sleep(3600)
        except asyncio.CancelledError:
            self.log.append(f"{text}: cancelled")
            raise

    async def arun_turn(self, user_text: str) -> TurnResult:
        await self._turn(user_text)
        return TurnResult(stop_reason="completed", iterations=1)

    async def astream_turn(
        self,
        user_text: str,
        *,
        written_by: str = "said",  # noqa: ARG002
    ) -> AsyncIterator[AgentEvent]:
        await self._turn(user_text)
        yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())


class _Finishes(_Agent):
    """A chat's turn that takes ``needs`` seconds to stop, and has something to add by then. The
    digest's turn says what it reads in the chat."""

    needs = 0.1

    async def _turn(self, text: str) -> None:
        if text == DIGEST:
            self.log.extend(message.text for message in self.session.messages)
        try:
            await super()._turn(text)
        except asyncio.CancelledError:
            await asyncio.sleep(self.needs)
            self.session.messages.append(Message.assistant_text("what the turn had finished"))
            raise
        self.session.messages.append(Message.assistant_text(f"answer to {text!r}"))


def _app(
    tmp_path: Path,
    log: list[str],
    finish: asyncio.Event,
    *,
    exits: bool = True,
    leaves: bool = True,
    agent: type[_Agent] = _Agent,
    **settings: Any,
) -> tuple[Any, list[str]]:
    ends: list[str] = []

    async def ended(reason: str) -> None:
        ends.append(reason)
        if not leaves:
            raise RuntimeError("the service manager does not answer")

    app = create_app(
        settings=Settings(
            default_model="scripted/test",
            context_window=8192,
            workspace_root=tmp_path,
            run_consolidation_message=DIGEST,
            **settings,
        ),
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: agent(session, log, finish),
        on_run_end=ended if exits else None,
    )
    return app, ends


@contextlib.asynccontextmanager
async def _running(app: Any) -> AsyncIterator[tuple[httpx.AsyncClient, asyncio.Task[None]]]:
    run = asyncio.create_task(app.state.consume_say_loop())
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, run
    finally:
        run.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await run


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(PATIENCE):
        while not condition():
            await asyncio.sleep(0.005)


async def _soon(waiting: Awaitable[Any]) -> Any:
    return await asyncio.wait_for(waiting, PATIENCE)


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
@pytest.mark.parametrize("bound", ["cap", "idle", "stop", "stop with an ending"])
async def test_a_chat_posted_during_the_digest_is_refused(
    tmp_path: Path, bound: str, path: str
) -> None:
    log: list[str] = []
    finish = asyncio.Event()
    bounds: dict[str, Any] = {
        "cap": {"run_max_duration": PATIENCE + 0.3, "run_consolidation_reserve": PATIENCE},
        "idle": {"run_idle_timeout": 0.2},
        "stop with an ending": {"run_stop_message": LINE, "run_consolidation_reserve": PATIENCE},
    }.get(bound, {})
    app, ends = _app(tmp_path, log, finish, **bounds)

    async with _running(app) as (client, run):
        if "stop" in bound:
            await client.post("/run/stop")
        await _until(lambda: DIGEST in log)
        chats = [*(tmp_path / "sessions").iterdir()]
        answer = await _soon(client.post(path, json={"message": "work"}))
        assert answer.status_code == 503
        assert "the run has ended" in answer.json()["detail"]
        assert [*(tmp_path / "sessions").iterdir()] == chats  # it left no empty chat behind
        finish.set()
        await _soon(asyncio.shield(run))

    assert "work" not in log  # no turn started
    assert len(ends) == 1


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
async def test_a_chat_posted_right_behind_the_ending_holds_the_run_until_the_window_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """The ending has finished, and the run's loop has one beat to go. The turn is in time, and it
    is bounded like each turn in that window."""
    monkeypatch.setattr("zakcode.server.app._ACTIVE_BEAT_SECONDS", 0.3)
    monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", 0.05)
    log: list[str] = []
    finish = asyncio.Event()
    finish.set()
    app, ends = _app(tmp_path, log, finish, run_stop_message=LINE, run_consolidation_reserve=1.0)

    async with _running(app) as (client, run):
        await client.post("/run/stop")
        await _until(lambda: log == [LINE])
        await asyncio.sleep(0.1)
        chat = (tmp_path / ".current-session").read_text(encoding="utf-8").strip()
        body = {"message": "work", "session_id": chat}
        waits = asyncio.create_task(client.post(path, json=body))
        await _soon(asyncio.shield(run))
        await _soon(waits)

    assert log == [LINE, "work", "work: cancelled", DIGEST]
    assert ends == ["stopped"]


def _current_chat(tmp_path: Path) -> tuple[SessionStore, Session]:
    store = SessionStore(base_dir=tmp_path / "sessions")
    chat = Session(cwd=str(tmp_path), model="scripted/test")
    store.save(chat)
    (tmp_path / ".current-session").write_text(chat.id, encoding="utf-8")
    return store, chat


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
@pytest.mark.parametrize("bound", ["cap", "window"])
async def test_the_digest_reads_what_the_stopped_chat_turn_had_finished(
    tmp_path: Path, bound: str, path: str
) -> None:
    """Each saves its own copy of the chat. The digest's, which comes last, left that out."""
    log: list[str] = []
    finish = asyncio.Event()
    finish.set()
    store, chat = _current_chat(tmp_path)
    bounds: dict[str, Any] = (
        {"run_max_duration": 1.5, "run_consolidation_reserve": 1.0}
        if bound == "cap"
        else {"run_stop_message": LINE, "run_consolidation_reserve": 1.0}
    )
    app, ends = _app(tmp_path, log, finish, agent=_Finishes, **bounds)

    async with _running(app) as (client, run):
        body = {"message": "work", "session_id": chat.id}
        waits = asyncio.create_task(client.post(path, json=body))
        await _until(lambda: "work" in log)
        if bound == "window":
            await client.post("/run/stop")
        await _soon(asyncio.shield(run))
        await _soon(waits)

    kept = ["what the turn had finished"]
    assert log[-2:] == [*kept, DIGEST]
    assert [m.text for m in store.load(chat.id).messages][-2:] == [*kept, f"answer to {DIGEST!r}"]
    assert len(ends) == 1


async def test_the_digest_waits_some_time_for_a_stopped_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It saves a long chat, say, or ends the command that it was running."""
    monkeypatch.setattr(_Finishes, "needs", 1.0)
    log: list[str] = []
    finish = asyncio.Event()
    finish.set()
    _, chat = _current_chat(tmp_path)
    bounds = {"run_max_duration": 4.3, "run_consolidation_reserve": 4.0}
    app, ends = _app(tmp_path, log, finish, agent=_Finishes, **bounds)

    async with _running(app) as (client, run):
        body = {"message": "work", "session_id": chat.id}
        waits = asyncio.create_task(client.post("/chat", json=body))
        await _soon(asyncio.shield(run))
        await _soon(waits)

    assert log == ["work", "work: cancelled", "what the turn had finished", DIGEST]
    assert ends == ["duration_cap"]


async def test_a_cut_while_the_digest_waits_for_a_stopped_turn_starts_no_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The host can cut inside that wait, and no digest turn begins behind it (ADR-0506)."""
    monkeypatch.setattr("zakcode.server.app._STOPPED_TURN_SECONDS", 3600.0)
    monkeypatch.setattr(_Finishes, "needs", 1.0)
    log: list[str] = []
    finish = asyncio.Event()
    finish.set()
    _, chat = _current_chat(tmp_path)
    bounds = {"run_max_duration": 4.3, "run_consolidation_reserve": 4.0}
    app, ends = _app(tmp_path, log, finish, agent=_Finishes, **bounds)

    async with _running(app) as (client, run):
        body = {"message": "work", "session_id": chat.id}
        waits = asyncio.create_task(client.post("/chat", json=body))
        await _until(lambda: "work: cancelled" in log)
        await client.post("/run/cut")
        await _soon(asyncio.shield(run))
        await _soon(waits)

    assert log == ["work", "work: cancelled"]  # no digest turn
    assert ends == []  # the machine takes the process: it is not told to leave


async def test_the_digest_does_not_wait_long_for_a_turn_that_does_not_let_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("zakcode.server.app._STOPPED_TURN_SECONDS", 0.1)
    monkeypatch.setattr(_Finishes, "needs", 1.0)
    log: list[str] = []
    finish = asyncio.Event()
    finish.set()
    _, chat = _current_chat(tmp_path)
    bounds = {"run_max_duration": 0.6, "run_consolidation_reserve": 0.3}
    app, ends = _app(tmp_path, log, finish, agent=_Finishes, **bounds)

    async with _running(app) as (client, run):
        body = {"message": "work", "session_id": chat.id}
        waits = asyncio.create_task(client.post("/chat", json=body))
        await _soon(asyncio.shield(run))
        assert log == ["work", "work: cancelled", DIGEST]  # nothing of the turn is in the chat yet
        assert not waits.done()
        assert ends == ["duration_cap"]
        await _soon(waits)


@pytest.mark.parametrize("reserve", [0.0, 0.4])
async def test_the_wait_for_a_stopped_turn_is_part_of_the_digests_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    reserve: float,
) -> None:
    """The cap is the most that a run takes. Without a reserve there is no digest to wait for."""
    monkeypatch.setattr("zakcode.server.app._STOPPED_TURN_SECONDS", 3600.0)
    monkeypatch.setattr(_Finishes, "needs", 3600.0)
    log: list[str] = []
    finish = asyncio.Event()
    _, chat = _current_chat(tmp_path)
    bounds = {"run_max_duration": 0.8, "run_consolidation_reserve": reserve}
    app, ends = _app(tmp_path, log, finish, agent=_Finishes, **bounds)

    async with _running(app) as (client, run):
        body = {"message": "work", "session_id": chat.id}
        waits = asyncio.create_task(client.post("/chat", json=body))
        await _until(lambda: "work: cancelled" in log)
        monkeypatch.setattr(_Finishes, "needs", 0.0)  # for the digest's own turn
        await _soon(asyncio.shield(run))
        waits.cancel()

    assert log == [
        "work",
        "work: cancelled",
        *([DIGEST, f"{DIGEST}: cancelled"] if reserve else []),
    ]
    assert ends == ["duration_cap"]
    left = [record.args[0] for record in caplog.records if "exceeded its" in record.msg]
    assert left == ([pytest.approx(reserve / 2, abs=0.1)] if reserve else [])


async def test_the_digest_waits_for_no_turn_that_was_stopped_in_another_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_Finishes, "needs", 1.0)
    log: list[str] = []
    finish = asyncio.Event()
    finish.set()
    _current_chat(tmp_path)
    bounds = {"run_max_duration": 4.3, "run_consolidation_reserve": 4.0}
    app, ends = _app(tmp_path, log, finish, agent=_Finishes, **bounds)

    async with _running(app) as (client, run):
        waits = asyncio.create_task(client.post("/chat", json={"message": "work"}))
        await _soon(asyncio.shield(run))
        assert DIGEST in log
        assert ends == ["duration_cap"]
        assert not waits.done()  # it takes a second to let go
        await _soon(waits)


async def test_a_chat_that_was_at_work_when_the_run_was_stopped_may_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no ending configured a stop bounds nothing, as before. The digest waits for no turn
    that nothing has stopped."""
    monkeypatch.setattr("zakcode.server.app._STOPPED_TURN_SECONDS", 3600.0)
    log: list[str] = []
    finish = asyncio.Event()
    finish.set()
    _, chat = _current_chat(tmp_path)
    app, ends = _app(tmp_path, log, finish)

    async with _running(app) as (client, run):
        body = {"message": "work", "session_id": chat.id}
        waits = asyncio.create_task(client.post("/chat", json=body))
        await _until(lambda: log == ["work"])
        await client.post("/run/stop")
        await _soon(asyncio.shield(run))
        await asyncio.sleep(0.1)
        assert not waits.done()
        waits.cancel()

    assert log[:2] == ["work", DIGEST]
    assert ends == ["stopped"]


@pytest.mark.parametrize("how", ["exits", "leaves"])
async def test_a_server_that_goes_on_after_its_run_still_answers(tmp_path: Path, how: str) -> None:
    """Nothing takes a server down that was given no ``on_run_end``, or whose own one failed."""
    log: list[str] = []
    finish = asyncio.Event()
    finish.set()
    app, _ = _app(tmp_path, log, finish, **{how: False})

    async with _running(app) as (client, run):
        await client.post("/run/stop")
        await _soon(asyncio.shield(run))
        answer = await _soon(client.post("/chat", json={"message": LINE}))
        assert answer.status_code == 200

    assert log == [DIGEST, LINE]


@pytest.mark.parametrize("which", ["work", DIGEST])
async def test_a_turn_that_ends_cancelled_by_itself_does_not_take_the_run_with_it(
    tmp_path: Path, which: str
) -> None:
    """As when a library cancels a call of its own. The run's loop took it for its own end: nobody
    read the next message, and nothing ended the server."""

    class Cancels(_Agent):
        async def _turn(self, text: str) -> None:
            self.log.append(text)
            if text == which:
                raise asyncio.CancelledError

    log: list[str] = []
    app, ends = _app(tmp_path, log, asyncio.Event(), agent=Cancels)

    async with _running(app) as (client, run):
        for said in (["work"], ["work", "next"]):
            assert write_say(say_path(tmp_path), said[-1])
            await _until(functools.partial(log.__eq__, said))
        await client.post("/run/stop")
        await _soon(asyncio.shield(run))

    assert log == ["work", "next", DIGEST]
    assert ends == ["stopped"]


@pytest.mark.parametrize("why", ["an open quote", "no way to start it"])
async def test_a_receipt_that_fails_does_not_keep_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, why: str
) -> None:
    """Without the call to ``on_run_end`` the server stays up, and refuses each chat."""
    log: list[str] = []
    finish = asyncio.Event()
    finish.set()
    if why == "an open quote":
        command, says = "/home/o'neil/receipt.sh", "run_end_command failed to start: No closing"
    else:  # as an event loop that knows no child processes answers
        command, says = "receipt.sh", "the run ends without its receipt"
        cannot = AsyncMock(side_effect=NotImplementedError)
        monkeypatch.setattr("zakcode.server.app.create_group_subprocess_exec", cannot)
    app, ends = _app(tmp_path, log, finish, run_end_command=command)

    async with _running(app) as (client, run):
        await client.post("/run/stop")
        await _soon(asyncio.shield(run))

    assert log == [DIGEST]
    assert ends == ["stopped"]
    assert says in caplog.text
