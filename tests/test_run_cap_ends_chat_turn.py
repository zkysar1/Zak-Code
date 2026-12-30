"""The run's time cap ends a turn a client posted to ``/chat`` or ``/chat/stream`` (ADR-0446).

A chat turn waits on its own Stop (ADR-0327), not on the workspace interrupt file a say turn
polls, so a cap that raised the file alone left such a turn running: it ran on past the cap, and
the server could not leave while it ran.

Two clocks can notice the cap. The deadline watcher ticks every ``_DEADLINE_WATCH_SECONDS`` while a
turn is in flight. The consumer's beat loop checks between beats, and a chat turn does not park
it as a say turn does, so it can get there first and cancel the watcher. Whichever clock notices
must end the turn, so each is tested alone (the other is slowed past the test) and then both run
at their shipped periods.

Each test runs a turn that ends only when something cancels it. A cap that does not reach it
leaves the request open until the test's own patience lapses, and that fails the test.

A run configured with a digest ends in one more turn, on the current session. A chat turn the cap
stopped on that session can let go of it after the digest turn has taken it, if it takes longer to
stop than the digest waits (ADR-0465), and the last test pins that the session stays the digest
turn's.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncIterator, Awaitable
from pathlib import Path
from typing import Any

import httpx
import pytest

from zakcode.agent.loop import TurnResult
from zakcode.config import Settings
from zakcode.events import AgentDone, AgentEvent
from zakcode.server.app import create_app
from zakcode.session.store import Session, SessionStore
from zakcode.usage import Usage

#: How long a test waits for a request the cap should have ended.
PATIENCE = 6.0
#: A period no test outlives: the clock it slows never ticks.
NEVER = 3600.0

#: (deadline watcher tick, idle beat, run cap), in seconds; None keeps the shipped period. At the
#: shipped periods a 1.2s cap falls between the watcher's ticks (1.0s, 2.0s) and the beat's (1.0s,
#: 1.5s), so the beat loop notices it first, by half a second.
CLOCKS = [
    pytest.param(0.05, NEVER, 0.3, id="watcher-alone"),
    pytest.param(NEVER, 0.05, 0.3, id="beat-loop-alone"),
    pytest.param(None, None, 1.2, id="shipped-periods"),
]


class _Endless:
    """An agent whose turn goes on until it is cancelled; ``log`` records how it went."""

    def __init__(self, session: Session, log: list[str]) -> None:
        self.session = session
        self._log = log

    async def _turn(self) -> None:
        self._log.append("started")
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            self._log.append("cancelled")
            raise

    async def arun_turn(self, user_text: str) -> TurnResult:  # noqa: ARG002
        await self._turn()
        return TurnResult(stop_reason="completed", iterations=1)

    async def astream_turn(
        self,
        user_text: str,
        *,
        written_by: str = "said",  # noqa: ARG002
    ) -> AsyncIterator[AgentEvent]:
        await self._turn()
        yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())


def _capped_app(tmp_path: Path, log: list[str], cap: float) -> Any:
    settings = Settings(
        default_model="scripted/test",
        context_window=8192,
        workspace_root=tmp_path,
        run_max_duration=cap,
    )
    return create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _Endless(session, log),
    )


def _set_periods(monkeypatch: pytest.MonkeyPatch, watch: float | None, beat: float | None) -> None:
    if watch is not None:
        monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", watch)
    if beat is not None:
        monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", beat)


async def _answered(request: Awaitable[httpx.Response], cap: float) -> httpx.Response:
    try:
        return await asyncio.wait_for(request, PATIENCE)
    except TimeoutError:
        pytest.fail(f"the request was still open {PATIENCE:.0f}s into a run capped at {cap}s")


def _post_into_capped_run(
    app: Any, path: str, cap: float, *, run_ends_itself: bool
) -> tuple[httpx.Response, float]:
    """Post one turn to ``path`` in a run that has just started; return its answer and its time."""

    async def scenario() -> tuple[httpx.Response, float]:
        consumer = asyncio.create_task(app.state.consume_say_loop())  # the run's clock starts here
        started = time.monotonic()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await _answered(client.post(path, json={"message": "work"}), cap)
        elapsed = time.monotonic() - started
        if run_ends_itself:
            await asyncio.wait_for(consumer, PATIENCE)  # the run ends once its turn has
        else:
            consumer.cancel()  # its beat is slowed past the test, so it has nothing left to end
            with contextlib.suppress(asyncio.CancelledError):
                await consumer
        return response, elapsed

    return asyncio.run(scenario())


@pytest.mark.parametrize(("watch", "beat", "cap"), CLOCKS)
def test_the_cap_ends_a_chat_turn_that_is_still_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    watch: float | None,
    beat: float | None,
    cap: float,
) -> None:
    """``POST /chat`` answers ``interrupted`` soon after the cap, and its turn is cancelled."""
    _set_periods(monkeypatch, watch, beat)
    log: list[str] = []

    response, elapsed = _post_into_capped_run(
        _capped_app(tmp_path, log, cap), "/chat", cap, run_ends_itself=beat != NEVER
    )

    assert (response.status_code, response.json()["stop_reason"]) == (200, "interrupted")
    assert log == ["started", "cancelled"]  # the turn was ended, not left running
    assert elapsed < cap + 2.0, f"a {cap}s cap, and the request ended after {elapsed:.1f}s"


@pytest.mark.parametrize(("watch", "beat", "cap"), CLOCKS)
def test_the_cap_ends_a_streamed_chat_turn_that_is_still_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    watch: float | None,
    beat: float | None,
    cap: float,
) -> None:
    """``POST /chat/stream`` ends on the frame a stopped turn ends on, and its turn is cancelled."""
    _set_periods(monkeypatch, watch, beat)
    log: list[str] = []

    response, elapsed = _post_into_capped_run(
        _capped_app(tmp_path, log, cap), "/chat/stream", cap, run_ends_itself=beat != NEVER
    )

    frames = [
        json.loads(line[len("data:") :].strip())
        for line in response.text.splitlines()
        if line.startswith("data:")
    ]
    assert frames == [{"event": "status", "message": "interrupted"}]
    assert log == ["started", "cancelled"]
    assert elapsed < cap + 2.0, f"a {cap}s cap, and the stream ended after {elapsed:.1f}s"


#: The line the run asks its last turn to answer, so that the run ends in a digest.
DIGEST_LINE = "write the digest"


async def _digest_turn_started(log: list[str]) -> None:
    """Wait until the digest turn has started: the chat turn's start and its own are in ``log``."""
    while log.count("started") < 2:
        await asyncio.sleep(0.01)


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_a_chat_turn_the_cap_stopped_leaves_the_digest_turns_session_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """The session stays the digest turn's after the chat turn the cap stopped on it lets go.

    Here the digest does not wait for it, as if the stopped chat turn took longer than that to
    unwind. A chat turn that let go of the session unconditionally took the digest turn's
    reservation with it: a chat named on the session was then accepted, and ``POST /interrupt``
    found no turn to stop.
    """
    _set_periods(monkeypatch, NEVER, 0.05)  # so the loop alone ends the run
    monkeypatch.setattr("zakcode.server.app._STOPPED_TURN_SECONDS", 0.0)
    turn_cap, digest_reserve = 0.3, 5.7  # turns end 0.3s in, and the digest turn has the rest
    log: list[str] = []
    store = SessionStore(base_dir=tmp_path / "sessions")
    chat_session = Session(cwd=str(tmp_path), model="scripted/test")
    store.save(chat_session)
    (tmp_path / ".current-session").write_text(chat_session.id + "\n", encoding="utf-8")
    app = create_app(
        settings=Settings(
            default_model="scripted/test",
            context_window=8192,
            workspace_root=tmp_path,
            run_max_duration=turn_cap + digest_reserve,
            run_consolidation_message=DIGEST_LINE,
            run_consolidation_reserve=digest_reserve,
        ),
        store=store,
        agent_factory=lambda session, model, prompter: _Endless(session, log),
    )

    async def scenario() -> None:
        consumer = asyncio.create_task(app.state.consume_say_loop())
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            body = {"message": "work", "session_id": chat_session.id}
            stopped_chat = await _answered(client.post(path, json=body), turn_cap)
            assert "interrupted" in stopped_chat.text
            await asyncio.wait_for(_digest_turn_started(log), PATIENCE)

            again = asyncio.ensure_future(client.post("/chat", json={**body, "message": "again"}))
            done, _ = await asyncio.wait({again}, timeout=2.0)
            if not done:
                again.cancel()
                pytest.fail("a chat was accepted on the session while the digest turn held it")
            assert again.result().status_code == 409

            interrupt = await client.post("/interrupt", json={"session_id": chat_session.id})
            assert interrupt.json() == {"requested": True}  # the digest turn's Stop is the one held
            await asyncio.wait_for(consumer, PATIENCE)  # it ended the digest turn, and the run

    asyncio.run(scenario())
    assert log.count("cancelled") == 2  # the chat turn, and the digest turn
