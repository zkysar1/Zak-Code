"""A run that is over starts no new turn (ADR-0465).

When a run has ended, the server writes its digest, hands over the ending and exits. It lets the
requests that are open finish first. A ``POST /chat`` turn that was posted while the digest ran was
one of them, and nothing was left to end it: neither the cap's clock nor the ending's window looks
at a turn any more. So the server stayed up for as long as that turn took.

The turns that a chat starts here end only when something cancels them.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable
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

#: How long a test waits for something that should come at once.
PATIENCE = 5.0
LINE, DIGEST = "wrap up", "sum it up"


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


def _app(
    tmp_path: Path, log: list[str], finish: asyncio.Event, *, exits: bool = True, **settings: Any
) -> tuple[Any, list[str]]:
    ends: list[str] = []

    async def ended(reason: str) -> None:
        ends.append(reason)

    app = create_app(
        settings=Settings(
            default_model="scripted/test",
            context_window=8192,
            workspace_root=tmp_path,
            run_consolidation_message=DIGEST,
            **settings,
        ),
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _Agent(session, log, finish),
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
        answer = await _soon(client.post(path, json={"message": "work"}))
        assert answer.status_code == 503
        assert "the run has ended" in answer.json()["detail"]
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
        waits = asyncio.create_task(client.post(path, json={"message": "work"}))
        await _soon(asyncio.shield(run))
        await _soon(waits)

    assert log == [LINE, "work", "work: cancelled", DIGEST]
    assert ends == ["stopped"]


async def test_a_chat_that_was_at_work_when_the_run_was_stopped_may_finish(tmp_path: Path) -> None:
    """With no ending configured a stop bounds nothing, as before."""
    log: list[str] = []
    finish = asyncio.Event()
    finish.set()
    app, ends = _app(tmp_path, log, finish)

    async with _running(app) as (client, run):
        waits = asyncio.create_task(client.post("/chat", json={"message": "work"}))
        await _until(lambda: log == ["work"])
        await client.post("/run/stop")
        await _soon(asyncio.shield(run))
        await asyncio.sleep(0.1)
        assert not waits.done()
        waits.cancel()

    assert log[:2] == ["work", DIGEST]
    assert ends == ["stopped"]


async def test_a_server_that_goes_on_after_its_run_still_answers(tmp_path: Path) -> None:
    """Nothing takes a server down that was given no ``on_run_end``."""
    log: list[str] = []
    finish = asyncio.Event()
    finish.set()
    app, _ = _app(tmp_path, log, finish, exits=False)

    async with _running(app) as (client, run):
        await client.post("/run/stop")
        await _soon(asyncio.shield(run))
        answer = await _soon(client.post("/chat", json={"message": LINE}))
        assert answer.status_code == 200

    assert log == [DIGEST, LINE]
