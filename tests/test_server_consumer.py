"""The serve-side reactive say consumer — the web convergence's turn-runner.

The web page (and every other surface) is a pure viewer + say-writer: input
reaches the agent ONLY through the workspace say inbox, and the SERVER runs the
turn. These tests exercise the consumer beat through the ``app.state.consume_one_say``
seam (httpx's ASGITransport does not run lifespan events, so the background loop
never starts here — each test drives exactly the beats it means to).

Covers: a say becomes a turn on the workspace's current session (marker written,
session saved, inbox consumed exactly once); an idle inbox is a no-op beat; a beat
yields while a turn is in flight; ``POST /interrupt`` writes the contract's
interrupt file (naming a chat, only while a say turn runs on it); the
``GET /sessions/current`` join flow the web page boots through;
and — against a REAL loopback uvicorn server, where the lifespan actually starts
the background loop — the full path the web page rides: POST /say → the consumer
runs the turn → a late-joining ``?full=1`` watcher replays ``user_message`` +
AgentEvents. (The live server is mandatory for any watch-stream read: the SSE
parks after replay and in-process transports buffer the whole body — see
test_server_watch.py.)
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import socket
import sys
import threading
import time
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import uvicorn

from tests.test_run_ending_holds_world_input import _Home, _Mind, _until
from zakcode.agent.loop import TurnResult
from zakcode.config import Settings
from zakcode.events import AgentDone, AgentEvent, AgentTextDelta
from zakcode.messages import Message
from zakcode.providers.base import QuotaExhausted
from zakcode.server.app import (
    IDLE_NUDGE_LINE,
    IDLE_URGENT_LINE,
    NUDGE_FRAME,
    OBSERVATION_FRAME,
    create_app,
)
from zakcode.session.observation_inbox import stage_urgent, urgent_path
from zakcode.session.say_inbox import (
    interrupt_path,
    nudge_path,
    say_path,
    write_nudge,
    write_say,
)
from zakcode.session.store import Session, SessionStore
from zakcode.usage import Usage
from zakcode.wakeup import LOOP_SENTINEL, LOOP_WAKE_NOTE, Wakeup, fired_line


class _FakeAgent:
    """Instant scripted turn: records the user text, emits one delta + done."""

    def __init__(self, session: Session, gate: asyncio.Event | None = None) -> None:
        self.session = session
        self._gate = gate

    async def astream_turn(
        self, user_text: str, *, written_by: str = "said"
    ) -> AsyncIterator[AgentEvent]:
        self.session.add_message(Message.user(user_text))
        if self._gate is not None:
            await self._gate.wait()
        self.session.add_message(Message.assistant_text("ok"))
        yield AgentTextDelta(text="ok")
        yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())


def _build(
    tmp_path: Path,
    gate: asyncio.Event | None = None,
    **settings: Any,
) -> tuple[Any, SessionStore]:
    app_settings = Settings(
        default_model="scripted/test",
        context_window=8192,
        workspace_root=tmp_path,
        **settings,
    )
    store = SessionStore(base_dir=tmp_path / "sessions")
    app = create_app(
        settings=app_settings,
        store=store,
        agent_factory=lambda session, model, prompter: _FakeAgent(session, gate),
    )
    return app, store


def test_say_becomes_a_turn_on_the_current_session(tmp_path: Path) -> None:
    """One say → one server-run turn: marker written, session saved, slot consumed."""
    app, store = _build(tmp_path)
    assert write_say(say_path(tmp_path), "hello there")

    ran = asyncio.run(app.state.consume_one_say())
    assert ran is True
    assert not say_path(tmp_path).exists()  # consumed exactly once

    marker = (tmp_path / ".current-session").read_text(encoding="utf-8").strip()
    session = store.load(marker)
    assert [m.role for m in session.messages] == ["user", "assistant"]


def test_idle_inbox_is_a_noop_beat(tmp_path: Path) -> None:
    app, _ = _build(tmp_path)
    assert asyncio.run(app.state.consume_one_say()) is False
    assert not (tmp_path / ".current-session").exists()  # no phantom session


def test_a_queued_nudge_starts_a_turn_on_an_idle_inbox(tmp_path: Path) -> None:
    """A nudge posted to an IDLE sidecar starts a turn within one beat.

    The say inbox used to be the only turn trigger and ``.nudge`` is consumed only from
    inside a turn, so a viewer suggestion sent to an idle vessel waited for a say that
    might never arrive.
    """
    app, store = _build(tmp_path)
    (tmp_path / ".nudge").write_text("the ruined tower\n", encoding="utf-8")

    assert asyncio.run(app.state.consume_one_say()) is True  # ONE beat, no say needed
    assert not (tmp_path / ".nudge").exists()  # consumed exactly once

    marker = (tmp_path / ".current-session").read_text(encoding="utf-8").strip()
    session = store.load(marker)
    assert [m.role for m in session.messages] == ["user", "assistant"]


def test_a_nudge_only_turn_frames_the_nudge_and_never_becomes_its_message(
    tmp_path: Path,
) -> None:
    """The nudge rides as PREAMBLE; the harness's own line is the turn's message.

    /nudge's contract is that a suggestion is "folded into the next turn's preamble,
    NEVER sent as a chat message". The agent therefore receives frame-then-line, and the
    text handed to ``_run_turn_for_say`` — which is also what becomes the ``user_message``
    watch marker every viewer sees — is the harness line ALONE. Reusing the say
    composition with an empty say would have made the frame itself the whole message.
    """
    app, store = _build(tmp_path)
    (tmp_path / ".nudge").write_text("the ruined tower\n", encoding="utf-8")

    assert asyncio.run(app.state.consume_one_say()) is True

    marker = (tmp_path / ".current-session").read_text(encoding="utf-8").strip()
    delivered = store.load(marker).messages[0].blocks[0].text
    assert delivered == NUDGE_FRAME.format(text="the ruined tower") + IDLE_NUDGE_LINE
    assert delivered.endswith(IDLE_NUDGE_LINE)  # the line is the BODY, not the preamble
    assert "suggestion, not an instruction" in delivered  # framing survived intact


def test_a_nudge_starts_exactly_one_turn(tmp_path: Path) -> None:
    """Read-then-delete is inherited from ``_take_nudge``, not re-implemented: the beat
    after a nudge-only turn is a no-op again, so one suggestion cannot drive a loop."""
    app, _ = _build(tmp_path)
    (tmp_path / ".nudge").write_text("look north\n", encoding="utf-8")

    assert asyncio.run(app.state.consume_one_say()) is True
    assert asyncio.run(app.state.consume_one_say()) is False  # slot empty, back to idle


@pytest.mark.parametrize("slot_kind", ["blank", "byte-order mark", "directory", "utf-16"])
def test_a_slot_with_no_readable_nudge_starts_no_turn(tmp_path: Path, slot_kind: str) -> None:
    """A beat starts a paid turn, so a slot that would deliver nothing must not start one.

    Nothing removes a directory or a file that is not UTF-8, so answering "pending" for
    either would start a turn on every beat.
    """
    app, _ = _build(tmp_path)
    slot = tmp_path / ".nudge"
    if slot_kind == "directory":
        slot.mkdir()
    elif slot_kind == "blank":
        slot.write_text(" \n", encoding="utf-8")
    elif slot_kind == "byte-order mark":
        slot.write_text("\n", encoding="utf-8-sig")
    else:
        slot.write_text("look north\n", encoding="utf-16")

    for _beat in range(3):
        assert asyncio.run(app.state.consume_one_say()) is False
    assert not (tmp_path / ".current-session").exists()  # no turn, no session


def test_a_say_still_wins_and_keeps_the_nudge_as_its_preamble(tmp_path: Path) -> None:
    """The pre-existing say path is unchanged: when BOTH are queued the say is the turn's
    message and the nudge is folded in front of it, exactly as before the fix."""
    app, store = _build(tmp_path)
    (tmp_path / ".nudge").write_text("the ruined tower\n", encoding="utf-8")
    assert write_say(say_path(tmp_path), "hello there")

    assert asyncio.run(app.state.consume_one_say()) is True

    marker = (tmp_path / ".current-session").read_text(encoding="utf-8").strip()
    delivered = store.load(marker).messages[0].blocks[0].text
    assert delivered == NUDGE_FRAME.format(text="the ruined tower") + "hello there"
    assert IDLE_NUDGE_LINE not in delivered  # the harness line is for the NO-say case only


def test_beat_yields_while_a_turn_is_in_flight(tmp_path: Path) -> None:
    """The single-turn discipline: a say arriving mid-turn WAITS (stays queued in
    the slot) instead of racing a second concurrent turn."""
    gate = asyncio.Event()
    app, _ = _build(tmp_path, gate)

    async def go() -> tuple[bool, bool]:
        assert write_say(say_path(tmp_path), "first")
        first = asyncio.create_task(app.state.consume_one_say())
        await asyncio.sleep(0.05)  # first turn is now blocked on the gate
        assert write_say(say_path(tmp_path), "second")
        skipped = await app.state.consume_one_say()
        gate.set()
        return await first, skipped

    ran_first, skipped = asyncio.run(go())
    assert ran_first is True
    assert skipped is False
    assert say_path(tmp_path).read_text(encoding="utf-8").strip() == "second"  # still queued


def test_interrupt_route_writes_the_contract_file(tmp_path: Path) -> None:
    app, _ = _build(tmp_path)

    async def go() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post("/interrupt")

    resp = asyncio.run(go())
    assert resp.status_code == 200
    assert resp.json() == {"requested": True}
    assert interrupt_path(tmp_path).exists()


def test_stop_ends_a_say_turn_when_it_names_that_turns_chat(tmp_path: Path) -> None:
    """The page's Stop names the chat on screen (ADR-0327), and a say turn on that chat ends where
    it waits, through its own Stop (ADR-0336). Stop naming another chat, which runs no turn,
    writes nothing, and the say turn goes on."""
    started = asyncio.Event()

    class _Waits:
        def __init__(self, session: Session) -> None:
            self.session = session

        async def astream_turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
            self.session.add_message(Message.user(user_text))
            started.set()
            await asyncio.sleep(3600)
            yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())

    settings = Settings(default_model="scripted/test", context_window=8192, workspace_root=tmp_path)
    app = create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _Waits(session),
    )
    assert write_say(say_path(tmp_path), "deploy it")

    async def go() -> tuple[Any, bool, bool, Any, bool]:
        turn = asyncio.create_task(app.state.consume_one_say())
        await asyncio.wait_for(started.wait(), timeout=5)
        sid = (tmp_path / ".current-session").read_text(encoding="utf-8").strip()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            elsewhere = (await client.post("/interrupt", json={"session_id": "another"})).json()
            await asyncio.sleep(0.7)  # two of the say turn's 0.3 s looks at the file
            ran_on, signalled = not turn.done(), interrupt_path(tmp_path).exists()
            stop = (await client.post("/interrupt", json={"session_id": sid})).json()
        return elsewhere, ran_on, signalled, stop, await asyncio.wait_for(turn, timeout=5)

    elsewhere, ran_on, signalled, stop, ran = asyncio.run(go())
    assert elsewhere == {"requested": False}
    assert ran_on and not signalled  # Stop on another chat left the say turn alone
    assert stop == {"requested": True}
    assert ran is True  # the say turn ended
    assert not interrupt_path(tmp_path).exists()  # its watcher took the signal


def test_stop_reaches_a_say_turn_without_the_workspace_interrupt_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A say turn was stopped through the workspace's interrupt file, which every process serving
    the workspace polls: one that took the file first lost the page's Stop, and the turn ran on
    until its provider gave up, fifteen minutes on an outage (ADR-0336). Here the file never
    lands, as one taken the instant it does, and Stop naming the chat still ends the turn. The
    turn's Stop goes with it: a Stop after the turn ended finds no turn to reach."""
    started = asyncio.Event()
    written: list[Path] = []
    monkeypatch.setattr("zakcode.server.app.request_interrupt", written.append)

    class _Waits:
        def __init__(self, session: Session) -> None:
            self.session = session

        async def astream_turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
            self.session.add_message(Message.user(user_text))
            started.set()
            await asyncio.sleep(3600)
            yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())

    settings = Settings(default_model="scripted/test", context_window=8192, workspace_root=tmp_path)
    app = create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _Waits(session),
    )
    assert write_say(say_path(tmp_path), "deploy it")

    async def go() -> tuple[Any, bool, Any]:
        turn = asyncio.create_task(app.state.consume_one_say())
        await asyncio.wait_for(started.wait(), timeout=5)
        sid = (tmp_path / ".current-session").read_text(encoding="utf-8").strip()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            stop = (await client.post("/interrupt", json={"session_id": sid})).json()
            ran = await asyncio.wait_for(turn, timeout=5)
            after = (await client.post("/interrupt", json={"session_id": sid})).json()
        return stop, ran, after

    stop, ran, after = asyncio.run(go())
    assert stop == {"requested": True}
    assert ran is True  # the say turn ended
    assert written == []  # through its own Stop: the file was not asked for
    assert after == {"requested": False}  # no turn left to reach


def test_a_switch_refused_while_a_say_turn_runs_names_the_active_chat(tmp_path: Path) -> None:
    """The page asks to make a chat active from whichever chat it shows, most often not the one
    running the turn, and the refusal said the turn was running "in this chat"."""
    started = asyncio.Event()

    class _Waits:
        def __init__(self, session: Session) -> None:
            self.session = session

        async def astream_turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
            self.session.add_message(Message.user(user_text))
            started.set()
            await asyncio.sleep(3600)
            yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())

    settings = Settings(default_model="scripted/test", context_window=8192, workspace_root=tmp_path)
    app = create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _Waits(session),
    )
    assert write_say(say_path(tmp_path), "deploy it")

    async def go() -> httpx.Response:
        turn = asyncio.create_task(app.state.consume_one_say())
        await asyncio.wait_for(started.wait(), timeout=5)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            refused = await client.put("/sessions/current", json={"session_id": None})
        turn.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await turn
        return refused

    refused = asyncio.run(go())
    assert refused.status_code == 409
    assert refused.json()["detail"] == (
        "a turn is running in the active chat; stop it or let it finish, then switch"
    )


def test_a_switch_refused_while_a_chat_turn_runs_in_another_chat_names_another_chat(
    tmp_path: Path,
) -> None:
    """A turn driven through POST /chat can run in a chat that is not the active one, and the
    refusal must not send the person to the active chat to stop it."""
    started, release = asyncio.Event(), asyncio.Event()

    class _Blocks:
        def __init__(self, session: Session) -> None:
            self.session = session

        async def arun_turn(self, user_text: str) -> TurnResult:  # noqa: ARG002
            started.set()
            await release.wait()
            return TurnResult(stop_reason="completed", iterations=1)

    settings = Settings(default_model="scripted/test", context_window=8192, workspace_root=tmp_path)
    app = create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _Blocks(session),
    )

    async def go() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post("/sessions")  # the first chat is the active one
            other = (await client.post("/sessions")).json()["id"]
            turn = asyncio.create_task(
                client.post("/chat", json={"message": "a", "session_id": other})
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            refused = await client.put("/sessions/current", json={"session_id": other})
            release.set()
            assert (await turn).status_code == 200
        return refused

    refused = asyncio.run(go())
    assert refused.status_code == 409
    assert refused.json()["detail"] == (
        "a turn is running in another chat; stop it or let it finish, then switch"
    )


def test_sessions_current_join_flow(tmp_path: Path) -> None:
    """The web page's boot: 404 with no marker → create (writes the marker) →
    ``/sessions/current`` returns the same session thereafter."""
    app, _ = _build(tmp_path)

    async def go() -> tuple[int, str, str]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            missing = await client.get("/sessions/current")
            created = await client.post("/sessions", json={})
            current = await client.get("/sessions/current")
            assert current.status_code == 200
            return missing.status_code, created.json()["id"], current.json()["id"]

    missing_status, created_id, current_id = asyncio.run(go())
    assert missing_status == 404
    assert created_id == current_id
    marker = (tmp_path / ".current-session").read_text(encoding="utf-8").strip()
    assert marker == created_id


# ── the real thing: live server, background loop ON, a watcher on ?full=1 ────────


class _LiveServer:
    """Loopback uvicorn in a daemon thread (copied per test_server_watch.py precedent)."""

    def __init__(self, app: Any) -> None:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        self.port = int(s.getsockname()[1])
        s.close()
        config = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self) -> str:
        self._thread.start()
        deadline = time.monotonic() + 10.0
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("uvicorn did not start within 10s")
            time.sleep(0.02)
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc: object) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10.0)


async def test_web_page_path_say_to_full_watch(tmp_path: Path) -> None:
    """The exact path the served web page rides, end to end: POST /say → the
    lifespan-started consumer runs the turn → GET /sessions/current resolves →
    a late-joining ``?full=1`` watcher replays the ``user_message`` marker and
    the turn's AgentEvents in order."""
    app, _ = _build(tmp_path)  # under a real server the lifespan starts the consumer
    with _LiveServer(app) as base_url:
        timeout = httpx.Timeout(10.0, read=5.0)
        async with httpx.AsyncClient(base_url=base_url, timeout=timeout) as ac:
            resp = await ac.post("/say", json={"text": "hello there"})
            assert resp.status_code in (200, 202)

            sid = None
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                current = await ac.get("/sessions/current")
                if current.status_code == 200:
                    sid = current.json()["id"]
                    break
                await asyncio.sleep(0.05)
            assert sid is not None, "consumer never minted the current session"

            frames: list[dict[str, Any]] = []
            async with ac.stream("GET", f"/watch/{sid}?full=1") as watch:
                assert watch.status_code == 200
                async for line in watch.aiter_lines():
                    if line.startswith("data:"):
                        frames.append(json.loads(line[len("data:") :].strip()))
                        if any(f.get("event") == "done" for f in frames):
                            break

    # Every frame carries the moment it was published (ADR-0219), in publish order: the
    # page times calls and stamps turns from these, so a replay keeps the turn's own time.
    stamps = [f.pop("at") for f in frames]
    assert all(isinstance(at, float) for at in stamps)
    assert stamps == sorted(stamps)
    assert frames[0]["event"] == "user_message"
    assert frames[0]["text"] == "hello there"
    # Exactly once: the say produces ONE user row on the bus (the double-publish
    # class the retired driver-era e2e guarded — same claim, new turn-runner).
    assert sum(1 for f in frames if f.get("event") == "user_message") == 1
    assert {"event": "text", "text": "ok"} in frames
    assert frames[-1]["event"] == "done"


async def test_a_chat_stream_turn_puts_the_users_line_on_the_watch_bus_too(tmp_path: Path) -> None:
    """The terminal's server mode runs its turns over POST /chat/stream, not the say inbox, and
    a watcher of that chat sees the same frames a say's turn gives it: the user's line first,
    exactly once, then the turn (ADR-0325). The page drew such a turn as a reply with no
    question, and a reopened page could not find where the turn began."""
    app, _ = _build(tmp_path)
    with _LiveServer(app) as base_url:
        timeout = httpx.Timeout(10.0, read=5.0)
        async with httpx.AsyncClient(base_url=base_url, timeout=timeout) as ac:
            sid = (await ac.post("/sessions")).json()["id"]
            body = {"message": "hello there", "session_id": sid}
            async with ac.stream("POST", "/chat/stream", json=body) as turn:
                assert turn.status_code == 200
                async for _ in turn.aiter_lines():
                    pass  # the turn-driver's own stream; the watch below is the claim

            frames: list[dict[str, Any]] = []
            async with ac.stream("GET", f"/watch/{sid}?full=1") as watch:
                assert watch.status_code == 200
                async for line in watch.aiter_lines():
                    if line.startswith("data:"):
                        frames.append(json.loads(line[len("data:") :].strip()))
                        if any(f.get("event") == "done" for f in frames):
                            break

    stamps = [f.pop("at") for f in frames]
    assert stamps == sorted(stamps)
    assert frames[0]["event"] == "user_message"
    assert frames[0]["text"] == "hello there"
    assert sum(1 for f in frames if f.get("event") == "user_message") == 1
    assert {"event": "text", "text": "ok"} in frames
    assert frames[-1]["event"] == "done"


@pytest.mark.parametrize("lands", ["before its done", "after its done"])
async def test_a_stop_ends_a_say_turn_once(tmp_path: Path, lands: str) -> None:
    """The page's Stop ends a say turn with an "interrupted" status where the turn stood. One
    that lands after the turn's own done frame, while the turn saves, stops nothing: the done
    frame ended that turn, and an "interrupted" after it was drawn as a second end."""
    reached = threading.Event()

    class _Saves:
        def __init__(self, session: Session) -> None:
            self.session = session

        async def astream_turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
            self.session.add_message(Message.user(user_text))
            yield AgentTextDelta(text="partial")
            if lands == "after its done":
                yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())
            reached.set()
            await asyncio.sleep(1.0)  # still writing, or saving once its done frame is out
            if lands == "before its done":
                yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())

    settings = Settings(default_model="scripted/test", context_window=8192, workspace_root=tmp_path)
    app = create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _Saves(session),
    )
    with _LiveServer(app) as base_url:
        async with httpx.AsyncClient(base_url=base_url, timeout=httpx.Timeout(10.0)) as ac:
            assert (await ac.post("/say", json={"text": "deploy it"})).status_code in (200, 202)
            assert await asyncio.to_thread(reached.wait, 10.0)
            sid = (await ac.get("/sessions/current")).json()["id"]
            stop = await ac.post("/interrupt", json={"session_id": sid})
            assert stop.json() == {"requested": True}
            deadline = time.monotonic() + 10.0
            while (await ac.get(f"/sessions/{sid}/transcript")).json()["running"]:
                assert time.monotonic() < deadline, "the turn never ended"
                await asyncio.sleep(0.05)
            frames: list[dict[str, Any]] = []
            async with ac.stream("GET", f"/watch/{sid}?full=1") as watch:
                lines = watch.aiter_lines()
                with contextlib.suppress(TimeoutError):  # the replay is drawn; the watch waits on
                    while True:
                        async with asyncio.timeout(1.0):
                            line = await anext(lines)
                        if line.startswith("data:"):
                            frames.append(json.loads(line[len("data:") :].strip()))

    assert [f["event"] for f in frames[:2]] == ["user_message", "text"]
    ends = [f["message"] if f["event"] == "status" else f["event"] for f in frames[2:]]
    assert ends == (["interrupted"] if lands == "before its done" else ["done"])


def test_current_session_heals_a_dangling_marker(tmp_path: Path) -> None:
    """A marker naming a deleted session must be removed on the 404 (fresh-eyes F-2):
    POST /sessions refuses to overwrite an existing marker, so without the heal the
    page binds to a session the consumer never runs."""
    app, _ = _build(tmp_path)
    (tmp_path / ".current-session").write_text("deadbeef" * 4 + "\n", encoding="utf-8")

    async def go() -> tuple[int, str]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            missing = await client.get("/sessions/current")
            assert not (tmp_path / ".current-session").exists()  # marker healed
            created = await client.post("/sessions", json={})
            return missing.status_code, created.json()["id"]

    missing_status, created_id = asyncio.run(go())
    assert missing_status == 404
    # The follow-up create now adopts the marker, reconverging page and consumer.
    assert (tmp_path / ".current-session").read_text(encoding="utf-8").strip() == created_id


async def test_prestream_failure_publishes_terminal_done(tmp_path: Path) -> None:
    """A turn that dies before streaming (agent factory raise) must still end with a
    terminal frame on the bus, or every watcher sticks on 'thinking…' (fresh-eyes F-3)."""
    settings = Settings(default_model="scripted/test", context_window=8192, workspace_root=tmp_path)
    store = SessionStore(base_dir=tmp_path / "sessions")

    def raising_factory(session: Session, model: object, prompter: object) -> _FakeAgent:
        raise RuntimeError("provider misconfigured")

    app = create_app(settings=settings, store=store, agent_factory=raising_factory)
    with _LiveServer(app) as base_url:
        timeout = httpx.Timeout(10.0, read=5.0)
        async with httpx.AsyncClient(base_url=base_url, timeout=timeout) as ac:
            resp = await ac.post("/say", json={"text": "hello?"})
            assert resp.status_code in (200, 202)
            sid = None
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                current = await ac.get("/sessions/current")
                if current.status_code == 200:
                    sid = current.json()["id"]
                    break
                await asyncio.sleep(0.05)
            assert sid is not None

            frames: list[dict[str, Any]] = []
            async with ac.stream("GET", f"/watch/{sid}?full=1") as watch:
                assert watch.status_code == 200
                async for line in watch.aiter_lines():
                    if line.startswith("data:"):
                        frames.append(json.loads(line[len("data:") :].strip()))
                        if frames[-1].get("event") == "done":
                            break

    assert frames[0]["event"] == "user_message"
    done = frames[-1]
    assert done["event"] == "done"
    assert done["stop_reason"] == "provider_error"
    assert done["degraded"] is True


# ── bounded runs (ADR-0039) ──────────────────────────────────────────────────
# A run is one served process. The cap stops the turn loop; the reserve is carved
# OUT of the cap so the digest turn still has clock left; `on_run_end` reports how
# the run ended so the caller can bring the vessel down. These drive the loop
# directly through the `consume_say_loop` / `start_consumer` / `stop_consumer`
# seams — no server, no lifespan, real (small) durations.


class _TimingAgent:
    """Scripted turn that records what it was asked and how far into the run."""

    def __init__(self, session: Session, seen: list[tuple[str, float]], t0: float) -> None:
        self.session = session
        self._seen = seen
        self._t0 = t0

    async def astream_turn(
        self, user_text: str, *, written_by: str = "said"
    ) -> AsyncIterator[AgentEvent]:
        self._seen.append((user_text, time.monotonic() - self._t0))
        self.session.add_message(Message.user(user_text))
        self.session.add_message(Message.assistant_text("ok"))
        yield AgentTextDelta(text="ok")
        yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())


def _build_bounded(
    tmp_path: Path,
    *,
    max_duration: float | None = None,
    reserve: float = 0.0,
    message: str | None = None,
    run_end_command: str | None = None,
    idle_timeout: float | None = None,
    stop_message: str | None = None,
) -> tuple[Any, list[tuple[str, float]], list[str], float]:
    """An app whose run is bounded; returns (app, turns_seen, endings, t0)."""
    t0 = time.monotonic()
    seen: list[tuple[str, float]] = []
    endings: list[str] = []
    settings = Settings(
        default_model="scripted/test",
        context_window=8192,
        workspace_root=tmp_path,
        run_max_duration=max_duration,
        run_consolidation_reserve=reserve,
        run_consolidation_message=message,
        run_end_command=run_end_command,
        run_idle_timeout=idle_timeout,
        run_stop_message=stop_message,
    )

    async def _on_run_end(reason: str) -> None:
        endings.append(reason)

    app = create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _TimingAgent(session, seen, t0),
        on_run_end=_on_run_end,
    )
    return app, seen, endings, t0


# ── the idle bound: the ABANDONED run, which the cap cannot reach ────────────
# `run_max_duration` is a patience cap anchored once at run start; `run_idle_timeout`
# is a liveness clock re-stamped on every consumed say. A member who walks away
# mid-conversation trips the second and never the first, and on an UNCAPPED run the
# second is the only bound there is.


def test_idle_timeout_ends_the_run_and_names_the_reason(tmp_path: Path) -> None:
    """Nobody says anything; the run stops itself and the ending is named `idle`."""
    app, seen, endings, _t0 = _build_bounded(tmp_path, idle_timeout=0.3)

    asyncio.run(app.state.consume_say_loop())  # returns only because the window closed

    assert endings == ["idle"]
    assert seen == []  # it really did idle — no turn ran


def test_idle_bound_holds_on_an_uncapped_run(tmp_path: Path) -> None:
    """The run that most needs an idle bound is the one with no cap behind it.

    `_arm_run_deadlines` returns EARLY when `run_max_duration` is None, so a stamp
    written after that branch would never be written for exactly this run — and the
    unbounded case is the one where nothing else would ever end it.
    """
    app, _seen, endings, _t0 = _build_bounded(tmp_path, max_duration=None, idle_timeout=0.3)

    asyncio.run(app.state.consume_say_loop())

    assert endings == ["idle"]


def test_a_consumed_say_refreshes_the_idle_window(tmp_path: Path) -> None:
    """The stamp MOVES. Without the re-stamp this run ends while it is being used.

    A feeder writes a say every 0.25s for ~1.2s against a 0.6s window. If the stamp
    stayed at run start the loop would stop at ~0.6s, mid-conversation, with at most
    one turn behind it. Surviving past that is only possible if each consumed say
    pushed the window out.
    """
    app, seen, endings, _t0 = _build_bounded(tmp_path, max_duration=None, idle_timeout=0.6)
    say_file = say_path(tmp_path)

    async def _drive() -> None:
        async def _feed() -> None:
            deadline = time.monotonic() + 1.2
            while time.monotonic() < deadline:
                write_say(say_file, "still here")
                await asyncio.sleep(0.25)

        feeder = asyncio.create_task(_feed())
        try:
            await app.state.consume_say_loop()
        finally:
            feeder.cancel()

    started = time.monotonic()
    asyncio.run(_drive())
    elapsed = time.monotonic() - started

    assert endings == ["idle"]  # it did stop — once the saying actually stopped
    assert elapsed > 1.2, f"run ended after {elapsed:.2f}s — the window never moved"
    assert len(seen) >= 2, f"only {len(seen)} turn(s) ran — the says were not consumed"


def test_duration_cap_outranks_the_idle_window(tmp_path: Path) -> None:
    """Both trip on the same beat; the ending is the ceiling the customer was quoted."""
    app, _seen, endings, _t0 = _build_bounded(tmp_path, max_duration=0.3, idle_timeout=0.3)

    asyncio.run(app.state.consume_say_loop())

    assert endings == ["duration_cap"]


def test_an_open_ending_window_logs_the_idle_ending_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The window the idle bound opens lasts many beats; the bound speaks once.

    The ending line is queued, not said by anyone, so the liveness stamp does not move while the
    window is open, and a check that ran again on every beat logged the same line each time.
    """
    # Short beats, so the window holds many of them even on a slow machine.
    monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", 0.05)
    app, _seen, endings, _t0 = _build_bounded(
        tmp_path, reserve=1.2, idle_timeout=0.2, stop_message="wrap up now"
    )
    caplog.set_level("INFO", logger="zakcode.server")

    asyncio.run(app.state.consume_say_loop())

    assert endings == ["idle"]
    said = [r.getMessage() for r in caplog.records if r.getMessage().startswith("no say in ")]
    assert len(said) == 1, said


def test_the_caps_open_ending_keeps_its_name_when_the_idle_window_trips_too(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Both trip on the same beat and the cap opens a window: the run still ends as
    `duration_cap`, and the idle bound neither renames it nor logs."""
    app, _seen, endings, _t0 = _build_bounded(
        tmp_path, max_duration=2.0, reserve=1.5, idle_timeout=0.5, stop_message="wrap up now"
    )
    caplog.set_level("INFO", logger="zakcode.server")

    asyncio.run(app.state.consume_say_loop())

    assert endings == ["duration_cap"]
    assert not [r for r in caplog.records if r.getMessage().startswith("no say in ")]


def test_duration_cap_ends_the_run_and_names_the_reason(tmp_path: Path) -> None:
    """The cap fires on its own — no say, no stop, nobody watching."""
    app, _seen, endings, _t0 = _build_bounded(tmp_path, max_duration=0.3)

    asyncio.run(app.state.consume_say_loop())  # returns only because the cap fired

    assert endings == ["duration_cap"]


def test_cap_hit_still_consolidates(tmp_path: Path) -> None:
    """THE cap-hit path: a run that runs out the clock still delivers its digest.

    The failure this pins is a run that ends by simply stopping — the customer pays
    for the whole window and gets a severed stream instead of a receipt.
    """
    app, seen, endings, _t0 = _build_bounded(
        tmp_path, max_duration=0.4, reserve=0.3, message="wrap up: what did we do?"
    )

    asyncio.run(app.state.consume_say_loop())

    assert [text for text, _ in seen] == ["wrap up: what did we do?"]
    assert endings == ["duration_cap"]


def test_reserve_is_carved_out_of_the_cap_not_added_to_it(tmp_path: Path) -> None:
    """The digest starts BEFORE the cap, because the reserve came out of it.

    Discriminates the three ways this goes wrong: a reserve ADDED to the cap (digest
    starts after `cap`), a reserve IGNORED (digest starts at ~`cap`), and the correct
    carve-out (digest starts at ~`cap - reserve`).

    THE MARGIN IS SIZED IN BEATS, NOT AS A FRACTION OF THE CAP. The loop only notices
    `turn_deadline` when it wakes between beats, so the digest fires at the first
    `_IDLE_BEAT_SECONDS` boundary at or after the deadline -- never at the deadline
    itself. The previous constants (cap 1.2, reserve 0.9, assert < 0.75 * cap) put the
    deadline at 0.3s, the observed digest at the 0.5s beat, and the threshold at 0.9s:
    a measured margin of 0.31s against a 0.5s beat, i.e. SMALLER THAN ONE BEAT. One
    slow iteration was therefore enough to fail it, and one was observed on
    windows-latest taking ~1.9s. That mattered beyond the red X: the sidecar publish
    job is conditioned on every test job, so this flake on main silently withheld the
    S3 artifact and left vessels on the older build.

    Sized so both gaps are ~9 beats. The carve-out deadline is 0.4s (digest observed at
    the 0.5s beat) and the nearest wrong answer is `cap`, so a run may overrun by ~4.7s
    -- about 2.5x the worst iteration ever seen on CI -- before either verdict flips.
    Widening the cap does not slow the happy path: the run stops taking turns at
    `cap - reserve`, so a correct carve-out still finishes in ~0.5s and only a genuinely
    broken one pays the full cap.
    """
    cap, reserve = 10.0, 9.6
    carve_out_deadline = cap - reserve  # 0.4s -- when the digest SHOULD start
    # Midpoint between the right answer and the nearest wrong one (`cap`), which is
    # where the margin on each side is widest. Deliberately not a fraction of the cap:
    # the noise scales with the beat, not with the cap.
    threshold = (carve_out_deadline + cap) / 2
    app, seen, _endings, _t0 = _build_bounded(
        tmp_path, max_duration=cap, reserve=reserve, message="digest"
    )

    asyncio.run(app.state.consume_say_loop())

    assert len(seen) == 1
    _text, started_at = seen[0]
    assert started_at < threshold, (
        f"digest started at {started_at:.2f}s; expected ~{carve_out_deadline}s "
        f"(reserve carved OUT of the {cap}s cap), threshold {threshold}s"
    )


def test_reserve_larger_than_the_cap_still_consolidates(tmp_path: Path) -> None:
    """A reserve >= the cap takes zero turns rather than a NEGATIVE deadline.

    The turn loop must not run (its deadline is the run start), and the digest must
    still fire — otherwise the run bills for the vessel and returns nothing at all.
    """
    app, seen, endings, _t0 = _build_bounded(
        tmp_path, max_duration=0.2, reserve=5.0, message="digest"
    )
    assert write_say(say_path(tmp_path), "this should never become a turn")

    asyncio.run(app.state.consume_say_loop())

    assert [text for text, _ in seen] == ["digest"]
    assert endings == ["duration_cap"]


def test_explicit_stop_consolidates_and_reads_as_stopped(tmp_path: Path) -> None:
    """A human ending the run gets the same receipt as the clock running out — and a
    DIFFERENT reason, because those are different stories to tell."""
    app, seen, endings, _t0 = _build_bounded(tmp_path, reserve=2.0, message="digest")

    async def go() -> None:
        await app.state.start_consumer()
        await asyncio.sleep(0.05)
        await app.state.stop_consumer()

    asyncio.run(go())

    assert [text for text, _ in seen] == ["digest"]
    assert endings == ["stopped"]


def test_an_unbounded_run_never_ends_itself(tmp_path: Path) -> None:
    """The default is unchanged: no cap, no digest, no ending — the loop just runs.

    The positive control for every test above. Without it a bug that ended EVERY run
    immediately would leave them all green.
    """
    app, seen, endings, _t0 = _build_bounded(tmp_path)

    async def go() -> bool:
        task = asyncio.create_task(app.state.consume_say_loop())
        await asyncio.sleep(0.9)  # well past the cap the other tests use
        still_running = not task.done()
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return still_running

    assert asyncio.run(go()) is True
    assert seen == []
    assert endings == []


class _SlowAgent:
    """A turn that takes real time — needed to test a BUDGET, which is a ceiling."""

    def __init__(self, session: Session, seen: list[str], delay: float) -> None:
        self.session = session
        self._seen = seen
        self._delay = delay

    async def astream_turn(
        self, user_text: str, *, written_by: str = "said"
    ) -> AsyncIterator[AgentEvent]:
        self._seen.append(user_text)
        await asyncio.sleep(self._delay)
        self.session.add_message(Message.assistant_text("ok"))
        yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())


def test_a_reserve_larger_than_the_cap_cannot_overrun_the_cap(tmp_path: Path) -> None:
    """The clamp: `run_consolidation_reserve` is a FLOOR on the digest budget, so an
    unclamped reserve larger than the cap would push the run past its own ceiling —
    and a cap a misconfiguration can exceed is not a hard cap.

    An instant agent cannot detect this (a budget is a ceiling, not a sleep), so the
    digest here deliberately takes longer than the cap: clamped, it is cut off at the
    cap; unclamped, it would run the full 1.5s.
    """
    cap, raw_reserve, digest_time = 0.3, 5.0, 1.5
    seen: list[str] = []
    settings = Settings(
        default_model="scripted/test",
        context_window=8192,
        workspace_root=tmp_path,
        run_max_duration=cap,
        run_consolidation_reserve=raw_reserve,
        run_consolidation_message="digest",
    )
    app = create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _SlowAgent(session, seen, digest_time),
    )

    started = time.monotonic()
    asyncio.run(app.state.consume_say_loop())
    elapsed = time.monotonic() - started

    assert seen == ["digest"]  # the digest was still attempted
    assert elapsed < digest_time, f"run took {elapsed:.2f}s — the reserve escaped the cap"


# ── run_end_command: the ending leaves the process (ADR-0046) ─────────────────


def _sink_command(tmp_path: Path) -> tuple[str, Path]:
    """A command that writes its stdin to a file; returns (command, that file)."""
    sink = tmp_path / "sink.py"
    sink.write_text(
        "import pathlib, sys\npathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())\n",
        encoding="utf-8",
    )
    out = tmp_path / "ending.json"
    return f'"{sys.executable}" "{sink}" "{out}"', out


def test_run_end_command_receives_reason_and_digest_before_the_vessel_goes_down(
    tmp_path: Path,
) -> None:
    """THE delivery seam: after the digest turn, the ending — reason + digest text — is
    handed to the operator's command on stdin, and only then does on_run_end fire."""
    command, out = _sink_command(tmp_path)
    app, seen, endings, _t0 = _build_bounded(
        tmp_path, max_duration=0.4, reserve=0.2, message="wrap up", run_end_command=command
    )

    asyncio.run(app.state.consume_say_loop())

    ending = json.loads(out.read_text(encoding="utf-8"))
    assert ending["event"] == "run_end"
    assert ending["reason"] == "duration_cap"
    assert ending["digest"] == "ok"  # what _TimingAgent answered the digest prompt with
    assert ending["cwd"] == str(tmp_path)
    assert seen[-1][0] == "wrap up"  # the digest turn ran first ...
    assert endings == ["duration_cap"]  # ... and the caller was told last


def test_run_end_command_failures_are_fail_open(tmp_path: Path) -> None:
    """A command that exits non-zero, or cannot start at all, never strands the ending."""
    boom = tmp_path / "boom.py"
    boom.write_text("import sys\nsys.stdin.read()\nraise SystemExit(3)\n", encoding="utf-8")
    missing = tmp_path / "no-such-command"
    for command in (f'"{sys.executable}" "{boom}"', f'"{missing}"'):
        app, _seen, endings, _t0 = _build_bounded(
            tmp_path, max_duration=0.3, message="wrap up", run_end_command=command
        )
        asyncio.run(app.state.consume_say_loop())
        assert endings == ["duration_cap"]


def test_run_end_command_runs_without_a_digest_turn(tmp_path: Path) -> None:
    """No consolidation message = no digest turn, but the ENDING is still reported."""
    command, out = _sink_command(tmp_path)
    app, seen, endings, _t0 = _build_bounded(tmp_path, max_duration=0.3, run_end_command=command)

    asyncio.run(app.state.consume_say_loop())

    ending = json.loads(out.read_text(encoding="utf-8"))
    assert ending["reason"] == "duration_cap" and ending["digest"] == ""
    assert seen == []
    assert endings == ["duration_cap"]


def test_a_chat_that_cannot_be_read_does_not_keep_the_run_from_ending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The digest is read back from it. The ending is reported without one."""
    command, out = _sink_command(tmp_path)
    app, seen, endings, _t0 = _build_bounded(
        tmp_path, max_duration=0.4, reserve=0.2, message="wrap up", run_end_command=command
    )
    load = SessionStore.load

    def loads(store: SessionStore, session_id: str) -> Session:
        if seen:
            raise PermissionError("another program holds the file")
        return load(store, session_id)

    monkeypatch.setattr(SessionStore, "load", loads)
    asyncio.run(app.state.consume_say_loop())

    assert [text for text, _ in seen] == ["wrap up"]
    assert json.loads(out.read_text(encoding="utf-8"))["digest"] == ""
    assert endings == ["duration_cap"]


@pytest.mark.parametrize("nudged", [False, True], ids=["alone", "behind a nudge"])
@pytest.mark.parametrize(
    ("how", "digest"),
    [
        ("lost", ""),
        ("written all the same", "ok"),
        ("written all the same, in two steps", "ok"),
        ("silent", ""),
        ("its prompt summarised away", "ok"),
        ("followed by a line that nobody answers", "ok"),
    ],
)
def test_an_answer_from_before_the_digest_is_no_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, digest: str, nudged: bool
) -> None:
    """The last answer in the chat's file is the one that "hello" got, when the digest's turn
    can't be saved, as on a full disk, or has nothing to say."""
    command, out = _sink_command(tmp_path)
    app, seen, endings, _t0 = _build_bounded(tmp_path, message="wrap up", run_end_command=command)
    save = SessionStore.save

    def saves(store: SessionStore, session: Session) -> Path:
        if not any(text.endswith("wrap up") for text, _ in seen):
            return save(store, session)
        if how == "silent":
            del session.messages[-1]
            # As late as the answer to a chat that ends while the digest's turn is being set up.
            session.messages[-2].created_at = session.messages[-1].created_at
        elif how == "its prompt summarised away":
            session.messages[:] = session.messages[-1:]
        elif how.startswith("followed"):
            session.add_message(Message.user("One more thing."))
        elif how.endswith("in two steps"):
            session.messages.insert(-1, Message.assistant_text("Let me look back."))
        path = save(store, session) if how != "lost" else tmp_path
        if how.startswith(("lost", "written")):
            raise OSError("no space left on device")
        return path

    monkeypatch.setattr(SessionStore, "save", saves)
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> None:
        beats = asyncio.create_task(app.state.consume_say_loop())
        while not seen:
            await asyncio.sleep(0.01)
        if nudged:  # a viewer's suggestion goes in front of the digest's own line
            assert write_nudge(nudge_path(tmp_path), "the sea")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post("/run/stop")
        await beats

    asyncio.run(scenario())
    assert seen[-1][0].endswith("wrap up")
    assert json.loads(out.read_text(encoding="utf-8"))["digest"] == digest
    assert endings == ["stopped"]


@pytest.mark.parametrize("step", [0.0, 0.25], ids=["clocks that flow", "clocks that jump"])
def test_a_clock_that_is_set_back_does_not_lose_the_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: float
) -> None:
    """Where clocks move in steps, each may be behind by nearly one: here the one that stamps the
    answer, and the one that says how long the digest took."""

    class Clock(datetime):
        back = timedelta(0)

        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Any:
            return datetime.now(tz) - cls.back

    class Stamp(Clock):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Any:
            return Clock.now(tz) - timedelta(seconds=step * 0.9)

    def monotonic() -> float:
        return time.monotonic() - (step * 0.9 if Clock.back else 0)

    clocks = {**vars(time), "monotonic": monotonic}
    if step:
        clocks["get_clock_info"] = lambda _: SimpleNamespace(resolution=step)
    answers = _TimingAgent.astream_turn

    def set_back(self: _TimingAgent, text: str, **said: Any) -> AsyncIterator[AgentEvent]:
        Clock.back = timedelta(hours=1)
        return answers(self, text, **said)

    monkeypatch.setattr("zakcode.messages.datetime", Stamp)
    monkeypatch.setattr("zakcode.server.app.datetime", Clock)
    monkeypatch.setattr("zakcode.server.app.time", SimpleNamespace(**clocks))
    monkeypatch.setattr(_TimingAgent, "astream_turn", set_back)
    command, out = _sink_command(tmp_path)
    app, _, endings, _t0 = _build_bounded(
        tmp_path, max_duration=0.4, reserve=0.2, message="wrap up", run_end_command=command
    )
    asyncio.run(app.state.consume_say_loop())

    assert json.loads(out.read_text(encoding="utf-8"))["digest"] == "ok"
    assert endings == ["duration_cap"]


@pytest.mark.parametrize(
    "how",
    [
        "well",
        "its chat can't be saved",
        "its chat can't be saved in time",
        "its agent can't be made",
        "its chat can't be read just then",
        "its time is up before it has asked",
    ],
)
def test_the_answer_to_something_else_is_no_digest_where_an_older_digest_is_in_the_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """A workspace that keeps its chat from run to run holds the digest's line from the run before.
    The last answer behind that one is not the digest of this run."""
    command, out = _sink_command(tmp_path)
    store = SessionStore(base_dir=tmp_path / "sessions")
    chat = Session(cwd=str(tmp_path), model="scripted/test")
    for user, answer in (("wrap up", "the older digest"), ("hello", "good morning")):
        chat.add_message(Message.user(user))
        chat.add_message(Message.assistant_text(answer))
    for message in chat.messages:
        message.created_at = "2026-01-01T00:00:00+00:00"
    store.save(chat)
    (tmp_path / ".current-session").write_text(chat.id, encoding="utf-8")

    def once(real: Any, error: Exception) -> Any:
        failed: list[bool] = []

        def call(*args: Any) -> Any:
            if failed:
                return real(*args)
            failed.append(True)
            raise error

        return call

    async def takes_too_long(self: Any, text: str, **_: Any) -> AsyncIterator[AgentEvent]:
        await asyncio.sleep(60)
        yield AgentTextDelta(text="never")

    if how.startswith("its chat can't be saved"):
        error = TimeoutError() if how.endswith("in time") else OSError("no space left on device")
        monkeypatch.setattr(SessionStore, "save", once(SessionStore.save, error))
    elif how == "its chat can't be read just then":
        held = PermissionError("another program holds the file")
        monkeypatch.setattr(SessionStore, "load", once(SessionStore.load, held))
    elif how == "its agent can't be made":
        monkeypatch.setattr(_TimingAgent, "__init__", once(None, RuntimeError("no such model")))
    elif how == "its time is up before it has asked":
        monkeypatch.setattr(_TimingAgent, "astream_turn", takes_too_long)
    # All of the run's time is the digest's, so its turn is the first to read the chat.
    lasts = 0.3 if how.startswith("its time") else 10.0
    app, _, endings, _t0 = _build_bounded(
        tmp_path, max_duration=lasts, reserve=lasts, message="wrap up", run_end_command=command
    )
    asyncio.run(app.state.consume_say_loop())

    assert json.loads(out.read_text(encoding="utf-8"))["digest"] == ("ok" if how == "well" else "")
    assert endings == ["duration_cap"]


# ── POST /run/stop: a bound outside the process ends the run WITH its receipt (ADR-0047) ──


def test_run_stop_route_ends_the_run_with_its_digest(tmp_path: Path) -> None:
    """A money cap (or an operator) that lives outside the process ends the run the way a
    cap-hit does: digest turn, then run_end_command, then on_run_end — reason preserved."""
    command, out = _sink_command(tmp_path)
    app, seen, endings, _t0 = _build_bounded(tmp_path, message="wrap up", run_end_command=command)

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await asyncio.sleep(0.2)  # idling, unbounded — nothing would ever end this run
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            bad = await client.post("/run/stop", json={"reason": "Not A Token!"})
            assert bad.status_code == 400
            first = await client.post("/run/stop", json={"reason": "budget_exhausted"})
            assert first.status_code == 200
            assert first.json() == {"stopping": True, "reason": "budget_exhausted"}
            again = await client.post("/run/stop", json={"reason": "stopped"})
            assert again.json() == {"stopping": True, "reason": "budget_exhausted"}  # first wins
            await asyncio.wait_for(loop_task, timeout=5)
            after = await client.post("/run/stop")
            assert after.json() == {"stopping": False, "ended": True, "reason": "budget_exhausted"}

    asyncio.run(scenario())
    assert seen[-1][0] == "wrap up"  # the digest turn ran
    assert json.loads(out.read_text(encoding="utf-8"))["reason"] == "budget_exhausted"
    assert endings == ["budget_exhausted"]


# ── the cap must end an IN-FLIGHT turn, not wait politely for it ──


class _InterruptibleAgent:
    """A turn that outlasts the cap unless something CANCELS it.

    Records what it was asked and, separately, what it finished answering. The
    second list is the whole discriminator: a run that merely ends with the right
    reason proves nothing if the turn ran to completion first — which is exactly
    what the loop did before the deadline watcher existed.

    The digest prompt is answered instantly, so the reserve is measuring the fix
    and not this fixture's sleep.
    """

    def __init__(
        self,
        session: Session,
        seen: list[str],
        finished: list[str],
        delay: float,
        digest_message: str,
    ) -> None:
        self.session = session
        self._seen = seen
        self._finished = finished
        self._delay = delay
        self._digest = digest_message

    async def astream_turn(
        self, user_text: str, *, written_by: str = "said"
    ) -> AsyncIterator[AgentEvent]:
        self._seen.append(user_text)
        if user_text != self._digest:
            await asyncio.sleep(self._delay)
        self.session.add_message(Message.assistant_text("ok"))
        self._finished.append(user_text)
        yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())


def test_the_cap_interrupts_a_turn_still_in_flight(tmp_path: Path) -> None:
    """The cap fires MID-TURN, through the interrupt the turn already watches for.

    A vessel's first say is `/start <agent>` — one long boot turn — so the
    between-beats check could never reach its own deadline on the normal path: the
    run sailed past the ceiling and kept billing until the turn happened to end
    (measured live at 1050s against a 480s cap). The watcher raises the workspace
    interrupt instead; the turn is cancelled by its OWN interrupt watcher, lands back
    in the loop, and the existing between-beats check names the ending unchanged.

    Every assertion here fails with the watcher removed, but `finished` and `elapsed`
    are the two that fail for the RIGHT reason — `endings`/`reason` were already
    correct before the fix (the run did end as duration_cap, just far too late).
    """
    cap, reserve, turn_time = 0.5, 0.2, 6.0
    command, out = _sink_command(tmp_path)
    seen: list[str] = []
    finished: list[str] = []
    endings: list[str] = []
    settings = Settings(
        default_model="scripted/test",
        context_window=8192,
        workspace_root=tmp_path,
        run_max_duration=cap,
        run_consolidation_reserve=reserve,
        run_consolidation_message="wrap up",
        run_end_command=command,
    )

    async def _on_run_end(reason: str) -> None:
        endings.append(reason)

    app = create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _InterruptibleAgent(
            session, seen, finished, turn_time, "wrap up"
        ),
        on_run_end=_on_run_end,
    )
    assert write_say(say_path(tmp_path), "/start alpha")

    started = time.monotonic()
    asyncio.run(app.state.consume_say_loop())
    elapsed = time.monotonic() - started

    assert seen[0] == "/start alpha"  # the boot turn did start
    assert "/start alpha" not in finished, "the boot turn ran to completion — cap never fired"
    assert elapsed < turn_time, f"run took {elapsed:.2f}s — the cap waited out the turn"
    # ... and the ending is the SAME one the between-beats check has always named.
    assert seen[-1] == "wrap up" and finished == ["wrap up"]  # digest ran, under the reserve
    assert endings == ["duration_cap"]
    assert json.loads(out.read_text(encoding="utf-8"))["reason"] == "duration_cap"
    marker = (tmp_path / ".run-stop-reason").read_text(encoding="utf-8").splitlines()
    assert marker[1] == "duration_cap", marker  # by position: the boot id rides third


def test_the_deadline_watcher_cannot_interrupt_the_digest_turn(tmp_path: Path) -> None:
    """The watcher is cancelled BEFORE `_end_run`, so it can never cut the receipt.

    The consolidation turn runs PAST `turn_deadline` by design — that is what the
    reserve IS — so a watcher still alive at that point would fire against the one
    turn the whole cap exists to protect, and the run would end with no digest.

    OBSERVED THROUGH THE WATCHER TASK, NOT THROUGH A SLEEP RACE. The earlier form set a
    1.2s digest against a 1.5s reserve and inferred the ordering from whether the digest
    finished. It was a REAL test of the invariant — mutation-tested here: move
    `deadline_watcher.cancel()` below `_end_run()` and it fails, because a watcher that
    ticks past `turn_deadline` falls through to `request_interrupt` unconditionally and
    the digest turn polls `take_interrupt`. Its defect was AMBIGUITY, not blindness:
    `finished == []` is produced equally by a live watcher and by the digest simply
    overrunning its own `asyncio.wait_for` budget, and the two are indistinguishable at
    that assertion. On py3.11/windows-latest the overrun won 3.8% of the time (2 of 52
    main runs, 2026-09-14..15) when scheduling overhead ate the ~300ms margin — so the
    assertion failed, blaming the watcher, for a reason that had nothing to do with it.

    This form reads the watcher task itself, so it fails when — and only when — the
    cancellation stops preceding `_end_run`; and the digest takes the fast path, so
    there is no margin left to lose. `finished` is kept as a liveness assertion: without
    it, "cancelled" could be recorded by a digest that never really ran.
    """
    command, out = _sink_command(tmp_path)
    seen: list[str] = []
    finished: list[str] = []
    watcher_state: list[str] = []
    holder: dict[str, object] = {}

    class _WatcherObservingAgent(_InterruptibleAgent):
        """Records the deadline watcher's state from INSIDE the digest turn."""

        async def astream_turn(
            self, user_text: str, *, written_by: str = "said"
        ) -> AsyncIterator[AgentEvent]:
            if user_text == "wrap up":
                app_obj = holder["app"]
                task = app_obj.state.deadline_watcher  # type: ignore[union-attr]
                # `cancelling()` counts requested cancellations (3.11+); `done()` covers
                # the case where the CancelledError has already been delivered. Either
                # means the watcher can no longer reach its fire branch.
                alive = task.cancelling() == 0 and not task.done()
                watcher_state.append("alive" if alive else "cancelled")
            async for event in super().astream_turn(user_text, written_by=written_by):
                yield event

    settings = Settings(
        default_model="scripted/test",
        context_window=8192,
        workspace_root=tmp_path,
        # Small and generous: the cap must PASS so the run ends and `_end_run` runs,
        # but the digest is answered instantly (fast path below), so no margin is
        # being raced and these numbers carry no timing load.
        run_max_duration=0.6,
        run_consolidation_reserve=0.5,
        run_consolidation_message="wrap up",
        run_end_command=command,
    )
    app = create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _WatcherObservingAgent(
            # digest_message == the consolidation message, so the digest takes the fast
            # path and never sleeps. The ordering is asserted, not timed.
            session,
            seen,
            finished,
            1.2,
            "wrap up",
        ),
    )
    holder["app"] = app

    asyncio.run(app.state.consume_say_loop())

    assert seen == ["wrap up"], seen  # no say was queued; the digest is the only turn
    # THE INVARIANT, read directly: the watcher was already cancelled when the digest
    # ran. Fails if `deadline_watcher.cancel()` ever moves after `_end_run()`.
    assert watcher_state == ["cancelled"], (
        f"watcher was {watcher_state} during the digest — cancellation no longer "
        "precedes _end_run, so the watcher can cut the receipt"
    )
    assert finished == ["wrap up"], finished  # liveness: the digest really did run
    assert json.loads(out.read_text(encoding="utf-8"))["digest"] == "ok"


# ── wake-ups reach a served session (ADR-0189) ───────────────────────────


def _current(store: SessionStore, root: Path) -> Session:
    marker = (root / ".current-session").read_text(encoding="utf-8").strip()
    return store.load(marker)


def _arm(store: SessionStore, root: Path, prompt: str, *, due_in: float) -> None:
    """Hold ``prompt`` on the current session, due ``due_in`` seconds from now (negative:
    already due) — exactly what a turn's ``schedule_wakeup`` leaves on disk."""
    session = _current(store, root)
    now = time.time()
    session.pending_wakeup = Wakeup(
        prompt=prompt, due_at=now + due_in, armed_at=now, delay_seconds=600
    )
    store.save(session)


def test_a_due_wakeup_starts_a_turn_on_an_idle_inbox(tmp_path: Path) -> None:
    """ADR-0189: the wake-up a turn armed fires HERE, on the consumer beat, with no say.

    Pre-fix only the REPL's idle prompt serviced the slot; a served session has no prompt,
    so the loop's own deadman's net (armed on every ``veto_stall``) could never fire —
    measured on a prod vessel 2026-09-18, due 02:21:45Z and still armed at 02:35Z.
    """
    app, store = _build(tmp_path)
    assert write_say(say_path(tmp_path), "hello")
    assert asyncio.run(app.state.consume_one_say()) is True
    _arm(store, tmp_path, "check the build", due_in=-1.0)

    assert asyncio.run(app.state.consume_one_say()) is True  # no say, no nudge

    session = _current(store, tmp_path)
    assert session.pending_wakeup is None  # consumed exactly once
    assert [m.role for m in session.messages] == ["user", "assistant", "user", "assistant"]
    assert session.messages[2].text == fired_line("check the build")


def test_a_wakeup_not_yet_due_is_a_noop_beat(tmp_path: Path) -> None:
    app, store = _build(tmp_path)
    assert write_say(say_path(tmp_path), "hello")
    assert asyncio.run(app.state.consume_one_say()) is True
    _arm(store, tmp_path, "check the build", due_in=600.0)

    assert asyncio.run(app.state.consume_one_say()) is False

    session = _current(store, tmp_path)
    assert session.pending_wakeup is not None  # still held
    assert len(session.messages) == 2


class _ComposingAgent(_FakeAgent):
    """A fake that can compose a skill turn the way the real Agent does (ADR-0187)."""

    def __init__(self, session: Session, composed: list[tuple[str, str, str]]) -> None:
        super().__init__(session)
        self._composed = composed

    async def compose_skill_turn(
        self, name: str, args: str = "", *, fuzzy: bool = True, source: str = "command"
    ) -> Any:
        self._composed.append((name, args, source))
        return SimpleNamespace(
            invoked=True,
            turn_text=(
                "<command-message>orchestrate is running</command-message>\n"
                "<command-name>/orchestrate</command-name>\n"
                "<command-args>loop</command-args>\n"
                "page 1 of the loop skill"
            ),
            denied_reason=None,
            error=None,
        )


def test_the_loop_sentinel_runs_the_hook_named_reentry(tmp_path: Path) -> None:
    """The sentinel resolves to the skill the session's last hook re-entry ran, composed by
    the harness with the wake note in its frame — the REPL door's ADR-0187 turn, served."""
    composed: list[tuple[str, str, str]] = []
    settings = Settings(default_model="scripted/test", context_window=8192, workspace_root=tmp_path)
    store = SessionStore(base_dir=tmp_path / "sessions")
    app = create_app(
        settings=settings,
        store=store,
        agent_factory=lambda session, model, prompter: _ComposingAgent(session, composed),
    )
    assert write_say(say_path(tmp_path), "hello")
    assert asyncio.run(app.state.consume_one_say()) is True
    session = _current(store, tmp_path)
    session.loop_skill = "orchestrate loop"
    store.save(session)
    _arm(store, tmp_path, LOOP_SENTINEL, due_in=-1.0)

    assert asyncio.run(app.state.consume_one_say()) is True

    assert composed == [("orchestrate", "loop", "harness")]
    text = _current(store, tmp_path).messages[2].text
    assert text.startswith("<command-message>orchestrate is running — [harness] ")
    assert LOOP_WAKE_NOTE.split(":")[0] in text
    assert "\n<command-name>/orchestrate</command-name>" in text


def test_the_loop_sentinel_without_a_known_loop_skill_fires_as_its_line(tmp_path: Path) -> None:
    app, store = _build(tmp_path)
    assert write_say(say_path(tmp_path), "hello")
    assert asyncio.run(app.state.consume_one_say()) is True
    _arm(store, tmp_path, LOOP_SENTINEL, due_in=-1.0)

    assert asyncio.run(app.state.consume_one_say()) is True

    assert _current(store, tmp_path).messages[2].text == fired_line(LOOP_SENTINEL)


# ── an urgent event on an idle chat opens a turn, and the loop reads it (ADR-0498) ────

_SERVER = importlib.import_module("zakcode.server.app")


def _queue_event(root: Path, seq: int, text: str = "") -> None:
    """One urgent event in the queue, as ``POST /observe`` leaves it there."""
    event = {
        "urgentKind": "spoken-to",
        "logId": "log-a",
        "seq": seq,
        "entry": {"text": text or f"hello {seq}"},
    }
    frame = OBSERVATION_FRAME.format(observed_at="2026-11-15T10:00:00Z")
    stage_urgent(urgent_path(root), frame, event, 100_000)


def _booted(tmp_path: Path, **settings: Any) -> tuple[Any, SessionStore]:
    """An app whose chat has had one turn. The urgent-event tests build with the
    setting ON (``urgent_event_turns=True``) — the door's trigger is opt-in since
    ADR-0498's amendment, and the default-off behaviour has its own test below."""
    app, store = _build(tmp_path, **({"urgent_event_turns": True} | settings))
    assert write_say(say_path(tmp_path), "hello")
    assert asyncio.run(app.state.consume_one_say()) is True
    return app, store


def _beat(app: Any) -> bool:
    return bool(asyncio.run(app.state.consume_one_say()))


def _user_lines(session: Session) -> list[str]:
    return [m.text for m in session.messages if m.role == "user"]


def _end_turn(store: SessionStore, root: Path, stop_reason: str) -> None:
    """The chat's newest turn ended this way, as the loop records it."""
    session = _current(store, root)
    session.last_stop_reason = stop_reason
    store.save(session)


def test_an_urgent_event_opens_a_turn_on_a_chat_that_gave_up(tmp_path: Path) -> None:
    """A served chat whose turn gave up heard no urgent event until its alarm fired."""
    app, store = _booted(tmp_path)  # the setting ON, as this section's apps build
    _end_turn(store, tmp_path, "gave_up")
    _queue_event(tmp_path, 1)

    assert _beat(app) is True

    assert _user_lines(_current(store, tmp_path)) == ["hello", IDLE_URGENT_LINE]
    assert urgent_path(tmp_path).exists()  # the door reads nothing: the queue is the loop's


def test_with_the_setting_off_an_event_opens_no_turn(tmp_path: Path) -> None:
    """Off by default: the door's fourth trigger does not exist, and the event waits.

    The setting is ``urgent_event_turns`` (ADR-0498's amendment): off means the behaviour
    before the trigger existed to the letter — the event is kept in its queue, and no paid
    turn opens on an idle chat of its own.
    """
    app, store = _booted(tmp_path, urgent_event_turns=False)
    _queue_event(tmp_path, 1)

    assert _beat(app) is False

    session = _current(store, tmp_path)
    assert _user_lines(session) == ["hello"]  # no turn the event opened of its own
    assert urgent_path(tmp_path).exists()  # and the event is kept for the person's next turn


def test_the_loop_hands_the_event_over_as_a_perception(tmp_path: Path) -> None:
    """The line that opens the turn is the harness's, and the event is the loop's own perception."""
    home = _Home(tmp_path / "one", brief=True, urgent_event_turns=True)

    async def scenario() -> None:
        assert write_say(say_path(home.root), "hello")
        assert await home.app.state.consume_one_say() is True
        await home.urgent(1, "URGENT-WORD")
        assert await home.app.state.consume_one_say() is True

    asyncio.run(scenario())

    session = _current(SessionStore(base_dir=home.root / "sessions"), home.root)
    at = next(i for i, m in enumerate(session.messages) if m.text == IDLE_URGENT_LINE)
    assert session.messages[at].written_by == "harness"
    event = next(m for m in session.messages[at + 1 :] if m.written_by == "perception")
    assert "URGENT-WORD" in event.text and "envelope=" in event.text
    assert "URGENT-WORD" in home.read
    assert not urgent_path(home.root).exists()


def test_a_refused_turn_keeps_the_event_and_no_other_is_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loop saves the event as it takes it, so a refused call loses nothing."""
    monkeypatch.setattr(_SERVER, "_URGENT_TURN_GAP_S", 0.0)
    home = _Home(tmp_path / "one", brief=True, urgent_event_turns=True)

    async def refuse(self: Any, messages: list[Any], **kwargs: Any) -> Any:
        raise QuotaExhausted("no credit left")

    async def scenario() -> None:
        assert write_say(say_path(home.root), "hello")
        assert await home.app.state.consume_one_say() is True
        monkeypatch.setattr(_Mind, "acomplete", refuse)
        await home.urgent(1, "URGENT-WORD")
        assert await home.app.state.consume_one_say() is True
        await home.urgent(2, "LATER-WORD")
        assert await home.app.state.consume_one_say() is False

    asyncio.run(scenario())

    session = _current(SessionStore(base_dir=home.root / "sessions"), home.root)
    assert session.last_stop_reason == "provider_error"
    assert any("URGENT-WORD" in m.text for m in session.messages)
    assert "LATER-WORD" in urgent_path(home.root).read_text(encoding="utf-8")


@pytest.mark.parametrize("stop_reason", sorted(_SERVER._REFUSED_ENDS))
def test_no_event_turn_behind_a_refused_or_limited_turn(tmp_path: Path, stop_reason: str) -> None:
    app, store = _booted(tmp_path)
    _end_turn(store, tmp_path, stop_reason)
    _queue_event(tmp_path, 1)

    assert _beat(app) is False

    _end_turn(store, tmp_path, "completed")  # any other turn that ends otherwise lifts it
    assert _beat(app) is True


def test_no_event_turn_behind_a_turn_that_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_SERVER, "_URGENT_TURN_GAP_S", 0.0)
    turns: list[str] = []

    class _Breaking(_FakeAgent):
        async def astream_turn(
            self, user_text: str, *, written_by: str = "said"
        ) -> AsyncIterator[AgentEvent]:
            turns.append(user_text)
            if user_text == IDLE_URGENT_LINE:
                raise RuntimeError("the turn broke")
            async for event in super().astream_turn(user_text, written_by=written_by):
                yield event

    app = create_app(
        settings=Settings(
            default_model="scripted/test",
            context_window=8192,
            workspace_root=tmp_path,
            urgent_event_turns=True,
        ),
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _Breaking(session),
    )
    assert write_say(say_path(tmp_path), "hello")
    assert _beat(app) is True
    _queue_event(tmp_path, 1)
    assert _beat(app) is True  # the event's own turn, which raises
    assert _beat(app) is False
    assert write_say(say_path(tmp_path), "are you there")
    assert _beat(app) is True
    assert _beat(app) is True  # a turn that ran lifts it
    assert turns == ["hello", IDLE_URGENT_LINE, "are you there", IDLE_URGENT_LINE]


def test_events_open_at_most_one_turn_in_ten_minutes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ = _booted(tmp_path)
    for seq in range(1, 7):
        _queue_event(tmp_path, seq)
    assert _beat(app) is True
    _queue_event(tmp_path, 7)
    assert _beat(app) is False
    assert _SERVER._URGENT_TURN_GAP_S == 600.0
    monkeypatch.setattr(_SERVER, "_URGENT_TURN_GAP_S", 0.0)  # as ten minutes later
    assert _beat(app) is True


def test_a_waiting_say_goes_alone_and_leaves_the_queue_to_the_loop(tmp_path: Path) -> None:
    """Nothing is put in front of a say: a command in it stays a command."""
    app, store = _booted(tmp_path)
    _queue_event(tmp_path, 1)
    assert write_say(say_path(tmp_path), "a person spoke")

    assert _beat(app) is True

    assert _user_lines(_current(store, tmp_path))[-1] == "a person spoke"
    assert urgent_path(tmp_path).exists()


def test_a_due_wakeup_goes_before_an_urgent_event(tmp_path: Path) -> None:
    app, store = _booted(tmp_path)
    _arm(store, tmp_path, "check the build", due_in=-1)
    _queue_event(tmp_path, 1)

    assert _beat(app) is True

    assert _user_lines(_current(store, tmp_path))[-1] == fired_line("check the build")


def test_after_a_person_pressed_stop_no_event_opens_a_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-0498's amendment: after a person pressed Stop on the chat, no event opens a paid
    turn of its own — it waits for the person or the next start. The mark is in memory only,
    so a restarted run is a new start and the wait ends with it (ADR-0498 amendment).
    The Stop here goes through the page's own door (``POST /interrupt`` naming the chat), and
    the wait ends the way the clear site ends it — the person speaks again."""
    monkeypatch.setattr(_SERVER, "_URGENT_TURN_GAP_S", 0.0)
    started = asyncio.Event()
    turns: list[str] = []

    class _Waits(_FakeAgent):
        def __init__(self, session: Session) -> None:
            super().__init__(session)

        async def astream_turn(
            self, user_text: str, *, written_by: str = "said"
        ) -> AsyncIterator[AgentEvent]:
            turns.append(user_text)
            self.session.add_message(Message.user(user_text))
            started.set()
            await asyncio.sleep(3600)
            yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())

    settings = Settings(
        default_model="scripted/test",
        context_window=8192,
        workspace_root=tmp_path,
        urgent_event_turns=True,
    )
    store = SessionStore(base_dir=tmp_path / "sessions")
    app = create_app(
        settings=settings,
        store=store,
        agent_factory=lambda session, model, prompter: _Waits(session),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def go() -> None:
        turn = asyncio.create_task(app.state.consume_one_say())
        await asyncio.wait_for(started.wait(), timeout=5)
        sid = (tmp_path / ".current-session").read_text(encoding="utf-8").strip()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            stop = (await client.post("/interrupt", json={"session_id": sid})).json()
        assert stop == {"requested": True}  # the page's Stop landed on the chat
        turn.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await turn

    asyncio.run(go())

    _queue_event(tmp_path, 1)
    assert _beat(app) is False  # the event waits: a person pressed Stop on this chat

    assert _user_lines(_current(store, tmp_path)) == ["hello"]
    assert turns == ["hello"]  # no paid turn the event opened of its own
    assert urgent_path(tmp_path).exists()  # kept for the person's next turn


def test_a_person_speaking_again_lifts_the_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wait ends when the person speaks again: their say runs a turn, and the turn's
    say-hook clears the mark — the next event then opens its turn after all (the clear site)."""
    monkeypatch.setattr(_SERVER, "_URGENT_TURN_GAP_S", 0.0)
    turns: list[str] = []

    class _Says(_FakeAgent):
        def __init__(self, session: Session) -> None:
            super().__init__(session)
            self.loop = SimpleNamespace(on_say_taken=None)

        async def astream_turn(
            self, user_text: str, *, written_by: str = "said"
        ) -> AsyncIterator[AgentEvent]:
            turns.append(user_text)
            if self.loop.on_say_taken is not None:
                self.loop.on_say_taken("again")  # the loop's say-hook: the person spoke
            async for event in super().astream_turn(user_text, written_by=written_by):
                yield event

    settings = Settings(
        default_model="scripted/test",
        context_window=8192,
        workspace_root=tmp_path,
        urgent_event_turns=True,
    )
    store = SessionStore(base_dir=tmp_path / "sessions")
    app = create_app(
        settings=settings,
        store=store,
        agent_factory=lambda session, model, prompter: _Says(session),
    )
    assert write_say(say_path(tmp_path), "hello")
    assert _beat(app) is True  # the person's say ran its turn

    session = _current(store, tmp_path)
    sid = session.id
    app.state.stop_pressed_chats.add(sid)  # as a Stop on this chat would have left it
    _queue_event(tmp_path, 1)
    assert _beat(app) is False  # the event waits behind the mark

    write_say(say_path(tmp_path), "again")
    assert _beat(app) is True  # the person's say runs, and the turn clears the mark

    _queue_event(tmp_path, 2)
    assert _beat(app) is True  # and the event's turn opens after all


@pytest.mark.parametrize("how", ["say", "chat", "none", "midturn"])
def test_after_a_real_stop_the_person_speaking_again_lifts_the_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """The whole path with the real loop and a real Stop: a say turn is stopped through the
    page's door, then the person speaks again — through the say inbox, through the chat route,
    or inside the stopped turn's own next turn — and the next event opens a turn of its own
    after all. ``none`` is the control: without the person's line, the event waits behind the
    mark. The mark comes off where the person's own line STARTS a turn, not only from inside a
    running one (ADR-0498 amendment)."""
    monkeypatch.setattr(_SERVER, "_URGENT_TURN_GAP_S", 0.0)
    home = _Home(tmp_path / "one", urgent_event_turns=True)
    out: dict[str, Any] = {}

    async def go() -> None:
        st = home.app.state
        assert write_say(say_path(home.root), "hello")
        turn = asyncio.create_task(st.consume_one_say())
        await _until(lambda: home.model_calls >= 2)
        sid = (home.root / ".current-session").read_text(encoding="utf-8").strip()
        out["stop"] = await home.post("/interrupt", {"session_id": sid})
        await asyncio.wait_for(turn, 20)
        out["marked"] = sid in st.stop_pressed_chats
        home.brief = True
        if how == "say":
            assert write_say(say_path(home.root), "again")
            assert await st.consume_one_say() is True
        elif how == "chat":
            await home.post("/chat", {"session_id": sid, "message": "again"})
        elif how == "midturn":
            home.brief = False
            assert write_say(say_path(home.root), "again")
            t = asyncio.create_task(st.consume_one_say())
            n = home.model_calls
            await _until(lambda: home.model_calls >= n + 2)
            assert write_say(say_path(home.root), "and more")
            await _until(lambda: not say_path(home.root).exists())
            home.brief = True
            await asyncio.wait_for(t, 30)
        out["still"] = sid in st.stop_pressed_chats
        await home.urgent(1, "URGENT-WORD")
        out["opened"] = await st.consume_one_say()

    asyncio.run(go())
    assert out["opened"] is (how != "none")


async def _press_stop_on_a_say_turn(home: _Home) -> str:
    """One say turn runs, and a person presses Stop on it through the page's door; the wait the
    mark holds is on. Returns the session id."""
    st = home.app.state
    assert write_say(say_path(home.root), "hello")
    turn = asyncio.create_task(st.consume_one_say())
    await _until(lambda: home.model_calls >= 2)
    sid = (home.root / ".current-session").read_text().strip()
    assert await home.post("/interrupt", {"session_id": sid}) == {"requested": True}
    await asyncio.wait_for(turn, 20)
    assert sid in st.stop_pressed_chats
    return sid


@pytest.mark.parametrize("by", ["person", "program"])
def test_a_say_that_opens_a_turn_lifts_the_wait_only_when_a_person_wrote_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    """A line a program sent — a mail notice, say — opens its turn as a person's line does, but
    it is not the person speaking: a person's Stop keeps holding the wait behind it (the ADR-0497
    mark carried into the ADR-0498 amendment). The person's own line lifts it, as before."""
    monkeypatch.setattr(_SERVER, "_URGENT_TURN_GAP_S", 0.0)
    home = _Home(tmp_path / "one", urgent_event_turns=True)

    async def go() -> bool:
        sid = await _press_stop_on_a_say_turn(home)
        home.brief = True
        assert await home.post(
            "/say", {"text": "You have mail.", "from_program": by == "program"}
        ) == {"queued": True}
        assert await home.app.state.consume_one_say() is True
        # The mark REMAINS only where a program wrote the line; a person's line lifts it.
        assert (sid in home.app.state.stop_pressed_chats) is (by == "program")
        await home.urgent(1, "URGENT-WORD")
        return bool(await home.app.state.consume_one_say())

    assert asyncio.run(go()) is (by == "person")


@pytest.mark.parametrize("by", ["nobody", "person", "program"])
def test_a_line_heard_mid_turn_lifts_the_wait_only_when_a_person_wrote_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    """A suggestion opens a harness turn on a stopped chat, and the harness's own turn lifts
    nothing. A line heard mid-turn lifts the wait only when a person wrote it: a person's say
    ends the wait and the next event opens a turn of its own; a program's notice, or no line at
    all, leaves the event waiting behind the mark."""
    monkeypatch.setattr(_SERVER, "_URGENT_TURN_GAP_S", 0.0)
    home = _Home(tmp_path / "one", urgent_event_turns=True)

    async def go() -> bool:
        sid = await _press_stop_on_a_say_turn(home)
        home.brief = False
        await home.suggest("look around")
        turn = asyncio.create_task(home.app.state.consume_one_say())
        n = home.model_calls
        await _until(lambda: home.model_calls >= n + 2)
        assert sid in home.app.state.stop_pressed_chats  # the harness's own turn lifts nothing
        if by != "nobody":
            await home.post("/say", {"text": "one more", "from_program": by == "program"})
            await _until(lambda: not say_path(home.root).exists())
        home.brief = True
        assert await asyncio.wait_for(turn, 30) is True
        # The mark remains unless a PERSON spoke mid-turn: a program's notice, or no line, holds it.
        assert (sid in home.app.state.stop_pressed_chats) is (by != "person")
        await home.urgent(1, "URGENT-WORD")
        return bool(await home.app.state.consume_one_say())

    assert asyncio.run(go()) is (by == "person")


def test_the_streaming_route_lifts_a_persons_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``POST /chat/stream`` is the person's own typed line on the terminal's door: it lifts the
    wait a Stop holds, exactly as ``POST /chat`` does. Without this pin the streaming route's
    clear site could be removed and every other test would stay green."""
    monkeypatch.setattr(_SERVER, "_URGENT_TURN_GAP_S", 0.0)
    home = _Home(tmp_path / "one", urgent_event_turns=True)

    async def go() -> bool:
        sid = await _press_stop_on_a_say_turn(home)
        home.brief = True
        transport = httpx.ASGITransport(app=home.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            got = await client.post("/chat/stream", json={"session_id": sid, "message": "again"})
        assert got.status_code == 200
        assert sid not in home.app.state.stop_pressed_chats
        await home.urgent(1, "URGENT-WORD")
        return bool(await home.app.state.consume_one_say())

    assert asyncio.run(go()) is True


def test_a_stop_through_the_interrupt_file_also_holds_the_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Stop that comes as the workspace's interrupt file — a cockpit's Esc, ``zakcode
    interrupt`` — stops a say turn the same way, and it holds the wait too: no event opens a
    turn of its own on that chat afterwards. Without this pin the file route's mark could be
    removed and every other test would stay green."""
    monkeypatch.setattr(_SERVER, "_URGENT_TURN_GAP_S", 0.0)
    started = asyncio.Event()
    turns: list[str] = []

    class _Waits(_FakeAgent):
        async def astream_turn(
            self, user_text: str, *, written_by: str = "said"
        ) -> AsyncIterator[AgentEvent]:
            turns.append(user_text)
            self.session.add_message(Message.user(user_text))
            started.set()
            await asyncio.sleep(3600)
            yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())

    store = SessionStore(base_dir=tmp_path / "sessions")
    app = create_app(
        settings=Settings(
            default_model="scripted/test",
            context_window=8192,
            workspace_root=tmp_path,
            urgent_event_turns=True,
        ),
        store=store,
        agent_factory=lambda session, model, prompter: _Waits(session),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def go() -> None:
        turn = asyncio.create_task(app.state.consume_one_say())
        await asyncio.wait_for(started.wait(), timeout=5)
        _SERVER.request_interrupt(interrupt_path(tmp_path))  # the file route, as Esc writes it
        await asyncio.wait_for(turn, 20)

    asyncio.run(go())

    sid = _current(store, tmp_path).id
    assert sid in app.state.stop_pressed_chats  # the file route holds the wait too
    assert turns == ["hello"]
    _queue_event(tmp_path, 1)
    assert _beat(app) is False  # and the event waits behind the mark


def test_an_event_only_beat_is_set_back_before_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mark "only an event opened this turn"
    (``urgent_only_beat``) is set back between turns. The loop's reset (``app.py``'s
    ``urgent_only_beat = False`` before each beat) is what guarantees it; without the reset the
    mark carries forward from the event turn into every later beat. The mark is published on
    ``app.state`` each beat, so the pin reads it directly: after an event-only turn it goes True
    (the event set it mid-beat), and the next beat's reset sets it back to False. It goes red if
    the between-beats reset is removed — the mark would stay True."""
    clock = _Clock()
    monkeypatch.setattr(_SERVER, "time", clock)
    turns: list[str] = []

    class _Recording(_FakeAgent):
        async def astream_turn(
            self, user_text: str, *, written_by: str = "said"
        ) -> AsyncIterator[AgentEvent]:
            turns.append(user_text)
            async for event in super().astream_turn(user_text, written_by=written_by):
                yield event

    app = create_app(
        settings=Settings(
            default_model="scripted/test",
            context_window=8192,
            workspace_root=tmp_path,
            urgent_event_turns=True,
        ),
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _Recording(session),
    )

    async def scenario() -> None:
        assert write_say(say_path(tmp_path), "hello")
        task = asyncio.create_task(app.state.consume_say_loop())
        try:
            await _until(lambda: turns == ["hello"])
            await asyncio.sleep(0.5)
            # An event-only turn: the mark rides through the beat.
            clock.now += 60
            _queue_event(tmp_path, 1)
            await _until(lambda: turns == ["hello", IDLE_URGENT_LINE])
            # The event's mark was set mid-beat and published after the beat: True.
            await _until(lambda: app.state.urgent_only_beat is True)
            # The next beat's between-beats reset sets it back — without the reset it would
            # carry forward and stay True.
            await _until(lambda: app.state.urgent_only_beat is False)
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    asyncio.run(scenario())


class _Clock:
    """The server's clock, moved by hand: what the idle bound measures."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return time.time()


class _HearingAgent(_FakeAgent):
    """A turn an event opened, during which the loop takes a say when ``speaks`` is set."""

    def __init__(self, session: Session, turns: list[str], speaks: bool) -> None:
        super().__init__(session)
        self.loop = SimpleNamespace(on_say_taken=None)
        self._turns = turns
        self._speaks = speaks

    async def astream_turn(
        self, user_text: str, *, written_by: str = "said"
    ) -> AsyncIterator[AgentEvent]:
        self._turns.append(user_text)
        if self._speaks and user_text == IDLE_URGENT_LINE:
            assert self.loop.on_say_taken is not None
            self.loop.on_say_taken("are you there?")
        async for event in super().astream_turn(user_text, written_by=written_by):
            yield event


def _run_with_an_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, speaks: bool) -> None:
    """A run with a 100 s idle bound: a say at 0 s, an urgent event's turn at 60 s. Returns once
    the run has ended "idle", and checks when it did."""
    clock = _Clock()
    monkeypatch.setattr(_SERVER, "time", clock)
    turns: list[str] = []
    endings: list[str] = []

    async def on_run_end(reason: str) -> None:
        endings.append(reason)

    app = create_app(
        settings=Settings(
            default_model="scripted/test",
            context_window=8192,
            workspace_root=tmp_path,
            run_idle_timeout=100.0,
            urgent_event_turns=True,
        ),
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _HearingAgent(session, turns, speaks),
        on_run_end=on_run_end,
    )

    async def scenario() -> None:
        assert write_say(say_path(tmp_path), "hello")
        task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: turns == ["hello"])
        await asyncio.sleep(0.5)
        clock.now += 60
        _queue_event(tmp_path, 1)
        await _until(lambda: turns == ["hello", IDLE_URGENT_LINE])
        await asyncio.sleep(0.5)
        clock.now += 50  # 110 s after the say, 50 s after the event's turn
        if speaks:
            await asyncio.sleep(1.5)  # a few beats of the consumer
            assert not task.done(), "the run stopped as idle 50 s after somebody spoke"
            clock.now += 60
        await asyncio.wait_for(task, timeout=10)

    asyncio.run(scenario())
    assert endings == ["idle"]


def test_a_turn_only_an_event_opened_does_not_hold_off_the_idle_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_with_an_event(tmp_path, monkeypatch, speaks=False)


def test_a_say_heard_during_an_event_turn_holds_off_the_idle_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_with_an_event(tmp_path, monkeypatch, speaks=True)
