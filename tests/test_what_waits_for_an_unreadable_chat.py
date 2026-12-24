"""What waits to be said in a chat outlives a chat that can't be read just now (ADR-0457).

The say consumer took a message from the inbox, or the line that a restart had set aside, and only
then read the chat it was for. When that failed it was lost: no turn ran. Now the chat comes first.
Nor may a message wait for good: while one does, a person can send no other, nor open, start or
delete a chat. A viewer's suggestion always waited, and closed the same doors.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.test_run_ending_own_turn import LONG, _running, _served
from tests.test_run_stop_message import _until
from zakcode.server.event_bus import SessionEventBus
from zakcode.session.say_inbox import (
    nudge_path,
    read_say,
    say_path,
    say_pending,
    write_nudge,
    write_say,
)
from zakcode.session.store import Session, SessionStore

#: How long a message waits here before it opens a new chat.
LIMIT = 0.5


class _Disk:
    """While ``unread`` is set no chat can be read but ``once``, and none saved while ``unsaved``
    is."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.unread = self.once = self.unsaved = False
        self.refused = 0
        load, save = SessionStore.load, SessionStore.save

        def loads(store: SessionStore, session_id: str) -> Session:
            if self.unread and not self.once:
                self.refused += 1
                raise PermissionError("another program holds the file")
            self.once = False
            return load(store, session_id)

        def saves(store: SessionStore, session: Session) -> Path:
            if self.unsaved:
                self.refused += 1
                raise OSError("no space left on device")
            return save(store, session)

        monkeypatch.setattr(SessionStore, "load", loads)
        monkeypatch.setattr(SessionStore, "save", saves)

    async def refuses(self, times: int = 3) -> None:
        so_far = self.refused
        await _until(lambda: self.refused >= so_far + times)


@pytest.fixture
def disk(monkeypatch: pytest.MonkeyPatch) -> _Disk:
    monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", 0.02)
    monkeypatch.setattr("zakcode.server.app._UNREADABLE_CHAT_SECONDS", LIMIT)
    return _Disk(monkeypatch)


def _put(workspace: Path, what: str, text: str) -> None:
    write, path = {"message": (write_say, say_path), "suggestion": (write_nudge, nudge_path)}[what]
    assert write(path(workspace), text)


@pytest.mark.parametrize("what", ["message", "suggestion", "restart's line"])
def test_what_waits_is_said_once_the_chat_can_be_read(
    tmp_path: Path, disk: _Disk, what: str
) -> None:
    log: list[str] = []
    resumes = what == "restart's line"
    app = _served(tmp_path, LONG, log, resume="go on" if resumes else None)
    if not resumes:
        _put(tmp_path, what, "go on")
    disk.unread = True

    async def scenario() -> None:
        async with _running(app) as run:
            await disk.refuses()
            assert log == []
            disk.once = True
            await _until(lambda: bool(log))
            await asyncio.sleep(0.1)  # its turn is over
            disk.unread = False
            assert (await run.client.get("/sessions/current")).json()["id"] == run.chat

    asyncio.run(scenario())
    assert ["go on" in said for said in log] == [True]


@pytest.mark.parametrize("what", ["message", "suggestion"])
@pytest.mark.parametrize("damaged", [True, False], ids=["damaged", "held"])
def test_what_waits_for_a_chat_that_stays_unreadable_opens_a_new_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, disk: _Disk, damaged: bool, what: str
) -> None:
    """A damaged file is as good as none, so that needs no wait. A page showing the old chat
    follows, and the person can go wherever they like."""
    if damaged:
        monkeypatch.setattr("zakcode.server.app._UNREADABLE_CHAT_SECONDS", LONG)
    log: list[str] = []
    told: list[str] = []
    publish = SessionEventBus.publish

    def published(bus: SessionEventBus, event: object) -> int:
        if getattr(event, "event", None) == "session_rotated":
            told.append(getattr(event, "reason", ""))
        return publish(bus, event)

    monkeypatch.setattr(SessionEventBus, "publish", published)
    app = _served(tmp_path, LONG, log)

    async def scenario() -> None:
        async with _running(app) as run:
            _put(tmp_path, "message", "hello")
            await _until(lambda: "hello" in log)
            await asyncio.sleep(0.1)  # its turn is over
            if damaged:
                document = tmp_path / "sessions" / f"{run.chat}.json"
                document.write_bytes(b"\xff" + document.read_bytes())
            disk.unread = not damaged
            _put(tmp_path, what, "go on")
            if not damaged:
                await disk.refuses()
                assert log == ["hello"]
            await _until(lambda: len(log) == 2)
            await asyncio.sleep(0.1)
            disk.unread = False
            chats = [chat["id"] for chat in (await run.client.get("/sessions/recent")).json()]
            current = (await run.client.get("/sessions/current")).json()["id"]
            assert current not in (run.chat, run.other)
            assert current in chats
            back = await run.client.put("/sessions/current", json={"session_id": run.other})
            assert back.status_code == 200

    asyncio.run(scenario())
    assert "go on" in log[1]
    assert told[0] == "the chat before it can't be read"


@pytest.mark.parametrize("then", ["said", "taken by another process"])
def test_two_short_waits_are_not_one_long_one(tmp_path: Path, disk: _Disk, then: str) -> None:
    """The next message comes while the first one's turn runs, or some time after it was taken."""
    log: list[str] = []
    gates = {"one": asyncio.Event()}
    app = _served(tmp_path, LONG, log, gates=gates)

    async def scenario() -> None:
        async with _running(app) as run:
            disk.unread = True
            _put(tmp_path, "message", "one")
            await disk.refuses()
            if then == "said":
                disk.once = True
                await _until(lambda: "one" in log)
            else:
                assert read_say(say_path(tmp_path)) == "one"
            await asyncio.sleep(LIMIT)
            _put(tmp_path, "message", "two")
            gates["one"].set()
            await disk.refuses()
            disk.once = True
            await _until(lambda: "two" in log)
            await asyncio.sleep(0.1)
            disk.unread = False
            assert (await run.client.get("/sessions/current")).json()["id"] == run.chat

    asyncio.run(scenario())


def test_a_message_stays_while_no_new_chat_can_be_saved_either(tmp_path: Path, disk: _Disk) -> None:
    log: list[str] = []
    app = _served(tmp_path, LONG, log)

    async def scenario() -> None:
        async with _running(app) as run:
            disk.unread = disk.unsaved = True
            _put(tmp_path, "message", "go on")
            await asyncio.sleep(LIMIT)
            await disk.refuses()
            assert say_pending(say_path(tmp_path))
            disk.unread = disk.unsaved = False
            await _until(lambda: "go on" in log)
            await asyncio.sleep(0.1)
            assert (await run.client.get("/sessions/current")).json()["id"] == run.chat
            assert len((await run.client.get("/sessions")).json()) == 2

    asyncio.run(scenario())


def test_a_message_is_said_although_no_chat_can_be_made_current(
    tmp_path: Path, disk: _Disk
) -> None:
    log: list[str] = []
    app = _served(tmp_path, LONG, log)

    async def scenario() -> None:
        async with _running(app):
            marker = tmp_path / ".current-session"
            marker.unlink()
            marker.mkdir()
            _put(tmp_path, "message", "go on")
            await _until(lambda: "go on" in log)

    asyncio.run(scenario())
