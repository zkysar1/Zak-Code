"""What waits to be said in a chat outlives a chat that can't be read just now (ADR-0457).

The say consumer took a message from the inbox, or the line that a restart had set aside, and only
then read the chat it was for. When that failed it was lost: no turn ran. Now the chat comes first,
and so does the new one that a message gets when its own is damaged or gone. A wake-up that is due,
and the news that a background command ended, are taken from the chat that the turn then gets.
Nor may a message wait for good: while one does, a person can send no other, nor open, start or
delete a chat. A viewer's suggestion always waited, and closed the same doors.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from tests.test_run_ending_own_turn import LONG, _running, _served
from tests.test_run_stop_message import _until
from zakcode.background import BackgroundTask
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
from zakcode.wakeup import Wakeup

#: How long a message waits here before it opens a new chat, and how many looks at the chat that is.
LIMIT = 0.5
BEAT = 0.02
MORE_THAN_HALF = round(0.6 * LIMIT / BEAT)


class _Disk:
    """While ``unread`` is set no chat can be read but ``once``, nor any but ``free``, and none
    saved while ``unsaved`` is. ``miss_after_save`` refuses the one look behind the next save."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.unread = self.once = self.unsaved = self.miss_after_save = self.miss = False
        self.free: str | None = None
        self.refused = 0
        load, save = SessionStore.load, SessionStore.save

        def loads(store: SessionStore, session_id: str) -> Session:
            if self.miss or (self.unread and not self.once and session_id != self.free):
                self.miss = False
                self.refused += 1
                raise PermissionError("another program holds the file")
            self.once = False
            return load(store, session_id)

        def saves(store: SessionStore, session: Session) -> Path:
            if self.unsaved:
                self.refused += 1
                raise OSError("no space left on device")
            self.miss, self.miss_after_save = self.miss or self.miss_after_save, False
            return save(store, session)

        monkeypatch.setattr(SessionStore, "load", loads)
        monkeypatch.setattr(SessionStore, "save", saves)

    async def refuses(self, times: int = 3) -> None:
        so_far = self.refused
        await _until(lambda: self.refused >= so_far + times)


@pytest.fixture
def disk(monkeypatch: pytest.MonkeyPatch) -> _Disk:
    monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", BEAT)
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


def test_two_failed_looks_around_another_chats_turn_are_no_long_wait(
    tmp_path: Path, disk: _Disk
) -> None:
    """While that one runs no beat looks, so nobody knows whether the chat could be read."""
    log: list[str] = []
    gates = {"long": asyncio.Event()}
    app = _served(tmp_path, LONG, log, gates=gates)

    async def scenario() -> None:
        async with _running(app) as run:
            disk.unread, disk.free = True, run.other
            _put(tmp_path, "message", "go on")
            await disk.refuses()
            run.post("/chat", "long", run.other)
            await _until(lambda: "long" in log)
            await asyncio.sleep(LIMIT)
            gates["long"].set()
            await disk.refuses()
            disk.unread = False
            await _until(lambda: "go on" in log)
            await asyncio.sleep(0.1)
            assert (await run.client.get("/sessions/current")).json()["id"] == run.chat

    asyncio.run(scenario())


@pytest.mark.parametrize("what", ["wake-up", "command that ended"])
def test_what_a_chat_holds_for_later_gets_its_turn(tmp_path: Path, disk: _Disk, what: str) -> None:
    """It is taken out of the chat's file first, and the turn looked for the chat once more."""
    log: list[str] = []
    app = _served(tmp_path, LONG, log)

    async def scenario() -> None:
        async with _running(app) as run:
            store = SessionStore(base_dir=tmp_path / "sessions")
            chat = store.load(run.chat)
            if what == "wake-up":
                now = time.time()
                chat.pending_wakeup = Wakeup(
                    prompt="go on", due_at=now - 1, armed_at=now - 601, delay_seconds=600
                )
            else:
                ended = tmp_path / "exit"
                ended.write_text("0\n", encoding="utf-8")
                chat.background_tasks.append(
                    BackgroundTask(
                        id="b1",
                        command="go on",
                        cwd=str(tmp_path),
                        output_file=str(tmp_path / "output"),
                        exit_file=str(ended),
                        pid=1,
                        started_at="2026-12-24T00:00:00Z",
                    )
                )
            store.save(chat)
            disk.miss_after_save = True
            await _until(lambda: bool(log) and disk.refused == 1)  # the next beat looks again
            await asyncio.sleep(0.1)  # some beats more

    asyncio.run(scenario())
    assert ["go on" in said for said in log] == [True]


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
            await disk.refuses(MORE_THAN_HALF)
            if then == "said":
                disk.once = True
                await _until(lambda: "one" in log)
            else:
                assert read_say(say_path(tmp_path)) == "one"
            await asyncio.sleep(LIMIT)
            _put(tmp_path, "message", "two")
            gates["one"].set()
            await disk.refuses(MORE_THAN_HALF)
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


@pytest.mark.parametrize("its_chat", ["damaged", "gone", "not there yet"])
def test_a_message_stays_until_the_chat_it_opens_is_saved(
    tmp_path: Path, disk: _Disk, its_chat: str
) -> None:
    log: list[str] = []
    app = _served(tmp_path, LONG, log)

    async def scenario() -> None:
        async with _running(app) as run:
            document = tmp_path / "sessions" / f"{run.chat}.json"
            if its_chat == "damaged":
                document.write_bytes(b"\xff")
            elif its_chat == "gone":
                document.unlink()
            else:
                (tmp_path / ".current-session").unlink()
            disk.unsaved = True
            _put(tmp_path, "message", "go on")
            await disk.refuses()
            assert say_pending(say_path(tmp_path))
            disk.unsaved = False
            await _until(lambda: "go on" in log)
            await asyncio.sleep(0.1)
            current = (await run.client.get("/sessions/current")).json()["id"]
            assert current not in (run.chat, run.other)

    asyncio.run(scenario())
    assert log == ["go on"]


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
