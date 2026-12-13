"""Three facts a spend meter relies on, one test each, on the path a served run takes.

A meter that charges for a session's inference by polling ``GET /sessions/{id}`` and taking the
change in its cumulative usage (``usage``, ``usage_by_model`` and ``call_count`` of
:class:`~zakcode.server.wire.SessionInfo`) depends on when a call first shows up there:

1. the loop records a call as the call returns, before the next tool runs and before the next
   call is made;
2. a persist writes what the session had recorded when the persist took its snapshot, and nothing
   recorded after it;
3. the route serves the STORED session, not the live in-memory one, so a call stays invisible to
   the meter until a persist that follows its recording has landed.

A served run's turns arrive through the say consumer and run on the streamed loop
(``astream_turn``), so fact 3 is pinned through a say turn, and fact 1 on the streamed loop. The
buffered loop (``arun_turn``, behind ``POST /chat``) records at a site of its own, so fact 1 is
pinned there too.

A meter that reasons about how late a recorded call can reach a poll from these facts gets the
wrong window when one of them stops being true, and nothing in the meter's own suite can notice.
Each is pinned here, in the suite of the code whose behavior it is.

Hermetic: a scripted provider, a tmp-dir :class:`SessionStore` and FastAPI's in-process transport.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from zakcode.agent.loop import AgentLoop
from zakcode.config import Settings, load_settings
from zakcode.events import AgentDone, AgentEvent
from zakcode.messages import Message
from zakcode.providers.base import (
    Capabilities,
    LLMResult,
    Provider,
    ProviderStreamEvent,
    StreamDone,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsage,
    ToolCall,
)
from zakcode.server.app import create_app
from zakcode.session import store as store_module
from zakcode.session.say_inbox import say_path, write_say
from zakcode.session.store import Session, SessionStore
from zakcode.tools.base import Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec
from zakcode.usage import Usage

MODEL = "scripted/meter-premises"


def _usage(total: int) -> Usage:
    return Usage(prompt_tokens=total - 1, completion_tokens=1, total_tokens=total)


# ── 1. a call is recorded as the call returns ─────────────────────────────────────────────────


class _ReadsTheSession(Provider):
    """Replays scripted results, and notes how many calls the session had recorded at each call.

    One script serves both loops: a streamed loop gets the result as stream events and a
    buffered loop gets it whole, and the loop that is not under test refuses its call.
    """

    def __init__(self, session: Session, results: list[LLMResult], *, streamed: bool) -> None:
        self._session = session
        self._results = list(results)
        self._streamed = streamed
        self.recorded_when_called: list[int] = []

    def _next(self) -> LLMResult:
        self.recorded_when_called.append(len(self._session.usages))
        return self._results.pop(0)

    async def acomplete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        assert not self._streamed, "the streamed loop made a buffered call"
        return self._next()

    async def astream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ProviderStreamEvent]:
        assert self._streamed, "the buffered loop made a streamed call"
        result = self._next()
        if result.text:
            yield StreamTextDelta(text=result.text)
        for index, call in enumerate(result.tool_calls):
            yield StreamToolCallDelta(
                index=index, id=call.id, name=call.name, arguments_delta=json.dumps(call.arguments)
            )
        yield StreamUsage(usage=result.usage)
        yield StreamDone(finish_reason="tool_calls" if result.tool_calls else "stop")

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)

    def model_id(self) -> str:
        return MODEL


class _NotesTheSession(Tool):
    """A tool that notes how many calls the session had recorded when it ran."""

    spec = ToolSpec(name="note", description="Notes how many calls the session has recorded.")

    def __init__(self, session: Session, noted: list[int]) -> None:
        self._session = session
        self._noted = noted

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self._noted.append(len(self._session.usages))
        return ToolResult.ok(output="noted")


@pytest.mark.parametrize("loop_kind", ["streamed", "buffered"])
async def test_a_call_is_recorded_as_the_call_returns(tmp_path: Path, loop_kind: str) -> None:
    streamed = loop_kind == "streamed"
    session = Session(cwd=str(tmp_path), model=MODEL)
    noted: list[int] = []
    provider = _ReadsTheSession(
        session,
        [
            LLMResult(tool_calls=[ToolCall(id="c1", name="note", arguments={})], usage=_usage(7)),
            LLMResult(text="done", usage=_usage(5)),
        ],
        streamed=streamed,
    )
    registry = ToolRegistry()
    registry.register(_NotesTheSession(session, noted))
    loop = AgentLoop(
        provider,
        registry,
        session,
        settings=load_settings(workspace_root=tmp_path),
        max_iterations=5,
    )

    if streamed:
        events = [event async for event in loop.astream_turn("go")]
        assert [e.stop_reason for e in events if isinstance(e, AgentDone)] == ["completed"]
    else:
        assert (await loop.arun_turn("go")).stop_reason == "completed"

    # The first call returned and the turn had done nothing else: the tool that runs next finds it
    # recorded already, with the second call not yet made. A loop that folded usage in later, at
    # the end of the turn or after a delay, would read 0 here.
    assert noted == [1]
    assert provider.recorded_when_called == [0, 1]
    assert [u.total_tokens for u in session.usages] == [7, 5]
    assert {u.model for u in session.usages} == {MODEL}


# ── 2. a persist writes what the session had recorded at its snapshot ─────────────────────────


class _UuidThatRecordsFirst:
    """Stands in for the ``uuid`` module inside the store for one save.

    ``SessionStore.save`` renders the document first and asks ``uuid.uuid4()`` for its temporary
    file's name straight after, so ``on_snapshot`` runs in the gap between the snapshot and the
    write. The save is synchronous, so nothing on the event loop can land in that gap; it is
    opened by hand to show that what reaches the disk is the snapshot and never a later state.
    """

    def __init__(self, on_snapshot: Any) -> None:
        self._on_snapshot = on_snapshot

    def uuid4(self) -> uuid.UUID:
        self._on_snapshot()
        return uuid.uuid4()


def test_a_persist_writes_what_the_session_had_recorded_at_its_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SessionStore(base_dir=tmp_path / "sessions")
    session = Session(cwd=str(tmp_path), model=MODEL)
    session.add_usage(_usage(10), model=MODEL)

    def a_second_call_returns() -> None:
        session.add_usage(_usage(20), model=MODEL)

    with monkeypatch.context() as patched:
        patched.setattr(store_module, "uuid", _UuidThatRecordsFirst(a_second_call_returns))
        store.save(session)

    # Positive control, and the one place this test depends on how ``save`` is written: it must
    # ask ``uuid.uuid4()`` after the snapshot. A ``save`` that names its file another way fails
    # here, by name, rather than passing with nothing exercised.
    assert len(session.usages) == 2, "the second call was recorded during the save"
    stored = store.load(session.id)
    # The document holds the call recorded when the snapshot was taken, not the one recorded after
    # it, which only the next persist carries.
    assert [u.total_tokens for u in stored.usages] == [10]
    store.save(session)
    assert [u.total_tokens for u in store.load(session.id).usages] == [10, 20]


# ── 3. the route serves the stored session ────────────────────────────────────────────────────


async def test_the_session_route_serves_the_stored_session_not_the_live_one(tmp_path: Path) -> None:
    recorded = asyncio.Event()
    release = asyncio.Event()
    turns: list[Any] = []

    class _RecordsThenWaits:
        """A served turn: it records one call on the live session, then waits to be released."""

        def __init__(self, session: Session) -> None:
            self.session = session

        async def astream_turn(
            self, user_text: str, *, written_by: str = "said"
        ) -> AsyncIterator[AgentEvent]:
            self.session.add_usage(_usage(10), model=MODEL)
            recorded.set()
            await release.wait()
            yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())

    def make_turn(session: Session, model: str, prompter: Any) -> _RecordsThenWaits:
        turn = _RecordsThenWaits(session)
        turns.append(turn)
        return turn

    settings = Settings(default_model=MODEL, context_window=8192, workspace_root=tmp_path)
    store = SessionStore(base_dir=tmp_path / "sessions")
    app = create_app(settings=settings, store=store, agent_factory=make_turn)
    assert write_say(say_path(tmp_path), "go")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
        beat = asyncio.create_task(app.state.consume_one_say())
        try:
            await asyncio.wait_for(recorded.wait(), timeout=5)
            sid = (tmp_path / ".current-session").read_text(encoding="utf-8").strip()
            assert len(turns[0].session.usages) == 1, "positive control: the live session has it"

            # The call is recorded on the live session of a turn that is still open, and no persist
            # has followed it: the route reads the stored document, which does not hold it yet.
            during = (await ac.get(f"/sessions/{sid}")).json()
            assert during["call_count"] == 0
            assert during["usage"]["total_tokens"] == 0
            assert during["usage_by_model"] == {}
        finally:
            release.set()
            assert await asyncio.wait_for(beat, timeout=5) is True

        # Positive control: once the turn's persist has landed, the same route holds the call.
        after = (await ac.get(f"/sessions/{sid}")).json()
        assert after["call_count"] == 1
        assert after["usage"]["total_tokens"] == 10
        assert after["usage_by_model"][MODEL]["total_tokens"] == 10
