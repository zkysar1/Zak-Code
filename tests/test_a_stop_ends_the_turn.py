"""A stop ends the turn it is meant for, also one that waits on a permission (ADR-0462).

A say turn is stopped through the workspace's interrupt file: ``zakcode interrupt``, a cockpit's
Esc, a server that shuts down and an ending whose window closes all write it. Two readers look for
it while the turn waits on a permission, the turn's own watcher and the prompt. When the prompt came
first, it took the file as a "no" to its one question, and the turn went on.

A ``POST /chat`` or ``POST /chat/stream`` turn never reads the file. It waits on a Stop of its own,
which an ending whose window closed did not set, so such a turn outlived the run that was over.

Every turn here ends only when something cancels it. A stop that does not reach it leaves the test
waiting until its patience lapses.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from zakcode.agent.loop import AgentLoop, TurnResult
from zakcode.config import Settings, load_settings
from zakcode.events import AgentDone, AgentEvent
from zakcode.messages import Message, ToolResultBlock
from zakcode.permissions import PermissionMode, PermissionPolicy, PermissionRequest, PermissionTier
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.server.app import SayInboxPrompter, create_app
from zakcode.session.say_inbox import (
    busy_path,
    interrupt_path,
    request_interrupt,
    say_path,
    write_say,
)
from zakcode.session.store import Session, SessionStore
from zakcode.tools.base import Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec
from zakcode.usage import Usage

#: How long a test waits for something a stop should have ended.
PATIENCE = 5.0
#: A period no test outlives: the clock it slows never ticks.
NEVER = 3600.0
#: The line that ends the run, and how long the run then waits for it.
LINE, WINDOW = "wrap up", 0.5


class _Works:
    """An agent whose turn goes on until it is cancelled. ``log`` records how it went.

    With ``asks`` it asks for a permission first. The prompt looks for the interrupt file at each
    step of the event loop, so it is the prompt that finds it. Were it to wait for a time only, it
    would be done with that before the turn is cancelled."""

    def __init__(self, session: Session, prompter: Any, log: list[str], *, asks: bool) -> None:
        self.session, self.log, self.asks = session, log, asks
        prompter._poll = 0
        self.prompter: SayInboxPrompter = prompter

    async def _turn(self) -> None:
        self.log.append("started")
        try:
            if self.asks:
                tier = PermissionTier.WORKSPACE_WRITE
                request = PermissionRequest(tool_name="Write", tier=tier)
                self.log.append(await self.prompter.confirm(request))
            await asyncio.sleep(NEVER)
        except asyncio.CancelledError:
            self.log.append("cancelled")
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


class _TakesItsTime(_Works):
    """An agent whose turns end by themselves after ``takes`` seconds. ``log`` keeps their lines."""

    def __init__(self, session: Session, log: list[str], *, takes: float) -> None:
        self.session, self.log, self.takes = session, log, takes

    async def astream_turn(
        self,
        user_text: str,
        *,
        written_by: str = "said",  # noqa: ARG002
    ) -> AsyncIterator[AgentEvent]:
        self.log.append(user_text)
        await asyncio.sleep(self.takes)
        yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())


def _app(
    tmp_path: Path,
    agent_for: Callable[[Session, Any], Any],
    *,
    window: float | None = None,
    **bounds: float,
) -> tuple[Any, list[str]]:
    ends: list[str] = []

    async def ended(reason: str) -> None:
        ends.append(reason)

    settings = Settings(
        default_model="scripted/test",
        context_window=8192,
        workspace_root=tmp_path,
        run_stop_message=LINE if window is not None else None,
        run_consolidation_reserve=window or 0.0,
        **bounds,
    )
    app = create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: agent_for(session, prompter),
        on_run_end=ended,
    )
    return app, ends


@contextlib.asynccontextmanager
async def _running(app: Any) -> AsyncIterator[tuple[httpx.AsyncClient, asyncio.Task[None]]]:
    """The run under way, and a client on its server. Whatever is left of both ends here."""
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
            await asyncio.sleep(0.01)


async def _within_patience(waiting: Awaitable[Any], what: str) -> Any:
    try:
        return await asyncio.wait_for(waiting, PATIENCE)
    except TimeoutError:
        pytest.fail(f"{what} was still going {PATIENCE:.0f}s after the stop")


# ── a say turn at a permission prompt ──────────────────────────────────────────


async def test_an_interrupt_ends_a_turn_that_waits_on_a_permission(tmp_path: Path) -> None:
    log: list[str] = []
    app, _ = _app(tmp_path, lambda session, prompter: _Works(session, prompter, log, asks=True))
    assert write_say(say_path(tmp_path), "work")

    async with _running(app) as (client, _run):
        await _until(lambda: log == ["started"])
        assert (await client.post("/interrupt")).json() == {"requested": True}
        await _within_patience(_until(lambda: "cancelled" in log), "the turn")

    assert log == ["started", "cancelled"]  # the question never got an answer


async def test_a_no_is_still_only_a_no(tmp_path: Path) -> None:
    log: list[str] = []
    app, _ = _app(tmp_path, lambda session, prompter: _Works(session, prompter, log, asks=True))
    assert write_say(say_path(tmp_path), "work")

    async with _running(app):
        await _until(lambda: log == ["started"])
        assert write_say(say_path(tmp_path), "n")
        await _until(lambda: len(log) == 2)
        await asyncio.sleep(0.4)  # longer than the turn's watcher takes to look for a stop
        assert log == ["started", "deny_once"]


async def test_an_ending_whose_window_closed_ends_a_turn_that_waits_on_a_permission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.05)
    log: list[str] = []
    app, ends = _app(
        tmp_path,
        lambda session, prompter: _Works(session, prompter, log, asks=True),
        window=WINDOW,
    )
    assert write_say(say_path(tmp_path), "work")

    async with _running(app) as (client, run):
        await _until(lambda: log == ["started"])
        await client.post("/run/stop")
        await _within_patience(asyncio.shield(run), "the run")

    assert log == ["started", "cancelled"]
    assert ends == ["stopped"]


async def test_a_stop_asked_for_twice_is_no_answer_to_the_next_question(tmp_path: Path) -> None:
    """The second request comes while the first one still ends the turn. A chat that is at work
    meanwhile was to take it as a "no" that nobody gave."""
    say: list[str] = []
    chat: list[str] = []

    class _IsAskedAgain(_Works):
        async def _turn(self) -> None:
            try:
                await super()._turn()
            finally:
                request_interrupt(interrupt_path(tmp_path))

    class _AsksLater(_Works):
        async def _turn(self) -> None:
            chat.append("at work")
            await _until(lambda: "cancelled" in say)
            await asyncio.sleep(0.2)
            await super()._turn()

    def agent_for(session: Session, prompter: Any) -> _Works:
        if not say:
            return _IsAskedAgain(session, prompter, say, asks=False)
        return _AsksLater(session, prompter, chat, asks=True)

    app, _ = _app(tmp_path, agent_for)
    assert write_say(say_path(tmp_path), "work")

    async with _running(app) as (client, _run):
        await _until(lambda: say == ["started"])
        waits = asyncio.create_task(client.post("/chat", json={"message": "work"}))
        await _until(lambda: chat == ["at work"])
        await client.post("/interrupt")
        await _within_patience(_until(lambda: say == ["started", "cancelled"]), "the turn")
        await _until(lambda: "started" in chat)
        await asyncio.sleep(0.2)
        assert chat == ["at work", "started"]  # the question is still open
        waits.cancel()


def _one_say_then_a_chat(
    tmp_path: Path, *, chat_asks: bool
) -> tuple[Any, list[str], list[str], list[str]]:
    """A server whose first turn a say starts and whose second one a chat does, with their logs."""
    say: list[str] = []
    chat: list[str] = []
    turns = [(say, False), (chat, chat_asks)]

    def agent_for(session: Session, prompter: Any) -> _Works:
        log, asks = turns.pop(0)
        return _Works(session, prompter, log, asks=asks)

    app, ends = _app(tmp_path, agent_for)
    assert write_say(say_path(tmp_path), "work")
    return app, say, chat, ends


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
async def test_a_stop_asked_for_again_once_the_turn_is_over_is_no_answer_either(
    tmp_path: Path, path: str
) -> None:
    app, say, chat, _ = _one_say_then_a_chat(tmp_path, chat_asks=True)

    async with _running(app) as (client, _run):
        await _until(lambda: say == ["started"])
        await client.post("/interrupt")
        await _within_patience(_until(lambda: say == ["started", "cancelled"]), "the turn")
        await asyncio.sleep(0.2)
        await client.post("/interrupt")  # nothing is left to stop
        waits = asyncio.create_task(client.post(path, json={"message": "work"}))
        await _until(lambda: bool(chat))
        await asyncio.sleep(0.2)
        assert chat == ["started"]  # the question is still open
        # A stop that is asked for now decides it, as before.
        await client.post("/interrupt")
        await _until(lambda: chat == ["started", "deny_once"])
        waits.cancel()


@pytest.mark.parametrize("whose", ["a say's", "another process's"])
async def test_a_chat_that_starts_leaves_the_stop_of_another_turn_alone(
    tmp_path: Path, whose: str
) -> None:
    app, say, chat, _ = _one_say_then_a_chat(tmp_path, chat_asks=False)
    interrupt = interrupt_path(tmp_path)

    async with _running(app) as (client, _run):
        await _until(lambda: say == ["started"])
        if whose != "a say's":
            await client.post("/interrupt")
            await _until(lambda: say == ["started", "cancelled"])
            await asyncio.sleep(0.2)
            busy_path(tmp_path).write_text(json.dumps({"pid": os.getpid() + 1}), encoding="utf-8")
        request_interrupt(interrupt)
        waits = asyncio.create_task(client.post("/chat", json={"message": "work"}))
        await _until(lambda: chat == ["started"])
        if whose == "a say's":
            await _within_patience(_until(lambda: say == ["started", "cancelled"]), "the say turn")
        else:
            assert interrupt.exists()  # the terminal's turn reads it from there
        waits.cancel()


async def test_a_chat_that_starts_leaves_the_answer_to_another_chats_question(
    tmp_path: Path,
) -> None:
    """A chat's prompt looks for the file every 0.3 s. Another chat can start in between."""
    first: list[str] = []
    second: list[str] = []

    class _LooksLater(_Works):
        async def _turn(self) -> None:
            self.prompter._poll = 0.3
            await super()._turn()

    def agent_for(session: Session, prompter: Any) -> _Works:
        if not first:
            return _LooksLater(session, prompter, first, asks=True)
        return _Works(session, prompter, second, asks=False)

    app, _ = _app(tmp_path, agent_for)

    async with _running(app) as (client, _run):
        asks = asyncio.create_task(client.post("/chat", json={"message": "work"}))
        await _until(lambda: first == ["started"])
        await asyncio.sleep(0.05)  # its prompt has looked once
        await client.post("/interrupt")
        works = asyncio.create_task(client.post("/chat", json={"message": "work"}))
        await _until(lambda: second == ["started"])
        assert first == ["started"], "premise: the prompt has not looked again yet"
        await _until(lambda: first == ["started", "deny_once"])
        asks.cancel()
        works.cancel()


async def test_an_interrupt_that_nobody_looks_for_answers_no_later_question(
    tmp_path: Path,
) -> None:
    """A chat's turn never looks for the file. The next chat's first question is not its answer."""
    logs: list[list[str]] = []

    def agent_for(session: Session, prompter: Any) -> _Works:
        logs.append([])
        return _Works(session, prompter, logs[-1], asks=len(logs) == 2)

    app, _ = _app(tmp_path, agent_for)

    async with _running(app) as (client, _run):
        works = asyncio.create_task(client.post("/chat", json={"message": "work"}))
        await _until(lambda: logs == [["started"]])
        request_interrupt(interrupt_path(tmp_path))
        asks = asyncio.create_task(client.post("/chat", json={"message": "work"}))
        await _until(lambda: logs == [["started"], ["started"]])
        await asyncio.sleep(0.2)
        assert logs == [["started"], ["started"]]  # the question is still open
        works.cancel()
        asks.cancel()


async def test_an_interrupt_that_a_chats_prompt_takes_still_ends_the_say_turn(
    tmp_path: Path,
) -> None:
    """The file is the workspace's, for the turn that a say started. A chat that waits on a
    permission at the same time looks for it too."""
    app, say, chat, _ = _one_say_then_a_chat(tmp_path, chat_asks=True)

    async with _running(app) as (client, _run):
        await _until(lambda: say == ["started"])
        waits = asyncio.create_task(client.post("/chat", json={"message": "work"}))
        await _until(lambda: chat == ["started"])
        await client.post("/interrupt")
        await _within_patience(_until(lambda: say == ["started", "cancelled"]), "the say turn")
        assert chat == ["started", "deny_once"]  # there it decides the one call, as before
        waits.cancel()


class _Keeps(Tool):
    """Writes a line to a file."""

    spec = ToolSpec(
        name="keep", description="Keep.", required_permission=PermissionTier.WORKSPACE_WRITE
    )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        with (Path(ctx.workspace_root) / "kept.txt").open("a", encoding="utf-8") as file:
            file.write("line\n")
        return ToolResult.ok(output="kept")


class _KeepsTrying(Provider):
    """A model that asks for the same call again whatever came of the last one."""

    def __init__(self) -> None:
        self.calls = 0

    async def acomplete(self, messages: list[Message], **kwargs: Any) -> LLMResult:
        self.calls += 1
        call = ToolCall(id=f"k{self.calls}", name="keep", arguments={"try": self.calls})
        return LLMResult(tool_calls=[call])

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=100_000)


async def test_no_model_call_follows_a_stop_at_the_prompt_and_the_call_reads_as_not_run(
    tmp_path: Path,
) -> None:
    """The same with the real loop: the model is not told "no", and does not try again."""
    model = _KeepsTrying()
    store = SessionStore(base_dir=tmp_path / "sessions")
    loops: list[AgentLoop] = []
    asked: list[bool] = []

    def real_loop(session: Session, prompter: Any) -> AgentLoop:
        prompter._poll = 0
        told = prompter._waiting
        prompter._waiting = lambda waits: (asked.append(waits), told(waits))
        registry = ToolRegistry()
        registry.register(_Keeps())
        loops.append(
            AgentLoop(
                model,
                registry,
                session,
                permission_policy=PermissionPolicy(PermissionMode.ASK, prompter=prompter),
                settings=load_settings(workspace_root=tmp_path),
                store=store,
            )
        )
        return loops[-1]

    app, _ = _app(tmp_path, real_loop)
    assert write_say(say_path(tmp_path), "work")
    async with _running(app):
        await _until(lambda: asked == [True])
        request_interrupt(interrupt_path(tmp_path))
        await _within_patience(_until(lambda: bool(loops[0].session.turn_ends)), "the turn")

    assert model.calls == 1
    assert not (tmp_path / "kept.txt").exists()
    saved = store.load(loops[0].session.id)
    assert [end.stop_reason for end in saved.turn_ends] == ["interrupted"]
    [answer] = [b for m in saved.messages for b in m.blocks if isinstance(b, ToolResultBlock)]
    assert answer.output.startswith("Not executed: the turn was cut off")


# ── a chat turn when the ending's window closes ────────────────────────────────


@pytest.mark.parametrize("asks", [False, True], ids=["working", "at a prompt"])
@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
@pytest.mark.parametrize(
    ("watch", "beat"),
    [
        pytest.param(0.05, NEVER, id="watcher-alone"),
        pytest.param(NEVER, 0.05, id="beat-loop-alone"),
        pytest.param(None, None, id="shipped-periods"),
    ],
)
async def test_an_ending_whose_window_closed_ends_a_chat_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    watch: float | None,
    beat: float | None,
    path: str,
    asks: bool,
) -> None:
    """Two clocks can notice that the window closed, and whichever does ends the turn."""
    if watch is not None:
        monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", watch)
    if beat is not None:
        monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", 0.05)
    log: list[str] = []
    app, _ = _app(
        tmp_path,
        lambda session, prompter: _Works(session, prompter, log, asks=asks),
        window=WINDOW,
    )

    async with _running(app) as (client, _run):
        await asyncio.sleep(0.1)  # the loop is between two beats
        if beat == NEVER:
            monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", NEVER)
            await asyncio.sleep(0.1)  # and sleeps through the test from here on
        turn = asyncio.create_task(client.post(path, json={"message": "work"}))
        await _until(lambda: log == ["started"])
        await client.post("/run/stop")
        stopped = time.monotonic()
        answer = await _within_patience(turn, "the chat turn")

    assert time.monotonic() - stopped >= WINDOW - 0.05  # it had its window
    # The file is written beside the Stop, so a prompt can still read a "no" from it as it ends.
    assert [step for step in log if step != "deny_once"] == ["started", "cancelled"]
    if path == "/chat":
        assert answer.json()["stop_reason"] == "interrupted"
    else:
        last = [line for line in answer.text.splitlines() if line.startswith("data:")][-1]
        assert json.loads(last[len("data:") :]) == {"event": "status", "message": "interrupted"}


@pytest.mark.parametrize("window", [None, 0.0], ids=["no ending", "no reserve"])
async def test_a_stop_without_a_window_still_lets_the_chat_turn_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, window: float | None
) -> None:
    """With no ending configured, or no time for it, nothing bounds the turn in flight, as
    ``docs/CONFIG.md`` says."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.05)
    log: list[str] = []
    app, ends = _app(
        tmp_path,
        lambda session, prompter: _Works(session, prompter, log, asks=False),
        window=window,
    )

    async with _running(app) as (client, run):
        turn = asyncio.create_task(client.post("/chat", json={"message": "work"}))
        await _until(lambda: log == ["started"])
        await client.post("/run/stop")
        await _within_patience(asyncio.shield(run), "the run")
        await asyncio.sleep(0.2)
        assert log == ["started"]
        turn.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await turn

    assert ends == ["stopped"]


async def test_a_server_that_shuts_down_ends_a_turn_that_waits_on_a_permission(
    tmp_path: Path,
) -> None:
    """A stop of the process writes the same file (ADR-0322). A turn that lost it to its prompt was
    waited for until the process had to go, and cut off there."""
    log: list[str] = []
    app, ends = _app(
        tmp_path,
        lambda session, prompter: _Works(session, prompter, log, asks=True),
        window=4 * PATIENCE,  # how long the server would wait for the turn
    )
    assert write_say(say_path(tmp_path), "work")
    await app.state.start_consumer()
    await _until(lambda: log == ["started"])
    await _within_patience(app.state.stop_consumer(), "the server")
    assert log == ["started", "cancelled"]
    assert ends == ["stopped"]


@pytest.mark.parametrize("bound", ["cap", "window"])
@pytest.mark.parametrize("door", ["a say", "/chat"])
async def test_a_run_that_is_over_leaves_no_interrupt_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, door: str, bound: str
) -> None:
    """The file that stopped the last turn would be read as a "no" by the next run's first
    prompt."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.05)
    log: list[str] = []
    written: list[Path] = []

    def request(path: Path) -> None:
        written.append(path)
        request_interrupt(path)

    monkeypatch.setattr("zakcode.server.app.request_interrupt", request)
    app, _ = _app(
        tmp_path,
        lambda session, prompter: _Works(session, prompter, log, asks=False),
        # The turn has to start before the cap ends the run, and a say waits for the next idle
        # beat (_IDLE_BEAT_SECONDS). The cap leaves more than a second past it for a busy machine.
        **({"run_max_duration": 2.0} if bound == "cap" else {"window": WINDOW}),
    )

    async with _running(app) as (client, run):
        await asyncio.sleep(0.1)
        monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", 0.8)
        if door == "/chat":
            turn = asyncio.create_task(client.post("/chat", json={"message": "work"}))
        else:
            assert write_say(say_path(tmp_path), "work")
        await _until(lambda: log == ["started"])
        if bound == "window":
            await client.post("/run/stop")
        await _within_patience(asyncio.shield(run), "the run")
        if door == "/chat":
            await _within_patience(turn, "the chat turn")

    assert log == ["started", "cancelled"]
    assert written == [interrupt_path(tmp_path)]  # the watcher did write it
    assert not interrupt_path(tmp_path).exists()


@pytest.mark.parametrize("turn", ["at work", "none"])
@pytest.mark.parametrize("line", [False, True], ids=["no line", "a line"])
@pytest.mark.parametrize("bound", ["cap", "stop"])
async def test_a_disk_that_takes_no_file_does_not_keep_the_run_from_ending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    bound: str,
    line: bool,
    turn: str,
) -> None:
    """Neither the line that ends the run nor the interrupt can be written."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.05)
    caplog.set_level("INFO", logger="zakcode.server")

    def full(path: Path, text: str = "") -> bool:
        raise OSError(28, "No space left on device", str(path))

    monkeypatch.setattr("zakcode.server.app.request_interrupt", full)
    monkeypatch.setattr("zakcode.server.app.write_say", full)
    log: list[str] = []
    app, ends = _app(
        tmp_path,
        lambda session, prompter: _Works(session, prompter, log, asks=False),
        window=WINDOW if line else None,
        **({"run_max_duration": 0.6} if bound == "cap" else {}),
    )
    if turn == "at work":
        assert write_say(say_path(tmp_path), "work")

    async with _running(app) as (client, run):
        if turn == "at work":
            await _until(lambda: log == ["started"])
        if bound == "stop":
            answer = await client.post("/run/stop")
            assert answer.json() == {"stopping": True, "reason": "stopped"}
        if bound == "stop" and turn == "at work" and not line:
            await asyncio.sleep(WINDOW)
            assert log == ["started"]  # such a stop lets the turn finish: it bounds nothing
            return
        await _within_patience(asyncio.shield(run), "the run")

    assert log == ([] if turn == "none" else ["started", "cancelled"])
    assert ends == ["duration_cap" if bound == "cap" else "stopped"]
    assert "taken after" not in caplog.text  # nobody read a line that was never there


async def test_the_line_goes_in_once_the_disk_takes_files_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    tries: list[str] = []

    def full_for_a_while(path: Path, text: str) -> bool:
        tries.append(text)
        if len(tries) < 3:
            raise OSError(28, "No space left on device", str(path))
        return write_say(path, text)

    monkeypatch.setattr("zakcode.server.app.write_say", full_for_a_while)
    monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", 0.05)
    said: list[str] = []
    app, ends = _app(
        tmp_path, lambda session, prompter: _TakesItsTime(session, said, takes=0), window=60.0
    )

    async with _running(app) as (client, run):
        await client.post("/run/stop")
        await _within_patience(asyncio.shield(run), "the run")  # it did not wait for its window

    assert said == [LINE]
    assert tries == [LINE] * 3
    assert ends == ["stopped"]
    assert "could not write" in caplog.text  # and not that a person's message was in the slot


# ── a run that is told to end twice ────────────────────────────────────────────


@pytest.mark.parametrize("first", ["duration_cap", "idle", "stopped"])
async def test_the_first_reason_to_end_a_run_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    """The clock ends the run, or a person does, and the platform's money cap asks again while the
    run wraps up. The ending is the first one's, and it is told once."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.05)
    monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", 0.05)
    bounds = {"duration_cap": {"run_max_duration": 0.2 + WINDOW}, "idle": {"run_idle_timeout": 0.2}}
    lines: list[str] = []
    app, ends = _app(
        tmp_path,
        lambda session, prompter: _TakesItsTime(session, lines, takes=0.25),
        window=WINDOW,
        **bounds.get(first, {}),
    )

    async with _running(app) as (client, run):
        if first == "stopped":
            assert (await client.post("/run/stop")).json() == {"stopping": True, "reason": first}
        await _until(lambda: lines == [LINE])  # the run wraps up
        again = await client.post("/run/stop", json={"reason": "budget_exhausted"})
        assert again.json() == {"stopping": True, "reason": first}
        await _within_patience(asyncio.shield(run), "the run")
        late = await client.post("/run/stop", json={"reason": "budget_exhausted"})

    assert late.json() == {"stopping": False, "ended": True, "reason": first}
    assert ends == [first]
    assert lines == [LINE]
    marker = (tmp_path / ".run-stop-reason").read_text(encoding="utf-8")
    assert marker.splitlines()[1] == first


async def test_a_second_stop_does_not_let_a_run_whose_time_is_spent_start_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that ends on its cap stays ended when its supervisor restarts it on the same boot
    (ADR-0256). A second stop that renamed the ending undid that: the restarted process opened a
    new run, with a new clock, on whatever the inbox held."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.05)
    monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", 0.05)
    monkeypatch.setattr("zakcode.server.app._boot_id", lambda: "this-boot")
    lines: list[str] = []

    def agent_for(session: Session, prompter: Any) -> _TakesItsTime:  # noqa: ARG001
        return _TakesItsTime(session, lines, takes=0.25)

    app, ends = _app(tmp_path, agent_for, window=WINDOW, run_max_duration=0.2 + WINDOW)
    async with _running(app) as (client, run):
        await _until(lambda: lines == [LINE])
        await client.post("/run/stop", json={"reason": "budget_exhausted"})
        await _within_patience(asyncio.shield(run), "the run")
    assert ends == ["duration_cap"]

    assert write_say(say_path(tmp_path), "work")
    restarted, _ = _app(tmp_path, agent_for, window=WINDOW, run_max_duration=NEVER)
    await restarted.state.start_consumer()
    await asyncio.sleep(0.5)  # ten beats of a run, had one been opened
    assert not hasattr(restarted.state, "deadline_watcher")  # none was, so no clock was armed
    assert lines == [LINE]
