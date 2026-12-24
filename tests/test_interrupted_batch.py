"""A turn cut off while a batch of tool calls runs keeps what is known about each call (ADR-0456).

A batch's results enter the history together, once every call has one. A turn that was cancelled,
whose stream was closed, or whose process was killed never got there, so the results of the calls
that HAD finished were lost, and the next turn was told the same thing about every call: nobody
knows whether it ran. A model that reads that does the finished work again.

The tools here write to a plain file, so a repeated call shows as a repeated line.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import textwrap
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest

from zakcode.agent.compact import Compactor
from zakcode.agent.loop import AgentLoop
from zakcode.config import load_settings
from zakcode.events import AgentToolCall, AgentToolProgress, AgentToolResult
from zakcode.hooks import HookEvent, HookManager, HookPayload, HookSpec
from zakcode.messages import Message, ToolResultBlock
from zakcode.permissions import (
    PermissionMode,
    PermissionOutcome,
    PermissionPolicy,
    PermissionRequest,
    PermissionTier,
)
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.session.store import Session, SessionStore
from zakcode.tools.base import (
    ConcurrencyClass,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    ToolSpec,
)
from zakcode.tools.builtins.schedule_wakeup import ScheduleWakeupTool
from zakcode.tools.builtins.update_plan import UpdatePlanTool

BOTH = pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])


# ── tools and models ───────────────────────────────────────────────────────────


class Add(Tool):
    """Adds one line to the ledger. ``then_wait`` keeps the call running after it wrote."""

    spec = ToolSpec(
        name="add",
        description="Add a line.",
        required_permission=PermissionTier.WORKSPACE_WRITE,
    )

    def __init__(self, ledger: Path) -> None:
        self.ledger = ledger
        self.waiting = asyncio.Event()

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        with self.ledger.open("a", encoding="utf-8") as fh:
            fh.write(f"{args['line']}\n")
        if args.get("then_wait"):
            self.waiting.set()
            await asyncio.Event().wait()
        return ToolResult.ok(output=f"added {args['line']}")


class Look(Tool):
    """Reads only. ``wait`` keeps it running."""

    spec = ToolSpec(
        name="look",
        description="Look.",
        required_permission=PermissionTier.READ_ONLY,
        concurrency=ConcurrencyClass.READ_ONLY_SAFE,
    )

    def __init__(self) -> None:
        self.waiting = asyncio.Event()

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if args.get("wait"):
            self.waiting.set()
            await asyncio.Event().wait()
        return ToolResult.ok(output="seen")


class Delegate(Tool):
    """Stands in for the task tool: its sub-agent took two steps and is done."""

    spec = ToolSpec(
        name="task",
        description="Delegate.",
        required_permission=PermissionTier.WORKSPACE_WRITE,
    )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        assert ctx.progress is not None
        for step in ("s1", "s2"):
            ctx.progress("general-purpose", AgentToolCall(id=step, name="look", arguments={}))
        return ToolResult.ok(output="the report")


def _add(call_id: str, line: str, **more: Any) -> ToolCall:
    return ToolCall(id=call_id, name="add", arguments={"line": line, **more})


class Scripted(Provider):
    """Replays its replies, then says it is done. Keeps the messages of every call."""

    def __init__(self, replies: list[LLMResult]) -> None:
        self.replies = list(replies)
        self.requests: list[list[Message]] = []

    async def acomplete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        self.requests.append(list(messages))
        return self.replies.pop(0) if self.replies else LLMResult(text="All done.")

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=100_000)


class DoesItsList(Scripted):
    """A model with a list of lines to add: it asks for every line no result shows as added."""

    def __init__(self, first: LLMResult, lines: list[str]) -> None:
        super().__init__([first])
        self.lines = lines

    async def acomplete(self, messages: list[Message], **kwargs: Any) -> LLMResult:
        if self.replies:
            return await super().acomplete(messages, **kwargs)
        self.requests.append(list(messages))
        shown = {b.output for m in messages for b in m.blocks if isinstance(b, ToolResultBlock)}
        left = [line for line in self.lines if f"added {line}" not in shown]
        turn = len(self.requests)
        calls = [_add(f"again-{turn}-{i}", line) for i, line in enumerate(left)]
        return LLMResult(tool_calls=calls) if calls else LLMResult(text="All done.")


def _loop(
    tmp_path: Path,
    provider: Provider,
    tools: list[Tool],
    *,
    session: Session | None = None,
    store: SessionStore | None = None,
    policy: PermissionPolicy | None = None,
    hooks: HookManager | None = None,
    compactor: Compactor | None = None,
    **settings: Any,
) -> AgentLoop:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return AgentLoop(
        provider,
        registry,
        session or Session(cwd=str(tmp_path), model="scripted/test"),
        permission_policy=policy or PermissionPolicy(PermissionMode.ALLOW),
        settings=load_settings(workspace_root=tmp_path, **settings),
        store=store,
        hook_manager=hooks,
        compactor=compactor,
    )


async def _turn(loop: AgentLoop, text: str, *, stream: bool) -> None:
    if not stream:
        await loop.arun_turn(text)
        return
    async for _ in loop.astream_turn(text):
        pass


async def _cut_off(loop: AgentLoop, started: asyncio.Event, *, stream: bool) -> None:
    """Run a turn and cancel it once ``started`` is set, as an interrupt does."""
    turn = asyncio.create_task(_turn(loop, "start", stream=stream))
    await asyncio.wait_for(started.wait(), timeout=10)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn


def _hold_after(tool: str) -> tuple[HookManager, asyncio.Event]:
    """Hooks that keep a call to ``tool`` running after the tool did its work."""
    hooks, waiting = HookManager(), asyncio.Event()

    async def wait(payload: HookPayload) -> None:
        if payload.tool_name == tool:
            waiting.set()
            await asyncio.Event().wait()

    hooks.register(HookEvent.POST_TOOL_USE, wait)
    return hooks, waiting


def _answers(message: Message) -> dict[str, ToolResultBlock]:
    return {b.tool_use_id: b for b in message.blocks if isinstance(b, ToolResultBlock)}


# ── what the history says ──────────────────────────────────────────────────────


@BOTH
async def test_each_call_of_a_cut_off_batch_says_what_is_known_about_it(
    tmp_path: Path, stream: bool
) -> None:
    add = Add(tmp_path / "ledger.txt")
    batch = [_add("a", "one"), _add("b", "two", then_wait=True), _add("c", "three")]
    store = SessionStore(base_dir=tmp_path / "sessions")
    loop = _loop(tmp_path, Scripted([LLMResult(tool_calls=batch)]), [add], store=store)

    await _cut_off(loop, add.waiting, stream=stream)

    assert add.ledger.read_text().split() == ["one", "two"], "premise"
    for session in (loop.session, store.load(loop.session.id)):  # in memory and on disk
        answers = _answers(session.messages[-1])
        assert list(answers) == ["a", "b", "c"]
        assert (answers["a"].is_error, answers["a"].output) == (False, "added one")
        assert answers["b"].is_error and answers["b"].output.startswith("Interrupted")
        assert "Check its effects before repeating it" in answers["b"].output
        assert answers["c"].is_error and answers["c"].output.startswith("Not executed")
        [end] = session.turn_ends
        assert (end.stop_reason, end.after) == ("interrupted", 3)  # after the answers


@BOTH
async def test_a_model_that_goes_on_after_an_interrupt_does_not_repeat_finished_work(
    tmp_path: Path, stream: bool
) -> None:
    look = Look()
    add = Add(tmp_path / "ledger.txt")
    batch = [
        _add("a", "one"),
        _add("b", "two"),
        ToolCall(id="l", name="look", arguments={"wait": True}),
        _add("c", "three"),
    ]
    model = DoesItsList(LLMResult(tool_calls=batch), ["one", "two", "three"])
    loop = _loop(tmp_path, model, [add, look])
    await _cut_off(loop, look.waiting, stream=stream)

    await _turn(loop, "continue", stream=stream)

    assert add.ledger.read_text().split() == ["one", "two", "three"]
    assert len(model.requests) == 3  # the first batch, the one line left, the answer


async def test_a_stream_closed_between_two_calls_keeps_the_first(tmp_path: Path) -> None:
    """A client that goes away closes the stream where it stands, with no call running."""
    add = Add(tmp_path / "ledger.txt")
    batch = [_add("a", "one"), _add("b", "two")]
    store = SessionStore(base_dir=tmp_path / "sessions")
    loop = _loop(tmp_path, Scripted([LLMResult(tool_calls=batch)]), [add], store=store)

    stream: AsyncIterator[Any] = loop.astream_turn("start")
    async for event in stream:
        if isinstance(event, AgentToolResult):
            break
    await stream.aclose()  # type: ignore[attr-defined]

    answers = _answers(store.load(loop.session.id).messages[-1])
    assert add.ledger.read_text().split() == ["one"], "premise"
    assert answers["a"].output == "added one"
    assert answers["b"].output.startswith("Not executed")


async def test_a_stream_closed_on_a_delegations_last_steps_keeps_its_result(tmp_path: Path) -> None:
    """The steps reach the stream one by one, and the last ones after the delegation ended."""
    batch = [ToolCall(id="d", name="task", arguments={}), _add("a", "one")]
    tools = [Delegate(), Add(tmp_path / "ledger.txt")]
    loop = _loop(tmp_path, Scripted([LLMResult(tool_calls=batch)]), tools)

    stream: AsyncIterator[Any] = loop.astream_turn("start")
    async for event in stream:
        if isinstance(event, AgentToolProgress):
            break
    await stream.aclose()  # type: ignore[attr-defined]

    answers = _answers(loop.session.messages[-1])
    assert (answers["d"].is_error, answers["d"].output) == (False, "the report")
    assert answers["a"].output.startswith("Not executed")


async def test_a_stream_closed_before_any_call_ran_says_none_did(tmp_path: Path) -> None:
    add = Add(tmp_path / "ledger.txt")
    loop = _loop(tmp_path, Scripted([LLMResult(tool_calls=[_add("a", "one")])]), [add])

    stream: AsyncIterator[Any] = loop.astream_turn("start")
    async for event in stream:
        if isinstance(event, AgentToolCall):
            break
    await stream.aclose()  # type: ignore[attr-defined]

    assert not add.ledger.exists(), "premise"
    assert _answers(loop.session.messages[-1])["a"].output.startswith("Not executed")


@BOTH
async def test_a_call_cut_off_at_the_permission_prompt_did_not_run(
    tmp_path: Path, stream: bool
) -> None:
    class NobodyAnswers:
        def __init__(self) -> None:
            self.asked = asyncio.Event()

        async def confirm(self, request: PermissionRequest) -> PermissionOutcome:
            self.asked.set()
            await asyncio.Event().wait()
            raise AssertionError("never answered")

    prompter = NobodyAnswers()
    add = Add(tmp_path / "ledger.txt")
    policy = PermissionPolicy(PermissionMode.ASK, prompter=prompter)
    model = Scripted([LLMResult(tool_calls=[_add("a", "one")])])
    loop = _loop(tmp_path, model, [add], policy=policy)

    await _cut_off(loop, prompter.asked, stream=stream)

    assert not add.ledger.exists(), "premise"
    assert _answers(loop.session.messages[-1])["a"].output.startswith("Not executed")


@BOTH
async def test_a_call_that_only_reads_is_safe_to_run_again(tmp_path: Path, stream: bool) -> None:
    look = Look()
    batch = [
        ToolCall(id="a", name="look", arguments={"wait": True}),
        ToolCall(id="b", name="look", arguments={}),
    ]
    loop = _loop(tmp_path, Scripted([LLMResult(tool_calls=batch)]), [look])

    await _cut_off(loop, look.waiting, stream=stream)

    answers = _answers(loop.session.messages[-1])
    assert list(answers) == ["a", "b"]
    assert all(a.is_error and "safe to run again" in a.output for a in answers.values())


@BOTH
async def test_a_save_that_fails_mid_batch_does_not_lose_the_finished_call(
    tmp_path: Path, stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The turn ends there, as with any save that fails, and before the next call runs."""
    add = Add(tmp_path / "ledger.txt")
    batch = [_add("a", "one"), _add("b", "two")]
    store = SessionStore(base_dir=tmp_path / "sessions")
    loop = _loop(tmp_path, Scripted([LLMResult(tool_calls=batch)]), [add], store=store)
    save = store.save

    def disk_full_mid_batch(session: Session) -> Path:
        if session.open_batch is not None and session.open_batch.results:
            raise OSError("No space left on device")
        return save(session)

    monkeypatch.setattr(store, "save", disk_full_mid_batch)

    with pytest.raises(OSError, match="No space left"):
        await _turn(loop, "start", stream=stream)

    answers = _answers(store.load(loop.session.id).messages[-1])
    assert add.ledger.read_text().split() == ["one"]
    assert answers["a"].output == "added one"
    assert answers["b"].output.startswith("Not executed")


@BOTH
async def test_a_withheld_batch_says_which_of_its_calls_ran(tmp_path: Path, stream: bool) -> None:
    """The plan-first gate refuses the write and lets the wake-up beside it run (ADR-0247)."""
    hooks, waiting = _hold_after("ScheduleWakeup")
    wake = {"prompt": "look again", "delaySeconds": 60}
    batch = [_add("a", "one"), ToolCall(id="w", name="ScheduleWakeup", arguments=wake)]
    tools = [Add(tmp_path / "ledger.txt"), ScheduleWakeupTool()]
    model = Scripted([LLMResult(tool_calls=batch)])
    loop = _loop(tmp_path, model, tools, hooks=hooks, require_plan=True)

    await _cut_off(loop, waiting, stream=stream)

    assert loop.wakeup_slot.pending() is not None, "premise"
    answers = _answers(loop.session.messages[-1])
    assert answers["a"].data == {"plan_first": True}
    assert answers["w"].output.startswith("Interrupted")


@BOTH
async def test_a_restart_boundary_says_which_of_its_calls_ran(
    tmp_path: Path, stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A newer build is taken at a skill call: that call is refused, the plan update beside it
    runs (ADR-0101)."""
    monkeypatch.setattr("zakcode.agent.loop.install_changed", lambda: ("old", "new"))
    hooks, waiting = _hold_after("update_plan")
    batch = [
        ToolCall(id="s", name="Skill", arguments={"skill": "work"}),
        ToolCall(id="p", name="update_plan", arguments={"tasks": [{"title": "go on"}]}),
    ]
    model = Scripted([LLMResult(tool_calls=batch)])
    loop = _loop(tmp_path, model, [UpdatePlanTool()], hooks=hooks)

    await _cut_off(loop, waiting, stream=stream)

    answers = _answers(loop.session.messages[-1])
    assert answers["s"].data == {"restart": True}
    assert answers["p"].output.startswith("Interrupted")


@BOTH
async def test_a_batch_that_finishes_is_stored_as_before(tmp_path: Path, stream: bool) -> None:
    add = Add(tmp_path / "ledger.txt")
    batch = [_add("a", "one"), _add("b", "two")]
    loop = _loop(tmp_path, Scripted([LLMResult(tool_calls=batch)]), [add])

    await _turn(loop, "start", stream=stream)

    roles = [m.role for m in loop.session.messages]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert [b.output for b in _answers(loop.session.messages[2]).values()] == [
        "added one",
        "added two",
    ]
    assert loop.session.open_batch is None


# ── a process that was killed ──────────────────────────────────────────────────

_CHILD = """
import asyncio, sys
from pathlib import Path
sys.path.insert(0, {tests!r})
from test_interrupted_batch import Add, Scripted, _add, _loop
from zakcode.providers.base import LLMResult
from zakcode.session.store import Session, SessionStore

root = Path({root!r})
add = Add(root / "ledger.txt")
batch = [_add("a", "one"), _add("b", "two", then_wait=True), _add("c", "three")]
session = Session(id="killed", cwd=str(root), model="scripted/test")
store = SessionStore(base_dir=root / "sessions")
loop = _loop(root, Scripted([LLMResult(tool_calls=batch)]), [add], session=session, store=store)

async def main():
    if {stream!r}:
        async for _ in loop.astream_turn("start"):
            pass
    else:
        await loop.arun_turn("start")

asyncio.run(main())
"""


def _wait_for(condition: Callable[[], bool], process: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 60
    while not condition():
        assert process.poll() is None, "the process ended by itself"
        assert time.monotonic() < deadline, "the process never got there"
        time.sleep(0.05)


@BOTH
async def test_a_killed_process_leaves_what_had_finished(tmp_path: Path, stream: bool) -> None:
    """Nothing can run at the kill, so what is known has to be on disk already."""
    ledger = tmp_path / "ledger.txt"
    child = _CHILD.format(tests=str(Path(__file__).parent), root=str(tmp_path), stream=stream)
    process = subprocess.Popen([sys.executable, "-c", textwrap.dedent(child)])
    try:
        _wait_for(lambda: ledger.exists() and "two" in ledger.read_text(), process)
    finally:
        process.kill()
        process.wait(timeout=30)

    store = SessionStore(base_dir=tmp_path / "sessions")
    model = Scripted([])
    loop = _loop(tmp_path, model, [Add(ledger)], session=store.load("killed"), store=store)
    await _turn(loop, "continue", stream=stream)

    answers = _answers(model.requests[0][2])
    assert ledger.read_text().split() == ["one", "two"]
    assert (answers["a"].is_error, answers["a"].output) == (False, "added one")
    assert answers["b"].output.startswith("Interrupted")
    assert answers["c"].output.startswith("Not executed")


@BOTH
async def test_a_history_an_older_build_cut_off_claims_nothing(
    tmp_path: Path, stream: bool
) -> None:
    """An older build kept no account of the batch, so nothing is said about it here. The provider
    layer answers the calls of such a history in the request (``test_unanswered_tool_calls.py``)."""
    session = Session(cwd=str(tmp_path), model="scripted/test")
    session.add_message(Message.user("start"))
    call = LLMResult(tool_calls=[_add("a", "one")])
    session.add_message(AgentLoop._assistant_message(call))
    session.open_batch = None  # what loading such a document gives
    model = Scripted([])
    loop = _loop(tmp_path, model, [Add(tmp_path / "ledger.txt")], session=session)

    await _turn(loop, "continue", stream=stream)

    assert [m.role for m in model.requests[0]] == ["user", "assistant", "user"]


async def _left_by_a_kill(tmp_path: Path) -> Session:
    """What is on disk while the second of three calls runs, late in a longer conversation."""
    add = Add(tmp_path / "ledger.txt")
    batch = [_add("a", "one"), _add("b", "two", then_wait=True), _add("c", "three")]
    store = SessionStore(base_dir=tmp_path / "sessions")
    session = Session(cwd=str(tmp_path), model="scripted/test")
    for number in range(12):
        session.add_message(Message.user(f"line {number}"))
    model = Scripted([LLMResult(tool_calls=batch)])
    turn = asyncio.create_task(
        _loop(tmp_path, model, [add], session=session, store=store).arun_turn("start")
    )
    await asyncio.wait_for(add.waiting.wait(), timeout=10)
    left = store.load(session.id)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    return left


@pytest.mark.parametrize("asked_for", [True, False], ids=["resume", "full window"])
@BOTH
async def test_a_compaction_before_the_next_turn_does_not_lose_what_had_finished(
    tmp_path: Path, stream: bool, asked_for: bool
) -> None:
    """A SessionStart hook speaks after a compaction, and what it says enters the history."""
    speak = "import json, sys; json.load(sys.stdin)['source'] == 'compact' and print('go on')"
    hook = HookSpec(event=HookEvent.SESSION_START, command=[sys.executable, "-c", speak])
    model = Scripted([LLMResult(text="a summary")])
    model.count_tokens = lambda messages, **_: 0 if asked_for else 10_000 * len(messages)  # type: ignore[method-assign]
    session = await _left_by_a_kill(tmp_path)
    loop = _loop(
        tmp_path,
        model,
        [Add(tmp_path / "ledger.txt")],
        session=session,
        hooks=HookManager([hook]),
        compactor=Compactor(),
    )

    if asked_for:
        assert await loop.compact_now(trigger="resume")
    await _turn(loop, "continue", stream=stream)

    texts = [m.text for m in loop.session.messages]
    assert any("a summary" in text for text in texts), "premise"
    assert any("go on" in text for text in texts), "premise"
    results = [m for m in loop.session.messages if m.role == "tool"]
    [answers] = [_answers(m) for m in results]
    assert (answers["a"].is_error, answers["a"].output) == (False, "added one")
    assert answers["b"].output.startswith("Interrupted")
    assert answers["c"].output.startswith("Not executed")


# ── a stream nobody closed ─────────────────────────────────────────────────────


async def _dropped(loop: AgentLoop, at: type[AgentToolProgress | AgentToolResult]) -> Any:
    """A turn's stream whose reader walked off at its first such event, without closing it."""
    stream = loop.astream_turn("start")
    async for event in stream:
        if isinstance(event, at):
            break
    return stream


@pytest.mark.parametrize("at", [AgentToolResult, AgentToolProgress], ids=["call", "delegation"])
async def test_a_dropped_stream_leaves_the_next_turn_of_its_loop_alone(
    tmp_path: Path, at: type[AgentToolProgress | AgentToolResult]
) -> None:
    """Python closes such a stream when it collects it, here while the next turn runs a call."""
    add = Add(tmp_path / "ledger.txt")
    first = _add("a", "one")
    if at is AgentToolProgress:
        first = ToolCall(id="a", name="task", arguments={})
    model = Scripted(
        [
            LLMResult(tool_calls=[first, _add("b", "two")]),
            LLMResult(tool_calls=[_add("c", "three", then_wait=True), _add("d", "four")]),
        ]
    )
    store = SessionStore(base_dir=tmp_path / "sessions")
    loop = _loop(tmp_path, model, [add, Delegate()], store=store)
    dropped = await _dropped(loop, at)

    turn = asyncio.create_task(loop.arun_turn("continue"))
    await asyncio.wait_for(add.waiting.wait(), timeout=10)
    before = loop.session.model_dump()
    await dropped.aclose()

    assert loop.session.model_dump() == before
    assert store.load(loop.session.id).turn_ends == []
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn


@pytest.mark.parametrize("at", [AgentToolResult, AgentToolProgress], ids=["call", "delegation"])
async def test_a_dropped_stream_does_not_save_over_a_turn_of_another_loop(
    tmp_path: Path, at: type[AgentToolProgress | AgentToolResult]
) -> None:
    ledger = tmp_path / "ledger.txt"
    store = SessionStore(base_dir=tmp_path / "sessions")
    first_call = _add("a", "one")
    if at is AgentToolProgress:
        first_call = ToolCall(id="a", name="task", arguments={})
    model = Scripted([LLMResult(tool_calls=[first_call, _add("b", "two")])])
    first = _loop(tmp_path, model, [Add(ledger), Delegate()], store=store)
    dropped = await _dropped(first, at)
    left = first.session.model_dump()

    model = DoesItsList(LLMResult(tool_calls=[_add("c", "two")]), ["two"])
    taken = store.load(first.session.id)
    second = _loop(tmp_path, model, [Add(ledger)], session=taken, store=store)
    await second.arun_turn("continue")
    assert ledger.read_text().split()[-1:] == ["two"], "premise"
    done = store.load(first.session.id)
    await dropped.aclose()

    assert store.load(first.session.id) == done
    left["turn_ends"] = first.session.model_dump()["turn_ends"]
    assert first.session.model_dump() == left


def _two_adds(tmp_path: Path, store: SessionStore) -> AgentLoop:
    model = Scripted([LLMResult(tool_calls=[_add("a", "one"), _add("b", "two")])])
    return _loop(tmp_path, model, [Add(tmp_path / "ledger.txt")], store=store)


async def test_a_dropped_stream_does_not_bring_a_deleted_chat_back(tmp_path: Path) -> None:
    store = SessionStore(base_dir=tmp_path / "sessions")
    loop = _two_adds(tmp_path, store)
    dropped = await _dropped(loop, AgentToolResult)
    store.trash(loop.session.id)
    await dropped.aclose()

    assert not store.exists(loop.session.id)


async def test_a_dropped_stream_does_not_undo_a_compaction(tmp_path: Path) -> None:
    """Another turn has the session, however many messages it left in it."""
    store = SessionStore(base_dir=tmp_path / "sessions")
    loop = _two_adds(tmp_path, store)
    dropped = await _dropped(loop, AgentToolResult)
    taken = store.load(loop.session.id)
    taken.messages[:] = [Message.user("the summary"), Message.assistant_text("Done.")]
    assert len(taken.messages) == len(loop.session.messages), "premise"
    store.save(taken)
    await dropped.aclose()

    assert store.load(loop.session.id).messages == taken.messages


async def test_a_stream_closed_after_a_rename_keeps_what_had_finished(tmp_path: Path) -> None:
    """The file was written since, but not by a turn: the finished call is still this turn's."""
    store = SessionStore(base_dir=tmp_path / "sessions")
    loop = _two_adds(tmp_path, store)
    stream = await _dropped(loop, AgentToolResult)
    page = store.load(loop.session.id)
    page.title = "a name"
    store.save(page, keep_time=True)
    await stream.aclose()

    answers = _answers(store.load(loop.session.id).messages[-1])
    assert (answers["a"].is_error, answers["a"].output) == (False, "added one")
    assert answers["b"].output.startswith("Not executed")


async def test_a_stream_closed_with_its_file_untouched_reads_nothing_back(tmp_path: Path) -> None:
    class WriteOnly(SessionStore):
        def load(self, session_id: str) -> Session:
            raise AssertionError("read back")

    loop = _two_adds(tmp_path, WriteOnly(base_dir=tmp_path / "sessions"))
    stream = await _dropped(loop, AgentToolResult)
    await stream.aclose()

    stored = SessionStore(base_dir=tmp_path / "sessions").load(loop.session.id)
    assert sorted(_answers(stored.messages[-1])) == ["a", "b"]


@BOTH
@pytest.mark.parametrize("deleted", [False, True], ids=["renamed", "deleted"])
async def test_a_stop_is_saved_whatever_became_of_the_file(
    tmp_path: Path, stream: bool, deleted: bool
) -> None:
    """A turn that is stopped had the session until now."""
    add = Add(tmp_path / "ledger.txt")
    store = SessionStore(base_dir=tmp_path / "sessions")
    model = Scripted([LLMResult(tool_calls=[_add("a", "one", then_wait=True)])])
    loop = _loop(tmp_path, model, [add], store=store)
    turn = asyncio.create_task(_turn(loop, "start", stream=stream))
    await asyncio.wait_for(add.waiting.wait(), timeout=10)
    page = store.load(loop.session.id)
    page.title = "a name"
    store.save(page, keep_time=True)
    if deleted:
        store.trash(loop.session.id)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn

    assert "a" in _answers(store.load(loop.session.id).messages[-1])


# ── the cost ───────────────────────────────────────────────────────────────────


@BOTH
async def test_a_batch_is_saved_again_only_around_a_call_that_can_change_something(
    tmp_path: Path, stream: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def saves(calls: list[ToolCall]) -> int:
        count = 0
        store = SessionStore(base_dir=tmp_path / "sessions")
        save = store.save

        def counted(*args: Any, **kwargs: Any) -> Path:
            nonlocal count
            count += 1
            return save(*args, **kwargs)

        monkeypatch.setattr(store, "save", counted)
        tools: list[Tool] = [Add(tmp_path / "ledger.txt"), Look()]
        loop = _loop(tmp_path, Scripted([LLMResult(tool_calls=calls)]), tools, store=store)
        await _turn(loop, "start", stream=stream)
        return count

    look = ToolCall(id="l", name="look", arguments={})
    one = await saves([_add("a", "one")])
    assert await saves([look, look, look]) == one  # reading again is harmless
    assert await saves([look, look, _add("a", "one")]) == one + 1
    assert await saves([_add("a", "one"), look, look]) == one + 1
    assert await saves([_add("a", "one"), _add("b", "two"), _add("c", "three")]) == one + 2
