"""A delegation's sub-agent steps reach the stream while they run (ADR-0435).

The task tool's sub-agents ran on a buffered loop of their own, so their tool calls never
reached the parent's stream: the terminal showed the delegation's call line and then only the
sub-agents' model calls, one bare row each, until the summary came back. These tests pin each
link of the lane — the child loop tells its observer, the task tool labels and forwards, a
streamed turn relays the steps before the delegation's own result, the renderer draws them one
level in, the wire round-trips the event and the watcher projection drops it — and one test
drives the whole lane through the real facade into the real renderer. Three more stop that stream
mid-delegation, by closing it, by cancelling its reader and by cancelling a cancel scope around its
reader, and the sub-agent stops with it. Others hold two of the relay's own lines: it leaves no task
of its own waiting on its queue, whether the delegation ends or its reader is cancelled, and it
relays a delegator registered as ``Task`` or ``Agent``.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import subprocess
from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path
from typing import Any

import anyio
import pytest
from rich.console import Console

import zakcode.agent.loop as loop_mod
import zakcode.providers.litellm_provider as llm_mod
from tests.test_webclient_turn_clock import _NODE, _PRELUDE, _T0, _page_script
from zakcode import Agent
from zakcode.agent.loop import AgentLoop
from zakcode.agent.subagent import SubAgentResult
from zakcode.cli._theme import ZAK_THEME
from zakcode.cli.render import StreamRenderer
from zakcode.config import Settings
from zakcode.events import (
    AgentDone,
    AgentEvent,
    AgentToolCall,
    AgentToolProgress,
    AgentToolResult,
)
from zakcode.messages import Message
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.server.safe_projection import SafeEventProjection
from zakcode.server.wire import event_from_dict, event_to_dict
from zakcode.session.store import Session
from zakcode.tools.base import Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec
from zakcode.tools.builtins.task import TaskTool
from zakcode.usage import Usage


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _renderer(clock: _Clock | None = None) -> tuple[StreamRenderer, io.StringIO]:
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=False, width=100, no_color=True, theme=ZAK_THEME)
    return StreamRenderer(console=console, clock=clock or _Clock()), buffer


async def _astream(events: list[AgentEvent]) -> AsyncIterator[AgentEvent]:
    for event in events:
        yield event


# ── the renderer ──────────────────────────────────────────────────────────────


async def test_steps_draw_one_level_in_under_the_delegation_call() -> None:
    clock = _Clock()
    renderer, buffer = _renderer(clock)

    async def stream() -> AsyncIterator[AgentEvent]:
        yield AgentToolCall(id="d1", name="task", arguments={"tasks": [{"prompt": "go"}]})
        yield AgentToolProgress(
            tool_use_id="d1",
            step=AgentToolCall(id="s1", name="Read", arguments={"path": "src/parser.py"}),
        )
        clock.t += 0.2
        yield AgentToolProgress(
            tool_use_id="d1",
            step=AgentToolResult(tool_use_id="s1", output="a\nb\nc", name="Read"),
        )
        yield AgentToolProgress(
            tool_use_id="d1",
            step=AgentToolCall(id="s2", name="Bash", arguments={"command": "pytest -q"}),
        )
        clock.t += 3.0
        yield AgentToolProgress(
            tool_use_id="d1",
            step=AgentToolResult(
                tool_use_id="s2", output="exited with code 1", is_error=True, name="Bash"
            ),
        )
        clock.t += 1.0
        yield AgentToolResult(tool_use_id="d1", output="[task 1] general-purpose:\ndone")
        yield AgentDone(stop_reason="completed", iterations=1)

    await renderer.render(stream())
    lines = [ln.rstrip() for ln in buffer.getvalue().splitlines()]
    top = next(i for i, ln in enumerate(lines) if ln.startswith("  ● Task("))
    # Every step hangs under the call line, the block grammar one level in, with no gap.
    assert lines[top + 1 : top + 5] == [
        "    ● Read(src/parser.py)",
        "      └ ✓ Read 3 lines · 0.2s",
        "    ● Run($ pytest -q)",
        "      └ ✗ exited with code 1 · 3.0s",
    ]
    # The delegation's own receipt still closes the block, bound beneath its steps.
    assert lines[top + 5].startswith("    └ ✓ ")
    assert lines[top + 5].endswith("· 4.2s")


async def test_a_batch_names_each_sub_agent_and_a_detached_receipt_says_whose() -> None:
    renderer, buffer = _renderer()
    events: list[AgentEvent] = [
        AgentToolCall(id="d1", name="task", arguments={}),
        AgentToolProgress(
            tool_use_id="d1",
            agent="task 2",
            step=AgentToolCall(id="s1", name="Grep", arguments={"pattern": "TODO"}),
        ),
        AgentToolProgress(
            tool_use_id="d1",
            agent="task 1",
            step=AgentToolCall(id="s2", name="Read", arguments={"path": "a.py"}),
        ),
        AgentToolProgress(
            tool_use_id="d1",
            agent="task 2",
            step=AgentToolResult(tool_use_id="s1", output="a.py:1: TODO", name="Grep"),
        ),
        AgentToolResult(tool_use_id="d1", output="ok"),
        AgentDone(stop_reason="completed", iterations=1),
    ]
    await renderer.render(_astream(events))
    out = buffer.getvalue()
    assert "    ● task 2 · Search(TODO)" in out
    assert "    ● task 1 · Read(a.py)" in out
    # s1's receipt does not follow its own call line, so it names its sub-agent.
    assert "      └ task 2 · ✓ " in out


async def test_sub_agents_that_mint_the_same_id_each_get_their_own_receipt() -> None:
    clock = _Clock()
    renderer, buffer = _renderer(clock)

    def step(agent: str, inner: AgentToolCall | AgentToolResult) -> AgentToolProgress:
        return AgentToolProgress(tool_use_id="d1", agent=agent, step=inner)

    async def stream() -> AsyncIterator[AgentEvent]:
        yield AgentToolCall(id="d1", name="task", arguments={})
        # Each sub-agent's loop numbers its own calls, so two of a batch both start at call_0.
        yield step("task 1", AgentToolCall(id="call_0", name="Read", arguments={"path": "a.py"}))
        clock.t += 1.0
        yield step("task 2", AgentToolCall(id="call_0", name="Bash", arguments={"command": "make"}))
        clock.t += 0.5
        yield step("task 1", AgentToolResult(tool_use_id="call_0", output="x\ny", name="Read"))
        clock.t += 2.0
        yield step(
            "task 2",
            AgentToolResult(tool_use_id="call_0", output="exited 2", is_error=True, name="Bash"),
        )
        yield AgentToolResult(tool_use_id="d1", output="ok")
        yield AgentDone(stop_reason="completed", iterations=1)

    await renderer.render(stream())
    receipts = [ln.rstrip() for ln in buffer.getvalue().splitlines() if ln.startswith("      └ ")]
    # Each receipt names its own sub-agent and tool, and times its own call.
    assert len(receipts) == 2, receipts
    assert receipts[0] == "      └ task 1 · ✓ Read 2 lines · 1.5s"
    assert receipts[1].startswith("      └ task 2 · ✗ Run · ")
    assert receipts[1].endswith(" · 2.5s")


async def test_a_turn_with_no_delegation_draws_as_before() -> None:
    renderer, buffer = _renderer()
    events: list[AgentEvent] = [
        AgentToolCall(id="t1", name="Read", arguments={"path": "a.txt"}),
        AgentToolResult(tool_use_id="t1", output="x", name="Read"),
        AgentDone(stop_reason="completed", iterations=1),
    ]
    await renderer.render(_astream(events))
    lines = [ln.rstrip() for ln in buffer.getvalue().splitlines() if ln.strip()]
    assert lines[0] == "  ● Read(a.txt)"
    assert lines[1].startswith("    └ ✓ Read 1 line")


# ── the event on the wire ───────────────────────────────────────────────────────


def test_the_event_round_trips_the_wire_with_its_step_kind() -> None:
    call = AgentToolProgress(
        tool_use_id="d1",
        agent="task 2",
        step=AgentToolCall(id="s1", name="Read", arguments={"path": "a.py"}),
    )
    result = AgentToolProgress(
        tool_use_id="d1", step=AgentToolResult(tool_use_id="s1", output="x", is_error=True)
    )
    for event in (call, result):
        back = event_from_dict(event_to_dict(event))
        assert back == event
        assert isinstance(back, AgentToolProgress)
        assert type(back.step) is type(event.step)


def test_the_watcher_projection_drops_the_event() -> None:
    # A sub-agent's raw arguments and output never reach a watcher: the projection has no
    # branch for the kind, so it drops it, like every kind it does not list.
    event = AgentToolProgress(
        tool_use_id="d1",
        step=AgentToolResult(tool_use_id="s1", output="SECRET-LOOKING OUTPUT"),
    )
    assert SafeEventProjection(env={}).project(event) is None


# ── the task tool ───────────────────────────────────────────────────────────────


class _RecordingSpawner:
    def __init__(self) -> None:
        self.progress: list[Any] = []

    async def spawn(self, *, type_name: str, prompt: str, progress: Any = None) -> SubAgentResult:
        self.progress.append(progress)
        if progress is not None:
            progress(AgentToolCall(id=f"{prompt}-1", name="Read", arguments={}))
        return SubAgentResult(name=type_name, summary=prompt, stop_reason="completed")

    def available_types(self) -> list[str]:
        return ["general-purpose"]

    def default_type(self) -> str:
        return "general-purpose"


async def test_the_task_tool_labels_each_child_of_a_batch(tmp_path: Path) -> None:
    spawner = _RecordingSpawner()
    reported: list[tuple[str, str]] = []
    ctx = ToolContext(
        workspace_root=tmp_path,
        spawner=spawner,
        progress=lambda agent, step: reported.append((agent, step.id)),
    )
    result = await TaskTool().execute({"tasks": [{"prompt": "A"}, {"prompt": "B"}]}, ctx)
    assert not result.is_error
    assert sorted(reported) == [("task 1", "A-1"), ("task 2", "B-1")]


async def test_a_lone_child_is_unlabelled(tmp_path: Path) -> None:
    reported: list[tuple[str, str]] = []
    ctx = ToolContext(
        workspace_root=tmp_path,
        spawner=_RecordingSpawner(),
        progress=lambda agent, step: reported.append((agent, step.id)),
    )
    await TaskTool().execute({"tasks": [{"prompt": "A"}]}, ctx)
    assert reported == [("", "A-1")]


class _PlainSpawner:
    """A spawner written to the protocol before ``progress`` existed."""

    async def spawn(self, *, type_name: str, prompt: str) -> SubAgentResult:
        return SubAgentResult(name=type_name, summary=prompt, stop_reason="completed")

    def available_types(self) -> list[str]:
        return ["general-purpose"]

    def default_type(self) -> str:
        return "general-purpose"


class _ForwardingSpawner:
    """A wrapper that hands whatever keywords it is given to the spawner it wraps."""

    def __init__(self) -> None:
        self.inner = _RecordingSpawner()

    async def spawn(self, **kwargs: Any) -> SubAgentResult:
        return await self.inner.spawn(**kwargs)

    def available_types(self) -> list[str]:
        return self.inner.available_types()

    def default_type(self) -> str:
        return self.inner.default_type()


async def test_a_spawner_that_takes_no_progress_is_called_as_before(tmp_path: Path) -> None:
    """A streamed turn's context carries a reporter for every delegation; a spawner written
    before ``progress`` existed still runs its child, called exactly as it was."""
    reported: list[tuple[str, str]] = []

    def report(agent: str, step: Any) -> None:
        reported.append((agent, step.id))

    for progress in (None, report):
        ctx = ToolContext(workspace_root=tmp_path, spawner=_PlainSpawner(), progress=progress)
        result = await TaskTool().execute({"tasks": [{"prompt": "A"}]}, ctx)
        assert not result.is_error, result.output
        assert "[task 1] general-purpose:\nA" in result.output
    # One that takes any keyword, as a wrapper does, is handed the reporter to pass on.
    ctx = ToolContext(workspace_root=tmp_path, spawner=_ForwardingSpawner(), progress=report)
    await TaskTool().execute({"tasks": [{"prompt": "A"}]}, ctx)
    assert reported == [("", "A-1")]


# ── the child loop's observer ───────────────────────────────────────────────────


class _Echo(Tool):
    spec = ToolSpec(name="echo", description="echoes its text")

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(str(args.get("text", "")))


class _CallsEchoOnce(Provider):
    def __init__(self, tool: str = "echo") -> None:
        self.calls = 0
        self.tool = tool

    async def acomplete(
        self, messages: list[Message], *, tools: list | None = None, system: str | None = None, **kw
    ) -> LLMResult:
        self.calls += 1
        if self.calls == 1:
            return LLMResult(
                tool_calls=[ToolCall(id="e1", name=self.tool, arguments={"text": "hi"})],
                usage=Usage(total_tokens=1),
            )
        return LLMResult(text="done", usage=Usage(total_tokens=1))

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)


def _echo_loop(tmp_path: Path, observer: Any) -> AgentLoop:
    registry = ToolRegistry()
    registry.register(_Echo())
    return AgentLoop(
        _CallsEchoOnce(),
        registry,
        Session(cwd=str(tmp_path), model="scripted/test"),
        settings=Settings(
            default_model="scripted/test", context_window=8192, workspace_root=tmp_path
        ),
        workspace_root=tmp_path,
        tool_observer=observer,
    )


async def test_the_loop_tells_its_observer_each_call_and_result(tmp_path: Path) -> None:
    seen: list[AgentToolCall | AgentToolResult] = []
    result = await _echo_loop(tmp_path, seen.append).arun_turn("go")
    assert result.stop_reason == "completed"
    assert [type(s).__name__ for s in seen] == ["AgentToolCall", "AgentToolResult"]
    call, done = seen
    assert isinstance(call, AgentToolCall) and isinstance(done, AgentToolResult)
    assert (call.id, call.name, call.arguments) == ("e1", "echo", {"text": "hi"})
    assert (done.tool_use_id, done.output, done.is_error, done.name) == ("e1", "hi", False, "echo")


async def test_an_observer_that_raises_fails_no_tool_call(tmp_path: Path) -> None:
    def broken(_step: AgentToolCall | AgentToolResult) -> None:
        raise RuntimeError("display broke")

    result = await _echo_loop(tmp_path, broken).arun_turn("go")
    assert result.stop_reason == "completed"
    assert [tr.output for tr in result.tool_results] == ["hi"]
    assert not any(tr.is_error for tr in result.tool_results)


class _Delegates(Tool):
    """A host's own delegator, registered under a Claude Code spelling rather than as an alias."""

    def __init__(self, name: str) -> None:
        self.spec = ToolSpec(name=name, description="delegates")

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if ctx.progress is not None:
            ctx.progress("", AgentToolCall(id="c1", name="Read", arguments={}))
        return ToolResult.ok("summary")


@pytest.mark.parametrize("spelling", ["Task", "Agent"])
async def test_a_delegator_registered_as_claude_code_spells_it_is_relayed(
    tmp_path: Path, spelling: str
) -> None:
    """A registry's ``Task`` and ``Agent`` aliases are renamed to ``task`` before the streamed
    turn looks, so those two spellings reach it only from a registry that registers its
    delegator under one of them."""
    registry = ToolRegistry()
    registry.register(_Delegates(spelling))
    loop = AgentLoop(
        _CallsEchoOnce(spelling),
        registry,
        Session(cwd=str(tmp_path), model="scripted/test"),
        settings=Settings(
            default_model="scripted/test", context_window=8192, workspace_root=tmp_path
        ),
        workspace_root=tmp_path,
    )
    events = [event async for event in loop.astream_turn("go")]
    steps = [e for e in events if isinstance(e, AgentToolProgress)]
    assert [(s.tool_use_id, type(s.step).__name__) for s in steps] == [("e1", "AgentToolCall")]


# ── the whole lane: facade → streamed turn → task → child → renderer ────────────


def _first_user_text(messages: list[Message]) -> str:
    return next((m.text for m in messages if m.role == "user"), "")


class _DelegatesAndChildReads(Provider):
    """Serves the parent and the child, keyed on each loop's first user message: the parent
    delegates once; the child reads a file, then answers."""

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        pass

    async def acomplete(
        self, messages: list[Message], *, tools: list | None = None, system: str | None = None, **kw
    ) -> LLMResult:
        answered = any(m.role == "tool" for m in messages)
        if _first_user_text(messages) == "DELEGATE":
            if answered:
                return LLMResult(text="PARENT-SYNTHESIS", usage=Usage(total_tokens=1))
            return LLMResult(
                tool_calls=[
                    ToolCall(id="task1", name="task", arguments={"tasks": [{"prompt": "SUBTASK"}]})
                ],
                usage=Usage(total_tokens=1),
            )
        if answered:
            return LLMResult(text="CHILD-RESULT", usage=Usage(total_tokens=1))
        return LLMResult(
            tool_calls=[ToolCall(id="r1", name="Read", arguments={"path": "notes.txt"})],
            usage=Usage(total_tokens=1),
        )

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)


def _delegating_agent(tmp_path: Path) -> Agent:
    return Agent(
        settings=Settings(
            default_model="scripted/test",
            context_window=8192,
            workspace_root=tmp_path,
            permission_mode="allow",
        ),
        enable_subagents=True,
    )


async def test_a_streamed_delegation_shows_its_child_reading_before_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "notes.txt").write_text("hello from the notes\n", encoding="utf-8")
    monkeypatch.setattr(llm_mod, "LiteLLMProvider", _DelegatesAndChildReads)
    agent = _delegating_agent(tmp_path)
    events = [event async for event in agent.astream_turn("DELEGATE")]

    i_call = next(
        i for i, e in enumerate(events) if isinstance(e, AgentToolCall) and e.id == "task1"
    )
    i_result = next(
        i
        for i, e in enumerate(events)
        if isinstance(e, AgentToolResult) and e.tool_use_id == "task1"
    )
    steps = [e for e in events[i_call + 1 : i_result] if isinstance(e, AgentToolProgress)]
    assert [type(s.step).__name__ for s in steps] == ["AgentToolCall", "AgentToolResult"]
    assert all(s.tool_use_id == "task1" and s.agent == "" for s in steps)
    read_call, read_result = steps[0].step, steps[1].step
    assert isinstance(read_call, AgentToolCall) and read_call.arguments == {"path": "notes.txt"}
    assert isinstance(read_result, AgentToolResult) and not read_result.is_error
    assert "hello from the notes" in read_result.output
    assert not any(isinstance(e, AgentToolProgress) for e in events[i_result:])
    assert "CHILD-RESULT" in events[i_result].output  # type: ignore[union-attr]

    # And the operator's terminal draws the child's read under the delegation's call line.
    renderer, buffer = _renderer()
    await renderer.render(_astream(events))
    lines = [ln.rstrip() for ln in buffer.getvalue().splitlines()]
    top = next(i for i, ln in enumerate(lines) if ln.startswith("  ● Task("))
    assert lines[top + 1] == "    ● Read(notes.txt)"
    assert lines[top + 2].startswith("      └ ✓ Read 1 line")
    assert lines[top + 3].startswith("    └ ✓ ")


class _ChildThinksAfterReading(_DelegatesAndChildReads):
    """The child's answer after its read takes a moment, as a model call does, so the relay is
    waiting on its queue when the delegation ends."""

    async def acomplete(
        self, messages: list[Message], *, tools: list | None = None, system: str | None = None, **kw
    ) -> LLMResult:
        if _first_user_text(messages) != "DELEGATE" and any(m.role == "tool" for m in messages):
            await asyncio.sleep(0.05)
        return await super().acomplete(messages, tools=tools, system=system, **kw)


def _relay_waits(monkeypatch: pytest.MonkeyPatch) -> list[asyncio.Task[Any]]:
    """The tasks the relay waits on its queue with, each recorded as it starts and held here, so
    that a pending one is not collected out of sight."""
    waits: list[asyncio.Task[Any]] = []
    relay = loop_mod._relay_until

    def spying(
        task: asyncio.Future[Any], steps: asyncio.Queue[AgentToolProgress]
    ) -> AsyncIterator[AgentToolProgress]:
        get = steps.get

        async def recorded() -> AgentToolProgress:
            current = asyncio.current_task()
            assert current is not None
            waits.append(current)
            return await get()

        steps.get = recorded  # type: ignore[method-assign]
        return relay(task, steps)

    monkeypatch.setattr(loop_mod, "_relay_until", spying)
    return waits


async def test_a_finished_delegation_leaves_no_task_waiting_on_its_relay_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "notes.txt").write_text("hello from the notes\n", encoding="utf-8")
    monkeypatch.setattr(llm_mod, "LiteLLMProvider", _ChildThinksAfterReading)
    waits = _relay_waits(monkeypatch)
    events = [event async for event in _delegating_agent(tmp_path).astream_turn("DELEGATE")]
    assert any(isinstance(e, AgentToolResult) and e.tool_use_id == "task1" for e in events)
    assert waits and all(t.done() for t in waits)
    assert waits[-1].cancelled()  # it was still waiting when the delegation ended


class _Hang:
    """Where the child's hanging model call is: started, cancelled, and let finish unwinding."""

    def __init__(self) -> None:
        self.waiting = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.release = asyncio.Event()


def _child_hangs_after_reading(hang: _Hang) -> type[Provider]:
    """The lane's provider, except that the child's call after its read never answers. Once
    cancelled, the call takes until ``hang.release`` to unwind, as a sub-agent closing its
    connection does, or five seconds if nothing releases it."""

    class _ChildHangs(_DelegatesAndChildReads):
        async def acomplete(
            self,
            messages: list[Message],
            *,
            tools: list | None = None,
            system: str | None = None,
            **kw: Any,
        ) -> LLMResult:
            child = _first_user_text(messages) != "DELEGATE"
            if child and any(m.role == "tool" for m in messages):
                hang.waiting.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    hang.cancelled.set()
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(hang.release.wait(), timeout=5)
                    raise
            return await super().acomplete(messages, tools=tools, system=system, **kw)

    return _ChildHangs


async def test_closing_the_stream_mid_delegation_cancels_the_sub_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "notes.txt").write_text("hello from the notes\n", encoding="utf-8")
    hang = _Hang()
    monkeypatch.setattr(llm_mod, "LiteLLMProvider", _child_hangs_after_reading(hang))
    stream = _delegating_agent(tmp_path).astream_turn("DELEGATE")
    assert isinstance(stream, AsyncGenerator)  # a stream its reader can close
    async for event in stream:
        if isinstance(event, AgentToolProgress) and isinstance(event.step, AgentToolResult):
            break  # the child has read: its reader stops here, the child goes on to think
    await asyncio.wait_for(hang.waiting.wait(), timeout=5)
    await stream.aclose()
    # The close cancelled the child, and holds it while it unwinds: nothing was awaited.
    await asyncio.wait_for(hang.cancelled.wait(), timeout=5)
    assert len(loop_mod._UNWINDING) == 1
    [running] = loop_mod._UNWINDING
    hang.release.set()
    await asyncio.wait({running}, timeout=5)
    assert running.done()
    assert not loop_mod._UNWINDING


async def test_cancelling_the_reader_mid_delegation_cancels_the_sub_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "notes.txt").write_text("hello from the notes\n", encoding="utf-8")
    hang = _Hang()
    monkeypatch.setattr(llm_mod, "LiteLLMProvider", _child_hangs_after_reading(hang))
    agent = _delegating_agent(tmp_path)

    async def read() -> None:
        async for _event in agent.astream_turn("DELEGATE"):
            pass

    reader = asyncio.ensure_future(read())
    await asyncio.wait_for(hang.waiting.wait(), timeout=5)
    reader.cancel()
    await asyncio.wait_for(hang.cancelled.wait(), timeout=5)
    [running] = loop_mod._UNWINDING
    hang.release.set()
    await asyncio.wait({reader, running}, timeout=5)
    assert reader.cancelled()
    assert running.done()
    assert not loop_mod._UNWINDING


async def test_cancelling_a_reader_the_relay_is_waiting_for_leaves_no_task_on_its_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "notes.txt").write_text("hello from the notes\n", encoding="utf-8")
    hang = _Hang()
    monkeypatch.setattr(llm_mod, "LiteLLMProvider", _child_hangs_after_reading(hang))
    waits = _relay_waits(monkeypatch)
    agent = _delegating_agent(tmp_path)
    read_relayed = asyncio.Event()

    async def read() -> None:
        async for event in agent.astream_turn("DELEGATE"):
            if isinstance(event, AgentToolProgress) and isinstance(event.step, AgentToolResult):
                read_relayed.set()

    reader = asyncio.ensure_future(read())
    await asyncio.wait_for(read_relayed.wait(), timeout=5)
    await asyncio.wait_for(hang.waiting.wait(), timeout=5)
    await asyncio.sleep(0.05)  # the reader has asked for the next step: the relay waits for it
    assert waits and not waits[-1].done()
    reader.cancel()
    await asyncio.wait_for(hang.cancelled.wait(), timeout=5)
    [running] = loop_mod._UNWINDING
    hang.release.set()
    await asyncio.wait({reader, running}, timeout=5)
    assert reader.cancelled()
    assert waits[-1].cancelled() and all(t.done() for t in waits)


async def test_a_cancelled_scope_around_the_reader_mid_delegation_cancels_the_sub_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader that iterates the stream inside a cancel scope (anyio's, as an ASGI server's task
    group is) is cancelled again at every await once the scope is cancelled, the stream's cleanup
    included: the cleanup has to stop the delegation without awaiting anything."""
    (tmp_path / "notes.txt").write_text("hello from the notes\n", encoding="utf-8")
    hang = _Hang()
    monkeypatch.setattr(llm_mod, "LiteLLMProvider", _child_hangs_after_reading(hang))
    agent = _delegating_agent(tmp_path)
    scopes: list[anyio.CancelScope] = []

    async def read() -> None:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            async for _event in agent.astream_turn("DELEGATE"):
                pass

    reader = asyncio.ensure_future(read())
    await asyncio.wait_for(hang.waiting.wait(), timeout=5)
    scopes[0].cancel()
    await asyncio.wait_for(hang.cancelled.wait(), timeout=5)
    [running] = loop_mod._UNWINDING
    hang.release.set()
    await asyncio.wait({reader, running}, timeout=5)
    assert reader.done()
    assert running.done()
    assert not loop_mod._UNWINDING


# ── the web chat ────────────────────────────────────────────────────────────────

#: Runs after the page's script, once node has nothing left to do: prints, on a line of its
#: own, each step line the page drew inside a delegation's card, and whether its receipt
#: reads as an error.
_STEP_LINES = """
process.once("beforeExit", () => {
  const boxes = __created.filter((n) => n.parent !== null && n.classes.has("sub-steps"));
  const lines = boxes.map((box) => box.children.map((line) => ({
    text: line.textContent,
    err: line.children[line.children.length - 1].classes.has("err"),
  })));
  process.stdout.write("\\n" + JSON.stringify(lines));
});
"""


def _web_step_lines(
    events: list[tuple[float, AgentEvent]], tmp_path: Path
) -> tuple[list[list[dict[str, Any]]], list[str]]:
    """Serve ``events`` as one watch connection to the page's own script under node (the
    harness of test_webclient_turn_clock.py); return the step lines it drew, card by card,
    and every error card."""
    assert _NODE is not None
    script = tmp_path / "page.js"
    script.write_text(_PRELUDE + _page_script() + _STEP_LINES, encoding="utf-8")
    frames = [
        (str(n), {**event_to_dict(event), "at": _T0 + at})
        for n, (at, event) in enumerate(events, start=1)
    ]
    proc = subprocess.run(
        [_NODE, str(script), json.dumps({"null": frames})],
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    drawn, steps = proc.stdout.decode("utf-8").split("\n", 1)
    return json.loads(steps), json.loads(drawn)["errors"]


@pytest.mark.skipif(_NODE is None, reason="needs node on PATH (CI runners carry it)")
def test_the_web_chat_draws_the_steps_inside_the_delegation_card(tmp_path: Path) -> None:
    def step(
        at: float, inner: AgentToolCall | AgentToolResult, agent: str = "", under: str = "d1"
    ) -> tuple[float, AgentEvent]:
        return (at, AgentToolProgress(tool_use_id=under, agent=agent, step=inner))

    events: list[tuple[float, AgentEvent]] = [
        (0.0, AgentToolCall(id="d1", name="task", arguments={"tasks": [{"prompt": "go"}]})),
        step(1.0, AgentToolCall(id="s1", name="Read", arguments={"path": "src/parser.py"})),
        step(1.2, AgentToolResult(tool_use_id="s1", output="a\nb\nc", name="Read")),
        step(
            2.0, AgentToolCall(id="s2", name="Bash", arguments={"command": "pytest -q"}), "task 2"
        ),
        step(
            5.0,
            AgentToolResult(tool_use_id="s2", output="exited 1", is_error=True, name="Bash"),
            "task 2",
        ),
        step(5.5, AgentToolCall(id="s3", name="Read", arguments={"path": "b.py"})),
        # A step whose card the page never drew (a replay that joined late) has no box to join: the
        # page draws it as a row of its own, which no card's list counts.
        step(5.6, AgentToolCall(id="s4", name="Read", arguments={"path": "c.py"}), under="gone"),
        (6.0, AgentToolResult(tool_use_id="d1", output="[task 1] general-purpose:\ndone")),
        (7.0, AgentDone(stop_reason="completed", iterations=1)),
    ]
    boxes, errors = _web_step_lines(events, tmp_path)
    # An event kind the page has no case for is drawn as an error card: none here.
    assert errors == []
    [lines] = boxes
    texts = [line["text"] for line in lines]
    assert len(texts) == 3, texts
    assert texts[0].startswith("Read(src/parser.py) — ") and texts[0].endswith(" · 0.2s")
    assert texts[1].startswith("task 2 · Run($ pytest -q) — ") and texts[1].endswith(" · 3.0s")
    # The step still running when the turn ends stops waiting, as its card does.
    assert texts[2] == "Read(b.py) — interrupted"
    assert [line["err"] for line in lines] == [False, True, False]


@pytest.mark.skipif(_NODE is None, reason="needs node on PATH (CI runners carry it)")
def test_the_web_chat_keeps_apart_sub_agents_that_mint_the_same_id(tmp_path: Path) -> None:
    def step(
        at: float, agent: str, inner: AgentToolCall | AgentToolResult
    ) -> tuple[float, AgentEvent]:
        return (at, AgentToolProgress(tool_use_id="d1", agent=agent, step=inner))

    events: list[tuple[float, AgentEvent]] = [
        (0.0, AgentToolCall(id="d1", name="task", arguments={"tasks": [{"prompt": "go"}]})),
        # Each sub-agent's loop numbers its own calls, so two of a batch both start at call_0.
        step(1.0, "task 1", AgentToolCall(id="call_0", name="Read", arguments={"path": "a.py"})),
        step(2.0, "task 2", AgentToolCall(id="call_0", name="Bash", arguments={"command": "make"})),
        step(2.5, "task 1", AgentToolResult(tool_use_id="call_0", output="x\ny", name="Read")),
        step(
            4.5,
            "task 2",
            AgentToolResult(tool_use_id="call_0", output="exited 2", is_error=True, name="Bash"),
        ),
        (5.0, AgentToolResult(tool_use_id="d1", output="[task 1] general-purpose:\ndone")),
        (6.0, AgentDone(stop_reason="completed", iterations=1)),
    ]
    boxes, errors = _web_step_lines(events, tmp_path)
    assert errors == []
    [lines] = boxes
    texts = [line["text"] for line in lines]
    assert len(texts) == 2, texts
    # Each line gets its own receipt, timed from its own call.
    assert texts[0].startswith("task 1 · Read(a.py) — ") and texts[0].endswith(" · 1.5s")
    assert texts[1].startswith("task 2 · Run($ make) — ") and texts[1].endswith(" · 2.5s")
    assert [line["err"] for line in lines] == [False, True]
