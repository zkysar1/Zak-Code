"""A stop ends a turn wherever it comes (ADR-0100, amended 2026-12-24).

Ctrl-C, an interrupt and the end of a run all stop a turn by cancelling the task that runs it.
Before each model call a streamed turn checks its context in a second task. A stop that came just
as that one ended was lost: the turn went on, with every model call that it still had to make.

On Python 3.11 a stop was lost too if it came just as a command, a hook or an MCP request ended.
``asyncio.wait_for`` returns the result there, and forgets that it was cancelled.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
from asyncio.subprocess import Process
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from zakcode.agent.compact import CompactionConfig, Compactor
from zakcode.agent.loop import AgentLoop
from zakcode.config import Settings
from zakcode.hooks import HookEvent, HookManager, HookSpec
from zakcode.mcp.client import MCPClient
from zakcode.messages import Message, TextBlock
from zakcode.permissions import PermissionMode, PermissionPolicy
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.session.store import Session
from zakcode.tools import default_registry
from zakcode.tools.builtins._proc import CommandTimeout, run_capturing


class _Model(Provider):
    """Uses its tools one by one, then says that it is done. Without tools it sums up."""

    def __init__(self, *uses: ToolCall) -> None:
        self.calls = 0
        self.uses = list(uses)

    async def acomplete(self, messages: list[Message], **more: Any) -> LLMResult:
        self.calls += 1
        await asyncio.sleep(0)
        if not more.get("tools"):
            return LLMResult(text="They looked around.")
        return LLMResult(tool_calls=[self.uses.pop(0)]) if self.uses else LLMResult(text="Done.")

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 100_000 if len(messages) > 8 else 10

    def capabilities(self) -> Capabilities:
        return Capabilities(supports_tools=True, context_window=8192)


async def _play(
    model: _Model, session: Session, streaming: bool, root: Path, hooks: HookManager | None = None
) -> None:
    loop = AgentLoop(
        model,
        default_registry(),
        session,
        permission_policy=PermissionPolicy(PermissionMode.ALLOW),
        workspace_root=root,
        settings=Settings(),
        compactor=Compactor(CompactionConfig()),
        hook_manager=hooks,
    )
    if streaming:
        async for _ in loop.astream_turn("look around"):
            pass
    else:
        await loop.arun_turn("look around")


async def _stopped_after(passes: int, streaming: bool, long: bool, root: Path) -> str | None:
    """Stop a turn after so many passes of the event loop, and say what went wrong then.

    ``None`` if the turn was over by itself."""
    session = Session(cwd=str(root), model="test")
    for n in range(6 if long else 0):
        session.messages.append(Message.user(f"question {n}"))
        session.messages.append(Message(role="assistant", blocks=[TextBlock(text=f"answer {n}")]))
    model = _Model(*(ToolCall(id=f"c{n}", name="list_dir", arguments={}) for n in range(3)))
    turn = asyncio.create_task(_play(model, session, streaming, root))
    for _ in range(passes):
        await asyncio.sleep(0)
    if turn.done():
        await turn
        return None
    calls = model.calls
    turn.cancel()
    await asyncio.wait({turn}, timeout=30)
    if not turn.cancelled():
        return f"went on, with {model.calls - calls} more calls to the model"
    for _ in range(3):
        await asyncio.sleep(0)
    left = asyncio.all_tasks() - {asyncio.current_task()}
    # The call that was about to start in the same pass may have done so before it was cancelled.
    return f"left {left}" if left or model.calls > calls + 1 else ""


@pytest.mark.parametrize("long", [False, True], ids=["short", "summed up"])
@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streamed"])
def test_a_stop_ends_the_turn_wherever_it_comes(
    streaming: bool, long: bool, tmp_path: Path
) -> None:
    async def stops() -> list[str]:
        ends: list[str] = []
        while (end := await _stopped_after(len(ends), streaming, long, tmp_path)) is not None:
            ends.append(end)
        return ends

    ends = asyncio.run(stops())
    assert len(ends) > (20 if streaming else 3), "premise: the turn takes some passes"
    assert {passes: end for passes, end in enumerate(ends) if end} == {}


def _stop_as_the_wait_ends(
    number: int, stop: Callable[[], object], patch: pytest.MonkeyPatch
) -> list[str]:
    """Stop just as the wait for a process ends, the first, the second, … Lists all that ended."""
    ended: list[str] = []

    def watched(name: str) -> Callable[..., Awaitable[Any]]:
        real = getattr(Process, name)

        async def wait(process: Process, *args: Any, **more: Any) -> Any:
            result = await real(process, *args, **more)
            ended.append(name)
            if len(ended) == number:
                asyncio.get_running_loop().call_soon(stop)
            return result

        return wait

    for name in ("communicate", "wait"):
        patch.setattr(Process, name, watched(name))
    return ended


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streamed"])
def test_a_stop_ends_the_turn_as_a_command_or_a_hook_ends(
    streaming: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nothing = [sys.executable, "-S", "-c", ""]
    hooks = HookManager([HookSpec(event=event, command=nothing) for event in HookEvent])

    async def stopped_as_it_ends(number: int, patch: pytest.MonkeyPatch) -> bool | None:
        model = _Model(ToolCall(id="c", name="bash", arguments={"command": "exit 0"}))
        session = Session(cwd=str(tmp_path), model="test")
        turn = asyncio.create_task(_play(model, session, streaming, tmp_path, hooks))
        ended = _stop_as_the_wait_ends(number, turn.cancel, patch)
        await asyncio.wait({turn}, timeout=60)
        return turn.cancelled() if len(ended) >= number else None

    stops: list[bool] = []
    while True:
        with monkeypatch.context() as patch:
            stopped = asyncio.run(stopped_as_it_ends(len(stops) + 1, patch))
        if stopped is None:
            break
        stops.append(stopped)
    assert len(stops) > 8, "premise: a command and the hooks around it"
    assert all(stops), stops


class _Server:
    """An MCP server that answers at once, and calls ``answers`` as it does."""

    def __init__(self, answers: Callable[[], object]) -> None:
        self.answers = answers

    async def start(self) -> None:
        pass

    async def send(self, message: dict[str, Any]) -> None:
        self.id = message.get("id")

    async def receive(self) -> dict[str, Any]:
        asyncio.get_running_loop().call_soon(self.answers)
        return {"jsonrpc": "2.0", "id": self.id, "result": {"tools": []}}


@pytest.mark.parametrize("what", ["a command", "a command that is killed", "an MCP request"])
async def test_a_stop_is_not_lost_as_what_a_tool_waits_for_ends(
    what: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def use() -> None:
        if what == "an MCP request":
            await MCPClient(_Server(turn.cancel), request_timeout=60).list_tools()  # type: ignore[arg-type]
            return
        code, timeout = ("import time; time.sleep(60)", 0.1) if "killed" in what else ("", 60)
        with contextlib.suppress(CommandTimeout):
            argv = [sys.executable, "-S", "-c", code]
            await run_capturing(argv=argv, cwd=str(tmp_path), timeout=timeout)

    async def use_and_go_on() -> None:
        await use()
        await asyncio.sleep(0.1)

    turn = asyncio.create_task(use_and_go_on())
    if what != "an MCP request":
        # `communicate` ends with a `wait` of its own. A process that is killed is only waited for.
        _stop_as_the_wait_ends(1 if "killed" in what else 2, turn.cancel, monkeypatch)
    await asyncio.wait({turn})
    assert turn.cancelled()
