"""A stop ends a turn wherever it comes (ADR-0100, amended 2026-12-24).

Ctrl-C, an interrupt and the end of a run all stop a turn by cancelling the task that runs it.
Before each model call a streamed turn checks its context in a second task. A stop that came just
as that one ended was lost: the turn went on, with every model call that it still had to make.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from zakcode.agent.compact import CompactionConfig, Compactor
from zakcode.agent.loop import AgentLoop
from zakcode.config import Settings
from zakcode.messages import Message, TextBlock
from zakcode.permissions import PermissionMode, PermissionPolicy
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.session.store import Session
from zakcode.tools import default_registry


class _Model(Provider):
    """Looks around three times and says that it is done. Sums up what it is given without tools."""

    def __init__(self) -> None:
        self.calls = 0
        self.looks = 0

    async def acomplete(self, messages: list[Message], **more: Any) -> LLMResult:
        self.calls += 1
        await asyncio.sleep(0)
        if not more.get("tools"):
            return LLMResult(text="They looked around.")
        self.looks += 1
        if self.looks > 3:
            return LLMResult(text="Done.")
        look = ToolCall(id=f"c{self.looks}", name="list_dir", arguments={"path": "."})
        return LLMResult(tool_calls=[look])

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 100_000 if len(messages) > 8 else 10

    def capabilities(self) -> Capabilities:
        return Capabilities(supports_tools=True, context_window=8192)


async def _stopped_after(passes: int, streaming: bool, long: bool, root: Path) -> str | None:
    """Stop a turn after so many passes of the event loop, and say what went wrong then.

    ``None`` if the turn was over by itself."""
    session = Session(cwd=str(root), model="test")
    for n in range(6 if long else 0):
        session.messages.append(Message.user(f"question {n}"))
        session.messages.append(Message(role="assistant", blocks=[TextBlock(text=f"answer {n}")]))
    model = _Model()
    loop = AgentLoop(
        model,
        default_registry(),
        session,
        permission_policy=PermissionPolicy(PermissionMode.ALLOW),
        workspace_root=root,
        settings=Settings(),
        compactor=Compactor(CompactionConfig()),
    )

    async def play() -> None:
        if streaming:
            async for _ in loop.astream_turn("look around"):
                pass
        else:
            await loop.arun_turn("look around")

    turn = asyncio.create_task(play())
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
