"""The end of a background command is told to the model once (ADR-0459).

An idle door (the terminal's prompt, the server's beat) reports each command that exited and was
not reported yet, and that report starts a turn. It did so too when the model had waited for the
command with ``TaskOutput`` and read how it ended, or had stopped it itself.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

import pytest

import zakcode.tools.builtins.bash as bash_tool
from zakcode import Agent
from zakcode.agent.loop import AgentLoop
from zakcode.background import BackgroundTask, BackgroundTasks
from zakcode.config import Settings
from zakcode.events import AgentDone
from zakcode.messages import Message, ToolResultBlock
from zakcode.permissions import PermissionMode
from zakcode.providers.base import Capabilities, LLMResult, Provider, RequestFailed, ToolCall
from zakcode.server.app import create_app
from zakcode.session.say_inbox import say_path, write_say
from zakcode.session.store import Session, SessionStore
from zakcode.tools.builtins import default_registry

BOTH = pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streamed"])


def _start(command: str = "echo ok") -> ToolCall:
    arguments = {"command": command, "run_in_background": True}
    return ToolCall(id=command, name="Bash", arguments=arguments)


def _of_the_last(name: str, **arguments: Any) -> ToolCall:
    """A call about the command that was started last."""
    return ToolCall(id=name, name=name, arguments=arguments)


WAIT, STOP = _of_the_last("TaskOutput", timeout=60_000), _of_the_last("TaskStop")
LOOK = _of_the_last("TaskOutput", block=False)


class _Provider(Provider):
    """Plays its moves, then says that it is done, to whatever it is asked. ``fails_at`` is the
    call that the provider refuses."""

    def __init__(self, *moves: ToolCall, fails_at: int = 0) -> None:
        self._moves = moves
        self._fails_at = fails_at
        self.calls = 0

    async def acomplete(self, messages: list[Message], **_: Any) -> LLMResult:
        self.calls += 1
        if self.calls == self._fails_at:
            raise RequestFailed("no such model")
        if self.calls > len(self._moves):
            return LLMResult(text="done")
        move = self._moves[self.calls - 1]
        if move.name != "Bash":
            started = [
                block.data["task_id"]
                for message in messages
                for block in message.blocks
                if isinstance(block, ToolResultBlock) and (block.data or {}).get("task_id")
            ]
            move = move.model_copy(update={"arguments": {**move.arguments, "task_id": started[-1]}})
        return LLMResult(tool_calls=[move])

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(supports_tools=True, context_window=8192)


async def _turn(loop: AgentLoop, streaming: bool, text: str = "run the suite") -> str:
    if not streaming:
        return (await loop.arun_turn(text)).stop_reason
    ends = [e.stop_reason async for e in loop.astream_turn(text) if isinstance(e, AgentDone)]
    return ends[-1]


async def _all_exited(tasks: BackgroundTasks) -> None:
    for task in tasks.records():
        assert (await tasks.wait(task, 60))[0] != "running"


def _reported(note: str | None) -> list[str]:
    return re.findall(r'command "(.*?)"', note or "")


def _loop(root: Path, provider: Provider, store: SessionStore) -> AgentLoop:
    session = Session(cwd=str(root), model="scripted/test")
    return AgentLoop(provider, default_registry(), session, workspace_root=root, store=store)


@BOTH
@pytest.mark.parametrize(
    ("moves", "due"),
    [
        ([_start(), WAIT], []),
        ([_start("exit 3"), WAIT], []),
        ([_start("sleep 0.3"), LOOK, WAIT], []),
        ([_start("sleep 60"), STOP], []),
        ([_start("echo a"), _start("echo b"), WAIT], ["echo a"]),
        ([_start()], ["echo ok"]),
        ([_start("sleep 0.5"), LOOK], ["sleep 0.5"]),
    ],
    ids=[
        "waited for",
        "failed, waited for",
        "looked at, then waited for",
        "stopped",
        "one of two waited for",
        "never asked about",
        "looked at while it ran",
    ],
)
def test_only_an_end_the_model_has_not_read_is_reported(
    tmp_path: Path, moves: list[ToolCall], due: list[str], streaming: bool
) -> None:
    store = SessionStore(base_dir=tmp_path / "sessions")

    async def scenario() -> None:
        loop = _loop(tmp_path, _Provider(*moves), store)
        assert await _turn(loop, streaming) == "completed"
        await _all_exited(loop.background_tasks)
        saved = BackgroundTasks(store.load(loop.session.id))
        for door in (loop.background_tasks, saved):  # the terminal's, the server's
            assert _reported(door.take_notifications()) == due
            assert door.take_notifications() is None

    asyncio.run(scenario())


@BOTH
def test_a_command_moved_to_the_background_and_waited_for_is_not_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, streaming: bool
) -> None:
    monkeypatch.setattr(bash_tool, "_DEFAULT_TIMEOUT", 0.1)

    async def scenario() -> None:
        slow = ToolCall(id="s", name="Bash", arguments={"command": "sleep 0.4"})
        loop = _loop(tmp_path, _Provider(slow, WAIT), SessionStore(base_dir=tmp_path / "sessions"))
        assert await _turn(loop, streaming) == "completed"
        (task,) = loop.background_tasks.records()
        assert loop.background_tasks.status(task) == ("completed", 0)
        assert loop.background_tasks.take_notifications() is None

    asyncio.run(scenario())


@BOTH
@pytest.mark.parametrize("goes_on", [False, True], ids=["idle", "the next message comes first"])
def test_an_end_that_the_turn_did_not_live_to_read_is_still_news(
    tmp_path: Path, goes_on: bool, streaming: bool
) -> None:
    """The provider fails on the call that would have read it."""

    async def scenario() -> None:
        provider = _Provider(_start(), WAIT, fails_at=3)
        loop = _loop(tmp_path, provider, SessionStore(base_dir=tmp_path / "sessions"))
        assert await _turn(loop, streaming) == "provider_error"
        if goes_on:
            assert await _turn(loop, streaming, "go on") == "completed"
        due = _reported(loop.background_tasks.take_notifications())
        assert due == ([] if goes_on else ["echo ok"])

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("data", "told"),
    [
        ({"task_id": "t1", "status": "completed", "exit_code": 0}, True),
        ({"task_id": "t1", "status": "killed"}, True),
        ({"task_id": "t1", "status": "lost"}, True),
        ({"task_id": "t1", "stopped": True}, True),
        ({"task_id": "t1", "stopped": False}, False),
        ({"task_id": "t1", "status": "running"}, False),
        ({"task_id": "t1", "background": True}, False),
        ({"task_id": "t2", "status": "completed"}, False),
        ({"status": "completed"}, False),
        (None, False),
    ],
)
def test_which_results_say_that_a_command_is_over(data: dict[str, Any] | None, told: bool) -> None:
    task = BackgroundTask(
        id="t1", command="make", cwd=".", output_file="", exit_file="", pid=-1, started_at=""
    )
    session = Session(cwd=".", model="m", background_tasks=[task])
    session.add_message(Message(role="tool", blocks=[ToolResultBlock(tool_use_id="1", data=data)]))
    BackgroundTasks(session).note_answered()
    assert session.background_tasks[0].notified is told


@pytest.mark.parametrize(
    ("moves", "turns", "calls"),
    [([_start(), WAIT], 1, 3), ([_start("sleep 60"), STOP], 1, 3), ([_start()], 2, 3)],
    ids=["waited for", "stopped", "never asked about"],
)
def test_the_server_starts_a_turn_only_for_news(
    tmp_path: Path, moves: list[ToolCall], turns: int, calls: int
) -> None:
    """A real agent behind the real server, from a message to an idle beat."""
    provider = _Provider(*moves)
    settings = Settings(
        default_model="scripted/test",
        workspace_root=tmp_path,
        permission_mode=PermissionMode.ALLOW.value,
    )
    store = SessionStore(base_dir=tmp_path / "sessions")
    agents: list[Agent] = []

    def build(session: Session, model: str | None, prompter: object) -> Agent:  # noqa: ARG001
        agents.append(
            Agent(session=session, settings=settings, provider=provider, session_store=store)
        )
        return agents[-1]

    app = create_app(settings=settings, store=store, agent_factory=build)

    async def scenario() -> int:
        write_say(say_path(tmp_path), "run the suite")
        ran = 0
        while await app.state.consume_one_say():
            ran += 1
            await _all_exited(agents[-1].loop.background_tasks)
        return ran

    assert (asyncio.run(scenario()), provider.calls) == (turns, calls)
