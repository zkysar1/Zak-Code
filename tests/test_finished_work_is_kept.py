"""What is finished stays finished, whatever ends the turn, and what is not stays open.

The model here has lines to add to a file, and asks for each one that no result shows as added. So
work whose result got lost is done again, and shows as a line that is there twice.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from zakcode.agent.loop import AgentLoop
from zakcode.config import load_settings
from zakcode.events import AgentDone
from zakcode.messages import Message, ToolResultBlock
from zakcode.permissions import PermissionMode, PermissionPolicy, PermissionTier
from zakcode.providers.base import (
    Capabilities,
    LLMResult,
    Provider,
    ProviderError,
    ProviderStreamEvent,
    ProviderUnavailable,
    RateLimited,
    RequestFailed,
    StreamDone,
    StreamTextDelta,
    StreamToolCallDelta,
    TimedOut,
    ToolCall,
)
from zakcode.session.store import Session, SessionStore
from zakcode.tools import default_registry
from zakcode.tools.base import Tool, ToolContext, ToolResult, ToolSpec

posix = pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
LINES = ["a", "b", "c", "d"]


class _Add(Tool):
    spec = ToolSpec(
        name="add",
        description="Add a line.",
        required_permission=PermissionTier.WORKSPACE_WRITE,
    )

    def __init__(self, dies_at: str | None = None) -> None:
        self.dies_at = dies_at

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        with Path(ctx.workspace_root, "log.txt").open("a", encoding="utf-8") as log:
            log.write(f"{args['line']}\n")
        if args["line"] == self.dies_at:
            os._exit(9)  # as if it was killed: nothing is saved or tidied up
        return ToolResult.ok(output=f"added {args['line']}")


class _Model(Provider):
    """Plays the replies it is given, then adds its lines, ``at_once`` in a reply, then is done.

    Request number ``fails_at`` fails, before its first word or, with ``late``, behind its last one.
    A streamed reply comes ``ends`` times, its calls and that it is over.
    """

    def __init__(
        self,
        *plays: LLMResult,
        lines: Sequence[str] = (),
        at_once: int = 1,
        fails_at: int = 0,
        error: ProviderError | None = None,
        late: bool = False,
        ends: int = 1,
    ) -> None:
        self.plays, self.lines, self.at_once = list(plays), lines, at_once
        self.fails_at, self.error, self.late, self.ends = fails_at, error, late, ends
        self.requests: list[list[Message]] = []

    def _reply(self, messages: list[Message]) -> LLMResult:
        if self.plays:
            return self.plays.pop(0)
        shown = {b.output for m in messages for b in m.blocks if isinstance(b, ToolResultBlock)}
        left = [line for line in self.lines if f"added {line}" not in shown][: self.at_once]
        turn = len(self.requests)
        calls = [
            ToolCall(id=f"{line}-{turn}", name="add", arguments={"line": line}) for line in left
        ]
        return LLMResult(tool_calls=calls) if calls else LLMResult(text="All done.")

    def _error(self, messages: list[Message]) -> ProviderError | None:
        self.requests.append(list(messages))
        return self.error if len(self.requests) == self.fails_at else None

    async def acomplete(self, messages: list[Message], **kwargs: Any) -> LLMResult:
        if error := self._error(messages):
            raise error
        return self._reply(messages)

    async def astream(
        self, messages: list[Message], **kwargs: Any
    ) -> AsyncIterator[ProviderStreamEvent]:
        error = self._error(messages)
        if error and not self.late:
            raise error
        reply = self._reply(messages)
        if reply.text:
            yield StreamTextDelta(text=reply.text)
        for _ in range(self.ends):
            for index, call in enumerate(reply.tool_calls):
                words = json.dumps(call.arguments)
                yield StreamToolCallDelta(
                    index=index, id=call.id, name=call.name, arguments_delta=words
                )
            if error:
                raise error
            yield StreamDone(finish_reason="stop")

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=100_000)


class _Process:
    """Each turn has a loop of its own, which goes on with the session as the disk has it."""

    def __init__(self, root: Path, *, stream: bool, late: bool = False) -> None:
        self.root, self.stream, self.late = root, stream, late
        self.store = SessionStore(base_dir=root / ".sessions")
        self.session = Session(id="s", cwd=str(root), model="scripted/test")
        if not self.store.exists("s"):
            self.store.save(self.session)

    async def turn(self, model: _Model, *, dies_at: str | None = None) -> str:
        registry = default_registry()
        registry.register(_Add(dies_at))
        loop = AgentLoop(
            model,
            registry,
            self.store.load(self.session.id),
            permission_policy=PermissionPolicy(PermissionMode.ALLOW),
            settings=load_settings(workspace_root=self.root),
            workspace_root=self.root,
            store=self.store,
        )
        if not self.stream:
            return str((await loop.arun_turn("do your list")).stop_reason)
        events = [event async for event in loop.astream_turn("do your list")]
        (end,) = [event for event in events if isinstance(event, AgentDone)]
        return str(end.stop_reason)

    def log(self) -> list[str]:
        log = self.root / "log.txt"
        return log.read_text(encoding="utf-8").split() if log.exists() else []


@pytest.fixture(params=["buffered", "streamed"])
def process(request: pytest.FixtureRequest, tmp_path: Path) -> _Process:
    return _Process(tmp_path, stream=request.param != "buffered", late=request.param == "cut off")


#: ``cut off``: a stream that breaks with every word of the reply there, but not its end.
ways = pytest.mark.parametrize("process", ["buffered", "streamed", "cut off"], indirect=True)


# ── the provider fails ───────────────────────────────────────────────────────────


@ways
@pytest.mark.parametrize(("at_once", "fails_at"), [(1, 1), (1, 3), (2, 2), (4, 2)])
async def test_what_ran_before_the_provider_failed_is_not_run_again(
    process: _Process, at_once: int, fails_at: int
) -> None:
    error = RequestFailed("400")
    broken = _Model(lines=LINES, at_once=at_once, fails_at=fails_at, error=error, late=process.late)
    assert await process.turn(broken) == "provider_error"
    done = process.log()
    assert done == LINES[: at_once * (fails_at - 1)]  # and nothing of the reply that failed
    model = _Model(lines=LINES, at_once=at_once)
    assert await process.turn(model) == "completed"
    assert process.log() == LINES
    assert len(model.requests) == -(-(len(LINES) - len(done)) // at_once) + 1


@ways
@pytest.mark.parametrize("error", [ProviderUnavailable, RateLimited, TimedOut])
async def test_a_failure_that_passes_costs_one_request_and_no_work(
    process: _Process, monkeypatch: pytest.MonkeyPatch, error: type[ProviderError]
) -> None:
    monkeypatch.setattr("zakcode.agent.loop._RETRY_BASE_DELAY", 0.0)
    model = _Model(lines=LINES, fails_at=3, error=error("try again"), late=process.late)
    assert await process.turn(model) == "completed"
    assert process.log() == LINES
    assert len(model.requests) == len(LINES) + 2  # the retry, and the reply that ends the turn


# ── the process dies ─────────────────────────────────────────────────────────────

#: Adds the lines in a process of its own, which dies as it adds the third.
DIES = f"""
import asyncio, sys
from pathlib import Path
from {__name__} import LINES, _Model, _Process
process = _Process(Path(sys.argv[1]), stream=sys.argv[2] == "True")
asyncio.run(process.turn(_Model(lines=LINES, at_once=int(sys.argv[3])), dies_at="c"))
"""


@pytest.mark.parametrize("at_once", [1, 2, 4])
async def test_a_process_that_dies_leaves_what_it_finished(process: _Process, at_once: int) -> None:
    """Of the call that it was at nobody knows how it ended, and the model is told so."""
    arguments = [str(process.root), str(process.stream), str(at_once)]
    path = os.pathsep.join(filter(None, sys.path))
    died = subprocess.run(
        [sys.executable, "-c", DIES, *arguments], env={**os.environ, "PYTHONPATH": path}
    )
    assert died.returncode == 9
    model = _Model(lines=LINES, at_once=at_once)
    assert await process.turn(model) == "completed"
    results = [b for m in model.requests[0] for b in m.blocks if isinstance(b, ToolResultBlock)]
    assert [(result.output or "").split(":")[0] for result in results] == [
        *("added a", "added b", "Interrupted"),
        *["Not executed"] * (at_once > 1),
    ]
    assert process.log() == ["a", "b", "c", "c", "d"]


# ── a reply ends twice ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("process", ["streamed"], indirect=True)
async def test_a_reply_that_ends_twice_is_acted_on_once(process: _Process) -> None:
    model = _Model(lines=LINES, at_once=2, ends=2)
    assert await process.turn(model) == "completed"
    assert process.log() == LINES
    assert len(model.requests) == 3


# ── scripts ──────────────────────────────────────────────────────────────────────


def _script(name: str, *, works: bool = True) -> ToolCall:
    """A script that adds its name to the log each time it runs."""
    text = f"open('log.txt', 'a').write('{name}\\n')\n" + "raise SystemExit(3)\n" * (not works)
    arguments = {"file_path": f"{name}.py", "content": text}
    return ToolCall(id=f"write-{name}", name="Write", arguments=arguments)


def _run(name: str) -> ToolCall:
    command = f'"{sys.executable}" {name}.py'
    return ToolCall(id=f"run-{name}", name="Bash", arguments={"command": command})


def _plays(*calls: ToolCall) -> list[LLMResult]:
    return [LLMResult(tool_calls=[call]) for call in calls]


@posix
async def test_a_new_process_asks_nothing_about_a_script_that_ran(process: _Process) -> None:
    assert await process.turn(_Model(*_plays(_script("a"), _run("a")))) == "completed"
    model = _Model()
    assert await process.turn(model) == "completed"
    assert process.log() == ["a"]
    assert len(model.requests) == 1


@posix
@pytest.mark.parametrize(("works", "ends"), [(True, "completed"), (False, "recipe_stalled")])
async def test_a_script_that_ran_speaks_for_no_other(
    process: _Process, works: bool, ends: str
) -> None:
    model = _Model(*_plays(_script("a"), _script("b", works=works), _run("a")))
    assert await process.turn(model) == ends
    assert process.log().count("a") == 1
    assert process.log().count("b") == 1  # the harness ran it
