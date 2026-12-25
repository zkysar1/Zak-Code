"""A run that is ending takes nothing more from the world (ADR-0463).

A served run ends by a line in the say inbox, and the turn that reads it saves what the run learned.
The vessel went on sending perceptions meanwhile, and the loop folded each into that same turn: new
input, which the model answered, so the turn ran on after its stop was done. From the moment the
stop is accepted, perceptions, urgent events and viewer suggestions now stay in their inboxes.

The scripted model here behaves like the measured one. It works until it reads the stop line, then
makes its save steps, and it answers every perception or suggestion it finds with one more step.
What reaches it is counted from the messages of its calls. No network, real loop, real routes.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

import zakcode.agent.loop as loop_module
from tests.test_observe_hook import _command, _declare, _hook, _records
from zakcode.agent.loop import AgentLoop
from zakcode.config import Settings, load_settings
from zakcode.events import AgentDone, AgentEvent
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.server.app import create_app
from zakcode.session.observation_inbox import observation_path, urgent_path
from zakcode.session.say_inbox import nudge_path, say_path, write_say
from zakcode.session.store import Session, SessionStore
from zakcode.tools.base import Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec
from zakcode.usage import Usage
from zakcode.wakeup import Wakeup

STOP_LINE = "/stop probe"
SAVES = 3
#: More steps than any scenario needs: a run that never ends stops here instead of hanging. A step
#: takes 0.02 s, or less by a clock that ticks as Windows' does, and one scenario waits for 1 s.
MAX_STEPS = 200


class _Step(Tool):
    """One step of the model's work. It takes a moment, as a real one does."""

    def __init__(self, name: str, log: list[str]) -> None:
        self.spec = ToolSpec(name=name, description=f"One {name} step.")
        self._log = log

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self._log.append(self.spec.name)
        await asyncio.sleep(0.02)
        return ToolResult.ok(output=f"{self.spec.name} {len(self._log)}")


class _Mind(Provider):
    """Works until it reads the stop line, saves, and answers whatever the world sends it."""

    def __init__(self, home: _Home) -> None:
        self._home = home

    async def acomplete(self, messages: list[Any], **kwargs: Any) -> LLMResult:
        home = self._home
        home.model_calls += 1
        home.read = "\n".join(m.text for m in messages)
        stopped = STOP_LINE in home.read
        inputs = home.read.count("[perception") + home.read.count("[viewer suggestion")
        if stopped and home.on_stopping is not None:
            await home.on_stopping(home.log.count("save"))
        if home.model_calls > MAX_STEPS:
            return LLMResult(text="gave up")
        if stopped and home.log.count("save") < SAVES:
            step = "save"
        elif inputs > home.answered:
            home.answered, step = inputs, "react"
        elif stopped or home.brief:
            return LLMResult(text="all done")
        else:
            step = "work"
        call = ToolCall(id=f"c{home.model_calls}", name=step, arguments={"n": home.model_calls})
        return LLMResult(text="", tool_calls=[call])

    def count_tokens(self, messages: list[Any], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=200_000)


class _LoopAgent:
    """The real loop behind the factory seam of the server."""

    def __init__(self, session: Session, loop: AgentLoop) -> None:
        self.session = session
        self.loop = loop

    async def astream_turn(self, user_text: str, **kwargs: Any) -> AsyncIterator[AgentEvent]:
        async for event in self.loop.astream_turn(user_text, **kwargs):
            yield event

    async def arun_turn(self, user_text: str, **kwargs: Any) -> Any:
        return await self.loop.arun_turn(user_text, **kwargs)


class _Home:
    """One Mind: its workspace, its server, and what its model read and did."""

    def __init__(self, root: Path, *, brief: bool = False, **settings: Any) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.brief = brief  # ends its turn as soon as nothing is left to answer
        self.log: list[str] = []
        self.read = ""
        self.model_calls = 0
        self.answered = 0
        self.endings: list[str] = []
        self.on_stopping: Callable[[int], Any] | None = None
        ending = {"run_stop_message": STOP_LINE, "run_consolidation_reserve": 10.0}
        options: dict[str, Any] = ending | settings
        self.app = create_app(
            settings=Settings(
                default_model="scripted/test",
                context_window=200_000,
                workspace_root=root,
                **options,
            ),
            store=SessionStore(base_dir=root / "sessions"),
            agent_factory=lambda session, model, prompter: self._agent(session),
            on_run_end=self._on_run_end,
        )

    async def _on_run_end(self, reason: str) -> None:
        self.endings.append(reason)

    def _agent(self, session: Session) -> _LoopAgent:
        registry = ToolRegistry()
        for name in ("work", "save", "react"):
            registry.register(_Step(name, self.log))
        loop = AgentLoop(
            _Mind(self),
            registry,
            session,
            settings=load_settings(workspace_root=self.root),
            max_iterations=MAX_STEPS + 5,
            consume_say_inbox=True,
            consume_observation_inbox=True,
        )
        return _LoopAgent(session, loop)

    async def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(path, json=body)
        assert response.status_code == 200, response.text
        return dict(response.json())

    async def stop(self) -> None:
        await self.post("/run/stop", {"reason": "stopped"})

    async def perceive(self, text: str, **over: Any) -> dict[str, Any]:
        body = {
            "envelopeVersion": 1,
            "externalClientRef": "char-1",
            "observedAt": "2026-12-23T22:00:00Z",
            "observation": {"nearby": [text]},
            "kind": "change",
        }
        return await self.post("/observe", body | over)

    async def urgent(self, seq: int, text: str) -> dict[str, Any]:
        event = {"urgentKind": "spoken-to", "logId": "log-a", "seq": seq, "entry": {"text": text}}
        return await self.perceive("", kind="urgent", observation={"urgentEvent": event})

    async def suggest(self, text: str) -> None:
        await self.post("/nudge", {"text": text})

    def run(self) -> asyncio.Task[None]:
        assert write_say(say_path(self.root), "hello")
        return asyncio.create_task(self.app.state.consume_say_loop())


@pytest.fixture(autouse=True)
def _no_pacing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The two delivery bounds are pinned elsewhere; here they would only hide a delivery."""
    monkeypatch.setattr(loop_module, "_OBSERVATION_INTERVAL_S", 0.0)
    monkeypatch.setattr(loop_module, "_URGENT_INTERVAL_S", 0.0)


async def _until(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "the awaited condition never got there"
        await asyncio.sleep(0.01)


def _on_disk(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def test_after_the_stop_only_the_save_steps_run(tmp_path: Path) -> None:
    """Input arrives between "stop accepted" and "finished", at every model call of the ending,
    the one that finds its saving done included. None of it reaches the model, every save step
    runs, and the run ends on its own."""
    home = _Home(tmp_path / "one")

    async def world_goes_on(saves: int) -> None:
        await home.perceive(f"LATE-FRAME-{saves}")
        await home.urgent(10 + saves, f"LATE-WORD-{saves}")
        if not nudge_path(home.root).exists():
            await home.suggest("LATE-SUGGESTION")

    home.on_stopping = world_goes_on

    async def scenario() -> None:
        task = home.run()
        await _until(lambda: "work" in home.log)
        # The control: before the stop, all three lanes reach the running turn.
        await home.perceive("EARLY-FRAME")
        await home.urgent(1, "EARLY-WORD")
        await home.suggest("EARLY-SUGGESTION")
        await _until(
            lambda: all(w in home.read for w in ("EARLY-FRAME", "EARLY-WORD", "EARLY-SUGGESTION"))
        )
        await _until(lambda: home.log[-1] == "work")
        home.log.append("STOP")
        await home.stop()
        await asyncio.wait_for(task, timeout=20)

    asyncio.run(scenario())
    after = home.log[home.log.index("STOP") + 1 :]
    assert "LATE" not in home.read, "input that came after the stop reached the model"
    assert after.count("save") == SAVES, "a save step of the ending was lost"
    assert "react" not in after, f"the ending answered the world: {after}"
    assert home.endings == ["stopped"]
    # Nothing is thrown away either: the newest frame, every event and the suggestion wait.
    assert f"LATE-FRAME-{SAVES}" in _on_disk(observation_path(home.root))
    queue = _on_disk(urgent_path(home.root))
    assert all(f"LATE-WORD-{n}" in queue for n in range(SAVES + 1))
    assert "LATE-SUGGESTION" in _on_disk(nudge_path(home.root))


def test_what_was_accepted_before_the_stop_and_not_read_waits_for_the_next_run(
    tmp_path: Path,
) -> None:
    """Staged but unread when the stop lands: not shown to the ending, not lost. An event part of
    the frame outlives the later frames, and the next run on the workspace reads all of it."""
    home = _Home(tmp_path / "one")

    async def ending() -> None:
        assert write_say(say_path(home.root), "hello")
        event = {"bodyReport": {"met": "UNREAD-REPORT"}}
        await home.perceive("", observation=event, keepUntilRead=["bodyReport"])
        await home.urgent(1, "UNREAD-WORD")
        await home.suggest("UNREAD-SUGGESTION")
        await home.stop()
        await home.perceive("LATER-FRAME")
        await asyncio.wait_for(asyncio.create_task(home.app.state.consume_say_loop()), 20)

    asyncio.run(ending())
    assert "UNREAD" not in home.read
    assert home.endings == ["stopped"]

    again = _Home(home.root, brief=True)

    async def next_run() -> None:
        task = again.run()
        wanted = ("UNREAD-REPORT", "UNREAD-WORD", "UNREAD-SUGGESTION", "LATER-FRAME")
        await _until(lambda: all(w in again.read for w in wanted))
        await again.stop()
        await asyncio.wait_for(task, timeout=20)

    asyncio.run(next_run())
    assert again.endings == ["stopped"]


def test_input_after_the_run_has_finished_starts_nothing(tmp_path: Path) -> None:
    home = _Home(tmp_path / "one")

    async def scenario() -> int:
        task = home.run()
        await _until(lambda: "work" in home.log)
        await home.stop()
        await asyncio.wait_for(task, timeout=20)
        calls = home.model_calls
        await home.perceive("AFTER-FRAME")
        await home.urgent(1, "AFTER-WORD")
        await home.suggest("AFTER-SUGGESTION")
        # One consumer beat by hand: the suggestion alone would open a turn on an idle server.
        assert await home.app.state.consume_one_say() is False
        return calls

    calls = asyncio.run(scenario())
    assert home.model_calls == calls
    assert "AFTER-SUGGESTION" in _on_disk(nudge_path(home.root))


@pytest.mark.parametrize("route", ["/chat", "/chat/stream"])
@pytest.mark.parametrize("ending", [False, True])
def test_a_chat_turn_reads_no_staged_frame_while_the_run_ends(
    tmp_path: Path, route: str, ending: bool
) -> None:
    """A client's own chat turn is a turn like any other: it reads the staged frame, and after the
    stop it does not. The frame waits on disk."""
    home = _Home(tmp_path / "one", brief=True)

    async def scenario() -> None:
        if ending:
            await home.stop()
        await home.perceive("STAGED-FRAME")
        transport = httpx.ASGITransport(app=home.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            answer = await client.post(route, json={"message": "what do you see"})
        assert answer.status_code == 200, answer.text
        assert "all done" in answer.text

    asyncio.run(scenario())
    assert "what do you see" in home.read
    assert ("STAGED-FRAME" in home.read) is not ending
    assert ("STAGED-FRAME" in _on_disk(observation_path(home.root))) is ending


def test_stopping_one_character_leaves_the_other_ones_senses_alone(tmp_path: Path) -> None:
    """A home with a Mind per character runs a server for each. One is stopped while the world
    talks to both: the stopped one saves and ends, the other goes on hearing."""
    stopped, living = _Home(tmp_path / "home+a"), _Home(tmp_path / "home+b")

    async def scenario() -> None:
        tasks = [stopped.run(), living.run()]
        await _until(lambda: "work" in stopped.log and "work" in living.log)
        await stopped.stop()
        for home in (stopped, living):
            await home.perceive("LATE-FRAME")
            await home.urgent(1, "LATE-WORD")
            await home.suggest("LATE-SUGGESTION")
        await asyncio.wait_for(tasks[0], timeout=20)
        await _until(
            lambda: all(w in living.read for w in ("LATE-FRAME", "LATE-WORD", "LATE-SUGGESTION"))
        )
        assert living.endings == []
        await living.stop()
        await asyncio.wait_for(tasks[1], timeout=20)

    asyncio.run(scenario())
    assert "LATE" not in stopped.read
    assert (stopped.log.count("save"), stopped.log.count("react")) == (SAVES, 0)
    assert "react" in living.log


def test_the_clocks_ending_holds_the_world_too(tmp_path: Path) -> None:
    """The cap opens the same ending without a ``/run/stop``."""
    home = _Home(tmp_path / "one", run_max_duration=11.0)  # the reserve leaves one second

    async def world_goes_on(saves: int) -> None:
        await home.perceive(f"LATE-FRAME-{saves}")

    home.on_stopping = world_goes_on

    async def scenario() -> None:
        await asyncio.wait_for(home.run(), timeout=25)

    asyncio.run(scenario())
    assert home.endings == ["duration_cap"]
    assert "LATE" not in home.read
    assert home.log.count("save") == SAVES


def test_a_run_with_no_ending_line_holds_the_world_after_its_stop(tmp_path: Path) -> None:
    """With no line configured, ``/run/stop`` lets the turn in flight finish, so finish it must."""
    home = _Home(tmp_path / "one", run_stop_message=None, run_consolidation_reserve=0.0)

    async def scenario() -> None:
        task = home.run()
        await _until(lambda: "work" in home.log)
        await home.stop()
        home.brief = True
        await home.perceive("LATE-FRAME")
        await asyncio.wait_for(task, timeout=20)

    asyncio.run(scenario())
    assert "LATE-FRAME" not in home.read
    assert "react" not in home.log
    assert home.endings == ["stopped"]


def test_a_suggestion_opens_no_turn_after_a_cap_with_no_ending_line(tmp_path: Path) -> None:
    home = _Home(
        tmp_path / "one",
        run_stop_message=None,
        run_consolidation_reserve=0.0,
        run_max_duration=0.5,
    )

    async def scenario() -> bool:
        await asyncio.wait_for(asyncio.create_task(home.app.state.consume_say_loop()), 20)
        await home.suggest("AFTER-SUGGESTION")
        return bool(await home.app.state.consume_one_say())

    assert asyncio.run(scenario()) is False
    assert home.endings == ["duration_cap"]


def test_a_suggestion_held_for_the_next_run_does_not_hold_the_chats(tmp_path: Path) -> None:
    home = _Home(tmp_path / "one")

    async def scenario() -> int:
        task = home.run()
        await _until(lambda: "work" in home.log)
        await home.stop()
        await asyncio.wait_for(task, timeout=20)
        await home.suggest("LATE-SUGGESTION")
        transport = httpx.ASGITransport(app=home.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.put("/sessions/current", json={"session_id": None})
        return response.status_code

    assert asyncio.run(scenario()) == 200
    assert "LATE-SUGGESTION" in _on_disk(nudge_path(home.root))


def test_a_stop_during_the_wait_of_an_urgent_delivery_holds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An urgent delivery inside its bound sleeps before it reads. A stop accepted in that sleep
    counts: the queue is looked at again only after asking once more."""
    monkeypatch.setattr(loop_module, "_URGENT_INTERVAL_S", 0.5)
    home = _Home(tmp_path / "one")

    async def scenario() -> None:
        task = home.run()
        await _until(lambda: "work" in home.log)
        await home.urgent(1, "FIRST-WORD")
        await _until(lambda: "FIRST-WORD" in home.read)
        await home.urgent(2, "LATE-WORD")
        await asyncio.sleep(0.2)  # the delivery is asleep: the step before it took 0.02 s
        await home.stop()
        await asyncio.wait_for(task, timeout=20)

    asyncio.run(scenario())
    assert "LATE-WORD" not in home.read
    assert "LATE-WORD" in _on_disk(urgent_path(home.root))
    assert home.endings == ["stopped"]


def test_an_ending_run_is_not_woken(tmp_path: Path) -> None:
    """The workspace's wake hook runs for a change before the stop and for none after it."""
    home = _Home(tmp_path / "one")
    _declare(home.root, _command(_hook(tmp_path, "woken")))

    async def scenario() -> tuple[str, str, str]:
        before = await home.perceive("before")
        await home.stop()
        return (
            before["wake"],
            (await home.perceive("after"))["wake"],
            (await home.urgent(1, "after"))["wake"],
        )

    assert asyncio.run(scenario()) == ("delivered", "not-attempted", "not-attempted")
    assert len(_records(tmp_path, "woken")) == 1


class _FailsOnce:
    """The turn that takes the stop line fails at the provider; the next one finishes the save."""

    def __init__(self, session: Session, seen: list[str], *, arm: bool) -> None:
        self.session, self._seen, self._arm = session, seen, arm

    async def astream_turn(self, user_text: str, **kwargs: Any) -> AsyncIterator[AgentEvent]:
        self._seen.append(user_text)
        first = len(self._seen) == 1
        if first and self._arm:
            self.session.pending_wakeup = Wakeup(
                prompt="finish the save", due_at=0.0, armed_at=0.0, delay_seconds=0
            )
        reason = "provider_error" if first else "completed"
        yield AgentDone(stop_reason=reason, iterations=1, usage=Usage())


@pytest.mark.parametrize("arm", [True, False])
def test_the_sessions_own_wake_up_still_finishes_a_save_that_failed(
    tmp_path: Path, arm: bool
) -> None:
    """The hold is on what the world sends. A wake-up the session armed is its own work, and may be
    the only thing that brings a failed save back; a suggestion alone opens no turn."""
    seen: list[str] = []
    endings: list[str] = []

    async def on_run_end(reason: str) -> None:
        endings.append(reason)

    app = create_app(
        settings=Settings(
            default_model="scripted/test",
            context_window=8192,
            workspace_root=tmp_path,
            run_stop_message=STOP_LINE,
            run_consolidation_reserve=2.0,
        ),
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _FailsOnce(session, seen, arm=arm),
        on_run_end=on_run_end,
    )

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.post("/run/stop", json={})).status_code == 200
            assert (await client.post("/nudge", json={"text": "look up"})).status_code == 200
        await asyncio.wait_for(app.state.consume_say_loop(), timeout=10)

    asyncio.run(scenario())
    assert seen[0] == STOP_LINE
    assert len(seen) == (2 if arm else 1), seen
    assert not any("look up" in text for text in seen)
    assert json.dumps(endings) == '["stopped"]'
    assert nudge_path(tmp_path).exists()
