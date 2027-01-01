"""No model call starts after a hard stop, and a run that ends in its own time retries (ADR-0499).

A host about to delete the machine cuts the run, and no model call starts then (ADR-0506).

A stop cuts the call in flight, which reads as an outage, and the loop used to call again after the
backoff. The real loop and the real server signals are driven here, with a model whose calls fail
when the test says so.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import zakcode.agent.subagent as subagent_module
import zakcode.providers.litellm_provider as lp
import zakcode.server.app as app_module
from zakcode.agent.budget import IterationBudget
from zakcode.agent.loop import AgentLoop
from zakcode.agent.subagent import GENERAL_PURPOSE, SubAgentManager, SubAgentRunner
from zakcode.config import Settings, load_settings
from zakcode.events import AgentEvent
from zakcode.messages import Message, ToolResultBlock
from zakcode.providers.base import (
    Capabilities,
    LLMResult,
    Provider,
    ProviderUnavailable,
    ToolCall,
)
from zakcode.providers.litellm_provider import LiteLLMProvider
from zakcode.providers.spend_gate import HostCut, get_gate, reset_gate_for_tests
from zakcode.server.app import create_app
from zakcode.session.say_inbox import say_path, write_say
from zakcode.session.store import Session, SessionStore
from zakcode.tools.base import ToolRegistry
from zakcode.tools.builtins.task import TaskTool

STOP_LINE = "/stop probe"
DIGEST = "what was done?"


@pytest.fixture(autouse=True)
def _fresh_gate() -> Iterator[None]:
    """A cut holds for the life of the process's spend gate, so each test gets a new one after."""
    yield
    reset_gate_for_tests(None)


class _Model(Provider):
    """Its first ``cuts`` calls fail once ``cut`` is set, and every other one answers."""

    def __init__(self, cuts: int, backoff: float) -> None:
        self.cuts = cuts
        self.backoff = backoff
        self.cut = asyncio.Event()
        self.asked: list[str] = []

    async def acomplete(self, messages: list[Any], **kwargs: Any) -> LLMResult:
        self.asked.append("digest" if any(DIGEST in m.text for m in messages) else "turn")
        if len(self.asked) <= self.cuts:
            await self.cut.wait()
            raise ProviderUnavailable("connection lost", retry_after=self.backoff)
        return LLMResult(text="all done")

    def count_tokens(self, messages: list[Any], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=200_000)


class _LoopAgent:
    def __init__(self, session: Session, loop: AgentLoop) -> None:
        self.session = session
        self.loop = loop

    async def astream_turn(self, user_text: str, **kwargs: Any) -> AsyncIterator[AgentEvent]:
        async for event in self.loop.astream_turn(user_text, **kwargs):
            yield event

    async def arun_turn(self, user_text: str, **kwargs: Any) -> Any:
        return await self.loop.arun_turn(user_text, **kwargs)


class _Run:
    """One served run. ``told`` is the process having been told to exit."""

    def __init__(self, root: Path, *, cuts: int = 1, backoff: float = 0.05, **over: Any) -> None:
        self.root = root
        self.model = _Model(cuts, backoff)
        self.told = False
        self.ended: list[str] = []
        self.sessions: list[Session] = []
        self.app = create_app(
            settings=Settings(
                default_model="scripted/test",
                context_window=200_000,
                workspace_root=root,
                **over,
            ),
            store=SessionStore(base_dir=root / "sessions"),
            agent_factory=lambda session, model, prompter: self._agent(session),
            on_run_end=self._on_run_end,
            exiting=lambda: self.told,
        )

    async def _on_run_end(self, reason: str) -> None:
        self.ended.append(reason)

    def _agent(self, session: Session) -> _LoopAgent:
        self.sessions.append(session)
        settings = load_settings(workspace_root=self.root)
        return _LoopAgent(
            session, AgentLoop(self.model, ToolRegistry(), session, settings=settings)
        )

    def ends(self) -> list[str]:
        """How the first turn ended, when not plainly done."""
        return [end.stop_reason for end in self.sessions[0].turn_ends]

    async def post(self, path: str, body: dict[str, Any]) -> httpx.Response:
        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(path, json=body)

    async def say(self) -> None:
        """Start the run with a say whose model call is in flight."""
        assert write_say(say_path(self.root), "hello")
        await self.app.state.start_consumer()
        await _until(lambda: self.model.asked == ["turn"])

    async def finish(self) -> None:
        await _until(lambda: bool(self.ended))
        await self.app.state.stop_consumer()


async def _until(condition: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "the awaited condition never got there"
        await asyncio.sleep(0.01)


# ── a hard stop ──────────────────────────────────────────────────────────────


def test_a_call_cut_before_the_shutdown_reaches_the_app_is_not_made_again(tmp_path: Path) -> None:
    """The process is told to exit, and the interrupt is written only once the connections have
    closed. The retry fell into that gap."""

    async def scenario() -> None:
        run = _Run(tmp_path)
        await run.say()
        run.told = True
        run.model.cut.set()
        await _until(lambda: run.ends() == ["interrupted"])
        assert write_say(say_path(tmp_path), "one more thing")
        await asyncio.sleep(1.0)
        assert run.model.asked == ["turn"]
        assert say_path(tmp_path).exists(), "a message was taken by a process that is leaving"
        await run.app.state.stop_consumer()
        assert run.model.asked == ["turn"]
        assert run.ended == ["stopped"]

    asyncio.run(scenario())


def test_a_stop_that_lands_during_the_backoff_starts_no_call(tmp_path: Path) -> None:
    async def scenario() -> None:
        run = _Run(tmp_path, backoff=0.5)
        await run.say()
        run.model.cut.set()
        await asyncio.sleep(0.2)
        assert run.ends() == []  # in the backoff
        run.told = True
        await _until(lambda: run.ends() == ["interrupted"])
        await run.app.state.stop_consumer()
        assert run.model.asked == ["turn"]

    asyncio.run(scenario())


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_the_shutdown_alone_ends_the_retry_of_a_chat_turn(tmp_path: Path, path: str) -> None:
    """A chat turn never reads the interrupt file, and the run's end does not bring its calls back:
    the consumer has left, and the run is over, before this one fails."""

    async def scenario() -> None:
        run = _Run(tmp_path)
        await run.app.state.start_consumer()
        chat = asyncio.create_task(run.post(path, {"message": "hello"}))
        await _until(lambda: run.model.asked == ["turn"])
        await run.app.state.stop_consumer()
        assert run.ended == ["stopped"]
        run.model.cut.set()
        response = await asyncio.wait_for(chat, 10.0)
        assert "interrupted" in response.text
        assert run.ends() == ["interrupted"]
        assert run.model.asked == ["turn"]

    asyncio.run(scenario())


def test_the_digest_behind_a_hard_stop_is_still_retried(tmp_path: Path) -> None:
    """The digest is the one turn a hard stop leaves time for, and it keeps its retries."""

    async def scenario() -> None:
        run = _Run(
            tmp_path, cuts=2, run_consolidation_message=DIGEST, run_consolidation_reserve=10.0
        )
        await run.say()
        run.told = True
        run.model.cut.set()
        await _until(lambda: run.ends() == ["interrupted"])
        await run.app.state.stop_consumer()
        assert run.model.asked == ["turn", "digest", "digest"]
        assert run.ended == ["stopped"]

    asyncio.run(scenario())


def test_a_turn_cut_early_keeps_the_ceiling_of_the_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shutdown finds no turn in flight then, and must not wait the whole reserve for it."""
    monkeypatch.setattr(app_module, "_HARD_STOP_WAIT_SECONDS", 1.0)

    async def scenario() -> float:
        run = _Run(
            tmp_path,
            cuts=2,
            run_consolidation_message=DIGEST,
            run_consolidation_reserve=20.0,
        )
        await run.say()
        run.told = True
        run.model.cut.set()
        await _until(lambda: run.ends() == ["interrupted"])
        run.model.backoff = 60.0  # the digest hangs in its own backoff
        started = time.monotonic()
        await run.app.state.stop_consumer()
        return time.monotonic() - started

    assert asyncio.run(scenario()) < 8.0


# ── an ending in its own time ────────────────────────────────────────────────


@pytest.mark.parametrize("told", [False, True], ids=["run-stop", "then-told-to-exit"])
def test_in_the_ending_window_the_call_is_made_again(tmp_path: Path, told: bool) -> None:
    """The last turn is the one that saves, so an outage in it is waited out as ever, also when
    the process is told to exit while the window is open."""

    async def scenario() -> None:
        run = _Run(tmp_path, run_stop_message=STOP_LINE, run_consolidation_reserve=20.0)
        await run.say()
        assert (await run.post("/run/stop", {})).json()["stopping"] is True
        run.told = told
        run.model.cut.set()
        await run.finish()
        assert run.model.asked[:2] == ["turn", "turn"]
        assert run.ends() == []  # it completed

    asyncio.run(scenario())


def test_a_run_stop_with_no_ending_configured_lets_the_turn_retry(tmp_path: Path) -> None:
    """There the turn in flight finishes (ADR-0047), and a retry is part of that."""

    async def scenario() -> None:
        run = _Run(tmp_path)
        await run.say()
        await run.post("/run/stop", {})
        run.model.cut.set()
        await run.finish()
        assert run.model.asked == ["turn", "turn"]
        assert run.ends() == []

    asyncio.run(scenario())


def test_once_the_ending_window_has_closed_no_call_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before the watcher's next tick too, which is put out of reach here."""
    monkeypatch.setattr(app_module, "_DEADLINE_WATCH_SECONDS", 60.0)

    async def scenario() -> None:
        run = _Run(tmp_path, run_stop_message=STOP_LINE, run_consolidation_reserve=0.3)
        await run.say()
        await run.post("/run/stop", {})
        await asyncio.sleep(0.4)
        run.model.cut.set()
        await run.finish()
        assert run.model.asked == ["turn"]
        assert run.ends() == ["interrupted"]

    asyncio.run(scenario())


# ── the calls of a sub-agent ─────────────────────────────────────────────────


class _Delegating(_Model):
    """Each level hands its work to a sub-agent one level down; the calls of the last one fail."""

    def __init__(self, cuts: int, depth: int) -> None:
        super().__init__(cuts, backoff=0.05)
        self.depth = depth
        self.levels: list[int] = []

    async def acomplete(self, messages: list[Any], **kwargs: Any) -> LLMResult:
        text = "\n".join(m.text for m in messages)
        level = max((int(n) for n in re.findall(r"level (\d)", text)), default=0)
        self.levels.append(level)
        if level == self.depth and self.levels.count(level) <= self.cuts:
            await self.cut.wait()
            raise ProviderUnavailable("connection lost", retry_after=self.backoff)
        # A digest follows the first turn in the same chat, so only what came after it counts.
        asked = max((i for i, m in enumerate(messages) if DIGEST in m.text), default=0)
        answered = any(isinstance(b, ToolResultBlock) for m in messages[asked:] for b in m.blocks)
        if level == self.depth or answered:
            return LLMResult(text="all done")
        work = {"tasks": [{"prompt": f"level {level + 1}"}]}
        call = ToolCall(id=f"c{len(self.levels)}", name="task", arguments=work)
        return LLMResult(text="", tool_calls=[call])


class _DelegatingRun(_Run):
    """A served run whose turn delegates. The product nests one level; a second one is wired here,
    each level with a spawner of its own."""

    def __init__(
        self, root: Path, monkeypatch: pytest.MonkeyPatch, *, cuts: int = 1, depth: int = 1, **over
    ) -> None:
        super().__init__(root, **over)
        self.model = self.delegating = _Delegating(cuts, depth)
        self.registry = ToolRegistry()
        self.registry.register(TaskTool())

        def child_loop(*args: Any, **kwargs: Any) -> AgentLoop:
            return AgentLoop(*args, spawner=self._spawner(), **kwargs)

        monkeypatch.setattr(subagent_module, "AgentLoop", child_loop)

    def _spawner(self) -> SubAgentManager:
        runner = SubAgentRunner(
            provider=self.model,
            registry=self.registry,
            settings=load_settings(workspace_root=self.root),
            budget=IterationBudget(100),
        )
        return SubAgentManager(runner, [GENERAL_PURPOSE], default=GENERAL_PURPOSE.name)

    def _agent(self, session: Session) -> _LoopAgent:
        self.sessions.append(session)
        settings = load_settings(workspace_root=self.root)
        spawner = self._spawner()
        return _LoopAgent(
            session,
            AgentLoop(self.model, self.registry, session, settings=settings, spawner=spawner),
        )

    async def begin(self) -> None:
        """Start the run with a say, until the call of the last sub-agent is in flight."""
        assert write_say(say_path(self.root), "hello")
        await self.app.state.start_consumer()
        await _until(lambda: self.delegating.depth in self.delegating.levels)


@pytest.mark.parametrize("depth", [1, 2])
def test_a_cut_call_of_a_sub_agent_is_not_made_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int
) -> None:
    """Its calls are the turn's: the turn ends interrupted, and not with a sub-agent's failure."""

    async def scenario() -> None:
        run = _DelegatingRun(tmp_path, monkeypatch, depth=depth)
        await run.begin()
        run.told = True
        run.model.cut.set()
        await _until(lambda: run.ends() == ["interrupted"], timeout=3.0)
        await run.app.state.stop_consumer()
        assert run.delegating.levels == list(range(depth + 1))
        assert run.ended == ["stopped"]

    asyncio.run(scenario())


def test_a_cut_call_of_a_chat_turns_sub_agent_is_not_made_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The buffered twin, which only the shutdown reaches."""

    async def scenario() -> None:
        run = _DelegatingRun(tmp_path, monkeypatch)
        await run.app.state.start_consumer()
        chat = asyncio.create_task(run.post("/chat", {"message": "hello"}))
        await _until(lambda: 1 in run.delegating.levels)
        await run.app.state.stop_consumer()
        run.model.cut.set()
        response = await asyncio.wait_for(chat, 3.0)
        assert response.json()["stop_reason"] == "interrupted"
        assert run.delegating.levels == [0, 1]

    asyncio.run(scenario())


@pytest.mark.parametrize("depth", [1, 2])
def test_in_the_ending_window_a_sub_agent_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int
) -> None:
    async def scenario() -> None:
        run = _DelegatingRun(
            tmp_path,
            monkeypatch,
            depth=depth,
            run_stop_message=STOP_LINE,
            run_consolidation_reserve=20.0,
        )
        await run.begin()
        await run.post("/run/stop", {})
        run.told = True
        run.model.cut.set()
        await run.finish()
        assert run.delegating.levels[: depth + 2] == [*range(depth + 1), depth]
        assert run.ends() == []  # it completed

    asyncio.run(scenario())


def test_a_sub_agent_of_the_digest_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        run = _DelegatingRun(
            tmp_path,
            monkeypatch,
            cuts=2,
            run_consolidation_message=DIGEST,
            run_consolidation_reserve=10.0,
        )
        await run.begin()
        run.told = True
        run.model.cut.set()
        await _until(lambda: run.ends() == ["interrupted"], timeout=3.0)
        await run.app.state.stop_consumer()
        assert run.delegating.levels == [0, 1, 0, 1, 1, 0]
        assert run.ended == ["stopped"]

    asyncio.run(scenario())


# ── the host cuts the run ────────────────────────────────────────────────────


async def _ended_with(run: _Run, reason: str, timeout: float = 5.0) -> None:
    """Until the health payload carries the run's ending, which comes after any digest."""
    transport = httpx.ASGITransport(app=run.app)
    deadline = time.monotonic() + timeout
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        while (await client.get("/sidecar/health")).json()["last_run_stop_reason"] != reason:
            assert time.monotonic() < deadline, "the run never ended"
            await asyncio.sleep(0.02)


def test_a_cut_ends_a_turn_in_an_open_ending_window(tmp_path: Path) -> None:
    """A signal changes nothing there: that turn is the one that saves (ADR-0499). A cut does."""

    async def scenario() -> None:
        run = _Run(
            tmp_path,
            run_stop_message=STOP_LINE,
            run_consolidation_message=DIGEST,
            run_consolidation_reserve=20.0,
        )
        await run.say()
        await run.post("/run/stop", {})
        assert say_path(tmp_path).exists()  # our line waits for the turn
        assert (await run.post("/run/cut", {})).json() == {"cut": True}
        run.model.cut.set()
        await _until(lambda: run.ends() == ["interrupted"], timeout=3.0)
        assert not say_path(tmp_path).exists(), "the ending line stayed for the next run"
        await _ended_with(run, "stopped")  # at once, not when the window closes
        assert run.model.asked == ["turn"]
        assert len(run.sessions) == 1, "a digest turn was begun"
        assert run.ended == [], "the process was told to leave"
        await run.app.state.stop_consumer()

    asyncio.run(scenario())


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_a_cut_stops_a_chat_turn_whose_call_hangs(tmp_path: Path, path: str) -> None:
    async def scenario() -> None:
        run = _Run(tmp_path)
        await run.app.state.start_consumer()
        chat = asyncio.create_task(run.post(path, {"message": "hello"}))
        await _until(lambda: run.model.asked == ["turn"])
        await run.post("/run/cut", {})
        response = await asyncio.wait_for(chat, 5.0)
        assert "interrupted" in response.text
        assert run.model.asked == ["turn"]
        await run.app.state.stop_consumer()

    asyncio.run(scenario())


def test_behind_a_cut_nothing_is_accepted_or_queued(tmp_path: Path) -> None:
    async def scenario() -> None:
        run = _Run(tmp_path, cuts=0, run_stop_message=STOP_LINE, run_consolidation_reserve=20.0)
        await run.app.state.start_consumer()
        await run.post("/run/cut", {})
        await run.post("/run/stop", {})
        assert not say_path(tmp_path).exists()
        assert write_say(say_path(tmp_path), "one more thing")
        await _ended_with(run, "stopped")
        for path, body in [
            ("/chat", {"message": "hello"}),
            ("/chat/stream", {"message": "hello"}),
            ("/complete", {"prompt": "hello"}),
        ]:
            assert (await run.post(path, body)).status_code == 503, path
        assert run.model.asked == []
        assert say_path(tmp_path).exists()  # the message stays for the next run
        await run.app.state.stop_consumer()

    asyncio.run(scenario())


def _answer(text: str) -> SimpleNamespace:
    """A buffered completion as ``litellm.acompletion`` returns one."""
    message = SimpleNamespace(content=text, reasoning_content=None, tool_calls=None)
    return SimpleNamespace(
        model="route-a",
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4),
        _hidden_params={"response_cost": 0.0},
    )


def _provider() -> LiteLLMProvider:
    return LiteLLMProvider(
        model="openai/route-a",
        api_base="https://gateway.invalid/v1",
        api_key="sk-test",
        context_window=131_072,
    )


def test_a_cut_stops_a_completions_repair_and_every_providers_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A side call has its own path to a provider; the gate it asks is cut with the run."""
    monkeypatch.setattr(lp, "_MIN_REQUEST_INTERVAL_S", 0.0)
    calls: list[str] = []
    release = asyncio.Event()

    async def wire(**_kwargs: Any) -> SimpleNamespace:
        calls.append("call")
        await release.wait()
        return _answer("no json here")

    monkeypatch.setattr(lp.litellm, "acompletion", wire)
    app = create_app(
        settings=Settings(
            default_model="scripted/test", context_window=8192, workspace_root=tmp_path
        ),
        store=SessionStore(base_dir=tmp_path / "sessions"),
        provider_factory=lambda _model: _provider(),
        agent_factory=lambda session, model, prompter: None,
    )
    schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}
    body = {"prompt": "hello", "schema": schema}

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            release.set()
            control = await client.post("/complete", json=body)
            assert control.json()["detail"]["error"] == "schema_validation_failed", control.text
            assert len(calls) == 2, "the control: an answer that misses the schema is repaired"
            release.clear()
            asked = asyncio.create_task(client.post("/complete", json=body))
            await _until(lambda: len(calls) == 3)
            await client.post("/run/cut")
            release.set()
            answer = await asyncio.wait_for(asked, 5.0)
            assert answer.status_code == 502, answer.text
            assert "deleting this machine" in answer.json()["detail"]["detail"]
            with pytest.raises(HostCut):
                await _provider().acomplete([Message.user("judge this")])
            assert len(calls) == 3, "a call went out behind the cut"

    asyncio.run(scenario())


@pytest.mark.parametrize("ending", ["stopped", "duration_cap"])
def test_a_restart_on_the_same_boot_starts_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """The run ends as it ended before the restart: a cap that ran out first keeps its name."""
    monkeypatch.setattr("zakcode.server.app._boot_id", lambda: "boot-A")

    async def scenario() -> None:
        first = _Run(tmp_path, cuts=0)
        await first.app.state.start_consumer()
        await first.post("/run/cut", {})
        await first.app.state.stop_consumer()
        reset_gate_for_tests(None)  # a new process starts with an uncut gate
        if ending == "duration_cap":
            marker = tmp_path / ".run-stop-reason"
            session = marker.read_text(encoding="utf-8").splitlines()[0]
            marker.write_text(f"{session}\n{ending}\nboot-A", encoding="utf-8")

        restarted = _Run(tmp_path, cuts=0)
        assert write_say(say_path(tmp_path), "hello")
        await restarted.app.state.start_consumer()
        assert (await restarted.post("/chat", {"message": "hello"})).status_code == 503
        with pytest.raises(HostCut):
            get_gate().admit()
        await _ended_with(restarted, ending)
        assert (await restarted.post("/run/stop", {})).json()["ended"] is True
        await restarted.app.state.stop_consumer()
        assert restarted.model.asked == []
        reset_gate_for_tests(None)

        monkeypatch.setattr("zakcode.server.app._boot_id", lambda: "boot-B")
        rebooted = _Run(tmp_path, cuts=0)
        await rebooted.app.state.start_consumer()
        await _until(lambda: rebooted.model.asked == ["turn"])  # the waiting message is taken
        assert not (tmp_path / ".run-cut").exists()
        await rebooted.app.state.stop_consumer()

    asyncio.run(scenario())


def test_a_cut_marker_that_cannot_be_read_starts_the_run_cut(tmp_path: Path) -> None:
    async def scenario() -> None:
        (tmp_path / ".run-cut").mkdir()  # there, and reading it fails
        run = _Run(tmp_path, cuts=0)
        await run.app.state.start_consumer()
        assert (await run.post("/chat", {"message": "hello"})).status_code == 503
        with pytest.raises(HostCut):
            get_gate().admit()
        assert (tmp_path / ".run-cut").is_dir()  # kept
        await run.app.state.stop_consumer()

    asyncio.run(scenario())


@pytest.mark.parametrize("cut_lands", [False, True], ids=["no-cut", "cut"])
def test_a_dropped_connection_is_not_sent_again_after_a_cut(
    monkeypatch: pytest.MonkeyPatch, cut_lands: bool
) -> None:
    """litellm posts a request again when the other end drops it; behind a cut it must not."""
    sends: list[str] = []

    async def dropped(self: httpx.AsyncClient, request: httpx.Request, **kwargs: Any) -> None:
        sends.append(str(request.url))
        if cut_lands:
            get_gate().cut()
        raise httpx.ConnectError("the other end closed")

    monkeypatch.setattr(httpx.AsyncClient, "send", dropped)

    async def scenario() -> None:
        handler = lp.AsyncHTTPHandler()
        try:
            await handler.post("http://127.0.0.1:9/v1/messages", json={"model": "m"})
        finally:
            await handler.close()

    with pytest.raises(HostCut if cut_lands else httpx.ConnectError):
        asyncio.run(scenario())
    assert len(sends) == (1 if cut_lands else 2)  # the control: uncut, it is sent twice


def test_the_re_send_of_a_later_litellm_release_is_gated_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Releases name the method that sends again differently, and one with neither still loads."""
    sent: list[str] = []

    async def single_connection_request(self: Any, url: str) -> None:
        sent.append(url)

    handler = lp.AsyncHTTPHandler
    monkeypatch.delattr(handler, "single_connection_post_request", raising=False)
    monkeypatch.delattr(handler, "single_connection_request", raising=False)
    lp._gate_resends_after_a_cut()  # neither name: nothing to wrap, and no error

    monkeypatch.setattr(handler, "single_connection_request", single_connection_request, False)
    lp._gate_resends_after_a_cut()
    asyncio.run(handler.single_connection_request(None, "uncut"))
    get_gate().cut()
    with pytest.raises(HostCut):
        asyncio.run(handler.single_connection_request(None, "cut"))

    assert sent == ["uncut"]
