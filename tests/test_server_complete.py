"""Tests for POST /complete — the raw schema-valid completion endpoint (no tools, no loop).

Hermetic: an injected ``provider_factory`` returns a scripted provider, so nothing touches a
network or a model. ``agent_factory`` is stubbed since /complete never builds an agent. Only the
tests of a call counted for a session (ADR-0481) run turns beside it, on the real loop. The tests
of what goes over the wire keep the server's own factories and answer litellm's client instead.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import zakcode.providers.litellm_provider as lp  # noqa: E402
from zakcode.agent.budget import IterationBudget  # noqa: E402
from zakcode.agent.loop import AgentLoop  # noqa: E402
from zakcode.config import Settings  # noqa: E402
from zakcode.events import AgentEvent  # noqa: E402
from zakcode.providers.base import (  # noqa: E402
    Capabilities,
    ContentFiltered,
    LLMResult,
    Provider,
    RequestFailed,
    ToolCall,
)
from zakcode.server.app import create_app  # noqa: E402
from zakcode.session.say_inbox import busy_path, say_path, write_say  # noqa: E402
from zakcode.session.store import Session, SessionStore  # noqa: E402
from zakcode.tools.base import (  # noqa: E402
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    ToolSpec,
)
from zakcode.usage import Usage  # noqa: E402

_STR_SCHEMA = {
    "type": "object",
    "required": ["a"],
    "additionalProperties": False,
    "properties": {"a": {"type": "string"}},
}

_LODESTAR_SCHEMA = {
    "type": "object",
    "required": ["context", "approach", "outcome", "lesson", "tags"],
    "additionalProperties": False,
    "properties": {
        "context": {"type": "string"},
        "approach": {"type": "array", "items": {"type": "string"}},
        "outcome": {"type": "string"},
        "lesson": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
}


class _ScriptedProvider(Provider):
    """Returns canned texts in order (repeats the last); raises ``error`` if given."""

    def __init__(self, texts: list[str] | None = None, *, error: Exception | None = None) -> None:
        self._texts = list(texts or [""])
        self._last = self._texts[0]
        self._error = error
        self.calls: list[dict[str, Any]] = []

    async def acomplete(self, messages, *, system=None, tools=None, response_format=None, **kw):
        if self._error is not None:
            raise self._error
        self.calls.append(
            {"system": system, "response_format": response_format, "n": len(messages)}
        )
        if self._texts:
            self._last = self._texts.pop(0)
        return LLMResult(text=self._last, usage=Usage(total_tokens=1, cost_usd=0.0))

    def count_tokens(self, messages, *, system=None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)


def _client(
    tmp_path: Path, provider: Provider, models: list[str | None] | None = None
) -> TestClient:
    def provider_factory(model: str | None) -> Provider:
        if models is not None:
            models.append(model)
        return provider

    settings = Settings(default_model="scripted/test", context_window=8192, workspace_root=tmp_path)
    store = SessionStore(base_dir=tmp_path / "sessions")
    app = create_app(
        settings=settings,
        store=store,
        provider_factory=provider_factory,
        agent_factory=lambda s, m, p: None,  # /complete never builds an agent
    )
    # raise_server_exceptions=False so a regression that 500s shows as status 500 (the
    # "/complete never 500" invariant is asserted directly), not re-raised as an exception.
    return TestClient(app, raise_server_exceptions=False)


def test_complete_no_schema_returns_raw_text(tmp_path: Path) -> None:
    client = _client(tmp_path, _ScriptedProvider(["just the answer"]))
    r = client.post("/complete", json={"prompt": "hi"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data"] is None
    assert body["text"] == "just the answer"
    assert body["repaired"] is False


def test_complete_schema_valid_passthrough(tmp_path: Path) -> None:
    pytest.importorskip("jsonschema")
    provider = _ScriptedProvider(['{"a": "x"}'])
    client = _client(tmp_path, provider)
    r = client.post("/complete", json={"prompt": "hi", "schema": _STR_SCHEMA})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data"] == {"a": "x"}
    assert body["repaired"] is False
    assert provider.calls[0]["response_format"] is not None  # schema requested upstream


def test_complete_invalid_then_repaired(tmp_path: Path) -> None:
    pytest.importorskip("jsonschema")
    client = _client(tmp_path, _ScriptedProvider(['{"a": 1}', '{"a": "x"}']))
    r = client.post("/complete", json={"prompt": "hi", "schema": _STR_SCHEMA})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data"] == {"a": "x"} and body["repaired"] is True


def test_complete_unrecoverable_returns_502(tmp_path: Path) -> None:
    pytest.importorskip("jsonschema")
    client = _client(tmp_path, _ScriptedProvider(['{"a": 1}']))  # always invalid
    r = client.post("/complete", json={"prompt": "hi", "schema": _STR_SCHEMA})
    assert r.status_code == 502
    detail = r.json()["detail"]
    assert detail["error"] == "schema_validation_failed"
    assert detail["raw_text"] == '{"a": 1}'


def test_complete_lodestar_schema_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("jsonschema")
    valid = '{"context":"c","approach":["a1","a2"],"outcome":"o","lesson":"l","tags":["t"]}'
    client = _client(tmp_path, _ScriptedProvider([valid]))
    r = client.post(
        "/complete",
        json={"messages": [{"role": "user", "content": "a trace"}], "schema": _LODESTAR_SCHEMA},
    )
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["lesson"] == "l" and data["approach"] == ["a1", "a2"]


def test_complete_prompt_and_messages_forms_equivalent(tmp_path: Path) -> None:
    r1 = _client(tmp_path, _ScriptedProvider(["ok"])).post("/complete", json={"prompt": "hi"})
    r2 = _client(tmp_path, _ScriptedProvider(["ok"])).post(
        "/complete", json={"messages": [{"role": "user", "content": "hi"}]}
    )
    assert r1.json()["text"] == "ok" and r2.json()["text"] == "ok"


def test_complete_both_prompt_and_messages_400(tmp_path: Path) -> None:
    client = _client(tmp_path, _ScriptedProvider(["x"]))
    r = client.post(
        "/complete",
        json={"prompt": "hi", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 400


def test_complete_neither_prompt_nor_messages_400(tmp_path: Path) -> None:
    client = _client(tmp_path, _ScriptedProvider(["x"]))
    r = client.post("/complete", json={})
    assert r.status_code == 400


def test_complete_model_override_reaches_factory(tmp_path: Path) -> None:
    models: list[str | None] = []
    client = _client(tmp_path, _ScriptedProvider(["ok"]), models=models)
    client.post("/complete", json={"prompt": "hi", "model": "override/x"})
    assert models == ["override/x"]


def test_complete_provider_error_returns_502(tmp_path: Path) -> None:
    client = _client(tmp_path, _ScriptedProvider(error=RequestFailed("upstream boom")))
    r = client.post("/complete", json={"prompt": "hi"})
    assert r.status_code == 502
    assert r.json()["detail"]["error"] == "provider_error"


def test_complete_creates_no_session(tmp_path: Path) -> None:
    client = _client(tmp_path, _ScriptedProvider(["ok"]))
    client.post("/complete", json={"prompt": "hi"})
    assert client.get("/sessions").json() == []


def test_complete_malformed_schema_returns_400(tmp_path: Path) -> None:
    # A meta-invalid client schema is a 400 (caller error), NOT an unhandled 500. (review2 #1)
    pytest.importorskip("jsonschema")
    client = _client(tmp_path, _ScriptedProvider(['{"a": "x"}']))
    r = client.post("/complete", json={"prompt": "hi", "schema": {"type": "striing"}})
    assert r.status_code == 400
    assert r.json()["detail"]["error"] == "invalid_schema"


def test_complete_unresolvable_ref_schema_never_500(tmp_path: Path) -> None:
    # An unresolvable $ref slips past meta-validation but must still never 500 (clean 5xx).
    pytest.importorskip("jsonschema")
    client = _client(tmp_path, _ScriptedProvider(['{"a": "x"}']))
    r = client.post("/complete", json={"prompt": "hi", "schema": {"$ref": "#/definitions/Missing"}})
    assert r.status_code != 500


# ── a call counted for a session (ADR-0481) ──────────────────────────────────────────────

_BIG, _SMALL = "scripted/big", "scripted/small"


def _answer(text: str, tokens: int, cost: float = 0.0, **more: Any) -> LLMResult:
    return LLMResult(text=text, usage=Usage(total_tokens=tokens, cost_usd=cost), **more)


class _Answers(Provider):
    """Gives its answers in order, an error by raising it; ``before`` runs in front of each."""

    def __init__(self, model: str, *answers: LLMResult | Exception) -> None:
        self._model = model
        self._answers = list(answers)
        self.before: Callable[[], Awaitable[Any]] | None = None
        self.asked = 0

    async def acomplete(self, messages, **kw):
        self.asked += 1
        if self.before is not None:
            await self.before()
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def count_tokens(self, messages, *, system=None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)

    def model_id(self) -> str:
        return self._model


class _Shell(Tool):
    """Stands in for a shell call: it lasts as long as the program in it."""

    spec = ToolSpec(name="shell", description="Runs a program.")

    def __init__(self, program: Callable[[], Awaitable[Any]]) -> None:
        self._program = program

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        await self._program()
        return ToolResult.ok(output="the program ended")


class _Turn:
    """The real loop behind the server's agent seam."""

    def __init__(self, session: Session, loop: AgentLoop) -> None:
        self.session = session
        self.loop = loop

    async def astream_turn(self, user_text: str, **kw: Any) -> AsyncIterator[AgentEvent]:
        async for event in self.loop.astream_turn(user_text, **kw):
            yield event

    async def arun_turn(self, user_text: str, **kw: Any) -> Any:
        return await self.loop.arun_turn(user_text, **kw)


class _Served:
    """A workspace with one saved chat and its server. ``small`` answers POST /complete. A turn
    calls the shell, which runs ``program``, and then says "done"."""

    def __init__(self, root: Path, small: _Answers, *, first_cost: float = 0.0) -> None:
        self.root, self.small = root, small
        self.program: Callable[[], Awaitable[Any]] | None = None
        self.budget: IterationBudget | None = None
        self.first_cost = first_cost
        self.settings = Settings(default_model=_BIG, context_window=8192, workspace_root=root)
        self.store = SessionStore(base_dir=root / "sessions")
        session = Session(cwd=str(root), model=_BIG)
        self.sid = session.id
        self.file = self.store.save(session)
        (root / ".current-session").write_text(self.sid, encoding="utf-8")
        self.app = create_app(
            settings=self.settings,
            store=self.store,
            provider_factory=lambda model: small,
            agent_factory=lambda session, model, prompter: self._agent(session),
        )
        transport = httpx.ASGITransport(app=self.app)
        self.client = httpx.AsyncClient(transport=transport, base_url="http://test")

    def _agent(self, session: Session) -> _Turn:
        assert self.program is not None
        registry = ToolRegistry()
        registry.register(_Shell(self.program))
        call = ToolCall(id="c1", name="shell", arguments={})
        big = _Answers(
            _BIG, _answer("", 100, self.first_cost, tool_calls=[call]), _answer("done", 50)
        )
        loop = AgentLoop(
            big, registry, session, settings=self.settings, budget=self.budget, store=self.store
        )
        return _Turn(session, loop)

    async def turn(self, door: str = "buffered") -> httpx.Response | None:
        """One turn on the chat, through one of the three doors a served turn comes by."""
        if door == "say":
            assert write_say(say_path(self.root), "go")
            assert await self.app.state.consume_one_say() is True
            return None
        path = "/chat" if door == "buffered" else "/chat/stream"
        r = await self.client.post(path, json={"message": "go", "session_id": self.sid})
        assert r.status_code == 200, r.text
        return r

    async def ask(self, **body: Any) -> httpx.Response:
        body = {"prompt": "yes or no?", "session_id": self.sid} | body
        return await self.client.post("/complete", json=body)

    def stored(self) -> list[tuple[str, str, int]]:
        """What the store holds, read as a new process reads it."""
        usages = SessionStore(base_dir=self.root / "sessions").load(self.sid).usages
        return [(u.side_call, u.model, u.total_tokens) for u in usages]


@pytest.mark.parametrize("door", ["say", "stream", "buffered"])
async def test_a_call_asked_from_a_running_turns_shell_stays_in_its_session(
    tmp_path: Path, door: str
) -> None:
    served = _Served(tmp_path, _Answers(_SMALL, _answer("yes", 3), _answer("no", 4)))
    shown: list[int] = []

    async def asks_twice() -> None:
        for _ in range(2):
            assert (await served.ask()).status_code == 200
            info = (await served.client.get(f"/sessions/{served.sid}")).json()
            shown.append(info["usage"]["total_tokens"])

    served.program = asks_twice
    await served.turn(door)

    assert shown == [103, 107], "each call shows at once, on top of the turn's own first call"
    assert served.stored() == [
        ("", _BIG, 100),
        ("complete", _SMALL, 3),
        ("complete", _SMALL, 4),
        ("", _BIG, 50),
    ]
    messages = served.store.load(served.sid).messages  # and the turn lost nothing to the calls
    assert [m.role for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[-1].text == "done"


async def test_a_turn_that_begins_while_the_model_answers_keeps_the_call(tmp_path: Path) -> None:
    served = _Served(tmp_path, _Answers(_SMALL, _answer("yes", 3)))
    in_shell, answered = asyncio.Event(), asyncio.Event()
    turns: list[asyncio.Task[Any]] = []

    async def waits() -> None:
        in_shell.set()
        await answered.wait()

    async def a_turn_begins() -> None:
        turns.append(asyncio.create_task(served.turn()))
        await in_shell.wait()

    served.program, served.small.before = waits, a_turn_begins
    assert (await served.ask()).status_code == 200
    answered.set()
    await turns[0]
    assert served.stored() == [("", _BIG, 100), ("complete", _SMALL, 3), ("", _BIG, 50)]


async def test_a_turn_that_ends_while_the_model_answers_loses_nothing(tmp_path: Path) -> None:
    served = _Served(tmp_path, _Answers(_SMALL, _answer("yes", 3)))
    asked, over = asyncio.Event(), asyncio.Event()
    asks: list[asyncio.Task[httpx.Response]] = []

    async def asks_and_goes() -> None:
        asks.append(asyncio.create_task(served.ask()))
        await asked.wait()

    async def the_turn_ends() -> None:
        asked.set()
        await over.wait()

    served.program, served.small.before = asks_and_goes, the_turn_ends
    await served.turn()
    over.set()
    assert (await asks[0]).status_code == 200
    assert served.stored() == [("", _BIG, 100), ("", _BIG, 50), ("complete", _SMALL, 3)]


async def test_an_idle_sessions_call_outlives_a_restart_and_leaves_its_place_in_the_list(
    tmp_path: Path,
) -> None:
    served = _Served(tmp_path, _Answers(_SMALL, _answer("yes", 3, 0.25)))
    os.utime(served.file, (1_700_000_000, 1_700_000_000))
    assert (await served.ask()).status_code == 200
    assert served.file.stat().st_mtime == 1_700_000_000  # the chat list is ordered by it

    store = SessionStore(base_dir=tmp_path / "sessions")
    restarted = TestClient(create_app(settings=served.settings, store=store))
    info = restarted.get(f"/sessions/{served.sid}").json()
    assert info["usage_by_model"][_SMALL]["cost_usd"] == info["usage"]["cost_usd"] == 0.25
    assert info["calls_by_model"] == {_SMALL: 1}


async def test_an_unknown_session_is_a_404_before_the_model_is_asked(tmp_path: Path) -> None:
    served = _Served(tmp_path, _Answers(_SMALL, _answer("yes", 3)))
    assert (await served.ask(session_id="nobody")).status_code == 404
    assert served.small.asked == 0


async def test_a_session_whose_turn_runs_in_another_process_is_a_409_before_the_model_is_asked(
    tmp_path: Path,
) -> None:
    # That turn saves the session as it holds it, so what is counted in the file would be lost.
    served = _Served(tmp_path, _Answers(_SMALL, _answer("yes", 3)))
    marker = {"pid": os.getpid() + 1, "session": served.sid}
    busy_path(tmp_path).write_text(json.dumps(marker), encoding="utf-8")
    assert (await served.ask()).status_code == 409
    assert served.small.asked == 0

    marker["session"] = "another"  # the control: a turn on another chat is in nobody's way
    busy_path(tmp_path).write_text(json.dumps(marker), encoding="utf-8")
    assert (await served.ask()).status_code == 200


async def test_without_a_session_id_no_session_is_touched(tmp_path: Path) -> None:
    served = _Served(tmp_path, _Answers(_SMALL, _answer("yes", 3)))
    before = served.file.read_bytes()
    assert (await served.ask(session_id=None)).status_code == 200
    assert served.file.read_bytes() == before
    assert [p.name for p in served.file.parent.glob("*.json")] == [served.file.name]


@pytest.mark.parametrize(
    ("answers", "counted"),
    [
        ([_answer('{"a": 1}', 3), _answer('{"a": 2}', 4)], [3, 4]),
        ([_answer('{"a": 1}', 3), RequestFailed("boom")], [3]),
        ([ContentFiltered("withheld", usage=Usage(total_tokens=5))], [5]),
        ([RequestFailed("boom")], []),
    ],
    ids=["invalid-twice", "the-repair-fails", "withheld-by-a-filter", "no-answer"],
)
async def test_a_completion_that_fails_is_counted_by_what_its_calls_cost(
    tmp_path: Path, answers: list[LLMResult | Exception], counted: list[int]
) -> None:
    pytest.importorskip("jsonschema")
    served = _Served(tmp_path, _Answers(_SMALL, *answers))
    assert (await served.ask(schema=_STR_SCHEMA)).status_code == 502
    assert served.stored() == [("complete", _SMALL, tokens) for tokens in counted]


async def test_a_session_deleted_while_the_model_answers_stays_deleted_and_the_answer_goes_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    served = _Served(tmp_path, _Answers(_SMALL, _answer("yes", 3)))

    async def delete() -> None:
        assert (await served.client.delete(f"/sessions/{served.sid}")).status_code == 204

    served.small.before = delete
    r = await served.ask()
    assert r.status_code == 200 and r.json()["text"] == "yes"
    assert not served.store.exists(served.sid)
    assert f"a call for session {served.sid} is not counted" in caplog.text


@pytest.mark.parametrize(
    ("first_cost", "asked_cost", "ended"),
    [(0.0, 5.0, "completed"), (5.0, 0.0, "budget_exhausted")],
    ids=["asked-by-the-shell", "the-turns-own-call"],
)
async def test_a_turns_own_cost_limit_does_not_see_the_calls(
    tmp_path: Path, first_cost: float, asked_cost: float, ended: str
) -> None:
    """What is true today, with its control: ``max_cost_usd`` bounds the calls of the turn's own
    loop. The limit that sees every call of the process is the spend gate's."""
    small = _Answers(_SMALL, _answer("yes", 3, asked_cost))
    served = _Served(tmp_path, small, first_cost=first_cost)
    served.budget = IterationBudget(0, max_cost_usd=1.0)
    served.program = served.ask
    r = await served.turn()
    assert r is not None and r.json()["stop_reason"] == ended


# ── what a raw completion puts on the wire ───────────────────────────────────────────────


class _Wire:
    """Every request litellm's own client sends, answered here: the refusals first, then the
    texts, then "yes"."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.refusals: list[str] = []
        self.texts: list[str] = []

    async def send(self, request: httpx.Request, **_: Any) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        if self.refusals:
            error = {"message": self.refusals.pop(0), "type": "invalid_request_error"}
            return httpx.Response(400, json={"error": error}, request=request)
        text = self.texts.pop(0) if self.texts else "yes"
        answer: dict[str, Any] = {"id": "1", "model": "m"}
        if request.url.host == "api.anthropic.com":
            answer |= {"type": "message", "role": "assistant", "stop_reason": "end_turn"}
            answer |= {"content": [{"type": "text", "text": text}]}
            answer |= {"usage": {"input_tokens": 5, "output_tokens": 1}}
        else:
            message = {"role": "assistant", "content": text}
            answer |= {"object": "chat.completion", "created": 1}
            answer |= {"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
            answer |= {"usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}}
        return httpx.Response(200, json=answer, request=request)


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> _Wire:
    seen = _Wire()
    monkeypatch.setattr(httpx.AsyncClient, "send", seen.send)
    monkeypatch.setattr(lp, "_MIN_REQUEST_INTERVAL_S", 0.0)
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "offline")  # litellm builds no request without a key
    return seen


def _raw(tmp_path: Path, model: str, **settings: Any) -> TestClient:
    """A server with its own provider for POST /complete, and its own agent for a turn."""
    resolved = Settings(default_model=model, workspace_root=tmp_path, _env_file=None, **settings)
    store = SessionStore(base_dir=tmp_path / "sessions")
    return TestClient(create_app(settings=resolved, store=store))


def _depth(body: dict[str, Any]) -> str | None:
    """How deep a request asks the model to think, where each of the two APIs takes it."""
    return body.get("reasoning_effort") or body.get("output_config", {}).get("effort")


def _cached(body: dict[str, Any]) -> list[str]:
    """Who said the blocks of a request to Anthropic that are marked for the prompt cache."""
    blocks = [("system", block) for block in body["system"]]
    for message in body["messages"]:
        blocks += [(message["role"], block) for block in message["content"]]
    return [who for who, block in blocks if "cache_control" in block]


#: The line that ends the stable part is written out here because callers write it out too.
_SYSTEM = "The rules.\n--- DYNAMIC_BOUNDARY ---\nThe hour: nine."


@pytest.mark.parametrize("line", [True, False], ids=["with-the-line", "without"])
def test_a_system_is_cached_up_to_the_line_that_ends_its_stable_part(
    tmp_path: Path, wire: _Wire, line: bool
) -> None:
    """The caller says what never changes in its ``system``, with the line the conversation's own
    prompt is split at."""
    system = _SYSTEM if line else "The rules.\nThe hour: nine."
    client = _raw(tmp_path, "anthropic/claude-sonnet-4-6")
    r = client.post("/complete", json={"prompt": "yes or no?", "system": system})
    assert r.status_code == 200, r.text
    blocks = wire.bodies[0]["system"]
    marks = [{"type": "ephemeral"}, None] if line else [None]
    assert [block.get("cache_control") for block in blocks] == marks
    assert blocks[0]["text"].startswith("The rules.") and "nine" in blocks[-1]["text"]


def test_an_exchange_is_cached_in_a_session_and_not_in_a_raw_completion(
    tmp_path: Path, wire: _Wire
) -> None:
    """A session's next turn reads what this one marks. A raw completion has no next one, so the
    mark would only make it dearer (ADR-0483)."""
    client = _raw(tmp_path, "anthropic/claude-sonnet-4-6")
    said = [("user", "yes or no?"), ("assistant", "yes"), ("user", "why?")]
    messages = [{"role": who, "content": text} for who, text in said]
    r = client.post("/complete", json={"messages": messages, "system": _SYSTEM})
    assert r.status_code == 200, r.text
    assert _cached(wire.bodies[-1]) == ["system"]

    r = client.post("/chat", json={"message": "yes or no?"})
    r = client.post("/chat", json={"message": "why?", "session_id": r.json()["session_id"]})
    assert r.status_code == 200, r.text
    assert _cached(wire.bodies[-1]) == ["system", "user"], "the new question ends it (ADR-0487)"


@pytest.mark.parametrize(
    ("model", "setting", "sent"),
    [
        ("openai/gpt-6-luna", "high", ["low", "high"]),
        ("openai/gpt-6-luna", None, ["low", None]),
        ("anthropic/claude-sonnet-5-5", "high", ["low", "high"]),
        ("openai/gpt-4o-mini", "high", [None, None]),
    ],
    ids=["openai", "nothing-set", "anthropic", "a-model-that-takes-none"],
)
def test_a_completion_names_its_own_depth_and_the_next_one_has_the_settings_again(
    tmp_path: Path, wire: _Wire, model: str, setting: str | None, sent: list[str | None]
) -> None:
    client = _raw(tmp_path, "anthropic/claude-sonnet-4-6", reasoning_effort=setting)
    for named in ({"reasoning_effort": " Low "}, {}):
        r = client.post("/complete", json={"prompt": "yes or no?", "model": model} | named)
        assert r.status_code == 200, r.text
    assert [_depth(body) for body in wire.bodies] == sent
    assert {body["model"] for body in wire.bodies} == {model.split("/")[1]}


@pytest.mark.parametrize("level", ["hgih", "max"])
def test_an_unknown_depth_is_a_400_before_the_model_is_asked(
    tmp_path: Path, wire: _Wire, level: str
) -> None:
    body = {"prompt": "yes or no?", "reasoning_effort": level}
    r = _raw(tmp_path, "openai/gpt-6-luna").post("/complete", json=body)
    assert r.status_code == 400 and "none, minimal, low, medium, high, xhigh" in r.text
    assert wire.bodies == []


def test_a_provider_that_refuses_the_depth_by_name_is_asked_again_without_it(
    tmp_path: Path, wire: _Wire
) -> None:
    wire.refusals = ["Unrecognized request argument supplied: reasoning_effort"]
    body = {"prompt": "yes or no?", "reasoning_effort": "low"}
    r = _raw(tmp_path, "openai/gpt-6-luna").post("/complete", json=body)
    assert r.status_code == 200, r.text
    assert [_depth(body) for body in wire.bodies] == ["low", None]


def test_a_repair_thinks_as_deep_as_its_call_and_caches_no_more(
    tmp_path: Path, wire: _Wire
) -> None:
    pytest.importorskip("jsonschema")
    wire.texts = ['{"a": 1}', '{"a": "x"}']
    body = {"prompt": "?", "system": _SYSTEM, "schema": _STR_SCHEMA, "reasoning_effort": "low"}
    r = _raw(tmp_path, "anthropic/claude-sonnet-5-5").post("/complete", json=body)
    assert r.status_code == 200 and r.json()["repaired"] is True, r.text
    assert [_depth(body) for body in wire.bodies] == ["low", "low"]
    assert [_cached(body) for body in wire.bodies] == [["system"], ["system"]]
