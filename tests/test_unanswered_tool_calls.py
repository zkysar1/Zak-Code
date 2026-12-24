"""A request pairs every tool call with a result, whatever the stored history holds.

A strict API refuses a history in which an assistant message's tool calls are not each answered by
a tool message that follows it, or a tool message answers no such call, and refuses it again on
every later request, so one unpaired message ends a session. These tests pin what the provider
sends: each result is moved up to the call it answers and sent in the order of the calls, a call
with none gets one saying so, a result with no call is left out, and the stored history is left as
it was. Hermetic: ``litellm.acompletion`` is replaced, so there is no network and no credential.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import zakcode.providers.litellm_provider as lp
from tests.test_provider_stream import _chunk
from zakcode.agent.loop import AgentLoop
from zakcode.config import load_settings
from zakcode.events import AgentDone, AgentToolCall
from zakcode.messages import Message, TextBlock, ToolResultBlock, ToolUseBlock
from zakcode.providers.litellm_provider import LiteLLMProvider
from zakcode.session.store import Session
from zakcode.tools.base import Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec

MODEL = "openai/test-model"


@pytest.fixture(autouse=True)
def _no_request_pacing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The provider spaces request starts a second apart; that sleep is not under test."""
    monkeypatch.setattr(lp, "_MIN_REQUEST_INTERVAL_S", 0.0)


def _check_pairing(messages: list[dict[str, Any]]) -> None:
    """Refuse what an OpenAI-shaped API refuses: tool calls not answered right after them."""
    open_ids: list[str] = []
    for message in messages:
        if message["role"] == "tool":
            if message["tool_call_id"] not in open_ids:
                raise AssertionError(f"a result answers no open call: {message['tool_call_id']}")
            open_ids.remove(message["tool_call_id"])
            continue
        if open_ids:
            raise AssertionError(f"tool calls not followed by tool messages: {open_ids}")
        open_ids = [call["id"] for call in message.get("tool_calls") or []]
    if open_ids:
        raise AssertionError(f"tool calls not followed by tool messages: {open_ids}")


def _buffered(content: str | None, tool_calls: list[Any] | None = None) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=None)
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2, total_tokens=12),
        model=MODEL,
        _hidden_params={},
    )


class StrictGateway:
    """``litellm.acompletion`` that refuses a mis-paired history. ``requests`` keeps the
    messages of every call; ``first`` (a response, or the chunks of a stream) answers the first
    call, and every later call gets the text "ok"."""

    def __init__(self, first: Any = None) -> None:
        self.requests: list[list[dict[str, Any]]] = []
        self._first = first

    async def __call__(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs["messages"])
        _check_pairing(kwargs["messages"])
        first, self._first = self._first, None
        if not kwargs.get("stream"):
            return first or _buffered("ok")
        chunks = first or [_chunk(content="ok"), _chunk(finish_reason="stop")]

        async def _stream() -> AsyncIterator[Any]:
            for chunk in chunks:
                yield chunk

        return _stream()


def _provider() -> LiteLLMProvider:
    return LiteLLMProvider(
        model=MODEL, api_key="sk-test", api_base="https://gateway.invalid", context_window=128_000
    )


def _calls(*ids: str) -> Message:
    return Message(role="assistant", blocks=[ToolUseBlock(id=i, name="echo") for i in ids])


def _results(*ids: str, output: str = "real") -> Message:
    return Message.tool_results([ToolResultBlock(tool_use_id=i, output=output) for i in ids])


def _shape(messages: list[dict[str, Any]]) -> list[str]:
    """One entry per wire message: its role, plus the call ids it makes or answers."""
    shape = []
    for message in messages:
        ids = [call["id"] for call in message.get("tool_calls") or []]
        if message["role"] == "tool":
            ids = [message["tool_call_id"]]
        shape.append(" ".join([message["role"], *ids]))
    return shape


async def _send(
    monkeypatch: pytest.MonkeyPatch, history: list[Message], *, stream: bool = False
) -> list[dict[str, Any]]:
    """The messages of the one request ``history`` makes."""
    gateway = StrictGateway()
    monkeypatch.setattr(lp.litellm, "acompletion", gateway)
    if stream:
        async for _ in _provider().astream(history):
            pass
    else:
        await _provider().acomplete(history)
    [request] = gateway.requests
    return request


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
async def test_calls_with_no_result_are_answered_before_the_next_message(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    history = [Message.user("go"), _calls("a", "b"), Message.user("next")]

    request = await _send(monkeypatch, history, stream=stream)

    assert _shape(request) == ["user", "assistant a b", "tool a", "tool b", "user"]
    assert [m["content"] for m in request[2:4]] == [lp._NO_RESULT_RECORDED] * 2


async def test_a_partly_answered_batch_gets_only_the_missing_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = [Message.user("go"), _calls("a", "b"), _results("a")]

    request = await _send(monkeypatch, history)

    assert _shape(request) == ["user", "assistant a b", "tool a", "tool b"]
    assert [m["content"] for m in request[2:]] == ["real", lp._NO_RESULT_RECORDED]


async def test_a_result_behind_another_message_moves_up_to_its_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The order a session saved before the 2026-11-26 amendment to ADR-0187 holds: the veto's
    re-entry message between the calls and their results."""
    history = [
        Message.user("go"),
        _calls("a"),
        Message.user("not done yet"),
        _results("a"),
        Message.assistant_text("done"),
        Message.user("next"),
    ]

    request = await _send(monkeypatch, history)

    assert _shape(request) == ["user", "assistant a", "tool a", "user", "assistant", "user"]
    assert request[2]["content"] == "real"


async def test_a_later_batch_that_reuses_an_id_keeps_its_own_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = [Message.user("go"), _calls("a"), Message.user("again"), _calls("a"), _results("a")]

    request = await _send(monkeypatch, history)

    assert _shape(request) == ["user", "assistant a", "tool a", "user", "assistant a", "tool a"]
    assert [request[2]["content"], request[5]["content"]] == [lp._NO_RESULT_RECORDED, "real"]


async def test_calls_that_share_an_id_keep_their_own_results_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stream that sends no id leaves it empty, so two calls of a batch can share one."""
    results = Message.tool_results(
        [
            ToolResultBlock(tool_use_id="", output="first"),
            ToolResultBlock(tool_use_id="", output="second"),
        ]
    )
    history = [Message.user("go"), _calls("", ""), results]

    request = await _send(monkeypatch, history)

    assert [m["content"] for m in request[2:]] == ["first", "second"]


async def test_each_call_gets_the_result_that_answers_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = [Message.user("go"), _calls("a", "b"), _results("b")]

    request = await _send(monkeypatch, history)

    assert [(m["tool_call_id"], m["content"]) for m in request[2:]] == [
        ("a", lp._NO_RESULT_RECORDED),
        ("b", "real"),
    ]


async def test_results_go_out_in_the_order_of_the_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not the order the results arrived in, and not the order of their ids."""
    results = Message.tool_results(
        [
            ToolResultBlock(tool_use_id="a", output="for a"),
            ToolResultBlock(tool_use_id="b", output="for b"),
        ]
    )
    history = [Message.user("go"), _calls("b", "a"), results]

    request = await _send(monkeypatch, history)

    assert [(m["tool_call_id"], m["content"]) for m in request[2:]] == [
        ("b", "for b"),
        ("a", "for a"),
    ]


async def test_of_two_results_for_one_call_the_first_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = Message.tool_results(
        [
            ToolResultBlock(tool_use_id="a", output="first"),
            ToolResultBlock(tool_use_id="a", output="second"),
        ]
    )
    history = [Message.user("go"), _calls("a"), results]

    request = await _send(monkeypatch, history)

    assert [(m["tool_call_id"], m["content"]) for m in request[2:]] == [("a", "first")]


async def test_a_result_with_no_call_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compaction of a history in the older order can keep a result and summarize its call."""
    history = [Message.user("summary"), Message.user("not done yet"), _results("a")]

    request = await _send(monkeypatch, history)

    assert _shape(request) == ["user", "user"]


async def test_a_stranded_result_behind_a_complete_batch_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A result that answers no call of the batch before it is left out."""
    history = [
        Message.user("summary"),
        _calls("x"),
        _results("x"),
        Message.user("not done yet"),
        _results("a"),
    ]

    request = await _send(monkeypatch, history)

    assert _shape(request) == ["user", "assistant x", "tool x", "user"]


async def test_a_result_after_the_models_next_response_answers_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = [Message.user("go"), _calls("a"), Message.assistant_text("done"), _results("a")]

    request = await _send(monkeypatch, history)

    assert _shape(request) == ["user", "assistant a", "tool a", "assistant"]
    assert request[2]["content"] == lp._NO_RESULT_RECORDED


async def test_calls_at_the_end_of_the_history_are_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = await _send(monkeypatch, [Message.user("go"), _calls("a")])

    assert _shape(request) == ["user", "assistant a", "tool a"]
    assert "no result was recorded" in request[2]["content"].lower()


async def test_a_leftover_result_of_one_batch_does_not_answer_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    two_results = Message.tool_results(
        [
            ToolResultBlock(tool_use_id="a", output="first"),
            ToolResultBlock(tool_use_id="a", output="second"),
        ]
    )
    history = [
        Message.user("go"),
        _calls("a"),
        two_results,
        Message.assistant_text("ok"),
        Message.user("again"),
        _calls("a"),
        Message.user("next"),
    ]

    request = await _send(monkeypatch, history)

    assert _shape(request) == [
        "user",
        "assistant a",
        "tool a",
        "assistant",
        "user",
        "assistant a",
        "tool a",
        "user",
    ]
    assert [request[2]["content"], request[6]["content"]] == ["first", lp._NO_RESULT_RECORDED]


async def test_results_split_around_another_message_both_reach_their_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = [
        Message.user("go"),
        _calls("a", "b"),
        _results("a"),
        Message.user("not done yet"),
        _results("b"),
    ]

    request = await _send(monkeypatch, history)

    assert _shape(request) == ["user", "assistant a b", "tool a", "tool b", "user"]
    assert [m["content"] for m in request[2:4]] == ["real", "real"]


async def test_calls_that_share_an_id_with_fewer_results_are_each_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = [Message.user("go"), _calls("", ""), _results("", output="only")]

    request = await _send(monkeypatch, history)

    assert [m["content"] for m in request[2:]] == ["only", lp._NO_RESULT_RECORDED]


async def test_the_other_messages_of_a_batch_keep_their_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call beside text, then user and system messages, then the result: all keep their order."""
    calls = Message(
        role="assistant", blocks=[TextBlock(text="looking"), ToolUseBlock(id="a", name="echo")]
    )
    history = [
        Message.user("go"),
        calls,
        Message.user("one"),
        Message.system("note"),
        Message.user("two"),
        _results("a"),
    ]

    request = await _send(monkeypatch, history)

    assert _shape(request) == ["user", "assistant a", "tool a", "user", "system", "user"]
    assert [m["content"] for m in request[3:]] == ["one", "note", "two"]


async def test_a_well_formed_history_in_call_order_goes_out_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What a strict API accepts, with its results in call order, is sent as it is stored."""
    history = [
        Message.user("go"),
        _calls("a", "b"),
        _results("a"),
        _results("b"),
        Message.assistant_text("done"),
    ]

    request = await _send(monkeypatch, history)

    assert request == LiteLLMProvider._translate_messages(history, None)


async def test_the_stored_history_is_not_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    history = [Message.user("go"), _calls("a"), Message.user("not done yet"), _results("a")]
    before = [message.model_dump() for message in history]

    await _send(monkeypatch, history)

    assert [message.model_dump() for message in history] == before


class StallTool(Tool):
    """Starts, then waits until the turn that called it is cancelled."""

    spec = ToolSpec(name="stall", description="Wait.")

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self.started.set()
        await asyncio.Event().wait()
        return ToolResult.ok(output="unreached")


def _loop(tmp_path: Path, tool: Tool) -> AgentLoop:
    registry = ToolRegistry()
    registry.register(tool)
    return AgentLoop(
        _provider(),
        registry,
        Session(cwd=str(tmp_path), model=MODEL),
        settings=load_settings(workspace_root=tmp_path),
    )


_STALL = SimpleNamespace(name="stall", arguments="{}")


async def test_a_turn_cancelled_mid_batch_does_not_end_the_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The loop answers the call when the turn is cut off (ADR-0456). Without an answer in the
    request, the next turn and every turn after it would be refused."""
    call = SimpleNamespace(id="c1", type="function", function=_STALL)
    gateway = StrictGateway(first=_buffered(None, [call]))
    monkeypatch.setattr(lp.litellm, "acompletion", gateway)
    stall = StallTool()
    loop = _loop(tmp_path, stall)

    turn = asyncio.create_task(loop.arun_turn("start"))
    await asyncio.wait_for(stall.started.wait(), timeout=10)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    assert [m.role for m in loop.session.messages] == ["user", "assistant", "tool"]

    result = await loop.arun_turn("continue")

    assert result.stop_reason == "completed", result.error
    assert "tool c1" in _shape(gateway.requests[-1])


async def test_a_stream_closed_before_its_tool_ran_does_not_end_the_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    call = SimpleNamespace(index=0, id="c1", function=_STALL)
    gateway = StrictGateway(first=[_chunk(tool_calls=[call]), _chunk(finish_reason="tool_calls")])
    monkeypatch.setattr(lp.litellm, "acompletion", gateway)
    loop = _loop(tmp_path, StallTool())

    stream = loop.astream_turn("start")
    async for event in stream:
        if isinstance(event, AgentToolCall):
            break
    await stream.aclose()
    assert [m.role for m in loop.session.messages] == ["user", "assistant", "tool"]

    events = [event async for event in loop.astream_turn("continue")]

    [done] = [event for event in events if isinstance(event, AgentDone)]
    assert done.stop_reason == "completed"
    assert "tool c1" in _shape(gateway.requests[-1])
