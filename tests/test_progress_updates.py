"""Words beside a tool call reach the reader (ADR-0485).

From Claude Opus and Sonnet 5.5 on, words of more than a sentence or two that stand beside a tool
call come back as a thinking block, a progress update. This runtime shows and keeps text, so nobody
saw them: a person who wrote in the middle of a turn was answered beside the next call and read
nothing.

These tests run the real provider and the real loop over canned litellm answers, once as a stream
and once whole, and read what the client is sent, what the session keeps and what the next request
carries. Offline and deterministic.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

import zakcode.providers.litellm_provider as provider_mod
import zakcode.session.status_file as provider_status
from zakcode.agent.loop import _EMPTY_COMPLETION_PLACEHOLDER, AgentLoop
from zakcode.config import Settings
from zakcode.events import AgentDone, AgentTextDelta, AgentThinkingDelta
from zakcode.hooks.transcript import render_claude_code_transcript
from zakcode.messages import Message, TextBlock, ThinkingBlock, ToolUseBlock
from zakcode.providers.base import (
    ContentFiltered,
    StreamDone,
    StreamTextDelta,
    StreamThinkingDelta,
)
from zakcode.providers.litellm_provider import LiteLLMProvider, _writes_progress_updates
from zakcode.session.store import Session
from zakcode.tools.base import (
    ConcurrencyClass,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    ToolSpec,
)

_SONNET = "anthropic/claude-sonnet-5-5"
_HAIKU = "anthropic/claude-haiku-5-5"
_NOTE = "The two files disagree about the limit. I'll read the third one to see which is right."
#: As the API sends it: the words end with a blank line of their own.
_UPDATE = f"{_NOTE}\n\n"


# -- canned answers -----------------------------------------------------------------------------


def _thought(text: str, signature: str | None) -> tuple[str, Any]:
    return "thinking", (text, signature)


def _reasoning(text: str) -> tuple[str, Any]:
    """As a gateway streams it: on one channel, and no signature with it."""
    return "reasoning", text


def _text(text: str) -> tuple[str, Any]:
    return "text", text


def _call(value: str) -> tuple[str, Any]:
    return "tool", value


def _pieces(text: str) -> list[str]:
    return [piece for piece in (text[:9], text[9:]) if piece]


def _chunk(finish: str | None = None, **delta: Any) -> dict[str, Any]:
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


async def _stream(blocks: list[tuple[str, Any]], finish: str) -> AsyncIterator[dict[str, Any]]:
    """The blocks as litellm streams them: a thinking fragment on both channels, its signature
    alone on a last chunk, an empty block as that chunk alone."""
    index = 0
    for kind, block in blocks:
        if kind == "thinking":
            text, signature = block
            for piece in _pieces(text):
                fragment = {"type": "thinking", "thinking": piece}
                yield _chunk(reasoning_content=piece, thinking_blocks=[fragment])
            if signature:
                closed = {"type": "thinking", "thinking": "", "signature": signature}
                yield _chunk(reasoning_content="", thinking_blocks=[closed])
        elif kind == "reasoning":
            for piece in _pieces(block):
                yield _chunk(reasoning_content=piece)
        elif kind == "text":
            for piece in _pieces(block):
                yield _chunk(content=piece)
        elif kind == "fault":
            raise block
        else:
            arguments = json.dumps({"value": block})
            function = {"name": "echo", "arguments": arguments}
            yield _chunk(tool_calls=[{"index": index, "id": f"call-{block}", "function": function}])
            index += 1
    yield _chunk(finish)


def _whole(blocks: list[tuple[str, Any]], finish: str) -> dict[str, Any]:
    thoughts = [block for kind, block in blocks if kind == "thinking"]
    reasoning = [block for kind, block in blocks if kind == "reasoning"]
    message = {
        "content": "".join(block for kind, block in blocks if kind == "text") or None,
        "reasoning_content": "".join([text for text, _ in thoughts] + reasoning),
        "thinking_blocks": [
            {"type": "thinking", "thinking": text, "signature": signature}
            for text, signature in thoughts
        ],
        "tool_calls": [
            {
                "id": f"call-{block}",
                "function": {"name": "echo", "arguments": json.dumps({"value": block})},
            }
            for kind, block in blocks
            if kind == "tool"
        ],
    }
    return {"choices": [{"message": message, "finish_reason": finish}]}


class _Api:
    """litellm.acompletion over canned replies, one for each request, which it keeps."""

    def __init__(self, *replies: list[tuple[str, Any]], finish: str = "stop") -> None:
        self.replies = replies
        self.finish = finish
        self.requests: list[dict[str, Any]] = []

    async def __call__(self, **request: Any) -> Any:
        self.requests.append(request)
        reply = self.replies[min(len(self.requests), len(self.replies)) - 1]
        return (_stream if request.get("stream") else _whole)(reply, self.finish)


class _Echo(Tool):
    spec = ToolSpec(
        name="echo",
        description="Echo the value.",
        parameters={"type": "object", "properties": {"value": {"type": "string"}}},
        concurrency=ConcurrencyClass.READ_ONLY_SAFE,
    )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(f"echo:{args.get('value', '')}")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(params=["streamed", "whole"])
def streamed(request: pytest.FixtureRequest) -> bool:
    return bool(request.param == "streamed")


async def _turn(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    api: _Api,
    *,
    streamed: bool,
    model: str,
    api_base: str | None = None,
    context: str = "",
) -> tuple[AgentLoop, list[Any]]:
    """One turn over api: the loop after it, and what a client was sent where it is streamed.
    context: what a hook adds to the first request and to no later one."""
    monkeypatch.setattr(provider_mod.litellm, "acompletion", api)
    registry = ToolRegistry()
    registry.register(_Echo())
    loop = AgentLoop(
        LiteLLMProvider(model=model, api_base=api_base, context_window=200_000),
        registry,
        Session(cwd=str(tmp_path), model=model),
        settings=Settings(workspace_root=tmp_path, max_iterations=6),
        workspace_root=tmp_path,
    )
    loop.model_failover = lambda error: (LiteLLMProvider(model=_HAIKU), "another model")
    if context:
        added = [context]
        loop.hook_manager.register_context(lambda payload: added.pop() if added else "")
    if streamed:
        return loop, [event async for event in loop.astream_turn("Which limit is right?")]
    await loop.arun_turn("Which limit is right?")
    return loop, []


def _said(events: list[Any]) -> str:
    return "".join(event.text for event in events if isinstance(event, AgentTextDelta))


def _answers(loop: AgentLoop) -> list[Message]:
    return [message for message in loop.session.messages if message.role == "assistant"]


def _wire(request: dict[str, Any]) -> list[dict[str, Any]]:
    return [message for message in request["messages"] if message["role"] == "assistant"]


def _as_compared(request: dict[str, Any]) -> list[dict[str, Any]]:
    """The messages as the API compares them: a cache mark is no part of what a model reads."""
    return [{k: v for k, v in m.items() if k != "cache_control"} for m in request["messages"]]


def _shown_to_the_model(api: _Api, at: int) -> tuple[str, int]:
    """What request at says to the model in the assistant's turns, and how many of its blocks the
    API dropped: it drops, without an error, each block whose request had other messages before it
    than stand there now, and every block after that one."""
    messages, words, dropped = _as_compared(api.requests[at]), [], 0
    made = 0
    for n, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        blocks = message.get("thinking_blocks") or []
        if dropped or messages[:n] != _as_compared(api.requests[made]):
            dropped += len(blocks)
        else:
            words += [block["thinking"] for block in blocks]
        words.append(message["content"] or "")
        made += 1
    return "\n".join(words), dropped


# -- which models, and what they are asked for --------------------------------------------------


@pytest.mark.parametrize(
    "model",
    [
        "claude-fable-5",
        "claude-fable-5-2",
        "claude-mythos-5-1",
        "claude-opus-5-5",
        "anthropic/claude-opus-5-6",
        _SONNET,
        "anthropic/claude-sonnet-5.6",
        "claude-sonnet-5-5-20261001",
        "vertex_ai/claude-opus-5-5@20261001",
        "claude-sonnet-6",
    ],
)
def test_these_models_write_progress_updates(model: str) -> None:
    assert _writes_progress_updates(model)


@pytest.mark.parametrize(
    "model",
    [
        "claude-mythos-5",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-sonnet-5-20260601",
        "anthropic/claude-sonnet-4-6",
        _HAIKU,
        "claude-haiku-6",
        "claude-3-5-sonnet-20241022",
        "openai/gpt-5.6-luna",
        "gemini/gemini-3.5-flash",
    ],
)
def test_these_models_write_such_words_as_text(model: str) -> None:
    assert not _writes_progress_updates(model)


# -- the reader gets the words ------------------------------------------------------------------


@pytest.mark.anyio
async def test_words_beside_a_call_are_shown_and_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, streamed: bool
) -> None:
    api = _Api(
        [_thought("", "sig-reason"), _thought(_UPDATE, "sig-update"), _call("a")],
        [_text("The third file is right.")],
    )
    loop, events = await _turn(monkeypatch, tmp_path, api, streamed=streamed, model=_SONNET)

    if streamed:
        assert _said(events) == f"{_NOTE}The third file is right."
        # Shown as an answer and not a second time as thinking.
        assert not [event for event in events if isinstance(event, AgentThinkingDelta)]
        assert isinstance(events[-1], AgentDone)
    first, last = _answers(loop)
    assert first.blocks == [
        ThinkingBlock(text="", signature="sig-reason"),
        ThinkingBlock(text=_UPDATE, signature="sig-update"),
        TextBlock(text=_NOTE),
        ToolUseBlock(id="call-a", name="echo", input={"value": "a"}),
    ]
    assert last.text == "The third file is right."
    # What a hook reads as the transcript, and a page through its route.
    assert _NOTE in render_claude_code_transcript(loop.session.messages)


@pytest.mark.anyio
async def test_the_model_gets_its_update_back_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, streamed: bool
) -> None:
    """The block goes back as it came, and the words the reader was shown beside it."""
    api = _Api(
        [_thought("", "sig-reason"), _thought(_UPDATE, "sig-update"), _call("a")],
        [_text("Done.")],
    )
    await _turn(monkeypatch, tmp_path, api, streamed=streamed, model=_SONNET)

    (replayed,) = _wire(api.requests[1])
    assert replayed["content"] == _NOTE
    assert replayed["thinking_blocks"] == [
        {"type": "thinking", "thinking": "", "signature": "sig-reason"},
        {"type": "thinking", "thinking": _UPDATE, "signature": "sig-update"},
    ]
    assert _shown_to_the_model(api, 1)[1] == 0


@pytest.mark.anyio
async def test_the_model_knows_what_it_said_when_the_api_drops_its_block(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, streamed: bool
) -> None:
    """A hook's context stood in the request that brought the update, and it is never stored. So
    the update's block is stale on the next request, and only the text tells the model."""
    second = "The third file has a limit of its own. I'll ask the server which one it uses."
    api = _Api(
        [_thought(_UPDATE, "sig-1"), _call("a")],
        [_thought(second, "sig-2"), _call("b")],
        [_text("Done.")],
    )
    await _turn(
        monkeypatch, tmp_path, api, streamed=streamed, model=_SONNET, context="It is Monday."
    )

    assert "It is Monday." in str(api.requests[0]["messages"][-1])
    words, dropped = _shown_to_the_model(api, 2)
    assert dropped == 2
    assert words.count(_NOTE) == words.count(second) == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("model", "api_base"),
    [
        ("openrouter/anthropic/claude-sonnet-5.5", None),
        ("vercel_ai_gateway/anthropic/claude-sonnet-5.5", None),
        ("litellm_proxy/claude-sonnet-5-5", None),
        ("openai/claude-sonnet-5-5", None),
        ("openai/claude-sonnet-5-5", "http://127.0.0.1:9/v1"),
        ("claude-sonnet-5-5", "http://127.0.0.1:9/v1"),
    ],
)
async def test_reasoning_from_another_route_is_never_shown_as_an_answer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    streamed: bool,
    model: str,
    api_base: str | None,
) -> None:
    api = _Api([_reasoning("They may be lying."), _call("a")], [_text("Done.")])
    loop, events = await _turn(
        monkeypatch, tmp_path, api, streamed=streamed, model=model, api_base=api_base
    )

    assert "updates" not in str(api.requests[0].get("thinking"))
    assert "thinking-display-updates" not in str(api.requests[0].get("extra_headers"))
    assert [message.text for message in _answers(loop)] == ["", "Done."]
    if streamed:
        assert _said(events) == "Done."


def test_a_model_of_another_provider_gets_the_words_as_text() -> None:
    message = Message(
        role="assistant",
        blocks=[
            ThinkingBlock(text=_UPDATE, signature="sig-update"),
            TextBlock(text="A remark."),
            TextBlock(text=f"\n\n{_NOTE}"),
        ],
    )
    (wire,) = LiteLLMProvider._translate_messages([message], None)

    assert wire["content"] == f"A remark.\n\n{_NOTE}"


def test_words_whose_block_cannot_go_back_go_as_text() -> None:
    message = Message(role="assistant", blocks=[ThinkingBlock(text=_UPDATE), TextBlock(text=_NOTE)])
    (wire,) = LiteLLMProvider._translate_messages([message], None)

    assert wire["content"] == _NOTE
    assert "thinking_blocks" not in wire


@pytest.mark.anyio
async def test_a_remark_two_updates_and_what_follows_stand_apart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, streamed: bool
) -> None:
    """A blank line between them, in what the client is sent and in what the session keeps."""
    second = "The third file has a limit of its own. I'll ask the server which one it uses."
    api = _Api(
        [
            _text("Reading on."),
            _thought(_UPDATE, "sig-1"),
            _call("a"),
            _thought(second, "sig-2"),
            _call("b"),
        ],
        [_text("Done.")],
    )
    loop, events = await _turn(monkeypatch, tmp_path, api, streamed=streamed, model=_SONNET)

    apart = f"Reading on.\n\n{_NOTE}\n\n{second}"
    assert _answers(loop)[0].text == apart
    if streamed:
        assert _said(events) == f"{apart}Done."


@pytest.mark.anyio
async def test_text_after_an_update_begins_on_a_line_of_its_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    api = _Api(
        [_thought(_UPDATE, "sig"), _call("a"), _text("And the other one."), _call("b")],
        [_text("Done.")],
    )
    _, events = await _turn(monkeypatch, tmp_path, api, streamed=True, model=_SONNET)

    assert _said(events) == f"{_NOTE}\n\nAnd the other one.Done."


@pytest.mark.anyio
async def test_a_model_that_writes_no_updates_keeps_its_reasoning_to_itself(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, streamed: bool
) -> None:
    """The control: the same answer from Claude Haiku is reasoning, shown as thinking alone."""
    api = _Api([_thought(_UPDATE, "sig"), _call("a")], [_text("Done.")])
    loop, events = await _turn(monkeypatch, tmp_path, api, streamed=streamed, model=_HAIKU)

    assert _answers(loop)[0].text == ""
    if streamed:
        assert _said(events) == "Done."
        thinking = [event.text for event in events if isinstance(event, AgentThinkingDelta)]
        assert "".join(thinking) == _UPDATE


# -- answers that end early ---------------------------------------------------------------------


@pytest.mark.anyio
async def test_a_stream_that_breaks_after_an_update_keeps_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    fault = provider_mod.litellm.AuthenticationError("key revoked", "anthropic", _SONNET)
    api = _Api([_text("Reading on."), _thought(_UPDATE, "sig"), ("fault", fault)])
    loop, events = await _turn(monkeypatch, tmp_path, api, streamed=True, model=_SONNET)

    assert _said(events).startswith(f"Reading on.\n\n{_NOTE}")
    assert _said(events).count(_NOTE) == 1
    assert _answers(loop)[0].text.startswith(f"Reading on.\n\n{_NOTE}")


@pytest.mark.anyio
@pytest.mark.parametrize(("first", "asked"), [([_thought(_UPDATE, "sig")], 1), ([], 2)])
async def test_after_an_update_no_other_model_starts_the_reply_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, first: list[tuple[str, Any]], asked: int
) -> None:
    """The client has seen words of this reply. With nothing shown another model takes over."""
    fault = provider_mod.litellm.AuthenticationError("key revoked", "anthropic", _SONNET)
    api = _Api([*first, ("fault", fault)], [_text("Done.")])
    _, events = await _turn(monkeypatch, tmp_path, api, streamed=True, model=_SONNET)

    assert len(api.requests) == asked
    assert _said(events).count(_NOTE) == len(first)


@pytest.mark.anyio
async def test_the_line_of_a_cut_response_is_nobodys_words(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, streamed: bool
) -> None:
    """A response that stops early can end with an update that stands in for the unfinished work."""
    line = "This part of the response was interrupted before it finished."
    api = _Api([_call("a"), _thought(line, "sig-cut")], [_text("Done.")])
    loop, events = await _turn(monkeypatch, tmp_path, api, streamed=streamed, model=_SONNET)

    assert _answers(loop)[0].text == ""
    assert _said(events) == ("Done." if streamed else "")
    (replayed,) = _wire(api.requests[1])
    assert replayed["thinking_blocks"][0]["thinking"] == line  # it goes back all the same


@pytest.mark.anyio
async def test_words_that_no_signature_closed_still_reach_the_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(provider_mod.litellm, "acompletion", _Api([_thought(_UPDATE, None)]))
    events = [e async for e in LiteLLMProvider(model=_SONNET).astream([Message.user("hi")])]

    assert events[:-1] == [StreamThinkingDelta(text=_UPDATE, note=_NOTE)]
    assert isinstance(events[-1], StreamDone)


@pytest.mark.anyio
@pytest.mark.parametrize("model", [_SONNET, "claude-sonnet-5-5"])
async def test_an_update_that_ends_the_reply_is_stored_as_its_words_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, streamed: bool, model: str
) -> None:
    """As in a reply that was cut: no call and no text of its own stands beside it."""
    api = _Api([_thought(_UPDATE, "sig")], [_text("Done.")])
    loop, _ = await _turn(monkeypatch, tmp_path, api, streamed=streamed, model=model)

    assert _answers(loop)[0].text == _NOTE


@pytest.mark.anyio
async def test_words_that_no_signature_closed_are_kept_and_go_to_the_status_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    pages: list[str] = []
    writer = provider_status.get_writer()
    monkeypatch.setattr(writer, "on_text_delta", lambda session, text: pages.append(text))
    api = _Api([_thought(_UPDATE, None), _call("a")], [_text("Done.")])
    loop, events = await _turn(monkeypatch, tmp_path, api, streamed=True, model=_SONNET)

    assert _said(events) == f"{_NOTE}Done."
    assert pages == [_NOTE, "Done."]
    assert [message.text for message in _answers(loop)] == [_NOTE, "Done."]


@pytest.mark.anyio
@pytest.mark.parametrize("reply", [[], [_thought(_UPDATE, "sig")]])
async def test_a_reply_that_a_filter_cut_after_an_update_was_no_withheld_one(
    monkeypatch: pytest.MonkeyPatch, streamed: bool, reply: list[tuple[str, Any]]
) -> None:
    api = _Api(reply, finish="content_filter")
    monkeypatch.setattr(provider_mod.litellm, "acompletion", api)
    provider = LiteLLMProvider(model=_SONNET)

    async def ask() -> None:
        if streamed:
            _ = [event async for event in provider.astream([Message.user("hi")])]
        else:
            await provider.acomplete([Message.user("hi")])

    if reply:
        await ask()
    else:
        with pytest.raises(ContentFiltered):
            await ask()


@pytest.mark.anyio
async def test_an_update_is_one_event_and_text_streams_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = [_thought("", "sig-reason"), _thought(_UPDATE, "sig"), _text("A long answer.")]
    monkeypatch.setattr(provider_mod.litellm, "acompletion", _Api(reply))
    events = [e async for e in LiteLLMProvider(model=_SONNET).astream([Message.user("hi")])]

    assert events[:-1] == [
        StreamThinkingDelta(text="", signature="sig-reason"),
        StreamThinkingDelta(text=_UPDATE, signature="sig", note=_NOTE),
        StreamTextDelta(text="A long an"),
        StreamTextDelta(text="swer."),
    ]


@pytest.mark.anyio
async def test_a_turn_whose_words_were_an_update_may_end_in_silence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, streamed: bool
) -> None:
    """The reader has been answered, so an empty last reply is not asked for words again."""
    api = _Api([_thought(_UPDATE, "sig"), _call("a")], [])
    loop, _ = await _turn(monkeypatch, tmp_path, api, streamed=streamed, model=_SONNET)

    assert len(api.requests) == 2
    assert [message.text for message in _answers(loop)] == [_NOTE, _EMPTY_COMPLETION_PLACEHOLDER]


@pytest.mark.anyio
async def test_a_reply_of_hidden_reasoning_alone_is_asked_for_an_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, streamed: bool
) -> None:
    """The reasoning now comes without its text. That the model thought and said nothing is still
    seen from the block, also in a turn that had words before (ADR-0056)."""
    api = _Api(
        [_thought(_UPDATE, "sig"), _call("a")], [_thought("", "sig-reason")], [_text("Done.")]
    )
    loop, _ = await _turn(monkeypatch, tmp_path, api, streamed=streamed, model=_SONNET)

    assert len(api.requests) == 3
    assert _answers(loop)[-1].text == "Done."


@pytest.mark.anyio
async def test_a_page_opened_after_the_update_draws_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """What a reply has said so far (ADR-0363) holds the words the client was sent."""
    api = _Api([_text("Reading on."), _thought(_UPDATE, "sig"), _call("a")], [_text("Done.")])
    monkeypatch.setattr(provider_mod.litellm, "acompletion", api)
    loop = AgentLoop(
        LiteLLMProvider(model=_SONNET),
        ToolRegistry(),
        Session(cwd=str(tmp_path), model=_SONNET),
        settings=Settings(workspace_root=tmp_path, max_iterations=6),
        workspace_root=tmp_path,
    )
    drawn = []
    async for event in loop.astream_turn("Which limit is right?"):
        if isinstance(event, AgentTextDelta):
            drawn.append(loop.reply_so_far)

    assert drawn[2] == f"Reading on.\n\n{_NOTE}"
