"""The log says what the API did to a request's thinking blocks, and how far a request repeats.
https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/fix-bound-to-a-different-conversation

With the thinking-binding-controls beta header, a streamed response names each thinking block the
API dropped or let through in the ``message_start`` event's ``message.input_transformations``.
litellm's parser reads only that event's usage, so the provider reads the list before the parser.
Each request is also compared with the most similar of the last few, block by block.

Hermetic: ``httpx.AsyncClient.send`` is replaced by a canned event stream, so the events pass
through litellm's own Anthropic client and parser. No network, no credentials.
"""

from __future__ import annotations

import json
import logging
from collections import deque
from pathlib import Path
from typing import Any

import httpx
import pytest
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

import zakcode.providers.litellm_provider as lp
from zakcode.config import Settings
from zakcode.messages import Message

ENTRY = {
    "type": "thinking_dropped",
    "path": "messages.3.content.0",
    "reason": "prefix_binding_mismatch",
}


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ZAKCODE_HOME", str(tmp_path / "confighome"))
    for var in ("ZAKCODE_DEFAULT_MODEL", "ZAKCODE_API_BASE", "ZAKCODE_ANTHROPIC_POOL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(lp, "_MIN_REQUEST_INTERVAL_S", 0.0)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")


def _stream(transformations: list[dict[str, str]]) -> bytes:
    usage = {"input_tokens": 3, "output_tokens": 1}
    events: list[dict[str, Any]] = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": usage,
                "input_transformations": transformations,
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": usage},
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def _provider(monkeypatch: pytest.MonkeyPatch, body: bytes) -> lp.LiteLLMProvider:
    async def send(self: httpx.AsyncClient, request: httpx.Request, **kw: Any) -> httpx.Response:
        headers = {"content-type": "text/event-stream"}
        return httpx.Response(200, content=body, headers=headers, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return lp.LiteLLMProvider(
        Settings(
            default_model="anthropic/claude-sonnet-5-5",
            api_key="sk-test",
            context_window=200_000,
            _env_file=None,
        )
    )


async def _text(provider: lp.LiteLLMProvider, messages: list[Message]) -> str:
    events = [event async for event in provider.astream(messages)]
    return "".join(getattr(event, "text", "") or "" for event in events)


async def _streamed_text(monkeypatch: pytest.MonkeyPatch, body: bytes) -> str:
    return await _text(_provider(monkeypatch, body), [Message.user("hello")])


def _reports(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "input_transformations" in r.getMessage()]


async def test_a_streamed_report_of_a_dropped_block_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="zakcode.providers")

    assert await _streamed_text(monkeypatch, _stream([ENTRY])) == "ok"

    assert _reports(caplog) == [
        "input_transformations: the API reported 1 thinking block change(s) on this request: "
        "thinking_dropped prefix_binding_mismatch messages.3.content.0"
    ]


async def test_an_empty_report_logs_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="zakcode.providers")

    assert await _streamed_text(monkeypatch, _stream([])) == "ok"

    assert _reports(caplog) == []


def test_a_long_report_names_the_first_entries_and_counts_them_all(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="zakcode.providers")
    entries = [{**ENTRY, "path": f"messages.{i}.content.0"} for i in range(20)]

    lp._log_input_transformations(
        {"type": "message_start", "message": {"input_transformations": entries}}
    )

    (line,) = _reports(caplog)
    assert "reported 20 thinking block change(s)" in line
    assert "messages.7.content.0" in line
    assert "messages.8.content.0" not in line


def _prefix_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("request_prefix:")]


async def test_a_later_request_says_how_far_it_repeats_the_last_one(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="zakcode.providers")
    monkeypatch.setattr(lp, "_recent_requests", deque(maxlen=8))
    provider = _provider(monkeypatch, _stream([]))
    question, answer = Message.user("apricot"), Message.assistant_text("banana")
    follow_up = Message.user("cherry")

    await _text(provider, [question])
    (first,) = _prefix_lines(caplog)
    caplog.clear()
    await _text(provider, [question, answer, follow_up])
    (extended,) = _prefix_lines(caplog)
    caplog.clear()
    await _text(provider, [question, Message.assistant_text("damson"), follow_up])
    (changed,) = _prefix_lines(caplog)

    assert "no recent request starts as this one does; now 1 blocks" in first
    assert (
        "1 of the 1 blocks of the request 1 back unchanged at the start; now 3 blocks" in extended
    )
    assert "first difference" not in extended
    assert "1 of the 3 blocks of the request 1 back unchanged at the start; now 3 blocks" in changed
    assert "first difference at messages.1.content.0: was assistant text (" in changed
    assert "now assistant text (" in changed
    for word in ("apricot", "banana", "cherry", "damson"):
        assert word not in first + extended + changed


async def test_a_body_that_cannot_be_compared_never_fails_the_call(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _provider(monkeypatch, _stream([]))

    response = await AsyncHTTPHandler().post("http://api.test/v1/messages", data="not json")

    assert response.status_code == 200
    assert "request_prefix: this request was not compared" in caplog.text


def test_the_line_says_where_each_request_put_its_cache_markers(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="zakcode.providers")
    monkeypatch.setattr(lp, "_recent_requests", deque(maxlen=8))
    mark = {"cache_control": {"type": "ephemeral"}}
    ask = {"type": "text", "text": "go"}
    uses = [{"type": "tool_use", "id": f"t{i}", "name": "read", "input": {}} for i in range(3)]
    results = [{"type": "tool_result", "tool_use_id": f"t{i}", "content": "ok"} for i in range(3)]

    def body(*messages: dict[str, Any]) -> dict[str, Any]:
        system = [{"type": "text", "text": "s"} | mark]
        return {"model": "m", "system": system, "messages": list(messages)}

    lp._log_request_prefix(body({"role": "user", "content": [ask | mark]}))
    lp._log_request_prefix(
        body(
            {"role": "user", "content": [ask]},
            {"role": "assistant", "content": uses},
            {"role": "user", "content": [*results[:2], results[2] | mark]},
        )
    )

    opening, line = _prefix_lines(caplog)
    assert "cache markers at positions 1, 2" in opening
    assert "2 of the 2 blocks of the request 1 back unchanged at the start; now 8 blocks" in line
    assert "cache markers at positions 1, 4 (that request: 1, 2, marked prefix unchanged)" in line
    assert "first difference" not in line


def test_the_line_says_whether_a_change_touches_the_marked_prefix(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="zakcode.providers")
    monkeypatch.setattr(lp, "_recent_requests", deque(maxlen=8))
    mark = {"cache_control": {"type": "ephemeral"}}

    def body(history: str, tail: str) -> dict[str, Any]:
        said = {"role": "assistant", "content": [{"type": "text", "text": history} | mark]}
        asked = {"role": "user", "content": [{"type": "text", "text": tail}]}
        return {"model": "m", "system": "s", "messages": [said, asked]}

    lp._log_request_prefix(body("apricot", "banana"))
    lp._log_request_prefix(body("apricot", "cherry"))
    lp._log_request_prefix(body("damson", "cherry"))

    _, tail_only, history_changed = _prefix_lines(caplog)
    assert "2 of the 3 blocks of the request 1 back" in tail_only
    assert "marked prefix unchanged); first difference at messages.1.content.0" in tail_only
    assert "1 of the 3 blocks of the request 1 back" in history_changed
    assert "marked prefix changed); first difference at messages.0.content.0" in history_changed


def test_a_changed_key_order_counts_as_a_difference(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="zakcode.providers")
    monkeypatch.setattr(lp, "_recent_requests", deque(maxlen=8))

    def body(tool_input: dict[str, Any]) -> dict[str, Any]:
        use = {"type": "tool_use", "id": "t1", "name": "read", "input": tool_input}
        return {
            "model": "m",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "go"}]},
                {"role": "assistant", "content": [use]},
            ],
        }

    lp._log_request_prefix(body({"path": "a", "limit": 1}))
    lp._log_request_prefix(body({"limit": 1, "path": "a"}))

    _, line = _prefix_lines(caplog)
    assert "1 of the 2 blocks of the request 1 back" in line
    assert "first difference at messages.1.content.0: was assistant tool_use (" in line
