"""A reader sees what was said before a compaction (ADR-0480).

A compaction replaces the older messages of the history with a summary, for the model. The
route that shows a conversation to a person read the same history, so a line and its answer
vanished from the page once the chat was summarized. They stand in the append-only record
(ADR-0206), and ``GET /sessions/{id}/transcript`` reads them from there.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from tests.test_transcript_append_only import _loop, _say
from zakcode.agent.loop import AgentLoop
from zakcode.config import Settings
from zakcode.hooks.transcript import render_claude_code_transcript, said_before
from zakcode.messages import Message, TextBlock, ToolResultBlock, ToolUseBlock
from zakcode.server.app import create_app
from zakcode.session.store import SessionStore


def _store(tmp_path: Path) -> SessionStore:
    return SessionStore(base_dir=tmp_path / "home" / "sessions")


def _read(tmp_path: Path, loop: AgentLoop, query: str = "") -> dict[str, Any]:
    app = create_app(
        settings=Settings(
            default_model="scripted/test", context_window=8192, workspace_root=tmp_path
        ),
        store=_store(tmp_path),
        agent_factory=lambda session, model, prompter: None,  # no turn runs here
    )

    async def go() -> dict[str, Any]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get(f"/sessions/{loop.session.id}/transcript{query}")
            assert response.status_code == 200
            body: dict[str, Any] = response.json()
            return body

    return asyncio.run(go())


def _texts(body: dict[str, Any]) -> list[str]:
    return [message["text"] for message in body["messages"]]


def _compacted(loop: AgentLoop) -> None:
    assert asyncio.run(loop.compact_now()) is True
    loop._persist()


def test_what_was_said_before_two_compactions_is_shown_once_and_in_order(tmp_path: Path) -> None:
    loop = _loop(tmp_path, store=_store(tmp_path), keep=2)
    _say(loop, "q0", "a0", "q1", "a1")
    _compacted(loop)
    _say(loop, "q2", "a2", "q3", "a3")
    _compacted(loop)
    _say(loop, "q4", "a4")
    loop._persist()

    body = _read(tmp_path, loop)

    assert _texts(body) == ["q0", "a0", "q1", "a1", "q2", "a2", "q3", "a3", "q4", "a4"]
    assert [m["role"] for m in body["messages"]] == ["user", "assistant"] * 5
    ats = [m["at"] for m in body["messages"]]
    assert None not in ats and ats == sorted(ats)
    assert body["message_count"] == len(loop.session.messages)  # still the stored length
    assert _texts(_read(tmp_path, loop, "?limit=5")) == ["a2", "q3", "a3", "q4", "a4"]


def test_tool_output_is_not_shown_and_the_writer_of_a_line_is_kept(tmp_path: Path) -> None:
    loop = _loop(tmp_path, store=_store(tmp_path), keep=2)
    loop.session.add_message(Message.user("look it up", written_by="said"))
    call = ToolUseBlock(id="t1", name="bash", input={"command": "ls"})
    loop.session.add_message(Message(role="assistant", blocks=[TextBlock(text="Looking."), call]))
    loop.session.add_message(
        Message.tool_results([ToolResultBlock(tool_use_id="t1", output="secret output")])
    )
    loop.session.add_message(Message.user("[harness] go on", written_by="harness"))
    _say(loop, "q1", "a1")
    _compacted(loop)

    messages = _read(tmp_path, loop)["messages"]

    assert [(m["text"], m["written_by"]) for m in messages] == [
        ("look it up", "said"),
        ("Looking.", None),
        ("[harness] go on", "harness"),
        ("q1", None),
        ("a1", None),
    ]


def test_what_comes_from_the_record_is_redacted(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-1234567890abcdefghijklmnop")
    loop = _loop(tmp_path, store=_store(tmp_path), keep=2)
    _say(loop, "my key is sk-live-1234567890abcdefghijklmnop ok", "a0", "q1", "a1")
    _compacted(loop)

    first = _texts(_read(tmp_path, loop))[0]

    assert first.startswith("my key is ") and first.endswith(" ok")
    assert "sk-live-1234567890abcdefghijklmnop" not in first


def test_a_turn_end_stays_after_the_message_it_followed(tmp_path: Path) -> None:
    loop = _loop(tmp_path, store=_store(tmp_path), keep=2)
    _say(loop, "q0", "a0", "q1", "a1")
    loop.session.keep_turn_end("interrupted")
    _compacted(loop)
    _say(loop, "q2", "a2")
    loop._persist()

    body = _read(tmp_path, loop)

    assert [(end["after"], end["stop_reason"]) for end in body["ends"]] == [(4, "interrupted")]
    assert _texts(body)[:4] == ["q0", "a0", "q1", "a1"]


def test_without_the_record_the_history_is_shown_as_it_is(tmp_path: Path) -> None:
    loop = _loop(tmp_path, store=_store(tmp_path), keep=2)
    _say(loop, "q0", "a0", "q1", "a1")
    _compacted(loop)
    _store(tmp_path).transcript_path(loop.session.id).unlink()

    assert _texts(_read(tmp_path, loop)) == ["q1", "a1"]


def test_a_chat_that_was_never_compacted_is_not_read_from_the_record(tmp_path: Path) -> None:
    older = Message.user("not in the chat")
    loop = _loop(tmp_path, store=_store(tmp_path))
    _say(loop, "q0", "a0")
    loop._persist()
    record = _store(tmp_path).transcript_path(loop.session.id)
    record.write_text(render_claude_code_transcript([older]), encoding="utf-8")

    assert _texts(_read(tmp_path, loop)) == ["q0", "a0"]


# ── where the record hands over to the history ───────────────────────────────────────


def _lines(*messages: Message) -> list[str]:
    return render_claude_code_transcript(messages).splitlines()


def _said(messages: list[Message]) -> list[str]:
    return [message.text for message in messages]


def test_a_kept_message_that_was_replaced_is_not_shown_twice() -> None:
    # The body of an ended skill turn is elided by a NEW message, with a time of its own.
    old, skill, answer = Message.user("old"), Message.user("body"), Message.assistant_text("done")
    kept = [Message.user("elided"), answer]
    assert _said(said_before(_lines(old, skill, answer), kept)) == ["old"]


def test_a_kept_message_the_record_does_not_hold_yet_leaves_all_that_is_older() -> None:
    old, tick, new, later = (Message.user(text) for text in ("old", "tick", "new", "later"))
    old.created_at = "2026-01-01T00:00:00+00:00"
    tick.created_at = new.created_at = "2026-01-01T00:00:01+00:00"  # a clock can be coarse
    later.created_at = "2026-01-01T00:00:02+00:00"
    assert _said(said_before(_lines(old, tick, later), [new])) == ["old", "tick"]
    assert _said(said_before(_lines(old), [])) == ["old"]


def test_two_messages_of_one_clock_tick_are_both_given() -> None:
    line, reply, kept = Message.user("a"), Message.assistant_text("b"), Message.user("kept")
    reply.created_at = kept.created_at = line.created_at
    assert _said(said_before(_lines(line, reply, kept), [kept])) == ["a", "b"]


def test_a_window_written_twice_is_given_once_and_a_bad_line_is_passed_over() -> None:
    old, kept = Message.user("old"), Message.user("kept")
    odd = [
        "{torn",
        "[]",
        json.dumps({"type": "user", "message": {"content": "no time"}}),
        json.dumps({"type": "user", "message": {"content": 3}, "timestamp": old.created_at}),
    ]
    lines = [*odd, *_lines(old, kept), *_lines(old, kept)]
    assert _said(said_before(lines, [kept])) == ["old"]
