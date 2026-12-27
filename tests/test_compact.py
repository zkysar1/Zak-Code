"""Tests for the M8 Compactor (pure, with injected count_tokens / summarize).

``Compactor`` decides when a conversation is too long and shortens it: ``compact`` replaces the old
part with a summary, ``elide`` cuts old tool outputs without a model call. ``test_compact_loop.py``
covers how the agent loop uses it.
"""

from __future__ import annotations

import asyncio

import pytest

from zakcode.agent.compact import (
    CONTINUATION_NOTE,
    ELISION_MARKER,
    SUMMARY_MARKER,
    CompactionConfig,
    Compactor,
    is_summary,
)
from zakcode.messages import Message, ToolResultBlock, ToolUseBlock


async def _summarize(messages: list[Message]) -> str:
    return f"summary of {len(messages)} messages"


def _convo(n: int) -> list[Message]:
    """n simple alternating user/assistant messages."""
    out: list[Message] = []
    for i in range(n):
        if i % 2 == 0:
            out.append(Message.user(f"user {i}"))
        else:
            out.append(Message.assistant_text(f"assistant {i}"))
    return out


# ── should_compact ────────────────────────────────────────────────────────────


def test_should_compact_over_threshold() -> None:
    c = Compactor(CompactionConfig(threshold_fraction=0.8))
    msgs = _convo(4)
    assert c.should_compact(msgs, context_window=1000, count_tokens=lambda m: 801) is True
    assert c.should_compact(msgs, context_window=1000, count_tokens=lambda m: 800) is False


def test_should_compact_refuses_an_unknown_window() -> None:
    # ADR-0066: there is no fallback window. A compactor asked to size a threshold for a
    # model nobody knows the window of must say so, not run on a stand-in number.
    c = Compactor(CompactionConfig(threshold_fraction=0.5))
    with pytest.raises(ValueError, match="context window"):
        c.should_compact(_convo(2), context_window=None, count_tokens=lambda m: 60)
    with pytest.raises(ValueError, match="context window"):
        c.should_compact(_convo(2), context_window=0, count_tokens=lambda m: 60)


# ── compact: basic behavior ─────────────────────────────────────────────────────


def test_compact_preserves_recent_and_summarizes_old() -> None:
    async def scenario() -> None:
        c = Compactor(CompactionConfig(preserve_recent=4))
        msgs = _convo(10)
        result = await c.compact(msgs, summarize=_summarize)
        assert result.compacted is True
        # one summary + 4 preserved
        assert len(result.messages) == 5
        assert is_summary(result.messages[0])
        assert result.summarized_count == 6
        # the 4 preserved are the original last 4, unchanged
        assert result.messages[1:] == msgs[-4:]

    asyncio.run(scenario())


def test_summary_message_shape() -> None:
    async def scenario() -> None:
        c = Compactor(CompactionConfig(preserve_recent=2))
        result = await c.compact(_convo(6), summarize=_summarize)
        head = result.messages[0]
        assert head.role == "user" and head.written_by == "harness"
        assert head.text.startswith(SUMMARY_MARKER)
        assert CONTINUATION_NOTE.strip() in head.text
        assert "summary of 4 messages" in head.text

    asyncio.run(scenario())


def test_summary_reaches_the_provider_in_the_user_role() -> None:
    from zakcode.providers.litellm_provider import LiteLLMProvider

    async def scenario() -> None:
        c = Compactor(CompactionConfig(preserve_recent=2))
        result = await c.compact(_convo(6), summarize=_summarize)
        wire = LiteLLMProvider._translate_messages(result.messages, "the system prompt")
        carrying = [w for w in wire if SUMMARY_MARKER in str(w["content"])]
        assert [w["role"] for w in carrying] == ["user"]
        assert [w["role"] for w in wire].count("system") == 1  # only the real system prompt

    asyncio.run(scenario())


def test_a_summary_saved_as_a_system_message_is_still_recognised_and_folded() -> None:
    async def scenario() -> None:
        old = Message.system(f"{SUMMARY_MARKER}\nearlier work{CONTINUATION_NOTE}")
        assert is_summary(old)
        said = Message.user(f"{SUMMARY_MARKER}\nsaid by a person")  # no harness mark
        assert not is_summary(said)
        c = Compactor(CompactionConfig(preserve_recent=2))
        grown = [old, *_convo(6)]
        result = await c.compact(grown, summarize=_summarize)
        assert result.compacted is True
        assert [m for m in result.messages if is_summary(m)] == [result.messages[0]]
        assert result.messages[0].role == "user"

    asyncio.run(scenario())


def test_no_compaction_when_short() -> None:
    async def scenario() -> None:
        c = Compactor(CompactionConfig(preserve_recent=6))
        msgs = _convo(5)
        result = await c.compact(msgs, summarize=_summarize)
        assert result.compacted is False
        assert result.messages == msgs

    asyncio.run(scenario())


# ── tool-pair safety ─────────────────────────────────────────────────────────────


def test_never_splits_tool_pair() -> None:
    async def scenario() -> None:
        # assistant requests a tool, then a tool result follows. With a small
        # preserve_recent the naive boundary would start the tail at the tool result
        # (orphaning it); the compactor must walk back so the pair stays together.
        msgs = [
            Message.user("do a thing"),
            Message.assistant_text("calling tool"),
            Message(role="assistant", blocks=[ToolUseBlock(id="t1", name="x", input={})]),
            Message.tool_results([ToolResultBlock(tool_use_id="t1", output="ok")]),
        ]
        c = Compactor(CompactionConfig(preserve_recent=1))
        result = await c.compact(msgs, summarize=_summarize)
        assert result.compacted is True
        # the tail must NOT begin with a tool message
        assert result.messages[1].role != "tool"

    asyncio.run(scenario())


# ── idempotent re-compaction ─────────────────────────────────────────────────────


def test_recompaction_folds_prior_summary() -> None:
    async def scenario() -> None:
        c = Compactor(CompactionConfig(preserve_recent=2))
        first = await c.compact(_convo(10), summarize=_summarize)
        assert first.compacted is True
        # grow the convo, then compact again
        grown = [*first.messages, Message.user("u"), Message.assistant_text("a")]
        second = await c.compact(grown, summarize=_summarize)
        assert second.compacted is True
        # exactly one summary message, at the head (no stacking)
        summaries = [m for m in second.messages if is_summary(m)]
        assert len(summaries) == 1
        assert is_summary(second.messages[0])

    asyncio.run(scenario())


def test_lone_summary_is_not_recompacted() -> None:
    async def scenario() -> None:
        # [summary, recent...] where only the summary is "old" -> nothing new to fold.
        c = Compactor(CompactionConfig(preserve_recent=2))
        first = await c.compact(_convo(8), summarize=_summarize)
        # first.messages == [summary, m6, m7]; recompacting with preserve_recent=2
        # leaves old=[summary] only -> no-op.
        second = await c.compact(first.messages, summarize=_summarize)
        assert second.compacted is False

    asyncio.run(scenario())


# ── model-free elision (ADR-0083) ────────────────────────────────────────────────


def _tool_pair(tool_id: str, output: str) -> list[Message]:
    return [
        Message(role="assistant", blocks=[ToolUseBlock(id=tool_id, name="read", input={})]),
        Message.tool_results([ToolResultBlock(tool_use_id=tool_id, output=output)]),
    ]


def _output(message: Message) -> str:
    block = message.blocks[0]
    assert isinstance(block, ToolResultBlock)
    return block.output


def test_elide_replaces_long_old_tool_outputs_and_keeps_the_tail() -> None:
    msgs = [
        Message.user("start"),
        *_tool_pair("t1", "x" * 5000),
        *_tool_pair("t2", "short"),
        Message.user("then"),
        *_tool_pair("t3", "y" * 5000),  # in the preserved tail
    ]
    c = Compactor(CompactionConfig(preserve_recent=3))
    result = c.elide(msgs)
    assert result.compacted is True and result.summarized_count == 1
    assert _output(result.messages[2]).startswith(ELISION_MARKER)
    assert "5,000 characters dropped" in _output(result.messages[2])
    assert _output(result.messages[4]) == "short"
    assert _output(result.messages[-1]) == "y" * 5000
    assert _output(msgs[2]) == "x" * 5000  # the input list is never mutated


def test_elide_everything_reaches_the_tail_and_is_idempotent() -> None:
    msgs = [Message.user("start"), *_tool_pair("t1", "x" * 5000), *_tool_pair("t2", "y" * 5000)]
    c = Compactor(CompactionConfig(preserve_recent=2))
    everything = c.elide(msgs, keep_recent=0)
    assert everything.compacted is True and everything.summarized_count == 2
    assert _output(everything.messages[2]).startswith(ELISION_MARKER)
    assert _output(everything.messages[4]).startswith(ELISION_MARKER)
    again = c.elide(everything.messages, keep_recent=0)
    assert again.compacted is False and again.messages == everything.messages


def test_elide_reports_nothing_to_do_on_a_plain_transcript() -> None:
    msgs = _convo(4)
    result = Compactor(CompactionConfig()).elide(msgs, keep_recent=0)
    assert result.compacted is False and result.messages == msgs


# ── the kept tail's token budget (ADR-0132) ─────────────────────────────────────


def _chars_over_4(messages: list[Message]) -> int:
    """A stand-in tokenizer: one token per 4 characters of tool output, the ratio of the
    provider's rough estimate."""
    return (
        sum(
            len(block.output)
            for message in messages
            for block in message.blocks
            if isinstance(block, ToolResultBlock)
        )
        // 4
    )


def _budgeted() -> list[Message]:
    return [
        Message.user("start"),
        *_tool_pair("t1", "a" * 8000),
        *_tool_pair("t2", "b" * 8000),
        *_tool_pair("t3", "c" * 8000),
        Message.user("go on"),
        *_tool_pair("t4", "d" * 8000),
    ]


def test_compact_trims_the_kept_tail_to_its_token_budget() -> None:
    # Measured 2026-09-10 (131k window): an eight-message tail carried two
    # ~33k-token grep results through a compaction, the prompt came back down only to
    # 75k, and the session compacted again six calls later. The tail is a budget too.
    async def scenario() -> None:
        c = Compactor(CompactionConfig(preserve_recent=8))
        # A 20k window is a 5k-token budget; the tail holds four 2k-token results.
        result = await c.compact(
            _budgeted(), summarize=_summarize, context_window=20_000, count_tokens=_chars_over_4
        )
        assert result.compacted is True and result.tail_elided == 2
        tail = result.messages[1:]
        assert _chars_over_4(tail) <= 5_000
        assert _output(tail[1]).startswith(ELISION_MARKER)  # t1 — the oldest goes first
        assert _output(tail[3]).startswith(ELISION_MARKER)  # then t2
        assert _output(tail[5]) == "c" * 8000  # t3 fits once the two older are gone
        assert _output(tail[-1]) == "d" * 8000  # the newest result is never touched

    asyncio.run(scenario())


def test_the_newest_message_is_never_trimmed_even_over_budget() -> None:
    async def scenario() -> None:
        c = Compactor(CompactionConfig(preserve_recent=8))
        # A budget nothing fits: every older result is elided; the newest stays whole,
        # because at the per-call check it is the result the model has not read yet.
        result = await c.compact(
            _budgeted(), summarize=_summarize, context_window=400, count_tokens=_chars_over_4
        )
        assert result.tail_elided == 3
        assert _output(result.messages[-1]) == "d" * 8000

    asyncio.run(scenario())


def test_compact_without_a_window_keeps_the_tail_as_it_stands() -> None:
    async def scenario() -> None:
        c = Compactor(CompactionConfig(preserve_recent=8))
        msgs = _budgeted()
        result = await c.compact(msgs, summarize=_summarize)
        assert result.compacted is True and result.tail_elided == 0
        assert result.messages[1:] == msgs[1:]

    asyncio.run(scenario())


def test_elide_holds_its_kept_tail_to_the_budget_too() -> None:
    msgs = [Message.user("start"), *_tool_pair("t0", "z" * 8000), *_budgeted()[1:]]
    c = Compactor(CompactionConfig(preserve_recent=8))
    result = c.elide(msgs, context_window=20_000, count_tokens=_chars_over_4)
    assert result.compacted is True
    assert result.summarized_count == 1  # t0, in the old region
    assert result.tail_elided == 2  # t1 and t2, the oldest in the tail
    assert _output(result.messages[-1]) == "d" * 8000
