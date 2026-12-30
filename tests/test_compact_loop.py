"""Loop-level compaction hardening (ADR-0022): overflow-proof summarization, the
post-compact ``SessionStart(source="compact")`` event, and honest PreCompact triggers.

Field incident 2026-08-26 (131k local pod): an uncapped tool result pushed the session
past the window mid-turn; the reactive recovery compacted and retried — but the
summarize call itself carried the oversized history in one request (an overflow risk on
the very path that exists to fix overflows), the PreCompact payload said ``manual`` for
an automatic recovery, and no post-compact event existed for a framework to restore
serialized state (Claude Code fires ``SessionStart(source="compact")``).

The later parts each name the ADR they pin. Roughly in order: what a compaction costs, a
summary asked for again, the summary's budget and the ask that condenses it, a summarizer
with thinking off, a summary tag that never opens, a reply cut at the limit, the history
carried past the next compaction, and a summary that repeats its own lines.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from zakcode.agent.budget import IterationBudget
from zakcode.agent.compact import (
    CONTINUATION_NOTE,
    ELISION_MARKER,
    SUMMARY_MARKER,
    CompactionConfig,
    Compactor,
)
from zakcode.agent.loop import (
    _CARRIED_CLOSE,
    _CARRIED_HEAD,
    _CARRY_MIN_HEAD_WORDS,
    _CONDENSE_CLOSE,
    _CONDENSE_PROMPT,
    _FOLD_CLOSE,
    _FOLD_PROMPT,
    _MAX_FOLD_PASSES,
    _MAX_SUMMARY_SLICES,
    _POSITION_NOTE_HEAD,
    _RESTATED_FINISH,
    _SUMMARY_CLOSE,
    _SUMMARY_FAST_FAIL_RESAMPLES,
    _SUMMARY_HELD_LINE,
    _SUMMARY_ORDER,
    _SUMMARY_OUTPUT_CHARS,
    _SUMMARY_OVER_BUDGET,
    _SUMMARY_TAG_GRACE_CHARS,
    _SWITCH_OVERRIDE,
    AgentLoop,
    _carried_parts,
    _clamp_middle,
    _collect_stream,
    _collect_stream_watching_tag,
    _earlier_summary_body,
    _first_words,
    _held_to_words,
    _pack_parts,
    _shorter_budget,
    _summary_of,
    _summary_output_room,
    _summary_switched_room,
    _summary_target_words,
    _SummaryTagNotOpened,
    _with_carried,
)
from zakcode.hooks import HookEvent, LifecyclePayload
from zakcode.messages import Message, ToolResultBlock, ToolUseBlock
from zakcode.providers.base import (
    AuthError,
    Capabilities,
    ContextWindowExceeded,
    LLMResult,
    Provider,
    ProviderStreamEvent,
    QuotaExhausted,
    RateLimited,
    RequestFailed,
    StreamDone,
    StreamTextDelta,
    StreamThinkingDelta,
    StreamUsage,
)
from zakcode.providers.routing import thinking_extra_body
from zakcode.session.status_file import StatusFileWriter
from zakcode.session.store import Session
from zakcode.tools.base import ToolRegistry
from zakcode.usage import Usage


class _SummarizerProvider(Provider):
    """Canned completions; records every acomplete's messages; scriptable token counts."""

    def __init__(self, texts: list[str], *, tokens: int, window: int = 8192) -> None:
        self._texts = texts
        self._tokens = tokens
        self._window = window
        self.seen: list[list[Message]] = []

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        self.seen.append(list(messages))
        return LLMResult(text=self._texts[min(len(self.seen), len(self._texts)) - 1])

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return self._tokens

    def capabilities(self) -> Capabilities:
        return Capabilities(supports_tools=True, context_window=self._window)


def _loop(provider: Provider, tmp_path: Path, *, compactor: Compactor | None = None) -> AgentLoop:
    return AgentLoop(
        provider,
        ToolRegistry(),
        Session(cwd=str(tmp_path), model="test"),
        workspace_root=tmp_path,
        compactor=compactor,
    )


def _history(n: int) -> list[Message]:
    out: list[Message] = []
    for i in range(n):
        out.append(Message.user(f"question {i} " + "x" * 400))
        out.append(Message.assistant_text(f"answer {i} " + "y" * 400))
    return out


def test_summarize_sends_the_rendered_transcript_as_one_user_message(tmp_path: Path) -> None:
    # ADR-0082: never the raw role-tagged messages — a small model handed those continues
    # the dialogue instead of summarizing it (measured 2026-08-29, a 27B summarizer).
    provider = _SummarizerProvider(["the summary"], tokens=100)
    loop = _loop(provider, tmp_path)
    history = _history(3)
    text = asyncio.run(loop._summarize_for_compaction(history))
    assert text == "the summary"
    assert len(provider.seen) == 1
    (sent,) = provider.seen[0]
    assert sent.role == "user"
    assert sent.text.startswith("Conversation transcript to summarize")
    assert "[user]\nquestion 0" in sent.text and "[assistant]\nanswer 2" in sent.text


def test_summary_drops_the_model_s_tool_call_and_thinking_markup(tmp_path: Path) -> None:
    # The field summary: the model's own last reply, then a text-format tool call.
    leaked = (
        "<think>should I summarize?</think>Phase 3 complete. Loaded 2 tree nodes.\n"
        '<tool_call>\n<function=update_plan>\n<parameter=tasks>\n[{"title": "Step 0"}]\n'
        "</parameter>\n</function>\n</tool_call>\nUnfinished: the orchestrate loop."
    )
    provider = _SummarizerProvider([leaked], tokens=100)
    loop = _loop(provider, tmp_path)
    text = asyncio.run(loop._summarize_for_compaction(_history(2)))
    assert text == "Phase 3 complete. Loaded 2 tree nodes.\n\nUnfinished: the orchestrate loop."


def test_summary_carries_the_harness_position_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zakcode import tasks
    from zakcode.tasks import skill_pages, skill_skeleton

    # Sections this small would pack into one page (ADR-0088); a 100-char budget keeps
    # the three-page shape the position note is about.
    monkeypatch.setattr(tasks, "PAGE_BUDGET_CHARS", 100)
    a, b, c = "alpha " * 10, "beta " * 12, "gamma " * 10
    body = (
        f"# Boot\n\nintro\n\n## Step 1: Alpha\n\n{a}\n\n## Step 2: Beta\n\n{b}\n\n"
        f"## Step 3: Gamma\n\n{c}\n"
    )
    provider = _SummarizerProvider(["the summary"], tokens=100)
    loop = _loop(provider, tmp_path)
    steps = skill_skeleton(body, skill="boot")
    loop.session.task_network.insert_before(None, steps)
    steps[0].status = "done"
    loop._skill_pages["boot"] = skill_pages(body, skill="boot")
    loop._skill_pages_delivered["boot"] = {1, 2}

    text = asyncio.run(loop._summarize_for_compaction(_history(2)))

    assert text.startswith("the summary\n\nHarness position")
    assert 'current step "Step 2: Beta" (1 of 3 steps closed)' in text
    assert "/boot: on section 2 of 3 (Step 2: Beta)" in text
    assert "do not re-load the skill" in text


def test_position_note_is_empty_without_a_plan_or_pages(tmp_path: Path) -> None:
    loop = _loop(_SummarizerProvider(["s"], tokens=100), tmp_path)
    assert loop._compaction_position_note() == ""


class _BusyThenSummarizing(_SummarizerProvider):
    """Rate-limited for the first ``busy`` calls, then a canned summary — a pod with
    every slot taken (five agents on four engines, 2026-08-29)."""

    def __init__(self, busy: int) -> None:
        super().__init__(["the summary"], tokens=100)
        self._busy = busy

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        if len(self.seen) < self._busy:
            self.seen.append(list(messages))
            raise RateLimited("qwen35a-gpu2 busy", retry_after=0.0)
        return await super().acomplete(messages, system=system, tools=tools, **kw)


def test_the_summarizer_waits_out_a_rate_limit_like_the_main_call(
    tmp_path: Path, monkeypatch: Any
) -> None:
    # ADR-0083: the summarizer used to call the provider directly, so the first 429 of a
    # busy pod failed the compaction outright ("summarizer failed (RateLimited: …)").
    slept: list[float] = []

    async def no_sleep(delay: float) -> None:
        slept.append(delay)

    monkeypatch.setattr("zakcode.agent.loop.asyncio.sleep", no_sleep)
    provider = _BusyThenSummarizing(busy=2)
    loop = _loop(provider, tmp_path)
    text = asyncio.run(loop._summarize_for_compaction(_history(2)))
    assert text == "the summary"
    assert len(provider.seen) == 3 and len(slept) == 2


def test_a_streaming_turn_says_the_summarizer_is_waiting_on_a_rate_limit(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """ADR-0100. The summarizer's retry loop returns a value, so a streaming turn used
    to show NOTHING for the whole wait — measured 2026-08-29 (coordinating session): 17 minutes
    with no socket, no event and no line, before "summarizer failed" printed. The
    streaming path now runs the compaction as a task and relays each retry notice as an
    AgentStatus WHILE the task is pending — before the compaction outcome, not after."""
    seen_pending: list[bool] = []
    # The backoff sleep becomes a handshake: each retry blocks until the consumer has
    # SEEN its notice. A no-op sleep would let the whole retry loop finish inside one
    # scheduling slice — a timeline production never has (its sleeps are seconds long)
    # — and the test could not tell "relayed live" from "dumped at the end".
    consumer_saw_it = asyncio.Event()

    async def handshake_sleep(delay: float) -> None:
        consumer_saw_it.clear()
        await consumer_saw_it.wait()

    monkeypatch.setattr("zakcode.agent.loop.asyncio.sleep", handshake_sleep)
    provider = _BusyThenSummarizing(busy=2)
    provider._tokens = 100_000  # over the 8192 window -> _maybe_compact runs the summarizer
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))

    async def drive() -> tuple[list[str], str | None]:
        task = asyncio.ensure_future(loop._maybe_compact())
        notices: list[str] = []
        async for status in loop._statuses_until(task):
            seen_pending.append(not task.done())
            notices.append(status.message)
            consumer_saw_it.set()
        return notices, task.result()

    notices, note = asyncio.run(drive())
    assert len(notices) == 2 and all(
        n.startswith("provider rate-limited; retrying in") for n in notices
    )
    assert "into the 900s backoff budget" in notices[0]
    assert seen_pending == [True, True], "notices must arrive while the compaction is still running"
    assert note == "context near the window — compacted 10 → 7 messages"
    assert loop._status_sink is None, "the sink is scoped to the wait"


def test_statuses_until_cancels_a_compaction_the_turn_abandoned(tmp_path: Path) -> None:
    """A consumer that stops iterating (the turn was cancelled) must not leave the
    summarizer running against the transcript of a turn that no longer exists."""
    started = asyncio.Event()

    async def hangs() -> str:
        started.set()
        await asyncio.sleep(3600)
        return "never"

    loop = _loop(_SummarizerProvider(["s"], tokens=100), tmp_path)

    async def drive() -> bool:
        task = asyncio.ensure_future(hangs())
        gen = loop._statuses_until(task)
        pull = asyncio.ensure_future(gen.__anext__())
        await started.wait()
        pull.cancel()
        await asyncio.gather(pull, return_exceptions=True)
        await gen.aclose()
        await asyncio.sleep(0)
        return task.cancelled()

    assert asyncio.run(drive()) is True
    assert loop._status_sink is None


def test_summarize_chunks_an_oversized_history(tmp_path: Path) -> None:
    # count_tokens says the history dwarfs the 8192 window, so the raw single call is
    # off the table; the rendered text (~24k chars) splits into 8192-char slices.
    provider = _SummarizerProvider(["part summary"], tokens=100_000)
    loop = _loop(provider, tmp_path)
    text = asyncio.run(loop._summarize_for_compaction(_history(28)))
    assert len(provider.seen) >= 2
    for call in provider.seen:
        assert len(call) == 1  # each slice travels as one plain user message
        assert "Part " in call[0].text
    assert "part summary" in text


#: One slice at an 8192-token window: max(4096, int(8192 * 0.5) * 2) characters.
_SLICE = 8192
#: Prompt overhead a slice-sized call may add ("Part i of N …", the fold instruction, and
#: since ADR-0242 the closing instruction after the transcript, and since ADR-0369 its order).
_OVERHEAD = 640


class _StrictWindowProvider(_SummarizerProvider):
    """A summarizer that refuses any request over ``limit`` characters — what a window does."""

    def __init__(self, texts: list[str], *, tokens: int, window: int, limit: int) -> None:
        super().__init__(texts, tokens=tokens, window=window)
        self.limit = limit

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        if len(messages[0].text) > self.limit:
            raise ContextWindowExceeded(
                f"request ({len(messages[0].text)} chars) exceeds {self.limit}"
            )
        return await super().acomplete(messages, system=system, tools=tools, **kw)


class _ShrinkingProvider(_StrictWindowProvider):
    """Every slice summarizes to 5000 chars; each fold shrinks its input: z → y (3000), y → w
    (1000) — so the fold passes converge the way a real summarizer's do."""

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        text = messages[0].text
        if len(text) > self.limit:
            raise ContextWindowExceeded(f"request ({len(text)} chars) exceeds {self.limit}")
        self.seen.append(list(messages))
        if text.startswith("Part "):
            return LLMResult(text="z" * 5000)
        if "zzzz" in text:
            return LLMResult(text="y" * 3000)
        return LLMResult(text="w" * 1000)


def test_summarize_folds_long_part_summaries(tmp_path: Path) -> None:
    # Each part summary is over the slice budget, so the joined parts exceed it and the fold
    # produces the summary — in ADR-0183's packed form: a part over the budget is clamped and
    # every fold call fits one slice (the strict provider refuses one that does not).
    provider = _StrictWindowProvider(
        ["z" * 9000, "z" * 9000, "the folded summary"],
        tokens=100_000,
        window=8192,
        limit=_SLICE + _OVERHEAD,
    )
    loop = _loop(provider, tmp_path)
    text = asyncio.run(loop._summarize_for_compaction(_history(28)))
    assert text.startswith("the folded summary")
    assert any("Fold these part-summaries" in call[0].text for call in provider.seen)


def test_summarize_holds_an_enormous_history_to_the_slice_cap(tmp_path: Path) -> None:
    # ADR-0183: a session built on a large-window model resumed on an 8k local one used to cost
    # ceil(len / slice) summarize calls. The transcript is held to _MAX_SUMMARY_SLICES slices:
    # the first 2/3 and the last 1/3 kept around a note naming the elided middle, so both ends
    # of the conversation reach the summarizer and the note lands in the ninth slice.
    provider = _StrictWindowProvider(
        ["part summary"], tokens=10**6, window=8192, limit=_SLICE + _OVERHEAD
    )
    loop = _loop(provider, tmp_path)
    history = _history(160)
    assert len(loop._render_for_summary(history)) > _MAX_SUMMARY_SLICES * _SLICE  # the premise
    text = asyncio.run(loop._summarize_for_compaction(history))
    assert len(provider.seen) == _MAX_SUMMARY_SLICES
    assert "question 0 " in provider.seen[0][0].text
    assert "answer 159 " in provider.seen[-1][0].text
    assert [i for i, call in enumerate(provider.seen) if "transcript elided" in call[0].text] == [8]
    assert "part summary" in text


def test_summarize_fold_calls_never_exceed_one_slice(tmp_path: Path) -> None:
    # ADR-0183: the fold used to send every part-summary joined in ONE message with no size
    # check — the one request on the recovery path that could itself overflow. A join over one
    # slice budget is now folded in packed groups, each under the budget, pass by pass.
    provider = _ShrinkingProvider([], tokens=10**6, window=8192, limit=_SLICE + _OVERHEAD)
    loop = _loop(provider, tmp_path)
    text = asyncio.run(loop._summarize_for_compaction(_history(28)))
    n = sum(call[0].text.startswith("Part ") for call in provider.seen)
    assert n >= 2
    folds = [call[0].text for call in provider.seen[n:]]
    assert all(t.startswith("Fold these part-summaries") for t in folds)
    # pass 1: 5000-char parts cannot pair under 8192, one group each; pass 2: 3000-char parts
    # pack two to a group.
    assert [t.count("z" * 5000) for t in folds[:n]] == [1] * n
    assert [t.count("y" * 3000) for t in folds[n:]] == [2] * (n // 2) + [1] * (n % 2)
    assert text == "\n\n".join(["w" * 1000] * ((n + 1) // 2))


def test_summarize_clamps_when_the_fold_passes_are_spent(tmp_path: Path) -> None:
    # ADR-0183: a summarizer whose "summaries" never shrink (7000 chars back for every call)
    # cannot loop the fold: after _MAX_FOLD_PASSES the join is clamped — head, tail, a note
    # naming the loss — for one last fold that fits the slice budget.
    provider = _StrictWindowProvider(
        ["z" * 7000], tokens=10**6, window=8192, limit=_SLICE + _OVERHEAD
    )
    loop = _loop(provider, tmp_path)
    text = asyncio.run(loop._summarize_for_compaction(_history(28)))
    n = sum(call[0].text.startswith("Part ") for call in provider.seen)
    assert n >= 2
    assert len(provider.seen) == n + _MAX_FOLD_PASSES * n + 1
    last = provider.seen[-1][0].text
    assert last.startswith("Fold these part-summaries")
    assert "part-summaries elided" in last
    assert len(last) <= _SLICE + _OVERHEAD
    assert text == "z" * 7000


def test_pack_parts_keeps_every_group_under_the_budget() -> None:
    parts = ["a" * 300, "b" * 300, "c" * 500, "d" * 1200, "e" * 10]
    groups = _pack_parts(parts, 1000)
    assert [[p[0] for p in g] for g in groups] == [["a", "b"], ["c"], ["d"], ["e"]]
    assert all(len("\n\n".join(g)) <= 1000 for g in groups)
    assert "part-summary elided" in groups[2][0]  # the 1200-char part was clamped to fit


def test_clamp_middle_keeps_head_and_tail_within_budget() -> None:
    text = "H" * 600 + "M" * 600 + "T" * 600
    out = _clamp_middle(text, 900, "transcript")
    assert len(out) == 900
    assert out.startswith("H" * 600)
    assert out.endswith("T")
    assert "M" not in out
    assert "transcript elided: 1,800 characters exceed the summarizer's budget of 900" in out
    assert _clamp_middle("short", 900, "transcript") == "short"


def _lifecycle_recorder(loop: AgentLoop) -> list[LifecyclePayload]:
    captured: list[LifecyclePayload] = []

    async def record(payload: LifecyclePayload) -> None:
        captured.append(payload)

    for event in (HookEvent.PRE_COMPACT, HookEvent.SESSION_START):
        loop.hook_manager.register_lifecycle(event, record)
    return captured


def test_auto_compact_fires_pre_compact_then_session_start_compact(tmp_path: Path) -> None:
    provider = _SummarizerProvider(["summary"], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))  # 10 messages; preserve_recent=6 keeps 6
    captured = _lifecycle_recorder(loop)

    notice = asyncio.run(loop._maybe_compact())

    events = [(p.event, p.trigger, p.source) for p in captured]
    assert events == [
        (HookEvent.PRE_COMPACT, "auto", ""),
        (HookEvent.SESSION_START, "", "compact"),
    ]
    assert notice == "context near the window — compacted 10 → 7 messages"


def test_compact_now_labels_the_recovery_trigger_auto(tmp_path: Path) -> None:
    provider = _SummarizerProvider(["summary"], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))
    captured = _lifecycle_recorder(loop)

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    pre = [p for p in captured if p.event is HookEvent.PRE_COMPACT]
    post = [p for p in captured if p.event is HookEvent.SESSION_START]
    assert pre and pre[0].trigger == "auto"
    assert post and post[0].source == "compact"


def test_compact_now_default_stays_manual(tmp_path: Path) -> None:
    provider = _SummarizerProvider(["summary"], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))
    captured = _lifecycle_recorder(loop)

    assert asyncio.run(loop.compact_now()) is True
    pre = [p for p in captured if p.event is HookEvent.PRE_COMPACT]
    assert pre and pre[0].trigger == "manual"


class _Snapshots(StatusFileWriter):
    """A status file writer that records (state, call kind, call model) at every write."""

    def __init__(self) -> None:
        super().__init__()
        self.snaps: list[tuple[Any, Any, Any]] = []

    def _write(self) -> None:
        call = self._data.get("call") or {}
        self.snaps.append((self._data.get("state"), call.get("kind"), call.get("model")))
        super()._write()


def _status_writer_for(session_id: str, tmp_path: Path) -> _Snapshots:
    writer = _Snapshots()
    writer.start(session_id=session_id, workspace=str(tmp_path), model="test", build="b")
    return writer


class _ReadsTheStatusFile(_SummarizerProvider):
    """Records what the status file says at the moment each summarizer call is made."""

    def __init__(self, writer: _Snapshots, texts: list[str], *, tokens: int) -> None:
        super().__init__(texts, tokens=tokens)
        self._writer = writer
        self.at_call: list[tuple[str, str | None]] = []

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        assert self._writer._path is not None
        data = json.loads(self._writer._path.read_text(encoding="utf-8"))
        self.at_call.append((data["state"], (data["call"] or {}).get("kind")))
        return await super().acomplete(messages, system=system, tools=tools, **kw)

    def model_id(self) -> str:
        return "summary-model"


def test_a_compaction_shows_in_the_status_file_as_one_summarizer_side_call(
    tmp_path: Path,
) -> None:
    # ADR-0276: measured on a worker session, an 11-minute compaction read as "working" the
    # whole time. The summary's calls now find the file in model_call, kind summarizer, and the
    # file is back in working when it ends, with the turn's count of conversation calls as it was.
    session = Session(cwd=str(tmp_path), model="test")
    writer = _status_writer_for(session.id, tmp_path)
    provider = _ReadsTheStatusFile(writer, ["summary"], tokens=100_000)
    loop = AgentLoop(
        provider,
        ToolRegistry(),
        session,
        workspace_root=tmp_path,
        compactor=Compactor(CompactionConfig()),
    )
    loop.session.messages.extend(_history(5))
    try:
        writer.set_turn_start(session.id)  # an automatic compaction runs inside a turn
        writer.snaps.clear()
        with patch("zakcode.agent.loop._status_writer", return_value=writer):
            assert asyncio.run(loop.compact_now(trigger="auto")) is True
        assert writer._path is not None
        after = json.loads(writer._path.read_text(encoding="utf-8"))
    finally:
        writer._stop_event.set()
    assert provider.at_call == [("model_call", "summarizer")]
    assert writer.snaps == [("model_call", "summarizer", "summary-model"), ("working", None, None)]
    assert after["turn"]["model_calls"] == 0


def test_a_compaction_in_another_session_never_touches_the_status_file(tmp_path: Path) -> None:
    # A nested run compacts its own session; the top-level session's file must not move.
    provider = _SummarizerProvider(["summary"], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))
    writer = _status_writer_for("top-level-session", tmp_path)
    try:
        writer.set_turn_start("top-level-session")
        assert writer._path is not None
        before = writer._path.read_bytes()
        writer.snaps.clear()
        with patch("zakcode.agent.loop._status_writer", return_value=writer):
            assert asyncio.run(loop.compact_now(trigger="auto")) is True
        assert writer._path.read_bytes() == before
    finally:
        writer._stop_event.set()
    assert writer.snaps == []


class _ExplodingProvider(_SummarizerProvider):
    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        raise RuntimeError("summarizer down")


def test_compact_now_reports_false_when_summarization_fails(tmp_path: Path) -> None:
    provider = _ExplodingProvider([], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))
    before = list(loop.session.messages)

    assert asyncio.run(loop.compact_now(trigger="auto")) is False
    assert loop.session.messages == before  # history untouched on failure
    # ADR-0083: the failure is named, never swallowed into a bare False.
    assert loop.last_compaction == (
        "summarizer failed (RuntimeError: summarizer down) and no long tool output to elide"
    )


def _tool_pair(tool_id: str, output: str) -> list[Message]:
    return [
        Message(role="assistant", blocks=[ToolUseBlock(id=tool_id, name="read", input={})]),
        Message.tool_results([ToolResultBlock(tool_use_id=tool_id, output=output)]),
    ]


def _output(message: Message) -> str:
    block = message.blocks[0]
    assert isinstance(block, ToolResultBlock)
    return block.output


def test_the_summarizer_reads_a_long_tool_output_by_its_head_and_tail(tmp_path: Path) -> None:
    """ADR-0232. Field 2026-09-23 (three 131k P40 bodies, 11 compactions): tool outputs were
    85-95% of what the summarizer re-read, and each summarizer run took 3-8 minutes."""
    output = "HEAD" + "m" * 40_000 + "TAIL"
    history = [Message.user("start"), *_tool_pair("t1", output), *_tool_pair("t2", "short one")]
    rendered = AgentLoop._render_for_summary(history)
    assert "HEAD" in rendered and "TAIL" in rendered
    assert "m" * (_SUMMARY_OUTPUT_CHARS * 2 // 3) not in rendered
    assert "[... 38,008 characters of this output left out ...]" in rendered
    assert "short one" in rendered
    assert len(rendered) < _SUMMARY_OUTPUT_CHARS + 300


def test_clipping_the_summarizer_s_copy_leaves_the_conversation_whole(tmp_path: Path) -> None:
    """Three 20,000-character outputs overflowed one 8,192-character slice, so the summarizer
    ran once per slice; clipped, the transcript fits one call. The messages it was handed
    keep every character."""
    provider = _StrictWindowProvider(
        ["the summary"], tokens=100_000, window=8192, limit=_SLICE + _OVERHEAD
    )
    loop = _loop(provider, tmp_path)
    history = [
        Message.user("read three files"),
        *_tool_pair("t1", "a" * 20_000),
        *_tool_pair("t2", "b" * 20_000),
        *_tool_pair("t3", "c" * 20_000),
    ]
    text = asyncio.run(loop._summarize_for_compaction(history))
    assert text == "the summary"
    assert len(provider.seen) == 1
    assert [_output(history[i]) for i in (2, 4, 6)] == ["a" * 20_000, "b" * 20_000, "c" * 20_000]


def _skill_turn(name: str, body: str) -> Message:
    """A turn composed from ``/<name>``, typed or delivered by the harness: frame, then body."""
    return Message.user(
        f"<command-message>{name} is running</command-message>\n"
        f"<command-name>/{name}</command-name>\n\n{body}"
    )


def test_the_summarizer_reads_a_skill_turn_by_its_head_and_tail() -> None:
    """ADR-0238. Field 2026-09-23 (three 131k P40 bodies, 22 compactions): with tool outputs
    held (ADR-0232), a whole skill body was 67 to 81 percent of what the summarizer read
    wherever one sat in the summarized part, the 84,476-character loop skill three times on
    one worker. The same body loaded through use_skill is a tool output and was already held."""
    body = "RULES " + "s" * 40_000 + " RETURN"
    asked = "fix the parser " + "q" * 5_000
    history = [
        _skill_turn("work-loop", body),
        Message.assistant_text("on it"),
        Message.user(asked),
    ]
    rendered = AgentLoop._render_for_summary(history)
    assert "<command-name>/work-loop</command-name>" in rendered and " RETURN" in rendered
    assert "s" * (_SUMMARY_OUTPUT_CHARS * 2 // 3) not in rendered
    assert "characters of this skill's instructions left out ...]" in rendered
    assert asked in rendered  # what the operator wrote is never held
    assert history[0].text.endswith(body)  # only the summarizer's copy is clipped


def test_the_note_says_when_the_turn_s_skill_was_summarized_away(tmp_path: Path) -> None:
    """ADR-0238. On a worker session the loop skill's only copy was summarized mid-lap at three
    compactions of three, and each time the session ended its turn 7 to 19 rows later."""
    provider = _SummarizerProvider(["the summary"], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop._skill_pages["work-loop"] = None  # a whole skill is listed without pages (ADR-0192)
    loop.session.messages.extend([_skill_turn("work-loop", "step " * 6_000), *_history(5)])

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    (prompt,) = provider.seen[0]
    assert "step " * 1_000 not in prompt.text  # the body's middle never reached the summarizer
    assert (
        "- /work-loop: its instructions (30,000 characters) were in the part summarized "
        "above, so they are no longer in your context; if the skill is needed again, load it "
        "with Skill"
    ) in loop.session.messages[0].text


def test_the_note_is_silent_while_the_newest_copy_is_kept(tmp_path: Path) -> None:
    # The loop's next lap delivered the skill again, and that copy is in the kept tail.
    provider = _SummarizerProvider(["the summary"], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    lap_two = _skill_turn("work-loop", "lap two " * 3_000)
    loop.session.messages.extend(
        [_skill_turn("work-loop", "lap one " * 3_000), *_history(5), lap_two]
    )

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert "its instructions" not in loop.session.messages[0].text
    assert loop.session.messages[-1] is lap_two


def test_an_operator_only_skill_is_named_with_the_operator_s_route_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _SummarizerProvider(["the summary"], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    monkeypatch.setattr(loop, "_user_only_skills", lambda: {"start"})
    loop.session.messages.extend([_skill_turn("start", "boot " * 4_000), *_history(5)])

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert (
        "- /start: its instructions (20,000 characters) were in the part summarized above, so "
        "they are no longer in your context; only the operator can run /start again, by typing "
        "it; Skill refuses it, so do not call Skill for it"
    ) in loop.session.messages[0].text


def test_a_paged_skill_keeps_its_section_line_and_gets_no_second_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zakcode import tasks
    from zakcode.tasks import skill_pages, skill_skeleton

    monkeypatch.setattr(tasks, "PAGE_BUDGET_CHARS", 100)
    alpha, beta = "alpha " * 10, "beta " * 12
    body = f"# Boot\n\nintro\n\n## Step 1: Alpha\n\n{alpha}\n\n## Step 2: Beta\n\n{beta}\n"
    provider = _SummarizerProvider(["the summary"], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.task_network.insert_before(None, skill_skeleton(body, skill="boot"))
    loop._skill_pages["boot"] = skill_pages(body, skill="boot")
    loop._skill_pages_delivered["boot"] = {1}
    loop.session.messages.extend([_skill_turn("boot", body), *_history(5)])

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    note = loop.session.messages[0].text
    assert "- /boot: on section 1 of 2" in note
    assert "/boot: its instructions" not in note


def test_compact_now_elides_old_tool_outputs_when_the_summarizer_fails(tmp_path: Path) -> None:
    # ADR-0083: the summarizer is a model call and can fail (a busy pod, a provider error,
    # an overflow of its own); the transcript still shrinks, and the failure is named.
    provider = _ExplodingProvider([], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend([*_history(3), *_tool_pair("t1", "x" * 5000), *_history(3)])

    assert asyncio.run(loop.compact_now(trigger="auto")) is True
    assert "summarizer failed (RuntimeError: summarizer down)" in loop.last_compaction
    assert (
        "elided 1 long tool output(s) instead — compacted 14 → 14 messages" in loop.last_compaction
    )
    assert _output(loop.session.messages[7]).startswith(ELISION_MARKER)
    assert len(loop.session.messages) == 14  # nothing summarized away, nothing dropped


class _FailsOnce(_SummarizerProvider):
    """Its first ask raises ``error``; later ones are answered."""

    def __init__(self, error: Exception) -> None:
        super().__init__(["from the summarizer"], tokens=100_000)
        self.error = error

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        result = await super().acomplete(messages, system=system, tools=tools, **kw)
        if len(self.seen) == 1:
            raise self.error
        return result

    def model_id(self) -> str:
        return "cheap/x"


def _loop_with_summarizer(provider: Provider, summarizer: Provider, tmp_path: Path) -> AgentLoop:
    loop = AgentLoop(
        provider,
        ToolRegistry(),
        Session(cwd=str(tmp_path), model="test"),
        workspace_root=tmp_path,
        compactor=Compactor(CompactionConfig()),
        summarizer_provider=summarizer,
    )
    loop.session.messages.extend(_history(5))
    return loop


@pytest.mark.parametrize(
    "error",
    [RequestFailed("no such model"), AuthError("bad key"), QuotaExhausted("no credit left")],
    ids=lambda error: type(error).__name__,
)
def test_the_loops_own_model_writes_a_summary_that_the_summarizer_is_refused(
    tmp_path: Path, error: Exception
) -> None:
    # ADR-0479: an elision keeps every message, so after a failover the prompt grew past the window.
    provider = _SummarizerProvider(["from the loop's own model"], tokens=100_000)
    summarizer = _FailsOnce(error)
    loop = _loop_with_summarizer(provider, summarizer, tmp_path)
    said: list[str] = []
    loop._status_sink = said.append

    assert asyncio.run(loop.compact_now(trigger="auto")) is True
    assert "from the loop's own model" in loop.session.messages[0].text
    assert any("cheap/x refused the summary" in line for line in said)

    loop.session.messages.extend(_history(5))  # the next summary asks the summarizer first again
    assert asyncio.run(loop.compact_now(trigger="auto")) is True
    assert "from the summarizer" in loop.session.messages[0].text
    assert (len(summarizer.seen), len(provider.seen)) == (2, 1)


def test_only_a_refused_summarizer_is_stood_in_for(tmp_path: Path) -> None:
    provider = _SummarizerProvider(["unused"], tokens=100_000)
    loop = _loop_with_summarizer(provider, _FailsOnce(ContextWindowExceeded("long")), tmp_path)
    assert asyncio.run(loop.compact_now(trigger="auto")) is False
    assert "summarizer failed (ContextWindowExceeded: long)" in loop.last_compaction
    assert provider.seen == []


def test_a_refused_model_is_not_asked_for_the_same_summary_twice(tmp_path: Path) -> None:
    # Where every category names one model, the summarizer is the loop's own provider.
    provider = _FailsOnce(QuotaExhausted("no credit left"))
    loop = _loop_with_summarizer(provider, provider, tmp_path)
    assert asyncio.run(loop.compact_now(trigger="auto")) is False
    assert "summarizer failed (QuotaExhausted: no credit left)" in loop.last_compaction
    assert len(provider.seen) == 1


def test_elide_now_reaches_the_tail(tmp_path: Path) -> None:
    # The shape that killed a worker session (2026-08-29): the LAST tool result was an
    # 87 KB skill load, nothing was old enough to summarize, and every retry re-overflowed.
    provider = _SummarizerProvider(["summary"], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(
        [Message.user("load the skill"), *_tool_pair("t1", "body " * 20_000)]
    )
    captured = _lifecycle_recorder(loop)

    assert asyncio.run(loop.compact_now(trigger="auto")) is False
    assert loop.last_compaction == "nothing old enough to compact"
    assert asyncio.run(loop.elide_now(trigger="auto")) is True
    assert loop.last_compaction == "elided 1 long tool output(s) across all 3 messages"
    assert _output(loop.session.messages[2]).startswith(ELISION_MARKER)
    events = [(p.event, p.trigger, p.source) for p in captured]
    assert events[-2:] == [
        (HookEvent.PRE_COMPACT, "auto", ""),
        (HookEvent.SESSION_START, "", "compact"),
    ]


def test_maybe_compact_says_when_compaction_failed(tmp_path: Path) -> None:
    # The turn-start check used to log a warning to a logger with no handler and return
    # None — indistinguishable from "not needed" to anyone watching the session.
    provider = _ExplodingProvider([], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))
    notice = asyncio.run(loop._maybe_compact())
    assert notice == (
        "compaction failed — summarizer failed (RuntimeError: summarizer down) and no long "
        "tool output to elide; continuing with the full history"
    )


def test_auto_compact_holds_the_kept_tail_to_its_budget(tmp_path: Path) -> None:
    # ADR-0132: the loop hands the compactor the window and a token counter, so the kept
    # tail is a budget as well as a count, and the outcome names what was elided from it.
    # The counter floors the provider's estimate at 3 chars/token (the seam clamp's
    # density): three 5,000-char results are 5,000 tokens against an 8192-window budget
    # of 2,048, so the two older ones go and the newest stays whole.
    provider = _SummarizerProvider(["summary"], tokens=100)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(
        [
            *_history(3),
            *_tool_pair("t1", "x" * 5000),
            *_tool_pair("t2", "y" * 5000),
            *_tool_pair("t3", "z" * 5000),
        ]
    )

    assert asyncio.run(loop.compact_now()) is True
    assert loop.last_compaction == (
        "compacted 12 → 7 messages "
        "(2 long tool output(s) in the kept tail elided to fit its budget)"
    )
    assert _output(loop.session.messages[2]).startswith(ELISION_MARKER)
    assert _output(loop.session.messages[4]).startswith(ELISION_MARKER)
    assert _output(loop.session.messages[-1]) == "z" * 5000


# ── ADR-0241: what a compaction cost ─────────────────────────────────────────────────

#: What every call of the priced summarizer below reports.
_SUMMARY_USAGE = Usage(
    prompt_tokens=900,
    completion_tokens=100,
    total_tokens=1000,
    cost_usd=0.01,
    cache_read_tokens=300,
)


class _PricedSummarizerProvider(_SummarizerProvider):
    """A summarizer whose every call reports its usage, as a real provider's does, and
    takes ``delay`` seconds."""

    delay = 0.0

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        await asyncio.sleep(self.delay)
        result = await super().acomplete(messages, system=system, tools=tools, **kw)
        return result.model_copy(update={"usage": _SUMMARY_USAGE})


def _compaction_rows(loop: AgentLoop) -> list[dict[str, Any]]:
    return [
        e.data for e in loop._trace.of_kind("intervention") if e.data.get("kind") == "compaction"
    ]


def test_summarizer_calls_reach_the_session_and_the_budget(tmp_path: Path) -> None:
    # The plan judge and the quality gate always added their usage; the summarizer returned
    # only its text, so a compaction's calls reached neither /cost nor a cost cap.
    provider = _PricedSummarizerProvider(["summary"], tokens=100_000)
    budget = IterationBudget(100, max_cost_usd=5.0)
    loop = AgentLoop(
        provider,
        ToolRegistry(),
        Session(cwd=str(tmp_path), model="test"),
        workspace_root=tmp_path,
        compactor=Compactor(CompactionConfig()),
        budget=budget,
    )
    loop.session.messages.extend(_history(5))

    assert asyncio.run(loop.compact_now(trigger="auto")) is True
    assert len(provider.seen) == 1
    assert loop.session.cumulative_usage().total_tokens == 1000
    assert [usage.side_call for usage in loop.session.usages] == ["summarizer"]
    assert budget.tokens_spent == 1000
    assert budget.cost_spent == pytest.approx(0.01)


def test_the_compaction_row_says_what_it_cost(tmp_path: Path) -> None:
    # Measured 2026-09-23 (a 27B worker session): 355 s between the last trace row and a
    # compaction's boundary, with nothing saying whether the PreCompact hooks or the
    # summarizer took it. The row now carries both.
    provider = _PricedSummarizerProvider(["summary"], tokens=100_000)
    provider.delay = 0.05
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))

    async def serialize_state(payload: LifecyclePayload) -> None:
        await asyncio.sleep(0.05)  # a host's PreCompact hook, writing its checkpoint

    loop.hook_manager.register_lifecycle(HookEvent.PRE_COMPACT, serialize_state)

    assert asyncio.run(loop.compact_now(trigger="auto")) is True
    (row,) = _compaction_rows(loop)
    assert row["compacted"] is True
    assert row["summarizer_calls"] == 1
    assert row["summarizer_prompt_tokens"] == 900
    assert row["summarizer_cache_read_tokens"] == 300
    assert row["summarizer_completion_tokens"] == 100
    assert row["summarizer_s"] >= 0.04
    assert row["pre_compact_s"] >= 0.04


def test_every_slice_and_fold_is_counted(tmp_path: Path) -> None:
    # An oversized history is summarized in slices, then folded: every one of those calls
    # is the compaction's, and every one reaches the session.
    provider = _PricedSummarizerProvider(["part summary"], tokens=100_000)
    loop = _loop(provider, tmp_path)

    asyncio.run(loop._summarize_for_compaction(_history(28)))

    calls = len(provider.seen)
    assert calls >= 2
    assert loop._compaction_cost["summarizer_calls"] == calls
    assert loop._compaction_cost["summarizer_prompt_tokens"] == 900 * calls
    assert len(loop.session.usages) == calls


def test_a_failed_summarizer_call_still_counts_its_seconds(tmp_path: Path) -> None:
    # A summarizer that raised reported no usage, but it spent the time; a timed-out one
    # is the costliest compaction there is.
    provider = _ExplodingProvider([], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))

    assert asyncio.run(loop.compact_now(trigger="auto")) is False
    (row,) = _compaction_rows(loop)
    assert row["compacted"] is False
    assert row["summarizer_calls"] == 1
    assert row["summarizer_prompt_tokens"] == 0
    assert "summarizer_s" in row
    assert loop.session.usages == []


def test_a_model_free_elision_row_shows_no_summarizer(tmp_path: Path) -> None:
    # The keys are always present, so a missing key means an older build, never "free".
    provider = _PricedSummarizerProvider(["summary"], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(
        [Message.user("load the skill"), *_tool_pair("t1", "body " * 20_000)]
    )

    assert asyncio.run(loop.elide_now(trigger="auto")) is True
    (row,) = _compaction_rows(loop)
    assert row["summarizer_calls"] == 0
    assert row["summarizer_s"] == 0.0
    assert row["summary_chars"] == 0
    assert row["summary_tokens_estimate"] == 0
    assert provider.seen == []


def test_the_compaction_row_says_how_big_the_summary_is(tmp_path: Path) -> None:
    # Measured 2026-09-25 on three worker sessions (a 27B reasoning model): a compaction's
    # summarizer billed 3,256-9,442 completion tokens, of which the installed summary was
    # 35-45%; the rest was the model's thinking. The row now carries the summary's size, in
    # characters and in the tail budget's own token estimate, so the two are separable.
    summary = "The user asked for a word counter; the assistant wrote it and ran the tests."
    provider = _PricedSummarizerProvider([summary], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))

    assert asyncio.run(loop.compact_now(trigger="auto")) is True
    (row,) = _compaction_rows(loop)
    assert row["summary_chars"] == len(summary)
    # The double's counter is a constant, so equality with the loop's own counter is the
    # check; the real counter's ratio to characters is the provider's business.
    assert row["summary_tokens_estimate"] == loop._tail_tokens([Message.system(summary)]) > 0
    assert row["summarizer_completion_tokens"] == 100  # the billed side, still separate


def test_each_compaction_row_counts_only_its_own_calls(tmp_path: Path) -> None:
    # The record starts over at every PreCompact, so a second compaction in the same turn
    # does not inherit the first one's calls.
    provider = _PricedSummarizerProvider(["summary"], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))
    assert asyncio.run(loop.compact_now(trigger="auto")) is True
    loop.session.messages.extend(_history(4))
    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert [row["summarizer_calls"] for row in _compaction_rows(loop)] == [1, 1]


# ── ADR-0242: a summary, or asked for again ──────────────────────────────────────────


class _ScriptedSummarizer(_SummarizerProvider):
    """Answers with ``texts`` in order (the last repeats), each with a usage, and records
    each call's keyword arguments."""

    def __init__(self, texts: list[str], *, tokens: int, window: int = 8192) -> None:
        super().__init__(texts, tokens=tokens, window=window)
        self.kwargs: list[dict[str, Any]] = []

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        self.kwargs.append(kw)
        result = await super().acomplete(messages, system=system, tools=tools, **kw)
        return result.model_copy(update={"usage": _SUMMARY_USAGE})


def test_the_transcript_ends_with_the_instruction(tmp_path: Path) -> None:
    # Measured 2026-09-23 (a 27B model on the pod): 9 of 34 responses were the transcript's
    # next turn, a plan or a status line, while the instruction sat only above the transcript.
    provider = _SummarizerProvider(["<summary>summary</summary>"], tokens=100_000)
    loop = _loop(provider, tmp_path)

    asyncio.run(loop._summarize_for_compaction(_history(3)))

    (call,) = provider.seen
    text = call[0].text
    assert text.startswith("Conversation transcript to summarize")
    assert text.endswith(_SUMMARY_CLOSE.format(words=400))  # the 8k window's budget (ADR-0330)
    assert "in at most 400 words" in text
    assert text.index("answer 2") < text.index("[end of transcript]")


def test_slices_and_folds_end_with_their_instruction(tmp_path: Path) -> None:
    provider = _SummarizerProvider(["x" * 5000], tokens=100_000)
    loop = _loop(provider, tmp_path)

    asyncio.run(loop._summarize_for_compaction(_history(40)))

    slices = [c[0].text for c in provider.seen if c[0].text.startswith("Part ")]
    folds = [c[0].text for c in provider.seen if c[0].text.startswith(_FOLD_PROMPT)]
    assert len(slices) >= 2 and folds
    assert all(text.endswith(_SUMMARY_CLOSE.format(words=400)) for text in slices)
    assert all(text.endswith(_FOLD_CLOSE.format(words=400)) for text in folds)


def test_the_summary_is_read_from_its_tags(tmp_path: Path) -> None:
    provider = _SummarizerProvider(
        ["Let me think.\n<summary>The user asked for X; Y is done.</summary>\nSomething else."],
        tokens=100_000,
    )
    loop = _loop(provider, tmp_path)

    text = asyncio.run(loop._summarize_for_compaction(_history(3)))

    assert text.startswith("The user asked for X; Y is done.")
    assert "Let me think." not in text and "Something else." not in text


def test_a_transcript_turn_is_asked_for_again(tmp_path: Path) -> None:
    # The field shape: the response opened with the renderer's own role label and went on
    # as the agent. It is thrown away, and the model is asked again at the rejection-retry
    # temperature; both responses' tokens were spent, so both are counted.
    provider = _ScriptedSummarizer(
        ["[assistant]\nI will now run the tests.", "<summary>The tests were fixed.</summary>"],
        tokens=100_000,
    )
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))
    said: list[str] = []
    loop._status_sink = said.append

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == 2
    assert "temperature" not in provider.kwargs[0]
    assert provider.kwargs[1]["temperature"] == pytest.approx(0.5)
    summary = loop.session.messages[0].text
    assert "The tests were fixed." in summary and "I will now run" not in summary
    (row,) = _compaction_rows(loop)
    assert row["summarizer_calls"] == 1
    assert row["summarizer_rejected"] == 1
    assert row["summarizer_prompt_tokens"] == 1800
    assert any("opened as the transcript's next turn" in line for line in said)


def test_a_short_response_to_a_long_transcript_is_asked_for_again(tmp_path: Path) -> None:
    provider = _ScriptedSummarizer(
        [
            "Phase 0.5: pre-selection.",
            "<summary>" + "The session did real work. " * 30 + "</summary>",
        ],
        tokens=100_000,
        window=131_072,
    )
    loop = _loop(provider, tmp_path)

    text = asyncio.run(loop._summarize_for_compaction(_history(40)))

    assert len(provider.seen) == 2
    assert len(provider.seen[0][0].text) >= 20_000  # the premise: one call, over the floor
    assert text.startswith("The session did real work.")
    assert loop._compaction_cost["summarizer_rejected"] == 1


def test_a_short_summary_of_a_short_transcript_stands(tmp_path: Path) -> None:
    provider = _ScriptedSummarizer(["Fine."], tokens=100_000, window=131_072)
    loop = _loop(provider, tmp_path)

    text = asyncio.run(loop._summarize_for_compaction(_history(3)))

    assert text.startswith("Fine.")
    assert len(provider.seen) == 1


def test_an_empty_response_is_not_a_summary(tmp_path: Path) -> None:
    # A thinking model that spent its answer thinking leaves nothing once the markup goes.
    provider = _ScriptedSummarizer(
        ["<think>just thinking</think>", "<summary>A real summary.</summary>"], tokens=100_000
    )
    loop = _loop(provider, tmp_path)
    said: list[str] = []
    loop._status_sink = said.append

    text = asyncio.run(loop._summarize_for_compaction(_history(3)))

    assert text.startswith("A real summary.")
    assert loop._compaction_cost["summarizer_rejected"] == 1
    assert any("(it was empty)" in line for line in said)


def test_two_non_summaries_fall_back_to_eliding_tool_outputs(tmp_path: Path) -> None:
    # One resample, then the ADR-0083 fallback: the old tool outputs are elided and the
    # conversation's own text stays, which keeps more than a non-summary would.
    provider = _ScriptedSummarizer(["[assistant] carrying on with the work"], tokens=100_000)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend([*_history(2), *_tool_pair("t1", "x" * 6000), *_history(4)])

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == 2
    assert "SummaryNotWritten" in loop.last_compaction
    assert "opened as the transcript's next turn" in loop.last_compaction
    (row,) = _compaction_rows(loop)
    assert row["summarizer_calls"] == 1
    assert row["summarizer_rejected"] == 2


def test_a_summary_may_open_with_the_previous_summary_s_label() -> None:
    # On a re-compaction the transcript opens with the previous summary under [earlier summary]
    # (ADR-0330; [system] before it); a model that echoes the label before its summary has
    # still written one.
    summary, why = _summary_of("[earlier summary]\nThe merged summary.", 900)
    assert summary.endswith("The merged summary.") and why == ""
    summary, why = _summary_of("[system]\n[Conversation summary]\nThe merged summary.", 900)
    assert summary.endswith("The merged summary.") and why == ""
    assert _summary_of("[assistant]\nI will carry on.", 900) == (
        "",
        "it opened as the transcript's next turn",
    )


# ── ADR-0275: room to finish, and a summary cut off is asked for again ────────────────


class _CutSummarizer(_ScriptedSummarizer):
    """Ends its responses with ``finish_reasons`` in order (the last repeats), as a provider
    reports a completion the output limit stopped, and declares ``max_output``."""

    def __init__(
        self,
        texts: list[str],
        finish_reasons: list[str],
        *,
        window: int = 8192,
        max_output: int | None = None,
    ) -> None:
        super().__init__(texts, tokens=100_000, window=window)
        self._finish_reasons = finish_reasons
        self._max_output = max_output

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        result = await super().acomplete(messages, system=system, tools=tools, **kw)
        reason = self._finish_reasons[min(len(self.seen), len(self._finish_reasons)) - 1]
        return result.model_copy(update={"finish_reason": reason})

    def capabilities(self) -> Capabilities:
        return Capabilities(
            supports_tools=True, context_window=self._window, max_output=self._max_output
        )


#: What a summarizer wrote before the output limit stopped it: no closing tag, mid-sentence.
_CUT = "<summary>The session fixed the parser, then"
_WHOLE = "<summary>The session fixed the parser.</summary>"


def test_a_summary_cut_off_at_the_output_limit_is_asked_for_again(tmp_path: Path) -> None:
    # The field shape (a worker on the pod, 2026-09-24): 8,192 completion tokens, and a summary
    # that stopped mid-sentence was installed as the whole history. One with nothing to keep is
    # thrown away and asked for again (ADR-0369 keeps a cut reply's whole lines; this has none),
    # and both responses' tokens are counted, since both were spent.
    provider = _CutSummarizer([_CUT, _WHOLE], ["length", "stop"])
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))
    said: list[str] = []
    loop._status_sink = said.append

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == 2
    assert provider.kwargs[1]["temperature"] == pytest.approx(0.5)
    summary = loop.session.messages[0].text
    assert "The session fixed the parser." in summary and "parser, then" not in summary
    (row,) = _compaction_rows(loop)
    assert row["summarizer_rejected"] == 1
    assert row["summarizer_completion_tokens"] == 200
    assert any("(it was cut off at the output limit)" in line for line in said)


@pytest.mark.parametrize("reason", ["length", "max_tokens"])
def test_the_finish_reason_decides_a_cut_not_the_text(reason: str) -> None:
    # A long, tagged start is only a start when the limit ended it. The same text ended by the
    # model is a summary that forgot its closing tag, and keeps what it wrote (ADR-0242).
    text = "<summary>" + "The session did real work. " * 40
    assert _summary_of(text, 900, reason) == ("", "it was cut off at the output limit")
    summary, why = _summary_of(text, 900, "stop")
    assert summary.startswith("The session did real work.") and why == ""
    assert _summary_of(text, 900)[0] == summary


def test_two_cut_summaries_fall_back_to_eliding_tool_outputs(tmp_path: Path) -> None:
    provider = _CutSummarizer([_CUT], ["length"])
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend([*_history(2), *_tool_pair("t1", "x" * 6000), *_history(4)])

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == 2
    assert "SummaryNotWritten" in loop.last_compaction
    assert "cut off at the output limit" in loop.last_compaction
    (row,) = _compaction_rows(loop)
    assert row["summarizer_rejected"] == 2


@pytest.mark.parametrize(
    ("window", "max_output", "room"),
    [
        (131_072, None, 32_768),  # the pod: Qwen's thinking-mode budget, a quarter of the window
        (200_000, 64_000, 32_768),  # a hosted model with more: the budget, not its whole cap
        (65_536, None, 16_384),  # a quarter of the window
        (16_384, None, 8_192),  # a small window asks for no less than every call gets
        (128_000, 16_384, 16_384),  # never over a declared output cap
        (128_000, 4_096, 4_096),  # not even where that is under the floor
    ],
)
def test_the_summarizer_asks_for_room_to_think_and_finish(
    window: int, max_output: int | None, room: int
) -> None:
    assert _summary_output_room(window, max_output) == room


def test_every_summarizer_ask_carries_its_room(tmp_path: Path) -> None:
    # The limit can cut any call: the whole transcript, a slice, a fold or a resample.
    provider = _CutSummarizer(["x" * 5000], ["stop"])
    asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(_history(40)))
    slices = [c[0].text for c in provider.seen if c[0].text.startswith("Part ")]
    folds = [c[0].text for c in provider.seen if c[0].text.startswith(_FOLD_PROMPT)]
    assert len(slices) >= 2 and folds
    assert [kw.get("max_tokens") for kw in provider.kwargs] == [8_192] * len(provider.seen)

    pod = _CutSummarizer([_CUT, _WHOLE], ["length", "stop"], window=131_072)
    asyncio.run(_loop(pod, tmp_path)._summarize_for_compaction(_history(3)))
    assert [kw.get("max_tokens") for kw in pod.kwargs] == [32_768, 32_768]

    capped = _CutSummarizer([_WHOLE], ["stop"], window=131_072, max_output=4_096)
    asyncio.run(_loop(capped, tmp_path)._summarize_for_compaction(_history(3)))
    assert [kw.get("max_tokens") for kw in capped.kwargs] == [4_096]


# ── ADR-0330: a summary held to a budget, and the one before it condensed ─────────────


@pytest.mark.parametrize(
    ("window", "max_output", "words"),
    [
        (131_072, None, 3_100),  # the pod: 1/32 of the window, 4,096 tokens
        (8_192, None, 400),  # a small window gets the 512-token floor
        (1_048_576, None, 4_600),  # a long one stops at the 6,144-token ceiling
        (131_072, 4_096, 1_500),  # half the call's output room, the rest left to think
    ],
)
def test_the_summary_budget_follows_the_window_and_the_room(
    window: int, max_output: int | None, words: int
) -> None:
    assert _summary_target_words(window, _summary_output_room(window, max_output)) == words


def test_a_re_compaction_condenses_the_earlier_summary_instead_of_copying_it(
    tmp_path: Path,
) -> None:
    # Measured 2026-10-28 (a 27B model on the pod): handed the previous summary whole under
    # [system], marker and notes included, the summarizer carried it forward. One session's
    # summaries grew from 12,000 to 119,000 characters in seven hours, and one summary held
    # nine position notes, eight of them stale.
    from zakcode.tasks import skill_skeleton

    provider = _SummarizerProvider(
        ["<summary>The user asked for A; B is done.</summary>", "<summary>A is done.</summary>"],
        tokens=100,
    )
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    body = "# Boot\n\nintro\n\n## Step 1: Alpha\n\nalpha\n\n## Step 2: Beta\n\nbeta\n"
    loop.session.task_network.insert_before(None, skill_skeleton(body, skill="boot"))
    loop.session.messages.extend(_history(5))
    assert asyncio.run(loop.compact_now(trigger="auto")) is True
    installed = loop.session.messages[0].text
    assert "Harness position" in installed and "automated summary" in installed  # the premise
    loop.session.messages.extend(_history(4))
    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    second = provider.seen[1][0].text
    assert second.startswith(
        "Conversation transcript to summarize (each turn is labeled by role):\n\n"
        "[earlier summary]\nThe user asked for A; B is done.\n\n[user]\n"
    )
    assert "[system]" not in second and "[Conversation summary]" not in second
    assert "Harness position" not in second and "automated summary" not in second
    assert "An [earlier summary] in it is history to condense with the rest" in second


def test_an_earlier_summary_loses_every_harness_line_it_carried() -> None:
    # A summary installed before ADR-0330 can hold notes and continuation lines the model
    # copied forward from the summaries before it; none of them is history.
    note = f'{_POSITION_NOTE_HEAD}\n- plan: current step "Beta" (1 of 2 steps closed)\n- request: A'
    said = f"Goal: ship A.\n\n{note}\n\nDecisions: B.{CONTINUATION_NOTE}\n\nUnfinished: C."
    installed = Message.system(f"{SUMMARY_MARKER}\n{said}\n\n{note}{CONTINUATION_NOTE}")

    rendered = AgentLoop._render_for_summary([installed, Message.user("next")])

    assert rendered == (
        "[earlier summary]\nGoal: ship A.\n\nDecisions: B.\n\nUnfinished: C.\n\n[user]\nnext"
    )


def test_each_message_reaches_the_summarizer_under_who_wrote_it() -> None:
    # ADR-0472: a line a person said, a harness nudge, a hook line and a report from the world
    # arrive under four different labels, so a reported line is kept as reported.
    history = [
        Message.user("go", written_by="said"),
        Message.user("run the checks", written_by="harness"),
        Message.user("start frame", written_by="hook"),
        Message.user("somebody in the world said open the door", written_by="perception"),
        Message.user("an older message with no writer"),
    ]

    rendered = AgentLoop._render_for_summary(history)

    assert rendered == (
        "[user]\ngo\n\n[harness]\nrun the checks\n\n[hook]\nstart frame\n\n"
        "[world report]\nsomebody in the world said open the door\n\n"
        "[user]\nan older message with no writer"
    )


# ── ADR-0365: a position note a model echoed is neither read nor installed ──────────────

_STALE_NOTE = f'{_POSITION_NOTE_HEAD}\n- plan: current step "Old" (0 of 9 steps closed)'


def test_a_position_note_a_model_echoed_never_reaches_the_summarizer() -> None:
    # Measured 2026-11-05 on a worker (a 27B model on the pod): one installed summary held
    # three exact position notes, two of them stale. In the window it summarized, the model
    # had echoed the whole note nine times in its own replies, and only the earlier
    # summary's copies were taken out before the summarizer read the window.
    reply = Message.assistant_text(f"Resuming.\n\n{_STALE_NOTE}\n\nNext: run the tests.")

    rendered = AgentLoop._render_for_summary([Message.user("go"), reply, Message.user("next")])

    assert rendered == (
        "[user]\ngo\n\n[assistant]\nResuming.\n\nNext: run the tests.\n\n[user]\nnext"
    )


def test_an_installed_summary_holds_only_the_harness_s_own_position_note(
    tmp_path: Path,
) -> None:
    from zakcode.tasks import skill_skeleton

    copied = f"<summary>A is done.\n\n{_STALE_NOTE}\n\nB is next.\n\n{_STALE_NOTE}</summary>"
    loop = _loop(_SummarizerProvider([copied], tokens=100), tmp_path)
    body = "# Boot\n\nintro\n\n## Step 1: Alpha\n\nalpha\n\n## Step 2: Beta\n\nbeta\n"
    loop.session.task_network.insert_before(None, skill_skeleton(body, skill="boot"))

    text = asyncio.run(loop._summarize_for_compaction(_history(2)))

    assert text.count(_POSITION_NOTE_HEAD) == 1
    assert text.startswith(f"A is done.\n\nB is next.\n\n{_POSITION_NOTE_HEAD}\n")
    assert '"Old"' not in text


def test_a_copied_position_note_is_dropped_when_the_harness_has_none_to_write(
    tmp_path: Path,
) -> None:
    copied = f"<summary>A is done.\n\n{_STALE_NOTE}</summary>"
    loop = _loop(_SummarizerProvider([copied], tokens=100), tmp_path)
    assert loop._compaction_position_note() == ""  # the premise: nothing for the harness to say

    assert asyncio.run(loop._summarize_for_compaction(_history(2))) == "A is done."


def test_a_summary_that_was_only_a_copied_note_installs_the_harness_s_note_alone(
    tmp_path: Path,
) -> None:
    from zakcode.tasks import skill_skeleton

    loop = _loop(_SummarizerProvider([f"<summary>{_STALE_NOTE}</summary>"], tokens=100), tmp_path)
    body = "# Boot\n\nintro\n\n## Step 1: Alpha\n\nalpha\n"
    loop.session.task_network.insert_before(None, skill_skeleton(body, skill="boot"))

    text = asyncio.run(loop._summarize_for_compaction(_history(2)))

    assert text == loop._compaction_position_note()
    assert text.startswith(_POSITION_NOTE_HEAD) and '"Old"' not in text


# ── ADR-0331: a summary over its budget, condensed once on its own ───────────────────


def _words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


def test_a_summary_over_its_budget_is_condensed_once_on_its_own(tmp_path: Path) -> None:
    # Measured 2026-10-29 (a 27B model on the pod, ADR-0330's budget stated): the summarizer
    # still copied the earlier summary forward line for line, and one summary ran 5,715 words
    # against a budget of 3,100.
    long, short = _words(600), _words(300)
    provider = _SummarizerProvider(
        [f"<summary>{long}</summary>", f"<summary>{short}</summary>"], tokens=100
    )
    loop = _loop(provider, tmp_path)

    text = asyncio.run(loop._summarize_for_compaction(_history(3)))

    assert text == short
    assert len(provider.seen) == 2
    (sent,) = provider.seen[1]
    assert sent.text == _CONDENSE_PROMPT.format(said=600) + long + _CONDENSE_CLOSE.format(words=400)


def test_a_summary_within_its_slack_is_not_condensed(tmp_path: Path) -> None:
    # The 8k window's budget is 400 words; a quarter more is still a summary worth keeping.
    within = _words(round(400 * _SUMMARY_OVER_BUDGET))
    provider = _SummarizerProvider([f"<summary>{within}</summary>"], tokens=100)
    loop = _loop(provider, tmp_path)

    assert asyncio.run(loop._summarize_for_compaction(_history(3))) == within
    assert len(provider.seen) == 1


#: What a held summary adds to its words: the note of what was left out (ADR-0369).
_HELD_NOTE_WORDS = len(["[...", "1", "words", "of", "this", "summary", "left", "out", "...]"])


def _held(summary: str) -> str:
    """``summary``, over the 8k window's line, as it is installed (ADR-0369)."""
    return f"{_held_to_words(summary, 500)}\n\n{_POSITION_NOTE_HEAD}\n{_SUMMARY_HELD_LINE}"


def test_a_condensed_answer_that_is_no_shorter_leaves_the_summary_held(tmp_path: Path) -> None:
    long = _words(600)
    provider = _SummarizerProvider(
        [f"<summary>{long}</summary>", f"<summary>{_words(650)}</summary>"], tokens=100
    )
    loop = _loop(provider, tmp_path)

    assert asyncio.run(loop._summarize_for_compaction(_history(3))) == _held(long)
    assert len(provider.seen) == 2


def test_a_condensing_ask_that_writes_no_summary_leaves_the_summary_held(tmp_path: Path) -> None:
    long = _words(600)
    provider = _SummarizerProvider([f"<summary>{long}</summary>", "[user]\nnext"], tokens=100)
    loop = _loop(provider, tmp_path)

    assert asyncio.run(loop._summarize_for_compaction(_history(3))) == _held(long)
    assert len(provider.seen) == 3  # the condensing ask and its one resample (ADR-0242)


class _DownAfterTheSummary(_SummarizerProvider):
    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        if self.seen:
            raise RuntimeError("summarizer down")
        return await super().acomplete(messages, system=system, tools=tools, **kw)


def test_a_condensing_ask_that_fails_leaves_the_summary_held(tmp_path: Path) -> None:
    long = _words(600)
    provider = _DownAfterTheSummary([f"<summary>{long}</summary>"], tokens=100)
    loop = _loop(provider, tmp_path)

    assert asyncio.run(loop._summarize_for_compaction(_history(3))) == _held(long)


class _CondensesOnRequest(_SummarizerProvider):
    """Answers a condensing ask with ``condensed`` and every other ask with ``text``."""

    def __init__(self, text: str, condensed: str) -> None:
        super().__init__([text], tokens=100_000)
        self._condensed = condensed

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        result = await super().acomplete(messages, system=system, tools=tools, **kw)
        if messages[0].text.startswith(_CONDENSE_PROMPT.split("{", 1)[0]):
            return LLMResult(text=self._condensed)
        return result


def test_part_summaries_joined_over_the_budget_are_condensed_once(tmp_path: Path) -> None:
    # A join that fits one slice is installed without a fold (ADR-0183), however many words
    # its parts add up to.
    provider = _CondensesOnRequest(
        f"<summary>{_words(150)}</summary>", f"<summary>{_words(300)}</summary>"
    )
    loop = _loop(provider, tmp_path)

    text = asyncio.run(loop._summarize_for_compaction(_history(40)))

    asks = [call[0].text for call in provider.seen]
    slices = [ask for ask in asks if ask.startswith("Part ")]
    assert len(slices) >= 2 and not any(ask.startswith(_FOLD_PROMPT) for ask in asks)
    assert len(asks) == len(slices) + 1
    assert asks[-1].startswith(_CONDENSE_PROMPT.format(said=150 * len(slices)))
    assert text == _words(300)


# ── ADR-0366: thinking off, a cap the budget sets, and a resample that differs ─────────


class _SwitchableSummarizer(_CutSummarizer):
    """A route that leaves the thinking switch to the caller (a self-hosted server)."""

    def capabilities(self) -> Capabilities:
        return super().capabilities().model_copy(update={"thinking_switch": True})


class _ThinksAnyway(_SwitchableSummarizer):
    """A route that takes the switch and thinks anyway (ADR-0307 measured three gateways)."""

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        result = await super().acomplete(messages, system=system, tools=tools, **kw)
        return result.model_copy(update={"thinking": "Let me plan the summary first."})


def _sent(kwargs: dict[str, Any]) -> dict[str, Any]:
    """What one ask asked for, less the session's affinity key."""
    return {k: v for k, v in kwargs.items() if k != "prompt_cache_key"}


def _asked_words(provider: _ScriptedSummarizer, ask: int) -> str:
    """The budget the close of ask ``ask`` states, as it reads ("3,100")."""
    prompt = provider.seen[ask][0].text
    return prompt.rsplit("in at most ", 1)[1].split(" words", 1)[0]


OFF = thinking_extra_body(False)


@pytest.mark.parametrize(
    ("words", "room", "cap"),
    [
        # The pod's budget: a summary at the condensing line, 3.4 tokens a word, a quarter again.
        (3_100, 32_768, 16_469),
        (4_600, 32_768, 24_438),  # a long window's budget
        (400, 8_192, 8_192),  # a small window keeps the floor
        (1_500, 4_096, 4_096),  # never over the room the ask has with thinking on
    ],
)
def test_the_switched_cap_follows_the_budget(words: int, room: int, cap: int) -> None:
    assert _summary_switched_room(words, room) == cap


def test_the_switched_cap_holds_a_summary_at_the_condensing_line() -> None:
    # Measured 2026-11-03 (121 summaries and the calls that wrote them): 7.92 characters a word,
    # 2.32 to 2.97 characters a token. A summary at the length one is condensed past still fits.
    words = 3_100
    longest_kept = words * _SUMMARY_OVER_BUDGET * 7.92 / 2.32  # tokens, at the densest median
    assert _summary_switched_room(words, 32_768) > longest_kept


@pytest.mark.parametrize(("words", "shorter"), [(3_100, 1_600), (400, 200), (100, 100)])
def test_a_shorter_budget_is_half_rounded_to_hundreds(words: int, shorter: int) -> None:
    assert _shorter_budget(words) == shorter


def test_a_route_that_takes_the_switch_is_asked_with_thinking_off(tmp_path: Path) -> None:
    # Measured 2026-11-03 (the pod's 27B model, thinking on): 50 summarizer calls in 24 hours ran
    # to the 32,768-token cap, about 22 minutes each.
    provider = _SwitchableSummarizer([_WHOLE], ["stop"], window=131_072)

    asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(_history(3)))

    assert [_sent(kw) for kw in provider.kwargs] == [{"max_tokens": 16_469, "extra_body": OFF}]


def test_a_route_without_the_switch_keeps_its_room_and_asks_a_cut_summary_for_less(
    tmp_path: Path,
) -> None:
    provider = _CutSummarizer([_CUT, _WHOLE], ["length", "stop"], window=131_072)

    asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(_history(3)))

    assert [_sent(kw) for kw in provider.kwargs] == [
        {"max_tokens": 32_768},
        {"max_tokens": 32_768, "temperature": pytest.approx(0.5)},
    ]
    assert [_asked_words(provider, i) for i in (0, 1)] == ["3,100", "1,600"]


def test_every_ask_goes_with_thinking_off_the_condensing_one_included(tmp_path: Path) -> None:
    provider = _SwitchableSummarizer(["x" * 5000], ["stop"])
    asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(_history(40)))
    assert len(provider.kwargs) > 2  # the premise: slices and folds
    assert all(_sent(kw) == {"max_tokens": 8_192, "extra_body": OFF} for kw in provider.kwargs)

    long, short = _words(600), _words(300)
    condensed = _SwitchableSummarizer(
        [f"<summary>{long}</summary>", f"<summary>{short}</summary>"], ["stop"]
    )
    assert asyncio.run(_loop(condensed, tmp_path)._summarize_for_compaction(_history(3))) == short
    assert condensed.seen[1][0].text.startswith(_CONDENSE_PROMPT.format(said=600))
    assert _sent(condensed.kwargs[1]) == {"max_tokens": 8_192, "extra_body": OFF}


def test_a_summary_the_switched_cap_cut_off_is_asked_for_half_the_words_under_the_same_cap(
    tmp_path: Path,
) -> None:
    # The same budget is written the same way: 17 of the 50 calls that ran to the cap in the 24
    # hours to 2026-11-03T16:00Z were followed by no summary at all.
    provider = _SwitchableSummarizer([_CUT, _WHOLE], ["length", "stop"], window=131_072)
    loop = _loop(provider, tmp_path)
    said: list[str] = []
    loop._status_sink = said.append

    assert asyncio.run(loop._summarize_for_compaction(_history(3))).startswith(
        "The session fixed the parser."
    )

    assert [_sent(kw) for kw in provider.kwargs] == [
        {"max_tokens": 16_469, "extra_body": OFF},
        {"max_tokens": 16_469, "extra_body": OFF, "temperature": pytest.approx(0.5)},
    ]
    assert [_asked_words(provider, i) for i in (0, 1)] == ["3,100", "1,600"]
    assert any("cut off at the output limit); asking again for 1,600 words" in x for x in said)


def test_a_route_that_thought_anyway_is_asked_again_with_today_s_room(tmp_path: Path) -> None:
    # Thinking, not the summary, may have filled the cap: the resample gets the room it had
    # before (ADR-0275), and the same budget.
    provider = _ThinksAnyway([_CUT, _WHOLE], ["length", "stop"], window=131_072)

    asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(_history(3)))

    assert [_sent(kw) for kw in provider.kwargs] == [
        {"max_tokens": 16_469, "extra_body": OFF},
        {"max_tokens": 32_768, "extra_body": OFF, "temperature": pytest.approx(0.5)},
    ]
    assert [_asked_words(provider, i) for i in (0, 1)] == ["3,100", "3,100"]


def test_a_route_that_thought_through_the_switch_is_asked_as_configured_from_then_on(
    tmp_path: Path,
) -> None:
    # A chat template that never reads the switch thinks through it on every ask, and each cut
    # costs one more (ADR-0366): after the first, this provider is asked with today's room and
    # no switch.
    provider = _ThinksAnyway([_CUT, _WHOLE], ["length", "stop"], window=131_072)
    loop = _loop(provider, tmp_path)

    asyncio.run(loop._summarize_for_compaction(_history(3)))
    asyncio.run(loop._summarize_for_compaction(_history(3)))

    assert [_sent(kw) for kw in provider.kwargs] == [
        {"max_tokens": 16_469, "extra_body": OFF},
        {"max_tokens": 32_768, "extra_body": OFF, "temperature": pytest.approx(0.5)},
        {"max_tokens": 32_768},
    ]
    assert loop._refused_overrides[id(provider)][1] == {_SWITCH_OVERRIDE}


def test_thinking_under_the_switch_that_was_not_cut_keeps_the_switch(tmp_path: Path) -> None:
    # Only a cut costs an ask; a summary written under the cap is a summary (ADR-0366).
    provider = _ThinksAnyway([_WHOLE], ["stop"], window=131_072)
    loop = _loop(provider, tmp_path)

    asyncio.run(loop._summarize_for_compaction(_history(3)))
    asyncio.run(loop._summarize_for_compaction(_history(3)))

    assert [_sent(kw) for kw in provider.kwargs] == [{"max_tokens": 16_469, "extra_body": OFF}] * 2
    assert id(provider) not in loop._refused_overrides


def test_a_rejection_other_than_a_cut_is_asked_again_as_before(tmp_path: Path) -> None:
    # An answer that is not a summary for another reason (here, the transcript's next turn) keeps
    # its budget and its cap; only the temperature rises (ADR-0242).
    provider = _SwitchableSummarizer(["[assistant] Next I will run the tests.", _WHOLE], ["stop"])

    asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(_history(3)))

    assert [_sent(kw) for kw in provider.kwargs] == [
        {"max_tokens": 8_192, "extra_body": OFF},
        {"max_tokens": 8_192, "extra_body": OFF, "temperature": pytest.approx(0.5)},
    ]
    assert _asked_words(provider, 0) == _asked_words(provider, 1)


def test_a_summarizer_the_user_named_is_asked_as_configured(tmp_path: Path) -> None:
    provider = _SwitchableSummarizer([_WHOLE], ["stop"], window=131_072)
    loop = AgentLoop(
        _SummarizerProvider(["unused"], tokens=100),
        ToolRegistry(),
        Session(cwd=str(tmp_path), model="test"),
        workspace_root=tmp_path,
        summarizer_provider=provider,
        summarizer_thinking=True,  # a model_roles summarizer, or the setting true
    )

    asyncio.run(loop._summarize_for_compaction(_history(3)))

    assert [_sent(kw) for kw in provider.kwargs] == [{"max_tokens": 32_768}]


class _ConfiguredSwitch(_SwitchableSummarizer):
    """A route whose own body sets the switch: the operator's extra_body, sent with every call."""

    def capabilities(self) -> Capabilities:
        return super().capabilities().model_copy(update={"thinking_configured": True})


@pytest.mark.parametrize(
    ("setting", "sent"),
    [
        (None, {"max_tokens": 32_768}),  # the route's body is the operator's word
        (True, {"max_tokens": 32_768}),
        (False, {"max_tokens": 16_469, "extra_body": OFF}),  # the setting overrides it
    ],
)
def test_a_route_that_sets_the_switch_is_asked_as_configured_unless_the_setting_is_false(
    tmp_path: Path, setting: bool | None, sent: dict[str, Any]
) -> None:
    # The pod's workers send enable_thinking true with every call (2026-11-03), so their summaries
    # change only where the summarizer setting says false.
    provider = _ConfiguredSwitch([_WHOLE], ["stop"], window=131_072)
    loop = AgentLoop(
        _SummarizerProvider(["unused"], tokens=100),
        ToolRegistry(),
        Session(cwd=str(tmp_path), model="test"),
        workspace_root=tmp_path,
        summarizer_provider=provider,
        summarizer_thinking=setting,
    )

    asyncio.run(loop._summarize_for_compaction(_history(3)))

    assert [_sent(kw) for kw in provider.kwargs] == [sent]


class _RefusesTheSwitch(_SwitchableSummarizer):
    """A route that refuses a request carrying the switch and names nothing (ADR-0307)."""

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        if "extra_body" in kw:
            self.kwargs.append(kw)
            raise RequestFailed("The model returned the following errors: Validation Error")
        return await super().acomplete(messages, system=system, tools=tools, **kw)


def test_a_refused_switch_is_asked_without_and_left_off_later_asks(tmp_path: Path) -> None:
    provider = _RefusesTheSwitch([_WHOLE], ["stop"], window=131_072)
    loop = _loop(provider, tmp_path)
    said: list[str] = []
    loop._status_sink = said.append

    asyncio.run(loop._summarize_for_compaction(_history(3)))
    asyncio.run(loop._summarize_for_compaction(_history(3)))

    assert [_sent(kw) for kw in provider.kwargs] == [
        {"max_tokens": 16_469, "extra_body": OFF},
        {"max_tokens": 32_768},
        {"max_tokens": 32_768},
    ]
    assert loop._refused_overrides[id(provider)][1] == {_SWITCH_OVERRIDE}
    assert any("refused the thinking switch" in line for line in said)


# ── ADR-0376: a tag that does not open is cut early and retried cheaply ────────────────


class _TagWatchStreamProvider(_ScriptedSummarizer):
    """Yields visible text in small incremental chunks so the tag watcher can fire
    mid-stream. Whether the watcher closes the stream it cuts is pinned on its own, by
    test_the_stream_is_closed_when_the_watcher_cuts.

    Each response's text is yielded in chunks of ``chunk`` characters.  The provider
    alternates between producing responses from ``texts`` with optional ``thinking``
    prefixes and ``finish_reasons``."""

    def __init__(
        self,
        texts: list[str],
        finish_reasons: list[str] | None = None,
        *,
        thinkings: list[str] | None = None,
        chunk: int = 20,
        window: int = 8192,
    ) -> None:
        super().__init__(texts, tokens=100_000, window=window)
        self._finish_reasons = finish_reasons or ["stop"] * len(texts)
        self._thinkings = thinkings or [""] * len(texts)
        self._chunk = chunk

    async def astream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ProviderStreamEvent]:
        self.seen.append(list(messages))
        self.kwargs.append(kwargs)
        idx = min(len(self.seen), len(self._texts)) - 1
        text = self._texts[idx]
        thinking = self._thinkings[idx]
        reason = self._finish_reasons[idx]
        # Thinking first, if any.
        if thinking:
            for i in range(0, len(thinking), self._chunk):
                yield StreamThinkingDelta(text=thinking[i : i + self._chunk])
        # Then visible text.
        for i in range(0, len(text), self._chunk):
            yield StreamTextDelta(text=text[i : i + self._chunk])
        yield StreamUsage(usage=_SUMMARY_USAGE)
        yield StreamDone(finish_reason=reason)


def test_a_tag_that_never_opens_is_cut_early_and_the_resample_installs(tmp_path: Path) -> None:
    # ADR-0376: visible text past the grace without <summary> is cut early.
    no_tag = "Here is my plan for summarizing the conversation. " * (
        _SUMMARY_TAG_GRACE_CHARS // 50 + 20
    )  # past the grace, no tag
    provider = _TagWatchStreamProvider(
        [no_tag, _WHOLE],
        ["stop", "stop"],
    )
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))
    said: list[str] = []
    loop._status_sink = said.append

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == 2
    summary = loop.session.messages[0].text
    assert "The session fixed the parser." in summary
    (row,) = _compaction_rows(loop)
    assert row["summarizer_rejected"] == 1
    assert row["summarizer_fast_fail"] == 1
    assert any("had not opened its summary" in line for line in said)


def test_three_fast_fails_then_a_success_installs(tmp_path: Path) -> None:
    # Up to _SUMMARY_FAST_FAIL_RESAMPLES resamples for fast-fail rejections.
    no_tag = "No summary here. " * (_SUMMARY_TAG_GRACE_CHARS // 17 + 20)  # past the grace, no tag
    provider = _TagWatchStreamProvider(
        [no_tag, no_tag, no_tag, _WHOLE],
        ["stop", "stop", "stop", "stop"],
    )
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == 4  # 1 original + 3 resamples
    summary = loop.session.messages[0].text
    assert "The session fixed the parser." in summary
    (row,) = _compaction_rows(loop)
    assert row["summarizer_rejected"] == 3
    assert row["summarizer_fast_fail"] == 3


def test_four_fast_fails_fall_back_to_eliding_tool_outputs(tmp_path: Path) -> None:
    # _SUMMARY_FAST_FAIL_RESAMPLES is 3, so four fast-fails exhaust the budget:
    # 1 original ask + 3 resamples = 4 asks total, all fast-fail.
    no_tag = "I will now plan. " * (_SUMMARY_TAG_GRACE_CHARS // 17 + 20)  # past the grace, no tag
    provider = _TagWatchStreamProvider(
        [no_tag],  # same answer every time
        ["stop"],
    )
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend([*_history(2), *_tool_pair("t1", "x" * 6000), *_history(4)])

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == _SUMMARY_FAST_FAIL_RESAMPLES + 1  # 4
    assert "SummaryNotWritten" in loop.last_compaction
    assert "had not opened its summary" in loop.last_compaction
    (row,) = _compaction_rows(loop)
    assert row["summarizer_rejected"] == _SUMMARY_FAST_FAIL_RESAMPLES + 1
    assert row["summarizer_fast_fail"] == _SUMMARY_FAST_FAIL_RESAMPLES + 1


class _TagWatchRefusesTheSwitch(_TagWatchStreamProvider):
    """A streaming route that leaves the thinking switch to the caller and refuses a request
    carrying it, naming nothing (ADR-0307), so the ask goes again without the switch."""

    def capabilities(self) -> Capabilities:
        return super().capabilities().model_copy(update={"thinking_switch": True})

    async def astream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ProviderStreamEvent]:
        if "extra_body" in kwargs:
            self.kwargs.append(kwargs)
            raise RequestFailed("The model returned the following errors: Validation Error")
        async for event in super().astream(messages, system=system, tools=tools, **kwargs):
            yield event


def test_a_fast_fail_of_the_ask_sent_without_a_refused_switch_is_resampled(
    tmp_path: Path,
) -> None:
    # ADR-0366 sends an ask again without the thinking switch when the route refuses it. That
    # ask is watched too, and its fast-fail is resampled like any other: it does not leave the
    # summarizer for the fallback to eliding.
    no_tag = "Here is my plan for summarizing the conversation. " * (
        _SUMMARY_TAG_GRACE_CHARS // 50 + 20
    )  # past the grace, no tag
    provider = _TagWatchRefusesTheSwitch([no_tag, _WHOLE], ["stop", "stop"])
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == 2  # the ask without the switch, then its resample
    assert "The session fixed the parser." in loop.session.messages[0].text
    (row,) = _compaction_rows(loop)
    assert row["summarizer_fast_fail"] == 1
    assert loop._refused_overrides[id(provider)][1] == {_SWITCH_OVERRIDE}


def test_thinking_is_not_counted_toward_the_grace(tmp_path: Path) -> None:
    # A route that thinks on purpose must not be cut while it thinks (ADR-0366).
    # Here the thinking is twice the grace, and a short visible note comes before the tag, so
    # the first visible chunk holds no tag: counted with the thinking, it would pass the grace.
    long_thinking = "Let me reason about this summary. " * (
        2 * _SUMMARY_TAG_GRACE_CHARS // 34
    )  # twice the grace, all thinking
    provider = _TagWatchStreamProvider(
        ["A short note before it.\n" * 4 + _WHOLE],
        ["stop"],
        thinkings=[long_thinking],
    )
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == 1  # no retry, the first ask succeeded
    summary = loop.session.messages[0].text
    assert "The session fixed the parser." in summary


def test_a_preamble_under_the_grace_is_not_cut(tmp_path: Path) -> None:
    # ADR-0376: the grace is wide because the preambles of accepted replies were not measured. A
    # reply that writes a long preamble, still under the grace, then opens its tag installs on the
    # first ask.
    preamble = "Reading the conversation before writing it up. " * (
        _SUMMARY_TAG_GRACE_CHARS // 48 // 2
    )
    assert 300 < len(preamble) < _SUMMARY_TAG_GRACE_CHARS
    provider = _TagWatchStreamProvider([preamble + "\n" + _WHOLE], ["stop"])
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == 1
    summary = loop.session.messages[0].text
    assert "The session fixed the parser." in summary
    (row,) = _compaction_rows(loop)
    assert row["summarizer_fast_fail"] == 0


def test_a_tagged_cut_reply_is_still_kept_under_the_watcher(tmp_path: Path) -> None:
    # ADR-0369: a cut reply that opened its tag is kept. The watcher does not fire because
    # the tag was found.
    # The text must contain newlines and >500 chars of whole lines after the tag,
    # because _summary_of strips the unfinished last line of a cut reply and rejects
    # anything under _SUMMARY_FLOOR_CHARS. It runs past the grace, so a watcher that missed
    # the tag would have cut it.
    cut_tagged = (
        "<summary>\n"
        + "\n".join(
            f"The session made progress on the parser, fixing issue {i} in the grammar"
            for i in range(_SUMMARY_TAG_GRACE_CHARS // 60 + 10)
        )
        + "\nand then the session"
    )
    assert len(cut_tagged) > _SUMMARY_TAG_GRACE_CHARS
    provider = _TagWatchStreamProvider(
        [cut_tagged],
        ["length"],
    )
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == 1
    summary = loop.session.messages[0].text
    assert "parser" in summary
    (row,) = _compaction_rows(loop)
    assert row["summarizer_rejected"] == 0
    assert row["summarizer_fast_fail"] == 0
    assert row["summarizer_cut"] == 1


def test_the_stream_is_closed_when_the_watcher_cuts() -> None:
    # The watcher must aclose the stream so #862's HTTP-response close fires.
    closed = False

    async def _events() -> AsyncIterator[ProviderStreamEvent]:
        nonlocal closed
        try:
            # Visible text past the grace, no tag.
            yield StreamTextDelta(text="x" * (_SUMMARY_TAG_GRACE_CHARS + 100))
            yield StreamUsage(usage=Usage())
            yield StreamDone(finish_reason="stop")
        finally:
            # The generator's cleanup: if aclose was called, GeneratorExit is raised
            # and we land here.
            closed = True

    async def run() -> None:
        events = _events()
        with pytest.raises(_SummaryTagNotOpened):
            await _collect_stream_watching_tag(events)
        # Read inside the loop and while the generator is still referenced: asyncio.run closes
        # any async generator left open when its loop shuts down, which would set the flag
        # whether or not the watcher closed the stream itself.
        assert closed is True

    asyncio.run(run())


# ── ADR-0369: a cut reply is kept, and nothing installed runs past the line ─────────────


def _lines(n: int) -> str:
    """``n`` lines of ten words each, the shape of a summary."""
    return "\n".join(" ".join(f"l{i}w{j}" for j in range(10)) for i in range(n))


def _cut_reply(n: int) -> str:
    """A reply the limit stopped: ``n`` whole lines and an unfinished one."""
    return f"<summary>{_lines(n)}\nand then the session"


def _body(summary: str) -> str:
    """A finished summary without its position note."""
    return summary.partition(_POSITION_NOTE_HEAD)[0].strip()


def test_a_cut_reply_keeps_its_whole_lines() -> None:
    assert _summary_of(_cut_reply(20), 900, "length") == (_lines(20), "")


@pytest.mark.parametrize("source_chars", [900, 20_000, 400_000])
def test_a_cut_reply_with_too_little_left_is_no_summary_whatever_the_request(
    source_chars: int,
) -> None:
    # Two lines of a summary are not one, though a finished short summary of a short request is.
    assert _summary_of(_cut_reply(2), source_chars, "length") == (
        "",
        "it was cut off at the output limit",
    )


def test_a_cut_reply_that_never_opened_its_tags_is_no_summary() -> None:
    # A first-person plan or the transcript's next turn runs to the limit as easily as a summary
    # does (ADR-0242), and it has no tag to tell them apart by.
    reply = _cut_reply(20).removeprefix("<summary>")
    assert _summary_of(reply, 900, "length") == ("", "it was cut off at the output limit")


def test_a_reply_cut_at_the_limit_is_installed_on_the_first_ask_held_to_its_line(
    tmp_path: Path,
) -> None:
    # Measured 2026-11-06 on a self-hosted pod: two asks cut at the limit installed nothing, each
    # 9 to 22 minutes of an engine, and the compaction fell back to eliding tool outputs.
    provider = _CutSummarizer([_cut_reply(80)], ["length"])
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))
    said: list[str] = []
    loop._status_sink = said.append

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == 1
    summary = loop.session.messages[0].text
    assert "l49w9" in summary and "l50w0" not in summary  # 50 lines of ten words: the 500-word line
    assert "and then the session" not in summary
    assert _SUMMARY_HELD_LINE in summary
    assert "SummaryNotWritten" not in loop.last_compaction
    (row,) = _compaction_rows(loop)
    assert row["summarizer_cut"] == 1
    assert row["summarizer_rejected"] == 0
    assert any("cut off at the output limit; keeping 500 words of it" in line for line in said)


def test_a_cut_reply_under_the_line_is_kept_whole_and_not_condensed(tmp_path: Path) -> None:
    provider = _CutSummarizer([_cut_reply(30)], ["length"])

    text = asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(_history(3)))

    assert len(provider.seen) == 1
    assert _body(text) == _lines(30)
    assert text.endswith(_SUMMARY_HELD_LINE)


def test_a_condensing_ask_cut_at_the_limit_is_kept(tmp_path: Path) -> None:
    # The 94k and 72k summaries of 2026-11-06: a summary over its line, and a condensing ask cut
    # twice, so the summary stood at full size and the next compaction started from it.
    finished = f"<summary>{_lines(60)}</summary>"
    provider = _CutSummarizer([finished, _cut_reply(80)], ["stop", "length"])

    text = asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(_history(3)))

    assert len(provider.seen) == 2
    assert _body(text) == _lines(50)
    assert text.endswith(_SUMMARY_HELD_LINE)


def test_part_summaries_cut_at_the_limit_end_at_the_line(tmp_path: Path) -> None:
    provider = _CutSummarizer([_cut_reply(30)], ["length"])

    text = asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(_history(40)))

    assert any(call[0].text.startswith("Part ") for call in provider.seen)
    assert len(_body(text).split()) <= 500 + _HELD_NOTE_WORDS
    assert text.endswith(_SUMMARY_HELD_LINE)


def test_a_condensed_answer_still_over_the_line_is_held_to_it(tmp_path: Path) -> None:
    # A condensed answer can be shorter and still long: 4,752 words against 3,875 on 2026-11-06.
    provider = _SummarizerProvider(
        [f"<summary>{_words(800)}</summary>", f"<summary>{_words(600)}</summary>"], tokens=100
    )

    text = asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(_history(3)))

    assert _body(text) == _held_to_words(_words(600), 500)
    assert text.endswith(_SUMMARY_HELD_LINE)


def test_a_summary_at_its_line_is_not_marked_held(tmp_path: Path) -> None:
    provider = _SummarizerProvider([f"<summary>{_words(500)}</summary>"], tokens=100)

    text = asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(_history(3)))

    assert text == _words(500)


@pytest.mark.parametrize("position", ["", "\n- plan: every step closed"])
def test_the_note_that_a_summary_was_cut_is_not_carried_into_the_next_one(position: str) -> None:
    note = f"{_POSITION_NOTE_HEAD}{position}\n{_SUMMARY_HELD_LINE}"
    assert _earlier_summary_body(f"{_lines(3)}\n\n{note}") == _lines(3)


@pytest.mark.parametrize("close", [_SUMMARY_CLOSE, _FOLD_CLOSE, _CONDENSE_CLOSE])
def test_every_close_asks_for_the_unfinished_work_before_the_history(close: str) -> None:
    stated = close.format(words=3_100)
    assert _SUMMARY_ORDER in stated
    assert "3,100 words" in stated
    assert stated.index("Unfinished work") < stated.index("Older history")


def test_a_route_that_thought_and_still_wrote_a_summary_keeps_the_switch(tmp_path: Path) -> None:
    # Only a cut with nothing to keep costs a second ask, so only that one teaches the provider.
    provider = _ThinksAnyway([_cut_reply(60)], ["length"], window=131_072)
    loop = _loop(provider, tmp_path)

    asyncio.run(loop._summarize_for_compaction(_history(3)))

    assert [_sent(kw) for kw in provider.kwargs] == [{"max_tokens": 16_469, "extra_body": OFF}]
    assert id(provider) not in loop._refused_overrides


@pytest.mark.parametrize(
    ("text", "words", "kept"),
    [
        ("a b\nc d\ne f", 4, "a b\nc d"),  # the line end falls on the limit
        ("a b\nc d\ne f", 3, "a b"),  # the limit falls inside a line
        ("a b c d", 3, "a b c"),  # a single line has no line end to fall back on
        ("a b", 3, "a b"),
    ],
)
def test_first_words_ends_on_a_whole_line_where_one_fits(text: str, words: int, kept: str) -> None:
    assert _first_words(text, words) == kept


def test_a_held_summary_keeps_its_start_and_its_end_and_says_what_it_left_out() -> None:
    held = _held_to_words(_words(600), 300)

    assert held.startswith(_words(200))
    assert held.endswith(" ".join(f"w{i}" for i in range(500, 600)))
    assert "[... 300 words of this summary left out ...]" in held
    assert len(held.split()) == 300 + _HELD_NOTE_WORDS


# ── ADR-0370: the harness carries a summary's history past the next compaction ─────────

_HEAD = " ".join(f"s{i}" for i in range(_CARRY_MIN_HEAD_WORDS))


def _headed(history: str, *, heading: str = "## Older history", head: str = _HEAD) -> str:
    return f"<summary>## Current goal and state\n{head}\n\n{heading}\n{history}</summary>"


def _carrying(body: str, *, turns: int = 3) -> list[Message]:
    """A transcript that opens with an installed summary of ``body``."""
    return [Message.system(f"{SUMMARY_MARKER}\n{body}{CONTINUATION_NOTE}"), *_history(turns)]


@pytest.mark.parametrize(
    "heading",
    [
        "## Older history\n",  # the shape of 9 of the 14 measured
        "**Older history:**\n",
        "**Older history:** ",  # with its text on the same line
        "Older history:\n",
        "### Recent history\n",
        "4. Older history\n",
        "- **Older history**\n",
        "__Older history__\n",
    ],
)
def test_a_summary_splits_at_its_history_heading_however_it_is_marked_up(heading: str) -> None:
    body = f"{_HEAD}\n\n{heading}read a.py at line 3\nfound b"

    assert _carried_parts(body) == (_HEAD, "read a.py at line 3\nfound b", "")


@pytest.mark.parametrize(
    "body",
    [
        _HEAD,  # no heading: 3 of the 17 measured on builds that asked for one
        f"Older history\n{_HEAD}",  # nothing above it
        f"Current goal; Older history\n{_HEAD}",  # the headings listed on one line
        f"{_words(_CARRY_MIN_HEAD_WORDS - 1)}\nOlder history\n{_HEAD}",  # an outline, not a summary
    ],
)
def test_a_summary_with_no_usable_heading_is_read_whole(body: str) -> None:
    assert _carried_parts(body) == (body, "", "")


def test_a_summary_with_enough_above_its_heading_splits() -> None:
    head = _words(_CARRY_MIN_HEAD_WORDS)

    assert _carried_parts(f"{head}\nOlder history\nx") == (head, "x", "")


def test_what_the_harness_carried_is_never_the_summarizer_s() -> None:
    assert _carried_parts(f"{_HEAD}\n\n{_CARRIED_HEAD}\nolder") == (_HEAD, "", "older")
    assert _carried_parts(f"{_HEAD}\n\nOlder history\nnew\n\n{_CARRIED_HEAD}\nolder") == (
        _HEAD,
        "new",
        "older",
    )


def test_the_carried_close_asks_for_the_order_with_recent_history_last() -> None:
    assert _SUMMARY_ORDER.replace("Older history", "Recent history") in _CARRIED_CLOSE
    assert "Older history" not in _CARRIED_CLOSE


def test_carried_history_goes_after_the_summary_and_loses_its_oldest_end() -> None:
    carried = "\n".join(f"line{i} a b c d" for i in range(40))  # 200 words, newest first

    whole = _with_carried(_words(100), carried, 150)

    assert whole.startswith(f"{_words(100)}\n\n{_CARRIED_HEAD}\nline0 a b c d\n")
    assert len(whole.split()) <= 150
    assert "line30" not in whole
    assert whole.endswith(" d")  # on a whole line


def test_carried_history_with_room_to_spare_stands_whole() -> None:
    assert _with_carried("state", "history", 100) == f"state\n\n{_CARRIED_HEAD}\nhistory"


@pytest.mark.parametrize(("carried", "line"), [("", 100), ("history", 1)])
def test_a_summary_with_nothing_to_carry_or_no_room_stands_alone(carried: str, line: int) -> None:
    assert _with_carried("state", carried, line) == "state"


def test_a_re_compaction_is_spared_the_history_and_the_harness_keeps_it_verbatim(
    tmp_path: Path,
) -> None:
    # Measured 2026-11-06 on a self-hosted pod: Older history ran to 89 percent of a summary, up to
    # 100 percent copied from the summary before, so a 10-minute summarizer call wrote back what it
    # had been handed and two of them added nothing about their window.
    from zakcode.tasks import skill_skeleton

    second = (
        "<summary>## Current goal and state\nnew state\n\n## Recent history\nread b.py</summary>"
    )
    provider = _SummarizerProvider([_headed("read a.py at line 3"), second], tokens=100)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    body = "# Boot\n\nintro\n\n## Step 1: Alpha\n\nalpha\n\n## Step 2: Beta\n\nbeta\n"
    loop.session.task_network.insert_before(None, skill_skeleton(body, skill="boot"))
    loop.session.messages.extend(_history(5))
    assert asyncio.run(loop.compact_now(trigger="auto")) is True
    loop.session.messages.extend(_history(4))
    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    prompt = provider.seen[1][0].text
    assert f"[earlier summary]\n## Current goal and state\n{_HEAD}\n\n[user]\n" in prompt
    assert "read a.py" not in prompt
    assert prompt.endswith(_CARRIED_CLOSE.format(words=300))  # 2/3 of the budget of 400
    installed = loop.session.messages[0].text
    assert (
        f"## Recent history\nread b.py\n\n{_CARRIED_HEAD}\nread a.py at line 3\n\n"
        f"{_POSITION_NOTE_HEAD}"
    ) in installed
    assert installed.count(_POSITION_NOTE_HEAD) == 1


def test_each_compaction_s_history_goes_ahead_of_the_one_before(tmp_path: Path) -> None:
    replies = [
        _headed("first window"),
        _headed("second window", heading="## Recent history"),
        _headed("third window", heading="## Recent history"),
    ]
    provider = _SummarizerProvider(replies, tokens=100)
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    for _ in range(3):
        loop.session.messages.extend(_history(5))
        assert asyncio.run(loop.compact_now(trigger="auto")) is True

    installed = loop.session.messages[0].text
    assert f"third window\n\n{_CARRIED_HEAD}\nsecond window\n\nfirst window" in installed
    third = provider.seen[2][0].text
    assert "first window" not in third and "second window" not in third
    assert _CARRIED_HEAD not in third


def test_a_first_compaction_is_asked_as_it_always_was(tmp_path: Path) -> None:
    provider = _SummarizerProvider([_headed("read a.py")], tokens=100)

    text = asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(_history(3)))

    assert provider.seen[0][0].text.endswith(_SUMMARY_CLOSE.format(words=400))
    assert _CARRIED_HEAD not in text


def test_an_earlier_summary_with_no_heading_is_read_whole_and_asked_as_it_always_was(
    tmp_path: Path,
) -> None:
    provider = _SummarizerProvider([f"<summary>{_words(40)}</summary>"], tokens=100)
    messages = _carrying("The user asked for A; B is done.")

    text = asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(messages))

    prompt = provider.seen[0][0].text
    assert "[earlier summary]\nThe user asked for A; B is done.\n\n[user]\n" in prompt
    assert prompt.endswith(_SUMMARY_CLOSE.format(words=400))
    assert _CARRIED_HEAD not in text


def test_an_unheaded_summary_still_keeps_what_the_harness_carried(tmp_path: Path) -> None:
    # The model is not asked to leave out a history it can see, so the budget and the close stay.
    provider = _SummarizerProvider([f"<summary>{_words(40)}</summary>"], tokens=100)
    messages = _carrying(f"No heading here.\n\n{_CARRIED_HEAD}\nread a.py")

    text = asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(messages))

    prompt = provider.seen[0][0].text
    assert "No heading here." in prompt and "read a.py" not in prompt
    assert prompt.endswith(_SUMMARY_CLOSE.format(words=400))
    assert _body(text) == f"{_words(40)}\n\n{_CARRIED_HEAD}\nread a.py"


def test_a_cut_reply_keeps_the_carried_history_and_says_it_was_cut(tmp_path: Path) -> None:
    provider = _CutSummarizer([_cut_reply(30)], ["length"])
    messages = _carrying(f"{_HEAD}\n\n## Older history\nread a.py")

    text = asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(messages))

    assert _body(text) == f"{_lines(30)}\n\n{_CARRIED_HEAD}\nread a.py"
    assert text.endswith(_SUMMARY_HELD_LINE)


def test_a_summary_over_the_line_is_condensed_and_the_history_fits_what_is_left(
    tmp_path: Path,
) -> None:
    # The condensing line is the budget's own, not the smaller ask's, and the whole stays under it.
    provider = _CondensesOnRequest(
        f"<summary>{_words(600)}</summary>", f"<summary>{_words(450)}</summary>"
    )
    history = "\n".join(f"line{i} a b c d" for i in range(40))
    messages = _carrying(f"{_HEAD}\n\n## Older history\n{history}")

    text = asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(messages))

    asks = [call[0].text for call in provider.seen]
    assert asks[1].startswith(_CONDENSE_PROMPT.format(said=600))
    assert asks[1].endswith(_CONDENSE_CLOSE.format(words=300))
    body = _body(text)
    assert body.startswith(f"{_words(450)}\n\n{_CARRIED_HEAD}\nline0 a b c d")
    assert "line7 " not in body
    assert len(body.split()) <= 500


def test_part_summaries_get_the_carried_history_once_after_the_join(tmp_path: Path) -> None:
    provider = _SummarizerProvider([f"<summary>{_words(20)}</summary>"], tokens=100)
    messages = _carrying(f"{_HEAD}\n\n## Older history\nread a.py", turns=40)

    text = asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(messages))

    parts = [call[0].text for call in provider.seen]
    assert len(parts) >= 2 and all(ask.startswith("Part ") for ask in parts)
    assert all(ask.endswith(_CARRIED_CLOSE.format(words=300)) for ask in parts)
    assert "read a.py" not in "".join(parts)
    assert text.count(_CARRIED_HEAD) == 1
    assert _body(text).endswith(f"{_CARRIED_HEAD}\nread a.py")


# ── ADR-0370 after review: which line is the heading, which copy is the harness's, and the cap ──


@pytest.mark.parametrize(
    "line",
    [
        "> Older history",  # a blockquote
        "    Older history",  # indented four spaces: code, not a heading
        "- Recent history of the repo shows 3 failed runs",  # a bullet in prose
        "| Older history | 3 runs |",  # a table row
        "Older history was short this time.",  # a sentence
    ],
)
def test_a_line_that_only_mentions_history_is_not_its_heading(line: str) -> None:
    # Split there, the sections under it would be carried and never brought up to date.
    body = f"{_HEAD}\n{line}\n\n## Unfinished work\nfix c.py"

    assert _carried_parts(body) == (body, "", "")


@pytest.mark.parametrize(
    "first", ["* read a.py at line 3", "**a.py** read", "_a.py_ read", "# a.py", ": a.py read"]
)
def test_a_history_s_first_line_keeps_its_markup(first: str) -> None:
    body = f"{_HEAD}\n\n## Older history\n{first}\nfound b"

    assert _carried_parts(body) == (_HEAD, f"{first}\nfound b", "")


@pytest.mark.parametrize(("above", "splits"), [(99, False), (100, True)])
def test_a_history_heading_needs_a_hundred_words_above_it(above: int, splits: bool) -> None:
    body = f"{_words(above)}\n\n## Older history\nread a.py"

    assert _carried_parts(body)[1] == ("read a.py" if splits else "")


def test_a_summary_with_two_history_sections_splits_at_the_first() -> None:
    body = f"{_HEAD}\n\n## Recent history\nread b.py\n\n## Older history\nread a.py"

    assert _carried_parts(body) == (_HEAD, "read b.py\n\n## Older history\nread a.py", "")


def test_a_join_of_part_summaries_splits_at_its_last_part_s_history() -> None:
    first = f"## Current goal and state\n{_HEAD}\n\n## Older history\nread a.py"
    last = "## Current goal and state\nnext: fix c.py\n\n## Older history\nread b.py"

    assert _carried_parts(f"{first}\n\n{last}") == (
        f"{first}\n\n## Current goal and state\nnext: fix c.py",
        "read b.py",
        "",
    )


class _PartSummaries(_SummarizerProvider):
    """Answers each slice of a transcript with a headed summary of that part, and every other ask
    with ``texts``."""

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        result = await super().acomplete(messages, system=system, tools=tools, **kw)
        ask = messages[0].text
        if not ask.startswith("Part "):
            return result
        part = ask.removeprefix("Part ").split(" ", 1)[0]
        return LLMResult(text=_headed(f"read part{part}.py", head=f"{_HEAD} next: part {part}"))


def test_the_next_summarizer_reads_every_part_s_state_from_a_join(tmp_path: Path) -> None:
    # A sliced transcript whose part-summaries fit one slice is installed as their join (ADR-0183),
    # one set of headings per part. Split at the first part's history, the later parts' state and
    # next step went into the carried history, which nothing brings up to date.
    provider = _PartSummaries([f"<summary>{_words(20)}</summary>"], tokens=100)
    loop = _loop(provider, tmp_path)

    joined = asyncio.run(loop._summarize_for_compaction(_history(16)))
    parts = len(provider.seen)
    assert all(call[0].text.startswith("Part ") for call in provider.seen)  # no fold, no condensing
    assert parts >= 2 and joined.count("## Current goal and state") == parts
    asyncio.run(loop._summarize_for_compaction(_carrying(_body(joined))))

    prompt = provider.seen[-1][0].text
    assert all(f"next: part {i}\n" in prompt for i in range(1, parts + 1))
    assert f"read part{parts}.py" not in prompt
    assert prompt.endswith(_CARRIED_CLOSE.format(words=300))


def test_a_reply_that_quotes_the_harness_line_installs_one_copy_of_it(tmp_path: Path) -> None:
    # Models quote the harness's notes. With a second copy installed, the next compaction split at
    # the quote: the state after it was carried as history and never brought up to date.
    quoted = (
        f"<summary>## Current goal and state\n{_HEAD}\n\n{_CARRIED_HEAD}\nmore state\n\n"
        "## Recent history\nread b.py</summary>"
    )
    provider = _SummarizerProvider([quoted], tokens=100)
    messages = _carrying(f"{_HEAD}\n\n## Older history\nread a.py")

    text = _body(asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(messages)))

    assert text.count(_CARRIED_HEAD) == 1
    assert text.endswith(f"read b.py\n\n{_CARRIED_HEAD}\nread a.py")
    current, spared, carried = _carried_parts(text)
    assert "more state" in current and (spared, carried) == ("read b.py", "read a.py")


def test_the_harness_line_is_found_by_its_last_copy() -> None:
    # A summary installed by a build that kept a quoted copy holds two; the harness wrote the last.
    body = (
        f"{_HEAD}\n\n{_CARRIED_HEAD}\nmore state\n\n## Older history\nnew\n\n{_CARRIED_HEAD}\nold"
    )

    assert _carried_parts(body) == (f"{_HEAD}\n\n{_CARRIED_HEAD}\nmore state", "new", "old")


def test_the_harness_line_says_what_the_harness_does_with_the_history() -> None:
    # What a resumed model reads about the block under it: the order and the cut pinned above.
    assert _CARRIED_HEAD == (
        "[Older history, kept by the harness, newest first; the oldest goes when the summary "
        "reaches its length limit]"
    )


def test_a_re_compaction_spared_its_history_keeps_the_condensing_line_s_cap(
    tmp_path: Path,
) -> None:
    # The reply is held to the budget's line (ADR-0369), not to the smaller ask's, so its cap is
    # the line's (ADR-0366). Sized from the 2,100-word ask, it was 11,156 tokens, under the
    # 13,175 the 3,875-word line takes at 3.4 tokens a word.
    provider = _SwitchableSummarizer([_WHOLE], ["stop"], window=131_072)
    messages = _carrying(f"{_HEAD}\n\n## Older history\nread a.py")

    asyncio.run(_loop(provider, tmp_path)._summarize_for_compaction(messages))

    assert _asked_words(provider, 0) == "2,100"
    assert [_sent(kw) for kw in provider.kwargs] == [{"max_tokens": 16_469, "extra_body": OFF}]


def test_carried_history_never_holds_a_second_copy_of_the_harness_line() -> None:
    # A copy quoted inside a summary's own history is spared with it and carried on.
    whole = _with_carried("state", f"new\n\n{_CARRIED_HEAD}\nold", 100)

    assert whole.count(_CARRIED_HEAD) == 1
    assert whole.startswith(f"state\n\n{_CARRIED_HEAD}\nnew")


# ── ADR-0389: a summary that begins writing its own lines again is closed there ─────────


def _restating(lines: int, block: int, times: int) -> str:
    """A summarizer reply that writes ``lines`` distinct lines, then its first ``block`` lines
    again ``times`` times over, and closes its tag."""
    one = [f"- step {i}: the session changed parser_{i}.py and ran its tests" for i in range(lines)]
    return "<summary>\n" + "\n".join(one + one[:block] * times) + "\n</summary>"


class _FinishingStreamProvider(_TagWatchStreamProvider):
    """Records, per stream, whether it ran to its done event or was closed before it."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.finished: list[bool] = []

    async def astream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ProviderStreamEvent]:
        self.finished.append(False)
        async for event in super().astream(messages, system=system, tools=tools, **kwargs):
            if isinstance(event, StreamDone):
                self.finished[-1] = True
            yield event


def test_a_summary_that_restates_itself_is_closed_and_kept_up_to_the_repeat(
    tmp_path: Path,
) -> None:
    # Measured 2026-11-17 on ten worker sessions: 41 of 86 installed summaries repeated five or
    # more of their own lines, blocks of 9 to 54 lines written again until the close or the cap.
    provider = _FinishingStreamProvider([_restating(20, 9, 6)], ["stop"])
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))
    said: list[str] = []
    loop._status_sink = said.append

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == 1
    assert provider.finished == [False]  # closed at the repeat, not streamed to its end
    summary = loop.session.messages[0].text
    body = _body(summary)
    assert body.count("parser_0.py") == 1  # every line once
    assert "parser_19.py" in body  # through the last line written before the repeat
    assert _SUMMARY_HELD_LINE in summary
    (row,) = _compaction_rows(loop)
    assert row["summarizer_restated"] == 1
    assert row["summarizer_rejected"] == 0
    assert row["summarizer_cut"] == 0
    assert any("began repeating its own lines; keeping the" in line for line in said)


def test_a_reply_that_restates_itself_before_its_summary_is_asked_again(tmp_path: Path) -> None:
    # Three lines and then the same three again: too little before the repeat to install.
    provider = _FinishingStreamProvider([_restating(3, 3, 6), _WHOLE], ["stop", "stop"])
    loop = _loop(provider, tmp_path, compactor=Compactor(CompactionConfig()))
    loop.session.messages.extend(_history(5))

    assert asyncio.run(loop.compact_now(trigger="auto")) is True

    assert len(provider.seen) == 2
    assert provider.finished == [False, True]
    assert "The session fixed the parser." in loop.session.messages[0].text
    (row,) = _compaction_rows(loop)
    assert row["summarizer_restated"] == 1
    assert row["summarizer_rejected"] == 1


@pytest.mark.parametrize("collect", [_collect_stream, _collect_stream_watching_tag])
def test_restated_lines_close_the_stream_where_the_run_began(collect: Any) -> None:
    reply = _restating(20, 9, 6)
    closed = False

    async def _events() -> AsyncIterator[ProviderStreamEvent]:
        nonlocal closed
        try:
            for i in range(0, len(reply), 16):
                yield StreamTextDelta(text=reply[i : i + 16])
            yield StreamUsage(usage=Usage())
            yield StreamDone(finish_reason="stop")
        finally:
            closed = True

    async def run() -> LLMResult:
        result: LLMResult = await collect(_events())
        # Read while the generator is still referenced, as in
        # test_the_stream_is_closed_when_the_watcher_cuts.
        assert closed is True
        return result

    result = asyncio.run(run())
    assert result.finish_reason == _RESTATED_FINISH
    assert result.text == reply[: reply.index("- step 0:", reply.index("- step 19:"))]


def test_a_restated_reply_keeps_every_line_it_wrote_before_the_repeat() -> None:
    # The watcher closes a reply where a line starts, so unlike a cut reply nothing is dropped.
    assert _summary_of(f"<summary>{_lines(20)}\n", 900, _RESTATED_FINISH) == (_lines(20), "")


def test_a_restated_reply_with_no_tag_or_too_little_is_no_summary() -> None:
    reason = "it began repeating itself before it had written a summary"
    assert _summary_of(f"{_lines(20)}\n", 900, _RESTATED_FINISH) == ("", reason)
    assert _summary_of(f"<summary>{_lines(2)}\n", 900, _RESTATED_FINISH) == ("", reason)
