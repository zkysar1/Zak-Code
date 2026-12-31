"""A compaction asks for the summary behind the conversation the provider still holds (ADR-0495).

Written out as a transcript, the part to summarize is a text the provider has never seen, and it is
paid for in full. The calls of the turn have just read the same messages from the prompt cache, so
asked for as the next message of the conversation the summary costs a fraction. These tests pin when
that is done, what goes out, and that whatever goes wrong with it ends in the transcript the loop
has always sent.

Hermetic: a scripted provider that keeps a prompt cache and prices, a tmp workspace. The tests of
the wire and the prices read litellm's own builders and price map; nothing is sent.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest

import zakcode
import zakcode.agent.loop as loop_mod
from zakcode.agent.compact import SUMMARY_MARKER, CompactionConfig, Compactor
from zakcode.agent.held_prefix import HELD_SECONDS, SentCall, held_prefix
from zakcode.agent.loop import (
    _CARRIED_HEAD,
    _MAX_INTERRUPT_RETRIES,
    _SUMMARY_HELD_LINE,
    _SUMMARY_OUTPUT_FLOOR,
    AgentLoop,
)
from zakcode.config import Settings
from zakcode.events import AgentStatus
from zakcode.hooks import HookManager
from zakcode.messages import Message
from zakcode.providers.base import (
    Capabilities,
    ContextWindowExceeded,
    LLMResult,
    ModelOutputRejected,
    Provider,
    ProviderStreamEvent,
    RateLimited,
    RequestFailed,
    StreamDone,
    StreamTextDelta,
    StreamToolCallDelta,
    StreamUsage,
    TimedOut,
    ToolCall,
)
from zakcode.providers.litellm_provider import LiteLLMProvider, _history_end
from zakcode.providers.text_tools import TextToolCallingProvider
from zakcode.session.store import Session
from zakcode.tools.base import Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec
from zakcode.usage import Usage

WINDOW = 163_840
FULL, READ = 2e-6, 1e-7  # USD for a prompt token, and for one read from the cache
STATE = "Current goal and state: the book is being read, page by page. " * 12
SUMMARY = f"<summary>{STATE}\n\nUnfinished work and next step: the page after this one.</summary>"
ASKS = "inside <summary></summary>"


@dataclasses.dataclass
class _Request:
    """One request as the provider got it, and what it read of it from its cache."""

    kind: str  # "main", "place" (the summary, behind the conversation) or "transcript"
    messages: list[Message]
    system: str | None
    tools: Any
    kwargs: dict[str, Any]
    tokens: int = 0
    read: int = 0


def _pieces(system: str | None, tools: Any, messages: list[Message]) -> list[str]:
    drop = {"ends_history", "created_at"}
    return [f"{system}{json.dumps(tools)}", *(m.model_dump_json(exclude=drop) for m in messages)]


def _tokens(pieces: list[str]) -> int:
    return sum(len(p) // 4 + 1 for p in pieces)


class _Hosted(Provider):
    """A hosted model as the loop sees one: a window, prices and a prompt cache. It reads a request
    from the cache as far as one before it is its beginning, up to where that one's stored
    conversation ended, as the breakpoint of ADR-0385 has it."""

    def __init__(self, main: Callable[[int], LLMResult]) -> None:
        self.main = main
        self.summaries: list[Any] = [SUMMARY]  # per summary ask: a text, a result, an exception,
        # or a function that gives one
        self.requests: list[_Request] = []
        self.held: list[list[str]] = []
        self.caches = True
        self.prices: tuple[float, float] | None = (FULL, READ)
        self.window = WINDOW
        self.switch = False  # whether the thinking switch reaches this model as written
        self.whole = False  # whether it reads an earlier request only as a whole, its end included
        self.share: float | None = None  # what of a summary's prompt is read, whatever is held

    def _answer(
        self, messages: list[Message], system: str | None, tools: Any, kwargs: dict[str, Any]
    ) -> LLMResult:
        asked = messages[-1].role == "user" and ASKS in messages[-1].text
        kind = "main" if not asked else "place" if len(messages) > 1 else "transcript"
        pieces = _pieces(system, tools, messages)
        request = _Request(kind, messages, system, tools, kwargs, _tokens(pieces))
        self.requests.append(request)
        if kind == "main":
            answer: Any = self.main(len(self.kinds("main")))
        else:
            answer = self.summaries.pop(0) if len(self.summaries) > 1 else self.summaries[0]
            answer = answer() if callable(answer) else answer
        ends = max(
            (i for i, m in enumerate(messages) if m.role != "user" or m.ends_history), default=-1
        )
        if self.caches:
            best = max((e for e in self.held if pieces[: len(e)] == e), key=len, default=[])
            request.read = _tokens(best) if best else 0
            self.held.append(pieces if self.whole else pieces[: ends + 2])
        if isinstance(answer, Exception):
            raise answer  # the prompt was read all the same, and it is held
        if kind == "place" and self.share is not None:
            request.read = int(self.share * request.tokens)
        result = answer if isinstance(answer, LLMResult) else LLMResult(text=answer)
        usage = Usage(
            prompt_tokens=request.tokens,
            cache_read_tokens=request.read,
            completion_tokens=100,
            cost_usd=self.prompt_cost(request.tokens, cached=request.read) or 0.0,
        )
        return result.model_copy(update={"usage": usage})

    def kinds(self, *kinds: str) -> list[_Request]:
        return [r for r in self.requests if r.kind in kinds]

    @property
    def asks(self) -> list[str]:
        """The summary asks, in order."""
        return [r.kind for r in self.kinds("place", "transcript")]

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        return self._answer(messages, system, tools, kw)

    async def astream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: Any = None,
        response_format: dict[str, Any] | None = None,
        **kw: Any,
    ) -> AsyncIterator[ProviderStreamEvent]:
        result = self._answer(messages, system, tools, kw)
        if result.text:
            yield StreamTextDelta(text=result.text)
        for i, call in enumerate(result.tool_calls):
            args = json.dumps(call.arguments)
            yield StreamToolCallDelta(index=i, id=call.id, name=call.name, arguments_delta=args)
        yield StreamUsage(usage=result.usage)
        yield StreamDone(finish_reason=result.finish_reason or "stop")

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return _tokens(_pieces(system, None, messages))

    def prompt_cost(self, tokens: int, *, cached: int = 0) -> float | None:
        if self.prices is None:
            return None
        return (tokens - cached) * self.prices[0] + cached * self.prices[1]

    def capabilities(self) -> Capabilities:
        return Capabilities(
            supports_tools=True, context_window=self.window, thinking_switch=self.switch
        )


def _words(seed: int, n: int) -> str:
    """A page whose words differ from every other page's: a run of the same text is a poll."""
    return " ".join(f"{chr(97 + (seed * 7 + i) % 26)}{chr(97 + i % 26)}{seed}" for i in range(n))


class _Page(Tool):
    spec = ToolSpec(name="page", description="Turns to the next page.")

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(output=f"page {args['n']}: {_words(int(args['n']), 4_000)}")


def _reads(pages: int, after: int = 0) -> Callable[[int], LLMResult]:
    """A turn that reads the ``pages`` pages ``after`` that one, saying something about each, and
    then is done."""

    def script(n: int) -> LLMResult:
        if n > pages:
            return LLMResult(text="The book is read.")
        page = after + n
        call = ToolCall(id=f"c{page}", name="page", arguments={"n": page})
        return LLMResult(text=f"On page {page - 1}: {_words(page + 500, 300)}", tool_calls=[call])

    return script


def _loop(provider: Provider, tmp_path: Path, *, summarizer: Provider | None = None) -> AgentLoop:
    registry = ToolRegistry()
    registry.register(_Page())
    return AgentLoop(
        provider,
        registry,
        Session(cwd=str(tmp_path), model="test"),
        workspace_root=tmp_path,
        max_iterations=80,
        compactor=Compactor(CompactionConfig()),
        summarizer_provider=summarizer,
    )


def _after_a_turn(tmp_path: Path, pages: int = 10, **kw: Any) -> tuple[AgentLoop, _Hosted]:
    """A loop whose last turn read ``pages`` pages a moment ago, and its provider."""
    provider = _Hosted(_reads(pages))
    loop = _loop(provider, tmp_path, **kw)
    loop.run_turn("read the book")
    assert len(provider.kinds("main")) == pages + 1 and provider.asks == []
    return loop, provider


def _compact(loop: AgentLoop) -> str:
    """One compaction; the summary it installed."""
    assert asyncio.run(loop.compact_now(trigger="auto")) is True
    first = loop.session.messages[0].text
    assert first.startswith(SUMMARY_MARKER)
    return first


def _turn(loop: AgentLoop, stream: bool) -> None:
    """One turn, through the buffered twin or the streaming one."""

    async def run() -> None:
        if stream:
            async for _ in loop.astream_turn("read the book"):
                pass
        else:
            await loop.arun_turn("read the book")

    asyncio.run(run())


def _again(loop: AgentLoop, provider: _Hosted, pages: int = 10) -> None:
    """One more turn of the same kind, so that a compaction has something to do. It reads pages of
    its own: the provider would still hold a turn that is the same as an earlier one."""
    before = len(provider.kinds("main"))
    script = _reads(pages, after=before)
    provider.main = lambda n: script(n - before)
    loop.run_turn("read on")


def _trace(loop: AgentLoop) -> list[tuple[str, dict[str, Any]]]:
    """The trace rows of the loop from here on, as (kind, data)."""
    rows: list[tuple[str, dict[str, Any]]] = []
    real = loop._note

    def note(kind: str, detail: str = "", /, **data: Any) -> None:
        rows.append((kind, {"detail": detail, **data}))
        real(kind, detail, **data)

    loop._note = note  # type: ignore[method-assign]
    return rows


def _missed(rows: list[tuple[str, dict[str, Any]]]) -> list[str]:
    """What the trace says of the asks behind the conversation that did not pay."""
    return [data["detail"] for _, data in rows if data.get("kind") == "summary_in_place_missed"]


# ── what goes out ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("stream", [False, True])
def test_a_full_window_is_summarized_behind_the_conversation(tmp_path: Path, stream: bool) -> None:
    # Both twins remember what they sent: a turn runs into the threshold, and the summary is asked
    # for with the very messages, instructions, tools and cache key of the calls before it.
    provider = _Hosted(_reads(40))
    loop = _loop(provider, tmp_path)
    _turn(loop, stream)
    assert set(provider.asks) == {"place"}  # every compaction of the turn
    at = provider.requests.index(provider.kinds("place")[0])
    asked, call = provider.requests[at], provider.requests[at - 1]
    assert call.kind == "main"
    sent = _pieces(asked.system, asked.tools, asked.messages[:-1])
    assert sent == _pieces(call.system, call.tools, call.messages)[: len(sent)]
    assert asked.kwargs["prompt_cache_key"] == call.kwargs["prompt_cache_key"]
    assert "extra_body" not in asked.kwargs and "temperature" not in asked.kwargs
    assert asked.messages[-1].written_by == "harness"
    assert asked.read > 0.9 * asked.tokens
    assert loop.session.messages[0].text.startswith(f"{SUMMARY_MARKER}\n{STATE.strip()}")
    # It is accounted for as the side call it is, the ask and its price.
    rows = [u for u in loop.session.usages if u.side_call == "summarizer"]
    assert [u.cache_read_tokens for u in rows] == [r.read for r in provider.kinds("place")]


def test_only_what_the_compaction_folds_away_is_summarized(tmp_path: Path) -> None:
    # The newest messages are kept as they are; the ask ends where they begin.
    loop, provider = _after_a_turn(tmp_path)
    before = list(loop.session.messages)
    _compact(loop)
    kept = loop.session.messages[1:]
    (asked,) = provider.kinds("place")
    assert kept and [m.text for m in before[-len(kept) :]] == [m.text for m in kept]
    texts = [m.text for m in asked.messages[:-1]]
    assert texts == [m.text for m in before[: len(before) - len(kept)]]


def test_the_ask_says_that_it_is_no_step_of_the_work(tmp_path: Path) -> None:
    loop, provider = _after_a_turn(tmp_path)
    _compact(loop)
    ask = provider.kinds("place")[0].messages[-1].text
    assert ask.startswith("[harness]")
    for said in (
        "is about to be replaced by a summary",
        "do not call a tool",
        "Go through all of it from its beginning",
        "what people said and what they were told",
        "Older history",
    ):
        assert said in ask, said
    # The budget is the one a transcript is given.
    _again(loop, provider)
    provider.prices = None
    _compact(loop)
    transcript = provider.kinds("transcript")[0].messages[-1].text
    budget = re.compile(r"in at most ([\d,]+) words")
    assert budget.findall(ask) == budget.findall(transcript) != []


def test_thinking_is_left_as_the_calls_before_had_it(tmp_path: Path) -> None:
    # A transcript's ask switches it off where the switch reaches the model (ADR-0366). Behind the
    # conversation that makes another request, and nothing of it would be read from the cache.
    loop, provider = _after_a_turn(tmp_path)
    provider.switch = True
    _compact(loop)
    _again(loop, provider)
    provider.prices = None
    _compact(loop)
    place, transcript = provider.kinds("place", "transcript")
    assert (place.kind, transcript.kind) == ("place", "transcript")
    assert "extra_body" not in place.kwargs and "extra_body" in transcript.kwargs


def test_the_row_of_the_compaction_says_how_it_was_asked(tmp_path: Path) -> None:
    loop, provider = _after_a_turn(tmp_path)
    rows = _trace(loop)
    _compact(loop)
    _again(loop, provider)
    provider.prices = None
    _compact(loop)
    first, second = [data for _, data in rows if data.get("kind") == "compaction"]
    assert first["summarizer_in_place"] == 1 and first["summarizer_calls"] == 1
    assert second["summarizer_in_place"] == 0 and second["summarizer_calls"] == 1


# ── when it is a transcript, as before ──────────────────────────────────────────


def _no_price(loop: AgentLoop, provider: _Hosted) -> None:
    provider.prices = None


def _no_discount(loop: AgentLoop, provider: _Hosted) -> None:
    provider.prices = (FULL, FULL)


def _minutes_later(loop: AgentLoop, provider: _Hosted) -> None:
    old = [dataclasses.replace(c, started=c.started - HELD_SECONDS) for c in loop._sent_calls]
    loop._sent_calls.clear()
    loop._sent_calls.extend(old)


def _nothing_read(loop: AgentLoop, provider: _Hosted) -> None:
    calls = [dataclasses.replace(c, read_tokens=0) for c in loop._sent_calls]
    loop._sent_calls.clear()
    loop._sent_calls.extend(calls)


def _another_model(loop: AgentLoop, provider: _Hosted) -> None:
    # What a failover or a route change does: the calls went to the model before this one.
    other = _Hosted(provider.main)
    other.requests, other.summaries = provider.requests, provider.summaries
    loop.provider = loop._summarizer_provider = other


@pytest.mark.parametrize(
    "change", [_no_price, _no_discount, _minutes_later, _nothing_read, _another_model]
)
def test_without_a_gain_it_is_a_transcript(tmp_path: Path, change: Callable[..., None]) -> None:
    loop, provider = _after_a_turn(tmp_path)
    change(loop, provider)
    text = _compact(loop)
    assert provider.asks == ["transcript"]
    assert STATE.strip() in text
    (asked,) = provider.kinds("transcript")
    assert len(asked.messages) == 1 and asked.tools is None


def test_the_same_turn_is_asked_about_in_place(tmp_path: Path) -> None:
    # The control of the test above: with nothing changed, the same turn is.
    loop, provider = _after_a_turn(tmp_path)
    _compact(loop)
    assert provider.asks == ["place"]


def test_it_has_to_fit_the_window_beside_its_answer(tmp_path: Path) -> None:
    loop, provider = _after_a_turn(tmp_path)
    old, transcript = loop.session.messages[:-4], "a word " * 60_000

    def place(window: int) -> Any:
        return loop._place_for_summary(old, provider, transcript, "the ask", window)

    found = place(WINDOW)
    assert found is not None
    behind = [*found.messages[found.sent :], Message.user("the ask")]
    needed = found.prompt_tokens + loop._tail_tokens(behind) + _SUMMARY_OUTPUT_FLOOR
    # A twentieth of the window stays free, for what the count of the newest messages gets wrong.
    assert place(int(needed / 0.95) + 2) is not None
    assert place(int(needed / 0.95) - 2) is None


def test_a_summarizer_of_its_own_gets_a_transcript(tmp_path: Path) -> None:
    # It never saw the conversation: nothing of it is in that model's cache.
    side = _Hosted(_reads(0))
    loop, main = _after_a_turn(tmp_path, summarizer=side)
    _compact(loop)
    assert side.asks == ["transcript"] and main.asks == []


def test_what_was_sent_before_a_compaction_is_forgotten(tmp_path: Path) -> None:
    loop, provider = _after_a_turn(tmp_path)
    assert loop._sent_calls
    _compact(loop)
    assert not loop._sent_calls


@pytest.mark.parametrize("stream", [False, True])
def test_a_call_with_a_body_of_its_own_is_not_remembered(tmp_path: Path, stream: bool) -> None:
    # An answer that was all reasoning is asked for again with thinking switched off (ADR-0056).
    # That one is another request to the provider's cache.
    provider = _Hosted(
        lambda n: LLMResult(text="", finish_reason="length") if n == 1 else _reads(3)(n - 1)
    )
    loop = _loop(provider, tmp_path)
    _turn(loop, stream)
    calls = provider.kinds("main")
    assert ["extra_body" in call.kwargs for call in calls] == [False, True, False, False, False]
    kept = [call.tokens for call in calls if "extra_body" not in call.kwargs]
    assert [call.prompt_tokens for call in loop._sent_calls] == kept


@pytest.mark.parametrize("stream", [False, True])
def test_a_call_that_read_its_own_first_try_proves_nothing(tmp_path: Path, stream: bool) -> None:
    # This provider reads an earlier request only as a whole, and each call ends in a reminder of
    # its own, so it holds nothing of the conversation. But every call is refused once and sent
    # again, and then it is read back whole: its first try is held.
    pages = _reads(10)
    provider = _Hosted(
        lambda n: ModelOutputRejected("the call did not parse") if n % 2 else pages(n // 2)
    )
    provider.whole = True
    loop = _loop(provider, tmp_path)
    loop.hook_manager = HookManager(context=[lambda call: f"This is round {call.iteration}."])
    _turn(loop, stream)
    first, again = provider.kinds("main")[-2:]
    assert (first.read, again.read) == (0, again.tokens)
    assert [c.read_tokens for c in loop._sent_calls] == [c.prompt_tokens for c in loop._sent_calls]
    rows = _trace(loop)
    assert STATE.strip() in _compact(loop)
    assert provider.asks == ["transcript"] and not _missed(rows)


class _Clock:
    """The real clock, plus what the test says has gone by."""

    def __init__(self) -> None:
        self.gone = 0.0
        self._real = time.monotonic

    def __call__(self) -> float:
        return self._real() + self.gone


@pytest.mark.parametrize("stream", [False, True])
def test_the_minutes_count_from_when_a_call_went_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    # The provider read its cache when the call came in, and not when the answer was written.
    clock = _Clock()
    monkeypatch.setattr(loop_mod.time, "monotonic", clock)

    def slowly(n: int) -> LLMResult:
        clock.gone += 60.0
        return _reads(3)(n)

    loop = _loop(_Hosted(slowly), tmp_path)
    _turn(loop, stream)
    assert len(loop._sent_calls) == 4
    # A second under the minute: a sum on the machine's own clock is not exact.
    assert 59.0 <= clock() - loop._sent_calls[-1].started < 90.0


# ── what the provider's reports prove ───────────────────────────────────────────


HISTORY = [Message.user(f"message {i}") for i in range(12)]
MODEL = object()


def _call(n: int, started: float, read: int | None = None, **kw: Any) -> SentCall:
    """A call that carried ``n`` messages, and read what one with two less had sent of them."""
    fields: dict[str, Any] = {
        "provider": MODEL,
        "history": HISTORY[:n],
        "system": "s",
        "tools": [{"name": "page"}],
        "started": started,
        "prompt_tokens": 100 * n,
        "read_tokens": max(0, 100 * n - 210) if read is None else read,
    }
    return SentCall(**{**fields, **kw})


def test_the_call_after_says_what_is_held_of_the_one_before() -> None:
    calls = [_call(4, 10.0), _call(6, 20.0), _call(8, 30.0, read=580), _call(10, 40.0)]
    place = held_prefix(calls, MODEL, HISTORY[6], 50.0)  # the kept tail begins at message 7
    assert place is not None
    # Message 6 is the last one asked about. The call that ended before it carried six messages,
    # and the one after that call read this much of them.
    assert place.messages == HISTORY[:7] and place.sent == 6
    assert (place.prompt_tokens, place.read_tokens) == (600, 580)
    assert place.until == 30.0 + HELD_SECONDS
    # A call that ended exactly at the last message counts too.
    place = held_prefix(calls, MODEL, HISTORY[7], 50.0)
    assert place is not None and (place.sent, place.read_tokens) == (8, 790)


def test_the_newest_calls_that_prove_it_are_the_ones_asked() -> None:
    calls = [_call(n, float(n)) for n in (2, 4, 6, 8)]
    place = held_prefix(calls, MODEL, HISTORY[7], 9.0)
    assert place is not None and place.sent == 6


#: What makes a call another request to the cache, each on its own.
OTHERS: list[dict[str, Any]] = [{"system": "t"}, {"tools": None}, {"provider": object()}]


@pytest.mark.parametrize(
    ("calls", "last"),
    [
        ([], 6),
        ([_call(8, 40.0)], 6),  # nothing came after it to say what is held
        ([_call(9, 30.0), _call(10, 40.0)], 6),  # both ended behind the part to summarize
        ([_call(6, 30.0), _call(6, 40.0)], 5),  # the same request again: it read itself
        *[([_call(6, 30.0, **other), _call(8, 40.0)], 6) for other in OTHERS],
        *[([_call(6, 20.0), _call(8, 30.0, **other), _call(10, 40.0)], 6) for other in OTHERS],
        ([_call(6, 30.0, history=[Message.user("other"), *HISTORY[1:6]]), _call(8, 40.0)], 6),
    ],
)
def test_nothing_is_counted_on_that_the_reports_do_not_show(
    calls: list[SentCall], last: int
) -> None:
    assert held_prefix(calls, MODEL, HISTORY[last], 50.0) is None


def test_a_read_longer_than_the_call_before_is_of_something_else() -> None:
    # The call after was refused and sent again, and it read its own first try. The calls before
    # that still say what is held of theirs, for as long as they do.
    calls = [_call(4, 10.0), _call(6, 20.0), _call(8, 30.0, read=601)]
    place = held_prefix(calls, MODEL, HISTORY[6], 50.0)
    assert place is not None
    assert (place.sent, place.read_tokens, place.until) == (4, 390, 20.0 + HELD_SECONDS)
    assert held_prefix(calls[1:], MODEL, HISTORY[6], 50.0) is None
    # All that the call before sent, to its last token, is still that call.
    calls[2] = _call(8, 30.0, read=600)
    place = held_prefix(calls, MODEL, HISTORY[6], 50.0)
    assert place is not None and (place.sent, place.read_tokens) == (6, 600)


def test_a_call_that_went_to_another_model_since_takes_nothing_away() -> None:
    # A failover of the newest call: the model before still holds what it was sent.
    calls = [_call(6, 20.0), _call(8, 30.0), _call(10, 40.0, provider=object())]
    place = held_prefix(calls, MODEL, HISTORY[6], 50.0)
    assert place is not None and place.sent == 6


def test_a_message_is_the_same_when_it_says_the_same() -> None:
    # A request carries a copy of a message where the harness hides a part of it, a new one in
    # every call (ADR-0400).
    copies = [message.model_copy() for message in HISTORY[:6]]
    place = held_prefix([_call(6, 30.0, history=copies), _call(8, 40.0)], MODEL, HISTORY[6], 50.0)
    assert place is not None and place.sent == 6


def test_the_last_message_is_that_very_one() -> None:
    # What the conversation says twice is still cut where the compaction cut it.
    history = [*HISTORY[:9], HISTORY[6].model_copy()]
    calls = [_call(6, 30.0), _call(10, 40.0, read=590, history=history)]
    place = held_prefix(calls, MODEL, HISTORY[6], 50.0)
    assert place is not None and place.messages == HISTORY[:7]


def test_a_newer_request_with_other_instructions_ends_what_is_held() -> None:
    calls = [_call(4, 10.0), _call(6, 20.0), _call(8, 30.0), _call(10, 40.0, system="t")]
    assert held_prefix(calls, MODEL, HISTORY[6], 50.0) is None


def test_what_is_held_is_counted_on_for_four_minutes() -> None:
    assert HELD_SECONDS == 4 * 60  # a hosted cache keeps an entry for five at the least
    calls = [_call(6, 0.0), _call(8, 100.0)]
    assert held_prefix(calls, MODEL, HISTORY[6], 100.0 + HELD_SECONDS) is not None
    assert held_prefix(calls, MODEL, HISTORY[6], 100.1 + HELD_SECONDS) is None
    # From the call that read it: one that went out since read more than this, or something else.
    calls.append(_call(10, 300.0))
    assert held_prefix(calls, MODEL, HISTORY[6], 100.0 + HELD_SECONDS) is not None
    assert held_prefix(calls, MODEL, HISTORY[6], 100.1 + HELD_SECONDS) is None


def test_a_message_that_was_not_sent_cannot_be_the_last_one() -> None:
    assert held_prefix([_call(4, 1.0), _call(6, 2.0)], MODEL, HISTORY[9], 3.0) is None


# ── whatever goes wrong ends in the transcript ──────────────────────────────────


CALL = ToolCall(id="x", name="page", arguments={"n": 99})
PROSE = "The next page is about the sea, and I will go on reading it now. "


@pytest.mark.parametrize(
    ("answer", "why"),
    [
        (LLMResult(text="", tool_calls=[CALL]), "it was empty"),
        (LLMResult(text="Turning to the next page.", tool_calls=[CALL]), "not inside its tags"),
        (PROSE * 20, "not inside its tags"),
        (PROSE * 60, "had not opened its summary"),  # so long that it is not heard out (ADR-0376)
        ("", "it was empty"),
        ("<summary></summary>", "it was empty"),
        ("<summary>All is well.</summary>", "12 characters for"),
        (ContextWindowExceeded("the prompt is too long"), "ContextWindowExceeded: the prompt"),
        (RequestFailed("no such thing"), "RequestFailed: no such thing"),
    ],
)
def test_an_answer_that_is_no_summary_is_asked_for_in_a_transcript(
    tmp_path: Path, answer: Any, why: str
) -> None:
    loop, provider = _after_a_turn(tmp_path)
    provider.summaries = [answer, SUMMARY]
    rows = _trace(loop)
    text = _compact(loop)
    assert provider.asks == ["place", "transcript"]  # asked there once, not again
    assert STATE.strip() in text
    (said,) = _missed(rows)
    assert "did not pay" in said and why in said


@pytest.mark.parametrize("times", [1, 1 + _MAX_INTERRUPT_RETRIES])
def test_an_answer_the_provider_refuses_is_sampled_again_as_everywhere(
    tmp_path: Path, times: int
) -> None:
    # A call the provider could not parse is retried under the loop's one retry policy, at a raised
    # temperature. When that never helps, the transcript is asked.
    loop, provider = _after_a_turn(tmp_path)
    provider.summaries = [*[ModelOutputRejected("the call did not parse")] * times, SUMMARY]
    rows = _trace(loop)
    assert STATE.strip() in _compact(loop)
    asked = provider.kinds("place")
    assert "temperature" not in asked[0].kwargs and asked[1].kwargs["temperature"] > 0
    if times == 1:
        assert provider.asks == ["place", "place"] and not _missed(rows)
    else:
        assert provider.asks == ["place"] * times + ["transcript"] and len(_missed(rows)) == 1


@pytest.mark.parametrize("limit", [30.0, 600.0])
def test_an_ask_that_is_not_answered_in_time_goes_on_with_the_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: float
) -> None:
    # The conversation is the longer prompt, so its transcript may be answered in time. It is asked
    # for at once: under the default limit of 600 seconds one time-out has outlasted the cache. And
    # it is counted under any limit: a way of asking that only costs time is not gone on with.
    clock = _Clock()
    monkeypatch.setattr(loop_mod.time, "monotonic", clock)

    def late() -> TimedOut:
        clock.gone += limit
        return TimedOut("no first token", retry_after=0.0)

    loop, provider = _after_a_turn(tmp_path)
    rows = _trace(loop)
    for n in (1, 2):
        provider.requests = provider.kinds("main")
        provider.summaries = [late, SUMMARY]
        assert STATE.strip() in _compact(loop)
        assert provider.asks == ["place", "transcript"]
        assert len(_missed(rows)) == n
        assert "it was not answered in time: no first token" in _missed(rows)[-1]
        _again(loop, provider)
    provider.requests = provider.kinds("main")
    _compact(loop)
    assert provider.asks == ["transcript"]


def test_a_transcript_that_is_not_answered_in_time_is_sent_again(tmp_path: Path) -> None:
    loop, provider = _after_a_turn(tmp_path)
    provider.prices = None  # so it is a transcript from the start
    late = TimedOut("no first token", retry_after=0.0)
    provider.summaries = [*[late] * _MAX_INTERRUPT_RETRIES, SUMMARY]
    assert STATE.strip() in _compact(loop)
    assert provider.asks == ["transcript"] * (1 + _MAX_INTERRUPT_RETRIES)


def test_two_in_a_row_and_the_loop_asks_in_transcripts(tmp_path: Path) -> None:
    loop, provider = _after_a_turn(tmp_path)
    said: list[str] = []
    loop._status_sink = said.append
    for _ in range(2):
        assert not [s for s in said if "transcripts from here on" in s]
        provider.summaries = ["no summary", SUMMARY]
        _compact(loop)
        _again(loop, provider)
    assert len([s for s in said if "transcripts from here on" in s]) == 1
    provider.requests.clear()
    provider.summaries = [SUMMARY]
    _compact(loop)
    assert provider.asks == ["transcript"]


def test_one_that_paid_in_between_starts_the_count_again(tmp_path: Path) -> None:
    loop, provider = _after_a_turn(tmp_path)
    for answers in (["no summary", SUMMARY], [SUMMARY], ["no summary", SUMMARY], [SUMMARY]):
        provider.summaries = list(answers)
        provider.requests = provider.kinds("main")
        _compact(loop)
        assert provider.asks[0] == "place"
        _again(loop, provider)


@pytest.mark.parametrize(("share", "misses"), [(0.49, 1), (0.51, 0)])
def test_half_of_the_prompt_has_to_come_from_the_cache(
    tmp_path: Path, share: float, misses: int
) -> None:
    loop, provider = _after_a_turn(tmp_path)
    provider.share = share
    rows = _trace(loop)
    _compact(loop)
    assert provider.asks == ["place"] and len(_missed(rows)) == misses


def test_a_summary_the_cache_did_not_hold_is_kept_and_counted(tmp_path: Path) -> None:
    # It was paid for and it is a summary, so it is used. Twice in a row is no chance.
    loop, provider = _after_a_turn(tmp_path)
    rows = _trace(loop)
    for n in (1, 2):
        provider.requests = provider.kinds("main")
        provider.held.clear()  # the provider let go of it between the last call and the ask
        assert STATE.strip() in _compact(loop)
        assert provider.asks == ["place"]
        assert len(_missed(rows)) == n and "only 0 of its" in _missed(rows)[-1]
        _again(loop, provider)
    provider.requests = provider.kinds("main")
    _compact(loop)
    assert provider.asks == ["transcript"]


@pytest.mark.parametrize(
    ("wait", "asks"),
    [(5.0, ["place", "place"]), (HELD_SECONDS + 5.0, ["place", "transcript"])],
)
def test_a_wait_that_outlasts_the_cache_ends_in_a_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wait: float, asks: list[str]
) -> None:
    # Refused for now, the ask is sent again as every call is. When that comes after the cache may
    # have let go of the conversation, it would be paid for in full: the transcript is the shorter.
    clock = _Clock()

    async def sleep(delay: float) -> None:
        clock.gone += wait

    loop, provider = _after_a_turn(tmp_path)
    monkeypatch.setattr(loop_mod.time, "monotonic", clock)
    monkeypatch.setattr(loop_mod.asyncio, "sleep", sleep)
    provider.summaries = [RateLimited("busy", retry_after=0.0), SUMMARY]
    rows = _trace(loop)
    assert STATE.strip() in _compact(loop)
    assert provider.asks == asks
    assert not _missed(rows)  # waiting is nothing the way of asking did


def test_the_streaming_turn_goes_on_after_a_miss(tmp_path: Path) -> None:
    provider = _Hosted(_reads(40))
    provider.summaries = ["no summary", SUMMARY]
    loop = _loop(provider, tmp_path)

    async def run() -> list[Any]:
        return [event async for event in loop.astream_turn("read the book")]

    events = asyncio.run(run())
    assert provider.asks[:2] == ["place", "transcript"]
    assert events[-1].stop_reason == "completed"
    said = [event.message for event in events if isinstance(event, AgentStatus)]
    assert any("compacted" in line for line in said)


# ── what the harness does with every summary ────────────────────────────────────


def test_a_summary_over_its_length_is_shortened_as_ever(tmp_path: Path) -> None:
    # ADR-0331 and ADR-0369 hold here too: it is condensed on its own, once, and what still comes
    # back too long is held to the line, and the note behind it says so.
    loop, provider = _after_a_turn(tmp_path)
    rows = _trace(loop)
    long = "\n".join(_words(page, 100) for page in range(100))
    provider.summaries = [f"<summary>{long}</summary>", SUMMARY]
    text = _compact(loop)
    assert STATE.strip() in text and _SUMMARY_HELD_LINE not in text
    assert provider.asks == ["place", "transcript"]
    assert "[end of summary]" in provider.requests[-1].messages[-1].text
    _again(loop, provider)
    provider.summaries = [f"<summary>{long}</summary>"]
    text = _compact(loop)
    assert _SUMMARY_HELD_LINE in text and len(text.split()) < 8_000
    assert not _missed(rows)


def test_the_history_of_the_summary_before_is_carried_as_ever(tmp_path: Path) -> None:
    # ADR-0370: the second summary is asked for the state and for what was done since, and the
    # harness puts the older history behind it, word for word.
    loop, provider = _after_a_turn(tmp_path)
    history = "The first ten pages were about the harbour and its lamps."
    provider.summaries = [f"<summary>{STATE * 2}\n\n## Older history\n{history}</summary>", SUMMARY]
    _compact(loop)
    _again(loop, provider)
    text = _compact(loop)
    asked = provider.kinds("place")
    assert len(asked) == 2 and provider.asks == ["place", "place"]
    assert "Recent history" in asked[1].messages[-1].text
    assert "The harness keeps the history" in asked[1].messages[-1].text
    assert "Recent history" not in asked[0].messages[-1].text
    assert f"{_CARRIED_HEAD}\n{history}" in text


# ── the wire ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("ends_with", ["tool", "user"])
def test_on_the_wire_the_ask_follows_the_breakpoint_of_the_conversation(
    tmp_path: Path, ends_with: str
) -> None:
    # A route that caches what a request marks needs the mark where the calls before it had theirs:
    # at the end of the stored conversation, in front of the ask. A result there needs no word of
    # the loop to be told from the ask, and what a person said does (ADR-0487).
    loop, scripted = _after_a_turn(tmp_path)
    _again(loop, scripted, pages=3)
    stored = loop.session.messages
    cut = max(i for i, message in enumerate(stored[:-4]) if message.role == ends_with)
    asyncio.run(loop._summarize_for_compaction(stored[: cut + 1]))
    asked, call = scripted.kinds("place")[0], scripted.kinds("main")[-1]
    provider = LiteLLMProvider(
        Settings(default_model="anthropic/claude-sonnet-5-5", api_key="sk-test", _env_file=None)
    )

    def wire(request: _Request) -> list[dict[str, Any]]:
        messages = provider._translate_messages(request.messages, request.system)
        end = _history_end(request.messages, messages)
        return provider._build_kwargs(messages, request.tools, history_end=end)["messages"]

    sent, before = wire(asked), wire(call)
    marked = [i for i, m in enumerate(sent) if m["role"] != "system" and "cache_control" in m]
    assert marked == [len(sent) - 2]
    bare = [{k: v for k, v in m.items() if k != "cache_control"} for m in sent[:-1]]
    assert bare == before[: len(sent) - 1]
    assert ASKS in json.dumps(sent[-1])


# ── the prices ──────────────────────────────────────────────────────────────────


def _priced(model: str) -> LiteLLMProvider:
    return LiteLLMProvider(Settings(default_model=model, api_key="sk-test", _env_file=None))


def test_a_known_model_says_what_a_prompt_costs() -> None:
    sonnet = _priced("anthropic/claude-sonnet-5-5")
    assert sonnet.prompt_cost(100_000) == pytest.approx(0.20)
    assert sonnet.prompt_cost(100_000, cached=90_000) == pytest.approx(0.029)
    # What is not read from the cache is billed as written where the model bills it so (ADR-0343).
    luna = _priced("openai/gpt-6-luna")
    assert luna.prompt_cost(100_000) == pytest.approx(0.0125)
    assert luna.prompt_cost(100_000, cached=100_000) == pytest.approx(0.001)


def test_a_price_that_rises_with_the_prompt_is_the_price() -> None:
    # Past 100,000 tokens this model costs five times as much a token, the cached ones too: there a
    # long conversation read from the cache can cost more than its short transcript.
    haiku = _priced("anthropic/claude-haiku-5-5")
    whole, transcript = haiku.prompt_cost(130_000, cached=129_000), haiku.prompt_cost(45_000)
    assert whole is not None and transcript is not None and whole > transcript


def test_an_unknown_price_is_not_a_free_one() -> None:
    own = LiteLLMProvider(model="openai/some-model-of-my-own", context_window=WINDOW)
    assert own.prompt_cost(1_000) is None
    # And a provider that says nothing about prices has none.
    assert Provider.prompt_cost(own, 1_000) is None


def test_the_wrapper_every_served_model_sits_in_hands_the_price_on() -> None:
    inner = _priced("anthropic/claude-sonnet-5-5")
    wrapped = TextToolCallingProvider(inner, mode="auto")
    assert wrapped.prompt_cost(100_000, cached=90_000) == inner.prompt_cost(100_000, cached=90_000)


@pytest.mark.parametrize(
    ("model", "source", "effort"),
    [("claude-sonnet-5-5", "anthropic", "medium"), ("gpt-6-luna", "openai", "none")],
)
def test_one_entry_for_all_categories_is_one_model_to_the_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, source: str, effort: str
) -> None:
    # A served workspace names the same entry for the conversation and for its summaries. The loop
    # tells its own model from another by identity, and needs a known price: both have to hold on
    # the objects a real agent builds, or every summary goes out as a transcript and nothing says
    # so.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ZAKCODE_HOME", str(tmp_path / "confighome"))
    for var in ("ZAKCODE_FALLBACK_MODEL", "ZAKCODE_DEFAULT_MODEL", "ZAKCODE_ZAKPICK_MODELS"):
        monkeypatch.delenv(var, raising=False)
    entry = {
        "model": model,
        "source": source,
        "context_window": WINDOW,
        "reasoning_effort": effort,
    }
    agent = zakcode.Agent(
        default_model="zakpick",
        workspace_root=tmp_path,
        enable_compaction=True,
        zakpick_models={
            name: entry for name in ("deep_code", "plan", "quick_code", "summarize", "delegate")
        },
    )
    for category in ("deep_code", "quick_code"):
        main = agent._main_provider_for(category)
        assert agent.loop._summarizer_provider is main
        cost = main.prompt_cost(100_000, cached=90_000)
        assert cost is not None and cost > 0
