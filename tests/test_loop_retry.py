"""Provider-failure resilience (audit P0-4; acceptance: ``test_rate_limit_retry``).

A rate-limited provider call is retried with ``retry_after``-aware backoff; any
provider failure that survives the retry budget ends the TURN gracefully
(``stop_reason="provider_error"``, ``degraded=True``, session consistent) instead of
unwinding the process — the difference between an unattended agent surviving a 429
burst and dying on it. Hermetic: scripted providers, no network; sleeps are patched.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

import zakcode.agent.loop as loop_module
from zakcode.agent.loop import AgentLoop
from zakcode.config import load_settings
from zakcode.messages import Message
from zakcode.providers.base import (
    AuthError,
    Capabilities,
    LLMResult,
    Provider,
    ProviderStreamEvent,
    QuotaExhausted,
    RateLimited,
    StreamDone,
    StreamTextDelta,
    StreamThinkingDelta,
)
from zakcode.session.store import Session
from zakcode.tools.base import ToolRegistry


class FlakyProvider(Provider):
    """Raises the scripted exceptions in order, then returns ``result`` forever."""

    def __init__(self, failures: list[Exception], result: LLMResult | None = None) -> None:
        self._failures = list(failures)
        self._result = result or LLMResult(text="recovered")
        self.calls = 0

    async def acomplete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **kw: Any,
    ) -> LLMResult:
        self.calls += 1
        if self._failures:
            raise self._failures.pop(0)
        return self._result

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(supports_tools=True, context_window=8192)


class FlakyStreamProvider(FlakyProvider):
    """Streaming twin: scripted pre-stream failures, optional mid-stream failure."""

    def __init__(
        self,
        failures: list[Exception],
        *,
        fail_midstream: Exception | None = None,
    ) -> None:
        super().__init__(failures)
        self._fail_midstream = fail_midstream
        self.stream_calls = 0

    async def astream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **kw: Any,
    ) -> AsyncIterator[ProviderStreamEvent]:
        self.stream_calls += 1
        if self._failures:
            raise self._failures.pop(0)
        yield StreamTextDelta(text="hello")
        if self._fail_midstream is not None:
            exc = self._fail_midstream
            self._fail_midstream = None  # consume once: a retried stream succeeds (recovery tests)
            raise exc
        yield StreamDone(finish_reason="stop")


class TempRecordingProvider(FlakyProvider):
    """Records the per-call ``temperature`` kwarg (``None`` when not overridden) for both
    the buffered (``acomplete``) and streaming (``astream``) paths, so a test can assert
    the rejection-retry resample. ``failures`` scripts ``acomplete``; ``fail_stream``
    scripts ``astream`` — each pops in order, then succeeds."""

    def __init__(
        self,
        failures: list[Exception],
        *,
        fail_stream: list[Exception] | None = None,
    ) -> None:
        super().__init__(failures)
        self.temps: list[float | None] = []
        self.stream_temps: list[float | None] = []
        self.stream_calls = 0
        self._fail_stream = list(fail_stream or [])

    async def acomplete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        **kw: Any,
    ) -> LLMResult:
        self.calls += 1
        self.temps.append(temperature)
        if self._failures:
            raise self._failures.pop(0)
        return self._result

    async def astream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        **kw: Any,
    ) -> AsyncIterator[ProviderStreamEvent]:
        self.stream_calls += 1
        self.stream_temps.append(temperature)
        if self._fail_stream:
            raise self._fail_stream.pop(0)
        # Mirror the buffered path's LLMResult(text="recovered"): an EMPTY success
        # stream is no longer a clean completion (the empty give-up gate nudges it).
        yield StreamTextDelta(text="recovered")
        yield StreamDone(finish_reason="stop")


def _make_loop(provider: Provider, **overrides: object) -> AgentLoop:
    settings = load_settings(workspace_root=Path.cwd(), **overrides)
    session = Session(cwd="/tmp/work", model="test/model")
    return AgentLoop(provider, ToolRegistry(), session, settings=settings)


@pytest.fixture()
def fast_sleep(monkeypatch) -> list[float]:
    """Patch the loop's backoff sleep to record delays instead of waiting."""
    recorded: list[float] = []

    async def _instant(delay: float) -> None:
        recorded.append(delay)

    monkeypatch.setattr(loop_module.asyncio, "sleep", _instant)
    return recorded


# ── the acceptance test (audit list #8) ──────────────────────────────────────


def test_rate_limit_retry(fast_sleep: list[float]) -> None:
    """A RateLimited error triggers backoff and the turn succeeds on retry."""
    provider = FlakyProvider([RateLimited("429", retry_after=0.5)])
    loop = _make_loop(provider)
    result = asyncio.run(loop.arun_turn("hi"))
    assert result.stop_reason == "completed"
    assert result.error == ""
    assert not result.degraded
    assert provider.calls == 2  # initial + one retry
    assert fast_sleep == [0.5]  # honored the server-suggested delay


def test_rate_limit_exhausted_ends_turn_gracefully(fast_sleep: list[float], monkeypatch) -> None:
    # The horizon is wall clock; zeroing it makes exhaustion immediate (the first
    # 429 always gets one grace retry before the elapsed check can fire).
    monkeypatch.setattr("zakcode.agent.loop._RATE_LIMIT_RETRY_HORIZON", 0.0)
    provider = FlakyProvider([RateLimited("429", retry_after=0.0)] * 10)
    loop = _make_loop(provider)
    result = asyncio.run(loop.arun_turn("hi"))
    assert result.stop_reason == "provider_error"
    assert result.degraded
    assert "429" in result.error
    assert provider.calls == 2  # initial + the single grace retry
    # The session is consistent: the user message persisted, no half assistant turn.
    assert [m.role for m in loop.session.messages] == ["user"]


def test_non_retryable_provider_error_is_terminal_immediately(fast_sleep: list[float]) -> None:
    provider = FlakyProvider([AuthError("bad key")] * 2)
    loop = _make_loop(provider)
    result = asyncio.run(loop.arun_turn("hi"))
    assert result.stop_reason == "provider_error"
    assert "bad key" in result.error
    assert provider.calls == 1  # never retried
    assert fast_sleep == []


def test_rate_limit_storm_is_outlasted_within_horizon(fast_sleep: list[float]) -> None:
    """The 2026-08-26 field shape: a 429 burst longer than any small attempt count
    must be ridden out — the budget is TIME inside _RATE_LIMIT_RETRY_HORIZON, not a
    3-attempt counter (three 2s/4s retries killed a 42-iteration vertex_ai run)."""
    provider = FlakyProvider([RateLimited("429", retry_after=0.0)] * 10)
    loop = _make_loop(provider)
    result = asyncio.run(loop.arun_turn("hi"))
    assert result.stop_reason == "completed"
    assert provider.calls == 11  # initial + 10 storm retries, then recovery
    assert fast_sleep == [0.0] * 10


def test_loop_still_usable_after_provider_error(fast_sleep: list[float]) -> None:
    """A failed turn must not poison the loop — the next turn runs normally."""
    provider = FlakyProvider([AuthError("transient outage")])
    loop = _make_loop(provider)
    first = asyncio.run(loop.arun_turn("hi"))
    assert first.stop_reason == "provider_error"
    second = asyncio.run(loop.arun_turn("again"))
    assert second.stop_reason == "completed"
    assert second.assistant_messages[0].text == "recovered"


# ── backoff math ─────────────────────────────────────────────────────────────


def test_retry_delay_honors_retry_after_and_caps() -> None:
    assert AgentLoop._retry_delay(RateLimited("x", retry_after=5.0), 1) == 5.0
    assert AgentLoop._retry_delay(RateLimited("x", retry_after=999.0), 1) == 120.0  # ceiling
    assert AgentLoop._retry_delay(RateLimited("x", retry_after=-1.0), 1) == 0.0  # floored
    # No retry_after → exponential from the base with EQUAL JITTER: uniform over the
    # top half of the capped 2 * 2**(attempt-1) schedule, so fleets de-synchronize.
    for attempt, ceiling in [(1, 2.0), (2, 4.0), (3, 8.0), (10, 60.0)]:
        for _ in range(25):
            d = AgentLoop._retry_delay(RateLimited("x"), attempt)
            assert ceiling / 2 <= d <= ceiling


# ── streaming path ───────────────────────────────────────────────────────────


async def _collect(loop: AgentLoop, text: str) -> list[Any]:
    return [ev async for ev in loop.astream_turn(text)]


def test_streaming_rate_limit_retries_before_first_event(fast_sleep: list[float]) -> None:
    provider = FlakyStreamProvider([RateLimited("429", retry_after=0.25)])
    loop = _make_loop(provider)
    events = asyncio.run(_collect(loop, "hi"))
    done = events[-1]
    assert done.stop_reason == "completed"
    assert provider.stream_calls == 2
    assert fast_sleep == [0.25]
    assert any(getattr(ev, "text", None) == "hello" for ev in events)


def test_streaming_midstream_rate_limit_is_retried_and_the_partial_discarded(
    fast_sleep: list[float],
) -> None:
    """A rate limit that lands after text already streamed is retried (ADR-0070): the
    partial is discarded and re-generated, the client is told so, and the transcript
    holds only the completed attempt. Measured 2026-08-28: a vertex_ai runner died 97
    iterations in on ``MidStreamFallbackError: RateLimitError: RESOURCE_EXHAUSTED``."""
    provider = FlakyStreamProvider([], fail_midstream=RateLimited("429 mid-stream"))
    loop = _make_loop(provider)
    events = asyncio.run(_collect(loop, "hi"))
    done = events[-1]
    assert done.stop_reason == "completed"
    assert not done.degraded
    assert provider.stream_calls == 2  # retried once the limit lifted
    assert len(fast_sleep) == 1
    statuses = [ev.message for ev in events if type(ev).__name__ == "AgentStatus"]
    assert any("discarded" in s and "5 characters" in s for s in statuses)
    roles = [m.role for m in loop.session.messages]
    assert roles == ["user", "assistant"]
    assert loop.session.messages[1].text == "hello"


class _AlwaysFailsMidStream(FlakyStreamProvider):
    """Streams text, then fails EVERY attempt — a quota storm that outlasts the budget."""

    async def astream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **kw: Any,
    ) -> AsyncIterator[ProviderStreamEvent]:
        self.stream_calls += 1
        yield StreamTextDelta(text="hello")
        raise RateLimited("429 mid-stream")


def test_streaming_midstream_failure_past_the_budget_is_terminal_but_resumable(
    fast_sleep: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the backoff budget is spent the stop is RESUMABLE (2026-08-26 vertex_ai
    incident): the partial text is persisted with an interruption rail, and the status
    names the saved session."""
    monkeypatch.setattr("zakcode.agent.loop._RATE_LIMIT_RETRY_HORIZON", 0.0)
    provider = _AlwaysFailsMidStream([])
    loop = _make_loop(provider)
    events = asyncio.run(_collect(loop, "hi"))
    done = events[-1]
    assert done.stop_reason == "provider_error"
    assert done.degraded
    assert provider.stream_calls == 2  # one retry inside the (zero) budget, then terminal
    statuses = [ev.message for ev in events if type(ev).__name__ == "AgentStatus"]
    assert any("provider error" in s for s in statuses)
    assert any("continues from here" in s for s in statuses)
    # The partial streamed text IS persisted (resumable stop), flagged interrupted.
    roles = [m.role for m in loop.session.messages]
    assert roles == ["user", "assistant", "user"]
    assert loop.session.messages[1].text == "hello"
    assert "interrupted partway" in loop.session.messages[2].text


class ThinkingThenFailProvider(FlakyStreamProvider):
    """Streams a *reasoning* delta (never assistant text), then fails mid-stream."""

    async def astream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **kw: Any,
    ) -> AsyncIterator[ProviderStreamEvent]:
        self.stream_calls += 1
        yield StreamThinkingDelta(text="weighing the options")
        if self._fail_midstream is not None:
            exc = self._fail_midstream
            self._fail_midstream = None  # consume once: the retried stream succeeds
            raise exc
        yield StreamTextDelta(text="recovered")
        yield StreamDone(finish_reason="stop")


def test_thinking_only_stream_stays_retryable(fast_sleep: list[float]) -> None:
    """Reasoning deltas do not count as output the client has already rendered.

    Twin of ``test_streaming_midstream_rate_limit_is_retried_and_the_partial_discarded``
    above: there, text the client *rendered as an answer* had streamed, so the retry says
    how much of it is thrown away. A thinking delta is not an answer — nothing the retry
    would duplicate — so ``received_any`` stays False and nothing is reported discarded.

    This is the property that makes a long reasoning phase safe: the loop switches to another
    model only while ``received_any`` is False, so without it a model that thinks for two
    minutes and then fails could not be switched away from.
    """
    provider = ThinkingThenFailProvider([], fail_midstream=RateLimited("429 mid-stream"))
    loop = _make_loop(provider)
    events = asyncio.run(_collect(loop, "hi"))

    done = events[-1]
    assert done.stop_reason != "provider_error"
    assert provider.stream_calls == 2  # retried, as in the assistant-text case
    assert any(getattr(ev, "text", None) == "recovered" for ev in events)


def test_streaming_exhausted_retries_end_gracefully(fast_sleep: list[float], monkeypatch) -> None:
    monkeypatch.setattr("zakcode.agent.loop._RATE_LIMIT_RETRY_HORIZON", 0.0)
    provider = FlakyStreamProvider([RateLimited("429", retry_after=0.0)] * 10)
    loop = _make_loop(provider)
    events = asyncio.run(_collect(loop, "hi"))
    done = events[-1]
    assert done.stop_reason == "provider_error"
    assert provider.stream_calls == 2  # initial + the single grace retry


def test_streaming_done_event_carries_error_detail(fast_sleep: list[float]) -> None:
    """A client consuming only the terminal event still learns WHY the turn failed."""
    provider = FlakyStreamProvider([AuthError("key revoked")])
    loop = _make_loop(provider)
    done = asyncio.run(_collect(loop, "hi"))[-1]
    assert done.stop_reason == "provider_error"
    assert "key revoked" in done.error
    # And a clean turn leaves it empty.
    ok = _make_loop(FlakyStreamProvider([]))
    done = asyncio.run(_collect(ok, "hi"))[-1]
    assert done.stop_reason == "completed" and done.error == ""


# ── shared-budget symmetry (review #5 finding: refund on both paths) ──────────


def test_provider_error_refunds_shared_budget_buffered(fast_sleep: list[float]) -> None:
    from zakcode.agent.budget import IterationBudget

    budget = IterationBudget(10)
    provider = FlakyProvider([AuthError("boom")])
    settings = load_settings(workspace_root=Path.cwd())
    loop = AgentLoop(
        provider,
        ToolRegistry(),
        Session(cwd="/tmp/work", model="test/model"),
        settings=settings,
        budget=budget,
    )
    result = asyncio.run(loop.arun_turn("hi"))
    assert result.stop_reason == "provider_error"
    assert budget.remaining == 10  # the no-work iteration was refunded


def test_provider_error_refunds_shared_budget_streaming(fast_sleep: list[float]) -> None:
    from zakcode.agent.budget import IterationBudget

    budget = IterationBudget(10)
    provider = FlakyStreamProvider([AuthError("boom")])
    settings = load_settings(workspace_root=Path.cwd())
    loop = AgentLoop(
        provider,
        ToolRegistry(),
        Session(cwd="/tmp/work", model="test/model"),
        settings=settings,
        budget=budget,
    )
    done = asyncio.run(_collect(loop, "hi"))[-1]
    assert done.stop_reason == "provider_error"
    assert budget.remaining == 10  # symmetric with the buffered path


def test_streaming_midstream_failure_still_refunds_budget(
    fast_sleep: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stack review minor #8: a MID-stream failure (events already received) that outlasts
    the backoff budget also refunds the shared-budget unit — the partial output is
    discarded, so nothing the iteration consumed survives the turn."""
    from zakcode.agent.budget import IterationBudget

    monkeypatch.setattr("zakcode.agent.loop._RATE_LIMIT_RETRY_HORIZON", 0.0)
    budget = IterationBudget(10)
    provider = _AlwaysFailsMidStream([])
    settings = load_settings(workspace_root=Path.cwd())
    loop = AgentLoop(
        provider,
        ToolRegistry(),
        Session(cwd="/tmp/work", model="test/model"),
        settings=settings,
        budget=budget,
    )
    done = asyncio.run(_collect(loop, "hi"))[-1]
    assert done.stop_reason == "provider_error"
    assert budget.remaining == 10  # refunded despite the partial stream


# -- groq "tool_use_failed": the model's own malformed tool call is retried ----


def test_model_output_rejected_is_retried_immediately(fast_sleep: list[float]) -> None:
    """A provider-rejected malformed tool call retries (delay 0) and recovers."""
    from zakcode.providers.base import ModelOutputRejected

    provider = FlakyProvider([ModelOutputRejected("malformed tool call (tool_use_failed)")])
    loop = _make_loop(provider)
    result = asyncio.run(loop.arun_turn("hi"))
    assert result.stop_reason == "completed"
    assert not result.degraded
    assert provider.calls == 2  # initial + one retry
    assert fast_sleep == [0.0]  # nothing to wait for


def test_buffered_retry_log_names_the_real_cause(fast_sleep: list[float], caplog) -> None:
    """The buffered path's retry log mirrors the streaming notice: a rejected tool
    call is logged as what it is, never as 'rate-limited' (review of #13)."""
    import logging

    from zakcode.providers.base import ModelOutputRejected

    provider = FlakyProvider([ModelOutputRejected("malformed tool call (tool_use_failed)")])
    loop = _make_loop(provider)
    with caplog.at_level(logging.WARNING, logger="zakcode.agent.loop"):
        asyncio.run(loop.arun_turn("hi"))
    retry_logs = [r.getMessage() for r in caplog.records if "retry" in r.getMessage()]
    assert any("rejected a malformed tool call" in m for m in retry_logs)
    assert not any("rate-limited" in m for m in retry_logs)


def test_streaming_model_output_rejected_retries_with_clear_status(
    fast_sleep: list[float],
) -> None:
    """The operator-facing retry notice names the real cause, not 'rate limited'."""
    from zakcode.providers.base import ModelOutputRejected

    provider = FlakyStreamProvider([ModelOutputRejected("malformed tool call (tool_use_failed)")])
    loop = _make_loop(provider)
    events = asyncio.run(_collect(loop, "hi"))
    assert events[-1].stop_reason == "completed"
    assert provider.stream_calls == 2
    statuses = [getattr(ev, "message", "") for ev in events]
    assert any("malformed tool call" in s for s in statuses)
    assert not any("rate limited" in s for s in statuses)


def test_streaming_midstream_model_output_rejected_retries(fast_sleep: list[float]) -> None:
    """The real groq ``tool_use_failed`` bug: gpt-oss-120b emits a malformed tool call
    AFTER streaming deltas, so ``received_any`` is True and the generic gate would strand it
    as ``provider_error``. ModelOutputRejected is exempt from that gate — it retries and
    recovers — UNLIKE a generic mid-stream RateLimited (test above) which stays terminal.
    """
    from zakcode.providers.base import ModelOutputRejected

    provider = FlakyStreamProvider(
        [], fail_midstream=ModelOutputRejected("malformed tool call (tool_use_failed)")
    )
    loop = _make_loop(provider)
    events = asyncio.run(_collect(loop, "hi"))
    assert events[-1].stop_reason == "completed"  # recovered, NOT provider_error
    assert not events[-1].degraded
    assert provider.stream_calls == 2  # mid-stream rejection + one retry that succeeds
    statuses = [getattr(ev, "message", "") for ev in events]
    assert any("malformed tool call" in s for s in statuses)
    assert not any("rate limited" in s for s in statuses)


def test_streaming_midstream_rejection_retry_does_not_double_count_usage(
    fast_sleep: list[float],
) -> None:
    """Regression (fresh-eyes review of the mid-stream retry fix): a retried
    ModelOutputRejected must NOT bill the FAILED attempt's usage. Usage is folded only
    after an attempt streams to completion, so a provider that reports usage *before*
    raising mid-stream — then reports it again on the clean retry — leaves the turn
    charged for exactly ONE attempt, not two.
    """
    from zakcode.agent.budget import IterationBudget
    from zakcode.providers.base import ModelOutputRejected, StreamUsage
    from zakcode.usage import Usage

    class UsageThenRejectProvider(Provider):
        """Emits usage, then raises ModelOutputRejected mid-stream on the FIRST call;
        on the retry it re-emits the same usage and completes cleanly."""

        def __init__(self) -> None:
            self.stream_calls = 0

        async def astream(self, messages, *, system=None, tools=None, **kw):
            self.stream_calls += 1
            yield StreamTextDelta(text="partial")
            yield StreamUsage(usage=Usage(total_tokens=100, cost_usd=0.02))
            if self.stream_calls == 1:
                raise ModelOutputRejected("malformed tool call (tool_use_failed)")
            yield StreamDone(finish_reason="stop")

        async def acomplete(self, messages, *, system=None, tools=None, **kw):
            return LLMResult(text="unused")

        def count_tokens(self, messages, *, system=None) -> int:
            return 0

        def capabilities(self) -> Capabilities:
            return Capabilities(supports_tools=True, context_window=8192)

    budget = IterationBudget(10)
    provider = UsageThenRejectProvider()
    settings = load_settings(workspace_root=Path.cwd())
    loop = AgentLoop(
        provider,
        ToolRegistry(),
        Session(cwd="/tmp/work", model="test/model"),
        settings=settings,
        budget=budget,
    )
    done = asyncio.run(_collect(loop, "hi"))[-1]
    assert done.stop_reason == "completed"
    assert provider.stream_calls == 2  # mid-stream rejection + retry
    # The failed attempt's usage was dropped: exactly ONE attempt is billed.
    assert budget.cost_spent == pytest.approx(0.02)
    assert budget.tokens_spent == 100
    totals = loop.session.cumulative_usage()
    assert totals.total_tokens == 100
    assert totals.cost_usd == pytest.approx(0.02)


# -- Fix A: resample temperature on a rejection retry to break temp-0 determinism --


def test_rejection_retry_temperature_schedule() -> None:
    """The resample schedule escalates from the floor and clamps at 1.0."""
    from zakcode.agent.loop import AgentLoop

    assert AgentLoop._rejection_retry_temperature(1) == 0.5
    assert AgentLoop._rejection_retry_temperature(2) == pytest.approx(0.8)
    assert AgentLoop._rejection_retry_temperature(3) == 1.0  # 1.1 clamped
    assert AgentLoop._rejection_retry_temperature(9) == 1.0


def test_buffered_rejection_retry_resamples_at_raised_temperature(
    fast_sleep: list[float],
) -> None:
    """Fix A (buffered): a ModelOutputRejected retry re-issues at a raised temperature so a
    deterministic (temp-0) re-emit of the malformed call is broken. The first attempt uses
    the configured temperature (no override)."""
    from zakcode.providers.base import ModelOutputRejected

    provider = TempRecordingProvider([ModelOutputRejected("malformed (tool_use_failed)")])
    loop = _make_loop(provider)
    result = asyncio.run(loop.arun_turn("hi"))
    assert result.stop_reason == "completed"
    assert provider.calls == 2
    assert provider.temps == [None, 0.5]  # default temp, then resampled at the floor


def test_buffered_rate_limit_retry_keeps_configured_temperature(
    fast_sleep: list[float],
) -> None:
    """A plain 429 retry must NOT perturb temperature — waiting, not resampling, is the
    remedy, and we want the identical request re-issued."""
    provider = TempRecordingProvider([RateLimited("429")])
    loop = _make_loop(provider)
    result = asyncio.run(loop.arun_turn("hi"))
    assert result.stop_reason == "completed"
    assert provider.calls == 2
    assert provider.temps == [None, None]  # no override on either attempt


def test_streaming_rejection_retry_resamples_at_raised_temperature(
    fast_sleep: list[float],
) -> None:
    """Fix A (streaming twin): a pre-stream ModelOutputRejected retry re-issues astream at
    the raised temperature."""
    from zakcode.providers.base import ModelOutputRejected

    provider = TempRecordingProvider(
        [], fail_stream=[ModelOutputRejected("malformed (tool_use_failed)")]
    )
    loop = _make_loop(provider)
    done = asyncio.run(_collect(loop, "hi"))[-1]
    assert done.stop_reason == "completed"
    assert provider.stream_calls == 2
    assert provider.stream_temps == [None, 0.5]


def test_buffered_consecutive_rejections_escalate_temperature(
    fast_sleep: list[float],
) -> None:
    """Two consecutive rejections escalate the resample temperature (floor → floor+step)."""
    from zakcode.providers.base import ModelOutputRejected

    provider = TempRecordingProvider(
        [
            ModelOutputRejected("malformed 1 (tool_use_failed)"),
            ModelOutputRejected("malformed 2 (tool_use_failed)"),
        ]
    )
    loop = _make_loop(provider)  # rejection retries: fixed _MAX_INTERRUPT_RETRIES bound
    result = asyncio.run(loop.arun_turn("hi"))
    assert result.stop_reason == "completed"
    assert provider.calls == 3
    assert provider.temps == [None, 0.5, pytest.approx(0.8)]


def test_buffered_rejection_then_rate_limit_resets_temperature(
    fast_sleep: list[float],
) -> None:
    """Cross-bleed guard: a rejection raises temperature, but a SUBSEQUENT plain 429 retry
    resets it — waiting, not resampling, is the 429's remedy, so it re-issues at the
    configured temperature."""
    from zakcode.providers.base import ModelOutputRejected

    provider = TempRecordingProvider(
        [
            ModelOutputRejected("malformed (tool_use_failed)"),
            RateLimited("429"),
        ]
    )
    loop = _make_loop(provider)  # rejection retries: fixed _MAX_INTERRUPT_RETRIES bound
    result = asyncio.run(loop.arun_turn("hi"))
    assert result.stop_reason == "completed"
    assert provider.calls == 3
    assert provider.temps == [None, 0.5, None]


# ── a PERMANENT quota refusal must not spend the backoff budget ─────
#
# Measured on a live dev vessel 2026-09-14: an ``insufficient_quota`` refusal was
# classified as a transient 429, so every turn retried an un-retryable condition
# across the full 900s horizon — fifteen minutes of billed compute for a
# guaranteed-zero outcome, with the provider's real message surfacing only when
# the budget expired. These three tests are the before/after pair at the real
# call site: ``fast_sleep`` records every backoff the loop actually schedules, so
# "ends without consuming the budget" is measured rather than asserted.

QUOTA_MSG = (
    "RateLimitError: OpenAIException - You exceeded your current quota, please "
    'check your plan and billing details. {"code": "insufficient_quota"}'
)


def test_quota_exhaustion_ends_the_turn_on_the_first_refusal(fast_sleep: list[float]) -> None:
    """Buffered path: first refusal ends the turn, and the operator sees why."""
    provider = FlakyProvider([QuotaExhausted(QUOTA_MSG)] * 10)
    loop = _make_loop(provider)
    done = asyncio.run(_collect(loop, "hi"))[-1]

    assert provider.calls == 1  # the FIRST refusal, not budget exhaustion
    assert fast_sleep == []  # not one second of backoff was even scheduled
    assert done.stop_reason == "provider_error"
    # Outcome 3: the provider's own text reaches an operator-visible surface now,
    # instead of 900s later.
    assert "exceeded your current quota" in done.error


def test_quota_exhaustion_ends_the_stream_turn_on_the_first_refusal(
    fast_sleep: list[float],
) -> None:
    """Streaming path: the loop has a SECOND `except RateLimited` site, also escaped."""
    provider = FlakyStreamProvider([QuotaExhausted(QUOTA_MSG)] * 10)
    loop = _make_loop(provider)
    done = asyncio.run(_collect(loop, "hi"))[-1]

    assert provider.stream_calls == 1
    assert fast_sleep == []
    assert done.stop_reason == "provider_error"


def test_the_same_text_as_a_rate_limit_still_burns_the_budget(
    fast_sleep: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pre-fix control, and the reason the fix belongs in the CLASSIFIER.

    The loop receives whatever object the provider raises, so constructing a
    ``RateLimited`` with the identical quota text reproduces the old behaviour
    exactly: it retries, and it sleeps. Nothing in the loop can tell the two
    apart — only the class can, which is why ``_map_error`` is where the fix
    landed rather than here.

    The horizon is pinned to 0.0 ONLY so this test finishes: in production it is
    ``_RATE_LIMIT_RETRY_HORIZON`` = 900s, and that full 900s is what the vessel
    actually burned per turn.
    """
    monkeypatch.setattr("zakcode.agent.loop._RATE_LIMIT_RETRY_HORIZON", 0.0)
    provider = FlakyProvider([RateLimited(QUOTA_MSG, retry_after=0.0)] * 10)
    loop = _make_loop(provider)
    done = asyncio.run(_collect(loop, "hi"))[-1]

    assert provider.calls == 2  # retried an un-retryable condition
    assert fast_sleep == [0.0]  # and scheduled backoff to do it
    assert done.stop_reason == "provider_error"


# ── an unreachable provider is named as one (ADR-0224) ───────────────────────


def test_buffered_outage_is_ridden_out_and_named_as_one(fast_sleep: list[float], caplog) -> None:
    """A pod whose router restarts refuses connections for about a minute. The loop waits it
    out under the rate-limit horizon, not the fixed three-attempt bound, and the log says the
    provider was unavailable. 2026-09-23 06:27Z: every session said "rate limited"."""
    import logging

    from zakcode.providers.base import ProviderUnavailable

    provider = FlakyProvider([ProviderUnavailable("Connection error.")] * 6)
    loop = _make_loop(provider)
    with caplog.at_level(logging.WARNING, logger="zakcode.agent.loop"):
        result = asyncio.run(loop.arun_turn("hi"))
    assert result.stop_reason == "completed"
    assert provider.calls == 7  # six refusals, then recovery
    retry_logs = [r.getMessage() for r in caplog.records if "retrying" in r.getMessage()]
    assert len(retry_logs) == 6
    assert all(m.startswith("provider unavailable; retrying") for m in retry_logs), retry_logs


def test_streaming_outage_is_ridden_out_and_named_as_one(fast_sleep: list[float]) -> None:
    from zakcode.providers.base import ProviderUnavailable

    provider = FlakyStreamProvider([ProviderUnavailable("Connection error.")] * 6)
    loop = _make_loop(provider)
    events = asyncio.run(_collect(loop, "hi"))
    assert events[-1].stop_reason == "completed"
    assert provider.stream_calls == 7
    notices = [
        getattr(ev, "message", "") for ev in events if "retrying" in getattr(ev, "message", "")
    ]
    assert len(notices) == 6
    assert all(n.startswith("provider unavailable; retrying") for n in notices), notices


def test_streaming_rate_limit_is_still_named_as_one(fast_sleep: list[float]) -> None:
    provider = FlakyStreamProvider([RateLimited("429", retry_after=0.0)])
    loop = _make_loop(provider)
    events = asyncio.run(_collect(loop, "hi"))
    notices = [
        getattr(ev, "message", "") for ev in events if "retrying" in getattr(ev, "message", "")
    ]
    assert [n.split(";")[0] for n in notices] == ["rate limited"]


# ── an outage notice says what the provider answered (ADR-0337) ──────────────────────────────

_REFUSED = "litellm.APIConnectionError: OpenAIException - Connection refused\n  more detail"
_RESTARTING = "litellm.ServiceUnavailableError: 503 the backend is restarting"


def _causes(notices: list[str]) -> list[str]:
    return [notice.partition(" — ")[2] for notice in notices]


def test_streaming_outage_notice_says_what_the_provider_answered(fast_sleep: list[float]) -> None:
    """The words "provider unavailable" name a class, under which litellm files a refused
    connection, a 5xx and an exception it does not recognise: notice after notice, and none said
    which. The first notice of an outage carries the provider's answer, its first line, and so
    does each later one whose answer changed; the same answer is not said again."""
    from zakcode.providers.base import ProviderUnavailable

    provider = FlakyStreamProvider(
        [
            ProviderUnavailable(_REFUSED),
            ProviderUnavailable(_REFUSED),
            ProviderUnavailable(_RESTARTING),
        ]
    )
    events = asyncio.run(_collect(_make_loop(provider), "hi"))
    notices = [
        getattr(ev, "message", "") for ev in events if "retrying" in getattr(ev, "message", "")
    ]
    assert events[-1].stop_reason == "completed"
    assert all(n.startswith("provider unavailable; retrying") for n in notices), notices
    assert _causes(notices) == [
        "litellm.APIConnectionError: OpenAIException - Connection refused",
        "",
        _RESTARTING,
    ]


def test_buffered_outage_notice_and_log_say_what_the_provider_answered(
    fast_sleep: list[float], caplog
) -> None:
    """The buffered twin says it the same way, and its log line carries the answer every time:
    a log line is read on its own, without the line before it."""
    import logging

    from zakcode.providers.base import ProviderUnavailable

    provider = FlakyProvider([ProviderUnavailable(_REFUSED)] * 2)
    loop = _make_loop(provider)
    said: list[str] = []
    loop._status_sink = said.append
    with caplog.at_level(logging.WARNING, logger="zakcode.agent.loop"):
        result = asyncio.run(loop.arun_turn("hi"))
    logged = [r.getMessage() for r in caplog.records if "retrying" in r.getMessage()]
    assert result.stop_reason == "completed"
    first = "litellm.APIConnectionError: OpenAIException - Connection refused"
    assert _causes(said) == [first, ""]
    assert _causes(logged) == [first, first]


def test_an_outage_answer_is_cut_to_one_short_line(fast_sleep: list[float]) -> None:
    """The notice is a line on the page, not the error's whole text."""
    from zakcode.agent.loop import _RETRY_CAUSE_CHARS
    from zakcode.providers.base import ProviderUnavailable

    provider = FlakyStreamProvider([ProviderUnavailable("  \n" + "word " * 100)])
    events = asyncio.run(_collect(_make_loop(provider), "hi"))
    [notice] = [
        getattr(ev, "message", "") for ev in events if "retrying" in getattr(ev, "message", "")
    ]
    [cause] = _causes([notice])
    assert len(cause) == _RETRY_CAUSE_CHARS
    assert cause.endswith("…")
    assert cause.startswith("word word")


@pytest.mark.parametrize("streamed", [True, False], ids=["streamed", "buffered"])
def test_a_rejected_call_notice_carries_no_second_cause(
    fast_sleep: list[float], streamed: bool
) -> None:
    """A rejected tool call's notice already is the provider's answer: nothing is added to it."""
    from zakcode.providers.base import ModelOutputRejected

    rejected = ModelOutputRejected("malformed tool call (tool_use_failed)")
    if streamed:
        events = asyncio.run(_collect(_make_loop(FlakyStreamProvider([rejected])), "hi"))
        notices = [
            getattr(ev, "message", "") for ev in events if "retrying" in getattr(ev, "message", "")
        ]
    else:
        loop = _make_loop(FlakyProvider([rejected]))
        notices = []
        loop._status_sink = notices.append
        asyncio.run(loop.arun_turn("hi"))
    assert len(notices) == 1
    assert " — " not in notices[0]


def test_buffered_timeout_notice_names_the_bound_that_fired(
    fast_sleep: list[float], caplog
) -> None:
    """A TimedOut names WHICH bound expired. A stream-stall expiry logged as
    ZAKCODE_REQUEST_TIMEOUT sends the operator to the wrong knob:
    2026-09-23, eleven session calls aborted with zero chunks, seven at the 600s
    stall default, and every notice said 'request timed out
    (ZAKCODE_REQUEST_TIMEOUT)'."""
    import logging

    from zakcode.providers.base import TimedOut

    provider = FlakyProvider(
        [
            TimedOut("stalled", bound="ZAKCODE_STREAM_STALL_TIMEOUT"),
            TimedOut("whole call"),
        ]
    )
    loop = _make_loop(provider)
    with caplog.at_level(logging.WARNING, logger="zakcode.agent.loop"):
        result = asyncio.run(loop.arun_turn("hi"))
    assert result.stop_reason == "completed"
    retry_logs = [r.getMessage() for r in caplog.records if "retrying" in r.getMessage()]
    assert [m.split(";")[0] for m in retry_logs] == [
        "request timed out (ZAKCODE_STREAM_STALL_TIMEOUT)",
        "request timed out (ZAKCODE_REQUEST_TIMEOUT)",
    ], retry_logs


def test_streaming_timeout_notice_names_the_bound_that_fired(fast_sleep: list[float]) -> None:
    from zakcode.providers.base import TimedOut

    provider = FlakyStreamProvider([TimedOut("stalled", bound="ZAKCODE_STREAM_STALL_TIMEOUT")])
    loop = _make_loop(provider)
    events = asyncio.run(_collect(loop, "hi"))
    assert events[-1].stop_reason == "completed"
    notices = [
        getattr(ev, "message", "") for ev in events if "retrying" in getattr(ev, "message", "")
    ]
    assert [n.split(";")[0] for n in notices] == [
        "request timed out (ZAKCODE_STREAM_STALL_TIMEOUT)"
    ], notices


# ── no call starts once the turn's calls are over (ADR-0499) ─────────────────


def _outage_provider(streaming: bool) -> FlakyStreamProvider:
    from zakcode.providers.base import ProviderUnavailable

    lost = ProviderUnavailable("connection lost", retry_after=0.05)
    if streaming:
        return FlakyStreamProvider([], fail_midstream=lost)
    return FlakyStreamProvider([lost])


async def _turn_stopped_when_asked(loop: AgentLoop, streaming: bool, over: list[bool]) -> str:
    """Run one turn whose calls are over once ``over`` says so; the answer cancels it, as a
    server's does. Returns how it ended."""
    stop = asyncio.Event()

    def calls_over() -> bool:
        if over[0]:
            stop.set()
        return over[0]

    async def turn() -> str:
        if streaming:
            return str((await _collect(loop, "hi"))[-1].stop_reason)
        return (await loop.arun_turn("hi")).stop_reason

    loop.start_no_call_once(calls_over)
    running = asyncio.create_task(turn())
    stopped = asyncio.create_task(stop.wait())
    await asyncio.wait({running, stopped}, return_when=asyncio.FIRST_COMPLETED)
    if running.done():
        stopped.cancel()
        return running.result()
    running.cancel()
    await asyncio.wait({running})
    assert running.cancelled()
    return loop.session.turn_ends[-1].stop_reason


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize("stopped", [False, True], ids=["live", "stopped"])
def test_a_stop_ends_the_retry_and_a_live_run_keeps_it(streaming: bool, stopped: bool) -> None:
    """The world is held in both cases: that a run is ending is no reason to give a call up."""
    provider = _outage_provider(streaming)
    loop = _make_loop(provider)
    loop.hold_world_input_while(lambda: True)
    over = [False]
    calls = provider.astream if streaming else provider.acomplete

    def called(*args: Any, **kwargs: Any) -> Any:
        over[0] = stopped  # the stop lands while the call is in flight
        return calls(*args, **kwargs)

    setattr(provider, "astream" if streaming else "acomplete", called)
    ended = asyncio.run(_turn_stopped_when_asked(loop, streaming, over))
    made = provider.stream_calls if streaming else provider.calls
    assert (ended, made) == (("interrupted", 1) if stopped else ("completed", 2))


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streamed"])
def test_a_stop_during_the_backoff_starts_no_call(
    streaming: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _outage_provider(streaming)
    loop = _make_loop(provider)
    over = [False]
    real_sleep = asyncio.sleep

    async def sleep(delay: float) -> None:
        over[0] = True
        await real_sleep(delay)

    monkeypatch.setattr(loop_module.asyncio, "sleep", sleep)
    ended = asyncio.run(_turn_stopped_when_asked(loop, streaming, over))
    assert ended == "interrupted"
    assert (provider.stream_calls if streaming else provider.calls) == 1


@pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streamed"])
def test_a_stop_that_never_cancels_leaves_no_turn_hanging(
    streaming: bool, fast_sleep: list[float]
) -> None:
    provider = _outage_provider(streaming)
    loop = _make_loop(provider)
    loop.start_no_call_once(lambda: True)
    events = asyncio.run(_collect(loop, "hi")) if streaming else [asyncio.run(loop.arun_turn("hi"))]
    assert events[-1].stop_reason == "provider_error"
    assert "stopped" in events[-1].error
    assert provider.calls == provider.stream_calls == 0
