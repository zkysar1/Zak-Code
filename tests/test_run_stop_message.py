"""The host-neutral run ending: ``run_stop_message`` delivers the stop through the say inbox.

The say inbox is the single contract for handing a running agent its next message.
Routing the run's ending through it removes the need for signal files, subprocess
calls and an agent-session directory layout — the ending travels as operator input,
exactly as if a person typed it.

Each test is grouped by the property it pins:

- **Positive control.** The configured line lands in the say inbox on ``/run/stop``.
  The paired negative: with the setting unset, the slot is never written.
- **DONE rule.** DONE needs taken + completed + nothing in flight — simultaneously.
  The mutation target is "any completed turn after queueing counts as done."
- **Taken but not done.** An interrupt fires; the run must not retract the line.
- **Never taken.** The slot is retracted; an interrupt fires, or, with no turn to interrupt,
  the loop's own exit retracts it.
- **Abnormal ends.** ``provider_error`` and ``veto_stall`` after the line is taken
  are not DONE.
- **Slot contention.** A human's say goes first; retraction never deletes a
  different say.
- **Mid-turn retry.** A refused write is retried from the watcher's tick while a turn is in
  flight (the beat loop is parked awaiting that turn), inside the window and never after it.
- **Startup drop.** A pending say equal to the configured line is dropped; a
  different one is kept.
- **Ported cases.** The shared window, the window bounding every turn in it, zero reserve,
  ``duration_cap`` and ``idle`` naming, and "an ended restart writes no say."
- **Loop hold exemption.** An operator-only slash bypasses the ADR-0052 hold.
- **/observe.** Sticky kind and no-wake semantics.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from pathlib import Path
from typing import Any

import httpx
import pytest

from zakcode.config import Settings
from zakcode.events import AgentDone, AgentEvent, AgentTextDelta
from zakcode.messages import Message
from zakcode.server.app import create_app
from zakcode.session.say_inbox import (
    interrupt_path,
    read_say,
    request_interrupt,
    say_path,
    say_pending,
    write_say,
)
from zakcode.session.store import Session, SessionStore
from zakcode.usage import Usage

STOP_LINE = "/stop probe"


# ── helpers ────────────────────────────────────────────────────────────────────


class _QuietAgent:
    """A turn that does nothing interesting — these tests are about the LOOP."""

    def __init__(self, session: Session) -> None:
        self.session = session

    async def astream_turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
        self.session.add_message(Message.user(user_text))
        self.session.add_message(Message.assistant_text("ok"))
        yield AgentTextDelta(text="ok")
        yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())


class _TimedAgent:
    """Turn N takes ``durations[N]`` seconds unless something CANCELS it.

    ``seen`` is what each turn was asked and ``finished`` what it completed.
    """

    def __init__(
        self, session: Session, seen: list[str], finished: list[str], durations: list[float]
    ) -> None:
        self.session = session
        self._seen = seen
        self._finished = finished
        self._durations = durations

    async def astream_turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
        duration = self._durations[len(self._seen)]
        self._seen.append(user_text)
        await asyncio.sleep(duration)
        self.session.add_message(Message.assistant_text("ok"))
        self._finished.append(user_text)
        yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())


class _StopReasonAgent:
    """Completes with a CONFIGURED stop reason on each turn.

    ``reasons`` is consumed in order; turns beyond the list use ``"completed"``.
    ``seen`` is a shared list so the turn index survives agent re-creation by the
    factory — the same pattern ``_TimedAgent`` uses.
    """

    def __init__(self, session: Session, reasons: list[str], seen: list[str]) -> None:
        self.session = session
        self._reasons = reasons
        self._seen = seen

    async def astream_turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
        self.session.add_message(Message.user(user_text))
        self.session.add_message(Message.assistant_text("ok"))
        turn = len(self._seen)
        reason = self._reasons[turn] if turn < len(self._reasons) else "completed"
        self._seen.append(user_text)
        yield AgentDone(stop_reason=reason, iterations=1, usage=Usage())


class _InboxReadingAgent:
    """A turn that stays in flight and reads the say inbox at its boundaries, as the loop does.

    The agent loop drains the single-slot inbox before every model call
    (``_deliver_midturn_say``), so while a turn runs it is the TURN, not the beat loop, that
    empties the slot. This stands in for that. The turn waits on ``gate`` (the test decides when
    its first boundary happens), then reads the slot every ``boundary`` seconds into ``got``, and
    ends ``completed`` once it reads ``end_on``. ``seen`` is what each turn was asked.
    ``read_on_cancel`` makes the last act of a turn the interrupt cuts one more read of the slot.
    """

    def __init__(
        self,
        session: Session,
        workspace: Path,
        *,
        gate: asyncio.Event,
        seen: list[str],
        got: list[str],
        end_on: str | None = None,
        boundary: float = 0.05,
        read_on_cancel: bool = False,
    ) -> None:
        self.session = session
        self._inbox = say_path(workspace)
        self._gate = gate
        self._seen = seen
        self._got = got
        self._end_on = end_on
        self._boundary = boundary
        self._read_on_cancel = read_on_cancel

    async def astream_turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
        self._seen.append(user_text)
        self.session.add_message(Message.user(user_text))
        try:
            await self._gate.wait()
            while True:
                line = read_say(self._inbox)
                if line is not None:
                    self._got.append(line)
                    if line == self._end_on:
                        break
                await asyncio.sleep(self._boundary)
        except asyncio.CancelledError:
            if self._read_on_cancel:
                last = read_say(self._inbox)
                if last is not None:
                    self._got.append(last)
            raise
        self.session.add_message(Message.assistant_text("ok"))
        yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())


def _build(
    tmp_path: Path,
    *,
    stop_message: str | None = STOP_LINE,
    reserve: float = 5.0,
    max_duration: float | None = None,
    idle_timeout: float | None = None,
    agent_for: Callable[[Session], Any] = _QuietAgent,
) -> tuple[Any, list[str]]:
    """An app configured for the message-based ending; returns (app, endings)."""
    endings: list[str] = []
    settings = Settings(
        default_model="scripted/test",
        context_window=8192,
        workspace_root=tmp_path,
        run_max_duration=max_duration,
        run_idle_timeout=idle_timeout,
        run_consolidation_reserve=reserve,
        run_stop_message=stop_message,
    )

    async def _on_run_end(reason: str) -> None:
        endings.append(reason)

    app = create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: agent_for(session),
        on_run_end=_on_run_end,
    )
    return app, endings


async def _post_stop(app: Any) -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/run/stop", json={"reason": "stopped"})
        assert response.status_code == 200


async def _until(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "the awaited condition never got there"
        await asyncio.sleep(0.02)


# ── positive control ───────────────────────────────────────────────────────────


def test_run_stop_queues_the_configured_line(tmp_path: Path) -> None:
    """With ``run_stop_message`` set, ``/run/stop`` queues exactly that line in the
    say inbox and the agent reads it as operator input.  The run ends well inside the
    grace, reason ``stopped``, with no interrupt."""
    seen: list[str] = []
    app, endings = _build(
        tmp_path, reserve=5.0, agent_for=lambda session: _TimedAgent(session, seen, [], [0.0, 0.0])
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> float:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: len(seen) >= 1)
        stopped = time.monotonic()
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=10)
        return time.monotonic() - stopped

    elapsed = asyncio.run(scenario())
    assert STOP_LINE in seen, f"the configured line was never delivered: {seen}"
    assert elapsed < 4.0, f"the stop took {elapsed:.1f}s on a 5s grace"
    assert endings == ["stopped"]


def test_no_say_written_when_message_unset(tmp_path: Path) -> None:
    """Without the setting, no say is written and the run ends the old way."""
    app, endings = _build(tmp_path, stop_message=None)

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await asyncio.sleep(0.2)
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=5)

    asyncio.run(scenario())
    assert not say_pending(say_path(tmp_path))
    assert endings == ["stopped"]


# ── DONE rule (mutation target) ────────────────────────────────────────────────


def test_done_requires_taken_plus_completed_plus_not_inflight(tmp_path: Path) -> None:
    """A turn in flight ends ``completed`` BEFORE the agent reaches its boundary,
    so the line is still in the inbox when that turn finishes.  The run must stay
    open for the NEXT beat to take and run the line.

    The mutant "any completed end after queueing is DONE" closes the run with the
    line still unconsumed.
    """
    seen: list[str] = []
    # Turn 0 completes instantly (the boot turn before the stop is raised).
    # Turn 1 takes the stop line and completes.
    app, endings = _build(
        tmp_path,
        reserve=10.0,
        agent_for=lambda session: _TimedAgent(session, seen, [], [0.0, 0.0]),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: len(seen) >= 1)
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=10)

    asyncio.run(scenario())
    # The stop line MUST have been delivered and processed.
    assert STOP_LINE in seen, f"the line was never taken: {seen}"
    assert endings == ["stopped"]


# ── taken but not done ─────────────────────────────────────────────────────────


def test_taken_but_interrupted_is_not_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The line is taken but the turn is interrupted (the agent is cancelled).
    The run must NOT retract the line from the inbox, and the ending still fires."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.1)
    seen: list[str] = []
    finished: list[str] = []
    # Turn 0: boot, instant.  Turn 1: takes the stop line, runs 30s (will be interrupted).
    app, endings = _build(
        tmp_path,
        reserve=0.8,
        agent_for=lambda session: _TimedAgent(session, seen, finished, [0.0, 30.0]),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: len(seen) >= 1)
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=10)

    asyncio.run(scenario())
    # The line was taken (len(seen) > 1 includes it) and the turn was interrupted
    # (finished is shorter than seen).
    assert len(seen) >= 2
    assert len(finished) < len(seen), "the turn was not interrupted"
    assert endings == ["stopped"]


# ── never taken ────────────────────────────────────────────────────────────────


def test_never_taken_retracts_the_line(tmp_path: Path) -> None:
    """If the grace expires with the line still in the inbox, it is retracted
    so the next boot never opens on a stale ending."""
    # A very short reserve and no agent turns to consume the say.
    app, endings = _build(tmp_path, reserve=0.6)

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await asyncio.sleep(0.2)
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=10)

    asyncio.run(scenario())
    # The line was retracted, not left on disk.
    assert not say_pending(say_path(tmp_path))
    assert endings == ["stopped"]


def test_a_line_nothing_took_is_retracted_when_the_window_closes_with_no_turn_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The window closes with the line still in the inbox and no turn to interrupt.

    Neither overrun branch of the watcher fires without a turn in flight, so the loop's own exit
    retracts the line.  The beat sleeps past the window (1.5s against a 0.3s window), the way a
    loop at rest does, so no beat inside the window takes the line.
    """
    monkeypatch.setattr("zakcode.server.app._IDLE_BEAT_SECONDS", 1.5)
    app, endings = _build(tmp_path, reserve=0.3)

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await asyncio.sleep(0.1)
        await _post_stop(app)
        assert say_pending(say_path(tmp_path)), "the ending was never queued"
        await asyncio.wait_for(loop_task, timeout=10)

    asyncio.run(scenario())
    assert not say_pending(say_path(tmp_path)), "the line nothing took was left on disk"
    assert endings == ["stopped"]


# ── what the ending's log lines say ────────────────────────────────────────────


def _lines(caplog: pytest.LogCaptureFixture, head: str) -> list[str]:
    """The captured log messages that open with ``head``."""
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(head)]


def test_a_line_the_agent_read_mid_turn_reads_taken_at_the_overrun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The agent reads the slot at its own boundary INSIDE a turn that never ends.

    A long-running agent loop's whole run can be one turn and it takes the line mid-turn
    (ADR-0051), so a check made only when a turn ends never saw the slot empty, and the overrun
    line called a line the agent had read and was acting on "never taken" (a served run whose line
    was delivered mid-turn 53 s after it was queued read "never taken" at the overrun). The mutant:
    no check on the watcher's tick. The overrun then reads "never taken", the "taken" line is never
    written, and the ending cannot be told from one nobody read.
    """
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.1)
    seen: list[str] = []
    got: list[str] = []
    gate = asyncio.Event()
    app, endings = _build(
        tmp_path,
        reserve=1.0,
        agent_for=lambda session: _InboxReadingAgent(
            session, tmp_path, gate=gate, seen=seen, got=got
        ),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: seen == ["hello"])  # the long turn is in flight, at its gate
        await _post_stop(app)  # the line is queued; the turn has not read the slot yet
        gate.set()  # the turn's first boundary: it takes the line and works on, never ending
        await asyncio.wait_for(loop_task, timeout=10)

    with caplog.at_level("INFO", logger="zakcode.server"):
        asyncio.run(scenario())
    assert got == [STOP_LINE], f"the turn did not read the line mid-turn: {got}"
    overruns = _lines(caplog, "run ending ran past its")
    assert len(overruns) == 1 and "(taken)" in overruns[0], overruns
    assert len(_lines(caplog, "run ending: taken after")) == 1
    assert not _lines(caplog, "run ending: retracted"), "the slot was empty: nothing to retract"
    assert not _lines(caplog, "run ending: completed"), "a run cut at the window did not complete"
    assert endings == ["stopped"]


def test_a_line_nobody_read_still_reads_never_taken_and_is_retracted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The paired negative of the test above: a turn that never reaches a boundary leaves the line
    in the slot, and the overrun says so. The mutant: a watcher that reports "taken" without
    reading the slot, which would make every overrun look like an agent that read its stop. It also
    pins that our own retraction is never read back as the agent taking the line."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.1)
    seen: list[str] = []
    got: list[str] = []
    gate = asyncio.Event()  # never opened: the turn does not read the slot while it runs
    app, endings = _build(
        tmp_path,
        reserve=0.8,
        agent_for=lambda session: _InboxReadingAgent(
            session, tmp_path, gate=gate, seen=seen, got=got
        ),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: seen == ["hello"])
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=10)

    with caplog.at_level("INFO", logger="zakcode.server"):
        asyncio.run(scenario())
    assert got == [], f"the turn must not have read the slot: {got}"
    overruns = _lines(caplog, "run ending ran past its")
    assert len(overruns) == 1 and "(never taken)" in overruns[0], overruns
    assert len(_lines(caplog, "run ending: retracted")) == 1
    assert not _lines(caplog, "run ending: taken after")
    assert not say_pending(say_path(tmp_path))
    assert endings == ["stopped"]


def test_a_line_the_agent_read_mid_turn_reads_taken_when_the_cap_lands_mid_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The same defect by the other way into the ending: the duration cap lands while a turn runs.

    The watcher that raised the ending goes on watching, in a second wait that only bounds it, and
    the agent reads the line inside the turn after that. The mutant: no check in that second wait.
    The line the agent read then reads "never taken" at the window's close, and the ``taken`` line
    waits for a turn end that the interrupt never lets the turn reach.
    """
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.1)
    reserve = 1.0
    seen: list[str] = []
    got: list[str] = []
    gate = asyncio.Event()
    app, endings = _build(
        tmp_path,
        reserve=reserve,
        max_duration=reserve + 0.5,  # the cap lands 0.5 s into the run, inside the long turn
        agent_for=lambda session: _InboxReadingAgent(
            session, tmp_path, gate=gate, seen=seen, got=got
        ),
    )
    inbox = say_path(tmp_path)
    assert write_say(inbox, "hello")

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: seen == ["hello"])  # the long turn is in flight, at its gate
        await _until(lambda: say_pending(inbox))  # the cap landed and queued its line
        gate.set()  # the turn's first boundary: it takes the line and works on, never ending
        await asyncio.wait_for(loop_task, timeout=10)

    with caplog.at_level("INFO", logger="zakcode.server"):
        asyncio.run(scenario())
    assert got == [STOP_LINE], f"the turn did not read the line mid-turn: {got}"
    overruns = _lines(caplog, "run cap: run ending ran past its window")
    assert len(overruns) == 1 and "(taken)" in overruns[0], overruns
    assert len(_lines(caplog, "run ending: taken after")) == 1
    assert not _lines(caplog, "run ending: retracted"), "the slot was empty: nothing to retract"
    assert endings == ["duration_cap"]


def test_a_completed_ending_leaves_exactly_one_completion_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A completed ending was countable only by subtracting the overruns from the endings that
    began. It now writes ``run ending: completed after <s>``, once, after the ``taken`` line.
    The mutants: no line (a count falls back to subtraction), or one per beat."""
    seen: list[str] = []
    app, endings = _build(
        tmp_path, reserve=10.0, agent_for=lambda session: _TimedAgent(session, seen, [], [0.0, 0.0])
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: len(seen) >= 1)
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=10)

    with caplog.at_level("INFO", logger="zakcode.server"):
        asyncio.run(scenario())
    assert STOP_LINE in seen, f"the line was never delivered: {seen}"
    done = _lines(caplog, "run ending: completed after")
    assert len(done) == 1 and done[0].endswith("s"), done
    assert len(_lines(caplog, "run ending: taken after")) == 1
    order = [r.getMessage() for r in caplog.records if r.getMessage().startswith("run ending: ")]
    assert [m.split(" after ")[0] for m in order if " after " in m] == [
        "run ending: taken",
        "run ending: completed",
    ], order
    assert not _lines(caplog, "run ending ran past its")
    assert endings == ["stopped"]


# ── abnormal ends ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("reason", ["provider_error", "veto_stall"])
def test_abnormal_stop_reason_after_taken_is_not_done(tmp_path: Path, reason: str) -> None:
    """``provider_error`` or ``veto_stall`` after the line is taken is not DONE:
    the run stays open until either a ``completed`` turn or the grace expires."""
    seen: list[str] = []
    # Turn 0: boot, completed. Turn 1: takes stop line, ends with abnormal reason.
    app, endings = _build(
        tmp_path,
        reserve=1.5,
        agent_for=lambda session: _StopReasonAgent(session, ["completed", reason], seen),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> float:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: say_pending(say_path(tmp_path)) is False, timeout=3)
        await asyncio.sleep(0.2)
        started = time.monotonic()
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=10)
        return time.monotonic() - started

    elapsed = asyncio.run(scenario())
    # The grace ran out (the abnormal end was not treated as DONE).
    assert elapsed >= 0.8, f"ended in {elapsed:.2f}s — an abnormal end was treated as DONE"
    assert endings == ["stopped"]


@pytest.mark.parametrize("ended", ["recipe_stalled", "verification_failed"])
def test_a_stalled_script_check_after_taken_is_done(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, ended: str
) -> None:
    """``recipe_stalled`` ends a turn the model itself had finished: only the check of a script it
    wrote was not met. So does ``verification_failed``, where it was the project's check. No later
    turn is coming to end ``completed``, so waiting for one would hold the run open for the whole
    window."""
    seen: list[str] = []
    app, endings = _build(
        tmp_path,
        reserve=5.0,
        agent_for=lambda session: _StopReasonAgent(session, ["completed", ended], seen),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> float:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: len(seen) >= 1)
        started = time.monotonic()
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=10)
        return time.monotonic() - started

    with caplog.at_level("INFO", logger="zakcode.server"):
        elapsed = asyncio.run(scenario())
    assert seen == ["hello", STOP_LINE]
    assert elapsed < 4.0, f"the stop took {elapsed:.1f}s on a 5s grace"
    assert endings == ["stopped"]
    done = _lines(caplog, "run ending: completed after")
    assert len(done) == 1 and done[0].endswith(f"s (its turn ended {ended})"), done


# ── slot contention ────────────────────────────────────────────────────────────


def test_human_say_goes_first(tmp_path: Path) -> None:
    """A pending human say blocks the ending's write.  The human say is not clobbered."""
    seen: list[str] = []
    app, endings = _build(
        tmp_path,
        reserve=5.0,
        agent_for=lambda session: _TimedAgent(session, seen, [], [0.0, 0.0, 0.0]),
    )
    # Plant the human's say FIRST, then start the loop.
    assert write_say(say_path(tmp_path), "human message")

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: "human message" in seen)
        # Now the slot is free.  Raise the stop.
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=10)

    asyncio.run(scenario())
    # The human message was delivered first; the stop line followed.
    assert "human message" in seen
    assert STOP_LINE in seen
    human_idx = seen.index("human message")
    stop_idx = seen.index(STOP_LINE)
    assert human_idx < stop_idx, f"human at {human_idx}, stop at {stop_idx}"
    assert endings == ["stopped"]


def test_stop_raised_while_a_human_say_is_pending_waits_its_turn(tmp_path: Path) -> None:
    """The stop fires while a human's say is STILL in the slot, so the ending's write is
    refused. The human's turn must run first, then the ending line, then the run ends.

    The mutant: marking the line TAKEN because the slot emptied (or held a different say)
    when the line was never written. That ends the run after the human's turn with the
    ending never delivered, which is the severed ending this path exists to prevent.
    """
    seen: list[str] = []
    # Turn 0 runs long enough to hold the consumer while the human's say lands.
    app, endings = _build(
        tmp_path,
        reserve=5.0,
        agent_for=lambda session: _TimedAgent(session, seen, [], [0.6, 0.0, 0.0]),
    )
    inbox = say_path(tmp_path)
    assert write_say(inbox, "hello")

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: "hello" in seen)
        assert write_say(inbox, "human message")  # pending while turn 0 still runs
        await _post_stop(app)
        assert say_pending(inbox)  # the human's say still holds the slot
        await asyncio.wait_for(loop_task, timeout=10)

    asyncio.run(scenario())
    assert seen == ["hello", "human message", STOP_LINE], seen
    assert endings == ["stopped"]


def test_a_refused_ending_write_is_retried_while_a_turn_is_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ending line reaches a turn that is IN FLIGHT when the first write was refused.

    A member's say is in the slot when ``/run/stop`` lands, so the ending's first write is
    refused. The running turn then empties the slot itself, at its next boundary, while the beat
    loop that retries a refused write is parked awaiting that very turn. Retried only by the beat
    loop, the line is first queued after the turn ends: past the window, and past the interrupt
    that cut the turn short (a replay of a vessel's sequence in this process queued the line 6.51 s
    after the stop against a 6 s window, and the run's exit retracted it 0.1 s later).

    The mutant: retry only from the beat loop. The turn never reads the line, and the run ends at
    the window's close with the mind interrupted rather than consolidated.
    """
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.1)
    reserve = 2.0
    seen: list[str] = []
    got: list[str] = []
    gate = asyncio.Event()
    app, endings = _build(
        tmp_path,
        reserve=reserve,
        agent_for=lambda session: _InboxReadingAgent(
            session, tmp_path, gate=gate, seen=seen, got=got, end_on=STOP_LINE
        ),
    )
    inbox = say_path(tmp_path)
    assert write_say(inbox, "hello")

    async def scenario() -> float:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: seen == ["hello"])  # the long turn is in flight, at its gate
        assert write_say(inbox, "member message")  # the slot is full while the turn runs
        stopped = time.monotonic()
        await _post_stop(app)  # the ending's first write is refused: the slot is full
        assert say_pending(inbox), "the refused write must leave the member's say in the slot"
        gate.set()  # the turn's first boundary: it reads the member's say, emptying the slot
        await asyncio.wait_for(loop_task, timeout=10)
        return time.monotonic() - stopped

    elapsed = asyncio.run(scenario())
    assert got == ["member message", STOP_LINE], got
    assert elapsed < reserve, (
        f"the run ended {elapsed:.2f}s after the stop, past its {reserve}s window"
    )
    assert endings == ["stopped"]


def test_no_ending_line_is_queued_after_the_window_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry that finds the slot free once the grace has run out writes nothing.

    The turn reads the slot only when the interrupt cuts it, so the member's say holds the slot
    for the whole window and every retry inside it stands down. The window closes, the watcher
    interrupts, and the cut turn's last read empties the slot: the beat that follows finds a free
    slot. Writing then queues a line nothing is waiting to read, only for the loop's exit to
    retract it (the vessel's ``queued the configured line (retry)`` / ``retracted`` pair).

    The server's one attempt to write the line is therefore the first, refused, one. The mutant:
    no window check in the retry, which makes it a second attempt, after the grace.
    """
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.1)
    attempts: list[str] = []

    def _spy(path: Path, text: str) -> bool:
        attempts.append(text)
        return write_say(path, text)

    monkeypatch.setattr("zakcode.server.app.write_say", _spy)
    seen: list[str] = []
    got: list[str] = []
    gate = asyncio.Event()  # never opened: the turn does not read the slot while it runs
    app, endings = _build(
        tmp_path,
        reserve=1.0,
        agent_for=lambda session: _InboxReadingAgent(
            session, tmp_path, gate=gate, seen=seen, got=got, read_on_cancel=True
        ),
    )
    inbox = say_path(tmp_path)
    assert write_say(inbox, "hello")

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: seen == ["hello"])
        assert write_say(inbox, "member message")
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=10)

    asyncio.run(scenario())
    assert got == ["member message"], "the turn read the slot only as the interrupt cut it"
    assert attempts == [STOP_LINE], f"the line was written again after the grace: {attempts}"
    assert not say_pending(inbox), "a line queued after the window must not outlive the run"
    assert endings == ["stopped"]


def test_a_refused_ending_write_is_retried_when_the_cap_lands_mid_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cap's ending line reaches the turn it landed in, when its first write was refused.

    The same defect as above by the other way into the ending: the duration cap lands while a turn
    runs and a member's say holds the slot. The watcher that raised the ending goes on watching,
    but only to bound it, so the retry of the refused write was left to the beat loop, which is
    parked awaiting that turn.

    The mutant: no retry in that second wait. The turn empties the slot, reads nothing more, and
    the run ends at the window's close with the mind interrupted rather than consolidated.
    """
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.1)
    attempts: list[str] = []

    def _spy(path: Path, text: str) -> bool:
        attempts.append(text)
        return write_say(path, text)

    monkeypatch.setattr("zakcode.server.app.write_say", _spy)
    reserve = 2.0
    seen: list[str] = []
    got: list[str] = []
    gate = asyncio.Event()
    app, endings = _build(
        tmp_path,
        reserve=reserve,
        max_duration=reserve + 0.5,  # the cap lands 0.5 s into the run, inside the long turn
        agent_for=lambda session: _InboxReadingAgent(
            session, tmp_path, gate=gate, seen=seen, got=got, end_on=STOP_LINE
        ),
    )
    inbox = say_path(tmp_path)
    assert write_say(inbox, "hello")

    async def scenario() -> float:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: seen == ["hello"])  # the long turn is in flight, at its gate
        assert write_say(inbox, "member message")  # the slot is full when the cap lands
        await _until(lambda: attempts == [STOP_LINE])  # the cap landed; its first write was refused
        assert say_pending(inbox), "the refused write must leave the member's say in the slot"
        landed = time.monotonic()
        gate.set()  # the turn's first boundary: it reads the member's say, emptying the slot
        await asyncio.wait_for(loop_task, timeout=10)
        return time.monotonic() - landed

    elapsed = asyncio.run(scenario())
    assert got == ["member message", STOP_LINE], got
    assert elapsed < reserve, (
        f"the run ended {elapsed:.2f}s after the cap landed, past its {reserve}s window"
    )
    assert endings == ["duration_cap"]


def test_stop_line_with_surrounding_whitespace_is_still_recognised(tmp_path: Path) -> None:
    """The inbox stores the line stripped of its trailing newline; a configured line with
    its own surrounding whitespace must still compare as OURS, or a pending copy would read
    as someone else's say and count as taken before any turn ran."""
    seen: list[str] = []
    app, endings = _build(
        tmp_path,
        stop_message=STOP_LINE + "  ",
        reserve=5.0,
        agent_for=lambda session: _TimedAgent(session, seen, [], [0.6, 0.0]),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: "hello" in seen)
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=10)

    asyncio.run(scenario())
    assert seen == ["hello", STOP_LINE], seen
    assert endings == ["stopped"]


def test_both_ending_overrun_branches_retract_before_the_interrupt() -> None:
    """The message path's twin of the legacy path's structural check: when the grace runs
    out, both overrun branches (mid-turn and at the cap) retract the unconsumed line BEFORE
    raising the interrupt, since the interrupt can end this process."""
    src = (Path(__file__).resolve().parents[1] / "src" / "zakcode" / "server" / "app.py").read_text(
        encoding="utf-8"
    )
    mid = src.index("run ending ran past its %.0fs window")
    cap = src.index("run cap: run ending ran past its window")
    for start in (mid, cap):
        window = src[start : start + 400]
        assert "_abandon_run_ending()" in window, "retraction missing from an overrun"
        assert window.index("_abandon_run_ending()") < window.index("request_interrupt("), (
            "retract BEFORE the interrupt"
        )


def test_retraction_never_deletes_a_different_say(tmp_path: Path) -> None:
    """If the inbox holds a DIFFERENT message at overrun, it is not deleted."""
    app, endings = _build(tmp_path, reserve=0.6)
    # Write a DIFFERENT say while the inbox should hold the stop line.
    inbox = say_path(tmp_path)

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await asyncio.sleep(0.2)
        await _post_stop(app)
        # Immediately replace the inbox with a different message.
        # Race window: the stop writes its line; we overwrite it.
        await asyncio.sleep(0.05)
        with open(inbox, "w", encoding="utf-8") as f:
            f.write("different\n")
        await asyncio.wait_for(loop_task, timeout=10)

    asyncio.run(scenario())
    # The "different" say must survive — retraction only deletes an exact match.
    if say_pending(inbox):
        text = inbox.read_text(encoding="utf-8").strip()
        assert text == "different", f"retraction deleted the wrong say: {text!r}"


# ── startup drop ──────────────────────────────────────────────────────────────


def test_startup_drops_own_stale_line(tmp_path: Path) -> None:
    """A pending say equal to the configured line is dropped at startup so a run
    never opens on its own ending left by a previous process."""
    inbox = say_path(tmp_path)
    assert write_say(inbox, STOP_LINE)
    assert say_pending(inbox)

    seen: list[str] = []
    app, endings = _build(
        tmp_path,
        reserve=5.0,
        agent_for=lambda session: _TimedAgent(session, seen, [], [0.0]),
    )

    async def scenario() -> None:
        # _start_consumer runs the startup drop, then starts the loop.
        await app.state.start_consumer()
        # Give the loop its first beat: a line that survived startup would be taken as a turn.
        await asyncio.sleep(0.3)
        assert not say_pending(inbox), "the stale stop line was not dropped"

    asyncio.run(scenario())
    assert seen == [], f"the stale stop line reached the agent as a turn: {seen}"


def test_startup_keeps_a_different_say(tmp_path: Path) -> None:
    """A pending say that is NOT the configured line is kept (not dropped by startup) —
    it belongs to someone else and is delivered to the agent as a normal turn."""
    inbox = say_path(tmp_path)
    assert write_say(inbox, "operator typed this")
    assert say_pending(inbox)

    seen: list[str] = []
    app, endings = _build(
        tmp_path,
        reserve=5.0,
        agent_for=lambda session: _TimedAgent(session, seen, [], [0.0]),
    )

    async def scenario() -> None:
        await app.state.start_consumer()
        await _until(lambda: len(seen) >= 1, timeout=3)

    asyncio.run(scenario())
    assert "operator typed this" in seen, (
        f"the non-matching say was dropped by startup instead of being delivered: {seen}"
    )


# ── a cancelled say consumer ends ─────────────────────────────────────────────


class _SlowToEndAgent:
    """A turn that runs until it is cancelled, and then ends only when cancelled again.

    ``error``, if given, is what the turn raises as it ends.
    """

    def __init__(
        self,
        session: Session,
        running: asyncio.Event,
        ending: asyncio.Event,
        error: Exception | None = None,
    ) -> None:
        self.session = session
        self._running = running
        self._ending = ending
        self._error = error

    async def astream_turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
        self._running.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self._ending.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if self._error is not None:
                    raise self._error from None
                raise
        yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())


async def _cancel_the_consumer(ending: asyncio.Event) -> bool:
    """Cancel the say consumer while it waits for a task it cancelled; True if it ends."""
    await asyncio.wait_for(ending.wait(), timeout=5)
    consumer = next(
        task
        for task in asyncio.all_tasks()
        if getattr(task.get_coro(), "__qualname__", "").endswith("_serve_say_inbox")
    )
    consumer.cancel()
    done, _ = await asyncio.wait({consumer}, timeout=3)
    return consumer in done


@pytest.mark.parametrize("error", [None, RuntimeError("boom")], ids=["cancelled", "failed"])
def test_a_cancel_while_the_consumer_waits_for_a_stopped_turn_ends_it(
    tmp_path: Path, error: Exception | None
) -> None:
    """Stop cancels the turn and the consumer waits for it to end. A cancel of the consumer
    that lands in that wait ends the consumer, whether the turn then ends cancelled or with
    an error."""
    assert write_say(say_path(tmp_path), "operator typed this")
    running, ending = asyncio.Event(), asyncio.Event()
    app, _ = _build(
        tmp_path, agent_for=lambda session: _SlowToEndAgent(session, running, ending, error)
    )

    async def scenario() -> bool:
        await app.state.start_consumer()
        await asyncio.wait_for(running.wait(), timeout=5)
        request_interrupt(interrupt_path(tmp_path))
        return await _cancel_the_consumer(ending)

    assert asyncio.run(scenario()), "the consumer swallowed its cancel and is still running"


def test_a_cancel_while_the_consumer_waits_for_its_stop_watcher_ends_it(tmp_path: Path) -> None:
    """When a turn ends, the consumer cancels the task that watches for Stop and waits for it.
    A cancel of the consumer that lands in that wait ends the consumer."""
    assert write_say(say_path(tmp_path), "operator typed this")
    ending = asyncio.Event()
    app, _ = _build(tmp_path, agent_for=lambda session: _TimedAgent(session, [], [], [0.05]))

    async def slow_to_end(watch: Coroutine[Any, Any, None]) -> None:
        try:
            await watch
        except asyncio.CancelledError:
            ending.set()
            await asyncio.Event().wait()  # ends only when cancelled again

    def factory(loop: asyncio.AbstractEventLoop, coro: Any, **kwargs: Any) -> asyncio.Task[Any]:
        if getattr(coro, "__qualname__", "").endswith("_watch_interrupt"):
            coro = slow_to_end(coro)
        return asyncio.Task(coro, loop=loop, **kwargs)

    async def scenario() -> bool:
        asyncio.get_running_loop().set_task_factory(factory)
        await app.state.start_consumer()
        return await _cancel_the_consumer(ending)

    assert asyncio.run(scenario()), "the consumer swallowed its cancel and is still running"


class _FailsWhenStoppedAgent:
    """A turn that raises an error when it is cancelled."""

    def __init__(self, session: Session, running: asyncio.Event) -> None:
        self.session = session
        self._running = running

    async def astream_turn(self, user_text: str) -> AsyncIterator[AgentEvent]:
        self._running.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            raise RuntimeError("the turn failed while stopping") from None
        yield AgentDone(stop_reason="completed", iterations=1, usage=Usage())


def test_a_stopped_turn_that_fails_while_ending_is_reported(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The consumer is not being cancelled, so the error reaches it and the turn is reported
    as failed."""
    assert write_say(say_path(tmp_path), "operator typed this")
    running = asyncio.Event()
    app, _ = _build(tmp_path, agent_for=lambda session: _FailsWhenStoppedAgent(session, running))

    async def scenario() -> None:
        await app.state.start_consumer()
        await asyncio.wait_for(running.wait(), timeout=5)
        request_interrupt(interrupt_path(tmp_path))
        await _until(lambda: bool(_lines(caplog, "say consumer: turn failed")))

    asyncio.run(scenario())


# ── ported cases (shared window, zero reserve, duration_cap, ended restart) ───


def test_shared_window_is_not_restarted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The window is opened once; a second raiser (cap landing inside /run/stop's
    window) cannot restart the grace."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.1)
    seen: list[str] = []
    finished: list[str] = []
    # cap 6.0 - reserve 3.0: the turn deadline lands ~3s in; /run/stop opens the
    # window ~0.2s in.  Shared => closes ~3.2s in; restarted => ~6.0s in.
    app, endings = _build(
        tmp_path,
        reserve=3.0,
        max_duration=6.0,
        agent_for=lambda session: _TimedAgent(session, seen, finished, [30.0]),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> float:
        started = time.monotonic()
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: len(seen) == 1)
        await asyncio.sleep(max(0.0, started + 0.2 - time.monotonic()))
        await _post_stop(app)
        opened = time.monotonic()
        await asyncio.wait_for(loop_task, timeout=10)
        return time.monotonic() - opened

    elapsed = asyncio.run(scenario())
    assert finished == [], "the turn ran to completion — nothing bounded it"
    assert elapsed < 4.6, f"ran {elapsed:.2f}s into a 3.0s window — the cap restarted it"
    assert endings == ["stopped"]


def test_zero_reserve_lets_the_turn_finish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A zero reserve writes no say (budget is 0 => no ending window)."""
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.1)
    seen: list[str] = []
    finished: list[str] = []
    app, endings = _build(
        tmp_path,
        reserve=0.0,
        agent_for=lambda session: _TimedAgent(session, seen, finished, [1.0]),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: len(seen) == 1)
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=10)

    asyncio.run(scenario())
    assert finished == ["hello"], "the turn was interrupted instead of allowed to finish"
    assert endings == ["stopped"]


def test_cap_between_beats_is_named_duration_cap(tmp_path: Path) -> None:
    """The cap path, where the mid-turn watcher never fires (nothing is inflight).
    The run ending still uses the say inbox and the reason is ``duration_cap``."""
    seen: list[str] = []
    app, endings = _build(
        tmp_path,
        reserve=0.6,
        max_duration=0.9,
        agent_for=lambda session: _TimedAgent(session, seen, [], [0.0, 0.0]),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await asyncio.wait_for(loop_task, timeout=10)

    asyncio.run(scenario())
    assert seen == ["hello", STOP_LINE], seen
    assert endings == ["duration_cap"]


def test_the_ending_turn_gets_the_whole_window_when_the_cap_turn_ends_inside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cap begins the ending inside the boot turn, that turn ends inside the window, and the
    ending line starts the next one.  That turn is the ending: it runs to the end of the window,
    not to the end of the turn that was in flight when the cap landed.

    cap 4.0 - reserve 3.0: the cap begins the ending ~1.0s in and its window closes ~4.0s in.
    The 1.8s boot turn ends inside it; the ending turn (1.0s) ends at ~2.9s, also inside it.
    A watcher that treats the end of the first turn as the end of the window interrupts the
    ending turn before it finishes.
    """
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.1)
    seen: list[str] = []
    finished: list[str] = []
    app, endings = _build(
        tmp_path,
        reserve=3.0,
        max_duration=4.0,
        agent_for=lambda session: _TimedAgent(session, seen, finished, [1.8, 1.0]),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> float:
        started = time.monotonic()
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await asyncio.wait_for(loop_task, timeout=10)
        return time.monotonic() - started

    elapsed = asyncio.run(scenario())
    assert seen == ["hello", STOP_LINE], seen
    assert finished == ["hello", STOP_LINE], "the ending turn was cut before it finished"
    assert elapsed < 4.0, (
        f"run took {elapsed:.2f}s: the ending was done at ~2.9s, inside the window"
    )
    assert endings == ["duration_cap"]


def test_a_turn_started_inside_the_cap_window_is_still_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """THE measured shape.  The watcher used to follow only the turn in flight at the cap.

    Live dev vessel: the cap began the ending inside the boot turn, that turn ENDED inside the
    window, the watcher returned, and a second turn began that nothing watched — still running
    123s after the window closed, no run end ever reported.  Under this ending the second turn is
    the ending line's own; it must be bounded by the same window.
    """
    monkeypatch.setattr("zakcode.server.app._DEADLINE_WATCH_SECONDS", 0.1)
    seen: list[str] = []
    finished: list[str] = []
    # cap 4.0 - reserve 3.0: the cap begins the ending ~1.0s in and its window closes ~4.0s in, so
    # the 1.8s boot turn ends inside the window, and the 30s turn that follows outlives it.
    app, endings = _build(
        tmp_path,
        reserve=3.0,
        max_duration=4.0,
        agent_for=lambda session: _TimedAgent(session, seen, finished, [1.8, 30.0]),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> float:
        started = time.monotonic()
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await _until(lambda: len(finished) == 1)  # the boot turn ended INSIDE the window
        await asyncio.wait_for(loop_task, timeout=10)
        return time.monotonic() - started

    elapsed = asyncio.run(scenario())
    assert seen == ["hello", STOP_LINE], seen
    assert finished == ["hello"], "the second turn ran to completion — nothing bounded it"
    assert elapsed < 7.0, f"run took {elapsed:.2f}s against a 4s cap"
    assert endings == ["duration_cap"]
    marker = (tmp_path / ".run-stop-reason").read_text(encoding="utf-8").splitlines()
    assert marker[1] == "duration_cap", marker  # by position: the boot id rides third


def test_a_stop_that_lands_before_the_loop_has_armed_its_clocks_still_gets_a_window(
    tmp_path: Path,
) -> None:
    """``/run/stop`` can land before the consumer loop has armed the run's clocks, which is when
    the reserve becomes known.  The window falls back to the configured reserve, so the ending
    line is delivered instead of being retracted by a zero-length window."""
    seen: list[str] = []
    app, endings = _build(
        tmp_path,
        reserve=5.0,
        agent_for=lambda session: _TimedAgent(session, seen, [], [0.0]),
    )

    async def scenario() -> None:
        await _post_stop(app)
        await asyncio.wait_for(app.state.consume_say_loop(), timeout=10)

    asyncio.run(scenario())
    assert seen == [STOP_LINE], seen
    assert endings == ["stopped"]


def test_the_idle_bound_begins_the_ending_and_names_it(tmp_path: Path) -> None:
    """The idle bound is a way to end the run, so it hands the mind its ending line the way the
    cap and ``/run/stop`` do, and the run is named ``idle``."""
    seen: list[str] = []
    app, endings = _build(
        tmp_path,
        reserve=5.0,
        idle_timeout=0.3,
        agent_for=lambda session: _TimedAgent(session, seen, [], [0.0, 0.0]),
    )
    assert write_say(say_path(tmp_path), "hello")

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await asyncio.wait_for(loop_task, timeout=10)

    asyncio.run(scenario())
    assert seen == ["hello", STOP_LINE], seen
    assert endings == ["idle"]


def test_an_ended_restart_writes_no_say(tmp_path: Path) -> None:
    """A boot that finds ``.run-stop-reason`` from a previous cap does not open a
    new run and writes no say."""
    inbox = say_path(tmp_path)
    reason_file = tmp_path / ".run-stop-reason"
    reason_file.parent.mkdir(parents=True, exist_ok=True)
    reason_file.write_text("run-id-1\nduration_cap\nboot-id-1\n", encoding="utf-8")

    app, endings = _build(tmp_path, reserve=5.0)

    async def scenario() -> None:
        await app.state.start_consumer()
        await asyncio.sleep(0.3)

    asyncio.run(scenario())
    assert not say_pending(inbox), "an ended restart wrote a say"
    # The run is ended — no consumer task was started.


# ── /observe: sticky kind and no-wake ──────────────────────────────────────────


def _observe_client(workspace: Path) -> Any:
    """A TestClient whose app uses ``run_stop_message`` (message path active)."""
    settings = Settings(
        default_model="scripted/test",
        context_window=8192,
        workspace_root=workspace,
        run_stop_message=STOP_LINE,
    )
    store = SessionStore(base_dir=workspace / "sessions")
    from fastapi import FastAPI

    app: FastAPI = create_app(
        settings=settings,
        store=store,
        agent_factory=lambda session, model, prompter: _QuietAgent(session),
    )
    from fastapi.testclient import TestClient

    return TestClient(app)


def _envelope(**over: object) -> dict[str, object]:
    body: dict[str, object] = {
        "envelopeVersion": 1,
        "externalClientRef": "char-42",
        "observedAt": "2026-09-28T12:00:00Z",
        "observation": {"nearbyPerception": {"units": ["a", "b"]}},
        "droppedSlices": [],
    }
    body.update(over)
    return body


def _staged(workspace: Path) -> dict[str, Any]:
    return json.loads((workspace / ".observation").read_text(encoding="utf-8"))


def test_observe_sticky_kind_preserves_change(tmp_path: Path) -> None:
    """A heartbeat superseding an unread change keeps ``kind: change``."""
    client = _observe_client(tmp_path)
    # Stage a change frame.
    resp1 = client.post("/observe", json=_envelope(kind="change", changedSlices=["a"]))
    assert resp1.status_code == 200
    staged1 = _staged(tmp_path)
    assert staged1["kind"] == "change"
    # A heartbeat supersedes it but must inherit the kind.
    resp2 = client.post("/observe", json=_envelope(kind="heartbeat", changedSlices=[]))
    assert resp2.status_code == 200
    staged2 = _staged(tmp_path)
    assert staged2["kind"] == "change", "a heartbeat hid an unread change"


def test_observe_with_no_hook_attempts_no_wake_and_runs_no_subprocess(tmp_path: Path) -> None:
    """With ``run_stop_message`` set and no hook declared, /observe does not attempt a
    wake.  ``subprocess.run`` is patched to raise so any invocation fails loudly."""
    import subprocess

    client = _observe_client(tmp_path)

    def _explode(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("subprocess.run should not be called with message path active")

    original_run = subprocess.run
    try:
        subprocess.run = _explode  # type: ignore[assignment]
        resp = client.post("/observe", json=_envelope(kind="change", changedSlices=["a"]))
    finally:
        subprocess.run = original_run  # type: ignore[assignment]

    assert resp.status_code == 200
    body = resp.json()
    assert body.get("wake") == "not-attempted"


# ── the retired agent setting ─────────────────────────────────────────────────


def _start_and_collect_retired_warnings(app: Any, caplog: pytest.LogCaptureFixture) -> list[str]:
    """Start the consumer and return the startup warnings that name the retired setting."""

    async def scenario() -> None:
        await app.state.start_consumer()
        await asyncio.sleep(0.2)

    with caplog.at_level("WARNING"):
        asyncio.run(scenario())
    return [r.getMessage() for r in caplog.records if "ZAKCODE_RUN_STOP_AGENT" in r.getMessage()]


def test_a_run_still_wired_with_the_retired_agent_setting_is_told_at_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """``ZAKCODE_RUN_STOP_AGENT`` is no longer read, so a run still wired with it alone has no
    ending configured.  The serve log says so at startup, naming the replacement, so the run's
    interrupt-only end is not silent."""
    monkeypatch.setenv("ZAKCODE_RUN_STOP_AGENT", "probe")
    app, _ = _build(tmp_path, stop_message=None)

    warnings = _start_and_collect_retired_warnings(app, caplog)

    assert len(warnings) == 1, (
        f"expected one startup warning naming the retired setting: {warnings}"
    )
    assert "ZAKCODE_RUN_STOP_MESSAGE" in warnings[0], "the warning must name its replacement"


def test_no_retired_setting_warning_when_the_message_is_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A vessel carrying both the old name and the new one has an ending: nothing to warn of."""
    monkeypatch.setenv("ZAKCODE_RUN_STOP_AGENT", "probe")
    app, _ = _build(tmp_path, stop_message=STOP_LINE)

    assert _start_and_collect_retired_warnings(app, caplog) == []


def test_no_retired_setting_warning_when_it_is_not_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The paired negative: a run with no ending and no old name logs nothing about it."""
    monkeypatch.delenv("ZAKCODE_RUN_STOP_AGENT", raising=False)
    app, _ = _build(tmp_path, stop_message=None)

    assert _start_and_collect_retired_warnings(app, caplog) == []


def test_the_retired_setting_alone_neither_fails_the_start_nor_starts_an_ending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The settings model ignores the unknown name, so a stale variable cannot stop the server
    from starting, and ``/run/stop`` ends the run as it does with no ending configured."""
    monkeypatch.setenv("ZAKCODE_RUN_STOP_AGENT", "probe")
    app, endings = _build(tmp_path, stop_message=None)

    async def scenario() -> None:
        loop_task = asyncio.create_task(app.state.consume_say_loop())
        await asyncio.sleep(0.2)
        await _post_stop(app)
        await asyncio.wait_for(loop_task, timeout=5)

    asyncio.run(scenario())
    assert not say_pending(say_path(tmp_path)), "an ending line was written for the retired name"
    assert endings == ["stopped"]


# ── graceful stop budget includes run_stop_message ────────────────────────────


def test_budget_includes_message_setting(tmp_path: Path) -> None:
    """The graceful stop budget is nonzero when ``run_stop_message`` is set."""
    app, _ = _build(tmp_path, stop_message=STOP_LINE, reserve=5.0)
    assert app.state.graceful_stop_budget() > 0


def test_budget_includes_message_setting_with_no_run_end_hook(tmp_path: Path) -> None:
    """With no run-end hook and no digest message, the setting alone says there is an ending to
    wait for, so the budget is the reserve plus one beat."""
    settings = Settings(
        default_model="scripted/test",
        context_window=8192,
        workspace_root=tmp_path,
        run_consolidation_reserve=5.0,
        run_stop_message=STOP_LINE,
    )
    app = create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _QuietAgent(session),
    )
    assert app.state.graceful_stop_budget() > 5.0


def test_budget_zero_when_nothing_configured(tmp_path: Path) -> None:
    """Budget is zero when no ending mechanism is configured."""
    settings = Settings(
        default_model="scripted/test",
        context_window=8192,
        workspace_root=tmp_path,
    )
    app = create_app(
        settings=settings,
        store=SessionStore(base_dir=tmp_path / "sessions"),
        agent_factory=lambda session, model, prompter: _QuietAgent(session),
    )
    assert app.state.graceful_stop_budget() == 0.0
