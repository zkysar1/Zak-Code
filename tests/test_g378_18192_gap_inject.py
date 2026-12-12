"""Verification for g-378-18192: the first-delivery control survives slow runners and catches the mutation.

Two scenarios against the same control that now reads the WAIT the production code makes
(``asyncio.sleep`` bracketed by the production stamp) instead of the wall clock between
provider calls:

- scenario 1 (the flake's shape): each provider call burns 0.7 s of delivery work —
  more than the CI runner ever measured (0.562–0.672 s, run 48603150824) — and the
  control must still pass. A wall-clock floor cannot distinguish slow work from a
  wait; the sleep the code actually makes is runner-speed independent, so it does.
- scenario 2 (the mutation): the first delivery is made to wait out the bound before its
  provider call, exactly the defect the control exists to catch — and the control must
  fail. The mutation is a stamp read inside ``_deliver_urgent``'s ``time.monotonic``,
  the production read the wait is computed from, so it cannot be caught by the spy
  (which only sees the sleep, and the sleep still happens).

The mutation test drives the REAL code with a monkeypatched ``time.monotonic`` — no
source edit — so it can be re-run against any future version of the control.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

import zakcode.agent.loop as loop_module
from tests.test_loop_observation import _DONE, _all_text, _loop
from tests.test_urgent_events import (
    _SleepSpy,
    _StageUrgent,
    _Timed,
    _event,
    _perceived,
    _urgent_call,
)
from zakcode.providers.base import LLMResult


class _SlowTimed(_Timed):
    """A provider whose every call burns ``delay`` seconds of delivery work first.

    The burn is plain ``time.sleep`` in the default executor — NOT ``asyncio.sleep`` —
    because the control's spy wraps the loop's ``asyncio`` and any sleep it observes is
    recorded as a bound wait. Delivery work on a real runner is CPU/IO, not a sleep the
    loop makes; the burn must be invisible to the spy so the ONLY waits recorded are the
    ones the production code makes.
    """

    def __init__(self, results: list[LLMResult], delay: float) -> None:
        super().__init__(results)
        self._delay = delay

    async def acomplete(self, messages: Any, **kwargs: Any) -> LLMResult:  # type: ignore[override]
        await asyncio.get_running_loop().run_in_executor(None, time.sleep, self._delay)
        return await super().acomplete(messages, **kwargs)


def _control_asserts(spy: _SleepSpy) -> None:
    """The control's own assertions, in the production test's order, re-run here."""
    bound = loop_module._URGENT_INTERVAL_S
    first_delivered_waits = [w for w in spy.waits if w["stamp_before"] is None]
    assert not first_delivered_waits, (
        f"control: the FIRST delivery waited {first_delivered_waits} before its call"
    )
    second_delivered_waits = [w for w in spy.waits if w["stamp_before"] is not None]
    assert len(second_delivered_waits) == 1, (
        "the second delivery did not wait out the bound exactly once"
    )
    assert second_delivered_waits[0]["delay"] >= bound - 0.05, (
        f"the second delivery's wait {second_delivered_waits[0]['delay']} was not the bound"
    )


@pytest.mark.asyncio
async def test_control_survives_a_slow_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenario 1: 0.7 s of delivery work per call — the flake's shape — and the control still passes."""
    monkeypatch.setattr(loop_module, "_URGENT_INTERVAL_S", 0.3)
    provider = _SlowTimed([_urgent_call(1), _urgent_call(2), _DONE], delay=0.7)
    loop, session = _loop(
        provider,
        tmp_path,
        tools=[_StageUrgent(tmp_path, [[_event(1)], [_event(2)]])],
    )
    spy = _SleepSpy(loop)
    monkeypatch.setattr(loop_module, "asyncio", spy)

    await loop.arun_turn("begin")

    assert len(_perceived(session)) == 2, "the second event was skipped, not delivered"
    assert "hello 2" in _all_text(provider.seen[-1])
    # The spy was installed AFTER the provider was wrapped, so the 0.7 s burns are
    # invisible to it (plain time.sleep in the executor, never asyncio.sleep).
    # On a slow runner the delivery WORK between the two deliveries outlasts the
    # bound, so the second delivery's computed wait (bound - elapsed) is negative
    # and the code skips the sleep — which is the correct behavior: the bound has
    # already been satisfied by the work. What the control must NOT do is misread
    # that work as a wait. The first-delivery control asserts exactly that: no
    # sleep before the first delivery, so the flake (a first-delivery "wait" that
    # was only slow work) cannot recur. The fast-runner property — the second
    # delivery waits out the bound exactly once — is pinned by the main test, not
    # here; on a slow runner that wait legitimately does not happen.
    first_delivered_waits = [w for w in spy.waits if w["stamp_before"] is None]
    assert not first_delivered_waits, (
        f"control: the FIRST delivery waited {first_delivered_waits} before its call"
    )


@pytest.mark.asyncio
async def test_control_catches_a_first_delivery_that_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario 2: mutate the delivery code so the FIRST delivery waits out the bound — control must fail."""
    monkeypatch.setattr(loop_module, "_URGENT_INTERVAL_S", 0.3)

    # The mutation, applied at the ONE production read the wait is computed from:
    # ``_deliver_urgent``'s ``time.monotonic()``. On the FIRST delivery the stamp is
    # None, so the unmutated code skips the wait entirely; a stamp set "now" just
    # before the check makes wait = bound - 0.0 = bound > 0, so the first delivery
    # sleeps out the bound before its provider call — the defect the control exists to
    # catch. The mutation is a monkeypatch of the time module the production code
    # reads, not a source edit, so this test can be re-run against any future version
    # of the control.
    real_time_module = loop_module.time
    state: dict[str, Any] = {"mutated": False}
    real_monotonic = real_time_module.monotonic

    provider = _Timed([_urgent_call(1), _urgent_call(2), _DONE])
    loop, session = _loop(
        provider,
        tmp_path,
        tools=[_StageUrgent(tmp_path, [[_event(1)], [_event(2)]])],
    )

    def stamp_first_delivery() -> float:
        now = real_monotonic()
        if not state["mutated"] and loop._urgent_delivered_at is None:
            state["mutated"] = True
            loop._urgent_delivered_at = now  # pretend a delivery happened now
        return now

    monkeypatch.setattr(real_time_module, "monotonic", stamp_first_delivery)

    spy = _SleepSpy(loop)
    monkeypatch.setattr(loop_module, "asyncio", spy)

    with pytest.raises(AssertionError):
        await loop.arun_turn("begin")
        _control_asserts(spy)

    assert state["mutated"], "the mutation never reached the delivery code"