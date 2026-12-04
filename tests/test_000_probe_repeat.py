"""Diagnostic only, not for merge: run one asyncio.run based test many times in one process.

Used to tell whether the Windows hang seen in
tests/test_run_stop_message.py::test_startup_keeps_a_different_say belongs to that test on its
own, or needs the tests that run before it in the suite.
"""

from __future__ import annotations

import asyncio
import io
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from tests.test_run_stop_message import test_startup_keeps_a_different_say as _case

_WATCH = os.environ.get("PROBE_WATCH") == "1"
_REAL_RUN = asyncio.run


def _run_and_report(main: Any, **kwargs: Any) -> Any:
    """asyncio.run, plus a watchdog armed when the scenario returns: if the cleanup has not
    finished 15 s later, print every task the loop still holds and stop the loop."""
    timers: list[threading.Timer] = []

    async def wrapper() -> Any:
        try:
            return await main
        finally:
            loop = asyncio.get_running_loop()

            def show() -> None:
                out = io.StringIO()
                for task in asyncio.all_tasks(loop):
                    out.write(f"PENDING {task.get_name()} cancelling={task.cancelling()}\n")
                    out.write(f"  coro={task.get_coro()!r}\n")
                    task.print_stack(file=out)
                print(out.getvalue(), flush=True)
                loop.stop()

            timer = threading.Timer(15.0, lambda: loop.call_soon_threadsafe(show))
            timer.daemon = True
            timer.start()
            timers.append(timer)

    try:
        return _REAL_RUN(wrapper(), **kwargs)
    finally:
        for timer in timers:
            timer.cancel()


@pytest.mark.timeout(60)
@pytest.mark.parametrize("n", range(int(os.environ.get("PROBE_N", "300"))))
def test_repeat(n: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if _WATCH:
        monkeypatch.setattr(asyncio, "run", _run_and_report)
    _case(tmp_path)
