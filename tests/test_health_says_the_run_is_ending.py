"""``/sidecar/health`` says that the run is ending while its last turns still run (ADR-0491).

A host may refuse an agent something, a model call above a spending limit for one, and still want
the last turns of a run to go through, for they save what the run learned. It knows of an ending
that it asked for. One that this process begins by itself it could not see before the run was over.

The scripted model and its home are those of ``test_run_ending_holds_world_input``. No network, real
loop, real routes.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.test_run_ending_holds_world_input import SAVES, _Home, _until
from zakcode.providers.spend_gate import SpendGate, reset_gate_for_tests

#: What begins an ending: the home's settings, the request that a host sends, and the name the run
#: gets from it.
DOORS: dict[str, tuple[dict[str, Any], tuple[str, dict[str, Any]] | None, str]] = {
    "a stop": ({}, ("/run/stop", {"reason": "stopped"}), "stopped"),
    "its spend gate": (
        {},
        ("/budget", {"cap_usd": 4.0, "reserve_usd": 1.0, "floor_usd": 3.5}),
        "mind_budget_cap",
    ),
    "its length": ({"run_max_duration": 11.0}, None, "duration_cap"),  # ten seconds are its reserve
    "nobody speaks": ({"run_idle_timeout": 0.3, "brief": True}, None, "idle"),
}


@pytest.fixture(autouse=True)
def _own_gate() -> Iterator[None]:
    """The gate belongs to the process, so no other test may find the budget pushed here."""
    reset_gate_for_tests(SpendGate())
    yield
    reset_gate_for_tests(None)


async def _told(home: _Home) -> tuple[bool, str | None]:
    """What the health answer says: whether the run is ending, and its reason once it is over."""
    transport = httpx.ASGITransport(app=home.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        body = (await client.get("/sidecar/health")).json()
    return body["run_ending"], body["last_run_stop_reason"]


@pytest.mark.parametrize("door", DOORS)
def test_an_ending_is_told_while_its_last_turns_still_run(tmp_path: Path, door: str) -> None:
    options, request, name = DOORS[door]
    home = _Home(tmp_path / "one", **options)
    told: list[tuple[bool, str | None]] = []

    async def last_step(saves: int) -> None:
        told.append(await _told(home))

    home.on_stopping = last_step

    async def scenario() -> None:
        assert await _told(home) == (False, None)
        task = home.run()
        if request is not None:
            await _until(lambda: "work" in home.log)
            assert await _told(home) == (False, None), "a run that goes on is not ending"
            await home.post(*request)
        await asyncio.wait_for(task, timeout=25)
        assert await _told(home) == (True, name), "and a run that is over stays so"

    asyncio.run(scenario())
    assert home.endings == [name]
    assert home.log.count("save") == SAVES
    assert told == [(True, None)] * (SAVES + 1), "at each of its last calls, before it is over"


def test_a_stop_is_told_where_no_line_ends_the_run(tmp_path: Path) -> None:
    """Without such a line nothing opens an ending, and the turn in flight goes on until it is done.
    Its calls are the last ones of the run all the same."""
    home = _Home(tmp_path / "one", run_stop_message="")

    async def scenario() -> None:
        task = home.run()
        await _until(lambda: "work" in home.log)
        await home.stop()
        assert await _told(home) == (True, None)
        home.brief = True  # the turn comes to its end
        await asyncio.wait_for(task, timeout=20)
        assert await _told(home) == (True, "stopped")

    asyncio.run(scenario())
    assert home.endings == ["stopped"]
