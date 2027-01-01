"""ADR-0438: a lap that did real work is not a stall — the ADR-0187 fence counts refused stops
with no work between them, not refused stops.

The fence (``_VETO_STALL_THRESHOLD``) ends a turn as ``veto_stall`` once that many stops a hook
refused while naming a skill were honoured with no skill call between them. The harness delivers
that skill itself and tells the model not to call the skill tool for it (ADR-0196), so a model
that does as it is told never calls one: the count only grew, and the fourth refusal ended the
turn however much the model had done in between. A lap that ended in words after at least
``_VETO_LAP_WORK_CALLS`` successful work calls, or after a call the turn had not made before,
starts the count over; a lap of one or two calls the turn already made does not.

Hermetic: scripted providers, an in-memory tool registry, a fake composer, ``tmp_path``.
"""

from __future__ import annotations

import itertools
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from zakcode.agent.loop import (
    _VETO_LAP_WORK_CALLS,
    _VETO_STALL_THRESHOLD,
    AgentLoop,
)
from zakcode.config import load_settings
from zakcode.hooks import TurnEndPayload, TurnEndResult
from zakcode.messages import Message
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.session.store import Session
from zakcode.tools.base import Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec
from zakcode.tools.builtins.bash import BashTool
from zakcode.tools.builtins.edit import EditFileTool
from zakcode.tools.builtins.write_file import WriteFileTool

REASON = (
    "Turn ended without a Skill(orchestrate) re-entry. Your FIRST action MUST be: "
    "Skill('orchestrate') with args='loop'."
)
#: The delivered skill without sections: nothing is seeded into the plan, so a text-only
#: completion reaches the Stop-hook seam directly instead of the open-plan gate first.
FLAT_TURN = (
    "<command-message>orchestrate is running</command-message>\n"
    "<command-name>/orchestrate</command-name>\n"
    "<command-args>loop</command-args>\n\n"
    "# Orchestrate\n\nEnter the loop.\n"
)


class _Scripted(Provider):
    def __init__(self, results: list[LLMResult]) -> None:
        self._results = list(results)
        self.calls = 0

    async def acomplete(self, messages: list[Message], *, system=None, tools=None, **kw):  # type: ignore[override]
        self.calls += 1
        if not self._results:
            raise AssertionError("provider ran out of scripted results")
        return self._results.pop(0)

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)


class _Echo(Tool):
    spec = ToolSpec(name="echo", description="Echo back the provided text.")

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(output=str(args.get("text", "")))


class _Tick(Tool):
    """The same call with a different answer every time: whatever the stuck ladder reads in
    its output, the CALL is identical, which is what the fence's novelty test reads."""

    spec = ToolSpec(name="tick", description="Read the counter.")

    def __init__(self) -> None:
        self._n = itertools.count()

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(output=f"tick {next(self._n)}")


class _Fail(Tool):
    spec = ToolSpec(name="probe", description="Probe a service.")

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.error(f"connection refused: {args.get('host')}")


class _Skill(Tool):
    """The model's own call for a skill, answered with a body."""

    spec = ToolSpec(name="Skill", description="Load a skill by name.")

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        name = str(args.get("skill") or args.get("name") or "").strip()
        return ToolResult.ok(output=f"[skill body of {name}]", data={"skill": name})


class _Hook:
    def __init__(self, results: list[TurnEndResult | None]) -> None:
        self._results = list(results)
        self.payloads: list[TurnEndPayload] = []

    def __call__(self, payload: TurnEndPayload) -> TurnEndResult | None:
        self.payloads.append(payload)
        return self._results.pop(0) if self._results else None


class _Composed:
    def __init__(self, name: str) -> None:
        self.invoked = True
        self.name = name
        self.turn_text = FLAT_TURN
        self.denied_reason = None
        self.error = None


async def _compose(name: str, args: str = "", *, fuzzy: bool = True, source: str = "command"):
    return _Composed(name)


_ids = itertools.count()


def _call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id=f"c{next(_ids)}", name=name, arguments=arguments)


def _batch(*calls: ToolCall) -> LLMResult:
    return LLMResult(tool_calls=list(calls))


def _words(i: int) -> LLMResult:
    """A completion that ends the lap in words: distinct each time, since a repeated reply is
    the broken-record guard's rail (ADR-0026), not the one under test."""
    return LLMResult(text=f"Verdict: loop started ({i})")


def _lap(i: int, *calls: ToolCall) -> list[LLMResult]:
    """One lap as the model plays it: its calls (one iteration, one batch), then words."""
    return ([_batch(*calls)] if calls else []) + [_words(i)]


def _veto() -> TurnEndResult:
    return TurnEndResult(vetoed=True, continuation_prompt=REASON)


def _loop(provider: Provider, tmp_path: Path) -> AgentLoop:
    registry = ToolRegistry()
    for tool in (_Echo(), _Tick(), _Fail(), _Skill(), WriteFileTool(), EditFileTool(), BashTool()):
        registry.register(tool)
    return AgentLoop(
        provider,
        registry,
        Session(cwd=str(tmp_path), model="test/model"),
        settings=load_settings(workspace_root=tmp_path),
        max_iterations=60,
        turn_end_vetoable=True,
        compose_skill=_compose,
    )


def _notes(loop: AgentLoop, kind: str) -> list[dict[str, Any]]:
    return [e.data for e in loop._trace.of_kind("intervention") if e.data.get("kind") == kind]


async def _run(loop: AgentLoop, runner: str) -> tuple[str, int]:
    """The turn on the buffered path or the streaming twin: (stop_reason, iterations)."""
    if runner == "buffered":
        result = await loop.arun_turn("start the loop")
        return result.stop_reason, result.iterations
    events = [e async for e in loop.astream_turn("start the loop")]
    done = events[-1]
    return getattr(done, "stop_reason", ""), getattr(done, "iterations", -1)


# ── a lap that did work is not a stall ──────────────────────────────────────────


@pytest.mark.parametrize("runner", ["buffered", "streaming"])
@pytest.mark.asyncio
async def test_laps_of_three_calls_never_end_the_turn(tmp_path: Path, runner: str) -> None:
    """A lap of ``_VETO_LAP_WORK_CALLS`` successful calls is work even when the turn made every
    one of them before: ``tick`` three times a lap, seven refused stops running, and the turn
    ends only when the hook lets it. Before ADR-0438 the fourth refusal ended it."""
    laps = 2 * _VETO_STALL_THRESHOLD + 1
    script: list[LLMResult] = []
    for i in range(laps + 1):
        script += _lap(i, *[_call("tick") for _ in range(_VETO_LAP_WORK_CALLS)])
    hook = _Hook([_veto()] * laps + [None])
    loop = _loop(_Scripted(script), tmp_path)
    loop.hook_manager.register_turn_end(hook)

    stop_reason, _ = await _run(loop, runner)

    assert stop_reason == "completed"
    assert len(hook.payloads) == laps + 1  # every refusal honoured; the hook stood down last
    assert _notes(loop, "veto_stall") == []
    assert loop.wakeup_slot.pending() is None  # no net was armed: the turn did not stall


@pytest.mark.asyncio
async def test_a_lap_with_a_call_the_turn_had_not_made_is_work_at_any_size(tmp_path: Path) -> None:
    """One call a lap, a different one each time: the spiral's size, not its shape."""
    laps = 2 * _VETO_STALL_THRESHOLD + 1
    script: list[LLMResult] = []
    for i in range(laps + 1):
        script += _lap(i, _call("echo", text=f"step {i}"))
    hook = _Hook([_veto()] * laps + [None])
    loop = _loop(_Scripted(script), tmp_path)
    loop.hook_manager.register_turn_end(hook)

    result = await loop.arun_turn("start the loop")

    assert result.stop_reason == "completed"
    assert len(hook.payloads) == laps + 1
    # The note says what the fence saw each time it started over (the first lap had no count).
    saw = _notes(loop, "veto_lap_work")
    assert len(saw) == laps - 1
    assert all(n["calls"] == 1 and n["new"] == 1 for n in saw)


# ── a model that only repeats itself is still ended ──────────────────────────────


@pytest.mark.asyncio
async def test_a_model_that_repeats_one_call_a_lap_is_still_ended(tmp_path: Path) -> None:
    """The spiral the fence was built for: one ``echo`` and the same words, every lap. Only the
    first echo is new to the turn, so the count runs as it always did and the fourth refusal
    ends the turn — with the lap's size in the note."""
    script: list[LLMResult] = []
    for i in range(_VETO_STALL_THRESHOLD + 1):
        script += _lap(i, _call("echo", text="Verdict: done"))
    hook = _Hook([_veto()] * (_VETO_STALL_THRESHOLD + 3))
    loop = _loop(_Scripted(script), tmp_path)
    loop.hook_manager.register_turn_end(hook)

    result = await loop.arun_turn("start the loop")

    assert result.stop_reason == "veto_stall"
    assert len(hook.payloads) == _VETO_STALL_THRESHOLD + 1
    (stalled,) = _notes(loop, "veto_stall")
    assert stalled["vetoes"] == _VETO_STALL_THRESHOLD
    assert stalled["calls"] == 1 and stalled["new"] == 0  # what the last lap held
    assert _notes(loop, "veto_lap_work") == []  # nothing started the count over
    held = loop.wakeup_slot.pending()
    assert held is not None  # the net is behind it, as before


@pytest.mark.parametrize("runner", ["buffered", "streaming"])
@pytest.mark.parametrize(
    ("lap_calls", "stop_reason", "consulted"),
    [
        # Not a lap of work: the fence counts it, and the fourth refusal ends the turn.
        (2, "veto_stall", _VETO_STALL_THRESHOLD + 1),
        # A lap of work: it starts the count over every time, so only the hook ends the turn.
        (3, "completed", 2 * _VETO_STALL_THRESHOLD + 2),
    ],
)
@pytest.mark.asyncio
async def test_three_repeated_calls_a_lap_are_work_and_two_are_not(
    tmp_path: Path, runner: str, lap_calls: int, stop_reason: str, consulted: int
) -> None:
    """The size of a lap of work is three, written out here and not read from
    ``_VETO_LAP_WORK_CALLS``: a test that follows the constant moves with it. ``tick`` is the
    same call every time, so only the first lap's is new to the turn. Two a lap is the spiral
    (the fence counts it and ends the turn at the fourth refusal); three a lap starts the count
    over every time, so the turn is ended only when the hook stands down."""
    laps = 2 * _VETO_STALL_THRESHOLD + 1
    script: list[LLMResult] = []
    for i in range(laps + 1):
        script += _lap(i, *[_call("tick") for _ in range(lap_calls)])
    hook = _Hook([_veto()] * laps + [None])
    loop = _loop(_Scripted(script), tmp_path)
    loop.hook_manager.register_turn_end(hook)

    ended, _ = await _run(loop, runner)

    assert ended == stop_reason
    assert len(hook.payloads) == consulted


@pytest.mark.asyncio
async def test_work_starts_the_count_over_and_repeating_afterwards_ends_the_turn(
    tmp_path: Path,
) -> None:
    """Two empty laps (count 2), one lap of work, then one repeated call a lap. The work lap
    starts the count over, so the turn ends three repeating laps later: six consultations. The
    code before ADR-0438 ended it at the fourth, on the first repeat."""
    script: list[LLMResult] = []
    script += _lap(0)  # words only
    script += _lap(1)  # words only
    script += _lap(2, _call("echo", text="a"), _call("echo", text="b"), _call("echo", text="c"))
    for i in range(3, 3 + _VETO_STALL_THRESHOLD):
        script += _lap(i, _call("echo", text="c"))  # the repeat: made in the work lap
    hook = _Hook([_veto()] * 12)
    loop = _loop(_Scripted(script), tmp_path)
    loop.hook_manager.register_turn_end(hook)

    result = await loop.arun_turn("start the loop")

    assert result.stop_reason == "veto_stall"
    assert len(hook.payloads) == 3 + _VETO_STALL_THRESHOLD  # work lap, then three repeats
    (started_over,) = _notes(loop, "veto_lap_work")
    assert started_over == {
        "kind": "veto_lap_work",
        "calls": 3,
        "new": 3,
        "vetoes": 2,
    }
    (stalled,) = _notes(loop, "veto_stall")
    assert stalled["vetoes"] == _VETO_STALL_THRESHOLD
    assert stalled["calls"] == 1 and stalled["new"] == 0


@pytest.mark.parametrize(
    ("stop_reason", "starts_over"),
    [
        ("completed", True),
        ("doom_loop", False),
        ("stuck", False),
        ("gave_up", False),
        ("recipe_stalled", False),
        ("provider_error", False),
    ],
)
@pytest.mark.asyncio
async def test_only_a_lap_the_model_ended_in_words_can_start_the_fence_over(
    tmp_path: Path, stop_reason: str, starts_over: bool
) -> None:
    """A lap that ended ``doom_loop`` or ``stuck`` held the same call over and over: by volume
    it is work, by the guard's own judgment it is the spin. So the lap's size counts only when
    the model ended the lap itself; a hook that sends every guard stop back still meets the
    fence. The seam is driven directly, with a lap of work and a count of two."""
    hook = _Hook([_veto()])
    loop = _loop(_Scripted([]), tmp_path)
    loop.hook_manager.register_turn_end(hook)
    loop._vetoes_without_skill = _VETO_STALL_THRESHOLD - 1
    loop._lap_work_calls = _VETO_LAP_WORK_CALLS
    loop._lap_new_calls = 1

    prompt = await loop._fire_turn_end(
        stop_reason, iterations=1, veto_count=0, turn_assistant=[], stuck_took_action=False
    )

    assert prompt is not None  # the veto was honoured either way: the count is the difference
    assert loop._vetoes_without_skill == (1 if starts_over else _VETO_STALL_THRESHOLD)
    assert bool(_notes(loop, "veto_lap_work")) is starts_over
    assert (loop._lap_work_calls, loop._lap_new_calls) == (0, 0)  # the next lap starts clean


@pytest.mark.asyncio
async def test_failed_calls_are_no_work(tmp_path: Path) -> None:
    """Three calls a lap, every one refused: a lap of errors is not a lap of work."""
    script: list[LLMResult] = []
    for i in range(_VETO_STALL_THRESHOLD + 1):
        script += _lap(i, *[_call("probe", host=f"db{i}-{j}") for j in range(3)])
    hook = _Hook([_veto()] * (_VETO_STALL_THRESHOLD + 3))
    loop = _loop(_Scripted(script), tmp_path)
    loop.hook_manager.register_turn_end(hook)

    result = await loop.arun_turn("start the loop")

    assert result.stop_reason == "veto_stall"
    assert len(hook.payloads) == _VETO_STALL_THRESHOLD + 1
    (stalled,) = _notes(loop, "veto_stall")
    assert stalled["calls"] == 0 and stalled["new"] == 0


@pytest.mark.parametrize("runner", ["buffered", "streaming"])
@pytest.mark.asyncio
async def test_a_call_made_in_an_earlier_turn_is_new_to_this_one(
    tmp_path: Path, runner: str
) -> None:
    """The turn is the scope of "had not made before": a new turn starts with no calls made.
    Turn one makes the call; turn two is two empty laps, a lap of that same call (new to the
    turn, so work), then the same call again until the fence ends it."""
    hook = _Hook([None] + [_veto()] * 12)
    script: list[LLMResult] = _lap(0, _call("echo", text="x"))  # turn one: one call, no refusal
    script += _lap(1) + _lap(2)
    script += _lap(3, _call("echo", text="x"))  # new to turn two
    for i in range(4, 4 + _VETO_STALL_THRESHOLD):
        script += _lap(i, _call("echo", text="x"))
    loop = _loop(_Scripted(script), tmp_path)
    loop.hook_manager.register_turn_end(hook)

    first, _ = await _run(loop, runner)
    assert first == "completed"
    second, _ = await _run(loop, runner)

    assert second == "veto_stall"
    # Two empty laps, the lap of work, three repeats: the work started the count over.
    assert len(hook.payloads) == 1 + 3 + _VETO_STALL_THRESHOLD


# ── ceiling on work-lap resets ──────────────────────────────────────


@pytest.mark.asyncio
async def test_ceiling_stops_a_model_that_resets_every_lap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exploit: a model that makes one new call per lap resets the fence every time. With
    the ceiling, the fence trips after ``_VETO_LAP_RESET_CEILING`` resets even though every lap
    held a new call. Without the ceiling this test would run forever."""
    import zakcode.agent.loop as _mod

    # Use a test-local ceiling so we can script a finite number of laps.
    monkeypatch.setattr(_mod, "_VETO_LAP_RESET_CEILING", 3)
    script: list[LLMResult] = []
    # 10 laps, each with one new call (different text each time).
    for i in range(10):
        script += _lap(i, _call("echo", text=f"step {i}"))
    hook = _Hook([_veto()] * 10)
    loop = _loop(_Scripted(script), tmp_path)
    loop.hook_manager.register_turn_end(hook)

    result = await loop.arun_turn("start the loop")

    # The turn ends as veto_stall once the ceiling is reached.
    assert result.stop_reason == "veto_stall"
    # The hook was consulted fewer than 10 times: the ceiling cut it short.
    assert len(hook.payloads) < 10
    # The stall note records the fence tripped.
    (stalled,) = _notes(loop, "veto_stall")
    assert stalled["vetoes"] >= _VETO_STALL_THRESHOLD


@pytest.mark.asyncio
async def test_lap_of_two_new_calls_still_resets_below_the_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lap of exactly two new calls still resets the fence, as long as the ceiling has not
    been reached. This test runs only a few laps under a raised ceiling, so the reset fires
    normally and the turn completes."""
    import zakcode.agent.loop as _mod

    monkeypatch.setattr(_mod, "_VETO_LAP_RESET_CEILING", 20)
    script: list[LLMResult] = []
    # 5 laps of 2 new calls each. The hook vetoes every time (5 vetoes).
    # After the 5th veto the hook runs out, so we need one more lap for the turn to end.
    for i in range(5):
        script += _lap(i, _call("echo", text=f"a{i}"), _call("echo", text=f"b{i}"))
    script += _lap(5)  # final lap: words only, hook has no more vetoes
    hook = _Hook([_veto()] * 5 + [None])
    loop = _loop(_Scripted(script), tmp_path)
    loop.hook_manager.register_turn_end(hook)

    result = await loop.arun_turn("start the loop")

    # The turn completed (hook ran out of vetoes), not veto_stall: the resets fired.
    assert result.stop_reason == "completed"
    # Every lap after the first started the count over.
    saw = _notes(loop, "veto_lap_work")
    assert len(saw) == 4  # laps 1-4 each noted the reset
    assert all(n["calls"] == 2 and n["new"] == 2 for n in saw)


# ── what one turn leaves behind is no part of the next ────────────────────────────


@pytest.mark.parametrize("runner", ["buffered", "streaming"])
@pytest.mark.asyncio
async def test_a_turn_starts_with_a_clean_lap_and_a_full_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: str
) -> None:
    """The lap's marks and the count of resets are cleared when a turn starts, on the buffered
    path and on the streaming path. Turn one ends on a lap of three new calls with the ceiling
    (two, here) used up and the hook standing down. Turn two opens with a lap of words, then one
    new call a lap, and has the whole ceiling to itself: the empty lap, two resets and three
    refusals the fence counts make six consultations. A mark left over from turn one makes the
    empty lap look like work and ends turn two a consultation sooner (five); a count of resets
    left over ends it two sooner (four)."""
    import zakcode.agent.loop as _mod

    monkeypatch.setattr(_mod, "_VETO_LAP_RESET_CEILING", 2)
    script: list[LLMResult] = []
    for i in range(3):  # turn one: three laps of three new calls each
        script += _lap(i, *[_call("echo", text=f"one {i} {j}") for j in range(3)])
    script += _lap(3)  # turn two: a lap of words, then one new call a lap
    for i in range(4, 14):
        script += _lap(i, _call("echo", text=f"two {i}"))
    hook = _Hook([_veto(), _veto(), None] + [_veto()] * 20)
    loop = _loop(_Scripted(script), tmp_path)
    loop.hook_manager.register_turn_end(hook)

    first, _ = await _run(loop, runner)
    assert first == "completed"
    assert len(hook.payloads) == 3  # two refusals, then the hook stood down
    second, _ = await _run(loop, runner)

    assert second == "veto_stall"
    assert len(hook.payloads) - 3 == 1 + 2 + _VETO_STALL_THRESHOLD  # words, two resets, the fence


# ── the ceiling starts over for a loop that changes files ─────────────────────────


def _write(text: str, path: str = "notes.txt") -> ToolCall:
    return _call("Write", path=path, content=text)


def _rounds(work: Callable[[int], list[ToolCall]], every: int, laps: int) -> list[LLMResult]:
    """``laps`` laps of ``work``, the loop skill run at the start of each ``every``-th one."""
    script: list[LLMResult] = []
    for i in range(1, laps + 1):
        if i % every == 0:
            script.append(_batch(_call("Skill", skill="orchestrate")))
        script += _lap(i, *work(i))
    return script


async def _refused(
    tmp_path: Path, script: list[LLMResult], laps: int, runner: str, check: str | None = None
) -> tuple[str, int]:
    """The turn under a hook that refuses each of ``laps`` stops: (stop_reason, stops)."""
    hook = _Hook([_veto()] * (laps - 1) + [None])
    loop = _loop(_Scripted(script), tmp_path)
    loop.max_iterations = 0
    loop.settings.verify_command = check
    loop.hook_manager.register_turn_end(hook)
    ended, _ = await _run(loop, runner)
    return ended, len(hook.payloads)


@pytest.mark.parametrize("runner", ["buffered", "streaming"])
@pytest.mark.parametrize("every", [4, 14])
@pytest.mark.asyncio
async def test_a_loop_that_changes_a_file_each_lap_goes_on(
    tmp_path: Path, runner: str, every: int
) -> None:
    script = _rounds(lambda i: [_write(f"entry {i}")], every, 60)
    assert await _refused(tmp_path, script, 60, runner) == ("completed", 60)


#: Laps with nothing to show for them, each with a call the turn had not made.
EMPTY: dict[str, Callable[[int], list[ToolCall]]] = {
    "a new call": lambda i: [_call("echo", text=f"step {i}")],
    "the same content": lambda i: [_write("as it was"), _call("echo", text=f"step {i}")],
    "two contents in turn": lambda i: [
        _write(("as it was", "other")[i % 2]),
        _call("echo", text=f"step {i}"),
    ],
    "an edit and its reverse": lambda i: [
        _call("Edit", path="notes.txt", old_string="it was", new_string="it is"),
        _call("Edit", path="notes.txt", old_string="it is", new_string="it was"),
        _call("echo", text=f"step {i}"),
    ],
}


@pytest.mark.parametrize("runner", ["buffered", "streaming"])
@pytest.mark.parametrize(
    ("work", "stops"),
    [
        ("a new call", 15),
        ("the same content", 15),
        # The first change is one: the skill's next run starts the ceiling over, once.
        ("two contents in turn", 19),
        ("an edit and its reverse", 19),
    ],
)
@pytest.mark.asyncio
async def test_a_loop_that_goes_round_and_changes_no_file_is_ended(
    tmp_path: Path, runner: str, work: str, stops: int
) -> None:
    """The loop skill on every fourth lap, which without a change leaves the ceiling as it is."""
    (tmp_path / "notes.txt").write_text("as it was")
    script = _rounds(EMPTY[work], 4, 60)
    assert await _refused(tmp_path, script, 60, runner) == ("veto_stall", stops)


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX shell command")
@pytest.mark.parametrize("runner", ["buffered", "streaming"])
@pytest.mark.parametrize(
    ("command", "check", "ended"),
    [
        ("echo 'int x{i};' >> a.c && true", "true", "completed"),
        ("echo {i} && touch a.c && true", "true", "veto_stall"),  # a new time is no change
        ("echo 'int x{i};' >> a.c && true", None, "veto_stall"),  # no check: nobody reads the code
    ],
)
@pytest.mark.asyncio
async def test_a_shell_command_counts_where_a_project_check_has_the_code_read(
    tmp_path: Path, runner: str, command: str, check: str | None, ended: str
) -> None:
    (tmp_path / "a.c").write_text("int x;\n")
    script = _rounds(lambda i: [_call("Bash", command=command.format(i=i))], 4, 40)
    assert (await _refused(tmp_path, script, 40, runner, check))[0] == ended


@pytest.mark.parametrize("runner", ["buffered", "streaming"])
@pytest.mark.parametrize(
    ("skill", "second", "stop_reason", "stops"),
    [
        # The loop's own skill after a change: the ceiling starts over, the hook ends the turn.
        ("orchestrate", _write("one"), "completed", 7),
        # Another skill starts the count over but not the ceiling, so the fence ends the turn.
        ("report", _write("one"), "veto_stall", 6),
        ("orchestrate", _call("echo", text="one"), "veto_stall", 6),
    ],
)
@pytest.mark.asyncio
async def test_only_the_loop_skill_after_a_change_starts_the_ceiling_over(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runner: str,
    skill: str,
    second: ToolCall,
    stop_reason: str,
    stops: int,
) -> None:
    """Two laps of work use the ceiling up (two, here). The model then runs a skill, and two more
    laps of work and a lap of words follow. If the ceiling started over, both laps of work start
    the count over again. If not, the skill's lap and the two laps of work are the three refusals
    the fence allows, and the lap of words meets it."""
    import zakcode.agent.loop as _mod

    monkeypatch.setattr(_mod, "_VETO_LAP_RESET_CEILING", 2)
    script = _lap(0, _call("echo", text="zero")) + _lap(1, second)
    script += _lap(2, _call("Skill", skill=skill))
    for i in range(3, 5):
        script += _lap(i, _call("echo", text=f"work {i}"))
    script += _lap(5) + _lap(6)
    assert await _refused(tmp_path, script, 7, runner) == (stop_reason, stops)


@pytest.mark.parametrize("runner", ["buffered", "streaming"])
@pytest.mark.parametrize(
    ("first", "second", "stops"),
    [
        # A change of the turn before is none of this turn's.
        (["one"], [], 15),
        # A content that the turn before had seen is new to this one.
        (["one", "two"], ["one"], 19),
    ],
)
@pytest.mark.asyncio
async def test_a_turn_starts_with_no_change_and_no_content_seen(
    tmp_path: Path, runner: str, first: list[str], second: list[str], stops: int
) -> None:
    script = _lap(0, *map(_write, first))
    script += _rounds(
        lambda i: [_call("echo", text=f"step {i}"), *(map(_write, second) if i == 1 else ())],
        4,
        60,
    )
    hook = _Hook([None] + [_veto()] * 60)
    loop = _loop(_Scripted(script), tmp_path)
    loop.max_iterations = 0
    loop.hook_manager.register_turn_end(hook)

    assert (await _run(loop, runner))[0] == "completed"
    assert (await _run(loop, runner))[0] == "veto_stall"
    assert len(hook.payloads) - 1 == stops
