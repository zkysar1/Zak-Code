"""ADR-0209: the stuck ladder's repeated-outcome signal counts per LAP of a loop the session is
running, and a receipt of a change is not a look at the world.

A served perpetual loop is ONE turn for the whole run: a turn-end hook refuses every stop and
sends the model round its loop skill again. Counting identical outcomes over that whole turn, a
healthy loop's once-a-lap housekeeping climbed the ladder by itself. Measured on gpt-5.6-luna in
four served runs of 35 minutes (``bench/results/served-luna-preregistration.log``, the ladder
re-read): 47 rungs, 8 of them STOPs; all 33 on a tool that looks at the world had a lap boundary
between their repeats, and the other 14 fell on the plan tool's "Plan updated" receipt while the
model was journalling into its plan between real steps.

This change makes rungs STOP APPEARING, and a dead ladder draws no rung either. So every case
here stands beside a CONTROL that must still climb: the same calls with no lap between them, a
lap that showed nothing new (the bound), a receipt with no work in between (plan churn, which
this signal is the only net for), an unflagged result, a pointer, another skill's body. The
loop-level cases go through the real doors: the turn-end hook and the harness's delivery, the
Skill call answered with a body, and the real plan tool.

ADR-0484 adds a door: something from outside that wants an answer (a person's message, a viewer's
suggestion, an urgent event) starts a new lap. Its control is a reading of the world, which comes
by the clock and starts none.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import zakcode.agent.loop as loop_module
from tests.test_loop_observation import _envelope
from tests.test_refused_stop_silences_answer_now import (
    MODEL,
    PLAIN_REASON,
    SKILL_REASON,
    _compose,
    _Hook,
    _judge_ok,
    _review_ok,
    _run,
    _say,
    _Scripted,
)
from zakcode.agent.budget import IterationBudget
from zakcode.agent.loop import _UNOBSERVING_TOOLS, AgentLoop
from zakcode.agent.stuck import (
    SIG_REPEATED_OUTCOME,
    StuckAction,
    StuckTracker,
    outcome_signature,
)
from zakcode.agent.subagent import GENERAL_PURPOSE, SubAgentManager, SubAgentRunner
from zakcode.config import PermissionTier, Settings
from zakcode.messages import ToolResultBlock
from zakcode.permissions import PermissionMode, PermissionPolicy
from zakcode.providers.base import LLMResult, ToolCall
from zakcode.session.observation_inbox import observation_path, stage_urgent, urgent_path
from zakcode.session.say_inbox import nudge_path, say_path, write_nudge, write_say
from zakcode.session.store import Session
from zakcode.tasks import TaskNetwork
from zakcode.tools import default_registry
from zakcode.tools.base import (
    RECEIPT_OF_CHANGE,
    ConcurrencyClass,
    SkillLoad,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    ToolSpec,
)
from zakcode.tools.builtins.task import TaskTool
from zakcode.tools.builtins.update_plan import UpdatePlanTool
from zakcode.tools.builtins.use_skill import UseSkillTool
from zakcode.usage import Usage

C, N, NA, SB, ST = (
    StuckAction.CONTINUE,
    StuckAction.NUDGE,
    StuckAction.NARROW,
    StuckAction.STEP_BACK,
    StuckAction.STOP,
)
LADDER = [C, C, N, NA, SB, ST]
#: The once-a-lap housekeeping of a healthy loop: the same answer every time it is asked.
STATE = "state: RUNNING | mode: autonomous | queue: open | nothing is waiting on a person"
RECEIPT = "Plan updated: 2/7 steps done · current: 3 Carry out the goal that was selected"


def _tracker() -> StuckTracker:
    """The tracker exactly as both of the loop's paths build it."""
    return StuckTracker(uncounted_outcome_tools=_UNOBSERVING_TOOLS)


class _Feed:
    """Hands a tracker one single-call iteration at a time, with the loop's three readings."""

    def __init__(self, tracker: StuckTracker) -> None:
        self.tracker, self.n = tracker, 0

    def __call__(
        self,
        output: str,
        *,
        tool: str = "Bash",
        lap: int = 0,
        work: int = 0,
        data: dict[str, Any] | None = None,
        is_error: bool = False,
    ) -> StuckAction:
        self.n += 1
        call = ToolCall(id=f"c{self.n}", name=tool, arguments={"n": self.n})
        block = ToolResultBlock(tool_use_id=call.id, output=output, is_error=is_error, data=data)
        self.tracker.observe([call], [block], assistant_text="working", lap=lap, work=work)
        return self.tracker.next_action()


def _work(lap: int, step: int = 0) -> str:
    return f"ok: the result of step {step} of lap {lap}, which no other lap produces"


# ── the lap ──────────────────────────────────────────────────────────────────


def test_a_healthy_loop_of_many_laps_draws_no_rung() -> None:
    feed = _Feed(_tracker())
    for lap in range(12):
        assert feed(STATE, lap=lap) is C
        assert feed(_work(lap), lap=lap) is C
    assert SIG_REPEATED_OUTCOME not in feed.tracker.last_signals


def test_control_the_same_calls_with_no_lap_between_them_climb_the_whole_ladder() -> None:
    """What the healthy loop above drew until ADR-0209, and what a long ordinary turn that
    keeps re-measuring one thing still draws: the absence above is the lap's doing."""
    feed = _Feed(_tracker())
    actions, evidence = [], {}
    for lap in range(6):
        actions.append(feed(STATE))
        evidence = feed.tracker.evidence()  # of the housekeeping call, before the work call
        assert feed(_work(lap)) is C
    assert actions == LADDER
    assert evidence == {"signals": SIG_REPEATED_OUTCOME, "tool": "Bash", "repeats": 6}


def test_circling_inside_one_lap_still_climbs() -> None:
    """The ADR-0038 incident's shape, late in a served run: several healthy laps, then one
    result again and again between other probes inside a single lap."""
    feed = _Feed(_tracker())
    for lap in range(5):
        assert feed(STATE, lap=lap) is C
        assert feed(_work(lap), lap=lap) is C
    actions = []
    for k in range(6):
        actions.append(feed(STATE, lap=5))
        if k < 5:  # a novel probe between the repeats does not hide them (ADR-0038)
            assert feed(_work(5, k), lap=5) is C
    assert actions == LADDER


def test_the_batch_that_arrives_with_a_new_lap_belongs_to_that_lap() -> None:
    """The loop hands over ``lap`` AFTER the batch ran, so the batch in which the loop skill's
    body arrived carries the new number. The boundary is settled before that batch is counted:
    its sighting is the new lap's first, not the old lap's third."""
    feed = _Feed(_tracker())
    assert feed(STATE, lap=0) is C
    assert feed(_work(0), lap=0) is C
    assert feed(STATE, lap=0) is C  # the second sighting of lap 0
    assert feed(STATE, lap=1) is C  # would be the third: a NUDGE, were it counted first
    assert feed.tracker.evidence() == {"signals": ""}


# ── the bound ────────────────────────────────────────────────────────────────


def test_a_lap_that_showed_nothing_new_does_not_start_the_counts_over() -> None:
    """THE BOUND. A model that probes, stops, is sent round again by the hook and probes the
    same thing sees a lap boundary between every two sightings. Only the first lap showed
    anything new, so only the first boundary starts the counts over: the ladder is one lap
    late, and whole."""
    feed = _Feed(_tracker())
    actions = [feed(STATE, lap=lap) for lap in range(7)]
    assert actions == [C, *LADDER]


def test_new_means_new_to_the_turn_not_to_the_lap() -> None:
    """A spin that alternates two probes from lap to lap shows each lap something the lap
    before it did not have. It is not new to the TURN, so the counts carry on and it climbs."""
    feed = _Feed(_tracker())
    other = "queue: 3 goals open | 0 blocked | the selector has nothing above the threshold"
    actions = [feed(STATE if lap % 2 == 0 else other, lap=lap) for lap in range(12)]
    assert actions[:6] == [C] * 6  # each probe: new once, then counted 1 and 2
    assert actions[6:10] == [N, N, NA, NA]  # both climb, a lap apart
    assert StuckAction.STEP_BACK in actions[10:]


def test_one_new_result_in_a_lap_is_what_makes_it_a_lap_of_work() -> None:
    """The same spin with ONE distinct result in every lap is, to anything that reads outputs,
    a healthy loop: housekeeping that repeats and work that does not. It draws no rung, and
    that is the limit of what this signal can know. A loop that goes round doing nothing worth
    doing is the hook owner's to end (the hook is what keeps sending it round)."""
    feed = _Feed(_tracker())
    for lap in range(10):
        assert feed(STATE, lap=lap) is C
        assert feed(_work(lap), lap=lap) is C


# ── the receipt ──────────────────────────────────────────────────────────────


def test_a_receipt_of_change_does_not_repeat_while_work_succeeds_in_between() -> None:
    """The measured shape: the model journals into its plan between real steps. The receipt
    reads the same each time (same done count, same current step) although the plan moved."""
    feed = _Feed(_tracker())
    for k in range(1, 9):
        assert feed(_work(0, k), work=k) is C
        assert feed(RECEIPT, tool="update_plan", work=k, data={RECEIPT_OF_CHANGE: True}) is C
    assert SIG_REPEATED_OUTCOME not in feed.tracker.last_signals


def test_control_the_same_receipt_with_no_work_in_between_is_plan_churn_and_climbs() -> None:
    """A model that rewrites its plan again and again and does nothing else: this signal is
    the only net under it (ADR-0192 names the bill that churn once ran up), so it holds."""
    feed = _Feed(_tracker())
    flagged = {RECEIPT_OF_CHANGE: True}
    actions = [feed(RECEIPT, tool="update_plan", work=4, data=flagged) for _ in range(6)]
    assert actions == LADDER
    assert feed.tracker.evidence()["tool"] == "update_plan"


def test_the_rail_and_the_note_for_plan_churn_say_what_is_true_of_a_receipt() -> None:
    """The ladder's words for a repeat ("observed the SAME tool result ... without changing
    anything in between") are false of a receipt twice over: it is no observation, and the
    model DID change its plan each time. What is true: the tool was called N times, nothing
    else succeeded in between, and the receipt read the same. The trace note says it was a
    receipt, so a reader can tell plan churn from a repeated look at the world."""
    feed = _Feed(_tracker())
    flagged = {RECEIPT_OF_CHANGE: True}
    actions = [feed(RECEIPT, tool="update_plan", work=4, data=flagged) for _ in range(3)]
    assert actions[-1] is N and feed.tracker.last_outcome_was_receipt
    said = feed.tracker.nudge_message()
    assert "called update_plan 3 times with no other work succeeding in between" in said
    assert "observed the SAME tool result" not in said and "without changing" not in said
    assert feed.tracker.evidence() == {
        "signals": SIG_REPEATED_OUTCOME,
        "tool": "update_plan",
        "repeats": 3,
        "receipt": True,
    }


def test_control_a_repeated_look_at_the_world_keeps_its_words_and_its_note() -> None:
    feed = _Feed(_tracker())
    actions = [feed(STATE, work=4) for _ in range(3)]
    assert actions[-1] is N and not feed.tracker.last_outcome_was_receipt
    assert "observed the SAME tool result 3 times" in feed.tracker.nudge_message()
    assert feed.tracker.evidence() == {
        "signals": SIG_REPEATED_OUTCOME,
        "tool": "Bash",
        "repeats": 3,
    }


def test_the_words_follow_the_result_the_batch_counted_highest() -> None:
    """One batch can hold a look and a receipt. The rail speaks of the one the tracker counted
    highest, which is the one ``evidence`` names: the two are read off the same fact."""

    def batch(tracker: StuckTracker, n: int, *, look: str, work: int) -> None:
        calls = [
            ToolCall(id=f"look{n}", name="Bash", arguments={"n": n}),
            ToolCall(id=f"plan{n}", name="update_plan", arguments={"n": n}),
        ]
        blocks = [
            ToolResultBlock(tool_use_id=f"look{n}", output=look),
            ToolResultBlock(tool_use_id=f"plan{n}", output=RECEIPT, data={RECEIPT_OF_CHANGE: True}),
        ]
        tracker.observe(calls, blocks, assistant_text="working", work=work)

    looked = _tracker()  # the look repeats; work moves, so each receipt is a new one
    for n in range(3):
        batch(looked, n, look=STATE, work=n + 1)
    assert (looked.evidence()["tool"], looked.last_outcome_was_receipt) == ("Bash", False)
    assert "observed the SAME tool result 3 times" in looked.nudge_message()

    # The other way round: every look reads differently, and the work count is held still (as
    # the loop holds it when nothing between two receipts SUCCEEDED), so the receipt repeats.
    churned = _tracker()
    for n in range(3):
        batch(churned, n, look=_work(0, n), work=7)
    assert (churned.evidence()["tool"], churned.last_outcome_was_receipt) == ("update_plan", True)
    assert "called update_plan 3 times" in churned.nudge_message()


def test_control_an_unflagged_result_repeats_whatever_work_ran_in_between() -> None:
    """ "Plan unchanged" carries no flag: it answers the same plan sent again, which is the
    churn. So does every look at the world. Work in between hides neither (ADR-0038)."""
    feed = _Feed(_tracker())
    unchanged = "Plan unchanged: 2/7 steps done · current: 3 Carry out the goal. Nothing moved"
    actions = []
    for k in range(1, 7):
        assert feed(_work(0, k), work=k) is C
        actions.append(feed(unchanged, tool="update_plan", work=k, data={"unchanged": True}))
    assert actions == LADDER


def test_an_errored_result_is_never_a_receipt_of_change() -> None:
    feed = _Feed(_tracker())
    flagged = {RECEIPT_OF_CHANGE: True}
    failed = "update_plan failed: the plan could not be saved to the session store (disk full)"
    actions = []
    for k in range(1, 4):
        assert feed(_work(0, k), work=k) is C
        actions.append(feed(failed, tool="update_plan", work=k, data=flagged, is_error=True))
    assert actions[-1] is N  # counted like any result: nothing changed, so nothing is excused


def test_a_receipt_is_never_the_something_new_of_a_lap() -> None:
    """The bound again, with a plan in the spin: probe, update the plan, stop, be sent round.
    The probe succeeded, so the work count moved and the receipt's identity with it. Were that
    "something new", every such lap would start the counts over and the probe never climb."""
    feed = _Feed(_tracker())
    actions = []
    for lap in range(7):
        actions.append(feed(STATE, lap=lap, work=lap + 1))
        flagged = {RECEIPT_OF_CHANGE: True}
        assert feed(RECEIPT, tool="update_plan", lap=lap, work=lap + 1, data=flagged) is C
    assert actions == [C, *LADDER]


def test_the_signature_keys_a_receipt_on_the_work_count_and_nothing_else_on_it() -> None:
    plain = outcome_signature("update_plan", RECEIPT, 2)
    assert plain is not None and plain == outcome_signature("update_plan", RECEIPT, 2, work=None)
    at_4 = outcome_signature("update_plan", RECEIPT, 2, work=4)
    assert at_4 is not None and at_4 != plain
    assert at_4 == outcome_signature("update_plan", RECEIPT, 2, work=4)
    assert at_4 != outcome_signature("update_plan", RECEIPT, 2, work=5)
    assert outcome_signature("update_plan", "ok", 0, work=4) is None  # still too short to count


# ── the real plan tool says which receipt is which ───────────────────────────

PLAN = [
    {"title": "Select the goal", "status": "done", "outcome": "g-1 selected"},
    {"title": "Carry out the goal that was selected", "status": "in_progress", "note": "began"},
    {"title": "Close the iteration"},
]


async def test_the_plan_tool_flags_plan_updated_and_neither_unchanged_receipt() -> None:
    ctx = ToolContext(workspace_root=Path("/tmp"), task_network=TaskNetwork())
    first = await UpdatePlanTool().execute({"tasks": PLAN}, ctx)
    noted = [PLAN[0], dict(PLAN[1], note="began; the script ran clean"), PLAN[2]]
    second = await UpdatePlanTool().execute({"tasks": noted}, ctx)
    for result in (first, second):
        assert result.output.startswith("Plan updated: 1/3 steps done")
        assert result.data is not None and result.data[RECEIPT_OF_CHANGE] is True
    assert first.output == second.output  # the plan moved; the receipt reads the same

    fresh = ToolContext(workspace_root=Path("/tmp"), task_network=TaskNetwork())
    untouched = [{"title": "Look around"}, {"title": "Then act"}]
    await UpdatePlanTool().execute({"tasks": untouched}, fresh)
    resent = await UpdatePlanTool().execute({"tasks": untouched}, fresh)
    assert resent.output.startswith("Plan unchanged")
    assert resent.data is not None and RECEIPT_OF_CHANGE not in resent.data

    # A step that carries its result and is sent back as it stands is advanced FOR the model
    # (ADR-0168 lever N). The model changed nothing, so that receipt is no receipt of change.
    worked = [PLAN[0], dict(PLAN[1], outcome="the script ran clean"), PLAN[2]]
    sent = await UpdatePlanTool().execute({"tasks": worked}, ctx)
    assert sent.data is not None and sent.data[RECEIPT_OF_CHANGE] is True
    asked = await UpdatePlanTool().execute({"tasks": worked}, ctx)  # asks once, changes nothing
    assert asked.data is not None and RECEIPT_OF_CHANGE not in asked.data
    advanced = await UpdatePlanTool().execute({"tasks": worked}, ctx)
    assert advanced.data is not None and advanced.data.get("autoadvanced") is True
    assert RECEIPT_OF_CHANGE not in advanced.data


# ── the loop: both doors, on both of its paths ───────────────────────────────


class _Probe(Tool):
    spec = ToolSpec(
        name="probe",
        description="the loop's housekeeping: the same answer every time",
        required_permission=PermissionTier.READ_ONLY,
        concurrency=ConcurrencyClass.READ_ONLY_SAFE,
    )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(STATE)


class _Work(Tool):
    spec = ToolSpec(
        name="work",
        description="distinct, successful work",
        required_permission=PermissionTier.READ_ONLY,
        concurrency=ConcurrencyClass.READ_ONLY_SAFE,
    )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(f"ok: step {args.get('n')} finished with a result of its own")


class _Resolver:
    """Answers the REAL Skill tool. ``pointers`` names the skills answered with the loader's
    "[already loaded]" pointer; every other known skill gets its body, flagged a re-entry (with
    ``first_is_a_load`` from its second call on, as the real loader does)."""

    def __init__(
        self,
        pointers: frozenset[str] = frozenset(),
        *,
        first_is_a_load: bool = False,
        reentry_pointers: frozenset[str] = frozenset(),
    ) -> None:
        self._reentry_pointers = reentry_pointers
        self._pointers = pointers
        self._to_load = {"cycle", "report"} if first_is_a_load else set()

    def names(self) -> list[str]:
        return ["cycle", "report"]

    def body(self, name: str) -> str | None:
        return f"# {name.title()}\n\nOpen the next {name} and carry it out.\n"

    async def load(self, name: str, *, query: str = "", args: str = "") -> SkillLoad:
        if name in self._pointers:
            text = f"[already loaded] the instructions for skill {name!r} are in your context."
            return SkillLoad(found=True, name=name, body=text, pointer=True)
        if name in self._reentry_pointers:
            text = f"[already loaded] go round with skill {name!r} again."
            return SkillLoad(found=True, name=name, body=text, pointer=True, reentry=True)
        again = name not in self._to_load
        self._to_load.discard(name)
        return SkillLoad(found=True, name=name, body=self.body(name), reentry=again)


def _call(tool: str, n: int, **arguments: object) -> LLMResult:
    call = ToolCall(id=f"{tool}-{n}", name=tool, arguments={"n": n, **arguments})
    return LLMResult(text="", tool_calls=[call], usage=Usage(total_tokens=1))


def _served(
    provider: _Scripted,
    tmp_path: Path,
    hook: _Hook,
    pointers: frozenset[str] = frozenset(),
    outside: Tool | None = None,
    first_is_a_load: bool = False,
    reentry_pointers: frozenset[str] = frozenset(),
) -> AgentLoop:
    """The ADR-0205 tests' loop (a vetoable turn, an in-process hook, a fake composer) with the
    two tools of a lap and the real Skill tool in front of a scripted resolver. With ``outside``
    it is open to the workspace's inboxes too, and that tool stands in for one of the two."""
    registry = default_registry()
    tools: dict[str, Tool] = {"probe": _Probe(), "work": _Work()}
    if outside is not None:
        tools[outside.spec.name] = outside
    for tool in tools.values():
        registry.register(tool)
    registry.register(UseSkillTool(), aliases=["use_skill"])
    loop = AgentLoop(
        provider,
        registry,
        Session(cwd=str(tmp_path), model=MODEL),
        workspace_root=tmp_path,
        max_iterations=60,
        turn_end_vetoable=True,
        compose_skill=_compose,
        skill_resolver=_Resolver(
            pointers, first_is_a_load=first_is_a_load, reentry_pointers=reentry_pointers
        ),
        permission_policy=PermissionPolicy(PermissionMode.ALLOW),
        consume_say_inbox=outside is not None,
        consume_observation_inbox=outside is not None,
    )
    loop.hook_manager.register_turn_end(hook)
    return loop


def _stuck_notes(loop: AgentLoop) -> list[tuple[str, int]]:
    """``(tool, repeats)`` of every ladder note on the turn's trace, in order."""
    notes = [e.data for e in loop._trace.events if e.data.get("kind") == "stuck"]
    return [(str(n.get("tool")), int(n.get("repeats") or 0)) for n in notes]


def _lap_of_work(n: int) -> list[LLMResult]:
    return [_call("probe", n), _call("work", n), _say(f"lap {n} is done")]


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_a_loop_the_hook_sends_round_draws_no_rung(tmp_path: Path, streamed: bool) -> None:
    """Door one. Four laps of housekeeping and work; the hook refuses the first three stops,
    naming the loop skill, and the harness delivers it each time (three, so the ADR-0187 fence
    stays out of it)."""
    script = [r for n in range(4) for r in _lap_of_work(n)]
    provider, hook = _Scripted(script), _Hook([SKILL_REASON] * 3)
    loop = _served(provider, tmp_path, hook)
    assert await _run(loop, "run the loop", streamed=streamed) == "completed"
    assert (hook.consulted, provider.calls, loop._loop_laps) == (4, len(script), 3)
    assert loop.session.loop_skill == "cycle loop"
    assert _stuck_notes(loop) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_control_a_refusal_in_plain_words_is_no_lap(tmp_path: Path, streamed: bool) -> None:
    """The same four laps under a hook that names no skill. Nothing says a loop is running, so
    nothing is a lap, and the third and fourth sighting draw the rungs they always drew."""
    script = [r for n in range(4) for r in _lap_of_work(n)]
    provider, hook = _Scripted(script), _Hook([PLAIN_REASON] * 3)
    loop = _served(provider, tmp_path, hook)
    assert await _run(loop, "run the loop", streamed=streamed) == "completed"
    assert (hook.consulted, loop._loop_laps) == (4, 0)
    assert _stuck_notes(loop) == [("probe", 3), ("probe", 4)]


def _own_loads(skill: str, laps: int) -> list[LLMResult]:
    """Laps the model starts itself: its own Skill call, the housekeeping, distinct work."""
    script: list[LLMResult] = []
    for n in range(laps):
        script += [_call("Skill", n, skill=skill, args="loop"), *_lap_of_work(n)[:2]]
    return [*script, _say("the run is over")]


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_the_loop_skills_body_answering_the_models_own_call_is_a_lap(
    tmp_path: Path, streamed: bool
) -> None:
    """Door two. A hook named the loop skill in an earlier turn (the session keeps it); in this
    one the model goes round by loading that skill itself, and gets the BODY each time."""
    provider = _Scripted(_own_loads("cycle", 5))
    loop = _served(provider, tmp_path, _Hook([]))
    loop.session.loop_skill = "cycle loop"
    assert await _run(loop, "run the loop", streamed=streamed) == "completed"
    assert loop._loop_laps == 5
    assert _stuck_notes(loop) == []


@pytest.mark.asyncio
async def test_control_a_pointer_is_not_a_lap(tmp_path: Path) -> None:
    provider = _Scripted(_own_loads("cycle", 5))
    loop = _served(provider, tmp_path, _Hook([]), pointers=frozenset({"cycle"}))
    loop.session.loop_skill = "cycle loop"
    assert (await loop.arun_turn("run the loop")).stop_reason == "completed"
    assert loop._loop_laps == 0
    assert _stuck_notes(loop) == [("probe", 3), ("probe", 4), ("probe", 5)]


@pytest.mark.asyncio
async def test_control_the_body_of_another_skill_is_not_a_lap(tmp_path: Path) -> None:
    """A model that hops between skills while it circles is still circling."""
    provider = _Scripted(_own_loads("report", 5))
    loop = _served(provider, tmp_path, _Hook([]))
    loop.session.loop_skill = "cycle loop"
    assert (await loop.arun_turn("run the loop")).stop_reason == "completed"
    assert loop._loop_laps == 0
    assert _stuck_notes(loop) == [("probe", 3), ("probe", 4), ("probe", 5)]


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_a_skill_asked_for_again_after_work_is_a_lap_before_a_hook_names_one(
    tmp_path: Path, streamed: bool
) -> None:
    """ADR-0503. A loop that never stops is never refused, so no hook has named its skill. The
    first call loads it, and each of the four after it is a round."""
    provider = _Scripted(_own_loads("cycle", 5))
    loop = _served(provider, tmp_path, _Hook([]), first_is_a_load=True)
    assert await _run(loop, "run the loop", streamed=streamed) == "completed"
    assert (loop.session.loop_skill, loop._loop_laps) == ("", 4)
    assert _stuck_notes(loop) == []


@pytest.mark.asyncio
async def test_control_the_first_call_for_a_skill_is_no_lap(tmp_path: Path) -> None:
    """Two skills loaded once each, with the same look at the world around them: no round."""
    script = [_call("Skill", 0, skill="cycle"), *_lap_of_work(0)[:2], _call("probe", 1)]
    script += [_call("Skill", 1, skill="report"), _call("probe", 2), _say("the run is over")]
    loop = _served(_Scripted(script), tmp_path, _Hook([]), first_is_a_load=True)
    assert (await loop.arun_turn("look twice")).stop_reason == "completed"
    assert loop._loop_laps == 0
    assert _stuck_notes(loop) == [("probe", 3)]


@pytest.mark.asyncio
async def test_a_model_that_repeats_a_skill_and_shows_nothing_new_is_still_caught(
    tmp_path: Path,
) -> None:
    """The bound of ADR-0209 holds here too: a round with nothing new starts no count over."""
    lap = [_call("Skill", 0, skill="cycle", args="loop"), _call("probe", 0)]
    loop = _served(_Scripted(lap * 12), tmp_path, _Hook([]), first_is_a_load=True)
    assert (await loop.arun_turn("run the loop")).stop_reason == "stuck"
    assert [n for tool, n in _stuck_notes(loop) if tool == "probe"] == [3, 4, 5, 6]


def _endless(shape: str, rounds: int = 200, probes: int = 1, files: int = 1) -> list[LLMResult]:
    """Rounds of a model that asks for a skill again, looks at the same thing and always finds
    something new beside it."""
    script: list[LLMResult] = []
    for n in range(rounds):
        skill = "report" if shape == "two skills" and n % 2 else "cycle"
        steps = [_call("Skill", n, skill=skill)]
        steps += [_call("probe", n * probes + k) for k in range(probes)]
        steps += [_call("work", n * files + k) for k in range(files)]
        if shape == "one call":
            calls = [c for step in steps for c in step.tool_calls]
            steps = [LLMResult(text="", tool_calls=calls, usage=Usage(total_tokens=1))]
        script += steps
    return script


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize("shape", ["one skill", "two skills", "one call"])
async def test_rounds_the_model_begins_itself_end_within_sixty_calls(
    tmp_path: Path, shape: str, streamed: bool
) -> None:
    """ADR-0503's bound: each round shows something new, so the bound of ADR-0209 never bites."""
    provider = _Scripted(_endless(shape))
    loop = _served(provider, tmp_path, _Hook([]), first_is_a_load=True)
    loop.max_iterations = 600
    assert await _run(loop, "run the loop", streamed=streamed) == "stuck"
    assert provider.calls <= 60


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize(("probes", "files", "ended_at"), [(4, 4, 57), (1, 9, 101)])
async def test_rounds_of_many_calls_end_soon_after_forty(
    tmp_path: Path, probes: int, files: int, ended_at: int, streamed: bool
) -> None:
    """ADR-0503's bound in calls: thirteen rounds of nine or eleven calls would be far more."""
    provider = _Scripted(_endless("one skill", probes=probes, files=files))
    loop = _served(provider, tmp_path, _Hook([]), first_is_a_load=True)
    loop.max_iterations = 600
    assert await _run(loop, "run the loop", streamed=streamed) == "stuck"
    assert provider.calls == ended_at


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize(("size", "counted", "ended_at"), [(58, 1, 350), (59, 0, 297)])
async def test_no_round_is_counted_once_the_turn_has_made_sixty_calls(
    tmp_path: Path, size: int, counted: int, ended_at: int, streamed: bool
) -> None:
    """The bound for the turn as a whole (ADR-0509). With rounds of 58 calls the second Skill
    call is the turn's 59th and counts; with rounds of 59 it is the 60th and does not."""
    provider = _Scripted(_endless("one skill", files=size - 2))
    loop = _served(provider, tmp_path, _Hook([]), first_is_a_load=True)
    loop.max_iterations = 600
    assert await _run(loop, "run the loop", streamed=streamed) == "stuck"
    assert (loop._loop_laps, provider.calls) == (counted, ended_at)


class _Delegate(_Scripted):
    """A delegate of ``size`` model calls: ``size - 1`` pieces of work, then its answer."""

    def __init__(self, size: int) -> None:
        super().__init__([_say("unused")])
        self._size = size

    async def acomplete(self, messages: Any, *, system: Any = None, tools: Any = None, **kw: Any):  # type: ignore[override]
        self.calls += 1
        if self.calls % self._size:
            return _call("work", self.calls)
        return _say(f"looked, answer {self.calls // self._size}")


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_a_delegates_calls_count_into_the_forty(tmp_path: Path, streamed: bool) -> None:
    """A round of a Skill call, the look and a delegate of 11 calls is 14 model calls, so only
    three rounds begin within 40 calls of the first counted one (ADR-0509)."""
    script: list[LLMResult] = []
    for n in range(40):
        script += [
            _call("Skill", n, skill="cycle"),
            _call("probe", n),
            _call("Task", n, description="a look", prompt=f"go {n}"),
        ]
    provider, delegate = _Scripted(script), _Delegate(11)
    loop = _served(provider, tmp_path, _Hook([]), first_is_a_load=True)
    loop.max_iterations = 600
    registry = ToolRegistry()
    registry.register(_Work())
    runner = SubAgentRunner(
        provider=delegate,
        registry=registry,
        settings=Settings(default_model=MODEL, context_window=8192, workspace_root=tmp_path),
        budget=IterationBudget(1000),
        workspace_root=tmp_path,
        permission_policy=PermissionPolicy(PermissionMode.ALLOW),
        parent_session=loop.session,
    )
    loop.spawner = SubAgentManager(runner, [GENERAL_PURPOSE], default=GENERAL_PURPOSE.name)
    loop.registry.register(TaskTool(), aliases=["Task"])
    assert await _run(loop, "run the loop", streamed=streamed) == "stuck"
    assert (loop._loop_laps, provider.calls + delegate.calls) == (3, 114)


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_a_healthy_loop_of_twelve_rounds_finishes_and_a_new_turn_has_its_own(
    tmp_path: Path, streamed: bool
) -> None:
    script = _own_loads("cycle", 12)
    provider = _Scripted(script + script)
    loop = _served(provider, tmp_path, _Hook([]), first_is_a_load=True)
    for turn in (1, 2):
        assert await _run(loop, "run the loop", streamed=streamed) == "completed"
        assert provider.calls == turn * 37
    assert _stuck_notes(loop) == []


@pytest.mark.asyncio
async def test_control_the_loop_a_hook_has_named_has_no_such_bound(tmp_path: Path) -> None:
    provider = _Scripted(_own_loads("cycle", 19))
    loop = _served(provider, tmp_path, _Hook([]), first_is_a_load=True)
    loop.session.loop_skill = "cycle loop"
    assert (await loop.arun_turn("run the loop")).stop_reason == "completed"
    assert loop._loop_laps == 19
    assert _stuck_notes(loop) == []


@pytest.mark.asyncio
async def test_a_re_entry_answered_by_the_pointer_is_a_lap_too(tmp_path: Path) -> None:
    """ADR-0430's opt-in answer, before a hook has named the loop."""
    loop = _served(
        _Scripted(_own_loads("cycle", 5)),
        tmp_path,
        _Hook([]),
        reentry_pointers=frozenset({"cycle"}),
    )
    assert (await loop.arun_turn("run the loop")).stop_reason == "completed"
    assert loop._loop_laps == 5
    assert _stuck_notes(loop) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_a_model_that_stops_after_every_probe_is_still_caught(
    tmp_path: Path, streamed: bool
) -> None:
    """THE BOUND, through both doors at once, where nothing else would end it: every lap the
    model loads the loop skill itself (so the ADR-0187 fence starts over each time), probes,
    stops in words and is refused. No lap after the first shows anything new, so the counts
    carry on and the ladder ends the turn. The hook is out of reasons by then and lets it."""
    lap = [_call("Skill", 0, skill="cycle", args="loop"), _call("probe", 0), _say("nothing to do")]
    provider, hook = _Scripted(lap * 12), _Hook([SKILL_REASON] * 6)
    loop = _served(provider, tmp_path, hook)
    assert await _run(loop, "run the loop", streamed=streamed) == "stuck"
    # One lap late (the first lap WAS new), and whole: nudge, read-only, step back, stop.
    assert _stuck_notes(loop) == [("probe", 3), ("probe", 4), ("probe", 5), ("probe", 6)]
    assert hook.consulted == 7  # six stops in words refused, then the ladder's own stop let go


# ── the loop: what comes in from outside (ADR-0484) ──────────────────────────


def _message(root: Path, n: int) -> None:
    assert write_say(say_path(root), f"question {n}")


def _suggestion(root: Path, n: int) -> None:
    assert write_nudge(nudge_path(root), f"suggestion {n}")


def _urgent_event(root: Path, n: int) -> None:
    event = {"urgentKind": "spoken-to", "logId": "log-a", "seq": n, "entry": {"text": f"line {n}"}}
    stage_urgent(urgent_path(root), "FRAMED-AS-DATA.\n\n", event, 100_000)


def _reading(root: Path, n: int) -> None:
    observation_path(root).write_text(_envelope({"nearby": [f"thing {n}"]}), encoding="utf-8")


class _WhileItRuns(Tool):
    """A tool of the lap during which the world outside puts something into the workspace, new
    each time. The loop reads it at the next boundary, so the lap starts AFTER this call."""

    def __init__(self, inner: Tool, stage: Callable[[Path, int], None], root: Path) -> None:
        self.spec, self._inner, self._stage, self._root = inner.spec, inner, stage, root

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        self._stage(self._root, int(args["n"]))
        return await self._inner.execute(args, ctx)


@pytest.fixture
def _no_pacing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The two delivery bounds are pinned elsewhere; here they would only hide a delivery."""
    monkeypatch.setattr(loop_module, "_OBSERVATION_INTERVAL_S", 0.0)
    monkeypatch.setattr(loop_module, "_URGENT_INTERVAL_S", 0.0)


def _rounds(n: int) -> list[LLMResult]:
    """One long turn that nothing sends round: housekeeping and work, again and again."""
    return [r for k in range(n) for r in _lap_of_work(k)[:2]] + [_say("the run is over")]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_pacing")
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize("stage", [_message, _suggestion, _urgent_event])
async def test_what_wants_an_answer_from_outside_is_a_lap(
    tmp_path: Path, streamed: bool, stage: Callable[[Path, int], None]
) -> None:
    """Door three. Somebody writes to a long turn during every round. The model has a reason of
    its own to look again each time, so the same housekeeping answer is no circle."""
    provider = _Scripted(_rounds(6))
    loop = _served(provider, tmp_path, _Hook([]), outside=_WhileItRuns(_Work(), stage, tmp_path))
    assert await _run(loop, "run the loop", streamed=streamed) == "completed"
    assert loop._loop_laps == 6
    assert _stuck_notes(loop) == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_pacing")
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize("line", ["question {n}", "/report {n}"], ids=["words", "command"])
async def test_a_line_typed_at_the_terminal_is_a_lap(
    tmp_path: Path, streamed: bool, line: str
) -> None:
    """The same door from the keyboard, which never touches the file: words, and a command that
    brings a skill's text into the turn."""
    loops: list[AgentLoop] = []

    def typed(_root: Path, n: int) -> None:
        loops[0].inject_user_line(line.format(n=n))

    outside = _WhileItRuns(_Work(), typed, tmp_path)
    loops.append(_served(_Scripted(_rounds(6)), tmp_path, _Hook([]), outside=outside))
    assert await _run(loops[0], "run the loop", streamed=streamed) == "completed"
    assert loops[0].take_typed_lines() == [], "a line was never delivered, so nothing was shown"
    assert loops[0]._loop_laps == 6
    assert _stuck_notes(loops[0]) == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_pacing")
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_control_a_reading_of_the_world_is_no_lap(tmp_path: Path, streamed: bool) -> None:
    """The same six rounds with a reading in place of a message. A reading comes by the clock
    whatever the model does, so it says nothing about a new round, and the rungs stay."""
    provider = _Scripted(_rounds(6))
    outside = _WhileItRuns(_Work(), _reading, tmp_path)
    loop = _served(provider, tmp_path, _Hook([]), outside=outside)
    assert await _run(loop, "run the loop", streamed=streamed) == "stuck"
    seen = [m.text for m in loop.session.messages if m.text.startswith("[perception")]
    assert len(seen) == 5, "the readings never reached the turn, so nothing was controlled"
    assert loop._loop_laps == 0
    assert _stuck_notes(loop) == [("probe", 3), ("probe", 4), ("probe", 5), ("probe", 6)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_pacing")
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize("stage", [_message, _suggestion, _urgent_event])
async def test_a_model_that_answers_nobody_and_probes_on_is_still_caught(
    tmp_path: Path, streamed: bool, stage: Callable[[Path, int], None]
) -> None:
    """THE BOUND at this door: somebody writes before every probe, and the model only ever asks
    the same question again. No lap after the first shows anything new, so the counts carry on."""
    provider = _Scripted([_call("probe", n) for n in range(12)])
    loop = _served(provider, tmp_path, _Hook([]), outside=_WhileItRuns(_Probe(), stage, tmp_path))
    assert await _run(loop, "run the loop", streamed=streamed) == "stuck"
    assert loop._loop_laps == 6
    # One lap late (the first lap WAS new), and whole: nudge, read-only, step back, stop.
    assert _stuck_notes(loop) == [("probe", 3), ("probe", 4), ("probe", 5), ("probe", 6)]


# ── the loop: the real plan tool's receipt ───────────────────────────────────


def _plan_noted(k: int) -> LLMResult:
    """The same three steps, the second in progress, its note carrying what was learned so
    far. The done count and the current step never move, so neither does the receipt."""
    tasks = [
        {"title": "Select the goal", "status": "done", "outcome": "g-1 selected"},
        {"title": "Carry out the goal", "status": "in_progress", "note": f"so far: {k} checks"},
        {"title": "Close the iteration"},
    ]
    call = ToolCall(id=f"plan-{k}", name="update_plan", arguments={"tasks": tasks})
    return LLMResult(text="", tool_calls=[call], usage=Usage(total_tokens=1))


def _journal(entries: int, *, work_in_between: bool) -> list[LLMResult]:
    script = [_plan_noted(0), _judge_ok()]  # the judge reads a turn's first plan: a side call
    for k in range(1, entries):
        if work_in_between:
            script.append(_call("work", k))
        script.append(_plan_noted(k))
    return [*script, _say("the goal is carried out: the answer"), _review_ok()]


def _receipts(loop: AgentLoop) -> list[str]:
    """The output of every ``update_plan`` result of the session, in order."""
    return [
        block.output.split("\n", 1)[0]
        for message in loop.session.messages
        for block in message.blocks
        if isinstance(block, ToolResultBlock) and block.tool_use_id.startswith("plan-")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_a_model_journalling_into_its_plan_between_steps_draws_no_rung(
    tmp_path: Path, streamed: bool
) -> None:
    provider = _Scripted(_journal(7, work_in_between=True))
    loop = _served(provider, tmp_path, _Hook([]))
    await _run(loop, "carry out the goal", streamed=streamed)
    receipts = _receipts(loop)
    # THE PREMISE, from the real tool: seven edits that each changed the plan, one receipt text.
    assert len(receipts) == 7 and len(set(receipts)) == 1
    assert receipts[0].startswith("Plan updated: 1/3 steps done")
    assert _stuck_notes(loop) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_control_rewriting_the_plan_with_nothing_in_between_still_climbs(
    tmp_path: Path, streamed: bool
) -> None:
    """The same seven edits with no work between them: plan churn. Since ADR-0364 the plan-only
    bound answers the third of them unexecuted, before any receipt can come back a third time,
    and the ladder still climbs: on the bound's refusals, one rung per refusal after the first.
    (The receipt rung of ADR-0209 is still reached when a non-work call such as a skill load
    sits between the edits, which ends a plan-only run: the next test.)"""
    provider = _Scripted(_journal(7, work_in_between=False))
    loop = _served(provider, tmp_path, _Hook([]))
    await _run(loop, "carry out the goal", streamed=streamed)
    receipts = _receipts(loop)
    assert [r.startswith("Plan updated") for r in receipts[:2]] == [True, True]
    assert receipts[2:] and all(
        r.startswith("Not executed: this is response") for r in receipts[2:]
    )
    # ...and it is NAMED for what it is, on the trace and on the wire (the rail is a user
    # message of the session): plan calls the harness refused, not a tool that failed and not
    # a result observed again with nothing changed.
    first = next(e.data for e in loop._trace.events if e.data.get("kind") == "stuck")
    assert first.get("signals") == "plan-only" and first.get("plan_only") == 4
    rails = [m.text for m in loop.session.messages if m.role == "user"]
    assert any("sent 4 responses in a row that call only the plan tools" in r for r in rails)
    assert not any("has failed" in r for r in rails)
    assert not any("observed the SAME tool result" in r for r in rails)


def _journal_with_skill_loads(entries: int) -> list[LLMResult]:
    """Plan edits with a skill load between each pair: no WORK in between (ADR-0196 does not
    count a skill load), but a call to another tool, so no plan-only run either."""
    script = [_plan_noted(0), _judge_ok()]
    for k in range(1, entries):
        call = ToolCall(id=f"skill-{k}", name="use_skill", arguments={"name": "other"})
        script.append(LLMResult(text="", tool_calls=[call], usage=Usage(total_tokens=1)))
        script.append(_plan_noted(k))
    return [*script, _say("the goal is carried out: the answer"), _review_ok()]


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_control_plan_churn_between_skill_loads_still_draws_the_receipt_rung(
    tmp_path: Path, streamed: bool
) -> None:
    """ADR-0209's receipt rung where the plan-only bound does not reach: every edit executes,
    and the third identical receipt with no work in between draws the first rung, named as a
    receipt."""
    provider = _Scripted(_journal_with_skill_loads(4))
    loop = _served(provider, tmp_path, _Hook([]))
    await _run(loop, "carry out the goal", streamed=streamed)
    assert all(r.startswith("Plan updated") for r in _receipts(loop))
    assert _stuck_notes(loop)[:1] == [("update_plan", 3)]
    first = next(e.data for e in loop._trace.events if e.data.get("kind") == "stuck")
    assert first.get("receipt") is True
    rails = [m.text for m in loop.session.messages if m.role == "user"]
    assert any("called update_plan 3 times with no other work succeeding" in r for r in rails)
    assert not any("observed the SAME tool result" in r for r in rails)


def test_the_step_seeded_for_plan_churn_is_the_work_and_not_a_re_measurement(
    tmp_path: Path,
) -> None:
    """Rung 1 turns the evidence into plan steps (ADR-0057). For a repeated look the step asks
    what the result already tells you. A receipt tells nothing, so the step is the work itself,
    and one successful work call is also what makes the next receipt a new one. CONTROL: the
    repeated look keeps its step."""
    loop = _served(_Scripted([_say("unused")]), tmp_path, _Hook([]))
    churn, look = _Feed(_tracker()), _Feed(_tracker())
    for _ in range(3):
        churn(RECEIPT, tool="update_plan", work=4, data={RECEIPT_OF_CHANGE: True})
        look(STATE, work=4)
    seeded = [step.title for step in loop._seed_investigation_steps(churn.tracker)]
    assert seeded[0] == "Do: one piece of actual work on the step you were on"
    assert not any("re-measuring" in title for title in seeded)
    seeded = [step.title for step in loop._seed_investigation_steps(look.tracker)]
    assert seeded[0] == "Investigate: what the result you keep re-measuring already tells you"
    assert not any(title.startswith("Do:") for title in seeded)


# ── the two bounds on a round the model begins itself: what the tests above leave open ───


@pytest.mark.asyncio
@pytest.mark.parametrize(("files", "counted", "ended_at"), [(38, 2, 245), (39, 1, 210)])
async def test_a_round_begun_forty_calls_after_the_first_is_the_last_one_counted(
    tmp_path: Path, files: int, counted: int, ended_at: int
) -> None:
    """A round of three calls, then rounds of 40 or 41. The first counted one begins at the 4th
    call, and the next at the 44th, which is counted, or at the 45th, which is not."""
    script = _endless("one skill", rounds=1) + _endless("one skill", files=files)
    provider = _Scripted(script)
    loop = _served(provider, tmp_path, _Hook([]), first_is_a_load=True)
    loop.max_iterations = 600
    assert await _run(loop, "run the loop", streamed=False) == "stuck"
    assert (loop._loop_laps, provider.calls) == (counted, ended_at)


def _delegating(provider: _Scripted, root: Path, delegate: _Delegate) -> AgentLoop:
    """A loop whose ``Task`` starts ``delegate``, with the delegate's records in its session."""
    loop = _served(provider, root, _Hook([]), first_is_a_load=True)
    loop.max_iterations = 600
    registry = ToolRegistry()
    registry.register(_Work())
    runner = SubAgentRunner(
        provider=delegate,
        registry=registry,
        settings=Settings(default_model=MODEL, context_window=8192, workspace_root=root),
        budget=IterationBudget(1000),
        workspace_root=root,
        permission_policy=PermissionPolicy(PermissionMode.ALLOW),
        parent_session=loop.session,
    )
    loop.spawner = SubAgentManager(runner, [GENERAL_PURPOSE], default=GENERAL_PURPOSE.name)
    loop.registry.register(TaskTool(), aliases=["Task"])
    return loop


@pytest.mark.asyncio
@pytest.mark.parametrize(("size", "counted"), [(55, 1), (56, 0)])
async def test_a_delegates_calls_count_into_the_sixty(
    tmp_path: Path, size: int, counted: int
) -> None:
    """Three calls of the turn's own and one delegate. With a delegate of 55 calls the second
    Skill call is the turn's 59th and counts; with one of 56 it is the 60th and does not."""
    first = [_call("Skill", 0, skill="cycle"), _call("probe", 0)]
    first += [_call("Task", 0, description="a look", prompt="go")]
    script = first + [_call("Skill", 1, skill="cycle"), _call("probe", 1), _say("done")]
    loop = _delegating(_Scripted(script), tmp_path, _Delegate(size))
    assert await _run(loop, "run the loop", streamed=False) == "completed"
    assert loop._loop_laps == counted


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_a_delegate_of_an_earlier_turn_is_none_of_this_turns_calls(
    tmp_path: Path, streamed: bool
) -> None:
    """A turn with a delegate of 60 calls, then a healthy loop of twelve rounds: it finishes."""
    first = [_call("Task", 0, description="a look", prompt="go"), _say("done")]
    loop = _delegating(_Scripted(first + _own_loads("cycle", 12)), tmp_path, _Delegate(60))
    for ask, counted in (("have a look", 0), ("run the loop", 11)):
        assert await _run(loop, ask, streamed=streamed) == "completed"
        assert loop._loop_laps == counted
    assert _stuck_notes(loop) == []


def test_only_a_delegates_own_calls_are_added_to_the_turns(tmp_path: Path) -> None:
    """Of the session's records the turn's own calls are left out, since the loop has counted
    them, and so are side calls: the turn's critic, and a delegate's."""
    loop = _served(_Scripted([_say("unused")]), tmp_path, _Hook([]))
    for kind in ("", "critic", "sub_agent:plan", "sub_agent:plan/critic"):
        loop.session.add_usage(Usage(total_tokens=1), side_call=kind)
    assert loop._turn_calls() == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("others", "stop", "counted", "asked"), [(37, "completed", 7, 38), (38, "stuck", 6, 36)]
)
async def test_a_healthy_loop_still_finishes_after_37_calls_of_other_work_and_not_after_38(
    tmp_path: Path, others: int, stop: str, counted: int, asked: int
) -> None:
    """Twelve healthy rounds after ``others`` calls of the same turn: the call that starts a
    delegate and the delegate's own. The turn's sixtieth call ends the counting (ADR-0509), so the
    last rounds share one count of the look that repeats in them. After 37 calls it reaches five
    and the loop still finishes; after 38 it reaches six and the turn is ended, in the twelfth
    round."""
    script = [_call("Task", 0, description="a look", prompt="go")] + _own_loads("cycle", 12)
    provider = _Scripted(script)
    loop = _delegating(provider, tmp_path, _Delegate(others - 1))
    assert await _run(loop, "run the loop", streamed=False) == stop
    assert (loop._loop_laps, provider.calls) == (counted, asked)
