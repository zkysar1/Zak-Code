"""ADR-0492: no line from outside lifts the stuck ladder's last bound.

A line that reaches a running turn (a person's message, a viewer's suggestion, an urgent event)
starts the ladder's counts over when the round before it showed something new (ADR-0484). One look
that always changes is enough for that, so a turn whose lines keep coming could ask one question
for ever, and the turn itself can keep them coming: a shell command can write the file they arrive
in, and an event can be the world's answer to what the model just did.

So the rounds that lines begin are counted too. A round in which the model asks again what an
earlier round had already told it, gets the same answer and sees almost nothing new adds one to a
row; any other round ends it. Every eighth draws a nudge, the twenty-fourth ends the turn.

A visit of many people looks almost the same from here, and it must go on. So every case that is
stopped stands beside one that is not: other words with the same receipt, a round with work in it,
a model that leaves the question out once it is told, laps of a loop skill.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from tests.test_loop_observation import _envelope
from tests.test_refused_stop_silences_answer_now import _Hook, _run, _say, _Scripted
from tests.test_stuck_counts_by_lap import (
    STATE,
    _call,
    _message,
    _no_pacing,  # noqa: F401 — a fixture
    _Probe,
    _served,
    _suggestion,
    _urgent_event,
    _WhileItRuns,
)
from zakcode.agent.loop import _UNOBSERVING_TOOLS, AgentLoop
from zakcode.agent.stuck import (
    LINE_ROUND_NEW_MAX,
    LINE_ROUNDS_AT,
    LINE_ROUNDS_STOP,
    SIG_LINE_ROUNDS,
    StuckAction,
    StuckTracker,
)
from zakcode.messages import ToolResultBlock
from zakcode.providers.base import LLMResult, ToolCall
from zakcode.session.observation_inbox import observation_path
from zakcode.tools.base import Tool
from zakcode.usage import Usage

C, N, ST = StuckAction.CONTINUE, StuckAction.NUDGE, StuckAction.STOP
SAID = "Said aloud. Everybody within earshot has heard it."


def _word(n: int) -> str:
    """A word of its own for each number: numbers in a question are masked, letters are not."""
    return "".join(chr(ord("a") + int(digit)) for digit in str(n))


class _Rounds:
    """Hands a tracker whole rounds: (command, answer) pairs, one call each, after one more line."""

    def __init__(self) -> None:
        self.tracker = StuckTracker(
            uncounted_outcome_tools=_UNOBSERVING_TOOLS, shell_tools=frozenset({"Bash"})
        )
        self.line = self.lap = self.n = 0

    def ask(self, command: str, answer: str, *, epoch: int = 0) -> StuckAction:
        self.n += 1
        arguments = {"command": command, "description": f"look again, {_word(self.n)}"}
        call = ToolCall(id=f"c{self.n}", name="Bash", arguments=arguments)
        block = ToolResultBlock(tool_use_id=call.id, output=answer)
        self.tracker.observe(
            [call], [block], assistant_text="on it", epoch=epoch, lap=self.lap, line=self.line
        )
        return self.tracker.next_action()

    def __call__(self, *asked: tuple[str, str], epoch: int = 0) -> StuckAction:
        """One round, begun by a line. Only its first call can be told what the row stands at."""
        self.line += 1
        self.lap += 1
        first, *rest = [self.ask(command, answer, epoch=epoch) for command, answer in asked]
        assert rest == [C] * len(rest)
        return first

    def new(self, k: int = 0) -> tuple[str, str]:
        """A look that always answers something the turn has not seen."""
        return "look --at clock", f"the clock on the wall of the hall reads {_word(self.n)}-{k}"


LOOK = ("state.sh", STATE)


# ── the row ──────────────────────────────────────────────────────────────────


def test_a_circle_that_lines_keep_alive_is_nudged_twice_and_then_ended() -> None:
    """One changing thing and one question asked again in every round. The first round tells the
    model something, so the row begins with the second, and a round is judged when the next line
    ends it. From the twenty-fourth on every round is a stop: a hook may refuse one."""
    rounds = _Rounds()
    drawn = {k: a for k in range(1, 29) if (a := rounds(LOOK, rounds.new())) is not C}
    assert drawn == {10: N, 18: N, 26: ST, 27: ST, 28: ST}
    assert (LINE_ROUNDS_AT, LINE_ROUNDS_STOP) == (8, 24)


def test_a_stop_that_the_hook_refused_leaves_the_row_as_it_is() -> None:
    rounds = _Rounds()
    for _ in range(25):
        rounds(LOOK, rounds.new())
    for _ in range(3):
        assert rounds(LOOK, rounds.new()) is ST
        rounds.tracker.reset()  # what the loop does when a turn-end hook sends the turn on


def test_two_questions_that_take_turns_are_no_way_out() -> None:
    """Asked in ANY earlier round, or a circle of two looks would never form a row."""
    rounds, other = _Rounds(), ("doors.sh", "both doors of the hall are closed and nobody waits")
    drawn = [rounds(LOOK if k % 2 else other, rounds.new()) for k in range(30)]
    assert drawn.index(N) == 10 and ST in drawn


def test_what_stands_beside_a_question_and_its_numbers_do_not_make_it_another() -> None:
    """The words that say what a command is for are new each time (``ask`` writes them so), and a
    counter in the command is no other question."""
    rounds = _Rounds()
    drawn = [rounds((f"state.sh --try {k} > out{k}", STATE), rounds.new()) for k in range(30)]
    assert ST in drawn


# ── what ends a row, and what never begins one ───────────────────────────────


def test_a_visit_in_which_every_answer_reads_like_the_last_goes_on() -> None:
    """The receipts of speaking are the same each time, the words are not: a conversation."""
    rounds = _Rounds()
    for k in range(60):
        assert rounds((f"say '{_word(k)}'", SAID), rounds.new()) is C


def test_a_round_with_more_new_in_it_is_work_and_ends_the_row() -> None:
    def drawn(new: int) -> list[StuckAction]:
        rounds = _Rounds()
        return [rounds(LOOK, *(rounds.new(k) for k in range(new))) for _ in range(40)]

    assert set(drawn(LINE_ROUND_NEW_MAX + 1)) == {C}
    assert ST in drawn(LINE_ROUND_NEW_MAX)  # CONTROL: one new result fewer, and it is a row


def test_one_round_that_asks_nothing_again_ends_the_row() -> None:
    """What a model does that heeds the nudge. Twenty-two rounds of a row, one without the
    question, and it takes a whole row again."""
    rounds = _Rounds()
    for _ in range(23):
        rounds(LOOK, rounds.new())
    assert rounds(rounds.new()) is C
    drawn = {k: a for k in range(1, 27) if (a := rounds(LOOK, rounds.new())) is not C}
    assert drawn == {9: N, 17: N, 25: ST, 26: ST}


def test_after_an_edit_a_look_is_a_new_look() -> None:
    """Edit, then the same check, the same answer: the world changed in between (ADR-0038)."""
    rounds = _Rounds()
    for k in range(40):
        assert rounds(LOOK, rounds.new(), epoch=k) is C


def test_laps_of_a_loop_skill_are_no_rounds_of_this_bound() -> None:
    """Housekeeping and one new result a lap is a healthy loop (ADR-0209), however long it runs.
    And a lap inside a round belongs to it: what it showed is new in that round."""
    rounds = _Rounds()
    for _ in range(60):
        rounds.lap += 1
        assert rounds.ask(*LOOK) is C
        assert rounds.ask(*rounds.new()) is C

    mixed = _Rounds()
    for _ in range(40):
        assert mixed(LOOK, mixed.new(0), mixed.new(1)) is C
        mixed.lap += 1  # the loop skill comes round before the next line does
        assert mixed.ask(*mixed.new(2)) is C
        assert mixed.ask(*mixed.new(3)) is C


# ── what is said ─────────────────────────────────────────────────────────────


def test_the_words_and_the_note_say_what_was_counted() -> None:
    rounds = _Rounds()
    for _ in range(9):
        rounds(LOOK, rounds.new())
    assert rounds(LOOK) is N and rounds.tracker.last_was_line_rounds
    said = rounds.tracker.nudge_message()
    assert "For 8 rounds in a row now, each begun by a line from outside" in said
    assert "(the last time with Bash)" in said and "After 24 such rounds in a row" in said
    assert "stuck" not in said and "failed" not in said  # nothing failed, and it may be a visit
    assert rounds.tracker.evidence() == {
        "signals": SIG_LINE_ROUNDS,
        "line_rounds": 8,
        "asked_again": "Bash",
    }


# ── the loop, on both of its paths ───────────────────────────────────────────


def _shell(n: int, command: str) -> LLMResult:
    call = ToolCall(id=f"shell-{n}", name="Bash", arguments={"command": command})
    return LLMResult(text="", tool_calls=[call], usage=Usage(total_tokens=1))


def _open(
    script: list[LLMResult], root: Path, outside: Tool, said: str = "the run is over"
) -> tuple[AgentLoop, _Scripted]:
    """The loop of the lap tests with its inboxes open, and long enough for forty rounds."""
    provider = _Scripted([*script, _say(said)])
    loop = _served(provider, root, _Hook([]), outside=outside)
    loop.max_iterations = 200
    return loop, provider


def _rows(loop: AgentLoop) -> list[int]:
    """The row's length at every rung it drew, and nothing else may have drawn one."""
    notes = [e.data for e in loop._trace.events if e.data.get("kind") == "stuck"]
    assert all(note["signals"] == SIG_LINE_ROUNDS for note in notes), notes
    return [int(note["line_rounds"]) for note in notes]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_pacing")
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize("inbox", [".say", ".nudge"])
async def test_a_turn_that_writes_its_own_lines_with_a_shell_command_is_ended(
    tmp_path: Path, streamed: bool, inbox: str
) -> None:
    """The case itself, through the real shell tool and the real inbox: in every round the model
    writes itself a line, looks at one changing thing and asks one question again. Nothing else
    ends it, since each line starts the counts over."""
    script = [
        step
        for n in range(40)
        for step in (_shell(n, f"echo look around {_word(n)}> {inbox}"), _call("work", n))
        + (_call("probe", n),)
    ]
    loop, provider = _open(script, tmp_path, _Probe())
    assert await _run(loop, "look around", streamed=streamed) == "stuck"
    assert _rows(loop) == [8, 16, 24]
    assert (loop._outside_laps, provider.calls) == (26, 26 * 3 - 1)
    hints = [m.text for m in loop.session.messages if "rounds in a row now" in m.text]
    assert len(hints) == 2, "the nudges never reached the conversation"
    assert not any("investigative steps" in hint for hint in hints)
    assert loop.session.task_network.tasks == []  # and none was put in the plan


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_pacing")
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_an_event_that_answers_the_models_own_act_is_no_way_out(
    tmp_path: Path, streamed: bool
) -> None:
    """The world answers every probe with an urgent event, new each time."""
    script = [step for n in range(40) for step in (_call("work", n), _call("probe", n))]
    loop, _ = _open(script, tmp_path, _WhileItRuns(_Probe(), _urgent_event, tmp_path))
    assert await _run(loop, "look around", streamed=streamed) == "stuck"
    assert _rows(loop) == [8, 16, 24]


class _Voice(_Probe):
    """Speaks: other words each time, the same receipt."""

    async def execute(self, args, ctx):  # type: ignore[no-untyped-def, override]
        result = await super().execute(args, ctx)
        return type(result).ok(SAID)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_pacing")
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize("stage", [_message, _suggestion, _urgent_event])
async def test_a_long_visit_of_many_people_goes_on(
    tmp_path: Path, streamed: bool, stage: Callable[[Path, int], None]
) -> None:
    """Forty people, one after the other, in one turn. Each is looked at and answered in words of
    their own. The turn is not stopped, and nothing is said to it either."""
    script = [
        step for n in range(40) for step in (_call("work", n), _call("probe", n, words=_word(n)))
    ]
    loop, _ = _open(script, tmp_path, _WhileItRuns(_Voice(), stage, tmp_path))
    assert await _run(loop, "receive the visitors", streamed=streamed) == "completed"
    assert loop._outside_laps == 40
    assert _rows(loop) == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_pacing")
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_a_reading_of_the_world_begins_no_round_of_the_bound(
    tmp_path: Path, streamed: bool
) -> None:
    """A reading comes by the clock and starts no lap (ADR-0484), so it is no line here either: the
    ordinary count catches the same circle long before the twenty-fourth round."""

    def reading(root: Path, n: int) -> None:
        text = _envelope({"nearby": [f"thing {n}"]})
        observation_path(root).write_text(text, encoding="utf-8")

    script = [step for n in range(40) for step in (_call("work", n), _call("probe", n))]
    loop, provider = _open(script, tmp_path, _WhileItRuns(_Probe(), reading, tmp_path))
    assert await _run(loop, "look around", streamed=streamed) == "stuck"
    assert loop._outside_laps == 0 and provider.calls < 20
