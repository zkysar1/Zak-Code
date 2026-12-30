"""ADR-0493: no line from outside lifts the stuck ladder's last bound.

A line that reaches a running turn (a person's message, a viewer's suggestion, an urgent event)
starts the ladder's counts over when the round before it showed something new (ADR-0484). One look
that always changes is enough for that, so a turn whose lines keep coming could ask one question
for ever, and the turn itself can keep them coming: a shell command can write the file they arrive
in, and an event can be the world's answer to what the model just did.

So the rounds that lines begin are counted too. A round in which the model asks again what an
earlier round had already told it, gets the same answer and sees almost nothing new adds one to a
row; any other round ends it. A row of 8, of 16 and of 32 draws a hint, one of 64 ends the turn.

A visit of many people looks almost the same from here, and it must go on. So every case that is
stopped stands beside one that is not: other words with the same receipt, another number in the
question, a round with work in it, a model that leaves the question out once it is told, laps of a
loop skill. A shop in which one list is read for every customer makes a row too. It gets the hints,
and forty customers are served.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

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
    _Work,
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
from zakcode.permissions import PermissionTier
from zakcode.providers.base import LLMResult, ToolCall
from zakcode.session.observation_inbox import observation_path
from zakcode.tools.base import (
    RECEIPT_OF_CHANGE,
    ConcurrencyClass,
    Tool,
    ToolContext,
    ToolResult,
    ToolSpec,
)
from zakcode.usage import Usage

C, N, ST = StuckAction.CONTINUE, StuckAction.NUDGE, StuckAction.STOP
SAID = "Said aloud. Everybody within earshot has heard it."


def _word(n: int) -> str:
    """A word of its own for each number: an answer is compared with its long numbers masked."""
    return "".join(chr(ord("a") + int(digit)) for digit in str(n))


class _Rounds:
    """Hands a tracker whole rounds: (command, answer) pairs, one call each, after one more line.
    The answer of a command in ``changes`` is a receipt of a change."""

    def __init__(self, *changes: str, tool: str = "Bash") -> None:
        self.changes, self.tool = changes, tool
        self.tracker = StuckTracker(
            uncounted_outcome_tools=_UNOBSERVING_TOOLS, shell_tools=frozenset({"Bash"})
        )
        self.line = self.lap = self.n = 0

    def ask(
        self,
        command: str,
        answer: str,
        *,
        epoch: int = 0,
        said: str = "on it",
        failed: bool = False,
        data: dict[str, Any] | None = None,
    ) -> StuckAction:
        self.n += 1
        if command in self.changes:
            data = {RECEIPT_OF_CHANGE: True}
        arguments = {"command": command}
        if self.tool == "Bash":
            arguments["description"] = f"look again, {_word(self.n)}"
        call = ToolCall(id=f"c{self.n}", name=self.tool, arguments=arguments)
        block = ToolResultBlock(tool_use_id=call.id, output=answer, is_error=failed, data=data)
        self.tracker.observe(
            [call], [block], assistant_text=said, epoch=epoch, lap=self.lap, line=self.line
        )
        return self.tracker.next_action()

    def begin(self) -> None:
        """A line has come: the loop counts one more line and one more lap."""
        self.line += 1
        self.lap += 1

    def __call__(self, *asked: tuple[str, str], epoch: int = 0) -> StuckAction:
        """One round, begun by a line. Only its first call can be told what the row stands at."""
        self.begin()
        first, *rest = [self.ask(command, answer, epoch=epoch) for command, answer in asked]
        assert rest == [C] * len(rest)
        return first

    def new(self, k: int = 0) -> tuple[str, str]:
        """A look that always answers something the turn has not seen."""
        return "look --at clock", f"the clock on the wall of the hall reads {_word(self.n)}-{k}"


LOOK = ("state.sh", STATE)


# ── the row ──────────────────────────────────────────────────────────────────


def test_a_circle_that_lines_keep_alive_is_told_so_and_then_ended() -> None:
    """One changing thing and one question asked again in every round. The first round tells the
    model something, so the row begins with the second, and a round is judged when the next line
    ends it. From the sixty-fourth on every round is a stop: a hook may refuse one."""
    rounds = _Rounds()
    drawn = {k: a for k in range(1, 69) if (a := rounds(LOOK, rounds.new())) is not C}
    assert drawn == {10: N, 18: N, 34: N, 66: ST, 67: ST, 68: ST}
    assert (LINE_ROUNDS_AT, LINE_ROUNDS_STOP) == ((8, 16, 32), 64)


def test_a_stop_that_the_hook_refused_leaves_the_row_as_it_is() -> None:
    rounds = _Rounds()
    for _ in range(65):
        rounds(LOOK, rounds.new())
    for _ in range(3):
        assert rounds(LOOK, rounds.new()) is ST
        rounds.tracker.reset()  # what the loop does when a turn-end hook sends the turn on


def test_two_questions_that_take_turns_are_no_way_out() -> None:
    """Asked in ANY earlier round, or a circle of two looks would never form a row."""
    rounds, other = _Rounds(), ("doors.sh", "both doors of the hall are closed and nobody waits")
    drawn = [rounds(LOOK if k % 2 else other, rounds.new()) for k in range(70)]
    assert drawn.index(N) == 10 and ST in drawn


def test_what_stands_beside_a_question_does_not_make_it_another() -> None:
    """The words that say what a command is for are new each time (``ask`` writes them so), and
    neither is the file that its answer goes to part of what it asks."""
    rounds = _Rounds()
    drawn = [rounds((f"state.sh > out{k}", STATE), rounds.new()) for k in range(70)]
    assert ST in drawn


# ── what ends a row, and what never begins one ───────────────────────────────


def test_a_visit_in_which_every_answer_reads_like_the_last_goes_on() -> None:
    """The receipts of speaking are the same each time, the words are not: a conversation."""
    rounds = _Rounds()
    for k in range(80):
        assert rounds((f"say '{_word(k)}'", SAID), rounds.new()) is C


@pytest.mark.parametrize("tool", ["Bash", "serve"])
def test_another_number_is_another_question(tool: str) -> None:
    """Order 101 is not order 102, though both are answered with the same words. Told to leave the
    call out, the model would leave out somebody's order."""
    rounds, receipt = _Rounds(tool=tool), "served: it stands on the counter, and it is paid"
    for k in range(80):
        assert rounds((f"serve.sh --order {101 + k}", receipt), rounds.new()) is C


def test_a_question_asked_twice_in_one_round_is_not_asked_again() -> None:
    """Known is what an EARLIER round told. Here every round has a question of its own."""
    rounds = _Rounds()
    for k in range(80):
        look = (f"state.sh --of {_word(k)}", STATE)
        assert rounds(look, look, rounds.new()) is C


def test_a_receipt_of_a_change_answers_no_question() -> None:
    """The same order with the same receipt each time: something was done, and nothing was asked."""
    rounds = _Rounds("state.sh")
    for _ in range(80):
        assert rounds(LOOK, rounds.new()) is C


def test_a_round_with_more_new_in_it_is_work_and_ends_the_row() -> None:
    def drawn(new: int) -> list[StuckAction]:
        rounds = _Rounds()
        return [rounds(LOOK, *(rounds.new(k) for k in range(new))) for _ in range(80)]

    assert set(drawn(LINE_ROUND_NEW_MAX + 1)) == {C}
    assert ST in drawn(LINE_ROUND_NEW_MAX)  # CONTROL: one new result fewer, and it is a row


def test_one_round_that_asks_nothing_again_ends_the_row() -> None:
    """What a model does that heeds the hint. Sixty-three rounds of a row, one without the
    question, and it takes a whole row again."""
    rounds = _Rounds()
    for _ in range(64):
        rounds(LOOK, rounds.new())
    assert rounds(rounds.new()) is C
    drawn = {k: a for k in range(1, 67) if (a := rounds(LOOK, rounds.new())) is not C}
    assert drawn == {9: N, 17: N, 33: N, 65: ST, 66: ST}


def test_after_an_edit_a_look_is_a_new_look() -> None:
    """Edit, then the same check, the same answer: the world changed in between (ADR-0038)."""
    rounds = _Rounds()
    for k in range(80):
        assert rounds(LOOK, rounds.new(), epoch=k) is C


def test_laps_of_a_loop_skill_are_no_rounds_of_this_bound() -> None:
    """Housekeeping and one new result a lap is a healthy loop (ADR-0209), however long it runs.
    And a lap inside a round belongs to it: what it showed is new in that round."""
    rounds = _Rounds()
    for _ in range(80):
        rounds.lap += 1
        assert rounds.ask(*LOOK) is C
        assert rounds.ask(*rounds.new()) is C

    mixed = _Rounds()
    for _ in range(80):
        assert mixed(LOOK, mixed.new(0), mixed.new(1)) is C
        mixed.lap += 1  # the loop skill comes round before the next line does
        assert mixed.ask(*mixed.new(2)) is C
        assert mixed.ask(*mixed.new(3)) is C


# ── the hint is no rung of the ladder ────────────────────────────────────────


def test_a_call_that_fails_right_after_the_hint_is_a_first_failure() -> None:
    """The hint says that one question is known. It says nothing of a call that fails beside it or
    next, and the read-only step would take away the tool that speaks to the person who waits."""
    rounds = _Rounds()
    for _ in range(9):
        rounds(LOOK, rounds.new())
    rounds.begin()
    assert rounds.ask("serve.sh", "serve.sh: no such file", failed=True) is N
    assert rounds.tracker.streak == 0  # one sign of trouble is no stuck step, hint or no hint
    assert rounds.ask("server.sh", "server.sh: no such file", said="", failed=True) is C
    assert rounds.tracker.streak == 1


def test_a_stronger_step_of_the_ladder_goes_first() -> None:
    """A call that has failed four times draws the read-only step, also when a hint is due."""
    rounds = _Rounds()
    for _ in range(9):
        rounds(LOOK, rounds.new())
    fail = [rounds.ask("serve.sh", "no such file", said="", failed=True) for _ in range(3)]
    assert fail == [C, C, N]
    rounds.begin()
    assert rounds.ask("serve.sh", "no such file", said="", failed=True) is StuckAction.NARROW
    assert SIG_LINE_ROUNDS in rounds.tracker.last_signals  # CONTROL: the hint was due as well


def test_a_completion_that_was_never_run_does_not_say_it_again() -> None:
    """The bound on plan calls answers a completion unexecuted (ADR-0364): no round, no hint."""
    rounds = _Rounds()
    for _ in range(9):
        rounds(LOOK, rounds.new())
    assert rounds(rounds.new()) is N
    assert rounds.ask("plan", "Not executed", data={"plan_only_bound": True}) is C


# ── what is said ─────────────────────────────────────────────────────────────


def test_the_words_and_the_note_say_what_was_counted() -> None:
    rounds = _Rounds()
    for _ in range(9):
        rounds(LOOK, rounds.new())
    assert rounds(LOOK) is N and rounds.tracker.last_was_line_rounds
    said = rounds.tracker.nudge_message()
    assert "For 8 rounds in a row now, each begun by a line from outside" in said
    assert "(the last time with Bash)" in said and "After 64 such rounds in a row" in said
    assert "go on answering each of them" in said  # it may be a visit
    assert "stuck" not in said and "failed" not in said  # and nothing failed
    assert rounds.tracker.evidence() == {
        "signals": SIG_LINE_ROUNDS,
        "line_rounds": 8,
        "asked_again": "Bash",
    }


# ── the loop, on both of its paths ───────────────────────────────────────────


def _shell(n: int, command: str) -> LLMResult:
    call = ToolCall(id=f"shell-{n}", name="Bash", arguments={"command": command})
    return LLMResult(text="", tool_calls=[call], usage=Usage(total_tokens=1))


def _look(n: int) -> LLMResult:
    """One question: the same call each time, with nothing in it that changes."""
    call = ToolCall(id=f"look-{n}", name="probe", arguments={})
    return LLMResult(text="", tool_calls=[call], usage=Usage(total_tokens=1))


def _open(
    script: list[LLMResult], root: Path, outside: Tool, said: str = "the run is over"
) -> tuple[AgentLoop, _Scripted]:
    """The loop of the lap tests with its inboxes open, and long enough for seventy rounds."""
    provider = _Scripted([*script, _say(said)])
    loop = _served(provider, root, _Hook([]), outside=outside)
    loop.max_iterations = 300
    return loop, provider


def _rows(loop: AgentLoop) -> list[int]:
    """The row's length at every step it drew, and nothing else may have drawn one."""
    notes = [e for e in loop._trace.events if e.data.get("kind") == "stuck"]
    assert all(note.data["signals"] == SIG_LINE_ROUNDS for note in notes), notes
    assert not any("investigative steps" in note.detail for note in notes)
    return [int(note.data["line_rounds"]) for note in notes]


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
        for n in range(70)
        for step in (
            _shell(n, f"echo look around {_word(n)}> {inbox}"),
            _call("work", n),
            _look(n),
        )
    ]
    loop, provider = _open(script, tmp_path, _Probe())
    assert await _run(loop, "look around", streamed=streamed) == "stuck"
    assert _rows(loop) == [8, 16, 32, 64]
    assert (loop._outside_laps, provider.calls) == (66, 66 * 3 - 1)
    hints = [m.text for m in loop.session.messages if "rounds in a row now" in m.text]
    assert len(hints) == 3, "the hints never reached the conversation"
    assert not any("investigative steps" in hint for hint in hints)
    assert loop.session.task_network.tasks == []  # and none was put in the plan


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_pacing")
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_an_event_that_answers_the_models_own_act_is_no_way_out(
    tmp_path: Path, streamed: bool
) -> None:
    """The world answers every act with an urgent event, new each time."""
    script = [step for n in range(70) for step in (_look(n), _call("work", n))]
    loop, _ = _open(script, tmp_path, _WhileItRuns(_Work(), _urgent_event, tmp_path))
    assert await _run(loop, "look around", streamed=streamed) == "stuck"
    assert _rows(loop) == [8, 16, 32, 64]
    assert loop._outside_laps == 65


class _Voice(Tool):
    spec = ToolSpec(
        name="voice",
        description="says something aloud: other words each time, the same receipt",
        required_permission=PermissionTier.READ_ONLY,
        concurrency=ConcurrencyClass.READ_ONLY_SAFE,
    )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(SAID)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_pacing")
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
@pytest.mark.parametrize("stage", [_message, _suggestion, _urgent_event])
@pytest.mark.parametrize("one_list", [False, True], ids=["words alone", "one list for all"])
async def test_a_long_visit_of_many_people_goes_on(
    tmp_path: Path, streamed: bool, stage: Callable[[Path, int], None], one_list: bool
) -> None:
    """Forty people, one after the other, in one turn. Each is looked at and answered in words of
    their own, and nothing is said to the turn. In a shop the one price list is read again for each
    of them. That is a row: the turn is told so three times, and nobody is left standing."""
    script = [
        step
        for n in range(40)
        for step in (
            _call("work", n),
            *([_look(n)] if one_list else []),
            _call("voice", n, words=_word(n)),
        )
    ]
    loop, provider = _open(script, tmp_path, _WhileItRuns(_Voice(), stage, tmp_path))
    assert await _run(loop, "receive the visitors", streamed=streamed) == "completed"
    assert (loop._outside_laps, provider.calls) == (40, len(script) + 1)
    assert _rows(loop) == ([8, 16, 32] if one_list else [])


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_pacing")
@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streaming"])
async def test_a_reading_of_the_world_begins_no_round_of_the_bound(
    tmp_path: Path, streamed: bool
) -> None:
    """A reading comes by the clock and starts no lap (ADR-0484), so it is no line here either: the
    ordinary count catches the same circle long before a row of these rounds could."""

    def reading(root: Path, n: int) -> None:
        text = _envelope({"nearby": [f"thing {n}"]})
        observation_path(root).write_text(text, encoding="utf-8")

    script = [step for n in range(40) for step in (_look(n), _call("work", n))]
    loop, provider = _open(script, tmp_path, _WhileItRuns(_Work(), reading, tmp_path))
    assert await _run(loop, "look around", streamed=streamed) == "stuck"
    assert loop._outside_laps == 0 and provider.calls < 20
