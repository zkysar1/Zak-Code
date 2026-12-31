"""Multi-signal stuck detection + an escalating recovery ladder (Bet 2).

A weak local model frequently gets *stuck* in ways the byte-identical doom-loop guard
(``loop.py``) misses: it retries the same broken call with slightly tweaked arguments, or
every tool call this iteration errors, or it churns without ever producing a successful
result. The doom guard only catches the *exact same batch* three times in a row.

:class:`StuckTracker` generalizes "no progress" into a **vote across several independent
signals** and, when enough of them fire for enough iterations in a row, drives an
**escalating recovery ladder** instead of immediately giving up:

* **nudge** — inject a corrective hint and let the model try a different approach;
* **narrow** — restrict the next iteration to read-only tools so the model is forced to
  *investigate* (re-read the file, the error, the directory) before mutating again;
* **step back** — one last, once-per-turn reassessment prompt: every attempt failing
  usually means they share a wrong *assumption* (a path that does not exist here, a tool
  that is not installed, an interface that differs), so the model is told to restate the
  goal and verify that assumption from the ground up with read-only probes before acting
  again. Firing it resets the streak, because a model that takes the advice starts with a
  failing discovery probe or two (verified in the field: the first post-prompt probe
  failed, the second found the real path) — without the reset those honest probes would
  trip the stop threshold mid-recovery;
* **stop** — end the turn cleanly with ``stop_reason="stuck"`` rather than burning the
  whole iteration budget flailing.

The ladder fires only on *sustained* trouble (a streak of ≥2-signal iterations, or one strong
signal: the same outcome seen again and again, the same check polled, or completions that
only plan, print or look a rule up), so a capable model that hits a single transient error
never triggers it — and the doom guard still owns the pure exact-repeat case (it fires
*before* execution, so exact repeats end as ``doom_loop``). This is always-on and self-pacing
— not a feature flag.

Pure per-turn state, mirroring :class:`~zakcode.agent.recipe.RecipeCursor`: the loop creates
one tracker per turn, feeds it each tool-call iteration's ``(calls, results, assistant_text)``
via :meth:`observe`, then consults :meth:`next_action` to decide the ladder step. No
provider/transport knowledge.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Collection, Sequence
from enum import Enum
from hashlib import blake2b

from zakcode.messages import ToolResultBlock
from zakcode.providers.base import ToolCall
from zakcode.tools.base import RECEIPT_OF_CHANGE, RULE_POINTER, WAITED_ON_RUNNING

# ── canonical tool-call identity (shared with the loop's doom guard) ─────────────


def call_signature(call: ToolCall) -> tuple[str, str]:
    """A stable, hashable identity for a tool call (name + canonical arguments).

    Arguments are serialized with sorted keys so two logically-identical calls compare
    equal regardless of dict ordering. Falls back to ``repr`` for the (vanishingly rare)
    non-JSON-serializable argument value.
    """
    try:
        args = json.dumps(call.arguments, sort_keys=True, default=str)
    except (TypeError, ValueError):
        args = repr(sorted(call.arguments.items()))
    return (call.name, args)


def batch_signature(calls: list[ToolCall]) -> tuple[tuple[str, str], ...]:
    """Signature for a whole batch of tool calls requested in one iteration."""
    return tuple(call_signature(c) for c in calls)


def lookup_rules(
    signature: Sequence[tuple[str, str]] | None, *, refresh: bool = False
) -> frozenset[str] | None:
    """The rules a batch asks ``read_rule`` for, when every call in it is a plain lookup (ADR-0391).

    Read from a :func:`batch_signature`, so the doom guard needs no state beyond the signature it
    already keeps. A plain lookup names a rule and does not set ``refresh``, which is an ask on
    purpose. ``refresh=True`` reads such an ask as a lookup too, for the lookup-only bound, which
    counts only asks answered by a pointer (ADR-0426). ``None`` for any other batch, an empty one,
    or an argument that does not parse.
    """
    if not signature:
        return None
    names: set[str] = set()
    for name, args in signature:
        if name != "read_rule":
            return None
        try:
            parsed = json.loads(args)
        except ValueError:
            return None
        rule = parsed.get("name") if isinstance(parsed, dict) else None
        if not isinstance(rule, str) or not rule.strip():
            return None
        if parsed.get("refresh") is True and not refresh:
            return None
        names.add(rule.strip())
    return frozenset(names)


def is_lookup_repeat(
    signature: Sequence[tuple[str, str]] | None, previous: Sequence[tuple[str, str]] | None
) -> bool:
    """True when a batch of plain ``read_rule`` lookups asks only for rules the batch just before
    it asked for, in any order, all of them or some (ADR-0391). The exact-repeat guard compares
    whole batches byte for byte, so a pair sent back in the other order, or one rule of the pair
    alone, read to it as a new batch and the loop went on past it.
    """
    now = lookup_rules(signature)
    before = lookup_rules(previous)
    return now is not None and before is not None and now <= before


# ── signals + ladder ────────────────────────────────────────────────────────────

#: The model asked for the byte-identical batch it asked for last iteration.
SIG_REPEATED_BATCH = "repeated-batch"
#: Every tool result this iteration was an error.
SIG_ALL_ERRORS = "all-errors"
#: Some call has now failed ``repeated_failure_at`` times this turn (not necessarily in a
#: row) — the model keeps retrying the same broken thing with other calls interleaved.
SIG_REPEATED_FAILURE = "repeated-failure"
#: A non-empty batch produced no successful result AND the model emitted no reasoning text:
#: it is neither acting successfully nor thinking out loud.
SIG_NO_PROGRESS = "no-progress"
#: The same tool produced the SAME output it already produced ``outcome_repeat_at`` times this
#: turn with no file edit in between (ADR-0038). Every other signal keys on an ERROR; a model
#: that re-measures the same thing with slightly different commands, each exiting 0, fires
#: none of them — field incident 2026-08-27: 135 iterations, 103 minutes, the same 5-line
#: probe output observed ~15 times, every command wrapped in ``|| echo`` so nothing ever
#: errored. Re-observing a known result is not progress; this signal is STRONG (it counts as
#: stuck on its own) and it drives the ladder by the repeat count, not by a consecutive streak,
#: because the re-measurements were interleaved with other probes.
#:
#: It counts OBSERVATIONS of the world. A tool whose result is the harness's own delivery or
#: acknowledgement -- a skill's body, its "[already loaded]" pointer, a wake-up's "armed" line --
#: is identical by construction and measures nothing, so the loop names those tools in
#: ``uncounted_outcome_tools`` and they never feed this signal (amended 2026-09-18). Measured on
#: a served workspace loop (gpt-5.6-luna): the stop hook orders ``Skill('<loop-skill>')``,
#: the loader answers with the same pointer every time, and the 3rd, 4th and 5th pointer of
#: one turn drew
#: nudge, narrow and step-back although distinct, successful work ran between them; the
#: graceful-stop body, asked for again after work, drew the whole ladder and a STOP in the
#: middle of the stop itself. Every OTHER signal still sees those calls.
#:
#: It counts them PER LAP of a loop the session is running, and a RECEIPT is not one of them
#: (ADR-0209). A served perpetual loop is ONE turn that lasts the whole run: a turn-end hook
#: refuses every stop and sends the model round its loop skill again. Counting over that whole
#: turn, a healthy loop's housekeeping (the same state probe, the same listing, once a lap)
#: climbed the ladder by itself, and because the Nth sighting lands on rung N, late in a run
#: ONE sighting of a familiar output was a STOP. Measured on gpt-5.6-luna, four served runs of
#: 35 minutes (bench/results/served-luna-preregistration.log, the ladder re-read): 47 rungs,
#: 8 of them stops; all 33 on a tool that looks at the world had a lap boundary between their
#: repeats, and the other 14 were on the plan tool's own receipt. So:
#:
#: * the counts start over when the loop goes round (``lap``, which the loop counts: a line from
#:   outside that wants an answer (ADR-0484), or the
#:   session's loop skill delivered again, by the harness at a refused stop or as the BODY
#:   answering the model's own Skill call; before a hook has named that skill, any skill the
#:   model asks for again after work, a bounded number of times (ADR-0503)). THE BOUND: only if the
#:   lap that just ended showed at least one outcome never seen before in this turn. A lap that
#:   showed nothing new was no
#:   lap of work, so a model that stops after every probe and is sent round again still climbs;
#: * a result whose tool flags it ``RECEIPT_OF_CHANGE`` (the plan tool's "Plan updated") is the
#:   harness's acknowledgement of a write that changed something, not a look at the world. It
#:   reads the same whenever the done count and the current step do, although the plan moved.
#:   It is the same observation as an earlier one only while NO work call has succeeded in
#:   between (``work``, ADR-0196's count): a model journalling into its plan between real
#:   steps is working, and one that rewrites its plan again and again with nothing in between
#:   is the churn this signal is the only net for, and still climbs. A receipt is never the
#:   "something new" of the bound above: it would be new after every work call.
SIG_REPEATED_OUTCOME = "repeated-outcome"

#: The bound on consecutive plan-only completions (ADR-0364), the net ADR-0192 left undone. A
#: completion whose every call is a plan tool, and that neither closed a step nor drew the
#: harness's advance (ADR-0168 lever N), cannot move the plan: a step moves on a status the model
#: sends, an outcome it records, or the work done while it is current, and such a completion
#: supplies none of them. The receipt rails could not see this run when each call CHANGED the
#: plan: the unchanged rail answers only a resend, lever N needs evidence, and the doom guard
#: needs a byte-identical batch. Measured on a served fleet (ten agents, one 35B-class local
#: model, 2026-11-05, 4 h, 2,175 calls): 12.8% of all calls sat in runs of three or more such
#: completions, at least 14% of agent time. The completion that would be the ``plan_only_at``-th
#: in a row is refused unexecuted and told the step to do; any other call ends the run, as does a
#: plan call that moved the plan. A refused completion is no failure of the plan tool and no look
#: at the world, so the error and outcome counts never see it (a ladder that called the refusals
#: "update_plan has failed 3 times" seeded "Investigate: why update_plan keeps failing", which is
#: false and more plan work); it fires ``SIG_PLAN_ONLY`` alone, which drives the ladder one rung
#: per refusal after the first (the first is itself the intervention), so a model that keeps
#: planning is still taken to a stop.
PLAN_ONLY_AT = 3
#: A completion the plan-only bound refused unexecuted (ADR-0364). STRONG, like a repeated outcome.
SIG_PLAN_ONLY = "plan-only"

#: The same bound on completions that only PRINT (ADR-0373). A shell call whose whole command is
#: one ``echo`` of literal words reads nothing and changes nothing, and each string can differ,
#: which the doom guard's byte-identical test cannot see and the outcome signal skips as too
#: short. Measured on a served fleet (ten sessions, one 35B-class local model, 2026-11-07, 24 h,
#: 7,723 completions): one session ran 149 such completions in a row, one every 3 s, until an
#: operator interrupted it, and no other run passed 2. Runs that MIX a print with plan calls
#: occur in ordinary work, so a run here is prints alone, counted apart: ADR-0364's count is
#: untouched and a print ends a plan-only run as any other call does. The completion that would
#: be the ``plan_only_at``-th in a row is refused unexecuted and climbs the ladder as a plan-only
#: refusal does, on ``SIG_PRINT_ONLY``, so what the rails say is true of what was counted.
SIG_PRINT_ONLY = "print-only"
#: A whole shell command that only prints literal words: ``echo``, then words with no expansion,
#: substitution, escape, glob, pipe, redirect, separator or comment in them. The words are
#: joined by spaces and tabs only: a newline ends the ``echo``, and whatever follows it runs.
_PRINT_ONLY_RE = re.compile(
    r"""\s*echo(?:[ \t]+(?:"[^"`$\\]*"|'[^']*'|[^\s"'`$\\|;&<>()#*?\[\]~{}]+))+\s*"""
)


def is_print_only(calls: Sequence[ToolCall], shell_tools: Collection[str]) -> bool:
    """Whether ``calls`` is non-empty and each is a shell call whose whole command is one ``echo``
    of literal words (:data:`_PRINT_ONLY_RE`). Such a call reads nothing and changes nothing."""
    return bool(calls) and all(
        c.name in shell_tools
        and isinstance(command := c.arguments.get("command"), str)
        and _PRINT_ONLY_RE.fullmatch(command) is not None
        for c in calls
    )


#: The same bound on completions that only ask ``read_rule`` for rules the model already holds
#: (ADR-0399): plain lookups (:func:`lookup_rules`), every one answered by a pointer
#: (``RULE_POINTER``), the text being in the conversation or pinned in the system prompt. Each
#: can name another rule, which the doom guard's repeat test (ADR-0391) cannot see, and the
#: outcome signal skips a harness delivery. What was measured is recorded in ADR-0399. A first
#: read, or a ``refresh=true`` ask the text goes out for, is not counted and never refused; a
#: refresh answered by a pointer, the copy an earlier one sent still held (ADR-0413), is counted as
#: a plain lookup is (ADR-0426). The loop refuses only when every rule asked for would get a
#: pointer. The completion that would be the ``plan_only_at``-th
#: in a row is refused unexecuted and climbs the ladder as a plan-only refusal does, on
#: ``SIG_LOOKUP_ONLY``.
SIG_LOOKUP_ONLY = "lookup-only"

#: A run of completions that put the same question to the shell and are told the same answer
#: (ADR-0407). A model that waits for something by checking it runs one command again and again,
#: and a number in it (a counter, a time, the name of the file its output goes to) makes every
#: call a new string, so the doom guard's byte-identical test never sees the repeat. The answer
#: is empty or short, which the outcome signal skips, or it carries a small number, which that
#: signal does not mask, so the repeats never read as one result. Each call is a model call that
#: learns nothing. A completion extends the run when every call in it is a shell call and its
#: commands (:func:`poll_command`) and answers (:func:`poll_answer`) equal the last
#: completion's; any other call, or a different command or answer, ends it. A command that
#: printed nothing proves nothing about what it asked, so it must match but for where its output
#: went: ``py step1.py`` then ``py step2.py`` are two jobs, ``q.sh > out1`` then ``q.sh > out2`` one
#: check. A literal write (``echo '' > a``, then ``echo '' > b``) reads nothing, so it checks
#: nothing: the file it writes is the work, and two files are two commands. A completion the
#: NARROW step turned away is neither part of the run nor its end.
#: ``POLL_AT`` in a row fire ``SIG_POLL``, STRONG like a repeated outcome: the run climbs the
#: ladder by its length, the ``POLL_AT``-th completion landing on the nudge.
POLL_AT = 6
SIG_POLL = "poll"

#: The bound that no line from outside lifts (ADR-0493). Such a line starts the outcome counts
#: over when the round before it showed something new (ADR-0484), and one look that always
#: changes, at a clock for example, is enough for that. So while lines keep coming a turn could ask
#: the same thing without end, and they can keep coming from the turn itself: a shell command can
#: write the file they arrive in, and an event can be the world's answer to what the model did.
#: Nothing here can tell where a line came from, so the rounds are counted: a round that a line
#: began, in which the model asked again what an earlier round of the turn had asked and got the
#: same answer, and which showed at most ``LINE_ROUND_NEW_MAX`` results new to the turn. Any other
#: round that a line began ends the row. The same QUESTION, numbers and all, not only the same
#: answer: the short receipts of serving one person after another read alike. A row says its length
#: at each of ``LINE_ROUNDS_AT``, and from ``LINE_ROUNDS_STOP`` on each round of it is a stop. The
#: rungs between are left out: the read-only step refuses the tool that speaks, and the step back
#: says that attempts have failed. A visit in which one list is read for everybody reads as a row
#: too, so the stop stands beyond any visit that was measured: the turn with the most lines got 39,
#: and the longest row was 4 (ADR-0493).
LINE_ROUNDS_AT = (8, 16, 32)
LINE_ROUNDS_STOP = 64
LINE_ROUND_NEW_MAX = 3
#: A row of such rounds reached one of these lengths. It is no vote and raises no streak: a call
#: that fails right after the hint has nothing to do with it.
SIG_LINE_ROUNDS = "line-rounds"

#: Outputs shorter than this (normalized) never count as a repeated outcome: ``ok`` / ``done``
#: style acknowledgements repeat legitimately.
_OUTCOME_MIN_CHARS = 24
#: Only the head of a long output is hashed — enough to identify it, bounded cost.
_OUTCOME_HEAD_CHARS = 4000
#: Volatile fragments masked before comparing: timestamps, pids, ports, hashes, durations.
_VOLATILE_RE = re.compile(
    r"\d{4,}|\d{1,2}:\d{2}(?::\d{2})?|0x[0-9a-f]{6,}|\b[0-9a-f]{12,}\b|\d+\.\d+s\b",
    re.IGNORECASE,
)


def outcome_signature(
    name: str, output: str, epoch: int = 0, *, work: int | None = None
) -> str | None:
    """A stable identity for a tool OUTCOME, or ``None`` when it is too short to mean anything.

    ``epoch`` is the loop's count of successful FILE-EDIT calls so far this turn: the same
    output after an edit is a fresh measurement of a changed world (edit → test → edit → test
    is progress, not a loop) and must not compare equal to the one before the edit.

    ``work`` is given for a RECEIPT only (ADR-0209): the loop's count of successful work calls.
    Two identical receipts compare equal only while that count has not moved between them.
    """
    normalized = _VOLATILE_RE.sub("#", " ".join((output or "").split()))
    if len(normalized) < _OUTCOME_MIN_CHARS:
        return None
    signature = f"{name}\x00{epoch}\x00{normalized[:_OUTCOME_HEAD_CHARS]}"
    return signature if work is None else f"{signature}\x00{work}"


#: The word after an output redirect (`>`, `>>`, `2>`, the `>` of `&>`): where the output goes is
#: not what was asked. `2>&1` names no file, so the `&` after the arrow is left alone. The digit of
#: `2>` stays outside the match: a `\d*` in front of the arrow is not needed, and a search that
#: retried it from every digit of a long run took quadratic time.
_REDIRECT_TARGET_RE = re.compile(r"(>>?)\s*(?!&)\S+")
#: What makes a command read or run something: a pipe, a separator (``;``, ``&`` or a line
#: break), an input redirect, a parenthesis, an expansion, a glob.
_READS_OR_RUNS = r"|;&<()`$*?\[\n"
#: A whole command that writes literal words into a file (``echo '' > pkg/__init__.py``). It reads
#: nothing, so it is no check and the file it writes is the work, not where an answer went. One
#: character of ``_READS_OR_RUNS`` anywhere in it, quoted or not, keeps it out. The first arrow ends
#: the words, so the pattern has one way to match and takes linear time. It is tried on the command
#: as written, less the space and line breaks around it (a trailing line break is no second
#: statement): with its line breaks turned into spaces, ``echo x >> log`` and the check on the next
#: line would read as one write, and the output file of the check would be kept, not masked.
_LITERAL_WRITE_RE = re.compile(rf"(?:echo|printf)\b[^{_READS_OR_RUNS}>]*>[^{_READS_OR_RUNS}]*")
_NUMBER_RE = re.compile(r"\d+")


def poll_command(command: str, *, numbers: bool = True) -> str:
    """A shell command with the targets of its output redirects masked and, unless ``numbers``
    is false, its numbers too (ADR-0407), so a check run again with a new counter, a new time or
    a new output file reads as the one it is. Whitespace is collapsed; ``2>&1`` redirects to no
    file and stays, and so does the target of a literal write (``_LITERAL_WRITE_RE``)."""
    spaced = " ".join(command.split())
    if _LITERAL_WRITE_RE.fullmatch(command.strip()) is None:
        spaced = _REDIRECT_TARGET_RE.sub(r"\1 F", spaced)
    return _NUMBER_RE.sub("#", spaced) if numbers else spaced


def poll_answer(output: str) -> str:
    """A shell result with its numbers masked and only its head kept (ADR-0407)."""
    return _NUMBER_RE.sub("#", " ".join(output.split()))[:_OUTCOME_HEAD_CHARS]


#: What a command that printed nothing answers, numbers masked: the shell tools end every result
#: with their exit-code line, and a result with no text at all is the same silence.
_SILENT_ANSWERS = frozenset({"", "[exit code: #]"})


def question_of(call: ToolCall, shell_tools: Collection[str]) -> str:
    """What a call asks (ADR-0493). A shell call is its command alone, without the place its output
    goes to: what a model writes beside a command to say what it is for is new words each time. Its
    numbers stay, because another number is another order, page or place."""
    command = call.arguments.get("command")
    if call.name in shell_tools and isinstance(command, str):
        return poll_command(command, numbers=False)
    return call_signature(call)[1]


class StuckAction(Enum):
    """The recovery step the loop should take after an :meth:`StuckTracker.observe`."""

    CONTINUE = "continue"  # not stuck (or not yet) — proceed normally
    NUDGE = "nudge"  # inject a corrective hint, keep going
    NARROW = "narrow"  # restrict the next iteration to read-only tools, keep going
    STEP_BACK = "step_back"  # once per turn: reassess assumptions from scratch, streak resets
    STOP = "stop"  # give up gracefully (stop_reason="stuck")


class StuckTracker:
    """Per-turn 'is the model making progress?' detector + recovery ladder.

    Each tool-call iteration is scored by how many independent stuck-signals fire
    (:meth:`observe`); ``vote_threshold`` or more makes the iteration "stuck", and a run of
    consecutive stuck iterations escalates the ladder at ``nudge_at`` → ``narrow_at`` →
    ``step_back_at`` → ``stop_at`` (:meth:`next_action`). Streaks reset the moment the model
    makes progress, so transient trouble never escalates.

    The STEP_BACK rung is once per turn and *consumes the streak*: choosing it resets the
    counter (and the per-call failure counts) so the reassessment gets the same runway a
    fresh approach would. If the model climbs all the way back, the second arrival at
    ``step_back_at`` is a STOP. ``stop_at`` (> ``step_back_at``) catches a streak that passes
    ``step_back_at``: a strong signal (a repeated outcome, a poll, a refused plan-, print- or
    lookup-only completion) sets the streak from its own count, which the reset does not clear.
    """

    def __init__(
        self,
        *,
        vote_threshold: int = 2,
        nudge_at: int = 3,
        narrow_at: int = 4,
        step_back_at: int = 5,
        stop_at: int = 6,
        repeated_failure_at: int = 2,
        outcome_repeat_at: int = 3,
        uncounted_outcome_tools: frozenset[str] = frozenset(),
        plan_tools: frozenset[str] = frozenset(),
        plan_only_at: int = PLAN_ONLY_AT,
        shell_tools: frozenset[str] = frozenset(),
        poll_at: int = POLL_AT,
        line_rounds_at: tuple[int, ...] = LINE_ROUNDS_AT,
        line_rounds_stop: int = LINE_ROUNDS_STOP,
    ) -> None:
        self.vote_threshold = vote_threshold
        self.nudge_at = nudge_at
        self.narrow_at = narrow_at
        self.step_back_at = step_back_at
        self.stop_at = stop_at
        self.repeated_failure_at = repeated_failure_at
        self.outcome_repeat_at = outcome_repeat_at
        self.uncounted_outcome_tools = uncounted_outcome_tools
        #: The loop's plan tools (ADR-0364). Empty, the plan-only bound never counts anything.
        self.plan_tools = plan_tools
        self.plan_only_at = plan_only_at
        #: The loop's shell tools (ADR-0373). Empty, the print-only bound never counts anything.
        self.shell_tools = shell_tools
        #: The completions in a row that put the same question to a shell tool and got the same
        #: answer before ``SIG_POLL`` fires (ADR-0407). Without shell tools it counts nothing.
        self.poll_at = poll_at
        #: Rounds in a row that a line began and that asked again what was known (ADR-0493): a row
        #: of each of the first lengths draws a nudge, one of the second or longer a stop.
        self.line_rounds_at = line_rounds_at
        self.line_rounds_stop = line_rounds_stop
        self._plan_only_run = 0  # consecutive plan-only completions that did not move the plan
        self._print_only_run = 0  # consecutive completions that only printed literal words
        self._lookup_only_run = 0  # consecutive rule lookups answered by pointers alone
        #: The last completion's shell commands and answers, masked, and how many completions in a
        #: row have equalled them (ADR-0407).
        self._poll_key: tuple[tuple[str, ...], tuple[tuple[bool, str], ...]] | None = None
        self._poll_run = 0
        self._plan_finished: int | None = None  # the done count the last plan receipt reported
        self._streak = 0  # consecutive stuck (>= vote_threshold signals) iterations
        self._prev_sig: tuple[tuple[str, str], ...] | None = None
        self._error_counts: Counter[tuple[str, str]] = Counter()  # per-call failures this turn
        #: Identical outcomes since the counts last started over: at the turn's start, or at a
        #: lap boundary that followed a lap with something new in it (ADR-0038, ADR-0209).
        self._outcome_counts: Counter[str] = Counter()
        #: A digest of every OBSERVATION counted this turn. Never cleared: "new" means new to
        #: the turn, not to the lap, or a loop that alternates two probes would always be new.
        self._seen_outcomes: set[bytes] = set()
        self._lap = 0  # the loop's lap count as of the last observe (ADR-0209)
        self._lap_saw_new = False  # the lap under way has shown an outcome new to this turn
        #: What earlier rounds of the turn asked and were told, and what the round under way did,
        #: as digests of question and answer together (ADR-0493). A round here runs from one line
        #: from outside to the next, whatever laps of a loop skill lie in it.
        self._told: set[bytes] = set()
        self._round_told: set[bytes] = set()
        self._round_new = 0  # results new to the turn in the round under way
        self._round_again = ""  # the tool that was asked again in it, "" for none
        self._line = 0  # the loop's count of lines from outside as of the last observe
        self._line_row = 0  # rounds in a row that asked again and showed almost nothing new
        self._line_tool = ""  # the tool asked again in the last of them
        self._line_step = StuckAction.CONTINUE  # what the row asks for since the last observe
        self._last_outcome_repeats = 0  # the worst repeat count seen on the most recent observe
        self._last_outcome_tool = ""  # the tool that worst count belongs to
        self._last_outcome_receipt = False  # ...and whether it was a receipt of change
        self._last_signals: list[str] = []  # signals fired on the most recent observe
        self._actions: list[str] = []  # ladder actions taken this turn (observability)
        self._step_back_used = False  # the reassessment rung is once per turn

    # ── inspection ───────────────────────────────────────────────────────────
    @property
    def streak(self) -> int:
        """How many stuck iterations have occurred in a row (0 when progressing)."""
        return self._streak

    @property
    def last_signals(self) -> list[str]:
        """The signal names that fired on the most recent :meth:`observe`."""
        return list(self._last_signals)

    @property
    def last_outcome_was_receipt(self) -> bool:
        """Whether the repeated outcome of the most recent :meth:`observe` was a tool's
        RECEIPT for a change, come back again with no work in between (plan churn), and not
        a look at the world (ADR-0209). ONE predicate: the rail, the trace note and the step
        the loop seeds at rung 1 all read it, so what is said in one cannot differ from another."""
        return SIG_REPEATED_OUTCOME in self._last_signals and self._last_outcome_receipt

    @property
    def last_was_plan_only(self) -> bool:
        """Whether the most recent :meth:`observe` was a completion the plan-only bound refused
        (ADR-0364). Like a receipt, it has no result to interpret: the remedy is the work."""
        return SIG_PLAN_ONLY in self._last_signals

    @property
    def last_was_print_only(self) -> bool:
        """Whether the most recent :meth:`observe` was a completion the print-only bound refused
        (ADR-0373). There is no result to interpret here either: the remedy is the work."""
        return SIG_PRINT_ONLY in self._last_signals

    @property
    def last_was_lookup_only(self) -> bool:
        """Whether the most recent :meth:`observe` was a completion the lookup-only bound refused
        (ADR-0399). The rules asked for are already held: the remedy is the work."""
        return SIG_LOOKUP_ONLY in self._last_signals

    @property
    def last_was_poll(self) -> bool:
        """Whether the most recent :meth:`observe` was the ``poll_at``-th completion of a run
        that put the same question to the shell and got the same answer, or a later one, a check
        that failed each time included (ADR-0407). The remedy is to stop asking."""
        return SIG_POLL in self._last_signals

    @property
    def last_was_line_rounds(self) -> bool:
        """Whether the most recent :meth:`observe` found a row of rounds, each begun by a line from
        outside, in which the model asked again what it had been told, long enough for a rung
        (ADR-0493). Nothing failed and there is nothing to look into: the remedy is to leave the
        question out."""
        return SIG_LINE_ROUNDS in self._last_signals

    @property
    def poll_run(self) -> int:
        """How many completions in a row, the last included, put the same question to the shell
        and got the same answer (ADR-0407); 0 after any call that is not a shell call."""
        return self._poll_run

    @property
    def last_had_failures(self) -> bool:
        """Whether failing calls were part of what the most recent :meth:`observe` counted: a
        batch that only failed, or a call that failed again (ADR-0404). The failure counts
        span the turn, so they say why THIS rung was reached only when this is true."""
        return SIG_ALL_ERRORS in self._last_signals or SIG_REPEATED_FAILURE in self._last_signals

    @property
    def lookup_only_run(self) -> int:
        """How many completions in a row only asked ``read_rule`` for rules already held, each
        answered by a pointer (ADR-0399); 0 after any other call or answer."""
        return self._lookup_only_run

    @property
    def print_only_run(self) -> int:
        """How many completions in a row only printed literal words (ADR-0373); 0 after any
        other call."""
        return self._print_only_run

    @property
    def plan_only_run(self) -> int:
        """How many completions in a row called only the plan tools without moving the plan
        (ADR-0364); 0 after any other call."""
        return self._plan_only_run

    def refuses_plan_only(self, calls: Sequence[ToolCall]) -> bool:
        """Whether ``calls``, not yet executed, are the completion the plan-only bound refuses:
        plan tools only, after ``plan_only_at - 1`` such completions in a row (ADR-0364)."""
        return self._is_plan_only(calls) and self._plan_only_run >= self.plan_only_at - 1

    def refuses_print_only(self, calls: Sequence[ToolCall]) -> bool:
        """Whether ``calls``, not yet executed, are the completion the print-only bound refuses:
        prints alone, after ``plan_only_at - 1`` such completions in a row (ADR-0373)."""
        return self._is_print_only(calls) and self._print_only_run >= self.plan_only_at - 1

    def lookup_only_due(self, calls: Sequence[ToolCall]) -> bool:
        """Whether ``calls``, not yet executed, are ``read_rule`` lookups, ``refresh=true`` asks
        among them (ADR-0426), after ``plan_only_at - 1`` completions in a row of lookups answered
        by pointers alone (ADR-0399). The bound refuses them only when every rule they ask for would
        get a pointer too, which the loop checks: the tracker does not hold the conversation."""
        return (
            lookup_rules(batch_signature(list(calls)), refresh=True) is not None
            and self._lookup_only_run >= self.plan_only_at - 1
        )

    @property
    def actions(self) -> list[str]:
        """The ladder actions taken this turn, in order (e.g. ``["nudge", "narrow"]``)."""
        return list(self._actions)

    @property
    def took_action(self) -> bool:
        """Whether any recovery step (nudge/narrow/step back/stop) has fired this turn."""
        return bool(self._actions)

    def evidence(self) -> dict[str, object]:
        """What the ladder acted on, for the trace note: the signals that fired on the most
        recent :meth:`observe` and, when a repeated outcome is among them, the tool and how
        many times its result has now come back. Names and counts only, never the output.
        ``receipt`` is present, and ``True``, only when what came back was the tool's receipt
        for a change with no work in between (plan churn) and not a look at the world
        (ADR-0209), so a reader of the trace can tell the two apart.

        A served run's trace said ``no progress`` eight times in one turn and nothing could say
        which signal or which tool (2026-09-18); the outputs had been compacted away.
        """
        data: dict[str, object] = {"signals": ",".join(self._last_signals)}
        if self.last_was_plan_only:
            data["plan_only"] = self._plan_only_run
        if self.last_was_print_only:
            data["print_only"] = self._print_only_run
        if self.last_was_lookup_only:
            data["lookup_only"] = self._lookup_only_run
        if self.last_was_poll:
            data["poll"] = self._poll_run
        if self.last_was_line_rounds:
            data["line_rounds"] = self._line_row
            data["asked_again"] = self._line_tool
        if SIG_REPEATED_OUTCOME in self._last_signals:
            data["tool"] = self._last_outcome_tool
            data["repeats"] = self._last_outcome_repeats
            if self.last_outcome_was_receipt:
                data["receipt"] = True
        return data

    def error_signatures(self) -> list[tuple[str, str]]:
        """Call signatures ``(name, canonical-args)`` that failed at least ``repeated_failure_at``
        times this turn, most-failed first.

        The symptom set a recovered-failure lesson (research R1) is built from — exposed as a
        clean accessor so the writer never reaches into the private failure Counter.
        """
        return sorted(
            (sig for sig, n in self._error_counts.items() if n >= self.repeated_failure_at),
            key=lambda sig: self._error_counts[sig],
            reverse=True,
        )

    def failing_tools(self) -> list[tuple[str, int]]:
        """Tool names that failed at least ``repeated_failure_at`` times this turn, with the
        count, most-failed first — regardless of arguments.

        :meth:`error_signatures` sees the model that retries the SAME call; this sees the one
        that varies the arguments and fails every time (the wrong-premise shape: the path,
        command, or interface is what is wrong, not the argument). The decompose-on-stuck
        steps (ADR-0057) name the tool either way.
        """
        by_name: Counter[str] = Counter()
        for (name, _args), count in self._error_counts.items():
            by_name[name] += count
        return sorted(
            ((name, n) for name, n in by_name.items() if n >= self.repeated_failure_at),
            key=lambda item: item[1],
            reverse=True,
        )

    # ── core ─────────────────────────────────────────────────────────────────
    def observe(
        self,
        calls: list[ToolCall],
        results: list[ToolResultBlock],
        *,
        assistant_text: str = "",
        epoch: int = 0,
        lap: int = 0,
        work: int = 0,
        line: int = 0,
    ) -> None:
        """Score one tool-call iteration, updating the stuck streak.

        Call once per iteration that requested tool calls, after the batch has executed.
        Iterations with no tool calls (a text/empty completion) are not stuck by definition
        and should not be passed here. Four readings of the loop's own counters, each taken
        AFTER the batch ran (see ``SIG_REPEATED_OUTCOME``): ``epoch`` is the turn's successful
        file-edit count, ``lap`` how many rounds the loop has counted (its loop skill delivered
        again, or something from outside that wants an answer), ``work`` the successful work
        calls so far, ``line`` how many of the rounds in ``lap`` something from outside began (see
        ``SIG_LINE_ROUNDS``). Of the last three only a CHANGE
        between two calls means anything, so the loop never resets them. A caller that passes
        none of them gets the plain whole-turn count.
        """
        sig = batch_signature(calls)
        by_id = {r.tool_use_id: r for r in results}
        self._line_step = StuckAction.CONTINUE
        if calls and all(
            (r := by_id.get(c.id)) is not None and (r.data or {}).get("plan_only_bound")
            for c in calls
        ):
            # ADR-0364: the bound answered this completion unexecuted. Its own signal alone, one
            # rung per refusal after the first, and nothing else counted (see SIG_PLAN_ONLY).
            # ADR-0373 refuses prints the same way, on their own count and signal, and ADR-0399
            # rule lookups, refresh asks among them (ADR-0426).
            if lookup_rules(sig, refresh=True) is not None:
                self._lookup_only_run += 1
                run, signal = self._lookup_only_run, SIG_LOOKUP_ONLY
            elif self._is_print_only(calls):
                self._print_only_run += 1
                run, signal = self._print_only_run, SIG_PRINT_ONLY
            else:
                self._plan_only_run += 1
                run, signal = self._plan_only_run, SIG_PLAN_ONLY
            refusals = run - (self.plan_only_at - 1)
            self._last_signals = [signal]
            self._streak = max(self._streak, self.nudge_at + refusals - 2)
            self._prev_sig = sig
            self._poll_key, self._poll_run = None, 0
            return

        errored_now: list[tuple[str, str]] = []
        for call in calls:
            result = by_id.get(call.id)
            if result is not None and result.is_error:
                cs = call_signature(call)
                self._error_counts[cs] += 1
                errored_now.append(cs)

        signals: list[str] = []
        if sig and self._prev_sig is not None and sig == self._prev_sig:
            signals.append(SIG_REPEATED_BATCH)
        if results and all(r.is_error for r in results):
            signals.append(SIG_ALL_ERRORS)
        if any(self._error_counts[cs] >= self.repeated_failure_at for cs in errored_now):
            signals.append(SIG_REPEATED_FAILURE)
        produced_success = any((r := by_id.get(c.id)) is not None and not r.is_error for c in calls)
        if calls and not produced_success and not assistant_text.strip():
            signals.append(SIG_NO_PROGRESS)

        # A lap boundary (ADR-0209): the loop went round since the last observe, so the counts
        # start over. THE BOUND: only when the lap that just ended showed something new. This
        # batch already belongs to the new lap, so the boundary is settled before it is counted.
        if lap != self._lap:
            self._lap = lap
            if self._lap_saw_new:
                self._outcome_counts.clear()
            self._lap_saw_new = False
        # A line from outside is such a boundary too, and has a bound of its own (ADR-0493): the
        # round it ended is judged whole, before this batch, the next round's first, is counted.
        if line != self._line:
            self._line = line
            self._line_step = self._end_line_round()

        # Repeated outcome (ADR-0038): count identical (tool, epoch, output) observations
        # since the counts last started over — NOT consecutively — and read the worst count
        # this batch.
        worst, worst_tool, worst_receipt = 0, "", False
        # ONE batch is one moment: the model asked for all of it before it saw any answer, so
        # identical results inside it are one observation, never a re-observation of a known
        # result. The epoch is read once, after the batch, so without this a batch of N
        # single-line edits to one file (N x "Made 1 replacement in <path>") counted N sightings
        # and jumped to rung N (ADR-0038, amended 2026-09-27).
        batch_outcomes: set[str] = set()
        for call in calls:
            result = by_id.get(call.id)
            if result is None:
                continue
            if call.name in self.uncounted_outcome_tools:
                continue  # the harness's own delivery: identical by construction, no measurement
            if not result.is_error and (result.data or {}).get(WAITED_ON_RUNNING):
                continue  # a whole wait on a task still running: nothing known yet (ADR-0410)
            # The tool's own flag, never a search of the text (ADR-0203). An ERROR is never a
            # receipt of change, whatever its data says: nothing changed.
            receipt = not result.is_error and bool((result.data or {}).get(RECEIPT_OF_CHANGE))
            osig = outcome_signature(
                call.name, result.output or "", epoch, work=work if receipt else None
            )
            if osig is None or osig in batch_outcomes:
                continue
            batch_outcomes.add(osig)
            if not receipt:
                # Only a look at the world can be the lap's "something new": a receipt is new
                # after every work call, and would let any spin with a plan in it off the bound.
                digest = blake2b(osig.encode("utf-8", "surrogatepass"), digest_size=8).digest()
                if digest not in self._seen_outcomes:
                    self._seen_outcomes.add(digest)
                    self._lap_saw_new = True
                    self._round_new += 1
                asked = f"{question_of(call, self.shell_tools)}\x00{osig}"
                told = blake2b(asked.encode("utf-8", "surrogatepass"), digest_size=8).digest()
                if told in self._told:
                    self._round_again = call.name
                self._round_told.add(told)
            self._outcome_counts[osig] += 1
            if self._outcome_counts[osig] > worst:
                worst, worst_tool, worst_receipt = self._outcome_counts[osig], call.name, receipt
        self._last_outcome_repeats = worst
        self._last_outcome_tool = worst_tool
        self._last_outcome_receipt = worst_receipt
        if worst >= self.outcome_repeat_at:
            signals.append(SIG_REPEATED_OUTCOME)
        polled = self._observe_poll(calls, by_id)
        if polled >= self.poll_at:
            signals.append(SIG_POLL)
        if len(signals) >= self.vote_threshold:
            self._streak += 1
        else:
            self._streak = 0
        if self._line_step is not StuckAction.CONTINUE:
            signals.append(SIG_LINE_ROUNDS)  # after the vote: the row has steps of its own
        self._last_signals = signals
        if worst >= self.outcome_repeat_at:
            # A strong signal: the Nth identical observation of a lap lands on rung N of the ladder
            # (3 → nudge, 4 → narrow, 5 → step back, 6 → stop with the defaults) regardless
            # of what the interleaved iterations did — the field loop alternated probes, so a
            # consecutive streak never formed while the same result came back fifteen times.
            self._streak = max(self._streak, self.nudge_at + (worst - self.outcome_repeat_at))
        if polled >= self.poll_at:
            # A strong signal too (ADR-0407): the run is the evidence, whatever the vote says.
            self._streak = max(self._streak, self.nudge_at + (polled - self.poll_at))
        self._prev_sig = sig
        self._observe_plan_only(calls, by_id)
        self._print_only_run = self._print_only_run + 1 if self._is_print_only(calls) else 0
        pointed = lookup_rules(sig, refresh=True) is not None and all(
            (r := by_id.get(c.id)) is not None
            and not r.is_error
            and bool((r.data or {}).get(RULE_POINTER))
            for c in calls
        )
        self._lookup_only_run = self._lookup_only_run + 1 if pointed else 0

    def _end_line_round(self) -> StuckAction:
        """Judge the round that a line from outside has just ended, begin the next, and return the
        step that the row of such rounds asks for (ADR-0493).

        The round before a turn's first line never counts: nothing was told before it. A stop that
        the turn-end hook refused leaves the row as it is, so the next round of it is a stop too."""
        again = self._round_again if self._round_new <= LINE_ROUND_NEW_MAX else ""
        self._line_row, self._line_tool = self._line_row + 1 if again else 0, again
        self._told |= self._round_told
        self._round_told.clear()
        self._round_new, self._round_again = 0, ""
        if self._line_row >= self.line_rounds_stop:
            return StuckAction.STOP
        return StuckAction.NUDGE if self._line_row in self.line_rounds_at else StuckAction.CONTINUE

    def _is_plan_only(self, calls: Sequence[ToolCall]) -> bool:
        return bool(calls and self.plan_tools) and all(c.name in self.plan_tools for c in calls)

    def _is_print_only(self, calls: Sequence[ToolCall]) -> bool:
        return is_print_only(calls, self.shell_tools)

    def _observe_poll(self, calls: Sequence[ToolCall], by_id: dict[str, ToolResultBlock]) -> int:
        """Extend or end the poll run (ADR-0407) and return its length, this completion included.

        A completion can be part of a run only when every call in it is a shell call with a
        command and a result. The run goes on while its masked commands and masked answers equal
        the last completion's, and starts again at 1 on any other shell completion. Whether a
        call failed is part of the answer: a check that began to fail has changed its answer.
        A command that printed nothing is compared with its numbers kept, as it asked nothing a
        second answer could confirm. A completion the NARROW step turned away did nothing: the
        run stands as it was, and the call that follows it goes on from there."""
        if calls and all(
            (r := by_id.get(c.id)) is not None and (r.data or {}).get("step_restricted")
            for c in calls
        ):
            return 0
        commands: list[str] = []
        answers: list[tuple[bool, str]] = []
        for call in calls:
            command = call.arguments.get("command")
            result = by_id.get(call.id)
            if call.name not in self.shell_tools or not isinstance(command, str) or result is None:
                self._poll_key, self._poll_run = None, 0
                return 0
            answer = poll_answer(result.output or "")
            commands.append(poll_command(command, numbers=answer not in _SILENT_ANSWERS))
            answers.append((result.is_error, answer))
        if not commands:
            self._poll_key, self._poll_run = None, 0
            return 0
        key = (tuple(commands), tuple(answers))
        self._poll_run = self._poll_run + 1 if key == self._poll_key else 1
        self._poll_key = key
        return self._poll_run

    def _observe_plan_only(
        self, calls: Sequence[ToolCall], by_id: dict[str, ToolResultBlock]
    ) -> None:
        """Extend or end the plan-only run (ADR-0364). The plan MOVED when a receipt says the
        harness advanced it (lever N) or reports more steps done than the last receipt did: a
        model closing steps on work it already did, or walked by the advance, is not churning."""
        moved = False
        offered = False
        for call in calls:
            result = by_id.get(call.id)
            if result is None or result.is_error or not isinstance(result.data, dict):
                continue
            if result.data.get("autoadvanced"):
                moved = True
            if result.data.get("advance_offered"):
                offered = True
            finished = result.data.get("finished")
            if isinstance(finished, int) and not isinstance(finished, bool):
                if self._plan_finished is not None and finished > self._plan_finished:
                    moved = True
                self._plan_finished = finished
        # The one ask ahead of an advance (ADR-0168 amended) neither lengthens nor ends the run:
        # counted, it would have the next resend refused and the advance never reached; ending
        # it, an edit between each pair of resends would never reach the bound.
        if offered and not moved and self._is_plan_only(calls):
            return
        self._plan_only_run = (
            self._plan_only_run + 1 if self._is_plan_only(calls) and not moved else 0
        )

    def next_action(self) -> StuckAction:
        """The ladder step implied by the current streak (call once per :meth:`observe`).

        Returns :attr:`StuckAction.NUDGE` / ``NARROW`` exactly once as the streak crosses
        each threshold; the first arrival at ``step_back_at`` is ``STEP_BACK`` (which
        resets the streak — the reassessment gets fresh runway), the second is ``STOP``;
        ``stop_at`` is a ``>=`` backstop. ``CONTINUE`` otherwise. Records the chosen step
        for :attr:`actions` / :attr:`took_action`.
        """
        if self._streak >= self.stop_at or self._line_step is StuckAction.STOP:
            action = StuckAction.STOP
        elif self._streak == self.step_back_at:
            action = StuckAction.STOP if self._step_back_used else StuckAction.STEP_BACK
        elif self._streak == self.narrow_at:
            action = StuckAction.NARROW
        elif self._streak == self.nudge_at or self._line_step is StuckAction.NUDGE:
            action = StuckAction.NUDGE
        else:
            action = StuckAction.CONTINUE
        if action is StuckAction.STEP_BACK:
            # Consume the one-shot rung and give the reassessment the same runway a fresh
            # approach would get. The field trace that motivated this rung recovered with a
            # FAILING first probe (List on the assumed path) before the second probe found
            # the real one — without the reset, that honest probe would trip the stop.
            self._step_back_used = True
            self._streak = 0
            self._prev_sig = None
            self._error_counts.clear()
        if action is not StuckAction.CONTINUE:
            self._actions.append(action.value)
        return action

    def reset(self) -> None:
        """Reset streak and signal state after a TURN_END veto continues the loop.

        Prevents immediate re-triggering of the stuck ladder when the loop
        re-enters with an injected continuation prompt. Deliberately does NOT restore the
        one-shot STEP_BACK charge — a turn gets one reassessment no matter how many veto
        continuations it earns, so the ladder stays bounded. Nor does it touch the outcome
        counts: whether THOSE start over is the lap boundary's call, made in :meth:`observe`
        (ADR-0209), and a refusal that names no loop skill is no lap.
        """
        self._streak = 0
        self._prev_sig = None
        self._error_counts.clear()
        self._plan_only_run = 0
        self._print_only_run = 0
        self._lookup_only_run = 0
        self._poll_key, self._poll_run = None, 0

    # ── recovery messages ────────────────────────────────────────────────────
    def plan_only_message(self, step: str | None) -> str:
        """The result every call of a refused plan-only completion gets (ADR-0364). ``step``
        names the plan's current step, or is None when the plan has none to name."""
        then = (
            f"The plan in force is unchanged, and its current step is {step}: do that step now "
            "with a tool call."
            if step
            else "The plan in force is unchanged: act on it now with a tool call, or answer if "
            "the work is done."
        )
        return (
            f"Not executed: this is response {self._plan_only_run + 1} in a row that calls only "
            "the plan tools, with no other tool call between them. A step moves on a status you "
            "send, an outcome you record, or the work done while it is current, and these calls "
            f"supply none of them. {then} The plan tools are accepted again once another tool has "
            "run."
        )

    def print_only_message(self, step: str | None) -> str:
        """The result every call of a refused print-only completion gets (ADR-0373). ``step``
        names the plan's current step, or is None when the plan has none to name."""
        then = (
            f"The plan's current step is {step}: do that step now with a tool call that does the "
            "work, or answer in text if the work is done."
            if step
            else "Do the next piece of actual work with a tool call, or answer in text if the "
            "work is done."
        )
        return (
            f"Not executed: this is response {self._print_only_run + 1} in a row that only prints "
            "a fixed string, with no other tool call between them. A print reads nothing and "
            f"changes nothing. {then} A print runs again once another tool has run."
        )

    def lookup_only_message(self, step: str | None) -> str:
        """The result every call of a refused lookup-only completion gets (ADR-0399). ``step``
        names the plan's current step, or is None when the plan has none to name."""
        then = (
            f"The plan's current step is {step}: apply the rules you have to it and do it now "
            "with a tool call that does the work, or answer in text if the work is done."
            if step
            else "Apply the rules you have and do the next piece of actual work with a tool call, "
            "or answer in text if the work is done."
        )
        return (
            f"Not executed: this is response {self._lookup_only_run + 1} in a row that only asks "
            "read_rule for rules already in your context, with no other tool call between them. "
            f"Asking again for a rule you hold returns nothing new. {then} read_rule answers again "
            "once another tool has run; refresh=true sends a rule's text again once, and while "
            "that copy is in your context another refresh sends nothing new."
        )

    def nudge_message(self) -> str:
        """The diagnosis injected on a :attr:`StuckAction.NUDGE` — WHY the model is stuck.

        The remedy no longer rides here as advice: the loop turns the same evidence into
        investigative plan steps (ADR-0057) and says what it added. This stays the symptom,
        in the model's own terms.
        """
        if self.last_was_line_rounds:
            return (
                f"For {self._line_row} rounds in a row now, each begun by a line from outside, you "
                "asked again for something an earlier round of this turn had already told you (the "
                f"last time with {self._line_tool}). The answer was the same, but for times and "
                "long numbers, and little else that you saw was new. Leave that call out until "
                "something can have changed its answer. If people write to you, go on answering "
                "each of them, from what you know. If the lines come from your own commands, stop "
                f"writing them and end your turn. After {self.line_rounds_stop} such rounds in a "
                "row the turn is ended."
            )
        if self.last_was_plan_only:
            # True of what was counted (ADR-0198): the calls were refused, not failed.
            return (
                f"You have now sent {self._plan_only_run} responses in a row that call only the "
                "plan tools, and the harness did not execute the last of them. Planning is not "
                "progress on the task: do the current step with a tool call."
            )
        if self.last_was_print_only:
            return (
                f"You have now sent {self._print_only_run} responses in a row that only print a "
                "fixed string, and the harness did not execute the last of them. Printing is not "
                "progress on the task: do the current step with a tool call, or answer in text "
                "if the work is done."
            )
        if self.last_was_lookup_only:
            return (
                f"You have now sent {self._lookup_only_run} responses in a row that only ask "
                "read_rule for rules already in your context, and the harness did not execute the "
                "last of them. Asking for a rule you hold is not progress on the task: apply the "
                "rules you have and do the current step with a tool call."
            )
        if self.last_was_poll:
            return (
                f"You have now run the same check {self._poll_run} times in a row, and it "
                "answered the same each time apart from its numbers. Each run is a model call "
                "that learns nothing new. If you are waiting for a background task you "
                "started, wait for it by calling TaskOutput with timeout=600000, not by checking: "
                "it returns when the task exits or the timeout passes. If you are waiting "
                "for something outside this session, do not wait by checking: arm a wake-up "
                "for when it can change (ScheduleWakeup) and end your turn. Otherwise act on "
                "what the check showed."
            )
        if SIG_REPEATED_OUTCOME in self._last_signals:
            if self.last_outcome_was_receipt:
                # Words that are TRUE of a receipt (ADR-0209, and ADR-0198's rule that a rail
                # says only what the harness knows). The model DID change something each
                # time, so "without changing anything" would be false, and a receipt is no
                # observation. What did not happen is any work in between.
                return (
                    f"You have now called {self._last_outcome_tool} "
                    f"{self._last_outcome_repeats} times with no other work succeeding in "
                    "between, and its receipt read the same each time. Recording a change "
                    "is not progress on the task: do the next piece of actual work."
                )
            return (
                f"You have now observed the SAME tool result {self._last_outcome_repeats} "
                "times without changing anything in between. Re-measuring a known "
                "result is not progress."
            )
        failing = self.failing_tools()
        if failing:
            name, count = failing[0]
            return (
                f"You appear to be stuck: {name} has failed {count} times this turn. "
                f"Calling {name} again with the same inputs is unlikely to succeed. Read the "
                f"error {name} returned — it may name a better tool — and switch to a tool "
                "whose description matches what you are working with, rather than repeating "
                "the same call."
            )
        return (
            "You appear to be stuck: the last few steps made no progress (a repeated or "
            "all-failing tool call)."
        )

    def narrow_message(self, refused: Sequence[str] = ()) -> str:
        """The corrective hint injected on a :attr:`StuckAction.NARROW`.

        ``refused`` names the tools the execution seam turns away on the next response. The
        schema and the system prompt still list them, unchanged (ADR-0268), so the rail says
        which ones are refused. Measured on a local model, naming the refused tools held 20
        first responses of 20 to read-only tools; naming the allowed ones held 19.
        """
        available = "only read-only tools are available"
        if refused:
            names = list(refused)
            listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
            available += f"; {listed} {'is' if len(names) == 1 else 'are'} refused"
        return (
            f"You are still stuck, so for your NEXT response {available} (the full toolset "
            "returns after that). Use them to investigate: read the file, the error, or the "
            "directory, and find the real cause before attempting another change."
        )

    def step_back_message(self) -> str:
        """The reassessment prompt injected on a :attr:`StuckAction.STEP_BACK`.

        Modeled on the operator intervention that recovered a real stuck-stopped turn in the
        field ("take a step back, and think about what the right path is, and try again"):
        it attacks the shared PREMISE of the failed attempts, not the method, and demands
        cheap read-only verification before any retry.
        """
        return (
            "Stop and take a step back — do not retry anything yet. Several different "
            "attempts have all failed, which usually means they share one wrong "
            "assumption: a path that "
            "does not exist here, a command or tool that is not available, an interface "
            "that differs from what you expect. Do this, in order:\n"
            "1. State in one sentence what you are trying to accomplish.\n"
            "2. Name the assumption every failed attempt depended on.\n"
            "3. Check that assumption with read-only probes: list a directory you KNOW "
            "exists (such as the workspace root) and walk down to the real path; run the "
            "command with --help to see its real interface; read the file you believe is "
            "there.\n"
            "4. Rebuild your approach from what the probes actually show, and only then "
            "act.\n"
            "Do not repeat any earlier failing call until a probe has confirmed the "
            "assumption it depends on."
        )
