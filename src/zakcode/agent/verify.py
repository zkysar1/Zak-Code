"""The project-verifier gate (R1): gate completion on the workspace's own health check.

The :class:`~zakcode.agent.recipe.RecipeCursor` verifies that a freshly *written script* runs.
This gate is its complement at the project scale: when an operator/mind/skill configures a
**verify command** (e.g. ``uv run poe check``, ``pytest -q``, ``npm test``) and a turn actually
**changed code**, the turn may not end ``completed`` until that command has run successfully. It
operationalizes the research finding that *external, sound verification beats model self-critique*
— tests/linters/type-checkers are exactly the sound verifiers a coding agent affords, and a model
left to self-attest "done" abandons or skips that check a large fraction of the time.

Pure, per-turn state mirroring :class:`RecipeCursor` / :class:`~zakcode.agent.stuck.StuckTracker`:
the loop builds one gate per turn, feeds it each iteration's ``(calls, results)`` via
:meth:`observe`, and consults :meth:`needs_verification` at the turn's completion point. It holds
**no provider/transport knowledge** and never runs anything itself — the loop performs the run (so
permission gating and the right shell are reused) and reports the outcome back here.

Deliberately **domain-agnostic**: the engine never guesses the command. It is the configured
``verify_command`` or, where ``verify_auto`` is on, what the workspace itself declares
(:func:`derive_verify_command`). With no ``command`` the gate is wholly inert, so an ordinary turn
(and the entire existing recipe-gate behavior) is unchanged.

What proves the check (ADR-0458): the whole command ran, by itself, to its end, and no code changed
after it. Anything else leaves the gate open, and the harness then runs the check once more.
"""

from __future__ import annotations

import itertools
import os
import re
import shlex
from pathlib import Path
from typing import NamedTuple

from zakcode.agent.recipe import _CENSUS_ENTRY_CAP, _CENSUS_SKIP_DIRS
from zakcode.messages import ToolResultBlock
from zakcode.providers.base import ToolCall

#: Tools whose successful result means code changed this turn (arms the gate).
#: Both spellings: a session resumed from before ADR-0190 carries ``write_file`` blocks.
_WRITE_TOOLS = {"Write", "Edit", "write_file", "edit_file"}
#: Tools that can execute the verify command.
_RUN_TOOLS = {"Bash", "powershell", "bash"}
#: What a shell command must change to count as changed code. Data, logs and prose are left out:
#: programs and hooks write those all the time. An edit tool's file counts whatever it is.
_CODE_FILE = re.compile(
    r".+\.(?:bash|bat|c|cc|cfg|cjs|cpp|cs|css|cxx|dart|exs?|fs|go|gradle|h|hpp|hs|ini|java|jl|jsx?"
    r"|kts?|lua|mm?|mjs|php|pl|proto|ps1|py[ix]?|r|rb|rs|scala|scss|sh|sql|svelte|swift|toml|tsx?"
    r"|vb|vue|zig)"
    r"|cmakelists\.txt|dockerfile|makefile|package\.json",
    re.IGNORECASE,
)
#: Makefile targets a project uses to declare its own checks, in the order they should run.
_CHECK_TARGETS = ("lint", "check", "test")
_MAKE_RULE_RE = re.compile(r"^([A-Za-z_][\w.-]*)\s*:(?!=)")
_MAKE_SYNTAX = ("$(", "${", "$$")


def _makefile_recipes(text: str) -> dict[str, list[str]]:
    """Target name -> its recipe lines (the tab-indented lines after ``name:``); first rule wins."""
    recipes: dict[str, list[str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        if raw.startswith("\t"):
            if current is not None:
                line = raw.strip().lstrip("@-").strip()
                if line:
                    recipes[current].append(line)
            continue
        current = None
        match = _MAKE_RULE_RE.match(raw)
        if match and not match.group(1).startswith(".") and match.group(1) not in recipes:
            current = match.group(1)
            recipes[current] = []
    return recipes


def derive_verify_command(root: str | os.PathLike[str]) -> str | None:
    """The project's own check command, read from what it declares (review lever L4).

    A ``Makefile`` with ``lint`` / ``check`` / ``test`` targets yields those targets' recipes, in
    that order, joined with ``&&``; a target whose recipe is several lines or uses make syntax
    (``$(``, ``$$``) runs as ``make <target>`` instead, so the derivation never re-implements
    make. Without a Makefile, a ``pyproject.toml`` that configures ruff yields
    ``python -m ruff check .``. ``None`` when the project declares nothing, and the gate stays
    inert exactly as before. R1's "the engine never guesses the command" holds: this reads a
    declaration, it does not invent one. Measured need: on the bench's 10-rule-in-pyproject the
    35B never ran the project's lint in any of 24 runs and, under the workspace survey, shipped a
    docstring the lint rejects in 2 of 3 (arm J, 2026-09-13).
    """
    base = Path(root)
    try:
        makefile = (base / "Makefile").read_text(encoding="utf-8")
    except OSError:
        makefile = None
    if makefile is not None:
        recipes = _makefile_recipes(makefile)
        parts: list[str] = []
        for target in _CHECK_TARGETS:
            lines = recipes.get(target)
            if not lines:
                continue
            if len(lines) == 1 and not any(tok in lines[0] for tok in _MAKE_SYNTAX):
                parts.append(lines[0])
            else:
                parts.append(f"make {target}")
        if parts:
            return " && ".join(parts)
    try:
        pyproject = (base / "pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return None
    if re.search(r"^\[tool\.ruff(\.|\])", pyproject, re.MULTILINE):
        return "python -m ruff check ."
    return None


def _commands_match(ran: str, verify: str) -> bool:
    """Whether the shell command ``ran`` is (or wraps) the configured ``verify`` command.

    Token-prefix match after a tolerant split, so ``uv run poe check`` matches when the model
    runs exactly that, and a wrapped form (``cd repo && uv run poe check``) still counts because
    the verify tokens appear as a contiguous run. Conservative: never matches a command that does
    not actually contain the verify token sequence.
    """
    try:
        ran_tokens = shlex.split(ran)
        verify_tokens = shlex.split(verify)
    except ValueError:
        ran_tokens, verify_tokens = ran.split(), verify.split()
    if not verify_tokens or len(verify_tokens) > len(ran_tokens):
        return False
    n = len(verify_tokens)
    return any(ran_tokens[i : i + n] == verify_tokens for i in range(len(ran_tokens) - n + 1))


#: A shell command's words, redirects (a here-document is an operator) and operators. A line end is
#: an operator too, unless the line is continued. ``$((1 << 4))`` is part of a word.
_SHELL_TOKEN = re.compile(
    r"""(?P<skip>[ \t\r]+|\\\n|(?<![^\s;&|()])\#[^\n]*)
    |(?P<op>\d*<<(?!<)-?|\|\||\|&?|&&|&(?!>)|;+|[()\n])
    |(?P<redirect>\d*(?:<<<|>>|>\||[<>]&?)|&>>?)
    |(?P<word>(?:\$\(\((?:[^()]|\([^()]*\))*\)\)|[^\s;&|()<>'"\\]|\\.|'[^']*'|"(?:[^"\\]|\\.)*")+)""",
    re.VERBOSE | re.DOTALL,
)
#: What may stand before the check in its own command and still run it as it is.
_LEAD = re.compile(
    r"(?:\w+=\S*\s"
    r"|(?:env|time|nohup|nice|command|exec|sudo|npx|bunx|bundle\sexec|timeout\s\d\S*)\s"
    r"|(?:uv|poetry|pdm|hatch|pipenv|rye)\srun\s"
    r"(?:--(?:extra|group|with|python)[\s=]\S+\s|--(?:all-extras|frozen|locked|no-sync|quiet)\s)*"
    r"|(?:\S*/)?(?:py|python[\d.]*)(?:\.exe)?\s-m\s)*"
)
#: pytest's options that change what it says or when it stops, not what it checks. Of another
#: program's options that is not known: ``tsc -v`` checks nothing.
_PYTEST_OPTION = re.compile(
    r"-v+|-q+|-r\w+|-[xsl]|--(?:verbose|quiet|no-header|(?:tb|color|maxfail|durations)=\w+)"
)
#: Words that open or close an `if`, a loop or a group, and what else may stand before a command.
_OPENS = frozenset({"if", "for", "while", "until", "case", "select", "{"})
_CLOSES = frozenset({"fi", "done", "esac", "}"})
_BETWEEN = frozenset({"then", "elif", "else", "do", "!", "time"})
#: Behind these a new statement begins.
_NEW = (";", "\n", "&", "(")
#: Ways to change folder that :func:`_folder_behind` does not follow.
_OTHER_CD = re.compile(r"pushd|popd|chdir|sl|(?:set|push|pop)-location|eval", re.IGNORECASE)
#: What can end the shell before it gets to the check, with an exit status that says all is well.
_OTHER_END = re.compile(r"(?<![\w.-])(?:exec|exit(?!\s+[1-9]))(?![\w-])")


class _Token(NamedTuple):
    kind: str  # "word", "redirect" or "op"
    text: str  # a word without its quotes


_GOES_ON = (_Token("op", "&&"), _Token("op", "||"), _Token("op", "|"), _Token("op", "|&"))


def _shell_tokens(command: str) -> list[_Token]:
    """The words and operators of ``command``, without what its here-documents hold: the text of a
    program that it writes is no command. Empty if it does not parse."""
    tokens: list[_Token] = []
    texts: list[tuple[str, str]] = []  # the here-documents that begin on the next line
    at = 0
    while at < len(command):
        match = _SHELL_TOKEN.match(command, at)
        if match is None:
            return []  # an unfinished quote
        kind, text, at = match.lastgroup or "", match[0], match.end()
        if kind == "word":
            text = "".join(shlex.split(text))
            if tokens and tokens[-1].kind == "op" and "<<" in tokens[-1].text:
                texts.append(("\t*" if tokens[-1].text.endswith("-") else "", text))
        elif text == "\n":
            for tabs, end in texts:
                last = re.compile(f"^{tabs}{re.escape(end)}$\n?", re.MULTILINE).search(command, at)
                at = last.end() if last else len(command)
            texts = []
            if tokens and tokens[-1] in _GOES_ON:
                continue  # the list goes on in the next line
        if kind != "skip":
            tokens.append(_Token(kind, text))
    return tokens


def _always_runs(before: list[_Token]) -> bool:
    """Whether the command behind ``before`` runs as it is, and is not left out in some cases."""
    lead = list(itertools.takewhile(lambda token: token.kind == "word", reversed(before)))
    before = before[: len(before) - len(lead)]
    if not _LEAD.fullmatch("".join(re.sub(r"\s", "_", t.text) + " " for t in reversed(lead))):
        return False  # `echo pytest`, `pip install pytest`, `if pytest`
    if before and before[-1].text == ")":
        return False  # `case x in *) pytest`, `echo $(date) pytest`
    if _OTHER_END.search(" ".join(token.text for token in before)):
        return False  # `exit 0; pytest`
    depth = 0  # of the subshells passed on the way back
    listed = True  # whether what is passed is in one and-or list with the command
    for i in range(len(before) - 1, -1, -1):
        kind, text = before[i]
        if kind != "op":
            continue
        if text == ")":
            depth += 1
        elif text == "(" and depth:
            depth -= 1
        elif text == "(":
            if i and before[i - 1].kind != "op":
                return False  # `echo $(pytest)`, `diff <(pytest)`
            listed = True
        elif text == "||" and listed and not depth:
            return False  # `cd app || pytest`: only if something else failed
        elif text.strip(";&\n") == "" and text != "&&" and not depth:
            listed = False
    return True


def _keeps_the_status(after: list[_Token], *, pytest: bool) -> bool:
    """Whether exit status 0 still says that the command before ``after`` passed."""
    while after and after[-1].text.strip(";\n") == "" and after[-1].kind == "op":
        after = after[:-1]
    needed = False  # behind an `&&`, which needs the command to have passed
    tokens = iter(after)
    for kind, text in tokens:
        if kind == "redirect":
            next(tokens, None)  # where to
        elif kind == "word":
            if not needed and not (pytest and _PYTEST_OPTION.fullmatch(text)):
                return False  # `pytest tests/one.py`, `pytest --help`
        elif text in ("&&", ")"):
            needed = text == "&&"
        elif not (needed and text in ("|", "|&")):
            return False
    return True


def _cd(folder: str, to: list[str]) -> str | None:
    """Where ``cd`` leads from ``folder``. ``None`` if only the shell knows."""
    if to in (["$PWD"], ["${PWD}"]):
        return folder
    if len(to) != 1 or to[0].startswith(("-", "~")) or re.search(r"[$`*?\[{]", to[0]):
        return None
    return os.path.normpath(os.path.join(folder, to[0]))


def _is_back_in(root: str | os.PathLike[str], before: list[_Token]) -> bool:
    """Whether the shell, which starts in ``root``, is there for sure once it gets behind
    ``before``.

    ``cd ..`` goes by the name of the folder that the shell knows, not by where a link leads. It
    takes the one in ``PWD`` if that is right, else the real one. Here both have to lead back.
    """
    real, known = os.path.realpath(root), os.environ.get("PWD", "")
    names = {real, known} if os.path.realpath(known) == real else {real}
    ends = [_folder_behind(before, name) for name in names]
    return all(end is not None and os.path.realpath(end) == real for end in ends)


def _folder_behind(before: list[_Token], start: str) -> str | None:
    """Where the shell, which starts in ``start``, is once it gets behind ``before``, if that is
    sure."""
    here: str | None = start
    began = here  # where it was as the statement began
    outer: list[tuple[str | None, str | None]] = []  # both, at each `(` that is open
    blocks = 0  # the ifs, loops and groups that are open
    front, words = ";", list[str]()  # a command, and the operator before it
    #: Behind this one, each command had to work for the shell to get here.
    last = max((i for i, t in enumerate(before) if t.kind == "op" and t.text != "&&"), default=-1)
    for i, (kind, text) in enumerate(before):
        if kind != "op":
            if kind == "word" and (not i or before[i - 1].kind != "redirect"):
                words.append(text)
            continue
        plain = True
        while words and words[0] in _OPENS | _CLOSES | _BETWEEN:
            blocks += (words[0] in _OPENS) - (words[0] in _CLOSES)
            plain = False
            words = words[1:]
        there = here
        if words[:1] == ["cd"] and here is not None:
            there = _cd(here, words[1:])
        elif "cd" in words or any(map(_OTHER_CD.fullmatch, words)):
            there = None
        if there is not None and there != here:
            surely = i > last or (front != "&&" and not blocks and os.path.isdir(there))
            if not (plain and surely and front in ("&&", *_NEW) and text not in ("|", "|&")):
                there = None  # it may not have run, or not have worked
        here, front, words = there, text, []
        if text == "(":
            outer.append((here, began))
        elif text == ")" and outer:
            here, began = outer.pop()
        elif text == "&":
            here = began  # the whole statement ran beside the shell
        if text in _NEW:
            began = here
    return here


def _behind_the_check(
    ran: str, verify: str, root: str | os.PathLike[str] | None = None
) -> list[_Token] | None:
    """What the shell command ``ran`` goes on to do once ``verify`` has passed, often nothing.

    ``None`` if its exit status 0 does not say that ``verify`` passed. Three things can come between
    them. The status can be another command's: a pipe reports its last stage (ADR-0139), and so do
    ``;``, a new line and ``||``, while ``&`` reports nothing. The check can be another one:
    narrower (``pytest tests/one.py`` for ``pytest``), only named (``echo pytest``, ``pip install
    pytest``) or, given the workspace ``root``, run in another folder. Or it may not have run at all
    (``cd x || pytest``).

    Unlike a test suite (see :func:`~zakcode.agent.recipe._piped_suite_output_is_green`) a
    configured verify command has NO standard summary line -- it may be a lint, a type check, a
    composite task runner -- so there is no text to fall back on, and what cannot be told counts as
    NOT passed. That costs one more run of the check, by the harness.
    """
    if ran.strip().removeprefix("& ") == verify.strip():
        return []  # what the operator configured, or its run by the harness
    tokens, check = _shell_tokens(ran), _shell_tokens(verify.strip())
    n, pytest = len(check), ("word", "pytest") in check
    for i in range(len(tokens) - n + 1 if n else 0):
        if (
            tokens[i : i + n] == check
            and _always_runs(tokens[:i])
            and _keeps_the_status(tokens[i + n :], pytest=pytest)
            and (root is None or _is_back_in(root, tokens[:i]))
        ):
            return list(itertools.dropwhile(lambda t: t.text != "&&", tokens[i + n :]))
    return None


def _exit_status_is_the_commands(ran: str, verify: str) -> bool:
    """Whether the shell exit status the harness saw belongs to the VERIFY command (ADR-0139)."""
    return _behind_the_check(ran, verify) is not None


#: Every code file of a workspace: its path, its size and when it changed.
_Code = frozenset[tuple[str, int, int]]


def code_snapshot(root: str | os.PathLike[str] | None) -> _Code | None:
    """Every code file under ``root`` with its size and change time, or ``None`` if that cannot be
    told: no root, or a tree past the size that the test-file census reads too.

    Two snapshots that differ mean that code changed in between, whoever changed it.
    """
    if root is None:
        return None
    found = set()
    visited = 0
    for folder, subfolders, names in os.walk(root):
        subfolders[:] = [
            d for d in subfolders if not d.startswith(".") and d not in _CENSUS_SKIP_DIRS
        ]
        visited += len(subfolders) + len(names)
        if visited > _CENSUS_ENTRY_CAP:
            return None
        for path in (os.path.join(folder, name) for name in names if _CODE_FILE.fullmatch(name)):
            try:
                stat = os.stat(path)
            except OSError:
                continue  # it went away meanwhile
            found.add((path, stat.st_size, stat.st_mtime_ns))
    return frozenset(found)


class VerificationGate:
    """Per-turn 'the project's checks must pass before finishing' gate (see module docstring)."""

    def __init__(
        self,
        *,
        command: str | None,
        attempt_cap: int = 2,
        root: str | os.PathLike[str] | None = None,
    ) -> None:
        self.command = command.strip() if command and command.strip() else None
        self.attempt_cap = max(0, attempt_cap)
        self.root = root  # the workspace, where the check runs
        self.code_changed = False  # code changed this turn
        self.passed = False  # the verify command has passed, and no code changed since
        #: The background task in which the check was started, until its end has been seen.
        self.running: str | None = None
        #: The code as that task began, if it does something else once the check has passed.
        self._code_then: _Code | None = None
        self.attempts = 0  # attempts spent (harness runs + nudges) since the check last passed
        self.harness_runs = 0  # how many harness-issued verification runs were issued
        self.cut_short = False  # a message ended the wait that the last attempt was (ADR-0433)
        self.last_output = ""  # output of the most recent FAILED verify run (for the nudge)
        #: The code right before and right after each watched call that is not observed yet.
        self._read: dict[str, tuple[_Code, _Code | None]] = {}

    @property
    def enabled(self) -> bool:
        """True only when a verify command is configured; otherwise the gate is wholly inert."""
        return self.command is not None

    def read_code(self) -> _Code | None:
        """The code as it is, for :meth:`note_changes`. ``None`` if it cannot be read or nobody
        asks."""
        return code_snapshot(self.root) if self.enabled else None

    def note_changes(self, call: ToolCall, before: _Code | None) -> _Code | None:
        """``call`` has run. Note the code as it was right ``before`` and as it is now, and return
        the latter (``None`` if it was not read).

        Two readings around each call leave out what somebody else saves while the model thinks:
        that is not the turn's own work (ADR-0458). A tree that is too large to read only now has
        changed.
        """
        if before is None:
            return None
        now = self.read_code()
        self._read[call.id] = before, now
        return now

    def observe(self, calls: list[ToolCall], results: list[ToolResultBlock]) -> None:
        """Update state from one iteration's tool calls (model-issued or harness-issued)."""
        if not self.enabled:
            return
        by_id = {r.tool_use_id: r for r in results}
        for call in calls:
            result = by_id.get(call.id)
            if result is None:
                continue
            data = result.data if isinstance(result.data, dict) else {}
            before, after = self._read.get(call.id, (None, None))
            command = call.arguments.get("command")
            if call.name in _WRITE_TOOLS:
                if not result.is_error:
                    self._note_change()
            elif call.name in _RUN_TOOLS and isinstance(command, str):
                self._note_run(command, result, data, before, after)
            elif self.running is not None and data.get("task_id") == self.running:
                self._note_wait(result, data, after)
            elif before != after:
                self._note_change()
        self._read.clear()

    def _note_change(self) -> None:
        """Code changed: no run of the check so far has seen it."""
        self.code_changed = True
        self.passed = False
        self.running = None

    def _note_run(
        self,
        ran: str,
        result: ToolResultBlock,
        data: dict,
        before: _Code | None,
        after: _Code | None,
    ) -> None:
        """A shell command ran. ``before`` and ``after`` are the code around it."""
        verify = self.command or ""
        rest = _behind_the_check(ran, verify, self.root)
        passed = rest is not None and not result.is_error
        if before != after and (rest or not passed):
            self._note_change()  # maybe only after the check, if that ran at all
        elif passed and data.get("background"):
            # Started there, or moved there at the shell tool's time limit: it has not ended.
            self.running = data.get("task_id")
            self._code_then = before if rest else None
        elif passed:
            self._note_pass()
        elif rest is not None:
            self.passed = False  # the newest run decides
        if not passed and _commands_match(ran, verify):
            # A run whose own verdict is hidden (ADR-0139) keeps its output too, so the nudge can
            # show the model its own failure.
            self.last_output = result.output or ""

    def _note_wait(self, result: ToolResultBlock, data: dict, now: _Code | None) -> None:
        """How the check in the background stands. It is judged once it has ended or is gone."""
        if data.get("status") == "running":
            return
        if data.get("exit_code") != 0:
            self.passed = False
            self.running = None
            self.last_output = result.output or ""
        elif self._code_then not in (None, now):
            self._note_change()  # maybe only after the check
        else:
            self._note_pass()

    def _note_pass(self) -> None:
        self.passed = True
        self.running = None
        self.last_output = ""
        self.attempts = 0  # the cap bounds failures in a row, not the edits of a long turn

    def needs_verification(self) -> bool:
        """True when the turn should not finish yet: code changed but checks haven't passed."""
        return self.enabled and self.code_changed and not self.passed

    def can_attempt(self) -> bool:
        """Whether another verification attempt is allowed before giving up."""
        return self.attempts < self.attempt_cap

    def consume_attempt(self) -> None:
        """Count one verification attempt (a harness-issued run or a nudge) toward the cap."""
        self.attempts += 1

    def note_message_taken(self) -> None:
        """A message has reached the model. A wait that it cut short was no attempt."""
        if self.cut_short:
            self.cut_short = False
            self.attempts -= 1

    def nudge(self) -> str:
        """The one-step corrective instruction to inject when the model must verify itself."""
        message = (
            f"You changed code but have not verified the project still passes its checks. "
            f"Run `{self.command}` and make sure it succeeds before finishing; if it fails, fix "
            "the cause and run it again."
        )
        if self.last_output:
            tail = self.last_output.strip()[-500:]
            message += f"\nThe last run failed with:\n{tail}"
        return message


__all__ = ["VerificationGate", "derive_verify_command"]
