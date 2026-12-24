"""What a task runner ran: ``make x``, ``npm run x``, ``just x``, ``poe x`` (ADR-0467).

The words of ``make x`` do not say what it runs. A file does, and the runner prints each command
before it runs it. So a command of the task that stands in the output has run. One that it runs
without a word, or whose line is not shown, has run too if nothing can have kept it from that. Else
it may have.
"""

from __future__ import annotations

import fnmatch
import json
import posixpath
import re
import tomllib
from collections.abc import Callable, Iterable, Iterator
from typing import Any, NamedTuple


class Ran(NamedTuple):
    """What a task runner ran, as far as its file and its output tell."""

    #: The folder that it ran in, seen from the one that it was started in.
    folder: str
    #: Its commands, each with whether it ran and the exit status of the runner speaks for it. Of
    #: the others nobody can tell.
    commands: list[tuple[str, bool]]
    #: Whether it was told to print no command. Then the runners that it starts print none either.
    quiet: bool = False


class _Runner(NamedTuple):
    #: What the file with its tasks may be called, and where they stand in it if that is a table.
    files: tuple[str, ...]
    table: str = ""
    #: What it prints in front of a command.
    prompt: str = ""
    #: The short options with which it runs nothing, and the one with which it prints no command.
    dry: str = "h"
    quiet: str = "s"
    #: What a version of it that prints its commands prints first. Newer ones print neither.
    header: str = ""
    #: Whether it says that a command failed, unless it is to print nothing.
    tells: bool = False
    #: Whether it runs a task each time that it is told to, and finds its file from a folder below:
    #: `make` leaves out what is up to date, and looks nowhere else.
    always: bool = True


_MAKE = _Runner(("GNUmakefile", "makefile", "Makefile"), dry="hnqtv", tells=True, always=False)
_NPM = _Runner(("package.json",), "scripts", r"(?:\[[^\]]*\] )?> ")
_BUN = _NPM._replace(prompt=r"(?:\[[^\]]*\] )?\$ ", tells=True)
_RUNNERS = {
    "make": _MAKE,
    "gmake": _MAKE,
    "mingw32-make": _MAKE,
    "just": _Runner(("justfile", ".justfile", "Justfile"), dry="hlns", quiet="q", tells=True),
    "npm": _NPM,
    "pnpm": _NPM._replace(tells=True),
    "yarn": _BUN._replace(header=r"^yarn .*v1\."),
    "bun": _BUN,
    "deno": _Runner(("deno.json",), "tasks", r"Task \S+ ", quiet="q"),
    "poe": _Runner(("pyproject.toml",), "tool.poe.tasks", "Poe => ", dry="dh", quiet="q"),
}
_DRY = frozenset(
    {
        *("--dry-run", "--evaluate", "--help", "--just-print", "--list", "--question", "--recon"),
        *("--show", "--summary", "--touch", "--version"),
    }
)
_QUIET = frozenset({"--quiet", "--silent"})
#: Options that say where the tasks are, with a value, and what runs those of other packages.
_FOLDERS = ("-C", "--cwd", "--dir", "--directory", "--prefix", "--working-directory")
_FILES = ("-f", "--file", "--justfile", "--makefile")
#: What of a table is run: not `help = "..."`.
_RUN = frozenset({"cmd", "command", "dependencies", "deps", "ref", "sequence", "shell", "switch"})
_ELSEWHERE = re.compile(r"-[Frw]|-ws|--(?:filter|recursive|workspaces?)|workspaces?")
#: What makes a runner go on behind a command that fails or run it in another folder, and what
#: makes it print no command.
_ITS_OWN_WAY = re.compile(
    r"^\.(?:IGNORE|ONESHELL)\b|\bignore_fail\b|^set working-directory\b|^\s*cwd\b", re.MULTILINE
)
_PRINTS_NONE = re.compile(
    r"^\.SILENT\b|^set quiet\b|^MAKEFLAGS\b.*(?:-s\b|--silent|--quiet)", re.MULTILINE
)
#: Where commands begin that may be left out, and where they end. What does that, or names another
#: folder, for the next task of a justfile.
_CONDITION = re.compile(r"\s*(?:if(?:n?def|n?eq)|(endif))\b")
_ATTRIBUTE = re.compile(r"\[(?:linux|macos|no-cd|unix|windows|working-directory)\b")
#: What a runner says of a task for which it ran nothing, and what may stand around that.
_IDLE = re.compile(
    r"is up to date|Nothing to be done|No rule to make target [^,]*$|not contain recipe"
)
_ASIDE = re.compile(r"\s*|.*: (?:Entering|Leaving) directory .*|Did you mean .*")
#: What it says if a command failed.
_FAILED = re.compile(
    r"make\S*: \*\*\* |\bELIFECYCLE\b|error Command failed|error: (?:script|[Rr]ecipe) "
)
#: A line that goes on in the next one.
_JOINT = re.compile(r"\\\r?\n[ \t]*")
#: ``name = value``, and ``name: what it needs ; command``.
_VALUE = re.compile(r"(?:export |override )?([.\w]+)\s*[:?+!]*=\s*(.*)")
_RULE = re.compile(r"@?([^\s#:][^:]*):(?!=):?([^;]*)(?:;(.*))?")
#: What stands for a value: ``$(X)``, ``${X}``, ``$@``, ``{{x}}``.
_FILLED_IN = re.compile(r"\$\([^()]*(?:\([^()]*\)[^()]*)*\)|\$\{[^{}]*\}|\$[^$({\s]|\{\{.*?\}\}")
#: Programs that run tasks by their names, in a way that nothing here follows.
_RUN_TASKS = re.compile(r"\b(?:MAKE|concurrently|npm-run-all2?|run-[ps]|turbo)\b")


class _Command(NamedTuple):
    """A command as it stands in a file of tasks."""

    text: str
    #: Whether the runner prints it, whether it stops if the command fails, and whether the command
    #: runs each time that the task does.
    printed: bool = True
    stops: bool = True
    always: bool = True

    def printed_in(
        self, lines: list[tuple[int, str]], values: dict[str, str]
    ) -> list[tuple[int, str]]:
        """Those of ``lines`` that are the command with these ``values``, or if none is, whatever
        its variables hold and whatever words come behind it. For ``$(PY) $(FILE)`` any would do."""
        text = f"{self.text} "
        filled = _filled(text, values)
        if exact := [one for one in lines if one[1] == filled]:
            return exact
        if not _FILLED_IN.sub("", text).strip():
            text = filled
        first, *others = _FILLED_IN.split(text)
        longest = max(first, *others, key=len)
        near = [one for one in lines if longest in one[1]]  # few, so the rest takes no time
        return [
            one
            for one in near
            if one[1].startswith(first) and all(part in one[1] for part in others)
        ]


class _Task(NamedTuple):
    #: What it needs: the names of other tasks, among other words, each with whether it needs that
    #: whatever holds.
    needs: list[tuple[str, bool]]
    commands: list[_Command]
    #: Whether it is there whatever holds: not between `ifdef` and `endif`.
    there: bool = True
    #: Whether it runs each time that something needs it.
    always: bool = True


class _Call(NamedTuple):
    """What the words of a call ask for."""

    folder: str
    files: tuple[str, ...]
    goals: list[str]
    #: Whether to print no command, and whether to stop where one fails.
    quiet: bool
    stops: bool


def runs_tasks(program: str) -> bool:
    """Whether ``program`` runs commands that a file names."""
    return program in _RUNNERS


def what_it_ran(
    words: list[str],
    output: str,
    read: Callable[[str], str | None],
    *,
    shown: bool = True,
    known: bool = True,
    well: bool = True,
) -> Ran | None:
    """What the task runner that ``words`` start ran. None if that is no task, or cannot be told.

    ``read`` gives the text of a file, seen from the folder that the runner was started in, and None
    if nothing is there. What the runner printed is ``shown`` if all of it is in ``output``. It went
    ``well`` if the command that it belongs to did not end with an error, which says how the runner
    ended if that is ``known``. If it is not, nothing is sure of a runner that would not tell."""
    runner = _RUNNERS[words[0]]
    call = _call(runner, words[1:])
    folder, text = _file(runner, call, read) if call else ("", None)
    if call is None or text is None:
        return None
    given = [_VALUE.match(line) for line in [*_joined(text), *words]]
    values = {"MAKE": words[0], **{m[1]: m[2] for m in given if m}}
    if runner.table:
        tasks = _in_a_table(text, runner)
        if tasks.keys().isdisjoint(call.goals):
            return None  # `npm install`
    else:
        tasks = _in_rules(text, values, always=runner.always)
    named = call.goals or values.get(".DEFAULT_GOAL", "").split()
    first = [name for name in tasks if not name.startswith(".")]
    surely = next((at for at, name in enumerate(first) if tasks[name].there), 0)
    goals = named or first[: surely + 1]
    if runner.always:  # what else `just` is given are the values for a task
        goals = [goal for goal in goals if goal in tasks] or goals
    said = [line for line in output.splitlines() if not _ASIDE.fullmatch(line)]
    idle = any(map(_IDLE.search, said))
    if said and shown and len(goals) == 1 and all(map(_IDLE.search, said)):
        return None  # that is all that it did
    silent = call.quiet or _PRINTS_NONE.search(text) is not None
    quiet = silent or not shown
    mute = runner.header != "" and not re.search(runner.header, output, re.MULTILINE)
    would_tell = runner.tells and shown and not call.quiet and not mute
    ended = known or (would_tell and not _FAILED.search(output))
    stops = call.stops and ended and not _ITS_OWN_WAY.search(text)
    stops = stops and (bool(named) or surely == 0)
    output = _JOINT.sub(" ", output)
    lines = _printed(runner, output)
    commands: list[tuple[int, str, bool]] = []
    place = -1  # of the command before
    for name, sure in _reached(goals, tasks).items():
        always = tasks[name].always or (name in goals and not quiet and not idle)
        if not always and not runner.always and not idle and "%" not in name:
            always = read(posixpath.join(folder, name)) is None  # `make` runs what is not there
        for one in tasks[name].commands:
            there = one.printed_in(lines, values) if one.printed and not silent else []
            for place, line in there:
                commands.append((place, line.strip(), sure and one.stops and stops))
            unsaid = quiet or not one.printed or (mute and name in goals)
            if not there and (unsaid or _is_hidden_in(output, one)):
                surely = sure and well and always and one.always and one.stops and stops
                commands.append((place, _filled(one.text, values), surely))
    commands.sort(key=lambda command: command[0])
    return Ran(folder, [(command, surely) for _, command, surely in commands], call.quiet)


def _call(runner: _Runner, words: list[str]) -> _Call | None:
    """What ``words`` tell ``runner``, or None if that is to run nothing, or something elsewhere."""
    folder, files, goals, quiet, stops = "", runner.files, [], False, True
    at = 0
    while at < len(words) and words[at] != "--":
        word, value = words[at], "".join(words[at + 1 : at + 2])
        at += 1
        option, equals, given = word.partition("=")
        if re.match("-[Cf].", word):  # `make -Csub`
            option, equals, given = word[:2], "=", word[2:]
        if option in _FOLDERS or (option in _FILES and not runner.table):
            value, at = (given, at) if equals else (value, at + 1)
            if option in _FOLDERS:
                folder = posixpath.join(folder, value)
            elif runner.always:  # `just` runs in the folder of its file
                folder, files = posixpath.dirname(value), (posixpath.basename(value),)
            else:
                files = (value,)
        elif runner.table and _ELSEWHERE.fullmatch(option):
            return None
        elif word.startswith("--"):
            if word in _DRY:
                return None
            quiet, stops = quiet or word in _QUIET, stops and word != "--ignore-errors"
        elif word.startswith("-"):
            letters = word.partition("O")[0]  # `make -Otarget`
            if not set(letters).isdisjoint(runner.dry):
                return None
            quiet, stops = quiet or runner.quiet in letters, stops and "i" not in letters
        elif not equals and not word.isdigit():  # not `X=1`, nor the number of `-j 4`
            goals.append(word)
    if runner.table:
        goals = [word for word in goals if word not in ("run", "run-script", "task")][:1]
    return _Call(folder, files, goals, quiet, stops)


def _file(
    runner: _Runner, call: _Call, read: Callable[[str], str | None]
) -> tuple[str, str | None]:
    """The folder of the file with the tasks, and its text."""
    for up in range(6 if runner.always else 1):
        folder = posixpath.normpath(posixpath.join(call.folder, *[".."] * up))
        for name in call.files:
            if (text := read(posixpath.join(folder, name))) is not None:
                return folder, text
    return "", None


def _joined(text: str) -> list[str]:
    return _JOINT.sub(" ", text).splitlines()


def _printed(runner: _Runner, output: str) -> list[tuple[int, str]]:
    """The lines of ``output`` that may be commands, each with its place, and a blank behind it."""
    said = [
        (at, re.match(runner.prompt, line), line) for at, line in enumerate(output.splitlines())
    ]
    return [(at, line[m.end() :] + " ") for at, m, line in said if m and len(line) > m.end()]


def _is_hidden_in(output: str, command: _Command) -> bool:
    """Whether the line of ``command`` stands there in one line with other output."""
    first = _FILLED_IN.split(command.text)[0].rstrip()
    return len(first) > 3 and first in output


def _reached(goals: list[str], tasks: dict[str, _Task]) -> dict[str, bool]:
    """The tasks that a runner told to run ``goals`` comes to, in that order, each with whether that
    is sure: those that they need are. One that a command of theirs only names may be run, and any
    may if it is not known what is needed."""
    reached: dict[str, bool] = {}
    patterns = [name.partition("%") for name in tasks if "%" in name]
    left = [(goal, True, False) for goal in reversed(goals)]
    while left:
        name, sure, ready = left.pop()
        if ready:  # what it needs stands before it now
            reached[name] = reached.pop(name)
            continue
        fits = (p for p in patterns if name.startswith(p[0]) and name.endswith(p[2]))
        found = [name] if name in tasks else ["".join(p) for p in fits]
        if not found and ("$" in name or name in goals):
            found, sure = list(tasks), False
        for one in found:
            if one in reached and (reached[one] or not sure):
                continue
            reached[one] = sure
            for text in (command.text for command in tasks[one].commands):
                named = re.findall(r"[^\s'\",;()&|]+", text) if _RUN_TASKS.search(text) else []
                named = [word.removeprefix("npm:") for word in named]
                left += [
                    (o, False, False) for o in tasks for w in named if fnmatch.fnmatchcase(o, w)
                ]
            left.append((one, sure, True))
            left += [(need, sure and must, False) for need, must in reversed(tasks[one].needs)]
    return reached


def _filled(text: str, values: dict[str, str]) -> str:
    """``text`` with the ``values`` of its variables, as far as they are known."""

    def value(found: re.Match[str]) -> str:
        return values.get(found[0].strip("${}() "), found[0]).strip("'\" ")

    return _FILLED_IN.sub(value, _FILLED_IN.sub(value, text)).replace("$$", "$")


def _in_rules(text: str, values: dict[str, str], *, always: bool) -> dict[str, _Task]:
    """The tasks of a Makefile, or of a justfile, which ``always`` runs them."""
    tasks: dict[str, _Task] = {}
    commands: list[_Command] = []
    conditions, silent, stops, next_stops = 0, False, True, True
    for line in _joined(text):
        if condition := _CONDITION.match(line):
            conditions += -1 if condition[1] else 1
            continue
        body = line if line[:1] in ("\t", " ") else ""
        if _ATTRIBUTE.match(line):
            next_stops = False
        elif not body and not _VALUE.match(line) and (rule := _RULE.match(line)):
            commands, silent, stops, next_stops = [], line.startswith("@"), next_stops, True
            names = _filled(rule[1], values).split()
            for name in names[:1] if always else names:  # `just`: behind it is what it is given
                task = tasks.setdefault(name, _Task([], commands, conditions == 0))
                needs = re.findall(r"\$\(.*?\)|[^\s()|&]+", _filled(rule[2], values))
                task.needs.extend((need, conditions == 0) for need in needs)
                commands = task.commands
            body = rule[3] or ""
        command = body.lstrip(" \t@-+")
        marks = body[: len(body) - len(command)]
        if command.startswith("#!"):  # one that `just` runs as a whole
            silent, stops = True, False
        elif command:
            commands.append(
                _Command(
                    command,
                    printed=silent == ("@" in marks),  # `@` turns it round
                    stops=stops and "-" not in marks,
                    always=conditions == 0,
                )
            )
    phony = {name for name, _ in tasks[".PHONY"].needs} if ".PHONY" in tasks else set()
    if ".ONESHELL" in tasks:  # the first line says for all whether they are printed
        for task in tasks.values():
            task.commands[:] = [
                one._replace(printed=task.commands[0].printed) for one in task.commands
            ]
    return {name: task._replace(always=always or name in phony) for name, task in tasks.items()}


def _in_a_table(text: str, runner: _Runner) -> dict[str, _Task]:
    """The tasks of a ``package.json``, or of a ``pyproject.toml``."""
    try:
        found: Any = json.loads(text) if ".json" in runner.files[0] else tomllib.loads(text)
        for key in runner.table.split("."):
            found = found[key]
        table = {name: list(_strings(value)) for name, value in found.items()}
    except (ValueError, LookupError, AttributeError, TypeError, RecursionError):
        return {}
    # `pre` and `post` run with the task between them, but not with every `pnpm`.
    around = {f"{when}{name}" for name in table for when in ("pre", "post")}
    return {
        name: _Task(
            [(n, True) for n in (f"pre{name}", f"post{name}", *(w for w in given if w in table))],
            [_Command(word) for word in given if word not in table],
            always=name not in around,
        )
        for name, given in table.items()
    }


def _strings(value: Any) -> Iterator[str]:
    """All texts in a value of a table that are run."""
    if isinstance(value, str):
        yield value.strip()
    elif isinstance(value, dict | list):
        known: Iterable[Any] = (value[key] for key in value if key in _RUN)
        yield from (
            t for one in (known if isinstance(value, dict) else value) for t in _strings(one)
        )
