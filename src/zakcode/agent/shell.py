"""What a shell command line proves: the commands it is made of, and which of them its exit status
speaks for (ADR-0460).

A finish gate sees one number for a whole command line. When that is 0, the commands it speaks for
have run and ended with 0 themselves. ``a && b`` speaks for both, a list for its last entry (behind
``set -e`` for each) and a pipe for its last stage. ``a || b`` speaks for neither, ``a &`` for
nothing. Of the others :class:`Step` says what is lost. A command that is quoted or written into a
here-document is text here, unless a shell is given it to run: ``bash -c "a"``, ``bash <<E``.

This reads the grammar that ``sh``, ``bash``, ``zsh`` and PowerShell share. Of what it does not
follow, a loop, a condition or a function, it says that the exit status does not speak for it. No
shell is started and nothing is expanded.
"""

from __future__ import annotations

import os
import posixpath
import re
import shlex
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Literal, NamedTuple

#: What an exit status of 0 for the whole line says of one of its commands.
Status = Literal[
    "proven",  # it has run and ended with 0 itself
    "told",  # the `echo` behind it tells: `a; echo "exit=$?"`, `a || echo failed`
    "else",  # it has too, if what stands before it has not: the `b` of `a || b`
    "hidden",  # it has run, and what it ended with was thrown away: `a | tail`, `a || true`
    "apart",  # it was started, and nobody waited for it: `a &`
    "open",  # it may not have run, or have failed unseen: `a; b`, a loop
]


class Step(NamedTuple):
    """One command of a command line."""

    #: Its words without their quotes, its redirects and what stands in front of it:
    #: ``python a.py`` for ``PYTHONPATH=. timeout 60 python a.py > log``. A file that it reads is
    #: the last one: ``python a.py`` for ``python < a.py`` too.
    words: list[str]
    status: Status
    #: Where it runs, as far as each ``cd`` before it tells, seen from where the line starts. None
    #: if they do not tell: ``cd "$X"``.
    folder: str | None = ""
    #: The files its redirects write.
    writes: tuple[str, ...] = ()
    #: The text of its here-document or here-string.
    reads: str = ""
    #: The commands that what it prints goes through: ``tail -5`` for ``a | tail -5``.
    into: tuple[tuple[str, ...], ...] = ()
    #: The files that this ends in, and as ``$x`` the variables: ``x=$(a)``.
    ends_in: tuple[str, ...] = ()
    #: Whether it may run more than once, or never: in a loop, or in a function.
    again: bool = False
    #: Whether another command holds it, and not the line itself: ``(a)``, ``$(a)``, ``bash <<E``.
    inside: bool = False

    @property
    def proven(self) -> bool:
        return self.status == "proven"

    @property
    def lost(self) -> bool:
        """Whether nobody can tell how it ended, though it has run or still runs."""
        return self.status in ("apart", "hidden")

    @property
    def sure(self) -> bool:
        """Whether it has run, or still runs."""
        return self.status not in ("else", "open")


#: What may stand in front of a command, runs it as it is and ends with its exit status, with those
#: of its options whose value is the next word. ``setsid`` does not always wait for it.
_FRONTS: dict[str, frozenset[str]] = {
    ".": frozenset(),
    "command": frozenset(),
    "env": frozenset({"-u", "-C", "--unset", "--chdir"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "nohup": frozenset(),
    "source": frozenset(),
    "stdbuf": frozenset({"-i", "-o", "-e", "--input", "--output", "--error"}),
    "sudo": frozenset({"-u", "-g", "--user", "--group"}),
    "time": frozenset({"-f", "-o", "--format", "--output"}),
    "timeout": frozenset({"-k", "-s", "--kill-after", "--signal"}),
    # Ways to run a tool that the project or a cache holds.
    "bundle exec": frozenset(),
    "bunx": frozenset({"-p", "--package"}),
    "npm exec": frozenset({"-w", "--package", "--prefix", "--workspace"}),
    "npx": frozenset({"-p", "-w", "--package", "--prefix", "--workspace"}),
    "pnpm dlx": frozenset({"--package"}),
    "pnpm exec": frozenset(),
    "uvx": frozenset({"-p", "--from", "--python", "--with"}),
}
#: These only look a command up.
_NO_FRONTS = frozenset({"command -v", "command -V"})
#: ``X=1`` in front of a command, or PowerShell's ``$env:X="1"``.
_ASSIGNMENT = re.compile(r"(?:\$env:)?\w+=.*", re.DOTALL)
#: The words that open a compound command, each with the one that closes it.
_COMPOUNDS = {
    "{": "}",
    "case": "esac",
    "for": "done",
    "if": "fi",
    "select": "done",
    "until": "done",
    "while": "done",
}
#: The words that end a list inside of one.
_ENDS = frozenset(("word", end) for end in ("then", "elif", "else", "do", *_COMPOUNDS.values()))
_OPENINGS = frozenset({("operator", "("), *(("word", opening) for opening in _COMPOUNDS)})

_REDIRECT = re.compile(r"(?:\d*|\*)(?:<<<|<<-?|<>|<&|<|>>|>&|>\||>)|&>>?")
#: What the word behind a redirect is. Without one it is a word of the command.
_GIVES = {
    "": "word",
    **dict.fromkeys(("<<", "<<-"), "opened"),
    **dict.fromkeys((">", ">>", ">|", "&>", "&>>"), "output"),
    "<": "input",
    "<<<": "string",
}
_OPERATOR = re.compile(r"&&|\|\||\|&|;+|[|&()\n]")
_SUBSTITUTIONS = ("$(", "<(", ">(")

_POWERSHELLS = frozenset({"powershell", "pwsh"})
SHELLS = _POWERSHELLS | {"bash", "dash", "ksh", "sh", "zsh"}
#: Other programs that run what they read when they are given no script.
_READERS = frozenset({"node", "py", "python", "python3", "ruby"})
#: PowerShell's options whose value is the next word. ``-ep`` and ``-Exec`` are one of them.
_POWERSHELL_VALUES = re.compile(r"-(?:config|cus|e|if|inp|o|psc|set|w)\w*|-version")
#: Behind these the shell runs nothing more.
_EXITS = ("exec", "exit", "return")
#: These change the folder.
CDS = ("cd", "popd", "pushd", "set-location")
#: These programs print why they fail, if they do, behind their own name. So does the shell for its
#: own commands.
SAY_WHY = ("cat", "chmod", "cp", "ln", "ls", "mkdir", "mv", "rm", "touch")
_SAY_WHY = frozenset({*SAY_WHY, *CDS, ":", "echo", "export", "set", "true"})


#: What means nothing to :func:`_past`: most of a long word, such as a picture's.
_PLAIN = re.compile(r"[^ \t\r\n;|&<>()'\"`$\\]+")


def _past(text: str, at: int) -> int:
    """Where the character, the quote or the substitution that starts at ``at`` ends.

    Raises :class:`IndexError` when it does not.
    """
    char = text[at]
    if char == "\\":
        return at + 2
    if text.startswith(_SUBSTITUTIONS, at):
        at, closing = at + 2, ")"
    elif char in "'\"`(":
        at, closing = at + 1, ")" if char == "(" else char
    else:
        return at + 1
    while text[at] != closing:
        # In single quotes nothing has a meaning; in double ones, quotes and parentheses have none.
        literal = char == "'" or (char == '"' and text[at] in "'(")
        plain = _PLAIN.match(text, at)
        at = plain.end() if plain else at + 1 if literal else _past(text, at)
    return at + 1


def _bare(word: str) -> str:
    """``word`` without its quotes. Other backslashes than those in front of a quote stay: they may
    be a Windows path's."""

    def inside(quoted: re.Match[str]) -> str:
        text = quoted[0][1:-1]
        return text if quoted[0][0] == "'" else re.sub(r'\\(["$`\\])', r"\1", text)

    return re.sub(r"""'[^']*'|"(?:\\.|[^"\\])*\"""", inside, word, flags=re.DOTALL)


def _pieces(command: str) -> Iterator[tuple[str, int, int]]:
    """The words, the operators, the files that ``<`` reads and ``>`` writes, the text behind
    ``<<<`` and the here-documents of ``command``, each with where it starts and ends. Of a
    here-document that is its ending where it is opened, and later its text and the line that ends
    it. Other redirects, comments and blanks are left out."""
    at = 0
    redirect = ""  # whose file, or ending, is the next word
    endings: list[tuple[str, bool]] = []  # of the here-documents opened on this line
    while at < len(command):
        start = at
        if command[at] in " \t\r":
            at += 1
        elif command.startswith(("\\\n", "\\\r\n"), at):
            at = command.index("\n", at) + 1
        elif command[at] == "#":
            at = command.find("\n", at) % (len(command) + 1)
        elif not command.startswith(_SUBSTITUTIONS, at) and (m := _REDIRECT.match(command, at)):
            redirect, at = m[0], m.end()
        elif m := _OPERATOR.match(command, at):
            at = m.end()
            yield "operator", start, at
            while m[0] == "\n" and endings:
                ending, tabs = endings.pop(0)
                body = at
                while at < len(command):
                    last, end = at, command.find("\n", at) % (len(command) + 1)
                    line, at = command[at:end].rstrip("\r"), end + 1
                    if (line.lstrip("\t") if tabs else line) == ending:
                        break
                else:
                    last = len(command)  # it never ends
                yield "text", body, last
                yield "end", last, min(at, len(command))
        else:
            while at < len(command) and (
                command.startswith(_SUBSTITUTIONS, at) or command[at] not in " \t\r\n;|&<>()"
            ):
                plain = _PLAIN.match(command, at)
                at = plain.end() if plain else _past(command, at)
            given = _GIVES.get(redirect.lstrip("0123456789"))
            if given == "opened":
                ending = _bare(command[start:at]).replace("\\", "")
                endings.append((ending, redirect.endswith("-")))
            if given:
                yield given, start, at
            redirect = ""


def without_texts(command: str) -> str:
    """``command`` without what its here-documents hold: a line of the script or the README that it
    writes is no command of its own."""
    try:
        pieces = _pieces(command)
        texts = [(start, end) for kind, start, end in pieces if kind in ("text", "end")]
    except (IndexError, RecursionError):
        return command
    for start, end in reversed(texts):
        command = command[:start] + command[end:]
    return command


def steps(
    command: str, folder: str | None = "", failed: Callable[[Step], bool] | None = None
) -> list[Step]:
    """The commands that ``command`` is made of, in order. The shell starts in ``folder``.

    A ``cd`` is taken to work, unless who saw how the command went knows of a step that it
    ``failed``: then what comes behind the ``&&`` runs where the shell was.

    One that cannot be read, for an unfinished quote say, is split at each operator, and none of
    its commands is proven.
    """
    try:
        pieces = [(kind, command[start:end]) for kind, start, end in _pieces(command)]
        texts = iter([text for kind, text in pieces if kind == "text"])  # as they were opened
        pending = _Pieces()
        pending.folder, pending.functions, pending.failed = folder, {}, failed
        for kind, text in pieces:
            if kind == "opened":
                given = next(texts, "")
                if set("'\"\\").isdisjoint(text):  # else nothing in it is filled in
                    pending.append(("filled", re.sub("['\"]", " ", given)))
                pending.append(("script", given))
            elif kind == "string":
                pending += [("filled", text), ("script", _bare(text))]
            elif kind not in ("text", "end"):
                pending.append((kind, text))
        found = _until(pending, None)
    except (IndexError, RecursionError):
        parts = [[_bare(word) for word in part.split()] for part in _OPERATOR.split(command)]
        return [Step(words, "open", None) for part in parts if (words := behind_the_front(part))]
    for i, step in enumerate(found):
        if step.words[0] in _EXITS and step.words != ["exec"] and not _fails(step):
            if step.words[0] == "exec":
                step = step._replace(words=behind_the_front(step.words[1:]) or step.words)
            return [*found[:i], step, *_open(found[i + 1 :])]  # `exit 0; pytest`
    return found


#: How many commands the functions that a line calls may add to its own, and the scripts that it
#: starts: if each starts the next one twice, there is no end to them. And how many are read of the
#: texts that a line prints or hands on.
MOST_ADDED = 2_000


class _Pieces(deque[tuple[str, str]]):
    """What is left to read of a line, the kind and the text of each piece, and where its shell
    is by then, with the functions that it has."""

    folder: str | None = ""
    failed: Callable[[Step], bool] | None = None
    functions: dict[str, list[Step]]
    room = MOST_ADDED

    def saw(self, found: list[Step]) -> tuple[bool, bool]:
        """Whether it could be seen if one of ``found`` had failed, and nobody saw it, and whether
        they are a ``cd`` of which somebody did."""
        shows = [_says_why(step) for step in found]
        failed = [
            self.failed is not None and (shown or _name(step.words[0]) in CDS) and self.failed(step)
            for step, shown in zip(found, shows, strict=True)
        ]
        cd = len(found) == 1 and _name(found[0].words[0]) in CDS
        return all(shows) and not any(failed), cd and failed[0]


def _fails(step: Step) -> bool:
    """Whether ``step`` cannot end with 0: ``exit 1``."""
    return bool(re.fullmatch(r"(?:exit|return) [1-9]\d*|false", " ".join(step.words)))


def _says_why(step: Step) -> bool:
    """Whether it can be seen that ``step`` has failed."""
    return _name(step.words[0]) in _SAY_WHY and "/dev/null" not in step.writes


def _cannot_work(found: list[Step]) -> bool:
    """Whether ``found`` cannot end with 0: ``a && false``."""
    return any(step.proven and _fails(step) for step in found)


def _next_is(pending: _Pieces, *operators: str) -> bool:
    return bool(pending) and pending[0][0] == "operator" and pending[0][1] in operators


def _skip_line_ends(pending: _Pieces) -> None:
    """A line may end behind ``&&``, ``||`` and ``|``."""
    while _next_is(pending, "\n"):
        pending.popleft()


def _open(found: list[Step], proven: Status = "open") -> list[Step]:
    """``found`` with a command behind it that hides how it ended, or leaves what was proven at
    ``proven``. What runs apart still does."""
    return [
        step
        if step.status in ("apart", "open")
        else step._replace(status=proven if step.proven else "open")
        for step in found
    ]


def _in_turn(lists: Iterable[list[Step]]) -> list[Step]:
    """The commands of ``lists``, which run one after the other and end as the last one does."""
    found: list[Step] = []
    last: list[Step] = []
    for one in lists:
        found += _open(last)
        last = one
    return found + last


def _now(found: list[Step], status: Status) -> list[Step]:
    """``found``, where what was proven has only this ``status``.

    Of ``{ a && b; } | tail`` only ``a`` is sure to have run: ``b`` needs an ``a`` that worked. A
    ``cd`` or a ``chmod`` says why it fails.
    """
    seen: list[Step] = []
    sure = True
    for step in found:
        if step.status == "else":
            step = step._replace(status="open")
        elif step.proven:
            step = step._replace(status=status if sure or status != "hidden" else "open")
            sure = sure and _says_why(step)
        seen.append(step)
    return seen


def inside(found: list[Step]) -> list[Step]:
    """``found``, which another command holds."""
    return [step._replace(inside=True) for step in found]


def _repeated(found: list[Step]) -> list[Step]:
    return [step._replace(again=True) for step in _open(found)]


def _untold(found: list[Step]) -> list[Step]:
    """``found`` with more behind it: an ``echo`` that tells how a command ended does so only at the
    end of the line."""
    return [step._replace(status="open") if step.status == "told" else step for step in found]


def _until(pending: _Pieces, closing: tuple[str, str] | None) -> list[Step]:
    """The lists up to ``closing``, which is taken too, and as for the exit status one list."""
    lists: list[list[Step]] = []
    while pending:
        lists.append(_list(pending, outermost=closing is None))
        if pending and pending.popleft() == closing:
            break
    found = _in_turn(lists)
    while pending and pending[0][0] not in ("operator", "word"):  # `{ a; b; } > file`
        kind, text = pending.popleft()
        if kind == "filled":
            found = _open(_filled_in(text, pending)) + found
        elif kind == "script":
            found = [step if step.reads else step._replace(reads=text) for step in found]
        elif kind == "output":
            found = _writing(found, [_bare(text)])
        else:  # `while read x; do a; done < file`
            found = [
                step._replace(words=[*step.words, _bare(text)]) if step.words[0] == "read" else step
                for step in found
            ]
    return found if closing is None else inside(found)


def _writing(found: list[Step], files: list[str]) -> list[Step]:
    """``found``, whose output goes to ``files``: it is there when the last of them has ended."""
    if not found:
        return found
    *before, last = _ending_in(found, files)
    return [*before, last._replace(writes=(*last.writes, *files))]


def _ending_in(found: list[Step], places: Sequence[str]) -> list[Step]:
    return [step._replace(ends_in=(*step.ends_in, *places)) for step in found]


def _list(pending: _Pieces, *, outermost: bool) -> list[Step]:
    """``a; b``. Its exit status is its last entry's, and ``a &`` has none. Behind ``set -e`` the
    shell ends where a command fails, but goes on behind ``a && b``, and in ``(set -e; a; b) && c``
    it does not listen."""
    entries: list[tuple[bool, list[Step]]] = []  # whether what comes next leaves it as it is
    stops = False
    while pending and not _next_is(pending, ")") and pending[0] not in _ENDS:
        if pending[0][1].strip(";\n") == "":
            pending.popleft()
            continue
        folder = pending.folder
        one, entry = _and_or(pending)
        if _next_is(pending, "&"):
            pending.popleft()
            pending.folder = folder
            one, entry = False, _now(entry, "apart")
        entries.append((one and stops, entry))
        if outermost and one and entry[-1].words[0] == "set":
            stops = _stops(entry[-1].words)
    found: list[Step] = []
    for left, (sure, entry) in zip(range(len(entries) - 1, -1, -1), entries, strict=True):
        if left and not sure:
            told = left == 1 and "$?" in _echoed(entries[-1][1])
            entry = _open(entry, "told" if told else "open")
        found += entry
    return found


def _echoed(entry: list[Step]) -> str:
    """What ``entry`` prints, if it is one ``echo``."""
    words = entry[0].words if len(entry) == 1 else [""]
    return " ".join(words[1:]) if words[0] in ("echo", "printf") else ""


def _and_or(pending: _Pieces) -> tuple[bool, list[Step]]:
    """Whether it is only one pipe, and its commands. ``a && b`` needs both sides. With ``a || b``
    nobody knows which side it was, unless one cannot end with 0: ``a || exit 1``, ``false || b``.

    Behind ``a && cd b`` the shell is in ``b`` as long as ``&&`` follows, then nobody knows. Nor
    does anybody behind ``{ cd b; c; } ||``. If the ``cd`` is known to have failed, what follows
    ``&&`` never ran, and what comes later runs where the shell was."""
    group = pending[0] == ("word", "{")  # it may end with such a list: `{ a; b && c; }`
    start = pending.folder  # of the last pipe
    found = last = _pipe(pending)
    one = bool(found) and not group
    lost = False
    sure, failed = pending.saw(found)
    stays = [start] if failed else []  # where the shell is then, in place of the `cd`'s folder
    while _next_is(pending, "&&", "||"):
        one = False
        found = _untold(found)
        either = pending.popleft()[1] == "||"
        left = pending.folder
        if either and stays:
            left = start = stays.pop()
            lost, sure = False, True
        elif lost or (left != start and len(last) > 1):
            start = None
        start = pending.folder = start if either else left  # `cd a || b`: it is not in `a`
        other = last = _pipe(pending)
        needed = not either or _cannot_work(found)
        if not either:
            lost = lost or (pending.folder != start and not sure)
        elif _cannot_work(other):
            pending.folder = left
        else:
            found = _now(found, "told" if _echoed(other) else "hidden")
            pending.folder = left if left == pending.folder else None
        found += other if needed else _open(other, "else")
        worked, failed = pending.saw(other)
        sure = sure and worked
        if failed and not stays:
            stays = [start]
    if stays or lost:
        pending.folder = stays[0] if stays else None
    return one, found


def _pipe(pending: _Pieces) -> list[Step]:
    """``a | b``. Its exit status is its last stage's, and ``!`` turns it round."""
    _skip_line_ends(pending)
    turned = bool(pending) and pending[0] == ("word", "!")
    if turned:
        pending.popleft()
    folder = pending.folder
    stages = [_command(pending)]
    while _next_is(pending, "|", "|&"):
        pending.popleft()
        pending.folder = folder  # each stage is a shell of its own
        given, found = stages[-1], _command(pending)
        pending.folder = folder
        if len(given) == len(found) == 1:
            (program, *files), words = given[0].words, found[0].words
            shell, text = _runs_what_it_reads(words), printed(given[0])
            one_file = _name(program) == "cat" and len(files) == 1 and not text
            if text:  # as in `python <<E`
                found = [found[0]._replace(reads=text)]
            if shell and text:
                found += _ending_in(_run_by_reading(words, text, pending), found[0].ends_in)
            elif one_file and (shell or _name(words[0]) in _READERS):  # as in `bash < a.sh`
                found = [found[0]._replace(words=_fed(words, files))]
        stages.append(found)
    whole = stages[-1]
    into: tuple[tuple[str, ...], ...] = ()
    places: list[str] = []
    for given, then in zip(stages[-2::-1], stages[:0:-1], strict=True):
        into = tuple(tuple(step.words) for step in then) + into
        places = [place for step in then for place in step.ends_in] + places
        sent = [step._replace(into=step.into + into) for step in _now(given, "hidden")]
        whole = _ending_in(sent, places) + whole
    return _open(whole) if turned else whole


def printed(step: Step) -> str:
    """The text that ``echo a`` or ``cat <<E`` hands on, if it can be told."""
    program, words = _name(step.words[0]), step.words[1:]
    if program == "echo":
        return " ".join(word for word in words if not re.fullmatch("-[neE]+", word))
    return step.reads if program == "tee" or (program == "cat" and words in ([], ["-"])) else ""


def _command(pending: _Pieces) -> list[Step]:
    """One command, a subshell or a compound command."""
    _skip_line_ends(pending)
    if len(pending) > 1 and pending[0] == ("word", "time") and pending[1] in _OPENINGS:
        pending.popleft()  # `time (a; b)` ends as `(a; b)` does
    if _next_is(pending, "("):
        pending.popleft()
        outer = pending.folder
        found = _until(pending, ("operator", ")"))
        pending.folder = outer
        return found
    if pending and pending[0][0] == "word" and pending[0][1] in _COMPOUNDS:
        return _compound(pending)
    given: dict[str, list[str]] = {"word": [], "input": [], "output": [], "script": []}
    filled: list[list[Step]] = []  # `x=$(a)`
    while pending and (pending[0][0] != "operator" or (given["word"] and _next_is(pending, "("))):
        kind, text = pending.popleft()
        if kind == "script":
            given[kind].append(text)
            continue
        if kind != "operator":
            if kind != "filled":
                given[kind].append(_bare(text))
            filled.append(_filled_in(text, pending))
            continue
        _until(pending, ("operator", ")"))
        if pending and pending[0] == ("word", "{"):  # `f() { ...; }`
            folder = pending.folder
            found = _repeated(_compound(pending))
            pending.folder = folder
            pending.functions.update(dict.fromkeys(given["word"], found))
            return found
    words, writes, inner = behind_the_front(given["word"]), given["output"], _in_turn(filled)
    if not words:  # an assignment ends as what it is assigned did, and `> file` empties the file
        emptied = Step([":"], "proven", pending.folder)
        return _open(inner) + _writing([emptied], writes) if writes else inner
    if words[0] in pending.functions:  # it runs its own commands, with what it is given or not
        own = pending.functions[words[0]]
        pending.room -= len(own)
        call = [Step(words, "open", pending.folder), *(own if pending.room > 0 else [])]
        return _open(inner) + _writing(call, writes)
    script = "".join(given["script"][-1:])
    if words[1:] and _name(words[0]) in _POWERSHELLS:
        found = _writing(_run_by_powershell(words[1:], pending), writes)
        return [*_open(inner), *found, *_open(steps(script, pending.folder, pending.failed))]
    if _name(words[0]) in SHELLS:
        at = _behind_its_options(words)
        letters = _letters(words[1:at])
        if "c" in letters and "n" not in letters and at < len(words):  # `bash -lc "a; b"`
            line = _with_arguments(words[at], words[at + 2 :])  # `bash -c 'a $1' name b`
            found = run_by_a_shell(words[:at], line, pending.folder, failed=pending.failed)
            return _open(inner) + _writing(_as_given(found), writes)
    words = _fed(words, given["input"])
    found = [Step(words, "proven", pending.folder, (), script)]
    if script and _runs_what_it_reads(words):
        found += _run_by_reading(words, script, pending)
    found = _open(inner) + _writing(found, writes)
    if _name(words[0]) in CDS:
        pending.folder = _behind_a_cd(pending.folder, words[1:])
    return found


def _fed(words: list[str], files: list[str]) -> list[str]:
    """``words`` with the ``files`` on their standard input. ``python -`` and ``bash -s`` run such a
    file, which stands where they would name it: ``python a.py x`` for ``python - x < a.py``."""
    if files and _name(words[0]) not in SHELLS and "-" in words[1:]:
        at = words.index("-", 1)
        return [*words[:at], *files, *words[at + 1 :]]
    if files and _runs_what_it_reads(words):
        at = _behind_its_options(words)
        options = [re.sub(r"^(-\w*)s", r"\1", option) for option in words[1:at]]
        options = [option for option in options if option != "-"]
        return [words[0], *options, *files, *_arguments(words)]
    return words + files


def _run_by_reading(words: list[str], text: str, pending: _Pieces) -> list[Step]:
    """The commands of ``text``, which the shell ``words`` reads. PowerShell may do so or not."""
    status: Status = "open" if _name(words[0]) in _POWERSHELLS else "proven"
    text = _with_arguments(text, _arguments(words))
    found = run_by_a_shell(words, text, pending.folder, status, pending.failed)
    return inside(_as_given(found))


def _as_given(found: list[Step]) -> list[Step]:
    """The commands of a text that the command line itself gives to a shell. The shell around it
    fills in the ``$?`` of ``bash -c "a; echo $?"``, before ``a`` has run."""
    return _untold(found) if "$?" in _echoed(found[-1:]) else found


def _filled_in(word: str, pending: _Pieces) -> list[Step]:
    """The commands whose output stands in ``word``. ``x=$(a)`` gives it a name."""
    name = re.match(r"(\w+)=", word)
    lines = (steps(line, pending.folder, pending.failed) for line in _substituted(word))
    found = _in_turn(map(inside, lines))
    return _ending_in(found, [f"${name[1]}"]) if name else found


def _substituted(word: str) -> Iterator[str]:
    """What stands in the ``$(...)``, ``<(...)`` and backticks of ``word``."""
    at = 0
    quoted = False  # in double quotes, where they are run too
    while at < len(word):
        start = at
        plain = word[at] == '"' or (quoted and word[at] in "'(")
        at = at + 1 if plain else _past(word, at)
        if word[start] == '"':
            quoted = not quoted
        elif word.startswith(_SUBSTITUTIONS, start):
            yield word[start + 2 : at - 1]
        elif word[start] == "`":
            yield word[start + 1 : at - 1]


def folder_behind(step: Step) -> str | None:
    """Where the shell is behind ``step``, if that worked: a ``cd`` may lead it elsewhere."""
    if _name(step.words[0]) not in CDS:
        return step.folder
    return _behind_a_cd(step.folder, step.words[1:])


def _behind_a_cd(folder: str | None, words: list[str]) -> str | None:
    """Where ``cd words`` leads from ``folder``."""
    to = [word for word in words if not word.startswith("-")]
    if len(to) != 1 or re.search(r"[$`*?]", to[0]):
        return None
    path = os.path.expanduser(to[0])
    if not path.startswith(("/", "\\")) and not os.path.isabs(path):
        if folder is None:
            return None
        path = posixpath.join(folder.replace(os.sep, "/"), path)  # else `..` drops all of `C:\a\b`
    path = posixpath.normpath(path)
    return "" if path == "." else path


def run_by_a_shell(
    words: list[str],
    line: str,
    folder: str | None = "",
    status: Status = "proven",
    failed: Callable[[Step], bool] | None = None,
) -> list[Step]:
    """The commands of ``line``, which the shell ``words`` runs: ``bash -e`` as if by ``set -e``.
    ``status`` is what is known of how that shell itself ended. For ``failed`` see :func:`steps`."""
    first = "set -e\n" if _stops(words) else ""
    found = steps(first + line, folder, failed)[len(first) and 1 :]
    return _open(found) if status in ("else", "open") else _now(found, status)


def run_by_a_step(step: Step, text: str) -> list[Step]:
    """The commands of the script ``text``, which ``step`` gives to a shell. What becomes of the
    one's output becomes of theirs."""
    text = _with_arguments(text, _arguments(step.words))
    found = inside(run_by_a_shell(step.words, text, step.folder, step.status))
    return [
        one._replace(
            into=one.into + step.into,
            ends_in=one.ends_in + step.ends_in,
            again=one.again or step.again,
        )
        for one in found
    ]


#: Where a shell text stands for what it is given, and where it makes that anew: ``shift``.
_ARGUMENTS = re.compile(r'(")?\$(?:([@*1-9])|\{([@*1-9])\})(?(1)")')
_OTHER_ARGUMENTS = re.compile(r"\b(?:shift|function)\b|\bset\s+(?:--|\w)|\(\s*\)")


def _arguments(words: list[str]) -> list[str]:
    """What the script gets that ``words`` run: ``b`` for ``./a.sh b``, ``bash -e a.sh b`` and
    ``bash -s b``."""
    if _name(words[0]) not in SHELLS:
        return words[1:]
    at = _behind_its_options(words)
    reads = any(re.fullmatch(r"-\w*s\w*", word) for word in words[1:at])
    return words[at + (not reads or words[at : at + 1] == ["--"]) :]


def _with_arguments(text: str, given: list[str]) -> str:
    """The shell ``text`` with the words that it is ``given`` in the place of ``$1`` and ``"$@"``,
    unless it has others. ``"--at=$1"`` gets only a word that needs no quotes."""
    if _OTHER_ARGUMENTS.search(text):
        return text

    def words(match: re.Match[str]) -> str:
        which = match[2] or match[3]
        meant = given if which in "@*" else given[int(which) - 1 :][:1]
        if match[1]:
            meant = [*map(shlex.quote, [" ".join(meant)] if which == "*" else meant)]
        elif any(shlex.quote(word) != word for word in meant):
            return match[0]
        return " ".join(meant) or match[0]

    return _ARGUMENTS.sub(words, text)


def _run_by_powershell(words: list[str], pending: _Pieces) -> list[Step]:
    """All that follows the options is one line, with or without ``-Command`` or ``-File``."""
    at = 0
    while at < len(words) and words[at].startswith("-"):
        at += 2 if _POWERSHELL_VALUES.fullmatch(words[at].lower()) else 1
    return _as_given(steps(" ".join(words[at:]), pending.folder, pending.failed))


def _stops(words: list[str]) -> bool:
    """Whether ``set -eu`` or ``bash -o errexit`` ends a shell where one of its commands fails."""
    return bool(re.search(r" -\w*e| -o errexit", " ".join(words)))


#: A shell's options whose value is the next word: ``-eo pipefail``.
_TAKES_A_VALUE = re.compile(r"[-+]\w*[oO]|--(?:emulate|init-file|rcfile)")


def _behind_its_options(words: list[str]) -> int:
    """Where the script stands in ``words`` for a shell, or what follows ``-s`` or ``-c``."""
    at = 1
    while at < len(words) and re.match(r"[-+]\w|--\w", words[at]):
        at += 2 if _TAKES_A_VALUE.fullmatch(words[at]) else 1
    return at


def _letters(options: list[str]) -> str:
    """The letters among a shell's ``options``: ``eux`` for ``-eu -x``, ``n`` for ``-o noexec``."""
    given = "\n".join(options).replace("o\nnoexec", "n")
    return "".join(re.findall(r"(?m)^-(\w+)$", given))


def _runs_what_it_reads(words: list[str]) -> bool:
    """Whether ``words`` is a shell that is given no script: ``bash``, ``bash -s arg``."""
    if not words or _name(words[0]) not in SHELLS:
        return False
    at = _behind_its_options(words)
    options = _letters(words[1:at])
    if "n" in options:  # `bash -n` runs nothing
        return False
    return "s" in options or words[at:] in ([], ["-"], ["/dev/stdin"])


def _compound(pending: _Pieces) -> list[Step]:
    """``{ a; b; }`` is a list. Which commands of a loop or a condition ran, nobody knows, nor
    where those of a loop did that is in another folder each time."""
    opening = pending.popleft()[1]
    folder = pending.folder
    through: list[Step] = []
    while opening in ("case", "for", "select") and pending and pending[0][0] == "word":
        if pending[0] in _ENDS:
            break
        through += _open(_filled_in(pending.popleft()[1], pending))
    found = _until(pending, ("word", _COMPOUNDS[opening]))
    if opening == "{":
        return found
    loop = opening not in ("case", "if")
    if folder != pending.folder:
        pending.folder = None
        if loop:
            found = [step._replace(folder=None) for step in found]
    return through + (_repeated(found) if loop else _open(found))


def behind_the_front(words: list[str]) -> list[str]:
    """The command that ``words`` run, without what stands in front of it."""
    while words:
        names = [_name(word) for word in words[:2]]
        front = " ".join(names) if " ".join(names) in _FRONTS else names[0]
        if _ASSIGNMENT.fullmatch(words[0]):
            words = words[1:]
        elif front in _FRONTS and " ".join([front, *words[1:2]]) not in _NO_FRONTS:
            words = words[len(front.split()) :]
            while words and words[0].startswith("-"):
                words = words[2 if words[0] in _FRONTS[front] else 1 :]
            words = words[1:] if front == "timeout" else words  # how long
        else:
            break
    return words


def _name(word: str) -> str:
    """A program's name: ``timeout`` for ``/usr/bin/timeout`` and ``timeout.exe``."""
    return re.sub(r"\.(?:exe|cmd|bat|com)$", "", re.split(r"[\\/]", word)[-1].lower())
