"""What a shell command line proves: the commands it is made of, and which of them its exit status
speaks for (ADR-0460).

A finish gate sees one number for a whole command line. When that is 0, the commands it speaks for
have run and ended with 0 themselves. ``a && b`` speaks for both, a list for its last entry (behind
``set -e`` for each) and a pipe for its last stage. ``a || b`` speaks for neither, ``a &`` for
nothing. Behind ``true ||`` nothing runs. A command that is quoted, substituted or written into a
here-document is text here, unless a shell is given it to run: ``bash -c "a"``, ``bash <<E``.

This reads the grammar that ``sh``, ``bash``, ``zsh`` and PowerShell share. Of what it does not
follow, a loop, a condition or a function, it says that the exit status does not speak for it. No
shell is started and nothing is expanded.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterator
from typing import NamedTuple


class Step(NamedTuple):
    """One command of a command line."""

    #: Its words without their quotes, its redirects and what stands in front of it:
    #: ``python a.py`` for ``PYTHONPATH=. timeout 60 python a.py > log``. A file that it reads is
    #: the last one: ``python a.py`` for ``python < a.py`` too.
    words: list[str]
    #: Whether it has run and ended with 0 when the command line has ended with 0.
    proven: bool
    #: The text of its here-document or here-string.
    reads: str = ""
    #: The commands that what it prints goes through: ``tail -5`` for ``a | tail -5``.
    into: tuple[tuple[str, ...], ...] = ()
    #: The files that this ends in, and as ``$x`` the variables: ``x=$(a)``.
    writes: tuple[str, ...] = ()
    #: Whether it may run more than once, or never: in a loop, or in a function.
    again: bool = False
    #: Whether the ``echo`` that ends the line prints what it ended with: ``a; echo "rc=$?"``.
    told: bool = False
    #: Whether a number other than 0 that it prints is this one's own. In ``a && b; echo $?`` nobody
    #: knows whether ``a`` or ``b`` failed, and ``b`` may never have started.
    own: bool = False
    #: Whether it cannot have run: it stands behind ``true ||`` or ``: ||``.
    never: bool = False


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

_REDIRECT = re.compile(r"(?:\d*|\*)(?:<<<|<<-?|<>|<&|<|>>|>&|>\||>)|&>>?")
#: What the word behind a redirect is. Without one it is a word of the command.
_GIVES = {
    "": "word",
    **dict.fromkeys(("<<", "<<-"), "opened"),
    **dict.fromkeys((">", ">>", ">|", "<>", "&>", "&>>"), "output"),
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
        at = at + 1 if literal else _past(text, at)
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
                at = _past(command, at)
            given = _GIVES.get(redirect.lstrip("0123456789"))
            if redirect.endswith(">&") and not re.fullmatch(r"\d*-?", command[start:at]):
                given = "output"  # ``>& a.py``: both streams go to the file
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


def runs_a_shell(command: str) -> bool:
    """Whether a word of ``command`` is a shell, which may run what a here-document holds."""
    return any(_name(word) in SHELLS for step in steps(command) for word in step.words)


def steps(command: str) -> list[Step]:
    """The commands that ``command`` is made of, in order.

    One that cannot be read, for an unfinished quote say, is split at each operator, and none of
    its commands is proven.
    """
    try:
        pieces = [(kind, command[start:end]) for kind, start, end in _pieces(command)]
        texts = iter([text for kind, text in pieces if kind == "text"])  # as they were opened
        given = {"opened": lambda _: next(texts, ""), "string": _bare}
        pending = deque(
            ("script", given[kind](text)) if kind in given else (kind, text)
            for kind, text in pieces
            if kind not in ("text", "end")
        )
        found = _until(pending, None)
    except (IndexError, RecursionError):
        parts = [[_bare(word) for word in part.split()] for part in _OPERATOR.split(command)]
        return [Step(words, False) for part in parts if (words := behind_the_front(part))]
    for i, step in enumerate(found):
        exits = step.words[0] in _EXITS and step.words != ["exec"] and not _fails(step)
        if exits and not step.never:
            if step.words[0] == "exec":
                step = step._replace(words=behind_the_front(step.words[1:]) or step.words)
            return [*found[:i], step, *_unproven(found[i + 1 :])]  # `exit 0; pytest`
    return found


def in_substitutions(command: str) -> list[Step]:
    """The commands in the ``$(...)``, ``<(...)`` and backticks of a command's words, and of a
    here-document whose ending is not quoted."""
    found: list[Step] = []
    given: list[str] = []
    is_text: list[bool] = []  # for each here-document, whether nothing in it is filled in
    try:
        for kind, start, end in _pieces(command):
            word = command[start:end]
            if kind == "opened":
                is_text.append(not set("'\"\\").isdisjoint(word))
            elif kind == "text":
                word = "" if is_text.pop(0) else re.sub("['\"]", " ", word)
            given.append(word)
        for word in given:
            at, quoted = 0, False
            while at < len(word):
                start, opening = at, word[at : at + 2] if word[at] in "$<>" else word[at]
                if opening in (*_SUBSTITUTIONS, "`"):
                    at = _past(word, at)
                    inner = word[start + len(opening) : at - 1]
                    fills = re.match(r"(\w+)=", word)
                    found += _writing(steps(inner), [f"${fills[1]}"] if fills else [])
                    found += in_substitutions(inner)
                elif opening == "\\" or (opening == "'" and not quoted):
                    at = _past(word, at)
                else:
                    at, quoted = at + 1, quoted != (opening == '"')
    except (IndexError, RecursionError):
        pass  # what follows cannot be read
    return found


_Pieces = deque[tuple[str, str]]  # its kind and its text


def _fails(step: Step) -> bool:
    """Whether ``step`` cannot end with 0: ``exit 1``."""
    return bool(re.fullmatch(r"(?:exit|return) [1-9]\d*|false", " ".join(step.words)))


def _cannot_fail(found: list[Step]) -> bool:
    """Whether ``found`` is one ``true`` or ``:``. A bare one can end only with 0."""
    return (
        len(found) == 1
        and found[0].proven
        and not found[0].writes  # a redirect can fail
        and found[0].words in (["true"], [":"])
    )


def _next_is(pending: _Pieces, *operators: str) -> bool:
    return bool(pending) and pending[0][0] == "operator" and pending[0][1] in operators


def _next_is_bare(pending: _Pieces) -> bool:
    """Whether the next command is a ``true`` or ``:`` with nothing in front of it, in a group or
    not. What stands there can fail: ``sudo -n true``."""
    words = (text for kind, text in pending if kind == "word" and text != "{")
    return next(words, "") in ("true", ":")


def _skip_line_ends(pending: _Pieces) -> None:
    """A line may end behind ``&&``, ``||`` and ``|``."""
    while _next_is(pending, "\n"):
        pending.popleft()


def _unproven(found: list[Step]) -> list[Step]:
    return [step._replace(proven=False) for step in found]


def _prints_a_status(entry: list[Step]) -> bool:
    """Whether ``entry`` is an ``echo "rc=$?"`` that nothing takes the text of."""
    return (
        len(entry) == 1
        and entry[0].proven
        and not entry[0].writes
        and entry[0].words[0] == "echo"
        and "$?" in " ".join(entry[0].words[1:])
    )


def _ends_by_its_last(entry: list[Step], kept: list[Step]) -> bool:
    """Whether only the last command of ``entry`` can have ended it with another number than 0, or
    a ``cd`` in front of it, which says so where it fails: ``cd x && a``, ``b | a``."""
    pipes = not any("pipefail" in step.words for step in kept)
    return all(
        (pipes and step.into) or (step.proven and step.words[0] == "cd" and not step.writes)
        for step in entry[:-1]
    )


def _until(pending: _Pieces, closing: tuple[str, str] | None) -> list[Step]:
    """The lists up to ``closing``, which is taken too, and as for the exit status one list."""
    found: list[Step] = []
    while pending:
        found = _unproven(found) + _list(pending, outermost=closing is None)
        if pending and pending.popleft() == closing:
            break
    while pending and pending[0][0] in ("input", "output", "script"):  # `{ a; b; } < file`
        kind, text = pending.popleft()
        if kind == "script":
            found = [step if step.reads else step._replace(reads=text) for step in found]
        elif kind == "output":
            found = _writing(found, [_bare(text)])
        else:  # `while read x; do a; done < file`
            found = [
                step._replace(words=[*step.words, _bare(text)]) if step.words[0] == "read" else step
                for step in found
            ]
    return found


def _writing(found: list[Step], files: list[str]) -> list[Step]:
    return [step._replace(writes=(*step.writes, *files)) for step in found]


def _list(pending: _Pieces, *, outermost: bool) -> list[Step]:
    """``a; b``. Its exit status is its last entry's, and ``a &`` has none. Behind ``set -e`` the
    shell ends where a command fails, but goes on behind ``a && b``, and in ``(set -e; a; b) && c``
    it does not listen."""
    found: list[Step] = []
    kept: list[Step] = []  # proven whatever comes next
    before: list[Step] = []  # the entry in front, by its own exit status
    stops = False
    while pending and not _next_is(pending, ")") and pending[0] not in _ENDS:
        if pending[0][1].strip(";\n") == "":
            pending.popleft()
            continue
        one, entry = _and_or(pending)
        if _next_is(pending, "&"):
            pending.popleft()
            one, entry = False, _unproven(entry)
        found = kept + entry
        if outermost and _prints_a_status(entry):
            own = _ends_by_its_last(before, kept)
            for at, step in enumerate(before, len(kept) - len(before)):
                last = at == len(kept) - 1
                found[at] = found[at]._replace(told=step.proven, own=step.proven and last and own)
        kept += entry if one and stops else _unproven(entry)
        before = entry
        if outermost and one and entry[-1].words[0] == "set":
            stops = _stops(entry[-1].words)
    return found


def _and_or(pending: _Pieces) -> tuple[bool, list[Step]]:
    """Whether it is only one pipe, and its commands. ``a && b`` needs both sides. With ``a || b``
    nobody knows which side it was, unless the other one cannot end with 0: ``a || exit 1``. Or
    unless ``a`` cannot fail: behind ``true ||`` nothing runs."""
    group = pending[0] == ("word", "{")  # it may end with such a list: `{ a; b && c; }`
    bare, found = _next_is_bare(pending), _pipe(pending)
    one = bool(found) and not group
    # Whether the list up to here ends with 0, whatever happens in it.
    sure = bare and _cannot_fail(found)
    while _next_is(pending, "&&", "||"):
        one = False
        either = pending.popleft()[1] == "||"
        bare, other = _next_is_bare(pending), _pipe(pending)
        if either and not any(step.proven and _fails(step) for step in other):
            found = _unproven(found)
        if either and sure:
            other = [step._replace(never=True) for step in other]
        else:
            sure = bare and _cannot_fail(other) and (either or sure)
        found += _unproven(other) if either else other
    return one, found


def _pipe(pending: _Pieces) -> list[Step]:
    """``a | b``. Its exit status is its last stage's, and ``!`` turns it round."""
    _skip_line_ends(pending)
    turned = bool(pending) and pending[0] == ("word", "!")
    if turned:
        pending.popleft()
    stages = [_command(pending)]
    while _next_is(pending, "|", "|&"):
        pending.popleft()
        given, found = stages[-1], _command(pending)
        if len(given) == len(found) == 1:
            (program, *files), words = given[0].words, found[0].words
            shell, text = _runs_what_it_reads(words), printed(given[0])
            one_file = _name(program) == "cat" and len(files) == 1 and not text
            if shell and text:  # as in `bash <<E`
                found += _writing(_run_by_a_shell(words, text), list(found[0].writes))
            elif text and _name(words[0]) == "tee":  # `cat <<E | tee x | bash`
                found = [found[0]._replace(reads=text)]
            elif one_file and (shell or _name(words[0]) in _READERS):  # as in `bash < a.sh`
                found = [found[0]._replace(words=_read_from(words, files))]
        stages.append(found)
    whole: list[Step] = []
    into: tuple[tuple[str, ...], ...] = ()
    writes: list[str] = []
    for stage in reversed(stages):
        given = [step._replace(into=step.into + into) for step in stage]
        whole = _writing(given if stage is stages[-1] else _unproven(given), writes) + whole
        into = tuple(tuple(step.words) for step in stage) + into
        writes = [file for step in stage for file in step.writes] + writes
    return _unproven(whole) if turned else whole


def printed(step: Step) -> str:
    """The text that ``echo a`` or ``cat <<E`` hands on, if it can be told."""
    program, words = _name(step.words[0]), step.words[1:]
    if program == "echo":
        return " ".join(word for word in words if not re.fullmatch("-[neE]+", word))
    return step.reads if program == "tee" or (program == "cat" and words in ([], ["-"])) else ""


def _command(pending: _Pieces) -> list[Step]:
    """One command, a subshell or a compound command."""
    _skip_line_ends(pending)
    if _next_is(pending, "("):
        pending.popleft()
        return _until(pending, ("operator", ")"))
    if pending and pending[0][0] == "word" and pending[0][1] in _COMPOUNDS:
        return _compound(pending)
    given: dict[str, list[str]] = {"word": [], "input": [], "output": []}
    words = given["word"]
    script: str | None = None
    while pending and (pending[0][0] != "operator" or (words and _next_is(pending, "("))):
        kind, text = pending.popleft()
        if kind == "script":
            script = text
            continue
        if kind != "operator":
            given[kind].append(_bare(text))
            continue
        _until(pending, ("operator", ")"))
        if pending and pending[0] == ("word", "{"):  # `f() { ...; }`
            return _repeated(_compound(pending))
    words = behind_the_front(words)
    if words[1:] and _name(words[0]) in _POWERSHELLS:
        return _writing(_run_by_powershell(words[1:]), given["output"])
    if words and _name(words[0]) in SHELLS:
        for i, option in enumerate(words[:-1]):
            if re.fullmatch(r"-\w*c", option):  # `bash -lc "a; b"`
                return _writing(_run_by_a_shell(words[: i + 1], words[i + 1]), given["output"])
    found = [Step(_read_from(words, given["input"]), True, script or "")] if words else []
    if script and _runs_what_it_reads(words):
        found += _run_by_a_shell(words, script)
    return _writing(found, given["output"])


def _run_by_a_shell(words: list[str], line: str) -> list[Step]:
    """The commands of ``line``, which the shell ``words`` runs: ``bash -e`` as if by ``set -e``. In
    ``bash -c "a; echo $?"`` the shell around it fills in the number, before ``a`` has run."""
    found = steps("set -e\n" + line)[1:] if _stops(words) else steps(line)
    return [step._replace(told=False) for step in found]


def _run_by_powershell(words: list[str]) -> list[Step]:
    """All that follows the options is one line, with or without ``-Command`` or ``-File``."""
    at = 0
    while at < len(words) and words[at].startswith("-"):
        at += 2 if _POWERSHELL_VALUES.fullmatch(words[at].lower()) else 1
    return [step._replace(told=False) for step in steps(" ".join(words[at:]))]


def _stops(words: list[str]) -> bool:
    """Whether ``set -eu`` or ``bash -o errexit`` ends a shell where one of its commands fails."""
    return bool(re.search(r" -\w*e| -o errexit", " ".join(words)))


def _read_from(words: list[str], files: list[str]) -> list[str]:
    """``words`` with the files that the command reads: ``python a.py`` for ``python - < a.py``
    too. What an interpreter is given behind a ``-`` stands for its arguments alone. ``cp``,
    ``install``, ``ln`` and ``mv`` read nothing from there: ``cp a b < /dev/null`` writes b."""
    if files and _name(words[0]) in ("cp", "install", "ln", "mv"):
        return words
    if files and _name(words[0]) in _READERS and "-" in words:
        at = words.index("-")
        return [*words[:at], files[-1], *words[at + 1 :]]
    return [*words, *files]


def _runs_what_it_reads(words: list[str]) -> bool:
    """Whether ``words`` is a shell that is given no script: ``bash``, ``bash -s arg``."""
    if not words or _name(words[0]) not in SHELLS - _POWERSHELLS:
        return False
    at = 1
    while at < len(words) and re.match(r"[-+]\w|--\w", words[at]):
        if checks := re.fullmatch(r"-\w*[ns]\w*", words[at]):  # `bash -n` runs nothing
            return "n" not in checks[0]
        at += 2 if re.fullmatch(r"[-+]\w*[oO]", words[at]) else 1  # `-eo pipefail`
    return words[at:] in ([], ["-"], ["/dev/stdin"])


def _compound(pending: _Pieces) -> list[Step]:
    """``{ a; b; }`` is a list. Which commands of a loop or a condition ran, nobody knows."""
    opening = pending.popleft()[1]
    while opening in ("case", "for", "select") and pending and pending[0][0] == "word":
        if pending[0] in _ENDS:
            break
        pending.popleft()  # what it goes through
    found = _until(pending, ("word", _COMPOUNDS[opening]))
    if opening in ("case", "if"):
        return _unproven(found)
    return found if opening == "{" else _repeated(found)


def _repeated(found: list[Step]) -> list[Step]:
    return [step._replace(proven=False, again=True) for step in found]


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
