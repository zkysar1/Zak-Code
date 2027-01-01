"""The Recipe Cursor (Slice 2): a verify-before-finish gate for create-and-run tasks.

A weak local model writes a file, claims success, and ends the turn over code it never
actually ran (or that is broken) — failures #2 (incoherent plan) and #5 (broken final
state). The cursor makes the HARNESS, not the model, own "done": once the model has
written a **runnable script** this turn (a file whose extension maps to a known interpreter
— ``.py``/``.js``/``.ts``/``.sh``/``.rb``/``.ps1``/... see :data:`_INTERPRETER_BY_EXT`),
the turn may not end ``completed`` until the model has RUN that file successfully (a
``bash``/``powershell`` result with no error whose command actually *executes* the written
file — run by an interpreter or directly, not merely ``echo``/``cat``-ing it; see
:mod:`zakcode.agent.shell`). If it cannot get there within ``attempt_cap`` nudges, the turn
ends gracefully as ``recipe_stalled`` rather than deadlocking or claiming a false success.

The gate is **always on and self-arms from the observed write** — it is not a feature flag.
A turn that writes no runnable script is wholly unaffected (``needs_verification`` stays
False), so "always on" costs nothing on non-create-and-run turns.

Pure per-turn state: the loop creates one cursor per turn, feeds it each iteration's
``(calls, results)`` via :meth:`observe`, and consults :meth:`needs_verification` at the
turn's natural completion point. No provider/transport/vendor knowledge — the *model*
performs the run (so the correct interpreter, e.g. ``py``, is used via the workspace
rules), and the harness only enforces that a real run happened.
"""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import importlib.util
import itertools
import os
import posixpath
import re
import shlex
import shutil
import stat
import sys
import time
from collections.abc import Callable, Collection, Iterable, Iterator
from functools import cache, partial
from typing import NamedTuple

from zakcode.agent.shell import (
    SHELLS,
    Step,
    behind_the_front,
    in_substitutions,
    printed,
    runs_a_shell,
    steps,
    without_texts,
)
from zakcode.messages import ToolResultBlock
from zakcode.providers.base import ToolCall

#: Both spellings: a session resumed from before ADR-0190 carries ``write_file`` blocks.
_WRITE_TOOLS = {"Write", "Edit", "write_file", "edit_file"}
_RUN_TOOLS = {"Bash", "powershell", "bash"}

# Programs that actually EXECUTE a script (vs. merely naming it). Used to require a real
# run before the gate is satisfied, so ``echo``/``cat``/``ls``/``rm <file>`` no longer
# count. Cross-shell, structural names — not a vendor branch.
# INVARIANT: every bare interpreter that :func:`resolve_run_command` can emit as a command
# HEAD must appear here, or a successful harness/model run would not be credited (the gate
# would falsely stall). I.e. ``_INTERPRETERS`` must be a superset of the head-position
# executables in :data:`_INTERPRETER_BY_EXT` (``deno`` is the lone exception — it runs via
# the ``deno run`` subcommand, so ``deno`` is the head and ``run`` is just a body token).
_INTERPRETERS = {
    "py",
    "python",
    "python2",
    "python3",
    "node",
    "deno",
    "bun",
    "tsx",
    "ts-node",
    "ruby",
    "bash",
    "sh",
    "zsh",
    "pwsh",
    "powershell",
}
#: Package runners that execute via a ``run`` subcommand (e.g. ``uv run app.py``).
_RUNNERS = {"uv", "poetry", "pdm", "hatch", "rye", "pipenv"}
#: Runnable script extensions → the interpreters (in preference order) that execute them.
#: A successful write/edit of a file with one of these extensions ARMS the verify gate, and
#: the harness-issued run uses the first interpreter present on PATH. Generalizes the gate
#: beyond Python; an extension with no available interpreter simply falls back to nudging.
_INTERPRETER_BY_EXT: dict[str, tuple[str, ...]] = {
    ".py": ("py", "python3", "python"),
    ".js": ("node",),
    ".mjs": ("node",),
    ".cjs": ("node",),
    ".ts": ("deno", "bun", "tsx", "ts-node"),
    ".sh": ("bash", "sh"),
    ".bash": ("bash", "sh"),
    ".rb": ("ruby",),
    ".ps1": ("pwsh", "powershell"),
}
#: Shell tokens that separate one command from the next; matching is per-segment so an
#: interpreter in one segment never blesses a filename merely named in another.
_SEGMENT_SEPARATORS = {"&&", "||", ";", "|", "&", "\n"}
#: Windows executable suffixes stripped from a command's head before the interpreter check,
#: so a Windows invocation (``python.exe x.py``, ``node.cmd x.js``, and the very common
#: ``sys.executable`` form) is recognized as a real run — not just the bare ``python``/``py``.
_EXE_SUFFIXES = (".exe", ".cmd", ".bat", ".com")

# Conservative acceptance extraction (Slice 2b-C): a stated expected-output literal in
# the request, captured only when unambiguous so a wrong guess can never over-gate.
# The gap between the cue verb and the opening quote may not cross clause punctuation: in
# "outputs YAML, registered under the name `yaml`" the verb's object is YAML and the quoted
# word belongs to the next clause -- a NAME, not stdout. Measured 2026-09-13 (ADR-0166): that
# extraction discredited every green suite run on the task, so the harness verified the
# library module itself on every run, and the import-form verify (which prints nothing) could
# never contain the literal and stalled the turn at the attempt cap.
_ACCEPT_RE = re.compile(
    r"(?:prints?|outputs?|displays?|says?|should\s+(?:print|output|say|return))"
    r"[^`\"'\n,.;:]{0,40}"
    r"(?:`([^`\n]{1,200})`"
    r"|\"([^\"\n]{1,200})\""
    r"|'([^'\n]{1,200})'"
    r"|“([^”\n]{1,200})”)",
    re.IGNORECASE,
)
# A value that looks like a single ``name.ext`` filename token (e.g. ``result.csv``,
# ``data.xml``) is almost never an expected-stdout literal, so it is rejected. The
# extension must be ALPHABETIC so genuine numeric outputs like ``3.14`` / ``v1.2`` (whose
# "extension" is digits) are NOT mistaken for filenames. Generic by design — it replaces a
# hand-maintained extension allowlist that silently missed ``.csv``/``.xml``/``.log``/...
_FILENAME_RE = re.compile(r"^\S+\.[A-Za-z]{1,8}$")
# A CLI OPTION FLAG (``-v``, ``--top N``, ``--help``) is a usage/synopsis token, never an
# expected-stdout literal — but it reads like one when a request says e.g. "Print the top 10
# ... Support a `--top N` flag". A leading ``-`` followed by a LETTER is the flag shape; a
# leading ``-`` then a DIGIT is kept, so a genuine negative-number output (``-5``, ``-3.14``)
# is NOT mistaken for a flag. (Generic, like the filename guard — not a hardcoded blocklist.)
_CLI_FLAG_RE = re.compile(r"^--?[A-Za-z]")
# A FORMAT TEMPLATE reads like an expected-output literal but describes the SHAPE of many
# lines, not one exact stdout string: 'prints the top words as "word count" lines'. The tell
# is around the quote, not inside it — a template lead-in right before it ("as", "like", "in
# the form", ...) or a plural/format noun right after it ("lines", "pairs", "rows", "format",
# ...). Either rejects the candidate. Measured 2026-09-05 on a served workspace's model: the
# wordstats request extracted `word count`, which no run could ever print, so the gate re-ran
# the file to the attempt cap and stalled a fully green turn (ADR-0114).
_TEMPLATE_LEAD_RE = re.compile(
    r"(?:\b(?:as|like|such\s+as|formatted\s+as|of\s+the\s+form|in\s+the\s+form(?:\s+of)?"
    r"|following\s+the\s+pattern|shaped\s+like)|e\.g\.)\s*$",
    re.IGNORECASE,
)
# A NAMING lead right before the quote ("the plugin named `yaml`", "under the name `x`",
# "called `foo`") introduces an identifier, never the program's stdout.
_NAMING_LEAD_RE = re.compile(r"\b(?:names?|named|called|titled)\s*$", re.IGNORECASE)
_TEMPLATE_TAIL_RE = re.compile(
    r"^\s*(?:lines?|rows?|pairs?|entries|entry|records?|columns?|fields?|tuples?|blocks?"
    r"|format|style|template|pattern)\b",
    re.IGNORECASE,
)


def extract_acceptance(user_text: str) -> str | None:
    """Conservatively extract a stated expected-output literal from the request.

    Returns the string the program should print, or ``None`` when the request does not
    clearly and unambiguously state one (the common case -> exit-0-only verification).
    High precision by design: any ambiguity (no match, more than one distinct candidate,
    a path/filename-looking literal, a format template, multi-line, or over-long) returns
    ``None`` so a wrong extraction can never trap the turn in an unsatisfiable acceptance
    check.
    """
    candidates: list[str] = []
    for m in _ACCEPT_RE.finditer(user_text):
        group = next((i for i in range(1, _ACCEPT_RE.groups + 1) if m.group(i) is not None), None)
        if group is None:
            continue
        # The text between the cue verb and the opening quote, and what follows the closing
        # quote: a template lead-in or a format noun means the literal is a shape, not an output.
        lead = user_text[m.start() : m.start(group) - 1]
        tail = user_text[m.end(group) + 1 : m.end(group) + 25]
        if (
            _TEMPLATE_LEAD_RE.search(lead)
            or _NAMING_LEAD_RE.search(lead)
            or _TEMPLATE_TAIL_RE.match(tail)
        ):
            continue
        candidates.append(m.group(group))
    distinct = list(dict.fromkeys(candidates))
    if len(distinct) != 1:
        return None
    value = distinct[0].strip()
    if not value or len(value) > 200 or "\n" in value:
        return None
    if "/" in value or "\\" in value or _FILENAME_RE.match(value):
        return None
    if _CLI_FLAG_RE.match(value):  # a CLI option flag (e.g. `--top N`, `-v`), not expected stdout
        return None
    return value


def _basename_any(token: str) -> str:
    """Last path component of ``token``, splitting on BOTH separators (``/`` and ``\\``).

    Quotes are stripped first, and both separators are honored so a Windows or POSIX
    path resolves to the same basename regardless of the OS the harness runs on.
    """
    token = token.strip().strip("'\"")
    return re.split(r"[\\/]", token)[-1]


def _interpreter_name(token: str) -> str:
    """The command head normalized for the interpreter check: basename, lowercased, and
    with a trailing Windows executable suffix (``.exe``/``.cmd``/``.bat``/``.com``) removed.

    This is why ``C:\\...\\python.exe x.py`` (the ``sys.executable`` form weak models emit
    on Windows) counts as a real run of ``x.py`` exactly like bare ``python x.py``.
    """
    name = _basename_any(token).lower()
    for suffix in _EXE_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _tokenize(command: str) -> list[str]:
    """Split a shell command into tokens, tolerant of quotes and Windows backslashes.

    Uses ``shlex`` in non-POSIX mode so quoted paths with spaces stay one token and
    backslashes are not treated as escapes; falls back to a plain whitespace split if
    the command has unbalanced quotes (``shlex`` would raise).
    """
    try:
        return shlex.split(command, posix=False)
    except ValueError:
        return command.split()


def _segments(command: str) -> list[list[str]]:
    """Split a command into execution segments at shell separators (``&&``/``|``/``;``/...).

    Token matching is per-segment so an interpreter (or a test runner) in one segment never
    blesses a token that lives in another.
    """
    segments: list[list[str]] = [[]]
    for tok in _tokenize(command):
        if tok in _SEGMENT_SEPARATORS:
            segments.append([])
        else:
            segments[-1].append(tok)
    return segments


#: A here-document's opening, ``<<EOF`` / ``<<-'EOF'``; ``<<<`` (a here-string) has no body.
_HEREDOC_RE = re.compile(r"<<(-?)[ \t]*[\\'\"]?([A-Za-z_]\w*)['\"]?")


def _statements(command: str) -> list[str]:
    """The commands of a shell script: split at each line end and ``;`` that is shell syntax.

    :func:`_segments` sees neither: a line end is plain whitespace to ``shlex``, and
    ``touch a.py; python a.py`` keeps its ``;`` glued to ``a.py``. Text in quotes, in a comment
    or in a here-document's body is data, so it never becomes a command here.
    """
    statements = [""]
    bodies: list[tuple[str, str]] = []  # here-documents opened on this line: (dash, end word)
    quote = ""
    i = 0
    while i < len(command):
        char = command[i]
        pair = command[i : i + 2]
        if char == "\\" and quote != "'":
            statements[-1] += " " if pair == "\\\n" else pair
            i += 2
            continue
        if quote:
            quote = "" if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char == "#" and (not statements[-1] or statements[-1][-1].isspace()):
            end = command.find("\n", i)
            i = len(command) if end < 0 else end
            continue
        elif command.startswith("<<<", i):
            statements[-1] += "<<<"
            i += 3
            continue
        elif opening := _HEREDOC_RE.match(command, i):
            bodies.append((opening[1], opening[2]))
            statements[-1] += opening[0]
            i = opening.end()
            continue
        elif char in ";\n":
            statements.append("")
            i += 1
            while char == "\n" and bodies and i < len(command):
                line, _, _ = command[i:].partition("\n")
                i += len(line) + 1
                dash, word = bodies[0]
                if (line.lstrip("\t") if dash else line) == word:
                    bodies.pop(0)
            continue
        statements[-1] += char
        i += 1
    return [s.strip() for s in statements if s.strip()]


def _counted_parts(statements: list[str]) -> list[str]:
    """The parts of a successful command in which a run counts.

    That is the last statement, whose exit status is the command's own, and whatever a ``&`` puts
    in the background: the shell cannot say how that ends, and a server left running is no
    failure. A run before the last statement may have failed unseen (ADR-0455).
    """
    parts: list[str] = []
    rest: list[str] = []
    for statement in statements:
        rest = []
        for token in _tokenize(statement):
            if token == "&":
                parts.append(" ".join(rest))
                rest = []
            else:
                rest.append(token)
    return [*parts, " ".join(rest)]


#: Commands that only read, move or write the files they name. Any other command that names a
#: script may run it: ``timeout 60 python3 x.py``, ``bash -c "./x.sh"``, ``nohup ./x.sh``.
_NAMES_ONLY = {
    "cat",
    "cd",
    "chmod",
    "cp",
    "cut",
    "diff",
    "dos2unix",
    "du",
    "echo",
    "file",
    "git",
    "grep",
    "head",
    "less",
    "ln",
    "ls",
    "md5sum",
    "mkdir",
    "more",
    "mv",
    "nl",
    "printf",
    "pwd",
    "rg",
    "rm",
    "sed",
    "sha256sum",
    "sort",
    "stat",
    "tail",
    "tee",
    "test",
    "touch",
    "tr",
    "wc",
    "[",
}


def _may_run(statement: str, base: str) -> list[list[str]]:
    """The segments of ``statement`` that may run ``base``: in doubt, one does (ADR-0455)."""
    named = re.compile(rf"(?<![\w.-]){re.escape(base)}(?![\w.-])")
    segments = [seg for seg in _segments(statement) if seg]
    # ``cat x.sh | bash``, ``ls x.sh | xargs bash``: what runs it does not name it.
    piped = "|" in _tokenize(statement) and any(map(_may_run_what_it_reads, segments))
    found = []
    for seg in segments:
        text = " ".join(seg)
        only_named = (
            (_interpreter_name(seg[0]) in _NAMES_ONLY or seg[0].startswith(">"))
            and "$(" not in text
            and "`" not in text
            and not piped
        )
        if _executed_targets(text, {base}) or (named.search(text) and not only_named):
            found.append(seg)
    return found


def _may_run_what_it_reads(seg: list[str]) -> bool:
    """Whether a stage of a pipe may run a script that a stage before it names: an interpreter does,
    and ``xargs`` with any program but one that is known to run none."""
    words = behind_the_front(seg)
    if words and _program(words[0]) == "xargs":
        words = _behind_xargs(words)
        given = behind_the_front(words)  # of `xargs env` nothing: it runs what it reads
        return bool(words) and not (given and _tool(given) in _HANDLERS)
    return bool(words) and _program(words[0]) in _INTERPRETERS


#: These run a command with what they read or find: ``ls | xargs sh``, ``find . -exec sh {} +``.
_XARGS = ("find", "xargs")


def _behind_xargs(words: list[str]) -> list[str]:
    """The command that ``xargs``, or ``find -exec``, is given to run."""
    while (inner := behind_the_front(words)) and (program := _program(inner[0])) in _XARGS:
        at = 1
        while at < len(inner) and (
            inner[at - 1] not in ("-exec", "-execdir", "-ok")
            if program == "find"
            else inner[at].startswith("-")
        ):
            takes = program == "xargs" and inner[at] in ("-I", "-L", "-P", "-a", "-d", "-n", "-s")
            at += 2 if takes else 1
        words = inner[at:]
    return words


#: Programs that run what they find in a file that no word names.
_LOOKS_FOR = {
    "git": ("commit-msg", "pre-commit", "pre-push"),
    "just": ("justfile",),
    "make": ("GNUmakefile", "Makefile", "makefile"),
}
#: These run the command that ``package.json`` gives a name: ``npm run x``.
_SCRIPT_RUNNERS = frozenset({"bun", "npm", "pnpm", "yarn"})
#: What JSON, TOML and YAML give a name: ``"x": "./a.sh"``, ``x = "./a.sh"``, ``run: ./a.sh``.
_NAMED = re.compile(
    r"""(?<![\w.:-])([\w.-]++(?::[\w.-]++)*+)(?:["'][ \t]*:[ \t]*|:[ \t]+|["']?[ \t]+=[ \t]+)"""
    r"""(?:"([^"\n]+)"|'([^'\n]+)'|([^\s"'{\[|][^\n]*))"""
)
#: What gives a variable its value: ``for f in *.sh``, ``f=./a.sh``.
_FILLS = re.compile(r"\b(?:for|select) +(\w+) +in\b(.*)|\b(\w+)=(\"[^\"]*\"|\$\(.*|\S+)")
#: The names in a word: what a path ends in, patterns, and as ``$f`` the variables.
_NAMES = re.compile(r"\$\w+|[^\s\"'`$(){}<>|;&=/\\]++(?!/|\\[^nrt])")
_IN_BRACES = re.compile(r"\$\{(\w+)[^}]*\}")


def _names(words: Iterable[str]) -> set[str]:
    return {name for word in words for name in _NAMES.findall(_IN_BRACES.sub(r"$\1", word))}


#: What a text in Python, Node, Ruby, Rust and so on holds that starts programs,
_STARTS = re.compile(
    r"subprocess|child_process|popen|exec|spawn|\bsystem\b|\b(?:call|check_\w+|run|worker)\("
    r"|runpy|(?:%x|\bqx)[({\[/]|command::new|processbuilder",
    re.IGNORECASE,
)
#: and what stands there for an interpreter: ``[sys.executable, "a.py"]``, but not where that only
#: checks a file: ``[sys.executable, "-m", "py_compile", "a.py"]``.
_ITS_OWN = re.compile(
    r"sys\.executable(?!\W+m\W+(?:ast|compileall|pip|py_compile|tabnanny)\b)"
    r"|\bexecPath\b(?!\W+(?:c|check)\b)|\brunpy\b|(?<!\.)\bexec(?:file)?\((?![\s\"'`)])"
    r"|\bfork\((?!\))|\bnew\s+Worker\("
)
#: A line in such a text that only prints.
_PRINTS = re.compile(r"\s*(?:console\.\w+|print|puts|say)\b")


def _started_in(text: str) -> set[str]:
    """The names in a text in another language than the shell's that starts programs: it says how to
    start one, and names an interpreter or ``./x``. The script's name may stand lines away from the
    start: ``s = "a.sh"``, then ``run(["bash", s])``. A line that only prints names none."""
    if not _STARTS.search(text):
        return set()
    lines = [line for line in text.splitlines() if _STARTS.search(line) or not _PRINTS.match(line)]
    names = _names(lines)
    starts = any("./" in line or _ITS_OWN.search(line) for line in lines)
    return names if starts or not _INTERPRETERS.isdisjoint(names) else set()


def _in_full(names: set[str]) -> set[str]:
    """``names`` without the patterns and the variables."""
    return {name for name in names if set("$*?[").isdisjoint(name)}


def _may_run_of(words: list[str], targets: set[str]) -> set[str]:
    """The names of what a command may run: ``go`` for ``bash go``, for ``bash <(cat go)`` and, as
    nobody knows ``strace``, for ``strace ./go``. ``Makefile`` for ``make``. As ``git`` can start
    what it is given, ``go`` for ``git submodule foreach ./go``, but not for ``git add go``."""
    program = _tool(words)
    if program == "eval":
        lines = steps(" ".join(words[1:]))
        return {name for step in lines for name in _may_run_of(step.words, targets)}
    if _program(words[0]) in _XARGS:  # `find . -name '*.sh' -exec sh {} +`, `xargs sh < a.txt`
        return _may_run_from(words, _names(words))
    words = [_IN_BRACES.sub(r"$\1", word) for word in words]
    ran, sure = _run_by(words, targets | set(map(_basename_any, words)))
    if program not in _HANDLERS | SHELLS:  # `python3 -c "…"`
        ran |= {name for word in words for name in _started_in(word)}
    if _can_start(words):
        ran |= {w for w in words if w.startswith(("./", ".\\")) or program in _START_IN_TEXT}
    if not sure:
        ran |= {*words}
    elif not _is_known(program):
        ran |= _in_full(_names(word for word in words if {".", "/"} & set(word)))
    scripts = words[1:] if program in _SCRIPT_RUNNERS else ()
    return _names(ran).union(_LOOKS_FOR.get(program, ()), map("package.json {}".format, scripts))


def _may_run_from(words: list[str], names: set[str]) -> set[str]:
    """Which of ``names`` a command may run that reads them: ``bash``, ``xargs -n 1 bash``, and in
    doubt a program that nobody knows, such as the ``$line`` of a loop."""
    program = _tool(words)
    if _program(words[0]) in _XARGS:
        inner = _behind_xargs(words)
        given = behind_the_front(inner)
        with_it = {name: [*(word.replace("{}", name) for word in given), name] for name in names}
        return {name for name in names if inner and name in _may_run_of(with_it[name], {name})}
    if program in _INTERPRETERS | SHELLS:
        options, script = _behind_options(words[1:])
        if any(map(_CHECK_OPTIONS["sh"].fullmatch, options)):
            return set()
        return names if not script or script[0].startswith("/dev/") else set()
    if program in _START_IN_TEXT and _can_start(words):
        return names
    return set() if _is_known(program) else _in_full(names)


def _goes_to(step: Step) -> set[str]:
    """The files, and as ``$x`` the variables, in which what a step prints or reads ends."""
    places = {*step.writes}
    for words in (step.words, *step.into[:_PIPE_LENGTH]):
        program, *rest = _behind_xargs([*words]) or words  # `ls *.sh | xargs -I{} cp {} b`
        program = _program(program)
        given = [word for word in rest if not word.startswith("-")]
        if program == "tee":
            places.update(given)
        elif program in ("mapfile", "read", "readarray"):
            places.update(f"${name}" for name in given)
        elif program in _LAST_IS_NEW:
            places.update(given[-1:])
    return set(map(_basename_any, places)) - {"", ".", ".."}


#: These make another file, or another name, of the ones that they are given. A script that any
#: other program is given (``install a.sh b``) is asked about anyway.
_LAST_IS_NEW = ("cp", "ln", "mv")
#: No name is followed through a longer pipe: each stage would be held against each other one.
_PIPE_LENGTH = 20


def _may_have_run(command: str, targets: set[str]) -> set[str]:
    """Which of ``targets`` (basenames) a command runs, or may run though no word of it says so.

    A file or a variable that the command fills stands for the names in what fills it, and for what
    a text runs that goes there: ``cp a.sh b; ./b``, ``for f in *.sh; do sh $f; done``,
    ``echo ./a.sh > go; sh go``. What goes through a pipe does too: ``ls *.sh | xargs -n 1 sh``.
    """
    found = steps(command) + in_substitutions(command)
    held: dict[str, set[str]] = {}
    texts = dict.fromkeys([command, *(printed(step) or step.reads for step in found)])
    for line in (line for text in texts for line in _statements(text)):
        for match in _FILLS.finditer(line):
            held.setdefault(f"${match[1] or match[3]}", set()).update(
                _names([match[2] or match[4] or ""])  # `for f in ; do` holds nothing
            )

    @cache  # each command of a loop reads the same text
    def run_by(read: Callable[[str], list[Step]], text: str) -> set[str]:
        return {name for step in read(text) for name in _may_run_of(step.words, targets)}

    ran: set[str] = set()
    for step in found:
        ran |= _may_run_of(step.words, targets)
        text = printed(step) or step.reads
        names = _names(step.words) | run_by(steps, text) | run_by(in_substitutions, step.reads)
        names |= _started_in(text)
        if step.reads:
            ran |= _may_run_from(step.words, names)
        for words in step.into[:_PIPE_LENGTH]:
            ran |= _may_run_from([*words], names)
        for place in (places := _goes_to(step)):
            held.setdefault(place, set()).update(names)
        for match in _NAMED.finditer(text) if places else ():
            named = run_by(steps, match[2] or match[3] or match[4])
            for place in places if named else ():
                held.setdefault(f"{place} {match[1]}", set()).update(named)
                held[place] |= named
    new = ran
    while new:
        places = {place for name in new for place in _matching(name, held)}
        new = {name for place in places for name in held[place]} - ran
        ran = ran | new
    return {base for name in ran for base in _matching(name, targets)}


def _matching(name: str, among: Collection[str]) -> Collection[str]:
    """Which files ``name`` stands for, itself or as a pattern."""
    if set("*?[").isdisjoint(name):
        return [name] if name in among else []
    return fnmatch.filter(among, name)


def _never_started(statements: list[str], base: str, output: str, exit_code: int | None) -> bool:
    """Whether it is proven that a command which names a run of ``base`` did not start it.

    One shape proves it: the command ended with 127, that code can only be the one attempt's own,
    the shell says that it did not find the attempt's program, and it is not found here either. A
    script that starts another program can print the shell's words and pass on its exit code, so
    neither is enough alone. Whatever is less clear may have run (ADR-0455).
    """
    tries = [seg for statement in statements for seg in _may_run(statement, base)]
    if exit_code != 127 or len(tries) != 1 or not _may_run(statements[-1], base):
        return False
    if {"|", "||", "&"} & set(_tokenize(statements[-1])):
        return False
    if _LOOKS_ELSEWHERE.search("\n".join(statements)):
        return False  # the program may be where the harness does not look
    head = tries[0][0].strip("'\"")
    if ("/" in head and not os.path.isabs(head)) or shutil.which(head) is not None:
        return False
    return bool(
        re.search(
            rf": (?:line )?\d+: {re.escape(head)}: (?:command not found|not found|No such file)",
            output,
        )
    )


#: What changes where a shell looks for programs: a ``PATH`` of its own, and a file or a text whose
#: commands the shell runs itself, ``. .venv/bin/activate``.
_LOOKS_ELSEWHERE = re.compile(
    r"\bPATH\+?=|(?:^|[;&|({]|\b(?:do|else|if|then)\b)[ \t]*(?:\.|source|eval|hash)\s", re.MULTILINE
)
#: What :func:`zakcode.background.output_tail` puts above the end of a long output.
_LEFT_OUT = re.compile(r"\[\.\.\. \d+ earlier chars omitted;")
#: Words of a shell or an interpreter that did not find what it should start.
_NOT_FOUND = re.compile(
    r"not found|: No such file or directory|can't open file|No module named|Cannot find module"
    r"|is not recognized as",
    re.IGNORECASE,
)


#: How a text ends that an uncaught error ended: Python's, which ``| head`` may have cut off before
#: it says what it is and of which ``| tail -1`` leaves no more than that, and Node's.
_ENDS_IN_AN_ERROR = re.compile(
    r"^(?:Traceback \(most recent call last\):| +File \".*\", line \d+.*)\n"
    r"(?:[ \t].*\n)*(?:\S.*\n)?\Z"
    r"|^[\w.]*(?:Error|Exception|Interrupt)(?::.*)?\n\Z|^Node\.js v[\d.]+\n\Z",
    re.MULTILINE,
)


#: A line that only gives an exit code: ``RC=0``, ``== exit code: 1 ==``. The group is what stands
#: in front of the number.
_ONLY_A_CODE = re.compile(
    r"[^\w:]*[\w =-]{0,60}?((?:rc|exit|code|status)\w{0,20}\s*[=: ]\s*)-?\d+[^\w:]*",
    re.IGNORECASE,
)
#: The error of a script whose reader has closed the pipe, on Linux and on Windows.
_PIPE_CLOSED = re.compile(r"BrokenPipeError\b.*|OSError: \[Errno 22\] Invalid argument")
#: What hands on the exit code of a script that is not the last of its line.
_KEEPS_A_CODE = re.compile(r"(?i:pipestatus|pipefail)|(?:^|[;&|\n({])[ \t]*\w+=\$\?")


def _uncaught(command: str, output: str) -> str:
    """The uncaught error that the ``output`` of a command ends in, with its frames, or nothing.

    Lines behind it that only give an exit code are passed over, as many as the command prints, if
    it prints them in these words and unless one may be the script's. Another such line is the
    script's own, which then went on.
    A pipe that its reader has closed is no error of the script: ``python a.py | head -3``.
    """
    lines = _EXIT_CODE_LINE.sub("", output).rstrip().splitlines()
    prints = re.sub(r"%[ds]", "$?", re.sub(r"[\s\"'\\]", "", command))  # `rc=$?`, as in `rc=%s`
    for _ in range(0 if _KEEPS_A_CODE.search(command) else command.count("$?")):
        code = _ONLY_A_CODE.fullmatch(lines[-1]) if lines and len(lines[-1]) < 200 else None
        if not code or "".join(code[1].split()) + "$?" not in prints:
            break
        lines.pop()
        while lines and not lines[-1].strip():
            lines.pop()
    error = _ENDS_IN_AN_ERROR.search("\n".join(lines).rstrip() + "\n")
    return error[0] if error and not _PIPE_CLOSED.fullmatch(lines[-1].rstrip()) else ""


#: A Python that ends well whatever became of the script it is given: a profiler, or one that goes
#: on to read commands.
_ENDS_WELL = re.compile(
    r"(?:^| )-m ?(?:cProfile|pdb|profile|trace)(?: |$)"
    r"|(?:^|[ /\\])py(?:thon[\d.]*)?(?:\.exe)? (?:-\S+ )*-\w*i(?: |$)"
)


def _status(step: Step, last: Step, output: str) -> int | None:
    """What ``step`` ended with, if its line ended with 0: that where the line speaks for it, and
    else what the ``echo`` printed that is the ``last`` of the line. None if nobody knows."""
    if step.proven or not step.told or _ENDS_WELL.search(" ".join(step.words)):
        return 0 if step.proven else None
    lines = [line for line in _EXIT_CODE_LINE.sub("", output).splitlines() if line.strip()]
    text = " ".join(word for word in last.words[1:] if word not in ("-e", "-n"))
    text = re.escape(text.split("\\n")[-1].strip()).replace(r"\$\?", r"(\d+)")
    printed = re.fullmatch(text, lines[-1].strip()) if lines else None
    if not printed or not printed.groups():
        return None
    status = int(printed[1])
    if status and not status % 10 and printed[0] == printed[1]:
        return None  # `10` may be the 1 of a script that ends no line, and a 0
    if status and (not step.own or "cd:" in output):
        return None  # another command of `a && b` may have failed, and this one never have started
    return status


#: A frame of Python's traceback: the file's name, and the function that the line stands in, if any.
_FRAME = re.compile(
    r'^[ \t]+File "(?:[^"\n]*[/\\])?([^"/\\\n]+)", line \d+(?:, in (?!<module>$)(.+))?',
    re.MULTILINE,
)


def _scripts_of(words: list[str], targets: set[str]) -> set[str]:
    """The scripts that one command starts: of the ``targets``, and those that are none."""
    names = {n for w in words for n in (_basename_any(w), w.rsplit(".", 1)[-1] + ".py")}
    started, _ = _run_by(words, targets | names)
    return {base for base in started if base in targets or _is_runnable_target(base)}


def _shown_to_fail(command: str, targets: set[str], output: str) -> dict[str, str]:
    """The scripts that failed where ``command`` ended with 0, if ``output`` shows it, and how each
    of them ended: by the number in ``python a.py; echo "rc=$?"``, or by an uncaught error of the
    script at the end of ``python a.py | tail``. A usage line is no failure
    (:func:`_is_usage_refusal`).

    An uncaught error's traceback begins in the module's own code of the script that was started, or
    in that of ``python -c``, and goes on in what that has imported. One that begins in a function
    has lost its start, or that function caught the error and printed it, which rarely ends well.
    It is held against the last script whose end nobody knows, for what that one printed ends the
    output. If something else stands above the function, it is another script's or a thread's."""
    if _is_usage_refusal(output):
        return {}
    found = steps(command)
    ran = [(b, _status(s, found[-1], output)) for s in found for b in _scripts_of(s.words, targets)]
    ended = dict(ran)
    failed = {b: f"ended with exit code {status}" for b, status in ended.items() if status}
    error = _uncaught(command, output)
    if error and not error.splitlines()[-1].startswith((" ", "\t")):
        frames = _FRAME.findall(error) or [("", "")]
        base, function = next((frame for frame in frames if frame[0] in ended), ("", ""))
        first = not error.startswith("Traceback") or frames[0][0] == base
        last = first and [b for b, status in ran if status is None][-1:] == [base]
        if ended.get(base, 0) is None and (not function or last or frames[0] == ("<string>", "")):
            failed[base] = "broke off with an uncaught error"
    return {base: how for base, how in failed.items() if base in targets}


def _hides_a_start(command: str, output: str) -> bool:
    """Whether a command ended without an error although its script may never have started.

    Behind ``| tail`` or ``|| true`` the exit code is another command's, and the output says that
    something was not found. It proves nothing, so the model is asked (ADR-0455).
    """
    statements = _statements(command)
    last = set(_tokenize(statements[-1])) if statements else set()
    return bool({"|", "||"} & last and _NOT_FOUND.search(output))


#: ``import a.b`` / ``from a.b import c`` inside a ``-c`` snippet: the dotted module names.
_IMPORTED_MODULES = re.compile(r"\b(?:import|from)\s+([\w.]+)")


def _unwrapped(seg: list[str]) -> list[str]:
    """A segment without what may stand before its program, as in ``X=1 timeout 9 ./x``."""
    while seg:
        head = _interpreter_name(seg[0])
        if re.match(r"\w+=", seg[0]) or head in {"env", "nohup", "time"}:
            seg = seg[1:]
        elif head == "timeout" and len(seg) > 1 and not seg[1].startswith("-"):
            seg = seg[2:]
        else:
            break
    return seg


def _executed_targets(
    command: str,
    targets: set[str],
    output: str = "",
    *,
    cut: bool = False,
    over: bool = True,
    seen: bool = False,
) -> set[str]:
    """The subset of ``targets`` (basenames) that ``command`` actually *executes*.

    What counts is a run that the exit status speaks for (:mod:`zakcode.agent.shell`), whatever
    stands in front of it: ``PYTHONPATH=. timeout 60 python x.py``. A run whose own exit status the
    command hides, as in ``python x.py | tail``, counts where it did before ADR-0460. So does one
    behind a program or an option that nothing here knows: ``strace ./x.sh``. The files that a suite
    names don't count where it hides its status, which leaves it to its text
    (:func:`_suite_run_is_green`), or where that text says that nothing was tested and the command
    may be why: ``jest x.js -t name``. The start of a long text (``cut``) cannot say that. Where an
    ``echo "rc=$?"`` at the end prints the status, it speaks for the run as that of the line does.

    A suite in the background that nobody saw end (not ``over``) has shown nothing: the files that
    it names count where they did before ADR-0460. A script that still runs counts, as a server.
    A command that cannot have run, as behind ``true ||``, is no run.

    With ``seen``, only the runs that the exit status speaks for.
    """
    if not command or not targets:
        return set()
    proven: set[str] = set()
    before: set[str] = set()
    found = steps(command)
    for words, status in ((s.words, _status(s, found[-1], output)) for s in found if not s.never):
        spoken_for = status == 0
        suite = _is_a_suite(words)
        tested = cut or _tested_something(output) or _runs_whole_files(words)
        if suite and over and not (spoken_for and tested):
            continue
        ran, sure = _run_by(words, targets)
        (proven if spoken_for and sure and (over or not suite) else before).update(ran)
        if not _is_known(_tool(words)):
            before |= {base for word in words[1:] if (base := _basename_any(word)) in targets}
    return proven if seen else proven | (before and before & _named_in_a_run(command, targets))


#: Options of what runs a script whose value is the next word, unless that is a script itself:
#: python's ``-s`` and ``-I`` have none.
_VALUE_OPTIONS = frozenset(
    {
        *("+o", "-I", "-W", "-X", "-o", "-p", "-s", "--directory", "--env-file", "--extra"),
        *("--group", "--package", "--project", "--python", "--tsconfig", "--with"),
    }
)
#: Options that run a script before the one that is named.
_PRELOAD_OPTIONS = frozenset(
    {"-r", "--experimental-loader", "--import", "--loader", "--preload", "--require"}
)
#: Interpreters' options that check a script and run nothing.
_CHECK_OPTIONS = {
    "bash": re.compile(r"-\w*n\w*|noexec"),  # ``noexec`` is the value of ``-o``
    "node": re.compile(r"-c|--check"),
    "ruby": re.compile(r"-\w*c"),
    "sh": re.compile(r"-\w*n\w*|noexec"),
    "zsh": re.compile(r"-\w*n\w*|noexec"),
}
#: Programs that run a script behind the word ``run``, and take its name without it too.
_RUN_SCRIPTS = frozenset({"bun", "coverage", "deno"})
#: Python modules that run the script they are given.
_SCRIPT_MODULES = frozenset({"cprofile", "coverage", "doctest", "pdb", "profile", "trace"})


#: As :func:`_program` names them.
_PYTHONS = frozenset({"py", "python"})


#: python's ``-m`` or ``-c`` behind other flags, with its value in the same word: ``-Bmpytest``.
_GLUED = re.compile(r"-[bBdEhiIOPqRsSuvVx]*([mc])(.*)", re.DOTALL)


def _program(word: str) -> str:
    """:func:`_interpreter_name`, and ``python`` for ``python3.12``."""
    return re.sub(r"^python[\d.]+$", "python", _interpreter_name(word))


def _unglued(program: str, words: list[str]) -> list[str]:
    """What ``program`` is given, with a python's ``-mx`` written as ``-m x`` and ``-cx`` as
    ``-c x``."""
    if program in _PYTHONS:
        for at, word in enumerate(_behind_options(words)[0]):
            if glued := _GLUED.fullmatch(word):
                given = [f"-{glued[1]}", *filter(None, [glued[2]])]
                return [*words[:at], *given, *words[at + 1 :]]
    return words


def _behind_options(words: list[str]) -> tuple[list[str], list[str]]:
    """``words`` up to where a script, a program or the value of ``-m`` or ``-c`` stands, and from
    there on."""
    at = 0
    while at < len(words) and words[at].startswith(("-", "+")):
        option, value = words[at], "".join(words[at + 1 : at + 2])
        at += 1
        if option in _PRELOAD_OPTIONS or (
            option in _VALUE_OPTIONS and not _is_runnable_target(value)
        ):
            at += 1
    return words[:at], words[at:]


#: Programs and Python modules that run none of the files they are given: they read, check, change
#: or move them.
_HANDLERS = frozenset(
    {
        *(":", "[", "[[", "ast", "autoflake", "autopep8", "awk", "bandit", "base64", "basename"),
        *("bat", "black", "cat", "cd", "chmod", "chown", "cksum", "cmp", "code", "column", "comm"),
        *("compileall", "copy", "cp", "curl", "cut", "del", "diff", "dir", "dirname", "dis"),
        *("dos2unix", "du", "echo", "egrep", "erase", "eslint", "export", "false", "fgrep", "file"),
        *("flake8", "fold", "gc", "gci", "gh", "git", "gofmt", "grep", "gzip", "head", "hexdump"),
        *("install", "isort", "jq", "json.tool", "less", "ln", "ls", "md5sum", "mkdir", "more"),
        *("mapfile", "move", "mv", "mypy", "nano", "nl", "od", "paste", "patch", "popd"),
        *("prettier", "printf", "pushd", "pwd", "py_compile", "pycodestyle", "pydocstyle"),
        *("pyflakes", "pylint", "pyright", "pyupgrade", "read", "readarray", "readlink"),
        *("realpath", "ren", "rg", "ri", "rm", "rmdir", "rsync", "ruff"),
        *("scp", "sed", "set", "sha1sum", "sha256sum", "shasum", "shellcheck", "shfmt", "sleep"),
        *("sls", "sort", "stat", "strings", "tabnanny", "tac", "tail", "tar", "tee", "test"),
        *("tokenize", "touch", "tr", "tree", "true", "tsc", "type", "uniq", "unix2dos", "unlink"),
        *("unzip", "vi", "vim", "wc", "which", "xxd", "yapf", "zip"),
    }
)
#: PowerShell's commands that do no more: ``Get-Content``, ``Test-Path``.
_HANDLING_CMDLET = re.compile(
    r"(?:add|compare|copy|format|get|move|new|out|remove|rename|select|set|test|unblock|write)-\w+"
)
#: Those of :data:`_HANDLERS` that can start a program that they are given:
#: ``git submodule foreach ./a.sh``, ``rsync -e ./a.sh``, ``less '+!%' ./a.sh``.
_START_OTHERS = frozenset(
    {
        *("bat", "gh", "git", "install", "less", "mapfile", "more", "nano", "readarray", "rg"),
        *("rsync", "scp", "sort", "tar", "vi", "vim", "zip"),
    }
)
#: What does so in a text of ``awk``, ``system($0)`` or ``print | "sh"``, and in one of ``sed``:
#: ``1e ls``, ``s/^/sh /ge``. In doubt, any word that looks like it. A text in a file may too.
_START_IN_TEXT = {
    "awk": re.compile(r"system|\||^(?:-f|--file)"),
    "sed": re.compile(r"(?:^|[^\w\\-])[gimpIM\d]*e(?:$|[\s;}gimpwIM\d])|^(?:-\w*f|--file)"),
}


def _can_start(words: list[str]) -> bool:
    """Whether a program that handles files can start one of them here."""
    program = _tool(words)
    if text := _START_IN_TEXT.get(program):
        return any(map(text.search, words[1:]))
    return program in _START_OTHERS


def _is_known(program: str) -> bool:
    """Whether :func:`_run_by` can tell which script ``program`` runs, or that it runs none."""
    return (
        program in _HANDLERS | _INTERPRETERS | _RUNNERS | _SCRIPT_MODULES
        or program in _TEST_RUNNER_HEADS | _TEST_RUNNER_MODULES
        or _HANDLING_CMDLET.fullmatch(program) is not None
    )


def _only_handles(command: str) -> bool:
    """Whether no program in ``command`` can have run a file: each one reads, checks, changes or
    moves what it is given, and has no option that starts a program."""
    found = steps(command) + in_substitutions(command)
    for words in filter(None, (_behind_xargs(step.words) for step in found)):
        program = _tool(words)
        if check := _CHECK_OPTIONS.get(program):
            handles = any(map(check.fullmatch, _behind_options(words[1:])[0]))
        else:
            handles = program in _HANDLERS or _HANDLING_CMDLET.fullmatch(program) is not None
        if not handles or _can_start(words):
            return False
    return bool(found)


def _tool(words: list[str]) -> str:
    """The program that does the work of a command: ``ruff`` for ``uv run ruff``, ``black`` for
    ``python -m black``."""
    program = _program(words[0])
    rest = _unglued(program, words[1:])
    if program in _RUNNERS and rest[:1] == ["run"]:
        inner = behind_the_front(_behind_options(rest[1:])[1])
        return _tool(inner) if inner else program
    options, behind = _behind_options(rest)
    if program in _INTERPRETERS and options[-1:] == ["-m"]:
        return "".join(behind[:1]).lower()
    bisects = program == "git" and rest[:2] == ["bisect", "run"]  # a script, for each commit
    return "git bisect run" if bisects else program


def _run_by(words: list[str], targets: set[str]) -> tuple[set[str], bool]:
    """Which of ``targets`` (basenames) one command executes: the script it is or the one that an
    interpreter or a package runner is given, the module of ``python -m`` (ADR-0114), what the
    snippet of ``python -c`` imports, and the files a test runner names. A file that is only
    checked (``bash -n x.sh``) or handed to another program (``python lint.py x.py``) is not run.

    And whether that is sure. Of ``deno run --config x a.ts``, ``x`` may be what runs, or the value
    of an option that nothing here knows, and then it is ``a.ts``.
    """
    program = _program(words[0])
    rest = _unglued(program, words[1:])
    if program in _RUNNERS and rest[:1] == ["run"]:
        options, inner = _behind_options(rest[1:])
        inner = ["python", "-m", *inner] if options[-1:] == ["-m"] else behind_the_front(inner)
        return _run_by(inner, targets) if inner else (set(), True)
    if program in _RUN_SCRIPTS and rest[:1] == ["run"]:
        rest = rest[1:]
    named, sure = words[:1], True
    if program in _TEST_RUNNER_HEADS:
        named = [] if _runs_no_test(words) else rest
    elif program in _INTERPRETERS or program in _SCRIPT_MODULES:
        options, behind = _behind_options(rest)
        # ``python - a.py``: the program comes from stdin, and what follows is its arguments.
        named = [] if options[-1:] == ["-"] and program not in SHELLS else behind[:1]
        check = _CHECK_OPTIONS.get(program)
        if check is not None and any(map(check.fullmatch, options)):
            named = []
        elif options[-1:] == ["-c"] and program in _PYTHONS:
            modules = _IMPORTED_MODULES.findall("".join(named))
            named = [module.rsplit(".", 1)[-1] + ".py" for module in modules]
        elif options[-1:] == ["-m"]:
            module, given = "".join(named), behind[1:]
            named = [module.rsplit(".", 1)[-1] + ".py"]
            if module in _TEST_RUNNER_MODULES and not _runs_no_test(behind):
                named = given
            elif module.lower() in _SCRIPT_MODULES:
                return _run_by(behind, targets)
        elif re.fullmatch("[-+][^=]+", "".join(options[-1:])) and not _is_runnable_target(
            "".join(named)
        ):
            named, sure = list(filter(_is_runnable_target, behind))[:1], False
        pairs = zip(options, options[1:], strict=False)
        named = [*named, *(value for option, value in pairs if option in _PRELOAD_OPTIONS)]
    return {base for name in named if (base := _basename_any(name)) in targets}, sure


def _named_in_a_run(command: str, targets: set[str], *, first: bool = False) -> set[str]:
    """What :func:`_executed_targets` counted before ADR-0460, or, with ``first``, before ADR-0455:
    that rule took the command as one line, here-document and all.

    Unlike a naive ``basename in command`` substring test, each target must appear as a
    whole path token in an execution position — run by an interpreter
    (``py``/``python``/``node``/...), by a package runner (``uv run x.py``), by a test runner
    that names it (``pytest test_x.py`` executes that module's tests — the module under test
    is only imported, and is credited through :func:`_runs_test_suite` instead), or directly
    (``./x.py`` / ``.\\x.py``) — within a single command segment. So a command that merely
    *names* the file (``echo``/``cat``/``ls``/``rm`` ``x.py``) does not count, and a longer
    unrelated filename (``aa.py`` for target ``a.py``) no longer false-positives.
    """
    if not command or not targets:
        return set()
    executed: set[str] = set()
    parts = [command] if first else _counted_parts(_statements(command))
    for seg in (seg if first else _unwrapped(seg) for part in parts for seg in _segments(part)):
        if not seg:
            continue
        head = _interpreter_name(seg[0])
        if head in _INTERPRETERS or head in _TEST_RUNNER_HEADS:
            body = seg[1:]
        elif head in _RUNNERS and len(seg) >= 2 and _interpreter_name(seg[1]) == "run":
            body = seg[2:]
        else:
            body = []
        executed |= {b for tok in body if (b := _basename_any(tok)) in targets}
        # `python -m pkg.mod` executes pkg/mod.py without ever naming the file: the module
        # path's last component is the executed basename (ADR-0114).
        for i, tok in enumerate(body[:-1]):
            if tok.strip().strip("'\"") == "-m":
                module = body[i + 1].strip().strip("'\"")
                if (b := module.rsplit(".", 1)[-1] + ".py") in targets:
                    executed.add(b)
        # `python -c "import pkg.mod"` is the harness's verify for a LIBRARY module (no
        # __main__ block -- see _python_run_command): every module the snippet imports is
        # executed at import time, so its last component is an executed basename too.
        for i, tok in enumerate(body[:-1]):
            if tok.strip().strip("'\"") == "-c":
                for module in _IMPORTED_MODULES.findall(body[i + 1]):
                    if (b := module.rsplit(".", 1)[-1] + ".py") in targets:
                        executed.add(b)
        # Direct execution: a ./x.py or .\x.py token anywhere in the segment.
        for tok in seg:
            stripped = tok.strip().strip("'\"")
            if stripped.startswith(("./", ".\\")) and (b := _basename_any(stripped)) in targets:
                executed.add(b)
    return executed


#: Test-runner heads whose SUCCESSFUL (exit-0) run verifies the written code through its
#: tests. A runner DISCOVERS and IMPORTS the modules under test, so their filenames never
#: appear as execution tokens (``pytest test_x.py`` runs ``test_x.py`` but only imports
#: ``x.py``) — yet a green suite is a STRONGER signal than a bare run that the code works.
#: Recognized structurally (mirroring _executed_targets' per-segment split), multi-language to
#: match the gate's cross-language arming — never a vendor branch.
_TEST_RUNNER_HEADS = {"pytest", "py.test", "jest", "vitest", "mocha", "ava", "rspec"}
#: Modules run as ``python -m <module>`` (or ``py -m unittest``) that execute a test suite.
_TEST_RUNNER_MODULES = {"pytest", "unittest", "nose2"}


#: Options with which a test runner runs no test: it lists them, only builds, or describes itself.
_NO_TEST_OPTIONS = frozenset(
    {
        *("-h", "-list", "--clearcache", "--co", "--collect-only", "--dry-run", "--fixtures"),
        *("--help", "--init", "--list", "--list-interfaces", "--list-reporters", "--listtests"),
        *("--markers", "--no-run", "--setup-only", "--setup-plan", "--showconfig", "--version"),
    }
)
#: What does that to one runner only: a command of its own, or an option that others have too.
_OWN_NO_TEST_WORDS = {
    "ava": {"reset-cache"},
    "go": {"-c", "-n"},
    "mocha": {"-V"},
    "rspec": {"-v"},
    "vitest": {"-v", "list"},
}


def _runs_no_test(words: list[str]) -> bool:
    """Whether the runner that ``words`` start is told to run no test."""
    own = _OWN_NO_TEST_WORDS.get(_program(words[0]), set())
    given = words[1:2] + [word for word in words[2:] if word.startswith("-")]
    return not (own.isdisjoint(given) and _NO_TEST_OPTIONS.isdisjoint(map(str.lower, words)))


def _runs_whole_files(words: list[str]) -> bool:
    """Whether the runner that ``words`` start is given nothing but files and plain options, so that
    a test which it skips is one that skips itself."""
    runners = _TEST_RUNNER_HEADS | _TEST_RUNNER_MODULES
    at = next((at for at, word in enumerate(words) if _program(word) in runners), len(words))
    return all(
        _is_runnable_target(word) or re.fullmatch(r"-[\w-]+", word) for word in words[at + 1 :]
    )


def _runs_test_suite(command: str) -> bool:
    """True if any command in ``command`` invokes a recognized test runner.

    A green run of one satisfies the verify-before-finish gate (a test runner exercises the
    written modules through their tests, importing them rather than naming them as execution
    tokens). Covers bare runners (``pytest``), the ``<launcher> -m <module>`` form
    (``python -m pytest`` / ``py -m unittest``), and the ``<tool> test`` subcommand of common
    toolchains (``npm``/``pnpm``/``yarn`` ``test``, ``deno``/``bun``/``go`` ``test``,
    ``cargo test``, ``node --test``). Per command, so ``cd sub && pytest`` is handled, and an
    env-manager run-wrapper (``uv run pytest``, ``poetry run pytest``) is unwrapped first. A
    runner that is only named, or told to run no test (``pytest --collect-only``), is no suite run.
    """
    return next(_suite_runs(command), None) is not None


def _suite_runs(command: str) -> Iterator[Step]:
    return (step for step in steps(command) if _is_a_suite(step.words))


def _was_a_suite(command: str, *, piped: bool = False) -> bool:
    """What :func:`_suite_run_is_green` took for a green run before ADR-0460 without a text, or
    ``piped``, with one."""
    seen = command if piped else _PIPE_SPLIT.split(command)[-1]
    return any(_is_a_suite(seg, behind_a_front=False) for seg in _segments(seen) if seg)


def _passed_before(command: str, output: str) -> bool:
    """Whether the gate took ``command``, which ended without an error, for a green suite before
    ADR-0460: by its exit status, whatever stood around the suite, or in a pipe by its text."""
    if _only_handles(command):  # a README that says `pytest`
        return False
    if _was_a_suite(command):
        return True
    passed = re.search(r"\b\d+\s+passed\b", output, re.IGNORECASE) is not None
    return passed and _was_a_suite(command, piped=True) and not _FAILED_BEFORE.search(output)


def _is_a_suite(words: list[str], *, behind_a_front: bool = True) -> bool:
    """Whether one command runs tests: see :func:`_runs_test_suite`."""
    # Strip an env-manager run-wrapper (`uv run pytest`, `poetry run pytest`, ...) so the
    # WRAPPED command is what we classify — mirrors _run_by's _RUNNERS handling.
    # zakcode's own CI runs `uv run pytest`; without this a green suite run through the
    # project's env manager is not credited as a suite, so the gate falls back to per-file
    # runs that fail on the project's dependencies and false-stalls a correct turn (ADR-0136).
    if _program(words[0]) in _RUNNERS and words[1:2] == ["run"]:
        words = words[2:]
        # Then drop the run-wrapper's OWN options, or a flag between `run` and the command
        # hides it: `uv run --no-sync pytest` is what this project's CI actually invokes,
        # and it classified as NOT a suite until 2026-09-11 -- the original fix below was
        # written against the flagless `uv run pytest` and measured only that. A
        # value-taking option in the separated form (`uv run --extra server pytest`) still
        # leaves its VALUE at the head and is NOT recognized; the `--opt=value` form is.
        while words and words[0].startswith("-"):
            words = words[1:]
        words = behind_the_front(words) if behind_a_front else words  # `uv run timeout 60 pytest`
    if not words or _runs_no_test(words):
        return False
    head, body = _program(words[0]), [word.lower() for word in words[1:]]
    return (
        head in _TEST_RUNNER_HEADS
        # `python -m pytest` / `py -m unittest`: an interpreter head with `-m <runner module>`.
        or (head in _INTERPRETERS and not _TEST_RUNNER_MODULES.isdisjoint(_module(body)))
        # `<tool> test` subcommand forms.
        or (head in {"npm", "pnpm", "yarn"} and "test" in body)
        or (head in {"pnpm", "yarn"} and body != [] and _is_a_suite(words[1:]))
        or (head in {"deno", "bun", "go"} and body[:1] == ["test"])
        or (head == "cargo" and "test" in body)
        or (head == "node" and "--test" in body)
    )


def _module(words: list[str]) -> list[str]:
    """The module of ``python -m module``, if there is one."""
    return words[words.index("-m") + 1 :][:1] if "-m" in words else []


#: A single ``|`` (not ``||``): the stage separator that DISCARDS the left side's exit status.
_PIPE_SPLIT = re.compile(r"(?<!\|)\|(?!\|)")
#: A test-runner summary that reports passes. Needed because a PIPED run's exit status is not the
#: runner's, so the verdict has to come from the text instead. A runner that says on another line
#: what failed is only here if that line is read too: mocha's ``2 passing`` stands in a red run,
#: where ``1 failing`` follows, and a green one's summary ends with a blank line. But for the first
#: of them, these are the whole lines that a runner prints: a test may be named ``retries after 3
#: failures``, and what is tested may print anything.
_SUITE_PASSED = re.compile(
    r"(?<!ok\. )\b[1-9]\d*\s+passed\b"  # pytest, jest, vitest, deno
    r"|^Ran (?P<ran>[1-9]\d*) tests? in \S+\s+OK\b(?! \(skipped=(?P=ran)\))"  # unittest
    r"|^\S?[ \t]*pass [1-9]\d*\n\S?[ \t]*fail 0\n\S?[ \t]*cancelled 0$"  # node --test
    r"|^[ \t]*[1-9]\d* pass\n(?:[ \t]*\d+ (?:skip|todo)\n)*[ \t]*0 fail$"  # bun test
    r"|^(?P<all>[1-9]\d*) examples?, 0 failures\b(?!, (?P=all) pending)"  # rspec
    r"|^[ \t]*[1-9]\d* passing \(\S+\)\n(?:[ \t]*\d+ pending\n)?[ \t]*\n",  # mocha
    re.IGNORECASE | re.MULTILINE,
)
#: One that speaks for a part of the run only, or that leaves it to a line far above what went
#: wrong, so nothing may be missing from the text: ava's, which passes the tests of the other files
#: when one ends too early, what else counts as TAP does, and those of cargo and Go.
_PASSED_IF_WHOLE = re.compile(
    r"^[ \t]*[1-9]\d* tests? passed$|^\S?[ \t]*pass +[1-9]\d*\n\S?[ \t]*fail +0$"
    r"|^test result: ok\. [1-9]|^ok[ \t]+\S+[ \t]+(?:[\d.]+s|\(cached\))",
    re.MULTILINE,
)
#: What was a verdict before ADR-0460. cargo tests the examples of the documentation last, which
#: are often none.
_PASSED_BEFORE = re.compile(r"\b[1-9]\d*\s+passed\b|\btest result: ok\. 0 passed\b", re.IGNORECASE)
#: What ava says then. It ends with 0 where a file only holds no test.
_ENDED_EARLY = re.compile(r"^[ \t]*[\u00d7\u2718] (?!No tests found in \S+$)", re.MULTILINE)
#: What a runner that ends with 0 says when it found no test, or skipped each of them.
_NOTHING_TESTED = re.compile(
    r"^No tests? (?:files )?found(?:,| related to\b)"  # jest, vitest
    r"|^(?:\?|ok)[ \t]+\S+[ \t].*\[no tests? (?:files|to run)\]$"  # Go
    r"|^Ran 0 tests\b|^OK \(skipped=|^\d+ examples?, 0 failures, \d+ pending\b|^0 examples\b"
    r"|^[ \t]*0 pass(?:ing \(\S+\))?$|^\S?[ \t]*pass 0$|^(?:test result: )?ok\W+0 passed\b"
    r"|^(?:=+ )?(?:no tests ran|\d+ skipped\b.*) in \d|^[ \t]*\d+ tests? (?:skipped|todo)$",
    re.IGNORECASE | re.MULTILINE,
)
#: What says that some test passed, whatever became of the others.
_SOME_PASSED = re.compile(
    r"\b[1-9]\d*\s+(?:tests?\s+)?pass(?:ed|ing)?\b|\bpass[ \t]+[1-9]"
    r"|^ok\s+\S+\s+(?:[\d.]+s|\(cached\))(?!.*\[no tests)",  # a package that Go tested
    re.IGNORECASE | re.MULTILINE,
)
#: The lines on which jest and vitest count the tests and the files. A file that could not be
#: loaded fails on the second one only, which stands above the first.
_TESTS_LINE = re.compile(r"^[ \t]*Tests(?::[ \t]+\d.* total|[ \t]+\d.* \(\d+\))$", re.MULTILINE)
_FILES_LINE = re.compile(
    r"^[ \t]*Test (?:Suites:[ \t]+\d.* total|Files[ \t]+\d.* \(\d+\))$", re.MULTILINE
)
#: A summary (or per-test line) that reports failure. The counted forms require a NON-ZERO count,
#: so a runner that prints ``0 failed, 0 errors`` on a clean run is not read as red. What follows
#: the first two lines is whole lines again.
_FAILED_BEFORE = re.compile(
    r"\b[1-9]\d*\s+(?:failed|errors?)\b|\bFAILED\s+\S+::"
    r"|\berrors?\s+during\s+collection\b|\bno\s+tests\s+ran\b",
    re.IGNORECASE,
)
_SUITE_FAILED = re.compile(
    _FAILED_BEFORE.pattern
    + r"|^[ \t]*[1-9]\d* (?:fail|failing|tests? failed|uncaught exceptions?|unhandled rejections?)$"
    r"|^\S?[ \t]*(?:fail|cancelled) [1-9]\d*$"  # node --test
    r"|^\d+ examples?, [1-9]\d* failures?\b"  # rspec
    r"|^FAILED \([\w ]+=\d|^error: (?:test|\d+ targets?) failed\b"  # unittest, cargo
    r"|(?-i:^[ \t]*FAIL(?:$|[ \t]+(?:\S+[ \t]+)?\S*\.\w))"  # Go, jest, vitest: with a file or not
    # A run fails too where its tests cover too little. Of that, bun prints the table only.
    r"|^(?:\S )?(?:Jest|Error): .{0,40}\bcoverage\b.{0,80}\b(?:does not meet|not met)\b"
    r"|^FAIL Required test coverage\b|^Coverage failure: |^(?:-+\|){3}-+\n\n[ \t]*\d+ pass$"
    # What npm, pnpm and yarn say of a script that failed, whatever it printed itself.
    r"|^npm (?:ERR!|error) (?:Lifecycle script|Test failed)|^[ ]?ELIFECYCLE[ ]+Test failed"
    r"|^error Command failed with exit code\b"
    # Stopped before its end: pytest and rspec still sum up what had passed until then.
    r"|^(?:.*:\d+: )?KeyboardInterrupt$|^\(to show a full traceback on KeyboardInterrupt\b"
    r"|^(?=.{60})!+ .* !+$|^RSpec is shutting down\b",
    re.IGNORECASE | re.MULTILINE,
)


#: What a script that goes on behind its tests says when it fails there: ``mocha && tsc``.
_TROUBLE = re.compile(
    r"\b(?:\w*errors?|fail\w*|cannot|not found|\w*exception|traceback|denied|no such file)\b"
    r"|\bexit\w*(?: (?:code|status))?\W{0,2}[1-9]",
    re.IGNORECASE,
)
_NO_TROUBLE = re.compile(r"\b(?:Type Errors +)?(?:no|0) (?:errors?|fail\w*)\b", re.IGNORECASE)
#: What the shell tools add to the text of a command that they waited for.
_EXIT_CODE_LINE = re.compile(r"\[exit code: -?\d+\]\s*\Z")
#: Commands that print all that they are given, or something of their own.
_HANDS_ON = frozenset({":", "cat", "echo", "exit", "printf", "tee", "true"})


def _suite_exit_belongs_to_the_runner(command: str) -> bool:
    """Whether the shell exit status the harness saw is the TEST RUNNER's own.

    ``pytest | tail -10`` reports *tail's* status, so a suite with failures exits 0 and the
    harness sees success. So it does behind ``pytest; echo done``, ``pytest || true`` and ``pytest
    &`` (ADR-0460). ``pytest && echo ok`` is fine: ``&&`` short-circuits on failure, so a red
    runner still propagates. A command that runs two suites needs both of them.
    """
    return all(step.proven for step in _suite_runs(command))


def _suite_run_is_green(command: str, output: str, *, cut: bool = False, over: bool = True) -> bool:
    """Whether a recognized test-runner run actually DEMONSTRATES a green suite.

    Called only for a non-error result, so when the exit status is the runner's own it is 0 and
    the suite really did pass, unless its text says that no test did (``jest --passWithNoTests``).
    Of a long text only the start is here (``cut``), which cannot say that.
    When the command threw that status away the success is meaningless and the verdict has to come
    from the text, which is the whole of ADR-0139. Where the command left out a part of it, a
    summary counts where it did before ADR-0460: ``npm test | grep passed``. Another one counts
    only if nothing next to it can be missing. jest counts the files on the line above the tests,
    and right above that it says that they cover too little: the end of the text that ``| tail``
    leaves has to begin higher up.
    A run in the background that nobody saw end (not ``over``) has shown nothing yet: it counts
    where it did before ADR-0460, whatever its text or its command.
    """
    if not over and _was_a_suite(command):
        return True
    if over and _suite_exit_belongs_to_the_runner(command):
        return cut or _tested_something(output)
    whole, end = _shown(command, output) if over and not cut else (False, "")
    if _SUITE_FAILED.search(output) or (whole and not _tested_something(output)):
        return False
    if _was_a_suite(command, piped=True) and _PASSED_BEFORE.search(output):
        return True
    passed = [*_SUITE_PASSED.finditer(end)]
    if passed and len(_TESTS_LINE.findall(output)) != len(_FILES_LINE.findall(output)):
        return False
    if whole and not _ENDED_EARLY.search(output):
        passed += _PASSED_IF_WHOLE.finditer(end)
    if not passed or not (whole or end[: end.rfind("\n", 0, passed[0].start()) + 1].strip()):
        return False
    behind = end[max(summary.end() for summary in passed) :]
    return _was_a_suite(command) or _speaks_for_all(command, whole, len(passed), behind)


def _tested_something(output: str) -> bool:
    """Whether no runner says that it had no test to run or skipped each of them, or one says that
    a test passed."""
    if counted := _TESTS_LINE.findall(output):
        return any(" passed" in line for line in counted)
    passed = _SUITE_PASSED.search(output) or _SOME_PASSED.search(output)
    return passed is not None or not _NOTHING_TESTED.search(output)


def _shown(command: str, output: str) -> tuple[bool, str]:
    """Whether ``output`` is all that the suites of ``command`` print, and what of it is the end of
    that, with no gap. Only what their text goes through can cut it, and ``| tail -20`` doesn't
    when it shows fewer lines."""
    found = steps(command)
    first = next((at for at, step in enumerate(found) if _is_a_suite(step.words)), len(found))
    suites = [step for step in found if _is_a_suite(step.words)]
    through = [words for step in suites for words in step.into]
    if any({*step.writes} - {"/dev/null"} for step in suites):  # `npm test > log; tail -5 log`
        through = [tuple(step.words) for step in found[first:] if step not in suites]
    # `ls; npx jest | tail -5`: what stands above these five lines is not from jest.
    alone = all(step.words[0] in ("cd", "export", "set") for step in found[:first])
    lines = _EXIT_CODE_LINE.sub("", output).splitlines(keepends=True)
    whole = True
    for program, *rest in through:
        given = re.match(r"-(?:n ?|last )?(\d+)\b", " ".join(rest), re.IGNORECASE)
        most = int(given[1]) if given else 0 if rest else 10
        if program in _HANDS_ON or (program in ("head", "tail") and len(lines) < most):
            continue
        if program != "tail" and "-last" not in map(str.lower, rest):
            return False, ""
        whole = False
        lines = lines if alone else lines[-most:] if most else []
    return whole, "".join(lines)


def _speaks_for_all(command: str, whole: bool, summaries: int, behind: str) -> bool:
    """Whether the summaries in a text speak for all that ``command`` tests. Of several runs, one
    may have ended without any, or its own may be cut off. A package's script may start several,
    and go on with something else: ``npm test`` in a workspace, ``mocha && tsc``."""
    runs = [*_suite_runs(command)]
    if any(step.again for step in runs):
        return False
    scripts = [
        words
        for words in (step.words for step in runs)
        if _tool(words) in ("npm", "pnpm", "yarn") and not _is_a_suite(words[1:])
    ]
    if len(runs) == 1 and not scripts:
        return True
    trouble = scripts and _TROUBLE.search(_NO_TROUBLE.sub("", behind))
    return whole and summaries >= len(runs) and not trouble


#: Options that NARROW a test run to a subset. ``-m`` is deliberately absent: as a pytest
#: marker filter it narrows, but ``python -m pytest`` is the module launcher and the two are
#: indistinguishable by token alone, so counting it would call every ``python -m pytest`` run
#: scoped -- the single most common way to invoke a suite.
_SCOPE_FLAGS = frozenset({"-k", "--lf", "--last-failed", "--ff", "--failed-first", "--deselect"})
#: A positional argument with one of these extensions names a test FILE, not a tree.
_TEST_FILE_EXTS = frozenset({".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".rb", ".go"})


def _suite_run_is_scoped(command: str) -> bool:
    """True if a test-runner command narrows what it runs to a subset (ADR-0141).

    A DIRECTORY argument (``pytest tests/``) is deliberately NOT scoping: it is how most
    projects spell "the whole suite", and calling it scoped would fire the rail on the
    common case. Only a test FILE, a ``::`` node id, or an explicit narrowing flag counts.
    Checked only on the commands the existing classifier already recognises as the runner, so
    a ``| grep foo.py`` downstream of a full run is not read as a selector.
    """
    for step in _suite_runs(command):
        for token in step.words:
            if "::" in token:
                return True
            low = token.lower()
            if low in _SCOPE_FLAGS or low.split("=", 1)[0] in _SCOPE_FLAGS:
                return True
            if not token.startswith("-") and os.path.splitext(low)[1] in _TEST_FILE_EXTS:
                return True
    return False


def _selected_test_files(command: str) -> frozenset[str] | None:
    """The test FILES a scoped runner command names, as lowercased basenames — or ``None``
    when it narrows by something a file census cannot answer for: a ``::`` node id or a
    narrowing flag runs PART of a file, and no count of files says what part.

    Same walk as :func:`_suite_run_is_scoped` (runner commands only), so the two agree on
    what a selector is; this one collects where that one returns.
    """
    files: set[str] = set()
    for step in _suite_runs(command):
        for token in step.words:
            if "::" in token:
                return None
            low = token.lower()
            if low in _SCOPE_FLAGS or low.split("=", 1)[0] in _SCOPE_FLAGS:
                return None
            if not token.startswith("-") and os.path.splitext(low)[1] in _TEST_FILE_EXTS:
                files.add(_basename_any(token).lower())
    return frozenset(files)


#: Filenames a recognised runner collects as TEST files: pytest's ``test_*.py`` / ``*_test.py``,
#: the JS runners' ``*.test.*`` / ``*.spec.*``, go's ``*_test.go``, rspec's ``*_spec.rb``.
_TEST_FILE_NAME_RE = re.compile(
    r"^(?:test_.*\.py|.*_test\.py|.*\.(?:test|spec)\.(?:js|jsx|ts|tsx|mjs|cjs)|.*_test\.go"
    r"|.*_spec\.rb)$",
    re.IGNORECASE,
)
#: Directories the census never enters: dependency trees and build output hold thousands of
#: files and no test the project itself would run. Hidden directories are skipped by name.
_CENSUS_SKIP_DIRS = frozenset(
    {"node_modules", "venv", "__pycache__", "build", "dist", "site-packages", "target"}
)
#: Directory entries the census may visit before it stops and reports "unknown" — a monorepo
#: is not worth a walk on every green run, and an unknown census leaves the rail asking.
_CENSUS_ENTRY_CAP = 5000


def workspace_test_files(root: str | os.PathLike[str] | None) -> frozenset[str] | None:
    """The test files a runner would collect under ``root``, as ``/``-joined paths relative
    to it — or ``None`` when the reading cannot be trusted: no root, an unreadable one, or a
    tree past :data:`_CENSUS_ENTRY_CAP` entries (ADR-0141, amended 2026-09-26).

    The loop hands this to :class:`RecipeCursor` as its ``test_file_census`` so the cursor
    stays a pure function of the call log plus one injected reading; tests inject a census
    of their own instead of a filesystem.
    """
    if root is None:
        return None
    found: set[str] = set()
    visited = 0
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames if not d.startswith(".") and d not in _CENSUS_SKIP_DIRS
            )
            visited += len(dirnames) + len(filenames)
            if visited > _CENSUS_ENTRY_CAP:
                return None
            for name in filenames:
                if _TEST_FILE_NAME_RE.match(name):
                    rel = os.path.relpath(os.path.join(dirpath, name), root)
                    found.add(rel.replace(os.sep, "/"))
    except OSError:
        return None
    return frozenset(found)


def _piped_suite_output_is_green(output: str) -> bool:
    """Read a run's verdict from its TEXT, where the exit status is not the runner's.

    Requires a pass count AND no failure marker: ``1 failed, 3647 passed`` is red, and a run
    whose summary got cut off by ``| head -5`` yields no verdict at all (so it is not credited).
    """
    return bool(_SUITE_PASSED.search(output)) and not _SUITE_FAILED.search(output)


_USAGE_LINE = re.compile(r"^\s*usage[: ]", re.IGNORECASE)


def _is_usage_refusal(output: str) -> bool:
    """True when a failed run's output leads with a usage/synopsis line.

    An args-required CLI run with no arguments that prints ``Usage: x.sh <id>`` and
    exits nonzero has parsed, executed, and correctly demanded its arguments — the
    strongest verification a harness run can get without inventing arguments. Only
    the FIRST non-empty line (within the first three) counts, so an incidental
    "usage" deep in a real failure never matches.
    """
    for line in output.splitlines()[:3]:
        if line.strip():
            return bool(_USAGE_LINE.match(line))
    return False


#: Python package/pytest plumbing that is never RUN as a script: ``__init__.py`` executes only
#: through an import and ``conftest.py`` only under pytest. Writing one must not arm the gate —
#: a harness run of either proves nothing (``py conftest.py`` exits 0 having done nothing) and
#: cannot verify the module it configures. They are verified the way they run: by a green
#: suite or a sibling module's run (ADR-0114).
_NOT_RUNNABLE_BASENAMES = {"__init__.py", "conftest.py"}
#: A pytest-style test module (``test_x.py`` / ``x_test.py``): run as a bare script it imports
#: nothing correctly (its own directory becomes ``sys.path[0]``) and asserts nothing; the run
#: that verifies it is the test runner's (ADR-0114).
_TEST_MODULE_RE = re.compile(r"^(?:test_.*|.*_test)\.py$", re.IGNORECASE)


#: Shell verbs whose LAST argument is the file being written (`sed -i … path`, `cp a b`, `mv a b`).
_SHELL_WRITE_LAST_ARG = {"sed", "cp", "mv", "install"}
#: Shell verbs that write every non-option argument (`touch a.py b.py`).
_SHELL_WRITE_ALL_ARGS = {"touch"}


def _shell_write_targets(command: str) -> list[str]:
    """Paths a shell command WRITES, as far as a token scan can tell (ADR-0140).

    ``RecipeCursor`` keyed "a runnable file was written" on the write/edit TOOLS alone, so a model
    that writes through the shell -- ``cat > solver.py << 'PYEOF'``, ``sed -i … test_x.py`` -- never
    armed the verify-before-finish gate at all. Measured on a live 35B model, which does exactly
    this: shell calls were 63% of its tool use and it appended a whole test file by heredoc.

    Recognized shapes, chosen because they are the ones models actually emit: a ``>``/``>>``
    redirect (which also covers every heredoc form, since ``cat > f << 'EOF'`` carries the
    redirect), ``tee``, and the verb tables above. Everything else is ignored here, a write hidden
    inside ``python -c`` or a ``patch`` stream among it: the cursor finds such a write by what the
    files hold before and after the command (:meth:`RecipeCursor.before`, ADR-0498).

    Returns raw tokens; the caller applies the SAME runnable test as :func:`_runnable_path`, so
    ``pytest > out.log`` and ``echo x >> notes.md`` arm nothing. Nor does the ``cp a.py b.py`` in a
    README that a here-document writes: such a text counts only where the command can run it, that
    is where a shell reads it or it goes into a script (ADR-0460).
    """
    written = _written_in(without_texts(command))
    by_steps = _written_by_steps(command)
    if runs_a_shell(command) or any(map(_is_runnable_target, written + by_steps)):
        written = _written_in(command)
    # ``echo x > a.py; ls`` keeps its ``;`` glued to ``a.py`` there. The grammar knows better.
    return written + [path for path in by_steps if path not in written]


def _written_in(command: str) -> list[str]:
    targets: list[str] = []
    for seg in _segments(command):
        if not seg:
            continue
        head = _interpreter_name(seg[0])
        args = seg[1:]
        # 1. redirects, in both spellings: `> path` and `>path` (and the `>>` append forms).
        for i, raw in enumerate(seg):
            token = raw.strip().strip("'\"")
            if not token.startswith(">"):
                continue
            rest = token.lstrip(">")
            if rest:
                targets.append(rest)
            elif i + 1 < len(seg):
                targets.append(seg[i + 1])
        # 2. `tee path` / `tee -a path`
        if head == "tee":
            targets.extend(a for a in args if not a.startswith("-"))
        args = _folder_last([head, *args])[1:]
        # 3. verbs whose last argument is the destination. `sed` only with an in-place flag --
        #    a plain `sed script file` READS the file and writes to stdout.
        if head in _SHELL_WRITE_LAST_ARG:
            if head == "sed" and not any(a.startswith("-i") for a in args):
                continue
            positional = [a for a in args if not a.startswith("-")]
            # For sed the script itself is positional; the destination is still the LAST token.
            if positional:
                targets.append(positional[-1])
        # 4. verbs that write every argument.
        if head in _SHELL_WRITE_ALL_ARGS:
            targets.extend(a for a in args if not a.startswith("-"))
    return [t.strip().strip("'\"") for t in targets if t.strip()]


def _written_by_steps(command: str) -> list[str]:
    """The files that the commands of a line write, as :func:`steps` reads it, each once."""
    found: dict[str, None] = {}
    for step in steps(command):
        if place := _destination(step.words):
            found[place] = None
        for path in [*step.writes, *_tees(step.words), *_sed_edits(step.words)]:
            found[path] = None
    return [path for path in found if path[:1] != "$"]


def _sed_edits(words: list[str]) -> list[str]:
    """The files that an in-place ``sed`` is given: it writes each one, not the last one only."""
    if _program(words[0]) != "sed" or not _edits_in_place(words):
        return []
    parts = _sed_parts(words)
    return [path for path in parts[1] if path] if parts else []


def _destination(words: list[str]) -> str:
    """The file that ``cp``, ``mv``, ``install`` or ``sed -i`` writes: the last of its words."""
    words = _folder_last(words)
    program, given = _program(words[0]), [word for word in words[1:] if word[:1] != "-"]
    writes = program in _SHELL_WRITE_LAST_ARG and (program != "sed" or _edits_in_place(words))
    return given[-1] if writes and given else ""


def _folder_last(words: list[str]) -> list[str]:
    """``cp a.py bak/`` for ``cp -t bak a.py`` and ``cp --target-directory=bak a.py``."""
    if _program(words[0]) not in ("cp", "install", "mv"):
        return words
    for at, word in enumerate(words):
        option = re.fullmatch(r"(?:-[a-zA-Z]*t|--target-directory(?:=|$))(.*)", word)
        if option and at:
            folder = option[1] or "".join(words[at + 1 : at + 2])
            return [*words[:at], *words[at + (1 if option[1] else 2) :], f"{folder}/"]
    return words


def _edits_in_place(words: list[str]) -> bool:
    return any(re.match(r"-\w*i|--in-place", word) for word in words[1:])


def _tees(words: Iterable[str]) -> list[str]:
    program, *given = words
    return [word for word in given if word[:1] != "-"] if _program(program) == "tee" else []


#: Programs that hand on the text of a file or of a pipe, whole or in part, but no other text.
_HANDS_ON_TEXT = frozenset(
    {
        *("base64", "cat", "cut", "dos2unix", "egrep", "fgrep", "grep", "gunzip", "gzip", "head"),
        *("iconv", "less", "more", "rg", "strings", "tac", "tail", "tar", "tee", "unzip", "xz"),
        "zcat",
    }
)
#: Programs that change the text they are given.
_CHANGES_TEXT = frozenset({"awk", "envsubst", "gawk", "nl", "sed", "sort", "tr", "uniq"})
#: Programs that get a file from somewhere else.
_FETCHES = frozenset(
    {
        *("aws", "az", "cp", "curl", "docker", "gcloud", "gh", "git", "gsutil", "hg", "install"),
        *("kubectl", "mv", "podman", "rsync", "scp", "sftp", "ssh", "svn", "wget"),
    }
)
#: What fills a variable with a text that the command does not show.
_FILLED = re.compile(r"\b(?:mapfile|read|readarray)\b|\$\(|`|<\(")
#: Programs that change a file as a patch or a script says, and code that writes one.
_PATCHES = frozenset({"ed", "ex", "patch"})
_WRITES_A_FILE = re.compile(
    r"\bopen\([^()]*,\s*(?:mode\s*=\s*)?['\"][rb]*[wax+]|\.write(?:_text|_bytes|lines)?\(|\bwriteFile"
    r"|\bfileinput\b|\bos\.(?:rename|replace)\(|\bshutil\."
)
#: Code that unpacks an archive, whose files it does not name.
_UNPACKS_CODE = re.compile(r"\bextractall\(|\bunpack_archive\(")
#: And code that downloads one, appends to one, or opens one for writing under a path that it puts
#: together: ``open(os.path.join(d, "a.py"), "w")``.
_WRITES_UNSEEN = re.compile(
    _WRITES_A_FILE.pattern
    + r"|\burlretrieve\b|\bwriteTextFile\b|\bappendFile|\bcreateWriteStream\b|\bcopyFile"
    + r"|\brenameSync\b|\bopen\(.{0,200}?,\s*(?:mode\s*=\s*)?['\"][rb]*[wax+]"
    + r"|"
    + _UNPACKS_CODE.pattern
)
#: What may stand for a script in a command or in a text: ``open("src/a.py", "w")``, ``of=a.sh``.
#: It starts where a word starts: to try every place in a long word takes too long.
_SCRIPT_NAMED = re.compile(
    r"(?<![\w.~+/\\-])[\w.~+/\\-]*\.(?:"
    + "|".join(ext[1:] for ext in _INTERPRETER_BY_EXT)
    + r")\b",
    re.IGNORECASE,
)
#: Code that writes a file, also through a program that it starts.
_SCRIPT_WRITES = re.compile(
    _WRITES_UNSEEN.pattern
    + r"|\bsubprocess\b|\bos\.(?:system|popen)\b|\bchild_process\b|\bexecSync\b|\bspawn"
    + r"|\b(?:Set-Content|Add-Content|Out-File|Invoke-(?:WebRequest|RestMethod)|DownloadFile)\b"
)
#: Git commands that take a text from elsewhere and name no file.
_GIT_TAKES = frozenset({"cherry-pick", "merge", "pull", "rebase"})
#: A place on another host or in a store: ``host:dir/``, ``user@host:x``, ``s3://bucket/``.
_FAR_PLACE = re.compile(r"(?:s3|gs|rsync)://|(?:[\w.-]+@)?[\w.-]{2,}:")
#: A script with one of these extensions, or with none that a shell is given, is read as commands.
_SHELL_SCRIPTS = frozenset({"", ".bash", ".sh"})
#: Task runners, whose ``fmt`` or ``lint`` targets format.
_TASK_RUNNERS = frozenset({"bun", "just", "make", "npm", "pnpm", "task", "yarn"})
#: Git commands that put a text back from the repository.
_RESTORES = frozenset({"checkout", "reset", "restore", "stash", "switch"})
#: Programs that rewrite files for a living.
_FORMATTERS = frozenset(
    {
        *("autoflake", "autopep8", "black", "dos2unix", "eslint", "gofmt", "isort", "prettier"),
        *("pyupgrade", "ruff", "shfmt", "unix2dos", "yapf"),
    }
)
#: The files that a patch writes.
_PATCH_WRITES = re.compile(r"^\+\+\+ ([^\t\n]+)", re.MULTILINE)
#: A file that is read for the names in it, or for what a patch writes, is not larger than this.
_READ_AT_MOST = 200_000
#: A line that may be such a text: ``$(git show HEAD:a.py)``, ``"$text"``.
_FILLED_LINE = re.compile(r"^[ \t]*[\"']?(?:\$[({\w]|`)", re.MULTILINE)
#: A here-document whose ending is not quoted, or a here-string.
_FILLS_IN_TEXTS = re.compile(r"<<<|<<-?[ \t]*[^\s'\"\\<-]")


def _only_prints(words: list[str]) -> bool:
    """``sed -n 1,20p``, which changes nothing that it prints."""
    script = "".join(word for word in words[1:] if word[:1] != "-" and word.endswith("p"))
    return "-n" in words and bool(re.match(r"[\d,$;p]+$|/[^/]*/", script))


def _rewrites(command: str, base: str) -> bool:
    """Whether a command changes the text of ``base`` in a way that is no write to the reader of
    :func:`_shell_write_targets`: ``patch a.py``, ``perl -pi a.py``, or code that names the file and
    writes one."""
    for step in steps(command):
        words, text = _behind_xargs(step.words), " ".join([*step.words, step.reads])
        if words and _mentions(text, base):
            program = _program(words[0])
            in_place = program in ("gawk", "perl", "ruby") and _edits_in_place(words)
            if program in _PATCHES or in_place or words[:2] == ["git", "apply"]:
                return True
            if program not in _HANDLERS and _WRITES_A_FILE.search(text):
                return True
    return False


def _applies_patches(command: str) -> bool:
    """Whether a command changes files as a patch says: ``patch``, ``git apply``, ``git am``."""
    for step in steps(command):
        words = _behind_xargs(step.words)
        program = _program(words[0]) if words else ""
        if program in _PATCHES or (program == "git" and {"apply", "am"} & {*words}):
            return True
    return False


def _may_write_unseen(command: str) -> bool:
    """Whether a command may write a script in a way that the reader of shell writes does not see
    (:func:`_shell_write_targets`): code that writes a file, a patch, a change in place, a program
    that says in an option where it writes, as `dd` and `wget` do, or one that unpacks."""
    if _WRITES_UNSEEN.search(command) or _applies_patches(command):
        return True
    for step in steps(command) + in_substitutions(command):
        words = _behind_xargs(step.words)
        program = _program(words[0]) if words else ""
        if program in ("dd", "wget") or (program == "curl" and any(_saved_by(words))):
            return True
        if words and _unpacks(words):
            return True
        if program in ("awk", "gawk", "perl", "ruby", "sed") and _edits_in_place(words):
            return True
    return False


#: curl's short options that take no value. Only these may stand before `o`, `O`, `J` or `K` in
#: one word: `-HAccept:JSON` is a header, not `-J`.
_CURL_FLAGS = "0-9#:aBfgGiIjJkLlMnNOpqRsSvVZ"


def _saved_by(words: list[str]) -> tuple[set[str], bool]:
    """What one `curl`, `wget` or `dd` saves, by the names that its words tell, and whether it
    may also save under a name that they do not tell."""
    program = _program(words[0])
    if program == "dd":
        names, untold = {word[3:] for word in words if word.startswith("of=")}, False
    else:
        letter, flags = ("o", _CURL_FLAGS) if program == "curl" else ("O", "a-zA-Z0-9#:")
        flag = re.compile(rf"-[{flags}]*{letter}|--output(?:-document)?")
        stuck = re.compile(
            rf"(?:-[{flags}]*?{letter}|--output(?:-document)?=)(.+)", re.DOTALL
        )  # `-oa.py`, `-qO-`
        names = {match[1] for word in words[1:] if (match := stuck.fullmatch(word))}
        names |= {after for left, after in itertools.pairwise(words) if flag.fullmatch(left)}
        addresses = {w.split("?")[0].rstrip("/").rsplit("/", 1)[-1] for w in words if "://" in w}
        untold = False
        if program == "curl":
            by_address = rf"-[{flags}]*O[{flags}]*|--remote-name(?:-all)?"
            if any(re.fullmatch(by_address, word) for word in words):
                names |= addresses
                untold = not addresses  # `curl -O "$(cat url.txt)"`
            by_server = rf"-[{flags}]*[JK][{flags}]*|--remote-header-name|--config(?:=.*)?"
        else:
            if not names and "--spider" not in words:
                names, untold = addresses, not addresses  # `wget -i -`, `wget "$url"`
            by_server = (
                r"-[a-zA-Z]*[ir]|--(?:recursive|mirror|content-disposition|trust-server-names"
                r"|config(?:=.*)?|input-file(?:=.*)?)"
            )
        untold = untold or any(re.fullmatch(by_server, word) for word in words)
    return names, untold or any(set("$`{") & set(name) for name in names)


#: The options of a copy that take the next word, for each program that copies to or from elsewhere.
_TRANSFER_VALUES = {
    "aws": frozenset(
        {"--acl", "--cache-control", "--content-type", "--endpoint-url", "--exclude", "--include"}
        | {"--profile", "--region", "--sse", "--storage-class"}
    ),
    "gsutil": frozenset({"-h", "-o"}),
    "rclone": frozenset({"--config", "--exclude", "--filter", "--include"}),
    "rsync": frozenset(
        {"-e", "-f", "--exclude", "--filter", "--include", "--password-file", "--rsh"}
    ),
    "scp": frozenset({"-c", "-F", "-i", "-J", "-l", "-o", "-P", "-S"}),
    "sftp": frozenset({"-b", "-c", "-F", "-i", "-J", "-l", "-o", "-P", "-S"}),
}


def _operands(words: list[str]) -> list[str]:
    """The words of a copy that are no option and no value of one."""
    takes = _TRANSFER_VALUES[_program(words[0])]
    return [w for left, w in itertools.pairwise(words) if w[:1] != "-" and left not in takes]


def _unpacks(words: list[str]) -> bool:
    """Whether one command writes files that no word of it shows: those of an archive that it
    unpacks, or those that it copies from another host or from a store."""
    program, rest = _program(words[0]), words[1:]
    if program in ("bsdtar", "tar"):
        flags = [*rest[:1], *(word for word in rest[1:] if word[:1] == "-")]  # `tar xzf`
        return any(f in ("--extract", "--get") or (f[:2] != "--" and "x" in f) for f in flags)
    if program == "unzip":
        return not any(re.fullmatch(r"-[a-zA-Z]*[lptvZ][a-zA-Z]*", word) for word in rest)
    if program not in _TRANSFER_VALUES:
        return False
    operands = _operands(words)
    if program == "aws" and "s3" not in operands:  # an option may stand before it
        return False  # `aws lambda update-function-code --zip-file fileb://f.zip`
    far = next((at for at, word in enumerate(operands) if _FAR_PLACE.match(word)), None)
    if far is None:
        return False
    # What goes out writes nothing here: from the first far word on, each one is far.
    return program == "sftp" or not all(map(_FAR_PLACE.match, operands[far:]))


def _writes_files(script: str, text: str) -> bool:
    """Whether a script may write a file, as far as its text tells."""
    if os.path.splitext(script)[1].lower() in _SHELL_SCRIPTS:
        return bool(_shell_write_targets(text)) or _may_write_unseen(text)
    return _SCRIPT_WRITES.search(text) is not None


def _run_files(words: list[str]) -> list[str]:
    """The files that one command runs, as it names them: ``python fetch.py``, ``bash fetch``,
    ``python -m tools.fetch``."""
    words = _behind_xargs(words)
    if not words:
        return []
    files = {_basename_any(word): word for word in words}
    for module in [*words, *_IMPORTED_MODULES.findall(" ".join(words))]:
        parts = module.split(".")
        files.setdefault(parts[-1] + ".py", "/".join(parts) + ".py")
    shell = _program(words[0]) in SHELLS
    return [
        files[base]
        for base in _run_by(words, set(files))[0]
        if _is_runnable_target(base) or (shell and files[base] != words[0])
    ]


def _named_folders(words: list[str]) -> list[str]:
    """Where ``git -C sub apply``, ``git apply --directory=sub`` and ``patch -d sub`` write."""
    flags = ("-d" if _program(words[0]) == "patch" else "-C", "--directory")
    found = [after for flag, after in itertools.pairwise(words) if flag in flags]
    return found + [word.partition("=")[2] for word in words if word.startswith("--directory=")]


def _formats_or_restores(command: str) -> bool:
    """Whether a command runs a formatter, also as ``uv run ruff``, ``python -m black`` or
    ``make fmt``, or a git command that puts a text back, as ``git stash`` does."""
    for step in steps(command):
        words = _behind_xargs(step.words)
        program = _program(words[0]) if words else ""
        if program == "pre-commit":
            return True
        if program in _TASK_RUNNERS and any(
            word[:1] != "-" and {"fmt", "format", "lint"} & {*re.split("[:_-]", word)}
            for word in words[1:]
        ):
            return True
        if words and _program(words[0]) in _RUNNERS and words[1:2] == ["run"]:
            words = _behind_options(words[2:])[1]
        if words and _program(words[0]) in ("npx", *_PYTHONS):
            words = _behind_options(words[1:])[1]
        if words and _program(words[0]) in _FORMATTERS:
            return True
        if words and _program(words[0]) == "git" and _RESTORES & {*words}:
            return True
    return False


def _writes_new_text(step: Step, writers: set[str]) -> bool:
    """Whether one command of a line may put into a file a text that no formatter makes, nor a git
    command that puts one back: by a patch, a download, an archive, code, or a script in
    `writers` that it runs."""
    words = _behind_xargs(step.words)
    if not words:
        return False
    program = _program(words[0])
    if program in _PATCHES or (program == "git" and (_GIT_TAKES | {"am", "apply"}) & {*words}):
        return True
    if program in ("curl", "dd", "wget"):
        names, untold = _saved_by(words)
        return untold or any(map(_is_runnable_target, names))
    if _unpacks(words) or _run_by(step.words, writers)[0]:
        return True
    if program in ("awk", "gawk", "perl", "ruby") and _edits_in_place(words):
        return True
    code = " ".join([*step.words, step.reads])
    return program not in _HANDLERS and _WRITES_UNSEEN.search(code) is not None


def _only_reformats(command: str, writers: set[str]) -> bool:
    """Whether what a command changes can only come from a formatter, or from a git command that
    puts a text back."""
    found = steps(command) + in_substitutions(command)
    return _formats_or_restores(command) and not any(_writes_new_text(s, writers) for s in found)


def _step_writes(step: Step, base: str) -> bool:
    """Whether one command of a line may write ``base`` and run no line of it."""
    words, text = _behind_xargs(step.words), " ".join([*step.words, step.reads])
    if not words:
        return False
    piped = [step.words, *map(list, step.into)]
    targets = [*step.writes, _destination(step.words), *itertools.chain(*map(_tees, piped))]
    if base in map(_basename_any, targets):
        return True
    program = _program(words[0])
    if program in ("curl", "dd", "wget"):
        return base in map(_basename_any, _saved_by(words)[0])
    if not _mentions(text, base):
        return False
    if program in _PATCHES or program == "install":
        return True
    if program in ("awk", "gawk", "perl", "ruby", "sed") and _edits_in_place(words):
        return True
    return program not in _HANDLERS and _WRITES_UNSEEN.search(text) is not None


def _writes_unnamed(step: Step, writers: set[str]) -> bool:
    """Whether one command of a line may write a file that it does not name: a patch, ``git
    checkout``, a name that a server picks, an archive, code, or a script in ``writers`` that it
    runs."""
    words = _behind_xargs(step.words)
    if not words:
        return False
    if _unpacks(words):
        return True
    program = _program(words[0])
    if program in _PATCHES:
        return True
    if program == "git":
        return bool((_RESTORES | _GIT_TAKES | {"am", "apply"}) & {*words})
    if program in ("curl", "dd", "wget"):
        return _saved_by(words)[1]
    if _run_by(step.words, writers)[0]:
        return True
    code = " ".join([*step.words, step.reads])
    return program not in _HANDLERS and _WRITES_UNSEEN.search(code) is not None


def _may_have_written(step: Step, base: str, writers: set[str] | None) -> bool:
    """Whether one command of a line may write ``base`` and run no line of it. With ``writers`` the
    line wrote its text: then also where the command may write it without naming it."""
    if _step_writes(step, base):
        return True
    if writers is None or base in _run_by(step.words, {base})[0]:
        return False
    return _writes_unnamed(step, writers)


def _runs_after_writing(command: str, base: str, writers: set[str] | None = None) -> bool:
    """Whether a command runs ``base`` behind its last write of it (:func:`_may_have_written`)."""
    ran = False
    for step in steps(command):
        if _may_have_written(step, base, writers):
            ran = False
        elif base in _run_by(step.words, {base})[0]:
            ran = True
    return ran


def _whole_text(path: str) -> str | None:
    """The text of a file that is not large, or None if it cannot be read whole."""
    try:
        info = os.stat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _READ_AT_MOST:
            return None  # a pipe or a device: to read one can hang
        with open(path, encoding="utf-8", errors="replace") as file:
            return file.read()
    except (OSError, ValueError):  # it is gone, or no file can have the name
        return None


def _read_small(path: str) -> str:
    """The text of a file that is not large, or nothing."""
    return _whole_text(path) or ""


def _starts_for(command: str, path: str) -> str | None:
    """:func:`_starts_in` for one file that a command writes: what it writes before its first
    ``cd`` starts where the command does."""
    start = _starts_in(command)
    if start is not None:
        return start
    moved = False
    for step in steps(command):
        moved = moved or _program(step.words[0]) in ("cd", "popd", "pushd")
        if moved and path in itertools.chain(step.words, step.writes, *step.into):
            return None
    return ""


def _origins(
    command: str, whose: Callable[[str], bool | None], foreign: Callable[[str], bool]
) -> Callable[[str], bool | None]:
    """Tells of each path that a shell command wrote whether its text is the turn's.

    It is where the command itself gives the text (a here-document, ``echo``), changes the file in
    place, or takes the text from a file that holds the turn's (``whose``). It is not where the text
    only comes from somewhere else: ``git show main:a.py > a.py``, ``cp old.py a.py``. As far as
    anybody can tell, such a file is there to be read. None in doubt: ``gen.py > a.py``, and where a
    command changes a text that is ``foreign``: fetched, or in doubt itself.
    """
    line = [step._replace(words=_folder_last(step.words)) for step in steps(command)]
    adds = re.search(r">>|<>|\btee\b[^|;&]* -a", command)
    texts = _HANDS_ON_TEXT | _CHANGES_TEXT

    def changes(words: list[str]) -> bool:
        return _program(words[0]) in _CHANGES_TEXT and not _only_prints(words)

    writers: dict[str, list[int]] = {}  # the commands of the line that write a file
    for at, step in enumerate(line):
        stages = [step.words, *map(list, step.into)]
        wrote = {*step.writes, _destination(step.words), *itertools.chain(*map(_tees, stages))}
        if _program(step.words[0]) == "touch":
            wrote |= set(step.words[1:])
        for path in wrote:
            writers.setdefault(path, []).append(at)

    @cache
    def made(path: str, upto: int) -> bool | None:
        """What the first commands of the line made of a file. Without one it is what it was."""
        found: set[bool | None] = set()
        touched = False
        before = [at for at in writers.get(path, ()) if at < upto]
        for at in before:
            step = line[at]
            into = [list(stage) for stage in step.into]
            tee = next((i for i, stage in enumerate(into) if path in _tees(stage)), None)
            here = path in _tees(step.words)
            if _program(step.words[0]) == "touch" and path in step.words[1:]:
                touched = True  # an empty file, or one that keeps its text
                continue
            # ``cat a | tee x.py | sh``: what stands behind it does not matter to ``x.py``.
            behind = [] if here else into[:tee]
            if not all(_program(stage[0]) in texts for stage in behind):
                continue  # only what the last program makes of it goes into the file
            words = _behind_xargs(step.words)
            program = _program(words[0]) if words else ""
            fed = any(tuple(step.words) in other.into for other in line[:at])
            if program == "sed" and _edits_in_place(words):
                found.add(None if foreign(path) else True)
                continue
            given = [word for word in words[1:] if word[:1] != "-" and word != path]
            copies = program in texts | {"cp", "install", "mv"}
            sources = {made(word, at) for word in given} if copies else set()
            prints = program in ("echo", "printf")
            text = "\n".join(given) if prints else step.reads
            if prints or (text and program in texts):
                literal = not prints and not _FILLS_IN_TEXTS.search(command)
                hidden = not literal and _FILLED.search(command) and _FILLED_LINE.search(text)
                found.add(None if hidden or (adds and foreign(path)) else True)
            elif copies and "/dev/stdin" in given:
                found.add(None)  # ``install /dev/stdin a.py <<E``: nobody can tell what came in
            elif sources - {False}:
                found |= sources - {False}
            elif program in _FETCHES | texts and not changes(words):
                # Without a file it hands on what comes through the pipe.
                if program in _FETCHES or any(not word.isdigit() for word in given):
                    found.add(None if any(map(changes, behind)) else False)
            elif program in _CHANGES_TEXT:
                found |= set() if fed else {None}
            else:
                return None
        if not before:
            return whose(path)
        if touched and not found:
            return whose(path) if foreign(path) else True
        return found.pop() if len(found) == 1 else None

    def origin(path: str) -> bool | None:
        try:
            # Of a write that the grammar does not see nobody can tell.
            return made(path, len(line)) if path in writers else whose(path) or None
        except RecursionError:
            return None

    return origin


#: Programs that hand on the whole text of one file.
_HANDS_ON_ALL = frozenset({"cat", "cp", "install", "mv", "tee"})


def _made_from(command: str) -> dict[str, tuple[set[str], bool]]:
    """The files that a line writes, in order, each with the words that may name what it is made of
    and whether it is a whole file: ``cp a.py b.py``, but not ``grep -v x a.py > b.py``."""
    found: dict[str, tuple[set[str], bool]] = {}
    for step in steps(command):
        words = _folder_last(step.words)
        stages = [words, *map(list, step.into)]
        for path in {*step.writes, _destination(words), *itertools.chain(*map(_tees, stages))}:
            if not path:
                continue
            before, whole = found.get(path, (set(), True))
            given = before | {word for word in words[1:] if word[:1] != "-" and word != path}
            whole = whole and _program(words[0]) in _HANDS_ON_ALL and len(given) < 2
            found[path] = given, whole
    return found


class _Copy(NamedTuple):
    """A file that a command makes with the text of another one: ``cp a.py b.py``, and with ``mv``
    the other one is gone. ``touch a.py`` leaves ``a.py`` the text it has."""

    source: str
    target: str
    moved: bool
    #: Whether that has happened when the command ended without an error.
    proven: bool
    #: Whether the folder is known that a relative path starts in.
    placed: bool


def _starts_in(command: str) -> str | None:
    """The folder that the relative paths of a command start in, from the one that every command
    starts in: ``src`` for ``cd src && cp a.py b.py``. None where that is not plain to see."""
    found = steps(command)
    moves = [step for step in found if _program(step.words[0]) in ("cd", "popd", "pushd")]
    if not moves:
        return ""
    first, given = moves[0], moves[0].words[1:]
    plain = (
        moves == found[:1] and first.proven and not first.into and _program(first.words[0]) == "cd"
    )
    if not plain or len(given) != 1 or given[0].startswith("-") or "(" in without_texts(command):
        return None
    return given[0] if set("$`~").isdisjoint(given[0]) else None


def _copies(command: str, written: list[str]) -> dict[str, _Copy]:
    """Those of the ``written`` paths (:func:`_shell_write_targets`) that only get the text of one
    other file, which the command does not write itself."""
    found: dict[str, _Copy] = {}
    folder = _starts_in(command)
    placed = folder is not None
    for step in steps(command):
        program = _program(step.words[0])
        names = [word for word in _folder_last(step.words)[1:] if not word.startswith("-")]
        given = [posixpath.join(folder or "", name) for name in names]
        if program == "touch":
            for name, path in zip(names, given, strict=True):
                found[name] = _Copy(path, path, False, step.proven, placed)
        elif program in ("cp", "mv") and len(given) == 2:
            for path, copy in found.items():  # `mv b.py a.py && cp c.py b.py`: b.py is there again
                if _basename_any(copy.source) == _basename_any(names[1]):
                    found[path] = copy._replace(moved=False)
            source, target = given
            found[names[1]] = _Copy(source, target, program == "mv", step.proven, placed)
    once = {path for path in found if written.count(path) == 1}
    changed = {_basename_any(path) for path in written if path not in once}
    return {
        path: copy
        for path, copy in found.items()
        if changed.isdisjoint(map(_basename_any, (path, copy.source)))
    }


#: Programs that leave the text of a file they are given as it is, or no file at all. One that may
#: change it in place, such as a formatter, is not among them.
_LEAVES_THE_TEXT = frozenset(
    {
        *(":", "[", "[[", "ast", "bandit", "basename", "cat", "cd", "chmod", "chown", "cksum"),
        *(
            "cmp",
            "compileall",
            "cut",
            "diff",
            "dir",
            "dirname",
            "dis",
            "du",
            "echo",
            "egrep",
            "false",
        ),
        *("fgrep", "file", "flake8", "grep", "head", "hexdump", "less", "ls", "md5sum", "mkdir"),
        *("more", "mypy", "nl", "od", "printf", "pushd", "pwd", "py_compile", "pycodestyle"),
        *("pydocstyle", "pyflakes", "pylint", "pyright", "readlink", "realpath", "rg", "rm"),
        *("sha1sum", "sha256sum", "shasum", "shellcheck", "stat", "strings", "tabnanny", "tac"),
        *("tail", "test", "touch", "tr", "true", "type", "uniq", "wc", "which"),
    }
)
#: And these with one of these words behind them.
_LEAVES_IF = {"git": {"add", "blame", "commit", "diff", "log", "ls-files", "show", "status"}}
#: The options with which cp and mv still copy or move whatever is there.
_PLAIN_COPY = re.compile(r"-[Rafprv]+|--(?:archive|force|preserve(?:=.*)?|recursive|verbose)")
#: ``{a,b}.py``: what stands in front of the braces, in them and behind them.
_ALTERNATIVES = re.compile(r"([^\s{}]*)\{([^\s{}]*,[^\s{}]*)\}([^\s{}]*)")


def _mentions(text: str, base: str) -> int:
    """How often a text names ``base``, in any folder, also as ``*.py`` or ``{a,b}.py``."""

    def each(match: re.Match[str]) -> str:
        return " ".join(match[1] + part + match[3] for part in match[2].split(","))

    names = _NAMES.findall(_ALTERNATIVES.sub(each, _IN_BRACES.sub(r"$\1", text)))
    return sum(bool(_matching(name, {base})) for name in names)


def _leaves_the_text(words: list[str]) -> bool:
    """Whether a command changes no file that it is given, or only as a write that is seen."""
    words = _behind_xargs(words)
    if not words:
        return True  # `xargs` alone prints
    program, given = _tool(words), [word for word in words[1:] if not word.startswith("-")]
    options = [word for word in words[1:] if word.startswith("-")]
    if program in ("cp", "mv"):
        # Into a folder, the new file has a name that no word tells.
        plain = all(map(_PLAIN_COPY.fullmatch, options))
        return plain and len(given) == 2 and _is_runnable_target(given[1])
    if program == "sed":
        return not any(re.match(r"-\w*i|--in-place", option) for option in options)
    if check := _CHECK_OPTIONS.get(program):
        return any(map(check.fullmatch, _behind_options(words[1:])[0]))
    return program in _LEAVES_THE_TEXT or "".join(given[:1]) in _LEAVES_IF.get(program, ())


def _is_changed(command: str, base: str, before: bool, *, well: bool) -> bool:
    """Whether ``base`` may hold another text behind a command than the one that ran, if that was
    so ``before`` it. What names the file may have changed it, unless it is known not to. A run of
    it, or a copy to it, that has ended ``well`` makes it known again."""
    changed, named = before, 0
    for step in steps(command) + in_substitutions(command):
        fills = set(map(_basename_any, step.writes)) - {"null"}
        inside = _mentions(" ".join([*step.words, step.reads]), base)
        named += inside + _mentions(" ".join(step.writes), base)
        once = inside == (base in map(_basename_any, step.words))
        if once and base in _run_by(step.words, {base})[0]:
            changed = changed and not (well and step.proven)
        elif inside:
            through = [step.words, *map(list, step.into)]
            # Its name, or a text with it, goes to a file or a variable that is used here again.
            used = any(_mentions(command, name) > (name[:1] != "$") for name in fills - {base})
            if used or not all(map(_leaves_the_text, through)):
                changed = True
            elif _program(step.words[0]) in ("cp", "mv"):
                source, target = map(_basename_any, step.words[-2:])
                if source != base == target:
                    changed = not (well and step.proven)
        changed = changed or base in fills
    return changed or _mentions(command, base) > named


def _is_runnable_target(path: str) -> bool:
    """The runnable test of :func:`_runnable_path`, reusable for a path with no tool result."""
    if _basename_any(path).lower() in _NOT_RUNNABLE_BASENAMES:
        return False
    return os.path.splitext(path)[1].lower() in _INTERPRETER_BY_EXT


def _runnable_path(call: ToolCall, result: ToolResultBlock) -> str | None:
    """The path a successful write/edit touched IF it is a runnable script, else ``None``.

    "Runnable" = an extension in :data:`_INTERPRETER_BY_EXT` (``.py``/``.js``/``.ts``/
    ``.sh``/``.rb``/``.ps1``/...) that is not package plumbing
    (:data:`_NOT_RUNNABLE_BASENAMES`). A write of such a file arms the verify-before-finish gate.
    """
    path = _written_path(call, result)
    return path if path is not None and _is_runnable_target(path) else None


def _written_path(call: ToolCall, result: ToolResultBlock) -> str | None:
    """The path a successful write/edit touched, if it says so."""
    for told in (result.data, call.arguments):
        if isinstance(told, dict) and isinstance(told.get("path"), str):
            return str(told["path"])
    return None


def _package_root(directory: str) -> tuple[str, list[str]]:
    """Walk up from ``directory`` while each level is a package (has an ``__init__.py``).

    Returns ``(root, parts)``: the first non-package ancestor — the directory Python must run
    from for the package's absolute imports to resolve — and the package path down from it.
    ``parts`` is empty when ``directory`` is not a package.
    """
    parts: list[str] = []
    current = os.path.abspath(directory)
    while os.path.isfile(os.path.join(current, "__init__.py")):
        parent, name = os.path.split(current)
        if not name or parent == current:
            break
        parts.insert(0, name)
        current = parent
    return current, parts


def _python_exe() -> str | None:
    """The Python the harness runs a ``.py`` with: first PATH candidate, else ``sys.executable``."""
    for exe in _INTERPRETER_BY_EXT[".py"]:
        if shutil.which(exe):
            return exe
    return f'"{sys.executable}"' if sys.executable else None


def _python_run_command(path: str) -> str | None:
    """The package- and test-aware run command for a written ``.py``, or None for a plain script.

    A module INSIDE a package (``pkg/cli.py`` beside ``pkg/__init__.py``) cannot run as
    ``py "pkg/cli.py"``: its own directory becomes ``sys.path[0]`` and its first absolute
    import of ``pkg`` fails — a failure the harness manufactures, then blames on the model
    (measured 2026-09-05: three identical ``ModuleNotFoundError`` runs, then ``recipe_stalled``
    over a working CLI). It runs as ``cd "<root>"; py -m pkg.cli``. A test module runs under
    the test runner (``cd "<root>"; pytest -q "<path>"``). The ``;`` separator is the one both
    harness shells accept (bash, and Windows PowerShell 5 has no ``&&``). Both forms are
    credited — :func:`_executed_targets` reads the ``-m`` module path, :func:`_runs_test_suite`
    the runner (ADR-0114).
    """
    directory, basename = os.path.split(os.path.abspath(path))
    root, parts = _package_root(directory)
    if _TEST_MODULE_RE.match(basename):
        if not parts and os.path.basename(directory).lower() in {"tests", "test"}:
            root = os.path.dirname(directory)  # the package under test lives beside tests/
        if shutil.which("pytest"):
            return f'cd "{root}"; pytest -q "{path}"'
        if sys.executable and importlib.util.find_spec("pytest") is not None:
            return f'cd "{root}"; "{sys.executable}" -m pytest -q "{path}"'
        return None  # no runner available: fall through to the plain script run
    if parts:
        exe = _python_exe()
        if exe is None:
            return None
        module = ".".join([*parts, os.path.splitext(basename)[0]])
        if not _has_main_guard(path):
            # A module with no ``__main__`` block is a LIBRARY: running it executes nothing on
            # purpose, and running it with ``-m`` after the package's ``__init__`` imported it
            # makes runpy warn "'pkg.mod' found in sys.modules after import of package 'pkg'" at
            # exit 0 -- a warning the harness manufactures, injects as "[harness] I ran the file
            # to verify it", and a small model then spends 15-45 calls "fixing" (measured
            # 2026-09-13, ADR-0166: 4 of 4 long 06 runs on the 35B, same trigger, same first
            # response). Importing it is the verification a library admits, and it is credited
            # like ``-m`` (:func:`_executed_targets`).
            return f'cd "{root}"; {exe} -c "import {module}"'
        return f'cd "{root}"; {exe} -m {module}'
    return None


_MAIN_GUARD = re.compile(r"__name__\s*==\s*['\"]__main__['\"]")


def _has_main_guard(path: str) -> bool:
    """Whether a ``.py`` file carries an ``if __name__ == "__main__":`` block.

    Unreadable files count as scripts (the ``-m`` form, today's behavior) so a permission or
    encoding problem never silently downgrades a CLI's verification to an import.
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return _MAIN_GUARD.search(fh.read()) is not None
    except OSError:
        return True


def resolve_run_command(path: str) -> str | None:
    """A shell command that runs ``path`` with an available interpreter, or None if none.

    Picks the interpreter from the file's extension (:data:`_INTERPRETER_BY_EXT`) and the
    first candidate present on PATH (``shutil.which``) — e.g. ``py "x.py"``, ``node "x.js"``,
    ``bash "x.sh"``. Used by the harness-issued verification run so the right interpreter is
    chosen deterministically; returns None when none resolves so the caller falls back to
    nudging the model rather than manufacturing a failing run.

    A ``.py`` runs the way Python actually runs it (:func:`_python_run_command`): a module
    inside a package as ``cd "<root>"; py -m pkg.mod``, a test module under the test runner,
    and only a plain script as ``py "x.py"``.

    For ``.py`` there is a guaranteed last resort: the interpreter currently running Zak Code
    (``sys.executable``) can always run a written ``.py``, even when no bare ``py``/``python``
    is on PATH (a Windows venv whose ``Scripts`` dir isn't on PATH, or an embedded/isolated
    interpreter launched by absolute path). ``sys.executable`` is an absolute path; its
    ``.exe`` suffix is normalized off by :func:`_executed_targets`, so the run is still
    credited as executing the file.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".py":
        special = _python_run_command(path)
        if special is not None:
            return special
    for exe in _INTERPRETER_BY_EXT.get(ext, ()):
        if shutil.which(exe):
            if exe == "deno":  # deno runs a script via the `run` subcommand, not directly
                return f'deno run "{path}"'
            return f'{exe} "{path}"'
    if ext == ".py" and sys.executable:
        return f'"{sys.executable}" "{path}"'
    return None


#: How a command stands (``_note_runs``) when nothing in its ending speaks against the script.
_ENDED_WELL = frozenset({"ended with exit code 0", "ended without an error"})
#: And how one stands that was sent to the background, until it is known to have ended.
_RUNS_ON = "is in the background"


#: What a reply may hold that is not said to the reader: a span of reasoning, a comment.
_UNSAID_RE = re.compile(r"(?s)<think>.*?(?:</think>|\Z)|<!--.*?(?:-->|\Z)")
_FENCE_RE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")


#: What makes a command start in a folder that no ``cd`` of it names, or leaves one again.
_HIDES_A_FOLDER = re.compile(r"\(|(?<!\S)(?:-C|--chdir|--directory)(?![\w-])")


def _digest(path: str) -> str | None:
    """What stands for the text of a file, or None if it cannot be read."""
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None  # a pipe or a device: to read one can hang
        with open(path, "rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    except (OSError, ValueError):
        return None


def _gives_all_of(command: str, path: str) -> bool:
    """Whether the text that a file holds stands in the command: in a here-document, say."""
    try:
        with open(path, "rb") as file:
            return file.read().strip() in command.encode(errors="replace")
    except OSError:
        return False


def _is_under(place: str, folders: list[str] | None) -> bool:
    """Whether ``place`` is one of ``folders`` or stands in one, or whether any may be (None)."""
    return folders is None or any(place == f or place.startswith(f + os.sep) for f in folders)


def _written_since(path: str, when: float) -> bool:
    """Whether a file was written or renamed after ``when``. Files carry a coarser clock than
    :func:`time.time`, so a little before it counts too."""
    try:
        info = os.stat(path)
    except (OSError, ValueError):
        return False
    return max(info.st_mtime, info.st_ctime) > when - 0.01


def _brought(text: str | None, source: str, target: str) -> bool:
    """Whether a copy of ``source`` to ``target`` brought the ``text`` that the source held before
    the command. A command that keeps texts (:func:`_keeps_own`) can write no script, so a script
    did. Another file may have been written before it was copied: it must hold that text still,
    or the file where it was moved to."""
    if text is None:
        return False
    if _is_runnable_target(source):
        return True
    moved = os.path.join(target, os.path.basename(source)) if os.path.isdir(target) else target
    return (_digest(source) or _digest(moved)) == text


class _Before(NamedTuple):
    """What the scripts held before a call ran (:meth:`RecipeCursor.before`)."""

    #: The text of each, by its whole path, as :func:`_digest` has it.
    held: dict[str, str | None]
    #: Those that a command may write without saying so (:meth:`RecipeCursor._may_write`).
    watched: set[str]
    #: Those that held a text of the turn, or one that the workspace had before the turn.
    own: set[str]
    #: Whether nothing that the command runs can bring in a text (:func:`_keeps_own`).
    keeps: bool


#: A name that the shell fills in: ``$x``, ``${x}``, ``$(x)`` or a backtick, with no backslash
#: before it. ``$?`` and ``$1`` take no text from anywhere.
_EXPANDS = re.compile(r"(?<!\\)(?:\\\\)*(?:\$(?=[A-Za-z_{(])|`)")
#: ``bash -c '…'``: a ``cd`` in it does not move what stands behind it.
_SHELL_C = re.compile(r"\b(?:ba|da|k|z)?sh\s+-\w*c\b")
#: Options that start a command in a folder that no ``cd`` names.
_FOLDER_OPTIONS = re.compile(r"(?<!\S)(?:-C|--chdir|--directory)(?![\w-])")
#: A script that sets a shell up for a virtual environment, and a folder of programs.
_ACTIVATES = re.compile(r"(?:^|[/\\])(?:bin|Scripts)[/\\]activate(?:\.\w+)?$")
#: What the shell may put another path for: ``~``, ``{a,b}``, ``*.py``, ``$x``, and outside
#: Windows ``a\.py``.
_SHELL_FILLS = re.compile(
    r"^~|[*?\[$`]|\{[^{}]*(?:,|\.\.)[^{}]*\}" + ("" if os.sep == "\\" else r"|\\")
)
#: Options of cp, mv and install that take the next word, which may then pass for the target:
#: ``-S``, ``-m`` and the like, and a long option that is not known to take none.
_TAKES_A_WORD = re.compile(
    r"-[a-zA-Z]*[Sgmo]|--(?![^=]*=)(?!(?:archive|attributes-only|backup|compare|copy-contents"
    r"|debug|dereference|directory|exchange|force|interactive|link|no-clobber|no-copy"
    r"|no-dereference|no-target-directory|one-file-system|parents|preserve|preserve-context"
    r"|preserve-timestamps|recursive|reflink|remove-destination|strip|strip-trailing-slashes"
    r"|symbolic-link|target-directory|update|verbose|context)$)[\w-]+"
)
#: A setting that makes a command run another program, or code of its own.
_RUNS_OTHER = re.compile(
    r"(?<![\w-])(?:LD_\w+|BASH_ENV|NODE_OPTIONS|PYTHONHOME|PYTHONSTARTUP|PERL5OPT|RUBYOPT"
    r"|GIT_(?:ASKPASS|CONFIG\w*|DIR|EXEC_PATH|EXTERNAL_DIFF|INDEX_FILE|SSH\w*|TEMPLATE_DIR"
    r"|WORK_TREE))="
)
#: Options of sort that write a file, or run a program.
_SORT_WRITES = re.compile(r"-[a-zA-Z]*o.*|--o.*|--comp.*")
#: Options of eslint whose value may be code that it runs.
_ESLINT_LOADS = frozenset(
    {"-c", "--config", "-f", "--format", "--parser", "--resolve-plugins-relative-to", "--rulesdir"}
)
#: Modules that code given to node itself reaches by their names, with no ``require``.
_JS_GLOBALS = re.compile(
    r"\b(?:child_process|cluster|dgram|dns|fs|http2?|https|inspector|module|net|repl|tls|vm"
    r"|worker_threads)\b"
)
#: The options of ``uv run`` and the like that are known, so that no value of one passes for the
#: program: :data:`_VALUE_OPTIONS` and those that take no word.
_RUN_OPTIONS = _VALUE_OPTIONS | frozenset(
    {
        *("--all-extras", "--all-groups", "--all-packages", "--dev", "--exact", "--frozen"),
        *("--isolated", "--locked", "--managed-python", "--module", "--no-cache", "--no-config"),
        *("--no-default-groups", "--no-dev", "--no-editable", "--no-env-file"),
        *("--no-managed-python", "--no-progress", "--no-project", "--no-sync", "--offline"),
        *("--quiet", "--refresh", "--verbose", "-m", "-q", "-qq", "-v", "-vv"),
    }
)
_IN_BIN = re.compile(r"(?:^|[/\\])(?:\.?bin|Scripts)[/\\]")
#: Programs that change no script: they read, print, remove or set a shell up.
_ONLY_READS = (_LEAVES_THE_TEXT - {"less", "more"}) | {
    *("date", "exit", "export", "popd", "set", "sleep"),
}
#: What ``xargs`` may run and the command still bring in no text, where what comes through the pipe
#: only names files: what these read, print, remove, check or format, and ``sed`` and ``git``.
_FED_BY_PIPE = (_ONLY_READS - {"uniq"}) | _FORMATTERS | {"git", "sed"}
#: An option of ``xargs`` that takes the words from a file in place of the pipe.
_ARGS_FROM_FILE = re.compile(r"-[0oprtx]*a.*|--arg-file(?:=.*)?")
#: An option of ``xargs`` whose value :func:`_behind_xargs` may take for the program: in
#: ``xargs -E echo ./fetch.sh`` the program is ``./fetch.sh``.
_MISREAD_VALUE = re.compile(
    r"-[0oprtx]*[EJRS]|-[0oprtx]+[ILPadns]|--(?:delimiter|max-args|max-chars|max-procs|process-slot-var)"
)
#: Options of grep and rg that print only the names of files. A letter that takes a word (``-e``,
#: ``-f``, and ``-r`` of rg) may not stand before the ``l``. ``rg -L`` follows links instead.
_GREP_LISTS = re.compile(
    r"-[EFGHIPRTUZabchinoqrsuvwxyz]*[lL][a-zA-Z]*|--files-with(?:out)?-match(?:es)?"
)
_RG_LISTS = re.compile(
    r"-[FHILNPSUabchinopqsuvwxz.0]*l[a-zA-Z]*|--files(?:-with(?:out)?-match(?:es)?)?"
)
#: Flags of grep and rg that take no word of their own.
_GREP_FLAGS = re.compile(r"-[EFGHIPRTUZabchinoqrsuvwxyz]+|--[a-z-]+=.*")
_RG_FLAGS = re.compile(r"-[FHILNPSUabchinopqsuvwxz.0]+|--[a-z-]+=.*")
#: What may stand before ``--name-only`` of git diff and leave it that option.
_DIFF_FLAGS = re.compile(
    r"[^-].*|--(?:cached|merge-base|no-color|no-renames|staged)|--[a-z-]+=.*|-[Rz]"
)
#: An option that says where a checker or a formatter writes.
_OUTPUT_OPTION = re.compile(r"-o.*|--output(?:-file)?(?:=.*)?|--newfile(?:=.*)?")
#: The options of git before its command that take the next word.
_GIT_VALUES = frozenset(
    {"-c", "-C", "--config-env", "--exec-path", "--git-dir", "--namespace", "--work-tree"}
)
#: The actions of ``find`` that run a program, and those that write a file.
_FIND_RUNS = frozenset({"-exec", "-execdir", "-ok", "-okdir"})
_FIND_WRITES = frozenset({"-fls", "-fprint", "-fprint0", "-fprintf"})
#: A write that adds to a file, or leaves what stands behind it: ``>> a.py``, ``1<> a.py``,
#: ``tee -a a.py``.
_APPENDS = re.compile(r">>|<>|\btee\b[^|;&\n]*\s-(?:[a-z]*a|-append)")
#: What a script of Python may import and still be known to write no script.
_HARMLESS_MODULES = frozenset(
    {
        "__future__",
        "abc",
        "array",
        "ast",
        "bisect",
        "collections",
        "copy",
        "csv",
        "dataclasses",
        "datetime",
    }
    | {"decimal", "enum", "fractions", "functools", "hashlib", "heapq", "itertools", "json", "math"}
    | {"operator", "pprint", "random", "re", "statistics", "string", "sys", "tempfile", "textwrap"}
    | {"time", "typing", "uuid"}
)
#: Names by which a script reaches code or a module that it does not show.
_REACHES = frozenset(
    {"__builtins__", "__import__", "breakpoint", "compile", "delattr", "eval", "exec"}
    | {"getattr", "globals", "locals", "setattr", "vars"}
)
#: Attributes that lead out of an imported module, as ``codecs`` of ``json`` does.
_ESCAPES = frozenset(
    {"builtins", "codecs", "fdopen", "importlib", "inspect", "io", "open", "os", "path"}
    | {"platform", "popen", "posix", "shutil", "subprocess", "sys", "system"}
)
#: And those that lead out of anything.
_WAYS_OUT = frozenset({"__builtins__", "__dict__", "__globals__", "__subclasses__", "modules"})
#: What a script of node reaches other code, files or the network with.
_JS_REACH = re.compile(
    r"\b(?:require|import|fetch|eval|Function|globalThis|getBuiltinModule|binding|dlopen"
    r"|mainModule|WebSocket|XMLHttpRequest)\b"
)
_JS_SCRIPTS = frozenset({".cjs", ".js", ".mjs", ".ts"})


def _expands(command: str, words: Iterable[str]) -> bool:
    """Whether the shell may fill into one of ``words`` a text that the command does not show."""
    return any(_EXPANDS.search(word) and f"'{word}'" not in command for word in words)


def _printed_only(step: Step) -> bool:
    """Whether all that goes into a file of ``step`` is text that it gives itself: what ``echo`` or
    ``printf`` print, a here-document that ``cat`` or ``tee`` hands on, or nothing."""
    for number, words in enumerate([step.words, *map(list, step.into)]):
        program = _program(words[0])
        given = [word for word in words[1:] if word[:1] != "-"]
        if number == 0 and program in (":", "echo", "printf", "true"):
            continue
        if program == "cat" and not given:
            continue
        # In ``echo x | tee a.py < b.txt`` tee reads b.txt, which then stands behind a.py.
        if program == "tee" and len(given) < 2 and (number > 0 or step.reads):
            continue
        return False
    return True


def _moved(at: str | None, step: Step, unplain: bool) -> str | None:
    """The folder behind a ``cd`` or ``pushd``, or None where that is not plain to see."""
    to = step.words[1:]
    plain = not unplain and step.proven and not step.into and _program(step.words[0]) != "popd"
    if at is None or not plain or len(to) != 1 or to[0].startswith("-"):
        return None
    return os.path.join(at, to[0]) if set("$`~").isdisjoint(to[0]) else None


def _keeps_own(
    command: str, place: Callable[[str], str], folder: str | None = "", depth: int = 0
) -> bool:
    """Whether nothing that a command runs can put into a script a text that it does not give: no
    download, archive, copy from elsewhere or old text, no program that nobody knows, and no script
    that cannot be judged. ``place`` gives the whole path of a path, ``folder`` the folder that the
    command starts in (ADR-0498)."""
    try:
        if depth > 2 or in_substitutions(command) or "$'" in command:  # which is not read
            return False
        filled = _FILLS_IN_TEXTS.search(command) is not None
        bare = without_texts(command)
        if _RUNS_OTHER.search(bare):
            return False
        unplain = "(" in bare or _SHELL_C.search(bare) is not None
        at = None if _FOLDER_OPTIONS.search(bare) else folder
        again: list[tuple[str, ...]] = []  # the later stages of a pipe, which come once more
        found = steps(command)
        # What the command puts a whole other text into: a script of that name that it runs may
        # hold another text by then than the one that is read here.
        replaced = {
            _basename_any(word)
            for step in found
            for words in [step.words, *map(list, step.into)]
            for word in [*step.writes, *_tees(words), *_copy_operands(words)]
        }
        for step in found:
            if again and tuple(step.words) == again[0]:
                del again[0]
                continue
            again = list(step.into)
            stages = [step.words, *map(list, step.into)]
            program = _program(step.words[0]) if step.words else ""
            if program in ("cd", "popd", "pushd"):
                at = _moved(at, step, unplain)
            shown = [*itertools.chain(*stages), *step.writes, *([step.reads] if filled else [])]
            # ``export``, or an ``echo`` that writes nowhere, changes no script by what it fills in.
            printed = program in ("echo", "printf") and not (step.writes or step.into)
            if program != "export" and not printed and _expands(command, shown):
                return False
            targets = [*step.writes, *itertools.chain(*map(_tees, stages))]
            if any(map(_SHELL_FILLS.search, targets)):
                return False  # the shell may write another file than the one named
            # What a script file prints into a script is its own text, which may not be the turn's.
            if any(map(_is_runnable_target, targets)) and (depth or not _printed_only(step)):
                return False
            # ``xargs`` may take what comes through the pipe for an option, so only names of files
            # may come to it. An input from ``<`` would take the place of the pipe.
            named = "<" not in bare and _names_files(step.words)
            for number, words in enumerate(stages):
                reads = step.reads if number == 0 else ""
                if words and (
                    any(_basename_any(path) in replaced for path in _run_files(words))
                    or not _keeps_files(words, reads, at, place, depth, named and number == 1)
                ):
                    return False
        return bool(found)
    except (ValueError, RecursionError):  # no file can have the name, or wrappers thousands deep
        return False


def _marks_a_script(front: list[str], command: list[str]) -> bool:
    """Whether ``xargs`` of ``front`` puts each word of the pipe into a script of the ``sed`` that
    ``command`` is: ``xargs -I{} sed -i {} a.py`` runs each name as a script."""
    parts = _sed_parts(command) if _program(command[0]) == "sed" else None
    if not parts:
        return False
    marks = []
    for option, value in itertools.zip_longest(front, front[1:], fillvalue=""):
        if match := re.fullmatch(r"-[0oprtx]*([Ii])(.*)|--replace(?:=(.*))?", option):
            given = match[2] or match[3]
            marks.append(given or (value if match[1] == "I" else "{}"))
    return any(mark in script for mark in marks for script in parts[0])


def _copy_operands(words: list[str]) -> list[str]:
    """The files that a ``cp``, ``mv`` or ``install`` is given, those it writes among them."""
    words = _behind_xargs(words)
    if not words or _program(words[0]) not in ("cp", "install", "mv"):
        return []
    return [word for word in words[1:] if word[:1] != "-"]


def _keeps_files(
    words: list[str],
    reads: str,
    at: str | None,
    place: Callable[[str], str],
    depth: int,
    named: bool = False,
) -> bool:
    """Whether one program of a command can put into a script no text that the command does not
    give (:func:`_keeps_own`). ``named``: what comes through the pipe to it only names files."""
    behind = _behind_xargs(words)
    if any(_program(word) == "find" for word in words) and not _finds_only(words):
        return False
    if not behind:
        return True  # ``xargs`` alone prints
    if behind != words:
        if _program(behind[0]) not in _FED_BY_PIPE:
            return False  # the script, its words or where it writes come through the pipe
        front = words[: -len(behind)]
        if "xargs" in map(_program, front) and (
            not named
            or any(map(_ARGS_FROM_FILE.fullmatch, front))
            or any(map(_MISREAD_VALUE.fullmatch, front))
            or _marks_a_script(front, behind)
        ):
            return False  # it may be given an option, as ``-e`` for ``sed``
    words = behind
    program = _program(words[0])
    if depth and (
        program in ("cp", "install", "mv")
        or (program == "sed" and _edits_in_place(words) and any(map(_is_runnable_target, words)))
    ):
        return False  # a script copies or changes what nothing here follows
    if program in _RUNNERS and words[1:2] == ["run"]:
        options, inner = _behind_options(words[2:])
        if not all(o in _RUN_OPTIONS or "=" in o for o in options if o.startswith("-")):
            return False  # an unknown one may take the next word for its value
        inner = ["python", "-m", *inner] if options[-1:] == ["-m"] else behind_the_front(inner)
        return bool(inner) and _keeps_files(inner, reads, at, place, depth, named)
    pathed = "/" in words[0] or "\\" in words[0]
    if pathed and _ACTIVATES.search(words[0]):
        return True
    if pathed and not (_IN_BIN.search(words[0]) or _is_runnable_target(words[0])):
        return False  # a program that nothing here knows
    check = _CHECK_OPTIONS.get(program)
    if check is not None and any(map(check.fullmatch, _behind_options(words[1:])[0])):
        return True
    if program in _PYTHONS:
        options, rest = _behind_options(_unglued(program, words[1:]))
        if options[-1:] == ["-m"] and rest and at is not None:
            module = os.path.join(at, rest[0].partition(".")[0])
            if any(os.path.exists(place(path)) for path in (module, f"{module}.py")):
                return False  # what stands beside by that name runs in its place
        if options[-1:] == ["-c"]:
            return _judged_code("".join(rest[:1]), at, place, depth)
        if options[-1:] != ["-m"]:
            if rest and options[-1:] != ["-"]:  # a script: behind ``-`` stand arguments
                return _judged_file(rest[0], at, place, depth, ".py")
            return bool(reads) and _judged_code(reads, at, place, depth)
    elif program == "node":
        return _keeps_node(words, reads, at, place, depth)
    elif program in ("bash", "dash", "ksh", "sh", "zsh"):
        options, rest = _behind_options(words[1:])
        if not rest or options[-1:] == ["-c"]:
            return False
        return _judged_file(rest[0], at, place, depth, ".sh")
    elif _is_runnable_target(words[0]):
        return _judged_file(words[0], at, place, depth)
    return _changes_only_its_own(words)


def _names_files(words: list[str]) -> bool:
    """Whether what a command prints is made of names of files, and of what is told about them,
    never of what they hold: ``ls``, ``find`` that runs nothing and prints no format of its own,
    ``grep -l``, ``rg -l``, ``git ls-files`` and ``git diff --name-only``. The word that makes it
    so must be read as that option: in ``grep -e -l`` and ``git diff -S --name-only`` it is a text
    to look for."""
    program = words[0] if words else ""  # a path or a wrapper may stand for anything
    if program == "ls":
        return True
    if program == "find":
        return not {*words} & (_FIND_RUNS | {"-ls", "-printf"})
    if program in ("egrep", "fgrep", "grep", "rg"):
        lists, flags = (_RG_LISTS, _RG_FLAGS) if program == "rg" else (_GREP_LISTS, _GREP_FLAGS)
        for word in words[1:]:
            if lists.fullmatch(word):
                return True
            if not flags.fullmatch(word):
                break  # from here on, ``-l`` may be a pattern, or stand behind ``--``
        return False
    if program != "git":
        return False
    at = _git_command(words)
    command, given = "".join(words[at : at + 1]), words[at + 1 :]
    if any(word.startswith("--format") for word in given):
        return False
    if command != "diff" or "--name-only" not in given:
        return command == "ls-files"
    before = given[: given.index("--name-only")]
    return "--" not in before and (not before or _DIFF_FLAGS.fullmatch(before[-1]) is not None)


def _finds_only(words: list[str]) -> bool:
    """Whether what a ``find`` runs only reads, and it writes no file."""
    runs = [words[at + 1 : at + 2] for at, word in enumerate(words) if word in _FIND_RUNS]
    reads = all(run and _program(run[0]) in _ONLY_READS for run in runs)
    return reads and _FIND_WRITES.isdisjoint(words)


def _written_anew(command: str) -> set[str]:
    """The paths that a command writes with ``>`` or ``tee``, where it appends to none. Where
    :func:`_keeps_own` holds, a script among them is written from scratch with text that the
    command gives."""
    if _APPENDS.search(command):
        return set()
    found: set[str] = set()
    for step in steps(command):
        stages = [step.words, *map(list, step.into)]
        found |= {*step.writes, *itertools.chain(*map(_tees, stages))}
    return found


def _keeps_node(
    words: list[str], reads: str, at: str | None, place: Callable[[str], str], depth: int
) -> bool:
    """:func:`_keeps_files` for ``node``."""
    if _PRELOAD_OPTIONS & {word.partition("=")[0] for word in words[1:]}:
        return False  # it runs another script first
    for number, word in enumerate(words[1:], 1):
        if word in ("-e", "--eval", "-p", "--print"):
            return _is_harmless_js("".join(words[number + 1 : number + 2]))
        if match := re.fullmatch(r"--(?:eval|print)=(.*)", word, re.DOTALL):
            return _is_harmless_js(match[1])
    options, behind = _behind_options(words[1:])
    if behind and options[-1:] != ["-"]:  # a script: behind ``-`` stand arguments
        return _judged_file(behind[0], at, place, depth, ".js")
    return bool(reads) and _is_harmless_js(reads)


def _is_harmless_js(code: str) -> bool:
    """Whether code that a command gives node itself reaches no other code, file or network."""
    return _JS_REACH.search(code) is None and _JS_GLOBALS.search(code) is None


def _judged_code(code: str, at: str | None, place: Callable[[str], str], depth: int) -> bool:
    """Whether code that a command gives python can write no script."""
    if at is None:
        return False  # which modules stand beside it is not known
    return _is_harmless_python(code, os.path.dirname(place(os.path.join(at, "-c"))), depth)


def _judged_file(
    path: str, at: str | None, place: Callable[[str], str], depth: int, kind: str = ""
) -> bool:
    """Whether the script that a command runs at ``path`` can write no script, as far as its text
    tells: a script of Python or node that reaches no other code, file or network, and a shell
    script of which each command keeps what the files hold."""
    if at is None and not os.path.isabs(path):
        return False
    whole = place(os.path.join(at or "", path))
    text = _whole_text(whole)
    if text is None:
        return False
    kind = kind or os.path.splitext(whole)[1].lower()
    if kind == ".py":
        return _is_harmless_python(text, os.path.dirname(whole), depth)
    if kind in _JS_SCRIPTS:
        return _JS_REACH.search(text) is None
    return kind in _SHELL_SCRIPTS and _keeps_own(text, place, at, depth + 1)


def _is_harmless_python(
    code: str, folder: str, depth: int = 0, judged: dict[tuple[str, int], bool] | None = None
) -> bool:
    """Whether a script of Python in ``folder`` can write no script: it imports only modules that
    reach no other code, file or network (:data:`_HARMLESS_MODULES`, and those beside it that are
    judged so), and every file that it opens to write has a name that is no script's.
    ``judged`` keeps what was found of each module beside it, so one that many import is read
    once."""
    judged = {} if judged is None else judged
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    imported: set[str] = set()  # the names that a module, or a part of one, goes by
    called: set[ast.expr] = set()
    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
            imported |= {(alias.asname or alias.name).partition(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level or (_ESCAPES | _WAYS_OUT) & {alias.name for alias in node.names}:
                return False
            modules = [node.module or ""]
            imported |= {alias.asname or alias.name for alias in node.names}
        elif isinstance(node, ast.Call):
            called.add(node.func)
        if not all(_may_import(name, folder, depth, judged) for name in modules):
            return False
    return all(_is_harmless_node(node, imported, called) for node in ast.walk(tree))


def _is_harmless_node(node: ast.AST, imported: set[str], called: set[ast.expr]) -> bool:
    """Whether one part of a script reaches nothing that :func:`_is_harmless_python` forbids."""
    if isinstance(node, ast.Name):
        return node.id not in _REACHES and (node.id != "open" or node in called)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
        return _writes_no_script(node)
    if not isinstance(node, ast.Attribute):
        return True
    root: ast.expr = node
    while isinstance(root, ast.Attribute):
        root = root.value
    if node.attr in _WAYS_OUT:
        return False
    if not (isinstance(root, ast.Name) and root.id in imported):
        return True
    return not (node.attr.startswith("_") or node.attr in _ESCAPES)


def _may_import(name: str, folder: str, depth: int, judged: dict[tuple[str, int], bool]) -> bool:
    """Whether a script in ``folder`` may import ``name`` and stay harmless."""
    top = name.partition(".")[0]
    local = os.path.join(folder, top)
    if not os.path.isfile(f"{local}.py"):
        return not os.path.exists(local) and top in _HARMLESS_MODULES
    if name != top or depth >= 2:
        return False
    if (top, depth) not in judged:
        text = _whole_text(f"{local}.py")
        judged[top, depth] = text is not None and _is_harmless_python(
            text, folder, depth + 1, judged
        )
    return judged[top, depth]


def _writes_no_script(call: ast.Call) -> bool:
    """Whether a call of ``open`` writes no file, or one that by its name is no script."""
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    if None in keywords or "opener" in keywords:
        return False
    if any(isinstance(given, ast.Starred) for given in call.args):
        return False
    mode = keywords.get("mode", call.args[1] if len(call.args) > 1 else None)
    if mode is None:
        return True
    if not (isinstance(mode, ast.Constant) and isinstance(mode.value, str)):
        return False
    if not set("wax+") & set(mode.value):
        return True
    path = call.args[0] if call.args else keywords.get("file")
    if not (isinstance(path, ast.Constant) and isinstance(path.value, str)):
        return False
    return not _is_runnable_target(path.value)


def _changes_only_its_own(words: list[str]) -> bool:
    """Whether a program that runs no script can put into a script no text that its words do not
    give: it reads, prints, checks, formats, copies what is here or sends something away."""
    program = _tool(words)
    if program == "rg":
        return not any(word.partition("=")[0] in ("--hostname-bin", "--pre") for word in words)
    if program == "uniq":  # the second file that it is given is written
        return len([word for word in words[1:] if word == "-" or word[:1] != "-"]) < 2
    if program in ("bandit", "flake8", "pylint") and any(map(_OUTPUT_OPTION.fullmatch, words)):
        return False
    if program == "sed":
        return _is_plain_sed(words)
    if program == "git":
        return _is_quiet_git(words)
    if program == "sort":
        return not any(map(_SORT_WRITES.fullmatch, words[1:]))
    if program == "eslint" and _names_code_to_run(words):
        return False
    # A copy is taken for the turn's only if it holds such a text, and tee by what it writes.
    if program in ("cp", "install", "mv"):  # where the words tell what is copied to where
        return not any(map(_TAKES_A_WORD.fullmatch, words)) and not any(
            map(_SHELL_FILLS.search, words[1:])
        )
    if program in _ONLY_READS or program == "tee":
        return True
    if program in _FORMATTERS:
        written = program in ("dos2unix", "unix2dos") and "-n" in words
        return not written and not any(map(_OUTPUT_OPTION.fullmatch, words))
    if program in ("curl", "wget"):
        if program == "curl" and any(
            "%output{" in word
            or word.startswith(("-w@", "--write-out=@"))
            or (left in ("-w", "--write-out") and word.startswith("@"))
            for left, word in itertools.pairwise(words)
        ):
            return False  # the format of what it prints can name a file to write
        saved, untold = _saved_by(words)
        named = [*saved, *(word for word in words[1:] if "://" not in word)]
        return not untold and not any(map(_is_runnable_target, named))
    # ``python -m rsync`` is not rsync.
    if program not in _TRANSFER_VALUES or program != _program(words[0]) or _unpacks(words):
        return False
    operands = _operands(words)
    if program == "aws" and "s3" not in operands:  # an option may stand before it
        return not any(map(_is_runnable_target, words[1:]))
    return bool(operands) and _FAR_PLACE.match(operands[-1]) is not None  # it sends away


def _names_code_to_run(words: list[str]) -> bool:
    """Whether an option of eslint names a file of code, which it runs: ``--format ./fmt.js``.
    Behind ``xargs``, the value of a last one comes through the pipe."""
    stuck = ((word.partition("=")[0], word.partition("=")[2]) for word in words)
    return words[-1] in _ESLINT_LOADS or any(
        name in _ESLINT_LOADS and (_is_runnable_target(value) or "/" in value or "\\" in value)
        for name, value in (*itertools.pairwise(words), *stuck)
    )


def _git_command(words: list[str]) -> int:
    """Where the command of a ``git`` line stands, behind the options of ``git`` itself."""
    at = 1
    while at < len(words) and words[at].startswith("-"):
        at += 2 if words[at] in _GIT_VALUES else 1
    return at


def _is_quiet_git(words: list[str]) -> bool:
    """Whether a ``git`` command writes no file of the work tree."""
    at = _git_command(words)
    if any(word == "-c" or word.startswith("--config-env") for word in words[1:at]):
        return False  # a setting may name a program that git runs
    if "".join(words[at : at + 1]) not in _LEAVES_IF["git"] | {"branch", "rev-parse"}:
        return False
    return not any(word.partition("=")[0] == "--output" for word in words[at:])


#: Options of sed that change no file but those that it is given, or a backup of them.
_SED_FLAGS = re.compile(
    r"-[Enrsz]*(?:i(?:\.(?:bak|old|orig|tmp)|~)?)?"
    r"|--(?:quiet|silent|regexp-extended|separate|null-data)"
    r"|--in-place(?:=(?:\.(?:bak|old|orig|tmp)|~))?"
)
#: What may stand before a command of a sed script, an address by number and the like.
_SED_BLANK = re.compile(r"[\s;]*")
_SED_LINE = re.compile(r"\d+(?:~\d+)?|\$|[+~]\d+")
_SED_SPACE = re.compile(r"[ \t]*")


def _is_plain_sed(words: list[str]) -> bool:
    """Whether a ``sed`` only changes the lines that it is given: no command of its script reads a
    file, writes one or runs a program."""
    parts = _sed_parts(words)
    return parts is not None and bool(parts[0]) and all(map(_is_plain_sed_script, parts[0]))


def _sed_parts(words: list[str]) -> tuple[list[str], list[str]] | None:
    """The scripts that a ``sed`` is given and its files, or None where an option may name a file
    that it reads or writes."""
    # BSD's ``sed -i '' script``: the empty word is the suffix of the backup, not a script.
    words = [w for i, w in enumerate(words) if w or not re.fullmatch(r"-[Enrsz]*i", words[i - 1])]
    scripts: list[str] = []
    operands: list[str] = []
    given = iter(words[1:])
    for word in given:
        if word in ("-e", "--expression") or re.fullmatch(r"-[Enrsz]*e", word):
            if (script := next(given, None)) is None:
                return None  # behind ``xargs``, the next word comes through the pipe
            scripts.append(script)
        elif word.startswith("--expression="):
            scripts.append(word.partition("=")[2])
        elif word == "-" or not word.startswith("-"):
            operands.append(word)
        elif not _SED_FLAGS.fullmatch(word):
            return None  # ``-f``, or an in-place suffix that may name a script
    return (scripts, operands) if scripts else (operands[:1], operands[1:])


def _past(pattern: re.Pattern[str], text: str, at: int) -> int:
    match = pattern.match(text, at)
    return match.end() if match else at


def _past_delimited(script: str, at: int, delimiter: str) -> int | None:
    """Behind the next ``delimiter`` on the line with no backslash before it, or None."""
    while at < len(script) and script[at] != "\n":
        if script[at] == delimiter:
            return at + 1
        at += 2 if script[at] == "\\" else 1
    return None


#: A bracket expression in a regular expression of sed: ``[^]/[:space:]]``.
_SED_BRACKET = re.compile(r"\[\^?\]?(?:\[[:.=][^\]\n]*[:.=]\]|[^\]\n])*\]")


def _open_bracket(regex: str) -> bool:
    """Whether a bracket expression is still open where ``regex`` ends: then the delimiter that
    was taken to end it is a part of it, and sed reads on."""
    at = 0
    while at < len(regex):
        if regex[at] == "[":
            found = _SED_BRACKET.match(regex, at)
            if found is None:
                return True
            at = found.end()
        else:
            at += 2 if regex[at] == "\\" else 1
    return False


def _past_address(script: str, at: int) -> int | None:
    """Behind the address at ``at``, which may be none, or None if it is not plain."""
    if line := _SED_LINE.match(script, at):
        return line.end()
    if script[at : at + 1] not in ("/", "\\"):
        return at
    start = at + (1 if script[at] == "/" else 2)
    delimiter = script[start - 1 : start]
    if delimiter in ("", "\n"):
        return None
    past = _past_delimited(script, start, delimiter)
    if past is not None and _open_bracket(script[start : past - 1]):
        return None
    while past is not None and script[past : past + 1] in ("I", "M"):
        past += 1
    return past


def _is_plain_sed_script(script: str) -> bool:
    """Whether no command of a sed script reads a file, writes one or runs a program."""
    if len(script) > 10_000:
        return False
    at = _past(_SED_BLANK, script, 0)
    while at < len(script):
        if script[at] == "#":
            newline = script.find("\n", at)
            at = len(script) if newline < 0 else newline
        elif script[at] == "}":
            at += 1
        else:
            past = _past_address(script, at)
            if past is not None and past != at and script[past : past + 1] == ",":
                second = _past_address(script, past + 1)
                past = None if second == past + 1 else second
            if past is None:
                return False
            past = _past(_SED_SPACE, script, past)
            if script[past : past + 1] == "!":
                past = _past(_SED_SPACE, script, past + 1)
            end = _past_sed_command(script, past)
            if end is None:
                return False
            at = end
        at = _past(_SED_BLANK, script, at)
    return True


def _past_sed_command(script: str, at: int) -> int | None:
    """Behind one command of a sed script that reads and writes no file, or None."""
    command = script[at : at + 1]
    at += 1
    if command == "{":
        return at
    if command in ("a", "c", "i"):  # their text goes on to the end of the line
        while (newline := script.find("\n", at)) >= 0:
            line, at = script[at:newline], newline + 1
            if (len(line) - len(line.rstrip("\\"))) % 2 == 0:
                return at
        return len(script)
    if command in ("s", "y"):
        delimiter = script[at : at + 1]
        past = None if delimiter in ("", "\\", "\n") else _past_delimited(script, at + 1, delimiter)
        if command == "s" and past is not None and _open_bracket(script[at + 1 : past - 1]):
            return None
        past = None if past is None else _past_delimited(script, past, delimiter)
        if past is None:
            return None
        at = _past(re.compile(r"[gpiImM0-9]*"), script, past) if command == "s" else past
    elif command in ("b", "t", "T", ":"):
        at = _past(re.compile(r"[^;\n}]*"), script, at)
    elif command in ("l", "q", "Q"):
        at = _past(re.compile(r"[ \t]*\d*"), script, at)
    elif command not in ("d", "D", "F", "g", "G", "h", "H", "n", "N", "p", "P", "x", "z", "="):
        return None
    at = _past(_SED_SPACE, script, at)
    return at if script[at : at + 1] in ("", ";", "\n", "}", "#") else None


def _writes_after_its_run(command: str, base: str) -> bool:
    """Whether a command writes a file named ``base`` behind its last run of one."""
    ran = after = False
    for step in steps(command):
        if _run_by(step.words, {base})[0]:
            ran, after = True, False
        written = [*step.writes, *_shell_write_targets(shlex.join(step.words))]
        after = after or (ran and base in map(_basename_any, written))
    return after


def _own_lines(text: str) -> list[str]:
    """The lines of a reply that are the model's own words, not a code block or a quotation."""
    lines: list[str] = []
    fence = ""  # the run of marks that opened the code block we are in
    quoted = False
    for line in _UNSAID_RE.sub("", text).splitlines():
        mark = _FENCE_RE.match(line)
        if fence:
            if mark and mark[1].startswith(fence) and not mark[2].strip():
                fence = ""
            continue
        if mark:
            fence = mark[1]
            continue
        # A quotation goes on until an empty line, with or without its mark.
        quoted = line.lstrip().startswith(">") or (quoted and bool(line.strip()))
        if not quoted and not line.expandtabs(4).startswith("    "):
            lines.append(line)
    return lines


def _says_it_worked(text: str, base: str) -> bool:
    """Whether a line of the reply reads ``<script> worked: yes, <what shows it>``.

    Bold and code marks do not matter, and a full stop or a full-width mark will do for the colon:
    models write them now and then. The question's own words are no answer.
    """
    said = (
        rf"[\s-]*(?:\S*/)?{re.escape(base)}\s+worked\s*[:.：。]\s*yes\b"
        r"(?!\W*and then what shows it)\W*\w"
    )
    return any(re.match(said, re.sub(r"[*`]", "", line), re.I) for line in _own_lines(text))


#: How a reply says that a file needs no run, and what makes that no plain word.
_NO_RUN = re.compile(
    r"\bneeds? no run\b|\b(?:do|does)(?: not|n.t) need (?:a run|to run|to be run|running)\b"
    r"|\bno run (?:is |was )?(?:needed|necessary|required)\b",
    re.IGNORECASE,
)
_WORDS = re.compile(r"[\w./\\+-]*\w")
_NOT_PLAIN = re.compile(
    r"\?|\b(?:if|unless|until|whether|cannot|unsure|not (?:sure|certain|say|claim|true))\b"
    r"|n.t (?:say|claim|think|know)\b|\bbut\b.*\b(?:may|might|could|should|wrong|risky)\b",
    re.IGNORECASE,
)


def _says_no_run(text: str, base: str) -> bool:
    """Whether a sentence of the reply says of ``base`` that it needs no run, and why.

    The question asks for ``<file> needs no run: yes, <why>``, but a plain sentence that names the
    file will do. The harness runs no such file in any case, so the exact form would protect
    nothing. "It needs no run" in a sentence of its own may speak of any file."""
    for line in _own_lines(text):
        for sentence in re.split(r"(?<=[.!。])\s+", re.sub(r"[*`]", "", line)):
            said = _NO_RUN.search(sentence)
            files = [
                [_basename_any(word) for word in _WORDS.findall(part) if _is_runnable_target(word)]
                for part in _NO_RUN.split(sentence, 1)
            ]
            if said is None:
                continue
            named = files[0] or files[-1]
            behind = sentence[said.end() :]
            agreed = re.match(r"\s*[:.：。]\s*yes\b", behind, re.IGNORECASE)
            why = behind[agreed.end() :] if agreed else sentence.replace(said[0], "")
            plain = "and then why" not in why if agreed else not _NOT_PLAIN.search(sentence)
            about = named[-1:] if said[0].lower().startswith(("needs", "does")) else named
            if plain and base in about and re.search(r"[^\W\d_]", why.replace(base, "")):
                return True
    return False


class RecipeCursor:
    """Per-turn 'verify what you wrote before finishing' gate (see the module docstring)."""

    def __init__(
        self,
        *,
        enabled: bool,
        attempt_cap: int = 3,
        acceptance: str | None = None,
        test_file_census: Callable[[], Collection[str] | None] | None = None,
        background_run: Callable[[str], tuple[str, int | None, str] | None] | None = None,
        folder: str | os.PathLike[str] = "",
    ) -> None:
        self.enabled = enabled
        self._folder = folder  # that each command starts in
        #: The files that the turn wrote, each by its whole path. The rest here goes by names alone.
        self._places: set[str] = set()
        #: Those of them that no run has shown to work since they were written, with the last
        #: command that may have run each and how it stands, or None if there was none. Read only
        #: where two of them share a name (:meth:`_apart`): a run of one says nothing of the other.
        self._open: dict[str, tuple[str, str] | None] = {}
        #: The texts that ran, as :func:`_digest` has them: the last command of each and how it
        #: stands, or None if a run has shown that it works.
        self._ran_texts: dict[str, tuple[str, str] | None] = {}
        #: What the scripts held when the last call had ended, by their paths (:func:`_digest`).
        self._held: dict[str, str | None] = {}
        #: What the scripts that a call may change held before it ran, by its id (:meth:`before`).
        self._held_before: dict[str, _Before] = {}
        self._launched: dict[str, dict[str, str | None]] = {}  # and before a background command
        self._late = False  # while a background command is judged, which ended some time ago
        #: The texts that this turn wrote itself (:func:`_digest`), and None for a file that is
        #: not there. The harness runs only a script that still holds one of them
        #: (:meth:`_in_doubt`, :meth:`_vouch`).
        self._own: set[str | None] = {None}
        #: The texts that a write tool left where it edited a script: one counts for that script,
        #: also where nobody can tell whose text it held before, but not among namesakes.
        self._edited: set[str | None] = set()
        self.attempt_cap = max(0, attempt_cap)
        self.acceptance = acceptance  # required substring in the run output, or None
        #: ADR-0141 (amended 2026-09-26): the test files the workspace holds, read on demand —
        #: a run "scoped" to every one of them ran the whole suite. ``None`` = no census.
        self._test_file_census = test_file_census
        #: How a background command stands, by task id: its status, exit code and output so far
        #: (ADR-0455). ``None`` for a task it does not know.
        self._background_run = background_run
        self.wrote_runnable = False  # a runnable script was created/edited this turn
        self.nudges = 0  # verification attempts spent (nudges + harness runs) toward the cap
        self._targets: set[str] = set()  # basenames of runnable scripts written this turn
        self._abs_targets: list[str] = []  # their paths, in write order (for the harness run)
        self._released: list[str] = []  # paths a turn-end hook took over (ADR-0244)
        self._verified: set[str] = set()  # basenames that have been run successfully
        #: Basenames a command may have run since their last write, however it ended, with what the
        #: model is told of the last one: its text and how it stands.
        self._ran: dict[str, tuple[str, str]] = {}
        self._asked: set[str] = set()  # those of them the model has been asked about since
        #: Those that may hold another text than the one that ran: a command named them that is not
        #: known to leave it. And those that count as a copy only, which they then do no more.
        self._changed: set[str] = set()
        self._as_a_copy: set[str] = set()
        #: Those that count by a run whose exit status the command hid: ``python a.py | tail``. That
        #: is good for the file as it ran, and for no copy of it.
        self._unseen: set[str] = set()
        #: Those that failed as they now are. Only a run that proves them or a new text ends that.
        self._failed: set[str] = set()
        #: Whose text the files that this turn wrote hold, scripts and others, by their whole path:
        #: the turn's (True), one that was only fetched (False), or nobody can tell (None).
        self._texts: dict[str, bool | None] = {}
        #: Those that the model cannot settle without a run: they ran and failed, whatever was
        #: written since, or a command whose doing nobody knows wrote over the turn's text.
        self._owed: set[str] = set()
        #: For each file that a command wrote, the files of which it may hold a part, or more.
        self._parts: dict[str, set[str]] = {}
        self._began = time.time()  # what is younger was written in this turn
        #: Those that a command wrote of which nobody can tell whether they are the turn's work. The
        #: harness runs none of them (ADR-0470).
        self._doubtful: set[str] = set()
        #: What the gate counted as run before ADR-0455, kept by that rule alone, and what the last
        #: suite that was green to it may have run. Both prove nothing here. They bound the harness:
        #: see :meth:`unrun_target`.
        self._counted_before: set[str] = set()
        self._suite_counted_before: set[str] = set()
        #: Commands sent to the background, by task id: the command (None once a script was written
        #: that it names or, if it runs a suite, any: it started before that, so it cannot speak for
        #: it. None too once one that it runs got another name), the basenames its end can prove,
        #: and those of them that no earlier command had run.
        self._background: dict[str, tuple[str | None, set[str], set[str]]] = {}
        #: What those that still run hold up for now, read afresh each time the turn wants to end.
        self._alive: set[str] = set()
        self._suite_alive = False
        self.harness_runs = 0  # how many harness-issued verification runs were issued
        # A green run of a recognized test runner (pytest/unittest/jest/...) verifies the
        # written code THROUGH its tests — the modules are imported, never named as execution
        # tokens — so it satisfies the gate as a whole (see :func:`_runs_test_suite`). This is
        # what stops a create-with-tests turn that runs `pytest` green from falsely stalling as
        # recipe_stalled. Reset by a fresh runnable write (the new code is unverified again).
        self._suite_verified = False
        #: ADR-0141: a green suite run happened that did NOT narrow itself to a subset.
        self._suite_unscoped = False

    @property
    def verified(self) -> bool:
        """True once the written runnables are verified this turn — by EITHER path:

        * a recognized test runner ran green (``_suite_verified``), which exercises every
          written module through its tests (they are imported, not named as run tokens); OR
        * EVERY runnable written this turn has been run successfully (per-target — so writing
          two files and running only one does not mark the whole turn verified; the gate keeps
          its 'run what you wrote' promise across multiple files).

        A run that is still going in the background counts for as long as it does (ADR-0455).
        """
        if self._suite_verified or self._suite_alive:
            return True
        return bool(self._targets) and self._targets <= self._settled()

    @property
    def written_paths(self) -> list[str]:
        """Absolute paths of the runnable scripts written this turn, in write order (deduped).

        The quality gate (seam A) reads these to score the ACTUAL work, not just the claimed text.
        """
        seen: dict[str, None] = {}
        for path in [*self._released, *self._abs_targets]:
            seen.setdefault(path, None)
        return list(seen)

    def before(self, call: ToolCall) -> None:
        """Read what the scripts that a call may change hold before it runs. After it,
        :meth:`observe` takes one for written whose text is new then (the reader of shell writes
        sees no write by code or by ``dd``, ``wget`` or ``git apply``), and knows whose text each
        one held (ADR-0498)."""
        if not self.enabled:
            return
        command = call.arguments.get("command") if call.name in _RUN_TOOLS else None
        path = call.arguments.get("path") if call.name in _WRITE_TOOLS else None
        try:
            if isinstance(path, str):
                self._held_before[call.id] = self._hold([self._same(self._place(path))])
            elif isinstance(command, str):
                watched = self._may_write(command)
                places = self._places | watched | set(self._run_scripts(command))
                places |= {
                    self._at(_starts_for(command, written), written)
                    for written in _shell_write_targets(command)
                    if set("$`").isdisjoint(written)
                }
                places |= {p for sources, _ in self._copy_steps(command) or () for p in sources}
                places = {place for place in places if not place.startswith("?/")}
                # PowerShell runs what stands in parentheses, which the reading of sh drops.
                keeps = self._keeps(command) and (call.name != "powershell" or "(" not in command)
                self._held_before[call.id] = self._hold(places, watched, keeps)
        except (ValueError, RecursionError):  # no file can have the name, or wrappers thousands
            pass  # deep: then nothing is taken for the turn's

    def _hold(
        self, places: Iterable[str], watched: Collection[str] = (), keeps: bool = True
    ) -> _Before:
        """What the scripts at ``places`` hold now."""
        held = {place: _digest(place) for place in places}
        own = {
            place
            for place, text in held.items()
            if text in self._own
            or (
                place not in self._places
                and place not in self._texts
                and not _written_since(place, self._began)
            )
        }
        return _Before(held, set(watched), own, keeps)

    def _keeps(self, command: str) -> bool:
        """Whether nothing that ``command`` runs can bring in a text (:func:`_keeps_own`)."""
        return _keeps_own(command, self._place)

    def _may_write(self, command: str) -> set[str]:
        """The scripts that a command may write unseen, by their whole paths: those that its
        downloads name, and, where it can write so, those that it names and that a patch which it
        applies writes, and those that a script which it runs and which writes names. Where it can
        write so, or runs a script of the turn or one that writes: every script of the turn, too."""
        order, at = {"": None}, ""
        for step in steps(command):
            program = _program(step.words[0])
            if program in ("cd", "pushd") and len(step.words) == 2:
                at = os.path.join(at, step.words[1])
                order[at] = None
            elif program in ("git", "patch"):
                order |= dict.fromkeys(os.path.join(at, f) for f in _named_folders(step.words))
        folders = dict.fromkeys(["", *list(order)[-31:]])  # a line of many a ``cd`` costs a lot
        named: set[str] = set()
        for step in steps(command) + in_substitutions(command):
            words = _behind_xargs(step.words)
            if words and _program(words[0]) in ("curl", "dd", "wget"):
                named |= _saved_by(words)[0]
        unseen = _may_write_unseen(command)  # True for each download that saves, or may
        if unseen:
            named |= set(_SCRIPT_NAMED.findall(command))
            if _applies_patches(command):
                given = {word for step in steps(command) for word in step.words[1:]}
                paths = {self._place(os.path.join(f, word)) for f in folders for word in given}
                read = map(_read_small, paths)
                for header in _PATCH_WRITES.findall("\n".join([command, *read])):
                    named |= {header, header.partition("/")[2]}
        runs = {base for step in steps(command) for base in _run_by(step.words, self._targets)[0]}
        turns = {p for p in self._places if _basename_any(p) in runs and not p.startswith("?/")}
        ran = self._run_scripts(command)
        for script in turns:
            ran.setdefault(script, _read_small(script))
        writes = False
        for path, text in ran.items():
            folders[os.path.dirname(path)] = None
            if _writes_files(path, text):
                writes = True
                # What it writes beside itself, not itself: a usage line names it.
                named |= set(_SCRIPT_NAMED.findall(text)) - {_basename_any(path)}
        named |= {_basename_any(name) for name in named}  # ``wget https://host/get.py``
        named = set(filter(_is_runnable_target, named))
        found = {self._place(os.path.join(f, name)) for f in folders for name in named}
        # What a command changes under a name that no word tells: by a patch, code, an archive.
        if unseen or turns or writes:
            found |= {p for p in self._places if not p.startswith("?/")}
        return {path for path in found if _is_runnable_target(path)}

    def _run_scripts(self, command: str) -> dict[str, str]:
        """The scripts that a command runs, the turn's or others (:func:`_run_files`): the text of
        each that has one, by its whole path."""
        ran: dict[str, None] = {}  # by place
        named: set[str] = set()  # by name, for the turn's: after a ``cd "$d"``
        at = ""
        try:
            for step in steps(command) + in_substitutions(command):
                if _program(step.words[0]) in ("cd", "pushd") and len(step.words) == 2:
                    at = os.path.join(at, step.words[1])
                    continue
                for path in _run_files(step.words):
                    ran[self._place(os.path.join(at, path))] = None
                    named.add(_basename_any(path))
        except RecursionError:  # ``uv run uv run …``, thousands deep
            return {}
        for place in self._places:
            if not place.startswith("?/") and _basename_any(place) in named:
                ran[place] = None
        texts = {place: _read_small(place) for place in ran}
        return {place: text for place, text in texts.items() if text}

    def _writers(self, command: str) -> set[str]:
        """The names of the scripts that a command runs which may write any script: those that
        write and that :func:`_judged_file` cannot tell to write none."""
        return {
            _basename_any(path)
            for path, text in self._run_scripts(command).items()
            if _writes_files(path, text) and not _judged_file(path, None, self._place, 0)
        }

    def _arm_in_doubt(self, place: str) -> None:
        """Take a script for written whose text nobody can tell to be the turn's. The harness runs
        none of those (ADR-0470), and the model is asked about it."""
        base = os.path.basename(place)
        if base in self._targets - self._doubtful:
            self._owed.add(base)  # over the turn's text
        start = os.path.realpath(self._folder or ".")
        inside = place.startswith(start + os.sep)
        self._texts[place] = None
        self._places.add(place)
        self._open[place] = None
        self.wrote_runnable = True
        self._targets.add(base)
        self._abs_targets.append(os.path.relpath(place, start) if inside else place)
        self._forget_runs(base)
        self._doubtful.add(base)
        self._suite_verified = False
        self._suite_unscoped = False

    def _note_written(
        self,
        command: str,
        before: _Before | None,
        judged: Collection[str],
        ours: Collection[str],
        named: Collection[str] = (),
    ) -> set[str]:
        """Note what a command left in the files: whose text each one holds (:meth:`_vouch`), and
        which scripts it wrote unseen, which are taken in doubt. Returns the names of those.

        The reader of shell writes has found and judged those of ``judged``, and says that those of
        ``ours`` hold the turn's text. A failed command names those of ``named``."""
        held = before.held if before else {}
        watched = before.watched if before else set()
        changed = [place for place, text in held.items() if _digest(place) not in (None, text)]
        given = [self._at(_starts_for(command, path), path) for path in ours]
        self._vouch(command, before, [*changed, *given])
        changed = [place for place in changed if _is_runnable_target(place)]
        if not changed:
            return set()
        found = {self._at(_starts_for(command, path), path) for path in judged}
        unplaced = {_basename_any(path) for path in found if path.startswith("?/")}
        reformats = _only_reformats(command, self._writers(command))
        doubted: set[str] = set()
        for place in changed:
            if place in found or _basename_any(place) in unplaced:
                continue
            # What only a formatter changes, or what no part of the command is seen to write.
            if place not in named and (reformats or place not in watched):
                continue
            self._arm_in_doubt(place)
            doubted.add(os.path.basename(place))
        return doubted

    def _vouch(self, command: str, before: _Before | None, places: Iterable[str]) -> None:
        """Take what a file holds now for the turn's (:attr:`_own`) where the command gives that
        text. A script is also taken where nothing that the command runs can have put another text
        there (:func:`_keeps_own`) and nothing runs in the background, it held such a text before
        or the command writes it anew (:func:`_written_anew`), and the command is seen to write it
        or runs a formatter. Of a copy, only one of a file that held such a text is taken
        (:meth:`_copied_to`, ADR-0498)."""
        places = list(dict.fromkeys(places))
        for place in places:
            if _digest(place) is not None and _gives_all_of(command, place):
                self._own.add(_digest(place))
        scripts = [place for place in places if _is_runnable_target(place)]
        if not scripts or (before and not before.keeps) or not self._keeps(command):
            return
        if self._background:
            return  # a command that runs in the background may write any of them at any time
        copied = self._copied_to(command, before)
        # A change that nothing of the command is seen to make came from elsewhere: a write that is
        # read otherwise than the shell does it, or a command that runs in the background.
        seen = [
            self._at(_starts_for(command, path), path)
            for path in _written_by_steps(command)
            if path
        ]
        anew = {self._at(_starts_for(command, path), path) for path in _written_anew(command)}
        # A formatter changes files that no word names.
        formats = _formats_or_restores(command)
        for place in scripts:
            own = before is not None and place in before.own
            made = _is_under(place, seen) or (own and formats)
            if made and (own or place in anew) and not _is_under(place, copied):
                self._own.add(_digest(place))

    def _copy_steps(self, command: str) -> list[tuple[list[str], str]] | None:
        """The whole paths that each ``cp``, ``mv`` or ``install`` of a command copies from and to,
        or None where the folder that they start in is not known."""
        start = _starts_in(command)
        found: list[tuple[list[str], str]] = []
        for step in steps(command):
            words = _behind_xargs(step.words)
            if words and _program(words[0]) in ("cp", "install", "mv"):
                given = _folder_last(words)[1:]
                names = [word for word in given if word[:1] != "-" and word not in (";", "+")]
                if not names:
                    continue
                if start is None:
                    return None
                sources = [self._at(start, name) for name in names[:-1]]
                found.append((sources, self._at(start, names[-1])))
        return found

    def _copied_to(self, command: str, before: _Before | None) -> list[str] | None:
        """The whole paths that a command copies or moves something to which may not be the turn's
        text, or None if one of them cannot be told: what is not a file that held such a text
        before, one that the command writes itself, or one that the command may have written
        before it was copied (:func:`_brought`)."""
        copies = self._copy_steps(command)
        if copies is None:
            return None
        written = {self._at(_starts_for(command, p), p) for p in _written_by_steps(command)}
        held = before.held if before else {}
        own = before.own if before else set()
        return [
            target
            for sources, target in copies
            if not sources
            or any(
                p in written or p not in own or not _brought(held.get(p), p, target)
                for p in sources
            )
        ]

    def _note_failed(self, command: str, before: _Before | None) -> set[str]:
        """A command that ended with an error may have written all the same: ``cp older.py a.py &&
        cd old && python x.py``. A script of the turn that holds another text now needs another run,
        and what the command does not give itself is in doubt. Returns the names of those that it
        takes in doubt."""
        targets = [p for p in _shell_write_targets(command) if set("$`").isdisjoint(p)]
        if not (targets or before):
            return set()
        try:
            start = _starts_in(command)
            origin = _origins(command, partial(self._whose, start), partial(self._foreign, start))
            own = {path for path in targets if origin(path)}
            for place in {self._at(_starts_for(command, path), path) for path in own}:
                base, text, new = os.path.basename(place), _digest(place), place not in self._places
                was = before.held.get(place) if new and before else self._held.get(place)
                # A script of the turn that holds another text now. At a new path, only a text
                # that no run has shown to work: a copy of one that worked waits for no run, and
                # noting it would drop what is known about its name.
                worked = text in self._ran_texts and self._ran_texts[text] is None
                if text in (None, was) or new and (worked or base not in self._targets):
                    continue
                if new:
                    self._places.add(place)
                    self._abs_targets.append(place)
                self._forget_runs(base)
                self._open[place] = None
                self._suite_verified = False
                self._suite_unscoped = False
            named = {self._at(_starts_for(command, path), path) for path in targets}
            held = {place: self._held[place] for place in named if place in self._held}
            mine = {place for place, text in held.items() if text in self._own}
            if before is None:
                before = _Before(held, set(), mine, True)
            else:
                mine -= before.held.keys()
                before = before._replace(held={**held, **before.held}, own=before.own | mine)
            return self._note_written(command, before, own, own, named)
        except ValueError:  # a NUL or a lone surrogate in a path, which no file can have
            return set()

    def observe(self, calls: list[ToolCall], results: list[ToolResultBlock]) -> None:
        """Update state from tool calls that ended without an error. The loop hands them over one by
        one, each before the next one runs: the files are read as the call left them."""
        if not self.enabled:
            return
        by_id = {r.tool_use_id: r for r in results}
        for call in calls:
            result = by_id.get(call.id)
            if result is None:
                continue
            if result.is_error:
                command = call.arguments.get("command") if call.name in _RUN_TOOLS else None
                if isinstance(command, str):
                    self._note_changes(command, well=False)
                    wrote = self._note_failed(command, self._held_before.pop(call.id, None))
                    self._note_runs(command, result, wrote)
                # A failed run verifies nothing — EXCEPT a usage refusal: an
                # args-required script run without arguments that prints its
                # synopsis and exits nonzero has run and refused CORRECTLY.
                # Without this, the gate re-ran such a script to the attempt cap
                # and bounced the finish each time (measured 2026-08-25:
                # drive-fetch.sh <file_id> — three identical Usage exits). An
                # explicit acceptance literal still demands a real green run.
                if (
                    call.name in _RUN_TOOLS
                    and self.wrote_runnable
                    and self.acceptance is None
                    and _is_usage_refusal(result.output or "")
                ):
                    command = call.arguments.get("command")
                    if isinstance(command, str):
                        refused = _executed_targets(command, self._targets)
                        self._verified |= refused
                        self._close(command, refused, seen=refused)
                        self._counted_before |= self._named_before(command)
                continue
            if call.name in _WRITE_TOOLS:
                before = self._held_before.pop(call.id, None)
                anything = _written_path(call, result)
                if anything is not None:
                    place = self._same(self._place(anything))
                    fetched = self._texts.get(place, True) is False
                    self._texts[self._place(anything)] = True
                    whole = call.name in ("Write", "write_file")
                    mine = before is not None and place in before.own
                    if whole or (not fetched and mine):
                        self._own.add(_digest(place))
                    self._edited.add(_digest(place))
                path = _runnable_path(call, result)
                if path is not None:
                    self.wrote_runnable = True
                    base = os.path.basename(path)
                    self._targets.add(base)
                    self._abs_targets.append(path)
                    self._places.add(self._place(path))
                    self._open[self._place(path)] = None
                    self._forget_runs(base)  # a fresh write must be re-verified
                    # ...and it invalidates a prior green test run: the new/edited code has
                    # not been exercised by the suite yet, so re-require verification.
                    self._suite_verified = False
                    self._suite_unscoped = False  # ADR-0141: nor by an unscoped one
            elif call.name in _RUN_TOOLS:
                command = call.arguments.get("command")
                if not isinstance(command, str):
                    continue
                # A shell command can BE the write (ADR-0140). Keyed on the write TOOLS alone,
                # this gate never armed for `cat > solver.py << 'PYEOF'` or `sed -i … test_x.py`,
                # so a model that writes through the shell escaped the verify-before-finish
                # obligation entirely -- not by defeating the check, but by never engaging it.
                # Writes are handled BEFORE the run credit below, so a command that writes AND
                # runs in one line (`cat > f.py <<EOF … EOF && python f.py`) arms and then
                # verifies, in that order.
                targets = _shell_write_targets(command)
                copies = _copies(command, targets)
                copied: dict[str, _Copy] = {}
                kept: set[str] = set()
                doubted = set(self._doubtful)
                origins = self._note_texts(command, targets)
                for written, turns in origins.items():
                    if not _is_runnable_target(written):
                        continue
                    start = _starts_for(command, written)
                    # A target that still holds a shell expansion (`"$S/x.sh"`, `$(pwd)/x.py`, a
                    # backtick) names a path only the MODEL's shell resolved. The harness re-runs
                    # a pending target in a fresh shell where `S` is unset, gets `/x.sh`, and
                    # reports a failure the model never caused (ADR-0246). Arming nothing here is
                    # ADR-0140's own safe direction for a write it cannot follow.
                    # (:meth:`_note_texts` leaves such a target out.)
                    at = None if start is None else posixpath.join(start, written)
                    copy = copies.get(written)
                    if at is not None and (place := self._same(self._place(at))) != self._place(at):
                        if self._held.get(place) == _digest(place):
                            continue  # `ln -s a.py b.py && cp -n a.py b.py`: the same text
                        written = at = place  # `cat new.py > link.py` writes the script behind it
                        copy = None
                    base = os.path.basename(written)
                    known = bool(copy and self._knows(copy))
                    own = known or turns
                    if own is False:
                        if at is not None and self._place(at) not in self._places:
                            continue  # `git show HEAD:a.py > /tmp/a.py`: there to be read
                        if base not in self._targets:
                            continue
                        own = None  # an older text takes the place of the turn's
                    elif own is None and base in self._targets - doubted:
                        self._owed.add(base)
                    if copy and known:
                        if copy.moved and copy.proven:
                            self._places.discard(self._place(copy.source))
                        if _basename_any(copy.source) == base:
                            self._as_a_copy.add(base)
                            kept.add(base)
                            if copy.moved:
                                self._leave(base, copy)
                                self._abs_targets.append(written)
                                self._places.add(self._place(copy.target))
                                if (was := self._place(copy.source)) in self._open:
                                    self._open[self._place(copy.target)] = self._open.pop(was)
                            continue  # `touch a.py`, `cp a.py old/a.py`: the text is known
                        copied[base] = copy
                    else:
                        copied.pop(base, None)
                    self._places.add(f"?/{written}" if at is None else self._place(at))
                    if at is not None:
                        self._open[self._place(at)] = None
                    self.wrote_runnable = True
                    self._targets.add(base)
                    self._abs_targets.append(at if start and at else written)
                    self._forget_runs(base)  # a fresh write must be re-verified
                    if own is None or (copy and known and _basename_any(copy.source) in doubted):
                        self._doubtful.add(base)
                    self._suite_verified = False  # ...and a prior green suite did not see it
                    self._suite_unscoped = False  # ADR-0141: scoped or not, it predates this
                wrote = self._note_written(
                    command,
                    self._held_before.pop(call.id, None),
                    origins,
                    {path for path, turns in origins.items() if turns},
                )
                if not self.wrote_runnable:
                    continue
                self._note_changes(command, well=True)
                # Only a command that actually EXECUTES a written file verifies it (not one
                # that merely names it). With an acceptance string, the run output must ALSO
                # contain it (catches "exits 0 but prints the wrong thing"); without one,
                # exit-0 suffices.
                data = result.data or {}
                output = (result.output or "").replace("\r\n", "\n")  # Python's lines on Windows
                cut = bool(data.get("truncated"))
                over = not data.get("background")
                executed = _executed_targets(command, self._targets, output, cut=cut, over=over)
                ran_before = set(self._ran)
                wrote |= set(map(_basename_any, origins))
                executed &= self._note_runs(command, result, wrote)
                self._count_as_before(command, output, over=over)
                if not over:
                    # Answered before the command ended: judged when the turn wants to (ADR-0455).
                    first = executed - ran_before
                    self._background[str(data.get("task_id"))] = (command, executed, first)
                    self._launched[str(data.get("task_id"))] = self._held
                else:
                    self._credit(command, executed, output, cut=cut)
                    self._reopen(command)
                self._verified -= kept & self._unseen
                for base, copy in copied.items():
                    self._take_over(base, copy, command)
        self._held = {path: _digest(path) for path in self._places}

    def _note_texts(self, command: str, written: list[str]) -> dict[str, bool | None]:
        """Note whose text a command left in each file that it wrote (:func:`_origins`), and in a
        fetched one that it changed. A name that only the model's shell can tell is left out."""
        changed = [
            place.removeprefix("?/")
            for place, turns in self._texts.items()
            if turns is False and _rewrites(command, _basename_any(place))
        ]
        named = [path for path in written if set("$`").isdisjoint(path)]
        start = _starts_in(command)
        edited = self._note_parts(command, start)
        if not named and not changed:
            return {}
        origin = _origins(command, partial(self._whose, start), partial(self._foreign, start))
        found = {path: origin(path) for path in named}
        for path, turns in found.items():
            if turns is False and (path in edited or _rewrites(command, _basename_any(path))):
                found[path] = None
        found |= dict.fromkeys(changed, None)
        for path, turns in found.items():
            at = self._at(_starts_for(command, path), path)
            self._texts[at] = turns
            if turns is not True and at.startswith("?/"):  # it may be any file of that name
                same = _basename_any(path)
                self._texts |= {p: None for p in self._texts if _basename_any(p) == same}
        return found

    def _note_parts(self, command: str, start: str | None) -> set[str]:
        """Note which files' texts went into each file that a command wrote, but not whole. Return
        those of the files that got such a text of their own back, or one that a program has written
        in this turn: ``grep -v x a.py > new; mv new a.py`` changes ``a.py``, as ``sed -i`` does."""
        edited: set[str] = set()
        for path, (given, whole) in _made_from(command).items():
            at = self._at(start, path)
            sources = {self._at(start, word) for word in given}
            parts = set().union(*(self._parts.get(source, set()) for source in sources))
            parts |= set() if whole else sources
            self._parts[at] = parts
            if os.path.isdir(at):  # `cp a.py b.py old/`
                self._parts |= {self._place(f"{at}/{_basename_any(w)}"): parts for w in given}
            if at in self._parts[at] or any(self._is_new(s, at if whole else s) for s in sources):
                edited.add(path)
        return edited

    def _is_new(self, source: str, moved: str) -> bool:
        """Whether a file was written in this turn by nothing that the gate has seen: a program, or
        code. If it is gone, it is ``moved`` now, with the time that it had."""
        if source in self._texts or source in self._parts:
            return False
        try:
            return os.stat(source if os.path.exists(source) else moved).st_mtime > self._began
        except OSError:
            return False

    def _at(self, start: str | None, path: str) -> str:
        """The whole path of a file for a command whose paths start in ``start``."""
        known = start is not None or os.path.isabs(path)
        return self._same(self._place(posixpath.join(start or "", path))) if known else f"?/{path}"

    def _same(self, place: str) -> str:
        """The script of this turn that ``place`` is another name of, a link say, or ``place``."""
        for path in self._places if place not in self._places else ():
            try:
                if os.path.samefile(path, place):
                    return path
            except OSError:  # one of them is gone
                continue
        return place

    def _foreign(self, start: str | None, path: str) -> bool:
        """Whether this turn has put a text into ``path`` that is not known to be its own."""
        return self._texts.get(self._at(start, path), True) is not True

    def _whose(self, start: str | None, path: str) -> bool | None:
        """Whether ``path`` holds a text of the turn, for a command whose paths start in ``start``.
        None if nobody can tell."""
        base, at = _basename_any(path), self._at(start, path)
        if at in self._texts and at[:2] != "?/":
            return self._texts[at]
        same = [place for place in self._texts if _basename_any(place) == base]
        unknown = start is None or any(place.startswith("?/") for place in same)
        return None if same and unknown else False

    def _place(self, path: str) -> str:
        """The whole path of a file, whose folder may be a link."""
        folder, name = os.path.split(os.path.normpath(os.path.join(self._folder, path)))
        return os.path.join(os.path.realpath(folder), name)

    def _apart(self, base: str) -> set[str]:
        """The scripts of this turn that share the name ``base``, by their whole paths, if there are
        at least two and each path is known. Else none: then the name says all there is to say."""
        found = {path for path in self._places if _basename_any(path) == base}
        return found if len(found) > 1 and not any(p.startswith("?/") for p in found) else set()

    def _meant(self, command: str | None, base: str, *, sure: bool) -> set[str]:
        """Which of the scripts that share a name a command may run, by their paths, or, with
        ``sure``, runs. In doubt all of them, as if they were one."""
        among = {path for path in self._places if _basename_any(path) == base}
        if command is None or not self._apart(base):
            return among
        if _HIDES_A_FOLDER.search(without_texts(command)):
            return among
        folder: str | None = ""
        named: set[str] = set()
        may: set[str] = set()
        ran: set[str] = set()
        count = 0
        for step in steps(command):
            if _program(step.words[0]) in ("cd", "popd", "pushd"):
                to = step.words[1:]
                plain = len(to) == 1 and to[0][:1] != "-" and set("$`~").isdisjoint(to[0])
                plain = plain and step.proven and not step.into and step.words[0] == "cd"
                folder = os.path.join(folder, to[0]) if plain and folder is not None else None
            here = [word for word in step.words if _basename_any(word) == base]
            count += len(here) + sum(_basename_any(path) == base for path in step.writes)
            if any("$" in word or "`" in word for word in here):
                return among
            if folder is None and not all(map(os.path.isabs, here)):
                return among
            paths = {self._place(os.path.join(folder or "", word)) for word in here}
            named |= paths
            may_run = _may_run_of(step.words, {base})
            if step.into or step.reads or any(_matching(name, {base}) for name in may_run):
                may |= paths
            if _run_by(step.words, {base})[0]:
                ran |= paths
        if not named or count < _mentions(command, base) or any(map(os.path.islink, named)):
            return among  # a loop, a variable or a text names it, or it goes by another name too
        return ((sure and ran) or may or named) & among

    def _close(self, command: str | None, bases: Iterable[str], *, seen: Collection[str]) -> None:
        """Count the scripts that a command has shown to work, each by its whole path. ``seen`` are
        those whose own exit status showed it."""
        for base in bases:
            for path in self._meant(command, base, sure=True):
                self._open.pop(path, None)
                if base in seen and (text := self._ran_text(command, path)):
                    self._ran_texts[text] = None

    def _ran_text(self, command: str | None, path: str) -> str | None:
        """The text that a command has run at ``path``, or None if that may be another one than
        the file holds now."""
        base, now, before = os.path.basename(path), _digest(path), self._held.get(path, "")
        if command is None:
            return None
        if before == now and self._apart(base):  # was it only its namesake that was written?
            written = {w for w in _shell_write_targets(command) if _basename_any(w) == base}
            places = {self._at(_starts_for(command, word), word) for word in written}
            if places and path not in places and not any(p.startswith("?/") for p in places):
                return now
        if _is_changed(command, base, False, well=True):
            return None
        if before != now and _writes_after_its_run(command, base):
            return None
        if self._late and before and base not in map(_basename_any, _shell_write_targets(command)):
            return before  # what the file holds now may have come after the start
        return now

    def _reopen(self, command: str | None) -> None:
        """A command that wrote another text to a script once it had run it, as in
        ``python a.py && cp x a.py``, has shown nothing about that text."""
        for path in self._places if command is not None else ():
            base = os.path.basename(path)
            changed = base in self._targets and self._held.get(path, "") != _digest(path)
            if changed and _writes_after_its_run(command or "", base):
                self._forget_runs(base)
                self._open[path] = None

    def _settled(self) -> set[str]:
        """The names of the scripts that need nothing more. Not one that two scripts share while a
        run of one of them is missing. One that still runs in the background counts (ADR-0455)."""
        return {b for b in self._verified if self._open.keys().isdisjoint(self._apart(b))} | (
            self._alive
        )

    def _match_texts(self) -> None:
        """Read what only the files tell. A script whose text a run has shown to work, by another
        path or before a ``touch``, needs none. If scripts of the turn share a name, one that is
        gone needs none either, and the model is asked about a text that has run without a proof."""
        shared = any(map(self._apart, self._targets))
        for path, state in list(self._open.items()):
            base = os.path.basename(path)
            if not os.path.exists(path) and self._apart(base):
                del self._open[path]
            elif (text := _digest(path)) in self._ran_texts:
                last = self._ran_texts[text]
                if last is None and (state is None or base not in self._failed):
                    del self._open[path]
                    self._verified.add(base)
                elif shared and last is not None and state is None:
                    self._open[path] = last
                    self._ran.setdefault(base, last)

    def _scripts(self) -> int:
        """How many scripts the turn wrote."""
        return sum(len(self._apart(base)) or 1 for base in self._targets)

    def _is_settled(self, path: str) -> bool:
        """Whether one script needs nothing more: not even if a namesake of it still does."""
        base, place = os.path.basename(path), self._place(path)
        waiting = self._open.keys() & self._apart(base)
        return base in self._settled() or bool(waiting) and place not in waiting

    def _knows(self, copy: _Copy) -> bool:
        """Whether a copy has the text of a script of this turn, as far as the command is plain, and
        its two names stand for no other script of the turn. If not, it is a new text."""
        old, new = _basename_any(copy.source), _basename_any(copy.target)
        source, target = self._place(copy.source), self._place(copy.target)
        named = {path for path in self._places if _basename_any(path) in (old, new)}
        plain = copy.placed or old != new or source == target  # in doubt the model is asked
        return plain and source in named and named <= {source, *([target] if old != new else [])}

    def _leave(self, old: str, copy: _Copy) -> None:
        """Forget the path that a file was moved away from."""
        if copy.moved and copy.proven:
            self._abs_targets = [p for p in self._abs_targets if os.path.basename(p) != old]

    def _take_over(self, base: str, copy: _Copy, command: str) -> None:
        """A script was copied or moved to ``base``: its text is not new, so what is known about it
        still holds. A script that ran under its old name is not run again under the new one."""
        old = _basename_any(copy.source)
        sure = copy.placed and self._changed.isdisjoint((old, base))
        if old in self._verified - self._unseen and sure:
            self._verified.add(base)
            self._as_a_copy.add(base)
        if old in self._ran:
            ran, stands = self._ran[old]
            self._ran[base] = (ran if sure and copy.proven else " ".join(command.split()), stands)
        if old in self._failed:
            self._failed.add(base)
        if old in self._owed:
            self._owed.add(base)
        if base in self._verified:
            self._open.pop(self._place(copy.target), None)
        elif base in self._ran:
            self._open[self._place(copy.target)] = self._ran[base]
        for task_id, (sent, executed, first) in self._background.items():
            if old in executed:
                # An earlier command names the old one only, but its end speaks for both.
                sent = sent if sent == command else None
                self._background[task_id] = (sent, executed | {base}, first)
        if copy.moved and copy.proven:  # there is no such file any more
            self._targets.discard(old)
            self._open.pop(self._place(copy.source), None)
            self._leave(old, copy)

    def _note_changes(self, command: str, *, well: bool) -> None:
        """Note which scripts hold another text than the one that ran, or may, behind a command."""
        for base in self._targets:
            if _is_changed(command, base, base in self._changed, well=well):
                self._changed.add(base)
            else:
                self._changed.discard(base)
        self._verified -= self._changed & self._as_a_copy

    def _note_runs(self, command: str, result: ToolResultBlock, wrote: set[str]) -> set[str]:
        """Mark the written scripts a command may have run, however it ended; return them. Of those
        in ``wrote``, which the command wrote, a run of a text in doubt counts only behind each step
        that may have written it.

        A call that was refused ran nothing: it is an error without an exit code. A command
        stopped at its timeout has none either, but it ran, and one that broke off while it was
        started, whose result holds only the command, may have.
        """
        data = result.data or {}
        code = data.get("exit_code")
        broke_off = data.get("timed_out") or set(data) == {"command"}
        if result.is_error and code is None and not broke_off:
            return set()
        output = result.output or ""
        if data.get("background"):
            stands = _RUNS_ON
        elif code is None:
            stands = "was cut off" if result.is_error else "ended"
        else:
            stands = f"ended with exit code {code}"
        ran: dict[str, tuple[str, str]] = {}
        statements = _statements(command)
        run = _may_have_run(command, set(self._targets))
        writers: set[str] | None = None
        for base in self._targets:
            left, may = statements, base in run
            # ``perl -pi a.py`` changes a.py and runs no line of it. A run behind the write counts.
            if base in self._doubtful:
                if base in wrote and writers is None:
                    writers = self._writers(command)
                also = writers if base in wrote else None
                if not _runs_after_writing(command, base, also):
                    writes = [
                        any(_may_have_written(s, base, also) for s in steps(p)) for p in statements
                    ]
                    left = statements[max((i + 1 for i, w in enumerate(writes) if w), default=0) :]
                    may = may and base in _may_have_run("\n".join(left), {base})
            shown = [statement for statement in left if _may_run(statement, base)]
            if may:
                shown = shown or left
            if shown and not _never_started(statements, base, output, code):
                ran[base] = (shown[-1], stands)
        self._note_open(command, ran)
        self._asked -= set(ran)
        if result.is_error:
            self._failed |= set(ran)
            self._owed |= set(ran)
        elif stands != _RUNS_ON:
            self._note_failures(command, output)
        return set(ran)

    def _note_open(self, command: str | None, ran: dict[str, tuple[str, str]]) -> None:
        """Note the last command that may have run each script, by its name and by its path."""
        self._ran |= ran
        for base, last in ran.items():
            for path in self._meant(command, base, sure=False):
                if path in self._open:
                    self._open[path] = last
                if text := self._ran_text(command, path):
                    self._ran_texts.setdefault(text, last)

    def _named_before(self, command: str) -> set[str]:
        """The scripts that the gate before ADR-0455 took for run by ``command``.

        That rule read the command as one line, here-document and all. So it saw runs that
        :func:`_may_have_run` may miss. But it also took a script for run that was only read,
        checked or moved, or named in a text. Where the command can have done no more than that,
        there is none, and the harness gives the script its first run (ADR-0460).
        """
        if _only_handles(command):
            return set()
        return _named_in_a_run(command, self._targets, first=True)

    def _count_as_before(self, command: str, output: str, *, over: bool) -> None:
        """Note what the gate counted before ADR-0455 for a command that ended without an error,
        or (not ``over``) that was sent to the background.

        The model is asked about each script that this rule alone has seen. A green suite of that
        rule may have run them all. If it now shows no verdict, its Python test files are left to
        the harness: they are made to be run again, and they tell how the suite stands.
        """
        if self.acceptance is None or self.acceptance in output:
            counted = self._named_before(command)
            self._counted_before |= counted
            for base in counted - set(self._ran):
                last = (" ".join(command.split()), "ended without an error")
                self._note_open(command, {base: last})
                self._asked.discard(base)
        if self.acceptance is None and _passed_before(command, output):
            unknown = over and not _SUITE_FAILED.search(output)
            tests = {base for base in self._targets if _TEST_MODULE_RE.match(base)}
            self._suite_counted_before = self._targets - (tests if unknown else set())

    def _forget_runs(self, base: str) -> None:
        """A script was written: what ran or runs before it says nothing about the new text."""
        self._counted_before.discard(base)
        self._suite_counted_before = set()
        self._verified.discard(base)
        self._unseen.discard(base)
        self._ran.pop(base, None)
        self._asked.discard(base)
        self._failed.discard(base)
        self._doubtful.discard(base)
        for task_id, (sent, executed, first) in self._background.items():
            if sent and (base in sent or _runs_test_suite(sent)):
                sent = None
            self._background[task_id] = (sent, executed - {base}, first - {base})

    def _note_failures(self, command: str, output: str) -> None:
        """Note which scripts failed in a command that ended with 0, where its output shows it."""
        for base, stands in _shown_to_fail(command, self._targets, output).items():
            if base in self._ran:
                self._note_open(command, {base: (self._ran[base][0], stands)})
                self._failed.add(base)
                self._owed.add(base)

    def _judge_background(self) -> None:
        """Ask how each command sent to the background stands, now that the turn wants to end.

        One that still runs is no failure, a server say, so it holds nothing back while it runs.
        One that ended by itself counts by its exit code, like any other. What cannot be told (the
        model stopped it, or the task table does not know it) counts as it did before ADR-0455.
        """
        self._alive = set()
        self._suite_alive = False
        held = self._held
        for task_id, (command, executed, first) in list(self._background.items()):
            seen = self._background_run(task_id) if self._background_run is not None else None
            status, code, output = seen or ("unknown", None, "")
            output, cut = output.replace("\r\n", "\n"), _LEFT_OUT.match(output) is not None
            if status == "running":
                if self.acceptance is None or self.acceptance in output:
                    self._alive |= executed
                self._suite_alive |= self._suite_is_green(command, output, cut=cut, over=False)
                continue
            del self._background[task_id]
            self._held, self._late = self._launched.pop(task_id, {}), True
            over = status == "completed"
            proven = executed
            if over and command is not None:  # only now its output is known
                proven = _executed_targets(command, self._targets, output, cut=cut)
            statements = _statements(command or "")
            waits = {base for base, (_, stands) in self._ran.items() if stands == _RUNS_ON}
            named = executed | proven | _may_have_run(command or "", waits)
            never = {b for b in named if _never_started(statements, b, output, code)}
            for base in named:
                if base in never & first:
                    self._ran.pop(base, None)
                    self._counted_before.discard(base)  # it was counted as the command started
                    for path in self._meant(command, base, sure=False) & self._open.keys():
                        self._open[path] = None
                elif base in self._ran and code is not None:
                    last = (self._ran[base][0], f"ended with exit code {code}")
                    self._note_open(command, {base: last})
                    if code != 0:
                        self._failed.add(base)
                        self._owed.add(base)
            if code == 0:
                self._note_failures(command or "", output)
            if not over or code == 0:
                self._credit(command, proven - never, output, cut=cut, over=over)
                self._reopen(command)
        self._held, self._late = held, False

    def _credit(
        self,
        command: str | None,
        executed: set[str],
        output: str,
        *,
        cut: bool,
        over: bool = True,
    ) -> None:
        """Count a command that ended without an error: ``executed`` are the scripts it proves.

        ``command`` is None when it can no longer speak for the suite (see ``_background``).
        ``cut`` and ``over``: see :meth:`_suite_is_green`.
        """
        if command is not None and _hides_a_start(command, output):
            executed = set()
        if self.acceptance is None or self.acceptance in output:
            seen = _executed_targets(
                command or "", self._targets, output, cut=cut, over=over, seen=True
            )
            if command is not None and over and _uncaught(command, output):
                executed = executed & seen  # `python a.py | tail` that shows how it broke off
            self._unseen = (self._unseen | (executed - self._verified)) - (executed & seen)
            self._verified |= executed
            self._close(command, executed, seen=seen)
            self._owed -= executed & self._settled()
            self._as_a_copy -= executed
        # A green run of a recognized test runner (this is the success path — is_error
        # is False here) verifies the written modules through their tests even though
        # their filenames are imported, not named as run tokens. It satisfies the gate
        # as a whole — but only when no exact-output literal was demanded (a suite run
        # does not demonstrate a specific stdout string, so an acceptance check still
        # requires a direct run that prints it).
        # ...and only when the exit status the harness saw is the RUNNER's own. A model
        # that writes `uv run pytest 2>&1 | tail -10` hands us TAIL's status, so a suite
        # with failures arrived here as a SUCCESS and credited the gate GREEN (ADR-0139;
        # measured over six probe runs in which nearly every pytest invocation was piped).
        # Where the status is not the runner's, the verdict is read from the text instead,
        # and a text carrying no verdict credits nothing.
        if command is not None and self._suite_is_green(command, output, cut=cut, over=over):
            self._suite_verified = True
            if not _suite_run_is_scoped(command) or self._selection_is_the_suite(command):
                self._suite_unscoped = True

    def _suite_is_green(
        self, command: str | None, output: str, *, cut: bool, over: bool = True
    ) -> bool:
        """Whether ``command`` ran a green suite: see :func:`_suite_run_is_green`."""
        return (
            self.acceptance is None
            and command is not None
            and _runs_test_suite(command)
            and _suite_run_is_green(command, output, cut=cut, over=over)
        )

    def _selection_is_the_suite(self, command: str) -> bool:
        """Whether a run that narrowed itself to test FILES named every test file the workspace
        holds — so the narrowing was the spelling of the command, not its scope.

        ADR-0141, amended 2026-09-26. Measured on a 19-task campaign: 18 of the rail's 21
        firings were on a workspace with ONE test file — the one just written, or the fixture's
        only one — so ``pytest tests/test_x.py`` HAD run the whole suite and the unscoped run
        the rail asked for re-ran the same file. Consulted only for a scoped green run, so the
        census is read once per such run. Everything the census cannot settle leaves the rail
        asking: no census, an unknown (``None``) or empty reading, a node id or narrowing flag
        (part of a file), or two directories sharing a test basename (a name cannot say which
        of them ran).
        """
        if self._test_file_census is None:
            return False
        selected = _selected_test_files(command)
        if not selected:
            return False
        census = self._test_file_census()
        if not census:
            return False
        names = [_basename_any(path).lower() for path in census]
        if len(set(names)) != len(names):
            return False
        return set(names) <= selected

    @property
    def suite_scoped_only(self) -> bool:
        """The turn's green-suite credit rests ENTIRELY on runs that narrowed themselves.

        ADR-0141. ``_suite_verified`` means "a green test-runner run verified the whole turn",
        and a run scoped to one file cannot: measured 2026-09-11 on a 35B model, a session
        added three helpers to ``providers/text_tools.py``, ran
        ``pytest tests/test_text_tools.py -v | tail -30``, saw "67 passed", said "All done --
        67/67 tests pass", and left the FULL suite at 2 failed where the clean tree was green.
        Both arms of the probe did it. False only when no suite ran at all, so a turn verified
        file-by-file (ADR-0110's fallback) is untouched.
        """
        return self._suite_verified and not self._suite_unscoped

    def needs_verification(self) -> bool:
        """True when the turn should not end yet: a runnable file written, not yet verified.

        Verification is satisfied by a per-target run OR a green test-runner run — see the
        :attr:`verified` property. (``wrote_runnable`` implies ``_targets`` is non-empty, so
        this is the old ``not (_targets <= _verified)`` plus the green-suite short-circuit.)
        """
        self._judge_background()
        self._match_texts()
        return self.enabled and self.wrote_runnable and not self.verified

    def can_nudge(self) -> bool:
        """Whether another verification attempt is allowed before giving up (recipe_stalled).

        The cap scales with the number of runnable files written this turn: verifying N files
        takes ~N runs (the harness issues one per pending target), so a fixed cap below N cuts a
        model off mid-verification and stalls a COMPLETE turn as recipe_stalled. Measured on a
        4-file library+callers ripple refactor at the default cap of 3 (ADR-0135): the harness
        walks pending_target in reverse write order, spends its three attempts on the last three
        files, and never reaches the first-written library module. ``attempt_cap`` stays the
        floor, so the common 1-3 file case is unchanged.

        Nor is there one when each script left has run and the model has been asked about it
        since: the same question again would only spend the attempts (ADR-0455).
        """
        return self.nudges < max(self.attempt_cap, self._scripts()) and (
            self._target_to_ask() is not None or not self._targets
        )

    def pending_target(self) -> str | None:
        """The most-recently-written runnable script still needing verification, else None."""
        for path in reversed(self._abs_targets):
            if not self._is_settled(path):
                return path
        return None

    def unrun_target(self) -> str | None:
        """The script that is the harness's to run, if there is one: the newest one that is not
        verified, and only if it has not run yet.

        One that the gate counted before ADR-0455 is passed over, and so is what a suite may have
        run that was green to it (:meth:`_count_as_before`). So whatever way a command has of
        starting a script, the harness repeats no run that it did not repeat then.
        """
        counted = self._counted_before | self._suite_counted_before
        for path in reversed(self._abs_targets):
            if self._in_doubt(path):
                continue  # nobody asked for that run: the model is asked
            first = self._never_ran(path)
            if not self._is_settled(path) and (first or os.path.basename(path) not in counted):
                if not self.already_ran(path):
                    return path
                base = os.path.basename(path)
                if base not in self._asked or not self._apart(base):
                    return None
        return None

    def already_ran(self, path: str) -> bool:
        """Whether ``path`` has run since it was last written, by whoever and however it ended.

        ADR-0455: a script may change files each time it runs (a one-time edit, an append), so the
        harness does not run one a second time. The model, which knows what it does, is asked.
        """
        return os.path.basename(path) in self._ran and not self._never_ran(path)

    def _never_ran(self, path: str) -> bool:
        """Whether only namesakes of a script have run."""
        base, place = os.path.basename(path), self._place(path)
        if base in self._suite_counted_before or place not in self._apart(base):
            return False
        return place in self._open and self._open[place] is None

    def _target_to_ask(self) -> str | None:
        """The newest unverified script the model still has something to be told about."""
        for path in reversed(self._abs_targets):
            asked = os.path.basename(path) in self._asked
            asked = asked and (self.already_ran(path) or self._in_doubt(path))
            if not asked and not self._is_settled(path):
                return path
        return None

    def _may_vouch(self, base: str) -> bool:
        """Whether the model's word can settle ``base``: its last command ended without an error.

        Not once it has failed as it now is: a later command may only have looked at it. And not
        where the turn demands an exact output, which only a run shows.
        """
        return (
            self.acceptance is None
            and base not in self._failed
            and self._ran.get(base, ("", ""))[1] in _ENDED_WELL
        )

    def _in_doubt(self, path: str) -> bool:
        """Whether nobody can tell that a script holds a text of the turn (ADR-0470, ADR-0498): the
        harness runs none that it does not know to hold such a text now. What a write tool left of
        a script that it edited counts too, but not for one of two scripts that share a name. Those
        are each judged by their own path."""
        base, place = os.path.basename(path), self._place(path)
        if self._texts.get(place, True) is not True:
            return True
        apart = self._apart(base)
        digest = _digest(place)
        if digest not in self._own and (digest not in self._edited or place in apart):
            return True
        return base in self._doubtful and place not in apart

    def _may_go_unrun(self, path: str) -> bool:
        """Whether the model's word that a file needs no run settles it (ADR-0470)."""
        unrun = self._in_doubt(path) and not self.already_ran(path) and not self._is_settled(path)
        return unrun and os.path.basename(path) not in self._owed and self.acceptance is None

    def take_answer(self, text: str) -> None:
        """Read the reply that wants to end the turn for the answer that :meth:`nudge` asks for.

        A script the model was asked about counts once the reply says, on a line of its own, that it
        worked and what shows it (ADR-0455). Any other reply leaves it unverified.
        """
        for base in self._asked - self._settled():
            named = [path for path in self._abs_targets if os.path.basename(path) == base]
            unrun = [path for path in named if self._may_go_unrun(path)]
            if unrun and _says_no_run(text, base):
                self._verified.add(base)
                for path in unrun:
                    self._open.pop(self._place(path), None)
            elif self._may_vouch(base) and _says_it_worked(text, base):
                self._verified.add(base)
                for path in self._meant(None, base, sure=True):
                    if self._open.get(path):
                        del self._open[path]
                self._unseen.discard(base)

    def consume_attempt(self) -> None:
        """Count one verification attempt (e.g. a harness-issued run) toward the cap."""
        self.nudges += 1

    def stand_down(self) -> list[str]:
        """Release the runnables written so far from the finish gate; return their paths.

        ADR-0244: called when a turn-end hook refused the ``recipe_stalled`` end. The gate spent
        its attempts on these files and the hook has taken the turn on, so they no longer hold
        the turn's end. A runnable written after this arms the gate again, with a fresh attempt
        budget. :attr:`written_paths` still lists every runnable the turn wrote. The completion
        critic and the quality gate key on :attr:`wrote_runnable` too, so they also leave the
        released files alone until a new runnable is written.
        """
        released = list(dict.fromkeys(self._abs_targets))  # write order, each path once
        self._released.extend(self._abs_targets)
        self.wrote_runnable = False
        self._targets.clear()
        self._abs_targets.clear()
        self._doubtful.clear()
        self._texts.clear()
        self._parts.clear()
        self._owed.clear()
        self._open.clear()
        self.nudges = 0
        return released

    @staticmethod
    def _run_hint(target: str | None) -> str:
        """A language-correct 'how to run it' clause for the nudge, derived from the target.

        Prefers the exact command the harness itself would use (:func:`resolve_run_command`,
        which resolves an interpreter actually on PATH); falls back to the preferred
        interpreter for the extension when none is installed. So a ``.js`` target yields
        ``node "app.js"`` and a ``.sh`` target ``bash "build.sh"`` — never a hardcoded ``py``
        for a non-Python file (which a literal-minded weak model would run and fail). (review2 #1)
        """
        if not target:
            return "run it with the right interpreter"
        cmd = resolve_run_command(target)
        if cmd is not None:
            return f"run it now, e.g. `{cmd}`"
        exes = _INTERPRETER_BY_EXT.get(os.path.splitext(target)[1].lower(), ())
        if exes:
            prog = "deno run" if exes[0] == "deno" else exes[0]
            return f'run it now, e.g. `{prog} "{target}"`'
        return "run it with the right interpreter"

    def nudge(self) -> str:
        """Consume one attempt and return the one-step corrective instruction to inject."""
        self.nudges += 1
        target = self._target_to_ask() or self.pending_target()
        base = os.path.basename(target or "")
        if target is not None and self.already_ran(target):
            self._asked.add(base)
            command, stands = self._ran[base]
            name = base
            if (place := self._place(target)) in self._apart(base):
                command, stands = self._open.get(place) or (command, stands)
                name = target
            if len(command) > 200:
                command = command[:200] + "..."
            message = (
                f"{name} may have run, but nothing shows that it worked. The last command that "
                f"names it was `{command}`, and it {stands}. Read what it printed and decide: the "
                "script failed, it did not start, or the exit code is another command's. If it "
                "failed, fix the file. Then, and only if a second run is safe, "
                f"{self._run_hint(target)}, with nothing after it. If a second run would repeat a "
                "change, do not run it: check its result instead."
            )
            if self._may_vouch(base):
                message += (
                    " If it did work, say so in your answer, on a line of its own: "
                    f"`{base} worked: yes, ` and then what shows it."
                )
        elif target is not None and self._in_doubt(target):
            self._asked.add(base)
            if self._texts.get(self._place(target), True) is True and base not in self._doubtful:
                message = (
                    f"{base} may hold a text that you did not write: something else has changed "
                    "it, or a command that wrote it could have put another text there. As it is "
                    "now, it has not run. If it is your work and a run does no harm, "
                    f"{self._run_hint(target)}. If a run would do harm, do not run it."
                )
            else:
                message = (
                    f"A command wrote {base}, and nothing shows whether it is your work or was "
                    "only there to be read. As it is now, it has not run. If it is your work and a "
                    f"run does no harm, {self._run_hint(target)}. If it was only there to be read, "
                    "or a run would do harm, do not run it."
                )
            if self._may_go_unrun(target):
                message += (
                    " Then say so in your answer, on a line of its own: "
                    f"`{base} needs no run: yes, ` and then why."
                )
        else:
            message = (
                "You created or edited a runnable script but have not run it successfully yet. "
                f"{self._run_hint(target)} to verify it works; if it errors, fix "
                "the file and run it again. Do not finish until the program runs without error."
            )
        if self.acceptance is not None:
            message += (
                f" The program must print `{self.acceptance}`; if it ran but did not "
                "produce that, fix it and run again."
            )
        return message
