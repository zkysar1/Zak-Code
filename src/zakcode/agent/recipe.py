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

import contextlib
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
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator
from functools import cache, lru_cache, partial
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
        named = behind[:1]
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
    redirect), ``tee``, and the verb tables above. Everything else is ignored -- a write hidden
    inside ``python -c`` or a ``patch`` stream is not detected, and the gate then behaves exactly
    as it did before, which is the safe direction.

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
        for path in [*step.writes, *_tees(step.words)]:
            found[path] = None
    return [path for path in found if path[:1] != "$"]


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
        option = re.fullmatch(r"(?:-[a-zA-Z]*t|--t[a-z-]*(?:=|$))(.*)", word)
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


#: Code that may write a file under a name that the reader of shell writes
#: (:func:`_shell_write_targets`) does not see: by itself or by a program that it starts.
_WRITES_UNSEEN = re.compile(
    _WRITES_A_FILE.pattern
    + r"|\burlretrieve\b|\bwriteTextFile\b|\bappendFile|\bcreateWriteStream\b|\bcopyFile"
    + r"|\brenameSync\b|\bextractall\(|\bopen\(.{0,200}?,\s*(?:mode\s*=\s*)?['\"][rb]*[wax+]"
    + r"|\bsubprocess\b|\bos\.(?:system|popen)\b|\bchild_process\b|\bexecSync\b|\bspawn"
    + r"|(?i:\b(?:Set-Content|Add-Content|Out-File|Invoke-(?:WebRequest|RestMethod))\b)"
    + r"|(?i:\b(?:DownloadFile|iwr|irm)\b)"
)
#: A script with one of these extensions, or with none, is read as commands.
_SHELL_SCRIPTS = frozenset({"", ".bash", ".sh"})
#: A script with one of these may write a file by a redirect as well as by code: ``"x" > a.py``.
_REDIRECTING = _SHELL_SCRIPTS | {".ps1"}
#: Code that may bring a text from elsewhere into a file that it writes: it fetches, unpacks or
#: starts a program.
_FETCHING_CODE = re.compile(
    r"\burlretrieve\b|\burlopen\b|\burllib\b|\brequests\.|\bhttpx\b|\baiohttp\b|\bfetch\("
    r"|\bextractall\(|\bunpack_archive\b|\bsubprocess\b|\bos\.(?:system|popen)\b"
    r"|\bchild_process\b|\bexecSync\b|\bspawn|\bDownloadFile\b"
    r"|\bInvoke-(?:WebRequest|RestMethod)\b|\b(?:iwr|irm)\b"
)
#: The options of ``curl`` with which it writes a file, also in a cluster: ``-sSfLo``, ``-ox.py``.
_CURL_SAVES = re.compile(
    r"-[#0-9a-zA-Z]*[oOJKDc].*"
    r"|--(?:output|remote-name|remote-header-name|config|dump-header|cookie-jar|trace)\S*"
)
#: The programs that get a file from somewhere else, as a word names them.
_DOWNLOADS = re.compile(
    r"\b(?:curl|wget|iwr|irm|Invoke-(?:WebRequest|RestMethod))\b", re.IGNORECASE
)
#: ``wget`` that saves nothing: ``-qO-``, ``-O /dev/null``, ``--spider``.
_WGET_SHOWS = re.compile(
    r"(?<!\S)(?:-[a-zA-Z]*O ?(?:-|/dev/null|NUL|nul|'\$null')"
    r"|--output-document[= ](?:-|/dev/null|NUL|nul|'\$null')|--spider)(?!\S)"
)
#: An option of ``curl`` that saves to nowhere: ``-o /dev/null``, ``-so/dev/null``, ``-o NUL``.
_TO_NOWHERE = re.compile(
    r"(?<!\S)(?:-[#a-zA-Z0-9]*o|--output)[ =]?(?:/dev/null|NUL|nul|\$null)(?!\S)"
)
#: Where a redirect keeps nothing.
_NOWHERE = frozenset({"/dev/null", "$null", "NUL", "nul", "-"})
#: The programs that get a text from another machine (:func:`_fetches`).
_FETCHERS = frozenset(
    [
        "aria2c",
        "certutil",
        "curl",
        "ftp",
        "gh",
        "http",
        "https",
        "invoke-restmethod",
        "invoke-webrequest",
        "irm",
        "iwr",
        "lftp",
        "lynx",
        "nc",
        "ncat",
        "rsync",
        "scp",
        "sftp",
        "socat",
        "ssh",
        "start-bitstransfer",
        "w3m",
        "wget",
        "xh",
    ]
)
#: Of them, those that keep what they get though no redirect says so.
_KEEPERS = frozenset(
    ["aria2c", "certutil", "ftp", "lftp", "rsync", "scp", "sftp", "socat", "start-bitstransfer"]
)
#: The programs that may run or keep what a pipe gives them.
_TAKERS = (
    SHELLS
    | _INTERPRETERS
    | frozenset(
        [
            "add-content",
            "bsdtar",
            "cp",
            "cpio",
            "dd",
            "eval",
            "git",
            "iex",
            "install",
            "invoke-expression",
            "out-file",
            "patch",
            "perl",
            "set-content",
            "source",
            "sponge",
            "tar",
            "tee",
            "unzip",
            "xargs",
            ".",
        ]
    )
)
#: Calls that save what they get, or hand it on, whatever the words around them.
_SAVES_BY_NAME = re.compile(
    r"\b(?:DownloadFile|DownloadString|Start-BitsTransfer|clone_from)\b", re.IGNORECASE
)
#: Code that runs a text, which may be one it got.
_RUNS_TEXT = re.compile(r"\b(?:exec|eval)\b")
#: An address of another machine, as ``git`` takes it: ``https://…``, ``git@host:path``.
_ADDRESS = re.compile(r"://|^[\w.-]+@[\w.-]+:")
#: What ``scp`` and ``rsync`` take for a file of another machine: ``host:a.py``, not ``C:\\a.py``.
_REMOTE_PATH = re.compile(r"(?![A-Za-z]:[\\/])[\w.@${}-]+:")
#: Programs that run another one as it is given to them, so that an ``ssh`` behind one is one.
_WRAPS = frozenset(
    [
        "flock",
        "proxychains",
        "proxychains4",
        "setsid",
        "sshpass",
        "torsocks",
        "unbuffer",
    ]
)
#: Programs that run a command that one of their words holds: ``tmux new -d "curl -o a URL"``.
_QUOTING = frozenset(["flock", "screen", "script", "su", "tmux", "watch"])
#: A remote that a command adds, and what then takes from one: ``git remote add up URL &&
#: git fetch up``.
_ADDS_REMOTE = re.compile(r"\bgit\b[^\n;&|]{0,200}?\bremote\s+(?:add|set-url)\b")
_TAKES_FROM_REMOTE = re.compile(
    r"\bgit\b[^\n;&|]{0,200}?\b(?:fetch|pull|remote\s+update)\b"
    r"|\bremote\s+add\s+(?:-\S+\s+){0,20}-f\b"
)
#: A shell that reads from a socket: ``cat </dev/tcp/host/80``, ``exec 3<>/dev/tcp/host/80``.
_SOCKET_READ = re.compile(r"<>?\s*/dev/(?:tcp|udp)/")
#: What keeps, or runs, in PowerShell what a command got: ``$s = irm URL; $s | Set-Content a.ps1``.
_POWERSHELL_TAKES = re.compile(
    r"\b(?:Set-Content|Add-Content|Out-File|Tee-Object|Invoke-Expression|iex)\b", re.IGNORECASE
)
#: A variable that a download fills, as in ``x=$(curl URL)``, a variable that a part of a line
#: names, and what makes a part run one: ``eval "$x"``, ``bash -c "$x"``, ``echo "$x" | sh``.
_CAPTURED = re.compile(r"\b([A-Za-z_]\w*)=\"?(?:\$\(|`)[^\n)`]{0,500}?\b(?:curl|wget)\b")
_VARIABLE = re.compile(r"\$\{?(\w+)")
_RUNS_A_PART = re.compile(r"\beval\b|\s-c\b|\|[ \t]*(?:sudo[ \t]+)?(?:ba|z|da)?sh\b")
#: Code that starts a program, and the name of one that gets a text from elsewhere, or of such an
#: operation: ``subprocess.run(["git", "clone", url])``, ``os.system("wget …")``.
_STARTS_PROGRAM = re.compile(
    r"\bsubprocess\b|\bos\.(?:system|popen|exec\w*|spawn\w*)\b|\bchild_process\b"
    r"|\bexecSync\b|\bexecFile\w*|\bspawn(?:Sync)?\("
)
_NAMES_DOWNLOAD = re.compile(
    r"\b(?:curl|wget|scp|sftp|rsync|iwr|irm|Invoke-(?:WebRequest|RestMethod))\b"
    r"|\bssh\b(?!-)|[\"']clone[\"']|\bgit\s+clone\b"
)
#: Code that gets a text from another machine.
_NET_CODE = re.compile(
    r"\b(?:urlretrieve|urlopen|urllib\.request|urllib3|httpx|aiohttp|http\.client|ftplib|axios"
    r"|superagent|DownloadFile|DownloadString|WebClient|Net::HTTP)\b|\brequests\."
    r"|\b(?:import|from)\s+requests\b|\bfrom\s+(?:urllib|http)\b|\bfetch\(|\bhttps?\.get\("
    r"|open-uri\b|\brequire\(\s*[\"'](?:node:)?https?[\"']\s*\)\s*\.\s*(?:get|request)\("
    r"|\b(?:get|request)\(\s*[\"'`]https?://"
)
#: What may stand for a script in a command or in a text: ``open("src/a.py", "w")``, ``of=a.sh``.
#: It starts where a word starts: to try every place in a long word takes too long.
_SCRIPT_NAMED = re.compile(
    r"(?<![\w.~+/\\-])[\w.~+/\\-]*\.(?:"
    + "|".join(ext[1:] for ext in _INTERPRETER_BY_EXT)
    + r")\b",
    re.IGNORECASE,
)
#: The files that a patch writes.
_PATCH_WRITES = re.compile(r"^\+\+\+ ([^\t\n]+)", re.MULTILINE)
#: A name stuck to the option that saves it: ``curl -oa.py``, ``wget -qOa.py``.
_STUCK_NAME = re.compile(r"-[a-zA-Z0-9#]*?[oO](.+)", re.DOTALL)
#: What a command gives a program on its input, a here-document say, under a name to copy from.
_STDIN = frozenset({"/dev/stdin", "/proc/self/fd/0"})
#: A file that is read for the names in it, or for what a patch writes, is not larger than this.
_READ_AT_MOST = 200_000


def _applies_patches(command: str) -> bool:
    """Whether a command changes files as a patch says: ``patch``, ``git apply``, ``git am``."""
    for step in steps(command):
        words = _behind_xargs(step.words)
        program = _program(words[0]) if words else ""
        if program in _PATCHES or (program == "git" and {"am", "apply"} & {*words}):
            return True
    return False


def _piped_to(command: str) -> set[str]:
    """The words of each ``cp`` or ``install`` that copies its input, as
    ``install /dev/stdin a.sh`` does."""
    found: set[str] = set()
    for step in steps(command):
        words = _behind_xargs(step.words)
        if words and _program(words[0]) in ("cp", "install") and not _STDIN.isdisjoint(words):
            found |= set(words[1:]) - _STDIN
    return found


def _may_write_unseen(command: str) -> bool:
    """Whether a command may write a file in a way that the reader of shell writes does not see
    (:func:`_shell_write_targets`): by code, a patch, a download, ``dd``, an edit in place or a
    copy of its input."""
    if _WRITES_UNSEEN.search(command) or _applies_patches(command) or _piped_to(command):
        return True
    for step in steps(command) + in_substitutions(command):
        words = _behind_xargs(step.words)
        program = _program(words[0]) if words else ""
        if program in ("curl", "dd", "wget"):
            return True
        if program in ("awk", "gawk", "perl", "ruby", "sed") and _edits_in_place(words):
            return True
    return False


def _writes_files(script: str, text: str) -> bool:
    """Whether a script may write a file, as far as its text tells."""
    if os.path.splitext(script)[1].lower() in _REDIRECTING:
        return bool(_shell_write_targets(text)) or _may_write_unseen(text)
    return _WRITES_UNSEEN.search(text) is not None


def _brings_text(command: str) -> bool:
    """Whether a command may put into a file a text from elsewhere that it does not show: by a
    download that saves or runs what it gets, a patch, ``dd``, a copy of its input or code. A
    write that it shows beside it then tells nothing of what the file holds."""
    # What a here-document holds is no command, unless a program reads it as its own.
    if _applies_patches(command) or _piped_to(command):
        return True
    if _WRITES_UNSEEN.search(without_texts(command)):
        return True
    programs = SHELLS | _INTERPRETERS
    for step in steps(command) + in_substitutions(command):
        words = _behind_xargs(step.words)
        program = _program(words[0]) if words else ""
        if program == "dd" or (program == "curl" and _curl_saves(words)):
            return True
        if program == "wget" and not _WGET_SHOWS.search(shlex.join(words)):
            return True
        if program in ("curl", "wget") and any(_program(s[0]) in programs for s in step.into if s):
            return True  # `curl … | sh`
        if program in programs:
            if any(map(_DOWNLOADS.search, words[1:])):  # `sh -c "$(curl …)"`
                return True
            if program in _INTERPRETERS - SHELLS and _WRITES_UNSEEN.search(step.reads):
                return True  # `python - <<E`
            pairs = itertools.pairwise(words)
            if any(_brings_text(word) for flag, word in pairs if re.fullmatch(r"-[a-z]*c", flag)):
                return True
    return False


def _script_brings(script: str, text: str) -> bool:
    """Whether a script that writes files may put into one a text from elsewhere."""
    if os.path.splitext(script)[1].lower() in _REDIRECTING:
        return _brings_text(text)
    return _FETCHING_CODE.search(text) is not None


def _curl_saves(words: list[str]) -> bool:
    """Whether ``curl`` writes a file: ``-o /dev/null`` writes none."""
    options = _TO_NOWHERE.sub(" ", " ".join(words[1:])).split()
    return any(map(_CURL_SAVES.fullmatch, options))


def _keeps_a_fetch(words: list[str]) -> bool:
    """Whether a program that fetches saves what it gets though no redirect says so."""
    program = _program(words[0]).lower()
    if program in _KEEPERS:
        return True
    if program == "wget":
        return not _WGET_SHOWS.search(shlex.join(words))
    if program == "curl":
        return _curl_saves(words)
    if program in ("http", "https", "xh"):
        return not {"-d", "--download"}.isdisjoint(words)
    return any(word.lower().startswith("-outf") for word in words)  # ``iwr … -OutFile``


def _keeps_output(command: str) -> bool:
    """Whether a redirect or ``tee`` of a command keeps what it is given. A variable that a
    substitution fills keeps nothing on disk by itself."""
    for step in steps(command):
        stages = [_behind_xargs(step.words), *(_behind_xargs(list(s)) for s in step.into)]
        teed = [path for stage in stages if stage for path in _tees(stage)]
        if any(path not in _NOWHERE for path in [*step.writes, *teed]):
            return True
    return any(
        path not in _NOWHERE and not path.startswith("$")
        for step in in_substitutions(command)
        for path in step.writes
    )


def _may_keep_from_a_pipe(words: list[str]) -> bool:
    """Whether a stage of a pipe may keep, or run, what it is given. A program that runs code does
    where it reads its program from the pipe, runs a script, or its code writes or runs a text, but
    ``python -m json.tool`` only looks."""
    program = _program(words[0])
    if program in ("awk", "gawk"):
        return any(re.search(r"\bprintf?\b[^}]{0,200}>", word) for word in words[1:])
    if program == "openssl":
        return "-out" in words
    if program not in (_INTERPRETERS - SHELLS) | {"perl"}:
        return program in _TAKERS
    given = _unglued(program, words[1:])
    code = [
        after for flag, after in itertools.pairwise(given) if re.fullmatch(r"-[a-zA-Z]*[ce]", flag)
    ]
    if code:
        return any(_WRITES_UNSEEN.search(text) or _RUNS_TEXT.search(text) for text in code)
    if "-m" in given:
        return any(not word.startswith("-") for word in given[given.index("-m") + 2 :])
    return True


def _runs_what_it_got(command: str) -> bool:
    """Whether a line puts into a variable what it downloads and then runs it:
    ``x=$(curl URL); eval "$x"``, ``bash -c "$x"``, ``echo "$x" | sh``."""
    captured = set(_CAPTURED.findall(command))
    return bool(captured) and any(
        _RUNS_A_PART.search(part) and not captured.isdisjoint(_VARIABLE.findall(part))
        for part in re.split(r"[\n;&]", command)
    )


def _starts_a_download(code: str) -> bool:
    """Whether code starts a program that gets a text from elsewhere: ``subprocess.run(["curl",
    url])``, ``os.system("git clone …")``."""
    return bool(_STARTS_PROGRAM.search(code) and _NAMES_DOWNLOAD.search(code))


def _fronts_a_fetch(front: str, words: list[str], at: int) -> bool:
    """Whether ``words[at]`` is a program that fetches, run by one that this reader does not know:
    ``flock l curl -o a.py "$URL"``, ``sshpass -p x scp host:a.py .``."""
    program, given = _program(words[at]), words[at + 1 :]
    if program in ("curl", "git", "wget"):
        # An address after the name, or a variable that may hold one, keeps ``which wget`` out.
        return any(_ADDRESS.search(word) or word.startswith("$") for word in given)
    if program in ("rsync", "scp"):
        return any(map(_REMOTE_PATH.match, given))
    return program in ("sftp", "ssh") and front in _WRAPS


@lru_cache(maxsize=32)
def _fetches(command: str) -> bool:
    """Whether a command may keep, or run, what it gets from another machine, as far as the names
    of programs, options and calls tell. A name in a text counts as well, which only keeps the
    harness from a run."""
    kept = _keeps_output(command)
    if (
        _SAVES_BY_NAME.search(command)
        or _SOCKET_READ.search(command)
        or (_DOWNLOADS.search(command) and (kept or _POWERSHELL_TAKES.search(command)))
        or (_ADDS_REMOTE.search(command) and _TAKES_FROM_REMOTE.search(command))
        or _runs_what_it_got(command)
    ):
        return True
    steps_of = steps(command)
    for at, step in enumerate(steps_of + in_substitutions(command)):
        words = _behind_xargs(step.words)
        if not words:
            continue
        inside = at >= len(steps_of)  # in a substitution
        if words[0].startswith(("$(", "`", "<(")) and _DOWNLOADS.search(words[0]):
            return True  # ``sh -c "$(curl …)"``: what it gets is run
        program = _program(words[0])
        if program not in _FETCHERS | SHELLS | _INTERPRETERS | {"eval", "git"}:
            # It may be one that this reader does not know, in front of the fetch: ``cmd /c
            # curl -o a.py URL``.
            words = next(
                (words[i:] for i in range(1, len(words)) if _fronts_a_fetch(program, words, i)),
                words,
            )
            program = _program(words[0])
        taken = any(
            stage and _may_keep_from_a_pipe(stage)
            for stage in (_behind_xargs(list(s)) for s in step.into)
        )
        if program in _FETCHERS and (
            _keeps_a_fetch(words)
            or any(
                path not in _NOWHERE and not (inside and path.startswith("$"))
                for path in step.writes
            )
            or taken
            or (inside and kept)  # ``x=$(ssh h cat a.py); echo "$x" > a.py``
        ):
            return True
        if program == "git" and (
            "clone" in words
            or ("submodule" in words and {"add", "update"} & {*words})
            or ({"fetch", "pull"} & {*words} and any(map(_ADDRESS.search, words)))
        ):
            return True
        if program in ("gh", "hg", "svn") and {"checkout", "clone", "co", "download"} & {*words}:
            return True
        pairs = itertools.pairwise(words)
        if any(_fetches(word) for flag, word in pairs if re.fullmatch(r"-[a-z]*c", flag)):
            return True
        if program in _QUOTING and any(_fetches(word) for word in words[1:] if " " in word):
            return True
        if program in SHELLS | _INTERPRETERS | {"eval"}:
            if any(map(_DOWNLOADS.search, words[1:])):  # ``sh -c "$(curl …)"``
                return True
            code = " ".join([step.reads, *words[1:]])
            if _starts_a_download(code) or (
                _NET_CODE.search(code)
                and (kept or taken or _WRITES_UNSEEN.search(code) or _RUNS_TEXT.search(code))
            ):
                return True
    return False


def _on_network(path: str) -> bool:
    """``//host/dl/a.py``, as a name in an address reads: to look at such a path reaches another
    machine, and on Windows that sends it the user's credentials."""
    return path.replace("\\", "/").startswith("//")


def _saved_to(words: list[str]) -> list[str]:
    """Where ``wget -P sub`` and ``curl --output-dir sub`` save what they get."""
    wget = _program(words[0]) == "wget"
    flags = ("-P", "--directory-prefix") if wget else ("--output-dir",)
    found = [after for flag, after in itertools.pairwise(words) if flag in flags]
    found += [value for flag, _, value in map(lambda w: w.partition("="), words) if flag in flags]
    return found + [word[2:] for word in words if wget and word.startswith("-P") and word[2:]]


def _run_files(words: list[str]) -> list[str]:
    """The files that one command runs, as it names them: ``python gen.py``, ``bash gen``,
    ``python -m tools.gen``."""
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


def _given_behind_stdin(command: str, base: str) -> bool:
    """Whether a program from stdin is given ``base`` as an argument: ``python - a.py`` runs no
    a.py, whatever it does with it."""
    for step in steps(command):
        words = _behind_xargs(step.words)
        if not words or _program(words[0]) not in _INTERPRETERS - SHELLS or "-" not in words:
            continue
        if any(_basename_any(word) == base for word in words[words.index("-") + 1 :]):
            return True
    return False


def _unseen_after_its_run(
    command: str, base: str, writes: Callable[[str], bool] = _may_write_unseen
) -> bool:
    """Whether a step behind the last run of ``base`` may write it unseen, as ``writes`` tells of
    each: by code, a patch, a download or a script that it runs."""
    ran = after = False
    for step in steps(command):
        if _run_by(step.words, {base})[0]:
            ran, after = True, False
        elif ran:
            after = after or writes(" ".join([shlex.join(step.words), step.reads]))
    return after


def _named_folders(words: list[str]) -> list[str]:
    """Where ``git -C sub apply``, ``git apply --directory=sub`` and ``patch -d sub`` write."""
    flags = ("-d" if _program(words[0]) == "patch" else "-C", "--directory")
    found = [after for flag, after in itertools.pairwise(words) if flag in flags]
    return found + [word.partition("=")[2] for word in words if word.startswith("--directory=")]


def _read_small(path: str) -> str:
    """The text of a file that is not large, or nothing."""
    try:
        info = os.stat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _READ_AT_MOST:
            return ""  # a pipe or a device: to read one can hang
        with open(path, encoding="utf-8", errors="replace") as file:
            return file.read()
    except (OSError, ValueError):  # it is gone, or no file can have the name
        return ""


def _starts_for(command: str, path: str, *, quoted: bool = True) -> str | None:
    """:func:`_starts_in` for one file that a command writes: what it writes before its first
    ``cd`` starts where the command does."""
    start = _starts_in(command, quoted=quoted)
    if start is not None:
        return start
    return None if path in _named_behind_a_move(command) else ""


@lru_cache(maxsize=16)
def _named_behind_a_move(command: str) -> frozenset[str]:
    """What the steps of a command name from its first change of the folder on."""
    moved, named = False, set[str]()
    for step in steps(command):
        moved = moved or _program(step.words[0]) in ("cd", "popd", "pushd")
        if moved:
            # :func:`_folder_last` spells ``cp -t y a`` as ``cp a y/``, so take that spelling too.
            named.update(step.words, _folder_last(step.words), step.writes, *step.into)
    return frozenset(named)


#: A ``sed`` script that only substitutes, deletes and puts in text of its own: no command of it
#: reads or writes another file (``r``, ``R``, ``w``, ``W``, the flags ``w`` and ``e``) or runs a
#: program (``e``). The text of ``a``, ``i`` and ``c`` goes to the end of its line.
_SED_AT = r"(?:\d+|\$|/(?:\\.|[^/\\\n])*/I?)"
_SED_COMMANDS = (
    r"s([^\\\s\w])(?:\\.|(?!\1)[^\\\n])*\1(?:\\.|(?!\1)[^\\\n])*\1[gpiImM0-9]*|d"
    r"|[aic](?:\\.|[^\\\n])*(?=\n|\Z)"
)


def _sed_script(commands: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?:\s*(?:{_SED_AT}(?:\s*,\s*{_SED_AT})?\s*(?:!\s*)?)?"
        rf"(?:{commands})"
        r"[ \t\r]*(?:;|\n|\Z))+\s*",
        re.DOTALL,
    )


_SED_EDITS = _sed_script(_SED_COMMANDS)
#: And one that may print as well: it still reads and writes no other file.
_SED_SHOWS = _sed_script(_SED_COMMANDS + "|[p=]")
#: What ``sed -i`` may put behind the name of a file for the copy that it keeps: no other script.
_BACKUP = r"(?:~|\.(?:bak|backup|bk|old|orig|save|tmp))?"
_SED_LONG = re.compile(
    rf"--(?:in-place(?:={_BACKUP})?|regexp-extended|quiet|silent|posix|null-data|separate|unbuffered)"
)


def _sed_files(words: list[str], plain: re.Pattern[str] = _SED_EDITS) -> list[str] | None:
    """The files that ``sed`` is given with ``words`` behind it, or None unless its scripts are all
    plain (:data:`_SED_EDITS`, or ``plain``)."""
    scripts: list[str] = []
    positional: list[str] = []
    rest = iter(words)
    for word in rest:
        if word.startswith("--") and len(word) > 2:
            if option := re.fullmatch(r"--expression(?:=(.*))?", word, re.DOTALL):
                scripts.append(next(rest, "") if option[1] is None else option[1])
            elif not _SED_LONG.fullmatch(word):
                return None
        elif word.startswith("-") and word not in ("-", "--"):
            option = re.fullmatch(rf"-[Ernsuz]*(?:i{_BACKUP}|e(.*))?", word, re.DOTALL)
            if option is None:
                return None
            if option[1] is not None:
                scripts.append(option[1] or next(rest, ""))
        elif word != "--":
            positional.append(word)
    if not scripts:
        scripts, positional = positional[:1], positional[1:]
    if not scripts or not all(map(plain.fullmatch, scripts)):
        return None
    return positional


#: A line that can give no file a text but by ``sed``: no other program of it changes what a file
#: holds, each word is as the shell takes it (plain, or quoted with nothing to fill in), and no
#: output goes to a file but ``/dev/null``. So no substitution and no backslash outside quotes.
#: A comment reaches the end of its line: cut short, what is left of it would be read as words.
_WORD = r"""(?:[\w./,+-]|'[^']*'|"[^"$`\\]*")+"""
_SILENCED = r"(?:2>&1|[12]?>[ \t]*/dev/null(?![\w./,+-]))"
#: ``set`` only with options that change no reading of a later line: ``set -o history`` turns on
#: history expansion, which can put a command into a quoted word.
_SET = r"set(?:[ \t]+(?:-[euxo]+|errexit|nounset|pipefail|xtrace))*(?![\w./,+'\"-])"
_PRINTER = (
    rf"(?:{_SET}|(?::|cat|cd|chmod|cmp|diff|echo|exit|false|grep|head|ls|mkdir|pwd|sed|sleep|tail"
    rf"|touch|true|wc)(?:[ \t]+(?:{_WORD}|{_SILENCED}))*)(?:[ \t]+#[^\n]*(?![^\n]))?"
)
_PRINTS_OR_EDITS = re.compile(
    rf"[ \t\n]*(?:#[^\n]*\n[ \t\n]*)*(?:\([ \t\n]*)?{_PRINTER}"
    rf"(?:(?:[ \t]*\))?[ \t]*(?:&&|\|\||\||;|\n)(?:[ \t\n]*\()?[ \t\n]*{_PRINTER})*"
    r"(?:[ \t]*\))?[ \t\n;]*"
)


def _writes_by_sed_alone(command: str) -> bool:
    """Whether a line can give no file a text but one that ``sed`` is given by name
    (:data:`_PRINTS_OR_EDITS`), and no ``sed`` of it reads or writes another one."""
    return bool(_PRINTS_OR_EDITS.fullmatch(command)) and all(
        _program(stage[0]) != "sed" or _sed_files(stage[1:], _SED_SHOWS) is not None
        for step in steps(command)
        for stage in [step.words, *map(list, step.into)]
    )


#: What may leave something running, which writes after the files are read: ``&``, ``<(``, ``>(``
#: and ``coproc``. One in quotes counts as well, which only adds doubt.
_WRITES_LATER = re.compile(r"(?<![&<>|])&(?![&>])|[<>]\(|\bcoproc\b")
#: A text in quotes, as the shell takes it.
_QUOTED = re.compile(r"""'[^']*'|"(?:\\.|[^"\\])*\"""")


def _without_addresses(command: str) -> str:
    """``command`` without its quoted addresses: an ``&`` in one is part of it. A quoted text
    with a space in it is no address: it may run one, and an apostrophe in a comment may open it."""
    return _QUOTED.sub(
        lambda found: "''" if "://" in found[0] and len(found[0].split()) == 1 else found[0],
        command,
    )


#: What stands behind any ``w``, which may be the command or the flag of a ``sed`` script: GNU
#: ``sed`` takes the rest of the line for the name. Another ``w`` names no file of the turn, as
#: a rule.
_SED_W = re.compile(r"(?=[wW][ \t]*([^\n]{1,400}))")


def _sed_w_targets(command: str) -> set[str]:
    """The files that a ``sed`` of the command that is not plain may write with ``w``."""
    names = [
        name.strip()
        for step in [*steps(command), *in_substitutions(command)]
        for stage in [step.words, *map(list, step.into)]
        if _program((run := _behind_xargs(stage) or stage)[0]) == "sed"
        if _sed_files(run[1:], _SED_SHOWS) is None
        for word in run[1:]
        for name in _SED_W.findall(word)
    ]
    return {target for name in names for target in (name, re.split(r"[ \t;}]", name)[0])}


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
    texts = _HANDS_ON_TEXT | _CHANGES_TEXT

    def adds(path: str) -> bool:  # an append to this file, not to any file of the line
        # ``tee`` takes its option before or behind the file.
        at = rf"(?:>>|\btee\b(?=[^|;&\n]*\s(?:-\w*a|--a)))[^|;&\n]*{re.escape(path)}"
        return bool(re.search(at, command))

    any_append = re.search(r">>|\btee\b[^|;&]*\s(?:-\w*a|--a)", command)

    def changes(words: list[str]) -> bool:
        return _program(words[0]) in _CHANGES_TEXT and not _only_prints(words)

    writers: dict[str, list[int]] = {}  # the commands of the line that write a file
    for at, step in enumerate(line):
        stages = [step.words, *map(list, step.into)]
        wrote = {*step.writes, _destination(step.words), *itertools.chain(*map(_tees, stages))}
        if _program(step.words[0]) == "touch":
            wrote |= set(step.words[1:])
        for path in wrote - {""}:  # ``_destination`` says "" where there is none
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
            given = [word for word in words[1:] if word and word[:1] != "-" and word != path]
            copies = program in texts | {"cp", "install", "mv"}
            sources = {made(word, at) for word in given} if copies else set()
            prints = program in ("echo", "printf")
            text = "\n".join(given) if prints else step.reads
            if prints or (text and program in texts):
                literal = not prints and not _FILLS_IN_TEXTS.search(command)
                hidden = not literal and _FILLED.search(command) and _FILLED_LINE.search(text)
                appends = adds(path) if upto == len(line) else any_append
                found.add(None if hidden or (foreign(path) and appends) else True)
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


#: The options of ``cp`` that copy a folder with all that is in it. ``mv`` moves one without any.
_DEEP = re.compile(r"-[a-zA-Z]*[aRr][a-zA-Z]*|--archive|--recursive")


def _copied_into(command: str) -> Iterator[tuple[str, list[str], bool, bool]]:
    """The last word of each ``cp``, ``mv`` or ``install`` of a line, also of one in a substitution.
    It may be a folder: yield it with what is put there, whether a folder goes with all that is in
    it, and whether the folders of the source are made anew there (``cp --parents``)."""
    for step in [*steps(command), *in_substitutions(command)]:
        words = _folder_last(step.words)
        given = [word for word in words[1:] if word and word[:1] != "-"]
        if _program(words[0]) in ("cp", "install", "mv") and len(given) > 1:
            deep = _program(words[0]) == "mv" or any(map(_DEEP.fullmatch, words[1:]))
            yield given[-1], given[:-1], deep, "--parents" in words


def _lands(folder: str | None, name: str, path: str) -> bool:
    """Whether what was put into ``folder`` (None: it is not plain which) under ``name``, the name
    or pattern of a file, may be the file ``path``. "" stands for any file anywhere in it."""
    if not name:
        return folder is None or path.startswith(folder + os.sep)
    base = os.path.basename(path)  # ``[id].py`` is a name as well as a pattern
    here = folder is None or os.path.dirname(path) == folder
    return here and (base == name or fnmatch.fnmatchcase(base, name))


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


#: ``cd`` into a folder and give one file a text that is all in quotes: a parenthesis in it is no
#: subshell, and nothing else of the line writes anything.
_GIVES_ONE_TEXT = re.compile(
    r"""[ \t\n]*cd[ \t]+[\w./-]+[ \t]*&&[ \t]*(?:echo|printf(?![ \t]+["']-))"""
    r"""(?:[ \t]+(?:'[^']*'|"[^"$`\\]*"))+"""
    r"""[ \t]*>[ \t]*[\w./-]+[ \t\n]*"""
)


@lru_cache(maxsize=16)
def _starts_in(command: str, *, quoted: bool = True) -> str | None:
    """The folder that the relative paths of a command start in, from the one that every command
    starts in: ``src`` for ``cd src && cp a.py b.py``. None where that is not plain to see.
    Without ``quoted`` a parenthesis in quotes hides it as a subshell does
    (:data:`_GIVES_ONE_TEXT`)."""
    found = steps(command)
    moves = [step for step in found if _program(step.words[0]) in ("cd", "popd", "pushd")]
    if not moves:
        return ""
    first, given = moves[0], moves[0].words[1:]
    plain = (
        moves == found[:1] and first.proven and not first.into and _program(first.words[0]) == "cd"
    )
    subshell = "(" in without_texts(command)
    subshell = subshell and not (quoted and _GIVES_ONE_TEXT.fullmatch(command))
    if not plain or len(given) != 1 or given[0].startswith("-") or subshell:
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


@lru_cache(maxsize=32)
def _named_in(text: str) -> tuple[Counter[str], tuple[str, ...]]:
    """How often each file name stands in a text, and apart, each time, the patterns there."""

    def each(match: re.Match[str]) -> str:
        return " ".join(match[1] + part + match[3] for part in match[2].split(","))

    names = _NAMES.findall(_ALTERNATIVES.sub(each, _IN_BRACES.sub(r"$\1", text)))
    patterns = tuple(name for name in names if not set("*?[").isdisjoint(name))
    return Counter(name for name in names if set("*?[").isdisjoint(name)), patterns


def _mentions(text: str, base: str) -> int:
    """How often a text names ``base``, in any folder, also as ``*.py`` or ``{a,b}.py``."""
    plain, patterns = _named_in(text)
    return plain[base] + sum(bool(_matching(pattern, {base})) for pattern in patterns)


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
#: So many scripts in doubt are asked about at once.
_ASKED_AT_ONCE = 20


#: What a reply may hold that is not said to the reader: a span of reasoning, a comment.
_UNSAID_RE = re.compile(r"(?s)<think>.*?(?:</think>|\Z)|<!--.*?(?:-->|\Z)")
_FENCE_RE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")


#: What makes a command start in a folder that no ``cd`` of it names, or leaves one again.
_HIDES_A_FOLDER = re.compile(r"\(|(?<!\S)(?:-C|--chdir|--directory)(?![\w-])")


def _digest(path: str, *, lf: bool = False) -> str | None:
    """What stands for the text of a file, or None if it cannot be read. With ``lf``, of a file that
    is not large, for its text with ``\\n`` line endings."""
    try:
        info = os.stat(path)
        if not stat.S_ISREG(info.st_mode):
            return None  # a pipe or a device: to read one can hang
        with open(path, "rb") as file:
            if lf and info.st_size <= _READ_AT_MOST:
                return hashlib.sha256(file.read().replace(b"\r\n", b"\n")).hexdigest()
            return hashlib.file_digest(file, "sha256").hexdigest()
    except (OSError, ValueError):  # it is gone, or no file can have the name
        return None


def _refused(result: ToolResultBlock) -> bool:
    """Whether a call was refused and ran nothing: an error without an exit code. A command stopped
    at its timeout has none either, but it ran, and one that broke off while it was started, whose
    result holds only the command, may have."""
    data = result.data or {}
    broke_off = data.get("timed_out") or set(data) == {"command"}
    return result.is_error and data.get("exit_code") is None and not broke_off


#: Programs that change no file but one that the command names.
_LEAVES_FILES = frozenset(
    {
        *(":", "[", "cat", "cd", "chmod", "cmp", "diff", "echo", "exit", "export", "false", "grep"),
        *("head", "ls", "mkdir", "printf", "pwd", "sed", "set", "sleep", "tail", "tee", "test"),
        *("touch", "true", "wc"),
    }
)


#: A value with a substitution in it: what it is assigned to is read as a write of ``$name``. It
#: starts a word and is read only so far, so that a long line is read in a moment.
_FILLED_BY_ONE = re.compile(r'(?<!\w)(\w+)=(?:"[^"]{0,400}?|[^\s;&|"]{0,400}?)(?:\$\(|`)')


def _inner_redirects(command: str) -> bool:
    """Whether a substitution of a command may write a file by a redirect."""
    inner = in_substitutions(command)
    assigned = {f"${name}" for name in _FILLED_BY_ONE.findall(command)}
    named = set(re.findall(r">[>|&]?[ \t]*[\"']?(\$\w+)", command))  # a file after all
    filled = assigned - named  # what is assigned is read as a write of ``$name``, and is no file
    written = any(set(step.writes) - filled - {"/dev/null"} for step in inner)
    return written or bool(inner and _HIDDEN_WRITE.search(without_texts(command)))


def _gives_all_of(command: str, path: str) -> bool:
    """Whether the text that a file holds stands in the command: in a here-document, say."""
    try:
        with open(path, "rb") as file:
            return file.read().strip() in command.encode(errors="replace")
    except OSError:
        return False


def _changes_first(command: str, path: str) -> bool:
    """Whether the first step of a command that writes a file changes it in place, with ``sed -i``,
    so that a part of what it held before is still in it."""
    for step in steps(command):
        tees = itertools.chain(*map(_tees, [step.words, *step.into]))
        if path in [*step.writes, *tees, _destination(step.words)]:
            return _program(step.words[0]) == "sed"  # one without ``-i`` has no destination
    return False


#: Redirects that write a file and that :func:`steps` does not give as a write: ``<> f``, ``>& f``.
_HIDDEN_WRITE = re.compile(r"<>|>&(?![ \t]*(?:\d+-?|-)(?![^\s;&|<>()]))")


def _runs_itself(words: list[str], own: str) -> bool:
    """Whether one command runs the file ``own`` as the script, and no code of its own:
    ``python a.py -v``, ``bash a.sh``, ``./a.sh``."""
    script = words[:2] if _program(words[0]) in _INTERPRETERS | SHELLS else words[:1]
    return own in map(posixpath.normpath, script)


def _writes_nothing_else(command: str, path: str, *, runs_it: bool = False) -> bool:
    """Whether no part of a command that writes ``path`` can have put another text there: a program
    that writes what it likes, ``sh put.sh``, or a name that only the shell can tell. With
    ``runs_it``, a step that only runs the file itself counts for none (:func:`_runs_itself`),
    where the line changes the folder at most once, first."""
    base, own = _basename_any(path), posixpath.normpath(path)
    runs_it = runs_it and _starts_in(command) is not None  # a ``cd`` may change the folder
    for step in steps(command):
        others = {word for word in [*step.writes, *_tees(step.words)] if word != path}
        if any("$" in word or "`" in word or _basename_any(word) == base for word in others):
            return False
        if runs_it and not (step.writes or step.into) and _runs_itself(step.words, own):
            continue
        stages = [step.words, *map(list, step.into)]
        if not all(_program(stage[0]) in _LEAVES_FILES for stage in stages):
            return False
    return not in_substitutions(command)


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
        self._launched: dict[str, dict[str, str | None]] = {}  # and before a background command
        self._late = False  # while a background command is judged, which ended some time ago
        #: The texts that this turn wrote itself (:func:`_digest`). Of scripts that share a name the
        #: harness runs only what still holds one of them (:meth:`_in_doubt`).
        self._own: set[str | None] = {None}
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
        #: Folders that ``cp``, ``mv`` or ``install`` put a file from elsewhere into, each with
        #: the name or pattern of that file, or "" (:meth:`_filled_by`, :func:`_lands`).
        self._filled: set[tuple[str, str]] = set()
        #: Relative paths that a command wrote in a folder that nobody can tell. Which file such a
        #: path means, the harness cannot know, so it starts none by it.
        self._lost: set[str] = set()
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
        #: What the scripts that a running call may write held before it, by the call's id
        #: (:meth:`before`), and which of them a script that it runs may write.
        self._before: dict[str, tuple[dict[str, str | None], set[str], float]] = {}
        #: The scripts that a command wrote without showing it (:meth:`_arm_unshown`). Only a text
        #: that the turn wrote itself makes one of them a text of the turn again.
        self._unshown: set[str] = set()
        #: Whether a command of the turn may have kept, or run, what it got from another machine
        #: (:meth:`_fetches_from_afar`). The harness runs nothing then.
        self._from_afar = False
        #: Whether a command of the turn added a git remote: a later fetch from it brings a text.
        self._added_remote = False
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
            if not self._of_afar(path):
                seen.setdefault(path, None)
        return list(seen)

    def _of_afar(self, path: str) -> bool:
        """Whether ``path`` may hold what a command got from another machine and did not show: no
        part of the turn's work (ADR-0505)."""
        return self._from_afar and path in self._unshown

    def before(self, call: ToolCall) -> None:
        """Read what the scripts that a command may write unseen hold before it runs. A text that is
        new in one of them after it is a write that :meth:`observe` cannot read in the command: by
        code, a patch, ``dd``, a download, or a script that it runs (ADR-0505)."""
        command = call.arguments.get("command") if call.name in _RUN_TOOLS else None
        if not self.enabled or not isinstance(command, str):
            return
        # No file can have a name with a NUL, and wrappers thousands deep end in a
        # RecursionError: then nothing is watched.
        with contextlib.suppress(ValueError, RecursionError):
            places, untold = self._may_write(command)
            held = {place: _digest(place) for place in sorted(places)}  # one order of asks
            self._before[call.id] = (held, untold, time.time())

    def _may_write(self, command: str) -> tuple[set[str], set[str]]:
        """The scripts that a command may write unseen, by their whole paths: those that it names,
        those that a patch which it applies writes, and those that a script which it runs and which
        writes names, in the folders that the line starts in or goes to. And of them those whose
        text no write that it shows tells: such a script names them, or the line may bring a text
        from elsewhere (:func:`_brings_text`)."""
        order: dict[str, None] = {"": None}
        at = ""
        for step in steps(command):
            program = _program(step.words[0])
            if program in ("cd", "pushd") and len(step.words) == 2:
                at = os.path.join(at, step.words[1])
                order[at] = None
            elif program in ("git", "patch"):
                order |= dict.fromkeys(os.path.join(at, f) for f in _named_folders(step.words))
            elif program in ("curl", "wget"):
                order |= dict.fromkeys(os.path.join(at, f) for f in _saved_to(step.words))
        # A line of many a ``cd`` costs a lot.
        folders = dict.fromkeys(["", *(f for f in list(order)[-31:] if not _on_network(f))])
        named: set[str] = set()
        run = {_basename_any(f) for step in steps(command) for f in _run_files(step.words)}
        targets = _shell_write_targets(command)
        written = set(map(_basename_any, targets))
        brings = _brings_text(command)
        scripts = self._run_scripts(command)
        # A script that the line writes and runs has no text yet to read: the line holds it.
        scripts |= {
            self._place(target): step.reads
            for step in steps(command)
            for target in step.writes
            if step.reads and _basename_any(target) in run
        }
        writers = [script for script, text in scripts.items() if _writes_files(script, text)]
        bringers = {script for script in writers if _script_brings(script, scripts[script])}
        # A script that writes may write a name that the line gives it: ``python gen.py out.py``.
        if brings or writers or run & written or _may_write_unseen(command):
            named |= set(_SCRIPT_NAMED.findall(command))
            given = {word for step in steps(command) for word in step.words[1:]}
            named |= {match[1] for word in given if (match := _STUCK_NAME.fullmatch(word))}
            if _applies_patches(command):
                paths = {
                    self._place(os.path.join(f, word))
                    for f in folders
                    for word in given
                    if not _on_network(word)
                }
                patches = "\n".join([command, *map(_read_small, paths)])
                for header in _PATCH_WRITES.findall(patches):
                    named |= {header, header.partition("/")[2]}
        scripted: set[str] = set()
        for script in writers:
            folders[os.path.dirname(script)] = None
            # What it writes beside itself, not itself: a usage line names it.
            beside = set(_SCRIPT_NAMED.findall(scripts[script])) - {_basename_any(script)}
            named |= beside
            scripted |= set(map(_basename_any, beside))
        named |= {_basename_any(name) for name in named}  # ``wget https://host/get.py``
        named |= set(targets)  # a command that fails may have written these, whatever it says
        places = {
            self._place(os.path.join(f, name))
            for f in folders
            for name in named
            if _is_runnable_target(name) and not _on_network(name)
        }
        # A script that brings a text is read as bringing it to the others, not to itself: a line
        # that edits it and runs it leaves the edit the turn's.
        untold = {
            place
            for place in places
            if brings or bringers - {place} or os.path.basename(place) in scripted
        }
        return places, untold

    def _run_scripts(self, command: str) -> dict[str, str]:
        """The text of each script that a command runs, the turn's or not, by its whole path, of
        each that a shell script among them runs, and of each script of the turn that a Python
        script among them imports."""
        ran: dict[str, str] = {}  # the folder where each runs, by place
        named: set[str] = set()  # by name, for the turn's: behind a ``cd "$d"``
        at = ""
        for step in steps(command) + in_substitutions(command):
            if _program(step.words[0]) in ("cd", "pushd") and len(step.words) == 2:
                at = os.path.join(at, step.words[1])
                continue
            for path in _run_files(step.words):
                if not _on_network(joined := os.path.join(at, path)):
                    ran[self._place(joined)] = at
                    named.add(_basename_any(path))
        for place in self._places:
            if not place.startswith("?/") and _basename_any(place) in named:
                ran.setdefault(place, "")
        texts: dict[str, str] = {}
        waiting = list(ran.items())
        while waiting:
            place, folder = waiting.pop()
            if place in texts:
                continue
            texts[place] = _read_small(place)
            extension = os.path.splitext(place)[1].lower()
            if extension in _SHELL_SCRIPTS:
                for step in steps(texts[place]):
                    for path in _run_files(step.words):
                        if not _on_network(joined := os.path.join(folder, path)):
                            waiting.append((self._place(joined), folder))
            elif extension == ".py":
                inner = self._imported(place, folder, texts[place])
                waiting += [(path, folder) for path in inner]
        return {place: text for place, text in texts.items() if text}

    def _imported(self, script: str, folder: str, text: str) -> list[str]:
        """The scripts of the turn that a Python script imports, from beside it or from where it
        runs: a run of it runs them too."""
        found = []
        for module in _IMPORTED_MODULES.findall(text):
            if parts := [part for part in module.split(".") if part]:
                relative = os.path.join(*parts) + ".py"
                for beside in (os.path.dirname(script), folder):
                    if (place := self._place(os.path.join(beside, relative))) in self._places:
                        found.append(place)
        return found

    def _see_patched(
        self, command: str, held: dict[str, str | None], untold: set[str], began: float
    ) -> None:
        """Watch too what a patch that came with its command wrote: before it ran, there was no
        patch to read (``curl -o a.patch URL && git apply a.patch``)."""
        with contextlib.suppress(ValueError, RecursionError):
            places, more = self._may_write(command)
            untold |= more
            for place in places - held.keys():
                with contextlib.suppress(OSError):
                    if os.stat(place).st_mtime > began - 2:  # a coarse clock may be behind
                        held[place] = None

    def _fetches_from_afar(self, command: str) -> bool:
        """Whether a command, or a script that it runs, may keep what it gets from another machine
        (:func:`_fetches`). Where nobody can tell, it may."""
        try:
            kept = _keeps_output(command)
            later = self._added_remote and _TAKES_FROM_REMOTE.search(command) is not None
            self._added_remote = self._added_remote or _ADDS_REMOTE.search(command) is not None
            return (
                later
                or _fetches(command)
                or any(
                    _fetches(text)
                    if os.path.splitext(script)[1].lower() in _REDIRECTING
                    else _SAVES_BY_NAME.search(text) is not None
                    or _starts_a_download(text)
                    or bool(_NET_CODE.search(text))
                    and (kept or _WRITES_UNSEEN.search(text) is not None)
                    for script, text in self._run_scripts(command).items()
                )
            )
        except (ValueError, RecursionError):
            return True

    def _may_overwrite(self, base: str, command: str) -> bool:
        """Whether a step may write ``base`` unseen: by itself, or by a script that it runs."""
        return _may_write_unseen(command) or any(
            _basename_any(script) != base
            and base in map(_basename_any, _SCRIPT_NAMED.findall(text))
            and _writes_files(script, text)
            for script, text in self._run_scripts(command).items()
        )

    def _unshown_of(
        self, command: str, written: list[str], held: Collection[str], untold: set[str]
    ) -> list[str]:
        """The scripts of ``held`` (:meth:`before`) that a command does not show that it writes. A
        write that it shows does not tell what stands in a script of ``untold``
        (:meth:`_may_write`)."""
        if not held:
            return []
        shown = set(written)
        for step in steps(command):
            if _program(step.words[0]) == "sed" and _edits_in_place(step.words):
                shown |= set(_sed_files(step.words[1:]) or [])
        shown -= _piped_to(command)  # what it copies from its input is read as from elsewhere
        places = {self._same(self._at(_starts_for(command, path), path)) for path in shown}
        places |= {
            os.path.join(folder, name)
            for folder, name, _ in self._filled_by(command)
            if folder is not None and name
        }
        # Where the folder of a write cannot be told, every file of its path counts as shown.
        loose = tuple(os.sep + os.path.normpath(p[2:]) for p in places if p.startswith("?/"))
        return [
            place
            for place in held
            if place in untold or (place not in places and not place.endswith(loose))
        ]

    def _carry_unshown(self, command: str) -> None:
        """A text that was put into a file unseen stays one where a command takes it from there:
        ``cp got.py tool.py``, ``cat got.py > tool.py``."""
        if not self._unshown:
            return
        with contextlib.suppress(ValueError):  # a name that no file can have
            for path, (sources, _) in _made_from(command).items():
                if any(self._at(_starts_for(command, s), s) in self._unshown for s in sources):
                    self._unshown.add(self._at(_starts_for(command, path), path))

    def _new_text(self, place: str, before: str | None) -> bool:
        """Whether a script holds a text that it did not hold before, and none of the turn's. Other
        line endings make none: on Windows code that copies a script writes its own."""
        now = _digest(place)
        return now not in (before, None) and self._own.isdisjoint((now, _digest(place, lf=True)))

    def _arm_unshown(
        self, command: str, written: list[str], held: dict[str, str | None], untold: set[str]
    ) -> set[str]:
        """Take for written each watched script (:meth:`before`) that holds a new text, if the
        command did not show that write. Nobody can tell whose text it is (ADR-0470): the model is
        asked about it, and the harness does not run it. Return their paths."""
        armed: set[str] = set()
        for place in self._unshown_of(command, written, held, untold):
            if not self._new_text(place, held[place]):
                continue
            base = os.path.basename(place)
            self._texts[place] = None
            self._unshown.add(place)
            self._places.add(place)
            self._open[place] = None
            self.wrote_runnable = True
            self._targets.add(base)
            self._abs_targets.append(place)
            # Where the name stands for this script alone, what ran of it ran an older text. A
            # namesake keeps what is known of it: this one has its own entry in ``_open``.
            covered = self._suite_counted_before - {base}
            if not self._apart(base):
                self._forget_runs(base)
            if held[place] is None or not self._apart(base):
                # What a suite covered, but this file, is still no run for the harness to repeat.
                self._suite_counted_before = covered
            self._suite_verified = False
            self._suite_unscoped = False
            armed.add(place)
        return armed

    def _arm_given(
        self, command: str, origins: dict[str, bool | None], held: dict[str, str | None]
    ) -> None:
        """Take for written by the turn each watched script that a command which failed gave a new
        text of its own: one that the command holds whole, a here-document say, or one that its
        words give where nothing of it but a run of the script itself can have written beside them
        (``printf … > a.py && python a.py``). The harness may run such a script."""
        adds = re.search(r">>|\btee\b[^|;&\n]*\s-", command) is not None
        for path, turns in origins.items():
            with contextlib.suppress(ValueError):  # a name that no file can have
                place = self._at(_starts_for(command, path), path)
                if not (
                    turns
                    and _is_runnable_target(place)
                    and place in held
                    and self._new_text(place, held[place])
                ):
                    continue
                # What is appended to or edited keeps a part of what it held, which must be none
                # or the turn's.
                alone = held[place] is None or held[place] in self._own
                alone = alone or not (adds or _changes_first(command, path))
                alone = alone and _writes_nothing_else(command, path, runs_it=True)
                if not (alone or _gives_all_of(command, place)):
                    continue
                base = os.path.basename(place)
                self._texts[place] = True
                self._unshown.discard(place)
                self._add_own(place)
                self._places.add(place)
                self._open[place] = None
                self._forget_runs(base)  # a fresh write must be re-verified
                self.wrote_runnable = True
                self._targets.add(base)
                self._abs_targets.append(place)
                self._suite_verified = False
                self._suite_unscoped = False

    def _not_run_by_its_write(self, place: str) -> None:
        """A command that wrote a script without showing it, and runs it nowhere, may seem to have
        run it: ``wget https://host/a.py``. That is no run."""
        self._open[place] = None
        base = os.path.basename(place)
        if not self._apart(base):
            self._ran.pop(base, None)
            self._counted_before.discard(base)
            self._asked.discard(base)

    def _judged(self, command: str) -> str:
        """``command`` without a first ``cd`` into the folder that it starts in anyway, which moves
        nothing: a parenthesis behind it, in a commit message say, then hides no folder from what
        the files tell (:meth:`_doubt_unseen`), from where a script is run, or from what takes a
        text from the turn. It gives the turn none."""
        found = re.match(
            r"""[ \t\n]*cd[ \t]+(?:'([^'\n]*)'|"([^"$`\\\n]*)"|([^\s;&|<>()'"$`\\~*?\[{]+))"""
            r"""[ \t]*(?:&&|;|\n)""",
            command,
        )
        if found is None:
            return command
        rest = command[found.end() :]
        moves = any(_program(s.words[0]) in ("cd", "popd", "pushd") for s in steps(rest))
        to = os.path.join(self._folder, found[1] or found[2] or found[3] or "")
        stays = os.path.realpath(to) == os.path.realpath(self._folder)
        return rest if stays and not moves else command

    def observe(self, calls: list[ToolCall], results: list[ToolResultBlock]) -> None:
        """Update state from tool calls that ended without an error. The loop hands them over one by
        one, each before the next one runs: the files are read as the call left them."""
        if not self.enabled:
            return
        by_id = {r.tool_use_id: r for r in results}
        for call in calls:
            held, untold, began = self._before.pop(call.id, ({}, set(), float("inf")))
            result = by_id.get(call.id)
            if result is None:
                continue
            command = call.arguments.get("command") if call.name in _RUN_TOOLS else None
            if isinstance(command, str) and not _refused(result):
                self._from_afar = self._from_afar or self._fetches_from_afar(command)
                if _applies_patches(command):
                    self._see_patched(command, held, untold, began)
            if result.is_error:
                if isinstance(command, str):
                    if not _refused(result):
                        # It may have written before it failed. The files tell what it changed,
                        # and its words give no file a text. Without an exit code it may not have
                        # got to any write: then its words are read for none, save that a
                        # ``sed -i`` of a file still counts as read (:meth:`_doubt_unseen`).
                        ran = (result.data or {}).get("exit_code") is not None
                        judged = self._judged(command)
                        targets = _shell_write_targets(command) if ran else []
                        doubts = self._doubt_unseen(judged, targets)
                        # The words of a command that failed only take from what is known, so
                        # they are read as the files are.
                        origins = self._note_texts(judged, targets, doubts, failed=True)
                        self._arm_given(command, origins, held)  # before its runs are noted
                    self._note_changes(command, well=False)
                    self._note_runs(command, result)
                    if not _refused(result):
                        # What it may have written before it failed is asked about and never
                        # run: its words tell of no write, so each new text counts.
                        self._arm_unshown(command, [], held, untold)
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
                anything = _written_path(call, result)
                if anything is not None:
                    place = self._same(self._place(anything))
                    fetched = self._texts.get(place, True) is False
                    self._texts[self._place(anything)] = True
                    whole = call.name in ("Write", "write_file")
                    # Beside a script of the same name, an edit of a file that the gate has never
                    # held does not make its text the turn's: a program may have put it there.
                    base = _basename_any(place)
                    namesake = any(p != place and _basename_any(p) == base for p in self._places)
                    before = self._held.get(place, "" if namesake else None)
                    if whole:
                        self._unshown.discard(place)
                    # No edit makes a text the turn's that a command may have put there unseen.
                    mine = before in self._own and place not in self._unshown
                    if whole or (not fetched and mine):
                        self._add_own(place)
                path = _runnable_path(call, result)
                if path is not None:
                    self.wrote_runnable = True
                    base = os.path.basename(path)
                    self._targets.add(base)
                    self._abs_targets.append(path)
                    self._lost.discard(path)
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
                # Whose text the words give a file is read by the folder that the whole line tells
                # (:func:`_starts_in`). The line without a first cd into the working folder
                # (:meth:`_judged`) tells where it writes and runs, and notes no text as the turn's.
                judged = self._judged(command)
                targets = _shell_write_targets(command)
                doubts = self._doubt_unseen(judged, targets)
                copies = _copies(command, targets)
                copied: dict[str, _Copy] = {}
                kept: set[str] = set()
                doubted = set(self._doubtful)
                origins = self._note_texts(command, targets, doubts)
                self._note_own(command, origins)
                for written, turns in origins.items():
                    # Not the turn's by the words: noted also at the place that the cd-less line
                    # tells, so that no later command takes the file for a new one of the turn.
                    there = _starts_for(judged, written)
                    at = None if there is None else self._at(there, written)
                    if turns is not True and at is not None and self._texts.get(at, True) is True:
                        self._texts[at] = None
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
                    if not os.path.isabs(written):
                        there = _starts_for(judged, written)
                        seen = None if there is None else posixpath.join(there, written)
                        if seen == written or (seen is None and self._holds_it(judged, written)):
                            self._lost.discard(written)
                        elif seen is None:
                            self._lost.add(written)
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
                armed = self._arm_unshown(command, targets, held, untold)
                self._carry_unshown(command)
                if (result.data or {}).get("background") or _WRITES_LATER.search(
                    _without_addresses(without_texts(command))
                ):
                    # It may write after the files are read, and a text from elsewhere may come to
                    # stand where none of the turn's stands now.
                    self._unshown.update(
                        place
                        for place in self._unshown_of(command, targets, held, untold)
                        if (now := _digest(place)) is None or now not in self._own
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
                unrun = {os.path.basename(place) for place in armed}
                if unrun:  # of what it wrote unseen, the line runs only what a status speaks for
                    proven = _executed_targets(
                        command, self._targets, output, cut=cut, over=over, seen=True
                    )
                    unrun -= {
                        b
                        for b in proven
                        if not _given_behind_stdin(command, b)
                        and not _unseen_after_its_run(command, b, partial(self._may_overwrite, b))
                    }
                    executed -= unrun
                ran_before = set(self._ran)
                executed &= self._note_runs(command, result)
                self._count_as_before(command, output, over=over)
                for place in armed:
                    if os.path.basename(place) in unrun:
                        self._not_run_by_its_write(place)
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

    def _doubt_unseen(self, command: str, written: list[str]) -> set[str]:
        """Before the writes of a command are judged: a script of the turn whose text it changed,
        with no write of it that can be read, holds a text that nobody can tell. One that the
        command gives in full, or that the turn wrote before, is its own. What ``cp``, ``mv`` or
        ``install`` put into a folder is no write that can be read. What a command leaves running
        (:data:`_WRITES_LATER`) may write after the files are read. Return the paths in doubt, of
        which the words of the command may say nothing else (:meth:`_note_texts`).
        """
        doubts: set[str] = set()
        read = {
            self._at(_starts_for(command, path), path)
            for path in written
            if set("$`").isdisjoint(path)
        }
        for step in steps(command):
            if _program(step.words[0]) == "sed" and _edits_in_place(step.words):
                edited = _sed_files(step.words[1:]) or []  # each of them, not only the last
                read |= {self._at(_starts_for(command, path), path) for path in edited}
        unplaced = self._edited_unplaced(command)
        filled = self._filled_by(command)
        # Where a substitution's copy lands is not plain: it may change folder by itself.
        inner = in_substitutions(command)
        copied = _inner_redirects(command) or any(
            _program(step.words[0]) in ("cp", "install", "mv") for step in inner
        )
        # The names that may be written later: in a folder that cannot be told, or in a
        # substitution.
        later: set[str] = set()
        if _WRITES_LATER.search(without_texts(command)):
            later = {
                _basename_any(path)
                for path in written
                if self._at(_starts_for(command, path), path).startswith("?/")
            }
            for step in inner:
                for stage in [step.words, *map(list, step.into)]:
                    run = _behind_xargs(stage) or stage
                    program = _program(run[0])
                    files = program in ("cp", "install", "ln", "mv")
                    files = files or (program == "sed" and _edits_in_place(run))
                    wrote = [*step.writes, *_tees(run), *(run[1:] if files else [])]
                    later |= {_basename_any(word) for word in wrote}
        for path in self._places & self._held.keys():
            name = os.path.basename(path)
            if name not in later:
                now = _digest(path)
                own = now in self._own or _gives_all_of(command, path)
                if now in (self._held[path], None) or own:
                    continue
                put = any(_lands(folder, given, path) for folder, given, _ in filled)
                if not (put or copied) and (path in read or path in unplaced):
                    continue
            doubts.add(path)
            self._texts[path] = None
            self._owed.add(name)  # a command whose doing nobody knows wrote over it
        self._filled |= {
            (folder, given)
            for folder, given, source in filled
            if folder is not None and self._whose(_starts_for(command, source), source) is not True
        }
        return doubts

    def _edited_unplaced(self, command: str) -> set[str]:
        """The scripts that ``sed -i`` edits in a folder that cannot be told, by a path that names
        them from the folder that every command starts in: an edit leaves a text its own. Only on
        a line that can write by nothing else (:func:`_writes_by_sed_alone`)."""
        if not _writes_by_sed_alone(command):
            return set()
        return {
            self._same(self._place(path))
            for step in steps(command)
            for stage in [step.words, *map(list, step.into)]
            if _program(stage[0]) == "sed" and _edits_in_place(stage)
            for path in _sed_files(stage[1:], _SED_SHOWS) or []
            if self._at(_starts_for(command, path), path).startswith("?/")
        }

    def _filled_by(self, command: str) -> list[tuple[str | None, str, str]]:
        """What ``cp``, ``mv`` and ``install`` of a command put into folders: the folder (None where
        it is not plain which), the name or pattern of the file there ("" where that does not say,
        as for a folder that is copied), and its source."""
        found: list[tuple[str | None, str, str]] = []
        for target, sources, deep, nested in _copied_into(command):
            at = self._at(_starts_for(command, target), target)
            folder = None if at.startswith("?/") else os.path.realpath(at)
            one = len(sources) == 1 and not target.endswith(("/", "/."))
            if one and folder is not None and not os.path.isdir(folder):
                continue  # the last word is a file
            for source in sources:
                name = _basename_any(source)
                whole = source.endswith(("/", ".")) or not set("{$`~").isdisjoint(source)
                whole = whole or nested or (deep and not set("*?[").isdisjoint(source))
                whole = whole or os.path.isdir(self._at(_starts_for(command, source), source))
                if folder is not None and os.path.isdir(os.path.join(folder, name)):
                    whole = True  # a folder that was moved there
                found.append((folder, "" if whole else name, source))
        return found

    def _note_texts(
        self, command: str, written: list[str], doubts: Collection[str], *, failed: bool = False
    ) -> dict[str, bool | None]:
        """Note whose text a command left in each file that it wrote (:func:`_origins`), and in a
        fetched one that it changed. A name that only the model's shell can tell is left out. What
        the files told (``doubts``, :meth:`_doubt_unseen`) stands. A command that ``failed`` may not
        have written: what its words say is not known, and of a script that holds what it held they
        say nothing. A parenthesis in quotes hides the folder here (:func:`_starts_in`).
        """
        changed = [
            place.removeprefix("?/")
            for place, turns in self._texts.items()
            if turns is False and _rewrites(command, _basename_any(place))
        ]
        named = [path for path in written if set("$`").isdisjoint(path)]
        start = _starts_in(command, quoted=False)
        edited = self._note_parts(command, start)
        # What a ``w`` of ``sed`` wrote holds a text that nobody can tell.
        targets = {self._at(start, path) for path in _sed_w_targets(command)}
        bases = {_basename_any(target) for target in targets}
        anywhere = {_basename_any(target) for target in targets if target.startswith("?/")}
        marked = {
            place
            for place in self._texts
            if place in targets
            or (base := _basename_any(place)) in anywhere
            or (place.startswith("?/") and base in bases)
        }
        if not named and not changed:
            self._texts |= dict.fromkeys(marked, None)
            return {}
        origin = _origins(command, partial(self._whose, start), partial(self._foreign, start))
        found = {path: origin(path) for path in named}
        for path, turns in found.items():
            if turns is False and (path in edited or _rewrites(command, _basename_any(path))):
                found[path] = None
        found |= dict.fromkeys(changed, None)
        for path, turns in found.items():
            folder = _starts_for(command, path, quoted=False)
            at = self._at(folder, path)
            if at in doubts or at in marked or at in targets or _basename_any(path) in anywhere:
                turns = found[path] = None
            if (
                turns is True
                # Also the "?/" entry, which :func:`_origins` was asked about with ``start``.
                and (self._foreign(folder, path) or self._foreign(start, path))
                # Where another text may stand, the words of a command do not make a file the
                # turn's: the shell may not have made the write that they name. What it holds does.
                and not (
                    _gives_all_of(command, at)
                    or ((holds := _digest(at)) is not None and holds in self._own)
                )
            ):
                turns = found[path] = None
            if failed and (turns is True or self._is_unchanged(at)):
                continue
            self._texts[at] = None if failed else turns
            if turns is not True and at.startswith("?/"):  # it may be any file of that name
                same = [p for p in self._texts if _basename_any(p) == _basename_any(path)]
                self._texts |= {p: None for p in same if not (failed and self._is_unchanged(p))}
        self._texts |= dict.fromkeys(marked, None)
        return found

    def _holds_it(self, command: str, path: str) -> bool:
        """Whether the file that ``path`` means from the folder that every command starts in holds a
        text that the command gives, written in this turn."""
        place = self._place(path)
        try:
            fresh = os.stat(place).st_mtime > self._began - 2  # a coarse clock may be behind
        except OSError:
            return False
        return fresh and _gives_all_of(command, place)

    def _is_unchanged(self, path: str) -> bool:
        """Whether a script holds what it held when the last call had ended."""
        held = self._held.get(path)
        return held is not None and _digest(path) == held

    def _note_own(self, command: str, origins: dict[str, bool | None]) -> None:
        """Note the texts that a command of the turn wrote. A copy is none: it holds a text that is
        known by then, or one that something else has put into its source."""
        made = _made_from(command)
        for path in (path for path, turns in origins.items() if turns):
            at, first = self._at(_starts_for(command, path), path), path
            seen: set[str] = set()
            while first in made and made[first][1] and made[first][0] and first not in seen:
                seen.add(first)
                (first,) = made[first][0]
            if seen and first not in made:
                continue
            edits = _changes_first(command, path)
            edits = edits or bool(re.search(r">>|\btee\b[^|;&\n]*\s-|\btouch\b", command))
            added = first not in made or edits
            # What is appended to, edited or touched held a text of the turn before. A file that the
            # gate has never held may hold any (``""``), and one that was not there held none.
            before = self._held.get(at, "" if edits else None)
            whole = _gives_all_of(command, at)
            if whole:
                self._unshown.discard(at)  # a text that the turn gives in full is its own again
            if whole or (
                _writes_nothing_else(command, path) and (not added or before in self._own)
            ):
                self._add_own(at)

    def _add_own(self, path: str) -> None:
        """Note the text of a script of the turn, also as it reads with ``\\n`` line endings."""
        self._own |= {_digest(path), _digest(path, lf=True)}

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
        """Whether this turn has put a text into ``path`` that is not known to be its own, or may
        have, with a ``cp``, ``mv`` or ``install`` into its folder (:meth:`_filled_by`), or unseen
        (:meth:`before`)."""
        at = self._at(start, path)
        if at in self._unshown:
            return True
        if at in self._texts:
            return self._texts[at] is not True
        return any(_lands(folder, given, at) for folder, given in self._filled)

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
        found = {path for path in self._places if base in path and _basename_any(path) == base}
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

    def _note_runs(self, command: str, result: ToolResultBlock) -> set[str]:
        """Mark the written scripts a command may have run, however it ended; return them. A call
        that was refused ran nothing (:func:`_refused`)."""
        data = result.data or {}
        code = data.get("exit_code")
        if _refused(result):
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
        for base in self._targets:
            left, may = statements, base in run
            if base in self._doubtful:  # `perl -pi a.py` changes a.py and runs no line of it
                left = [part for part in statements if not _rewrites(part, base)]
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

        None at all once a command may have kept what it got from another machine (ADR-0505): such
        a text can reach a run by more ways than can be followed, a copy, an edit, an import.
        """
        if self._from_afar:
            return None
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

    def _asked_with(self, target: str) -> list[str]:
        """``target`` and the other scripts in doubt, which one answer can settle with it."""
        found = {os.path.basename(target): target}
        for path in reversed(self._abs_targets):
            base = os.path.basename(path)
            done = base in found or self._is_settled(path) or self.already_ran(path)
            if not done and self._in_doubt(path):
                found[base] = path
        return list(found.values())[:_ASKED_AT_ONCE]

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
        """Whether nobody can tell that a script holds a text of the turn (ADR-0470). Of two that
        share a name, each is judged by its own path, and by the text that it holds now."""
        base, place = os.path.basename(path), self._place(path)
        if path in self._lost or self._texts.get(place, True) is not True:
            return True
        if place in self._unshown and _digest(place) not in self._own:
            return True  # an edit leaves most of a text that nobody can tell
        if place in self._apart(base) and _digest(place) not in self._own:
            return True
        return base in self._doubtful and place not in self._apart(base)

    def _may_go_unrun(self, path: str) -> bool:
        """Whether the model's word that a file needs no run settles it (ADR-0470)."""
        unrun = self._in_doubt(path) and not self.already_ran(path) and not self._is_settled(path)
        unrun = unrun and path not in self._lost  # where it was written, nobody can tell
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
        self._released.extend(p for p in self._abs_targets if not self._of_afar(p))
        self.wrote_runnable = False
        self._targets.clear()
        self._abs_targets.clear()
        self._doubtful.clear()
        self._texts.clear()
        self._parts.clear()
        self._filled.clear()
        self._lost.clear()
        self._owed.clear()
        self._open.clear()
        self._unshown.clear()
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
            paths = self._asked_with(target)
            names = [os.path.basename(path) for path in paths]
            self._asked.update(names)
            message = (
                f"A command wrote {base}, and nothing shows whether it is your work or was only "
                "there to be read. As it is now, it has not run. If it is your work and a run does "
                f"no harm, {self._run_hint(target)}. If it was only there to be read, or a run "
                "would do harm, do not run it."
            )
            if others := names[1:]:
                listed = " and ".join(filter(None, [", ".join(others[:-1]), others[-1]]))
                message += f" The same holds for {listed}."
            may = [os.path.basename(path) for path in paths if self._may_go_unrun(path)]
            if may:
                each = " for each" if len(may) > 1 else ""
                message += (
                    f" Then say so in your answer, on a line of its own{each}: "
                    f"`{may[0]} needs no run: yes, ` and then why."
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
