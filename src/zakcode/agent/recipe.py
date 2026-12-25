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

What is known of a run belongs to one TEXT of one script, a file and what it held, and the files
tell which (ADR-0461). A script that was changed after its run needs another one, whoever changed
it; one that is as it was then does not.

The gate is **always on and self-arms from the observed write** — it is not a feature flag.
A turn that writes no runnable script is wholly unaffected (``needs_verification`` stays
False), so "always on" costs nothing on non-create-and-run turns.

Per-turn state: the loop creates one cursor per turn, feeds it each iteration's
``(calls, results)`` via :meth:`observe`, and consults :meth:`needs_verification` at the
turn's natural completion point. The cursor reads the scripts' files and changes nothing. No
provider/transport/vendor knowledge — the *model* performs the run (so the correct interpreter,
e.g. ``py``, is used via the workspace rules), and the harness only enforces that a real run
happened.
"""

from __future__ import annotations

import collections
import fnmatch
import functools
import hashlib
import importlib.util
import itertools
import math
import os
import posixpath
import re
import shutil
import sys
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import PurePath
from typing import NamedTuple

from zakcode.agent.shell import (
    CDS,
    MOST_ADDED,
    SAY_WHY,
    SHELLS,
    Step,
    behind_the_front,
    folder_behind,
    printed,
    run_by_a_step,
    steps,
    without_texts,
)
from zakcode.agent.task_runners import Ran, runs_tasks, what_it_ran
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


@functools.lru_cache(maxsize=10_000)  # a long command asks for the same few names, step by step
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


#: A token, or a quote that nothing closes.
_TOKEN = re.compile(r"""\"[^"]*"|'[^']*'|[^ \t\r\n'"][^ \t\r\n]*|['"]""")


def _tokenize(command: str) -> list[str]:
    """Split a shell command into tokens, tolerant of quotes and Windows backslashes.

    A quoted path with spaces stays one token, and backslashes are no escapes. That is what
    ``shlex`` does outside its POSIX mode, but ``shlex`` takes seconds for a long word, such as a
    picture's (ADR-0461). Falls back to a plain whitespace split if the quotes are unbalanced.
    """
    tokens: list[str] = _TOKEN.findall(command)
    return tokens if {"'", '"'}.isdisjoint(tokens) else command.split()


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
#: What means nothing to :func:`_statements`, in quotes and outside of them.
_PLAIN = {
    "": re.compile(r"[^\\'\"#<;\n]+"),
    "'": re.compile(r"[^']+"),
    '"': re.compile(r"[^\\\"]+"),
}


def _statements(command: str) -> list[str]:
    """The commands of a shell script: split at each line end and ``;`` that is shell syntax.

    :func:`_segments` sees neither: a line end is plain whitespace to it, and
    ``touch a.py; python a.py`` keeps its ``;`` glued to ``a.py``. Text in quotes, in a comment
    or in a here-document's body is data, so it never becomes a command here.
    """
    statements: list[list[str]] = [[]]  # of each its parts
    bodies: list[tuple[str, str]] = []  # here-documents opened on this line: (dash, end word)
    quote = ""
    i = 0
    while i < len(command):
        if plain := _PLAIN[quote].match(command, i):
            statements[-1].append(plain[0])
            i = plain.end()
            continue
        char = command[i]
        pair = command[i : i + 2]
        if char == "\\" and quote != "'":
            statements[-1].append(" " if pair == "\\\n" else pair)
            i += 2
            continue
        if quote:
            quote = "" if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char == "#" and (not statements[-1] or statements[-1][-1][-1].isspace()):
            end = command.find("\n", i)
            i = len(command) if end < 0 else end
            continue
        elif command.startswith("<<<", i):
            statements[-1].append("<<<")
            i += 3
            continue
        elif opening := _HEREDOC_RE.match(command, i):
            bodies.append((opening[1], opening[2]))
            statements[-1].append(opening[0])
            i = opening.end()
            continue
        elif char in ";\n":
            statements.append([])
            i += 1
            while char == "\n" and bodies and i < len(command):
                line, _, _ = command[i:].partition("\n")
                i += len(line) + 1
                dash, word = bodies[0]
                if (line.lstrip("\t") if dash else line) == word:
                    bodies.pop(0)
            continue
        statements[-1].append(char)
        i += 1
    texts = ("".join(parts).strip() for parts in statements)
    return [text for text in texts if text]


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


#: Programs and Python modules that run none of the files they name. These only read,
_READERS = frozenset(
    {
        *(":", "[", "[[", "ast", "awk", "bandit", "base64", "basename", "bat", "cat", "cd"),
        *("cksum", "cmp", "column", "comm", "compileall", "cut", "diff", "dir", "dirname", "dis"),
        *("du", "echo"),
        *("egrep", "exit", "export", "false", "fgrep", "file", "flake8", "fold", "gc", "gci"),
        *("git add", "git commit", "git diff", "git log", "git push", "git show", "git status"),
        *("grep", "head", "hexdump", "jq", "json.tool", "less", "ls", "mapfile", "md5sum", "more"),
        *("mypy", "nl", "od", "paste", "popd", "printf", "pushd", "pwd", "pycodestyle"),
        *("py_compile", "pydocstyle", "pyflakes", "pylint", "pyright", "read", "readarray"),
        *("readlink", "realpath", "rg", "set", "sha1sum"),
        *("sha256sum", "shasum", "shellcheck", "sleep", "sls", "sort", "stat", "strings"),
        *("tabnanny", "tac", "tail", "test", "tokenize", "tr", "tree", "true", "type", "uniq"),
        *("wc", "which", "xxd"),
    }
)
#: these lay a file out anew and leave what it does,
_FORMATTERS = frozenset(
    {
        *("autoflake", "autopep8", "black", "eslint", "gofmt", "isort", "pre-commit", "prettier"),
        *("pyupgrade", "ruff", "shfmt", "yapf"),
    }
)
#: these name the files that they change (:func:`_writes`),
_WRITERS = frozenset(
    {
        *("chmod", "chown", "cp", "del", "erase", "install", "ln", "mkdir", "mv", "remove-item"),
        *("ri", "rm", "rmdir", "sed", "tee", "touch", "unlink"),
    }
)
#: and these do not.
_CHANGERS = frozenset(
    {
        *("code", "copy", "curl", "dos2unix", "gh", "git", "gzip", "move", "nano", "patch"),
        *("ren", "rsync", "scp", "tar", "tsc", "unix2dos", "unzip", "vi", "vim", "zip"),
    }
)
_HANDLERS = _READERS | _FORMATTERS | _WRITERS | _CHANGERS
#: Those of :data:`_HANDLERS` that can start a program that they are given, ``git`` by a word of its
#: own, the others by an option: ``git submodule foreach ./a.sh``, ``rsync -e ./a.sh``.
_START_OTHERS = frozenset(
    {
        *("bat", "gh", "git", "install", "less", "mapfile", "more", "nano", "readarray", "rg"),
        *("rsync", "scp", "sort", "tar", "vi", "vim", "zip"),
    }
)
#: What does so in a text of ``awk``, ``system($0)`` or ``print | "sh"``, and in one of ``sed``:
#: ``1e ls``, ``s/^/sh /ge``. In doubt, any word that looks like it. A text in a file may too.
_START_IN_TEXT = {
    "awk": re.compile(r"system\s*\(|(?<!\|)\|(?!\|)|^(?:-f|--file)"),
    "sed": re.compile(r"(?:^|[^\w\\-])[gimpIM\d]*e(?:$|[\s;}gimpwIM\d])|^(?:-\w*f|--file)"),
}


#: Behind a pipe these print only what they are given, and the last two print nothing.
_PASSES_ON = frozenset({"egrep", "fgrep", "grep", "head", "sed", "tail", "tee", ":", "true"})


def _handed_on(words: list[str]) -> list[str]:
    """The command that ``xargs``, ``find -exec``, ``git bisect run`` or ``uv run`` is given to run,
    else ``words``. ``xargs env`` runs what it reads."""
    while words and (inner := _given_to(words)) != words:
        words = inner
    return words


def _given_to(words: list[str]) -> list[str]:
    program, at = _program(words[0]), 1
    if program in _RUNNERS and words[1:2] == ["run"]:
        return behind_the_front(_behind_options(words[2:])[1])
    if program == "git" and words[1:3] == ["bisect", "run"]:
        return behind_the_front(words[3:])
    if program == "xargs":
        while at < len(words) and words[at].startswith("-"):
            at += 2 if words[at] in ("-I", "-L", "-P", "-a", "-d", "-n", "-s") else 1
    elif program == "find":
        while at < len(words) and not words[at - 1].startswith(("-exec", "-ok")):
            at += 1
    else:
        return words
    return behind_the_front(words[at:]) or words[at:]


def _in_braces(words: list[str]) -> list[str]:
    """``xargs -I{} sh {}`` for ``xargs -I% sh %``."""
    given = _given_to(words)
    own = words[: len(words) - len(given)]
    named = re.search(r"\0-I\0?([^\0]+)", "\0".join(own))
    return [*own, *(word.replace(named[1], "{}") for word in given)] if named else words


#: What git is told where it puts a text into a file that it holds itself, or a mix of such texts.
_PUTS_BACK = frozenset(
    {
        *("bisect", "checkout", "cherry-pick", "merge", "pull", "rebase", "reset", "restore"),
        *("revert", "stash", "switch"),
    }
)


def _git_moves(step: Step) -> str:
    """Whether git may take the texts of the turn "away" here, as ``git stash`` does, put them
    "back", as ``git stash pop`` does, or "either": ``git checkout main``. Or it writes no file."""
    words = _handed_on(step.words) or step.words
    does = "patch" if _program(words[0]) == "patch" else _git_does(words)
    told = words[[word.lower() for word in words].index(does) + 1 :] if does in words else []
    options, names = {*told}, [word for word in told if not word.startswith("-")]
    if does == "stash":
        kind = told[0] if told and not told[0].startswith("-") else "push"
        kept = kind not in ("push", "save") or {"-k", "--keep-index"} & options
        others = {"pop": "back", "apply": "back", "branch": "either"}
        return others.get(kind, "") if kept else "away"
    if does in ("apply", "patch"):
        return "away" if {"-R", "--reverse"} & options else "back"
    if does == "reset":
        return "either" if {"--hard", "--keep", "--merge"} & options else ""
    if {"-b", "-B", "-c", "-C", "--create", "--orphan"} & options and len(names) < 2:
        return ""  # a new branch from what is there
    return "either" if does in _PUTS_BACK else ""


def _git_keeps(step: Step) -> bool:
    """Whether git takes texts of the turn into its keeping here: ``git commit``, ``git stash``."""
    does = _git_does(_handed_on(step.words) or step.words)
    return does == "commit" or (does == "stash" and _git_moves(step) == "away")


def _removed_by(step: Step) -> list[str]:
    """What a step takes away by its name: ``rm a.py``, ``git rm a.py``, ``mv a.py a.txt``."""
    words = _handed_on(step.words) or step.words
    does = _git_does(words) or _program(words[0])
    if does == "mv":
        return [source for _, source in _writes(step) if source is not None]
    if does not in ("ri", "rm", "unlink"):
        return []
    told = words[words.index(does) + 1 :] if does in words else words[1:]
    return [word for word in told if word and not word.startswith("-")]


def _listed(names: list[str]) -> str:
    """``a, b and c``"""
    return " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))


def _is_among(names: set[str], path: str) -> bool:
    """Whether one of ``names``, some of them patterns, is the file ``path`` or a folder of it."""
    places = [PurePath(path), *PurePath(path).parents]
    patterns = [name for name in names if _UNREAD.search(name) and PurePath(name).name]
    return any(str(place) in names for place in places) or any(
        place.match(pattern) for pattern in patterns for place in places
    )


def _git_does(words: list[str]) -> str:
    """What git is told: ``stash`` for ``git -C a stash pop``. Nothing for any other program."""
    rest = iter(words[1:] if _program(words[0]) == "git" else ())
    for word in rest:
        if word in ("-C", "-c"):
            next(rest, None)
        elif not word.startswith("-"):
            return word.lower()
    return ""


def _tool(words: list[str]) -> str:
    """The program that does the work of a command: ``ruff`` for ``uv run ruff``, ``black`` for
    ``python -m black``."""
    words = _handed_on(words)
    program = _program(words[0]) if words else ""
    options, behind = _behind_options(words[1:], program)
    first = "".join(behind[:1]).lower()
    if program in _INTERPRETERS and options[-1:] == ["-m"]:
        return first
    does = f"git {_git_does(words)}" if words else ""
    return does if does in _READERS else program


def _may_change(step: Step) -> str:
    """What may change a file here that the step does not name: a ``formatter``, also as a hook of
    ``git commit``, ``git`` by what it puts back, or any other ``program``. Or nothing does."""
    tool, words = _tool(step.words), _handed_on(step.words) or step.words
    if tool in _FORMATTERS or tool == "git commit":
        return "formatter"
    if _git_does(words) in _PUTS_BACK:
        return "git" if _git_moves(step) else ""
    named = not any(_UNREAD.search(path) for path, _ in _writes(step))
    checks = _checks_only(tool, _behind_options(words[1:], tool)[0])  # `bash -n a.sh`
    return "" if named and (checks or tool in _READERS | _WRITERS) else "program"


def _can_start(words: list[str]) -> bool:
    """Whether a program that handles files can start one of them here."""
    program = _tool(words)
    if text := _START_IN_TEXT.get(program):
        return any(map(text.search, words[1:]))
    has_options = any(word.startswith(("-", "+")) for word in words[1:])
    return program in _START_OTHERS and (has_options or program in ("gh", "git", "tar"))


#: What changes where a shell finds a program, so that one may be there which is not found here.
_FINDS_ELSEWHERE = re.compile(
    r"\bPATH\+?=|(?:^|[;&|({!]|\b(?:do|elif|else|if|then|until|while))\s*(?:\.|eval|hash|source)\s",
    re.MULTILINE,
)


def _is_missing(program: str) -> bool:
    """Whether no such program is found here. One that is named from another folder may be there."""
    return ("/" not in program or os.path.isabs(program)) and shutil.which(program) is None


def _never_started(tried: list[Step], command: str, output: str, exit_code: int | None) -> bool:
    """Whether it is proven that none of the steps which may have run a script did start it.

    One shape proves it: they have one program, the command ended with 127, that code can only be
    the one of such an attempt, the shell says that it did not find the program, and it is not found
    here either. A script that starts another program can print the shell's words and pass on its
    exit code, so neither is enough alone. Whatever is less clear may have run (ADR-0455).
    """
    programs = {step.words[0] for step in tried}
    if exit_code != 127 or len(programs) != 1 or "proven" not in [step.status for step in tried]:
        return False
    if _FINDS_ELSEWHERE.search(command):
        return False
    (head,) = programs
    if not _is_missing(head):
        return False
    return bool(
        re.search(
            rf": (?:line )?\d+: {re.escape(head)}: (?:command not found|not found|No such file)",
            output,
        )
    )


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
#: How a text begins that is for another program than a shell: ``#!/usr/bin/env python3``.
_FOR_ANOTHER = re.compile(r"#!(?!.*\b(?:ba|da|k|z)?sh\b)")
#: What gives a variable its value: ``for f in *.sh``, ``f=./a.sh``.
_FILLS = re.compile(
    r"\b(?:for|select) +(\w+) +in\b([^;\n]*)|\b(\w+)=(\"[^\"]*\"|'[^']*'|\([^)]*\)|\S+)"
)
#: The names in a word: what a path ends in, patterns, and as ``$f`` the variables.
_NAMES = re.compile(r"\$\w+|[^\s\"'`$(){}<>|;&=/\\]++(?!/|\\[^nrt])")
_IN_BRACES = re.compile(r"\$\{(\w+)[^}]*\}")


def _in_plain(word: str) -> str:
    """``$f`` for ``${f##*/}``."""
    return _IN_BRACES.sub(r"$\1", word)


def _names(words: Iterable[str]) -> set[str]:
    return {name for word in words for name in _NAMES.findall(_in_plain(word))}


#: What a text in Python, Node, Ruby, Rust and so on holds that starts programs,
_STARTS = re.compile(
    r"subprocess|child_process|popen|exec|spawn|\bsystem\b|\b(?:call|check_\w+|run|worker)\("
    r"|runpy|\brunin\w*context\(|\beval\(|(?:%x|\bqx)[({\[/]|command::new|processbuilder",
    re.IGNORECASE,
)
#: and what stands there for an interpreter: ``[sys.executable, "a.py"]``.
_ITS_OWN = re.compile(
    r"sys\.executable|\bexecPath\b|\bprocess\.argv(?:0\b|\[0\])|\brunpy\b|\bexec_module\("
    r"|(?<!\.)\bexec(?:file)?\((?![\s\"'`)])|\beval\(.*\bread|\brunIn\w*Context\("
    r"|\bfork\((?!\))|\bnew\s+[\w.]*Worker\("
)
#: How ``python -m`` stands there. Between two words are quotes, commas and the like.
_PYTHON_M = r"(?:\bsys\.executable|\bpython[\d.]*)(?:[^\w-]+-\w+)*?[^\w-]+-m[^\w-]+"
#: What only checks a file there: ``[sys.executable, "-m", "py_compile", "a.py"]``,
#: ``["bash", "-n", "a.sh"]``. It ends where the next command can begin.
_ONLY_CHECKS = re.compile(
    rf"(?:{_PYTHON_M}(?:ast|black|compileall|flake8|isort|mypy|pip|py_compile|pycodestyle|pyflakes"
    r"|pylint|pyright|ruff|tabnanny)|(?:\bexecPath|\bnode)[^\w-]+(?:-c|--check)"
    r"|\b(?:ba|da|k|z)?sh[^\w-]+-n)(?![\w.-])[^\n\\&;|)\]]*"
)
#: The module that such a text runs as a script: ``[sys.executable, "-m", "a"]``,
#: ``runpy.run_module("a")``.
_RUNS_A_MODULE = re.compile(rf"(?:{_PYTHON_M}|\brun_module\(\s*[\"'])([\w.]+)")
#: A line in such a text that only prints, or that says what runs the text itself.
_PRINTS = re.compile(r"\s*(?:console\.\w+|print|puts|say)\b|#!")


def _starting(text: str) -> list[str]:
    """The lines that tell what a text in another language than the shell's starts: it says how to
    start a program, and names an interpreter or ``./x``. The script's name may stand lines away
    from the start: ``s = "a.sh"``, then ``run(["bash", s])``. A line that only prints is none, and
    a start that only checks a file is none either. Behind them, the files of the modules it runs.
    """
    if not _STARTS.search(text):
        return []
    lines = [line for line in text.splitlines() if _STARTS.search(line) or not _PRINTS.match(line)]
    runs = _ONLY_CHECKS.sub("", "\n".join(lines))
    named = _names(runs.splitlines())
    if not ("./" in runs or _ITS_OWN.search(runs)) and _INTERPRETERS.isdisjoint(named):
        return []
    modules = [module.replace(".", "/") for module in _RUNS_A_MODULE.findall(runs)]
    return [*lines, *(f"{module}{end}" for module in modules for end in (".py", "/__main__.py"))]


#: What gives a variable a value that nobody can tell: ``i++``, ``i+=1``, ``((i = 1))``, ``read i``.
_CHANGES = re.compile(
    r"\b(\w++)(?:\+\+|--| *+[-+*/%]=)|\+\+(\w++)"
    r"|(?:(?<!\$)\(\(|\b(?:let|read)\b)([^;|&\n]*)"
)
#: A variable in a word: ``$i``, ``${i}``.
_VARIABLE = re.compile(r"\$(?:(\w+)|\{(\w+)\})")
#: No command is read for more values of its variables.
_MOST_VALUES = 50


def _learn(known: dict[str, list[str] | None], text: str) -> None:
    """Add to ``known`` the values that ``text`` gives a variable in so many words: ``f=./a.sh``,
    ``for f in *.sh``. It is None for one that gets another value too: ``f=$(ls)``, ``f++``."""
    for match in _FILLS.finditer(text):
        name, value = match[1] or match[3], match[2] or match[4] or ""  # `for f in; do`
        words = value.split() if match[1] else re.split(r"[;&|)]", value)[:1]
        held = known.setdefault(name, [])
        if re.search(r"[$`\\]", value):
            known[name] = None
        elif held is not None:
            held += (word.strip("\"'") for word in words)
    for found in _CHANGES.findall(text):
        known.update(dict.fromkeys(re.findall(r"\w+", " ".join(found))))


def _filled(words: list[str], known: dict[str, list[str] | None], most: int) -> list[list[str]]:
    """``words`` for each value of their variables: ``python3 step1.py`` and ``python3 step2.py``
    for ``python3 step$i.py`` in ``for i in 1 2``. ``{}`` stands for what nobody can tell, and for
    more values than ``most``."""
    names = {match[1] or match[2] for word in words for match in _VARIABLE.finditer(word)}
    values = {name: known.get(name) or ["{}"] for name in names}
    if math.prod(map(len, values.values())) > most:
        values = dict.fromkeys(names, ["{}"])

    def fill(word: str, held: dict[str, str]) -> str:
        return _VARIABLE.sub(lambda match: held[match[1] or match[2]], word)

    every = itertools.product(*([(name, one) for one in values[name]] for name in names))
    return [[fill(word, dict(held)) for word in words] for held in every] if names else []


def _is_unsaid(word: str) -> bool:
    """Whether nobody can tell what the shell makes of ``word``. For its variables there is
    :func:`_filled`."""
    return re.search(r"[$`{]", _VARIABLE.sub("", word)) is not None


#: What stands in a name for what only a run can tell: ``$i``, ``${i}``, ``$(…)``, ``{i}``, ``%d``.
_BLANK = re.compile(r"[$#]?\{[^{}\n]*\}|\$\([^()\n]*\)|\$\w+|%[\d.]*[a-z]")


def _may_be_put_together(text: str, base: str) -> bool:
    """Whether ``text`` makes a name out of parts that ``base`` may be: ``step$i.py``,
    ``f"step{i}.py"``, ``"step" + i + ".py"``."""
    ending = os.path.splitext(base)[1]
    words = re.split(r"[\s'\"`=,;()<>|&]+", _BLANK.sub("*", text)) if ending in text else []
    names = {_basename_any(word) for word in words if word.endswith(ending)}
    return ending in names or any(
        fnmatch.fnmatchcase(base, name) for name in names if not _PATTERN.isdisjoint(name)
    )


def _in_full(names: set[str]) -> set[str]:
    """``names`` without the patterns and the variables."""
    return {name for name in names if set("$*?[").isdisjoint(name)}


def _may_run_of(words: list[str]) -> set[str]:
    """The names of what a command may run: ``go`` for ``bash go``, for ``bash <(cat go)`` and, as
    nobody knows ``strace``, for ``strace ./go``. ``Makefile`` for ``make``. As ``git`` can start
    what it is given, ``go`` for ``git submodule foreach ./go``, but not for ``git add go``."""
    program = _tool(words)
    if program == "eval":
        lines = steps(" ".join(words[1:]))
        return {name for step in lines for name in _may_run_of(step.words)}
    if _program(words[0]) in _GIVEN_MORE:  # `find . -name '*.sh' -exec sh {} +`
        return _may_run_from(words, _names(words))
    words = [*map(_in_plain, words)]
    named, sure = _run_by(words)
    ran = {*(named if sure else words)}
    if program not in _HANDLERS | SHELLS:  # `python3 -c "…"`
        ran |= _names(line for word in words for line in _starting(word))
    if _can_start(words):
        ran |= {w for w in words if w.startswith(("./", ".\\")) or program in _START_IN_TEXT}
    if not _is_known(program):
        ran |= _in_full(_names(word for word in words if {".", "/"} & set(word)))
    scripts = words[1:] if program in _SCRIPT_RUNNERS else ()
    looks_for = _LOOKS_FOR.get(program.split()[0], ()) if program else ()
    return _names(ran).union(looks_for, map("package.json {}".format, scripts))


def _may_run_from(words: list[str], names: set[str]) -> set[str]:
    """Which of ``names`` a command may run that reads them: ``bash``, ``xargs -n 1 bash``, and in
    doubt a program that nobody knows, such as the ``$line`` of a loop."""
    program, given = _tool(words), _handed_on(words)
    if _program(words[0]) in _GIVEN_MORE:
        if len(names) * len(given) > 50_000:  # `xargs sh a b …`: to try each would take seconds
            return names
        with_it = {name: [*(word.replace("{}", name) for word in given), name] for name in names}
        return {
            name
            for name in names
            if given and name in _may_run_of(behind_the_front(with_it[name]) or [name])
        }
    if program in _LANGUAGES | SHELLS:
        options, script = _behind_options(given[1:], program)
        if _checks_only(program, options):
            return set()
        return names if not script or script[0].startswith("/dev/") else set()
    if program in _START_IN_TEXT and _can_start(words):
        return names
    return set() if _is_known(program) else _in_full(names)


def _goes_to(step: Step) -> set[str]:
    """The files, and as ``$x`` the variables, in which what a step prints or reads ends."""
    places = {*step.ends_in}
    for words in (step.words, *step.into[:_PIPE_LENGTH]):
        program, *rest = _handed_on([*words]) or words  # `ls *.sh | xargs -I{} cp {} b`
        program = _program(program)
        given = [word for word in rest if not word.startswith("-")]
        if program == "tee":
            places.update(given)
        elif program in ("mapfile", "read", "readarray"):
            places.update(f"${name}" for name in given)
        elif program in _LAST_IS_NEW:
            places.update(given[-1:])
    return set(map(_basename_any, places)) - {"", ".", ".."}


#: These run a command with what they read or find: ``ls | xargs sh``, ``find . -exec sh {} +``.
_GIVEN_MORE = ("find", "xargs")
#: These make another file, or another name, of the ones that they are given.
_LAST_IS_NEW = frozenset(
    {
        *("copy", "copy-item", "cp", "install", "ln", "move", "move-item", "mv", "ren"),
        *("rename-item", "rsync", "scp"),
    }
)
#: No name is followed through a longer pipe: each stage would be held against each other one.
_PIPE_LENGTH = 20


def _may_have_run(found: list[Step], line: str, targets: set[str]) -> dict[str, int]:
    """Which of ``targets`` (basenames) the steps ``found`` may run though no word of them says so,
    each with the last step that may. ``line`` is their text.

    A file or a variable that a step fills stands for the names in what fills it, and for what a
    text runs that goes there: ``cp a.sh b; ./b``, ``for f in *.sh; do sh $f; done``, ``echo ./a.sh
    > go; sh go``. What goes through a pipe does too: ``ls *.sh | xargs -n 1 sh``.
    """
    held: dict[str, set[str]] = {}
    texts = dict.fromkeys([line, *(printed(step) or step.reads for step in found)])
    for match in (match for text in texts for match in _FILLS.finditer(text)):
        values = _names([match[2] or match[4] or ""])
        held.setdefault(f"${match[1] or match[3]}", set()).update(values)

    room = MOST_ADDED

    @functools.cache  # each command of a loop reads the same text
    def run_by(text: str) -> set[str]:
        nonlocal room
        if room <= 0:  # each `echo` of `x=$(echo $(echo $(…)))` has a text, which holds the next
            return _names([text])
        found = [] if _FOR_ANOTHER.match(text) else steps(text)
        room -= len(found)
        return {name for step in found for name in _may_run_of(step.words)}

    ran: list[set[str]] = []
    for step in found:
        ran.append(_may_run_of(step.words))
        places = _goes_to(step)
        if not (step.reads or step.into or places):
            continue
        text = printed(step) or step.reads
        names = _names([*step.words, *_starting(text)]) | run_by(text)
        if step.reads:
            ran[-1] |= _may_run_from(step.words, names)
        for words in step.into[:_PIPE_LENGTH]:
            ran[-1] |= _may_run_from([*words], names)
        for place in places:
            held.setdefault(place, set()).update(names)
        for match in _NAMED.finditer(text) if places else ():
            named = run_by(match[2] or match[3] or match[4])
            for place in places if named else ():
                held.setdefault(f"{place} {match[1]}", set()).update(named)
                held[place] |= named
    last: dict[str, int] = {}
    seen: set[str] = set()
    for at, new in reversed([*enumerate(ran)]):
        while new := new - seen:
            seen |= new
            for name in new:
                last.update((base, at) for base in _matching(name, targets) if base not in last)
            new = {n for name in new for place in _matching(name, held) for n in held[place]}
    return last


def _matching(name: str, among: Collection[str]) -> Collection[str]:
    """Which files ``name`` stands for, itself or as a pattern."""
    if set("*?[").isdisjoint(name):
        return [name] if name in among else []
    return fnmatch.filter(among, name)


#: What :func:`zakcode.background.output_tail` puts above the end of a long output.
_LEFT_OUT = re.compile(r"\[\.\.\. \d+ earlier chars omitted;")
#: Words of a shell or an interpreter that did not find what it should start, or of a program in
#: front of it that failed: ``mkdir out && ./a.sh || true``.
_NOT_STARTED = re.compile(
    r"not found|: No such file or directory|can't open file|No module named|Cannot find module"
    rf"|is not recognized as|^(?:\S*/)?(?:{'|'.join(SAY_WHY)}): ",
    re.IGNORECASE,
)
#: The lines by which an uncaught error is known where other output follows it.
_UNCAUGHT = re.compile(
    r"Traceback \(most recent call last\):|[\w.]+(?:Error|Exception|Interrupt)(?::|$)|Node\.js v\d"
)
#: The last line of a program that an uncaught error ended: Python's (behind the last frame, or
#: known by its name), Node's, Ruby's and a shell's.
_ENDS_IN_AN_ERROR = re.compile(
    r"(?:^[ ]+File \".*\", line \d+.*\n(?:[ \t].*\n)*\S.*"
    r"|^[\w.]*(?:Error|Exception|Interrupt)(?::.*)?"
    r"|^Node\.js v[\d.]+|^[ ]+at .*:\d+:\d+\)?|^.*:in .*\([\w:]+\)|^.*: line \d+: .*"
    r"|^Command (?:exited with non-zero status|terminated by signal) \d+)\s*\Z",  # GNU's `time`
    re.MULTILINE,
)
#: One of them by which a shell says what was wrong with a command, a ``cd`` say.
_OF_A_SHELL = re.compile(r".*: line \d+: ")
#: What ``time`` prints behind that: a shell's lines, and GNU's.
_TIMES = re.compile(r"\s*|(?:real|user|sys)\s+[\dhm.,]+s?|[\d.,]+user .*|\d+inputs\+.*")


def _worked(
    run: _Run, steps: list[Step], output: str, *, cut: bool = False, over: bool = True
) -> bool | None:
    """Whether ``run``, in a command that ended without an error, shows that the script worked.
    ``steps`` are all of the command. None if nothing shows it. For ``cut`` and ``over`` see
    :func:`_counts`.

    What an exit status is not known of counts if it has run, unless the output says otherwise
    (ADR-0455): an uncaught error at its end. That is its own if it names it, or if no other command
    can end like that: one in front of it did if this one printed nothing. One further up may be
    that of a script that another script went on without, but not if nothing else prints there: then
    it went on itself.
    """
    runs = [step for step in run.steps if _counts(step, output, run.before, cut=cut, over=over)]
    if not runs:
        return None
    tell = [step for step in runs if not _ends_well(step)]
    statuses = {step.status for step in tell}
    if "proven" in statuses or _ends_with_one_of(tell, steps):
        return True
    if "told" in statuses:
        return _told(steps[-1], output)
    lines = output.splitlines()
    while lines and _TIMES.fullmatch(lines[-1]):
        lines.pop()
    behind = steps[run.at :]
    if _ENDS_IN_AN_ERROR.search("\n".join(lines)):
        place = rf'(?<![\w.-]){re.escape(_basename_any(run.script.path))}(?:", line |: line |: ?)\d'
        others = [step for step in steps if step not in run.steps]
        own = _only_handles(others) and not _OF_A_SHELL.match(lines[-1])
        return False if own or re.search(place, output) else None
    if any(_NOT_STARTED.search(line) for line in lines):
        return None
    alone = all(_tool(step.words) in _PASSES_ON for step in behind)
    if not alone and any(map(_UNCAUGHT.match, lines)):
        return None
    return True if any(step.lost or step not in tell for step in runs) else None


def _ends_with_one_of(runs: list[Step], steps: list[Step]) -> bool:
    """Whether the command ended with one of ``runs``, whichever that was, and so as it did:
    ``python3 a.py || python a.py``."""
    last = itertools.takewhile(lambda step: step in runs, reversed(steps))
    hidden = any(step.status == "hidden" for step in last)
    return steps[-1].status == "else" and hidden


def _told(last: Step, output: str) -> bool | None:
    """What the ``echo`` tells that ends a command: ``a; echo "exit=$?"`` the number that it
    prints, ``a || echo failed`` that it ran at all."""
    if last.words[0] != "echo" or last.writes or last.ends_in:
        return None
    text = " ".join(word for word in last.words[1:] if word not in ("-e", "-n")).strip()
    said = re.compile(re.escape(text).replace(r"\$\?", r"(\d+)"))
    lines = [line.strip() for line in output.splitlines() if line.strip()] or [""]
    if last.proven:
        seen = said.fullmatch(lines[-1]) if "$?" in text else None
        return seen[1] == "0" if seen else None
    return (
        None
        if re.search(r"[$`\\]", text.replace("$?", ""))
        else not any(map(said.fullmatch, lines))
    )


#: ``import a.b`` / ``from a.b import c`` inside a ``-c`` snippet: the dotted module names.
_IMPORTED_MODULES = re.compile(r"\b(?:import|from)\s+([\w.]+)")
#: What else loads a script there, a module by its name or a file: ``require("./a")``.
_LOADED = re.compile(
    r"""\b(?:import_module|__import__)\(\s*["']([\w.]+)"""
    r"""|\b(?:from|import|load|require)[\s(]*["'](\.\.?/[^"'\n]+)"""
)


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
    command: str, targets: set[str], output: str = "", *, cut: bool = False, over: bool = True
) -> set[str]:
    """The subset of ``targets`` (basenames) that ``command`` actually *executes*.

    What counts is a run that the exit status speaks for (:mod:`zakcode.agent.shell`) or that has
    lost its own, as in ``python x.py | tail``, whatever stands in front of it: ``PYTHONPATH=.
    timeout 60 python x.py``. A run that a later command follows does not: ``python x.py; ls``. For
    the rest see :func:`_counts`. The gate asks this of each step; the tests ask it of a command.
    """
    before = _named_in_a_run(command, targets)
    return {
        base
        for step in steps(command)
        if step.sure
        for name in _run_by(step.words, step.reads)[0]
        if (base := _basename_any(name)) in targets
        and _counts(step, output, base in before, cut=cut, over=over)
    }


#: Options of what runs a script whose value is the next word, unless that is a script itself:
#: python's ``-s`` and ``-I`` have none.
_VALUE_OPTIONS = frozenset(
    {
        *("+o", "-I", "-W", "-X", "-o", "-p", "-s", "--directory", "--env-file", "--extra"),
        *("--group", "--init-file", "--package", "--project", "--python", "--rcfile"),
        *("--tsconfig", "--with"),
    }
)
#: Options that run a script before the one that is named.
_PRELOAD_OPTIONS = frozenset(
    {"-r", "--experimental-loader", "--import", "--loader", "--preload", "--require"}
)
#: Interpreters' options that check a script and run nothing.
_CHECK_OPTIONS = {
    **dict.fromkeys(("bash", "dash", "ksh", "sh", "zsh"), re.compile(r"-\w*n\w*|noexec")),
    "node": re.compile(r"-c|--check"),
    "ruby": re.compile(r"-\w*c"),
}
#: Programs that run a script behind the word ``run``, and take its name without it too.
_RUN_SCRIPTS = frozenset({"bun", "coverage", "deno"})
#: Python modules that run the script they are given.
_SCRIPT_MODULES = frozenset({"cprofile", "coverage", "doctest", "pdb", "profile", "trace"})
#: These end with 0 whatever becomes of the script that they start,
_END_WELL = frozenset({"coproc", "find", "script"})
#: ...and these if it calls ``sys.exit(1)``. They show an exception.
_LOSE_AN_EXIT = frozenset({"cprofile", "pdb", "profile", "trace"})


#: As :func:`_program` names them.
_PYTHONS = frozenset({"py", "python"})


def _program(word: str) -> str:
    """:func:`_interpreter_name`, and ``python`` for ``python3.12``."""
    return re.sub(r"^python[\d.]+$", "python", _interpreter_name(word))


def _ends_well(step: Step, starters: Collection[str] = _END_WELL) -> bool:
    """Whether one of ``starters`` starts the script, so that ``step`` ends with 0 anyhow."""
    return _program(step.words[0]) in starters or _tool(step.words) in starters


#: Python's ``-m`` and ``-c`` behind other flags or with the value in the same word: ``-Bmpdb``.
_GLUED = re.compile(r"-[bBdEhiIOPqRsSuvVx]*([mc])(.*)", re.DOTALL)


def _behind_options(words: list[str], program: str = "") -> tuple[list[str], list[str]]:
    """``words`` behind ``program`` up to where a script, a program or the value of ``-m`` or ``-c``
    stands, and from there on. ``-mx`` is ``-m x``."""
    at = 0
    while at < len(words) and words[at].startswith(("-", "+")):
        if program in _PYTHONS and (glued := _GLUED.fullmatch(words[at])):
            given = [f"-{glued[1]}", *filter(None, [glued[2]])]
            words = [*words[:at], *given, *words[at + 1 :]]
        option, value = words[at], "".join(words[at + 1 : at + 2])
        at += 1
        if _is_given_code(program, [option]):
            break
        if (
            option in _PRELOAD_OPTIONS
            or (option in _VALUE_OPTIONS and not _is_runnable_target(value))
            or (program in SHELLS and re.fullmatch(r"[-+]\w*[oO]", option))  # `-eo pipefail`
        ):
            at += 1
    return words[:at], words[at:]


#: Options that give an interpreter its code as the next word: ``python -c``, ``ruby -pi -e``.
_GIVE_CODE = {
    **dict.fromkeys(_PYTHONS, re.compile(r"-c")),
    **dict.fromkeys(("bun", "node", "ts-node", "tsx"), re.compile(r"-p|-p?e|--eval|--print")),
    "perl": re.compile(r"-\w*[eE]"),
    "php": re.compile(r"-r|--run"),
    "ruby": re.compile(r"-(?![CEFIKTWirx])\w*e"),
}
#: What runs the script that it is given, also in languages whose scripts the gate does not hold.
_LANGUAGES = frozenset({*_INTERPRETERS, "perl", "php"})


def _is_given_code(program: str, options: list[str]) -> bool:
    """Whether what stands behind ``options`` is no script but the code to run."""
    gives = _GIVE_CODE.get(program)
    return gives is not None and gives.fullmatch("".join(options[-1:])) is not None


def _is_fed(program: str, options: list[str], behind: list[str]) -> bool:
    """Whether what an interpreter runs is on its standard input. What stands ``behind`` is an
    argument then: ``python - a.py``, ``bash -s a.sh``."""
    if not behind or behind[0].startswith("/dev/"):
        return True
    if program in SHELLS:
        return any(re.fullmatch(r"-\w*s\w*", option) for option in options)
    return "-" in options


def _given_code(words: list[str], reads: str) -> tuple[str, list[str]]:
    """The code that ``words`` give to an interpreter, or that it ``reads``, and the words behind
    it, which it is given: ``x`` for ``python - x``. All of them if there is no such code."""
    program = _program(words[0])
    options, behind = _behind_options(words[1:], program)
    if _is_given_code(program, options):
        return "".join(behind[:1]), behind[1:]
    if program in _LANGUAGES and _is_fed(program, options, behind):
        return reads, behind
    return "", words[1:]


def _loads(code: str) -> list[str]:
    """The scripts that ``code`` runs by loading them. JavaScript may leave the ending away."""
    named = _LOADED.findall(code)
    modules = [*_IMPORTED_MODULES.findall(code), *(module for module, _ in named if module)]
    paths = [path + end for _, path in named if path for end in ("", ".js", ".ts", ".rb")]
    return [*(module.replace(".", "/") + ".py" for module in modules), *paths]


def _is_named_behind_its_run(step: Step, base: str) -> bool:
    """Whether the code that ``step`` gives an interpreter names the script ``base`` once it has
    loaded that: ``import a; open('a.py', 'w')``. Then what is there may be a newer text, for a
    module is loaded once."""
    code, _ = _given_code(_handed_on(step.words) or step.words, step.reads)
    loads = [m for kind in (_IMPORTED_MODULES, _LOADED) for m in kind.finditer(code)]
    ends = [m.end() for m in loads if base in map(_basename_any, _loads(m[0]))]
    return bool(ends) and bool(_names_in(code[min(ends) :], base)[0])


#: PowerShell's commands that do no more: ``Get-Content``, ``Test-Path``.
_HANDLING_CMDLET = re.compile(
    r"(?:add|compare|copy|format|get|move|new|out|remove|rename|select|set|test|unblock|write)-\w+"
)


def _is_a_handler(program: str) -> bool:
    """Whether ``program`` is known to run none of the files that it names."""
    return program in _HANDLERS or _HANDLING_CMDLET.fullmatch(program) is not None


def _is_known(program: str) -> bool:
    """Whether :func:`_run_by` can tell which script ``program`` runs, or that it runs none."""
    runs = _LANGUAGES | _RUNNERS | _SCRIPT_MODULES | _TEST_RUNNER_HEADS | _TEST_RUNNER_MODULES
    return program in runs or _is_a_handler(program)


def _only_handles(found: list[Step]) -> bool:
    """Whether no program in ``found`` can have run a file: each one reads, checks, changes or moves
    what it is given, and has no option that starts a program."""
    for words in filter(None, (_handed_on(step.words) for step in found)):
        program = _program(words[0])
        checks = _checks_only(program, _behind_options(words[1:], program)[0])
        if not (checks or _is_a_handler(_tool(words))) or _can_start(words):
            return False
    return True


def _checks_only(program: str, options: list[str]) -> bool:
    check = _CHECK_OPTIONS.get(program)
    return check is not None and any(map(check.fullmatch, options))


def _run_by(words: list[str], reads: str = "") -> tuple[list[str], bool]:
    """The files that one command executes, as it names them: the script it is or the one that an
    interpreter or a package runner is given, the module of ``python -m`` (ADR-0114), what the
    snippet of ``python -c`` or of its here-document (``reads``) imports, and the files a test
    runner names. A file that is only checked (``bash -n x.sh``) or handed to another program
    (``python lint.py x.py``) is not run. Behind a program that nothing here knows, a file is run
    if it is named as only a run names it: ``strace ./x.sh``, ``uv run viztracer x.py``.

    And whether that is sure. Of ``deno run --config x a.ts``, ``x`` may be what runs, or the value
    of an option that nothing here knows, and then it is ``a.ts``.
    """
    program, rest = _program(words[0]), words[1:]
    if program in _RUNNERS and rest[:1] == ["run"]:
        options, inner = _behind_options(rest[1:])
        inner = ["python", "-m", *inner] if options[-1:] == ["-m"] else behind_the_front(inner)
        known = inner and (_is_known(_program(inner[0])) or _is_runnable_target(inner[0]))
        return _run_by(inner, reads) if known else (inner, True)
    if program in _RUN_SCRIPTS and rest[:1] == ["run"]:
        rest = rest[1:]
    if program in _TEST_RUNNER_HEADS:
        return [] if _runs_no_test(words) else rest, True
    if program not in _LANGUAGES and program not in _SCRIPT_MODULES:
        inner = _handed_on(words)
        if inner != words:  # `xargs python ./x.py`
            rest = _run_by(inner)[0] if inner else []
        elif _is_known(program) or _is_runnable_target(words[0]):  # `./lint.py ./x.py`
            rest = []
        return words[:1] + [word for word in rest if word.startswith(("./", ".\\"))], True
    options, behind = _behind_options(rest, program)
    named, last = "".join(behind[:1]), "".join(options[-1:])
    pairs = zip(options, options[1:], strict=False)
    loaded = [value for option, value in pairs if option in _PRELOAD_OPTIONS]
    if _checks_only(program, options):
        return loaded, True
    if last == "-m" and program not in SHELLS:
        if named in _TEST_RUNNER_MODULES and not _runs_no_test(behind):
            return behind[1:], True
        if named.lower() in _SCRIPT_MODULES:
            return _run_by(behind, reads)
        module = named.replace(".", "/")
        given = [] if _is_known(named.lower()) else behind[1:]
        return [f"{module}.py", f"{module}/__main__.py", *given], True
    if _is_given_code(program, options):
        return [*_loads(named), *loaded], True
    if _is_fed(program, options, behind):
        return [*([] if program in SHELLS else _loads(reads)), *loaded], True
    # Of a shell's other options only long ones may take a value: `bash -e x`, `bash --rcfile y x`.
    valued = "--[^=]+" if program in SHELLS else "[-+][^=]+"
    if re.fullmatch(valued, last) and not _is_runnable_target(named):
        return [*list(filter(_is_runnable_target, behind))[:1], *loaded], False
    return [*behind[:1], *loaded], True


def _named_in_a_run(command: str, targets: set[str], *, first: bool = False) -> set[str]:
    """Which of ``targets`` (basenames) the gate took for run by ``command`` before ADR-0460, or,
    with ``first``, before ADR-0455: that rule took the command as one line, here-document and all.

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


def _counts(step: Step, output: str, before: bool, *, cut: bool = False, over: bool = True) -> bool:
    """Whether ``step`` ran the script that it names for a run, as far as its words and its text
    tell. ``before`` says whether its command did for the gate before ADR-0460
    (:func:`_named_in_a_run`).

    The files that a suite names count if its exit status speaks for them. They don't where its
    text says that nothing was tested and the command may be why: ``jest x.js -t name``. The start
    of a long text (``cut``) cannot say that. One in the background that nobody saw end (not
    ``over``) has shown nothing: its files count where they did ``before``. So does a script behind
    an option that nothing here knows, and one whose exit status is lost, ``a | tail``, or is always
    0, unless a group or another script holds it. An ``echo $?`` tells nothing of that 0.
    """
    suite = _is_a_suite(step.words)
    if suite and over:
        return step.proven and (cut or _tested_something(output) or _runs_whole_files(step.words))
    if step.status in ("else", "told") and _ends_well(step, _END_WELL | _LOSE_AN_EXIT):
        return False
    lost = step.lost or _ends_well(step)
    if not suite and not lost and _run_by(step.words, step.reads)[1]:
        return True
    return before and not (lost and step.inside)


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
    return _suite_runs(command) != []


def _suite_runs(command: str | list[Step]) -> list[Step]:
    """The test runs in ``command``, or among its steps, which hold those of its scripts too."""
    found = steps(command) if isinstance(command, str) else command
    return [step for step in found if _is_a_suite(step.words)]


def _was_a_suite(command: str, *, piped: bool = False) -> bool:
    """What :func:`_suite_run_is_green` took for a green run before ADR-0460 without a text, or
    ``piped``, with one."""
    seen = command if piped else _PIPE_SPLIT.split(command)[-1]
    return any(_is_a_suite(seg, behind_a_front=False) for seg in _segments(seen) if seg)


def _passed_before(command: str, output: str) -> bool:
    """Whether the gate took ``command``, which ended without an error, for a green suite before
    ADR-0460: by its exit status, whatever stood around the suite, or in a pipe by its text."""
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


def _suite_exit_belongs_to_the_runner(command: str | list[Step]) -> bool:
    """Whether the shell exit status the harness saw is the TEST RUNNER's own.

    ``pytest | tail -10`` reports *tail's* status, so a suite with failures exits 0 and the
    harness sees success. So it does behind ``pytest; echo done``, ``pytest || true`` and ``pytest
    &`` (ADR-0460). ``pytest && echo ok`` is fine: ``&&`` short-circuits on failure, so a red
    runner still propagates. A command that runs two suites needs both of them.
    """
    return all(step.proven for step in _suite_runs(command))


def _suite_run_is_green(
    command: str,
    output: str,
    *,
    cut: bool = False,
    over: bool = True,
    found: list[Step] | None = None,
) -> bool:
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
    ``found`` are the steps of the command and of the scripts that it runs: a suite in one of those
    counts as it would in the command itself.
    """
    if not over and _was_a_suite(command):
        return True
    found = steps(command) if found is None else found
    if over and _suite_exit_belongs_to_the_runner(found):
        return cut or _tested_something(output)
    whole, end = _shown(found, output) if over and not cut else (False, "")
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
    return _was_a_suite(command) or _speaks_for_all(found, whole, len(passed), behind)


def _tested_something(output: str) -> bool:
    """Whether no runner says that it had no test to run or skipped each of them, or one says that
    a test passed."""
    if counted := _TESTS_LINE.findall(output):
        return any(" passed" in line for line in counted)
    passed = _SUITE_PASSED.search(output) or _SOME_PASSED.search(output)
    return passed is not None or not _NOTHING_TESTED.search(output)


def _shown(found: list[Step], output: str) -> tuple[bool, str]:
    """Whether ``output`` is all that the suites among the steps ``found`` print, and what of it is
    the end of that, with no gap. Only what their text goes through can cut it, and ``| tail -20``
    doesn't when it shows fewer lines."""
    first = next((at for at, step in enumerate(found) if _is_a_suite(step.words)), len(found))
    suites = [step for step in found if _is_a_suite(step.words)]
    through = [words for step in suites for words in step.into]
    if any({*step.ends_in} - {"/dev/null"} for step in suites):  # `npm test > log; tail -5 log`
        through = [tuple(step.words) for step in found[first:] if step not in suites]
    # `ls; npx jest | tail -5`: what stands above these five lines is not from jest.
    alone = all(step.words[0] in ("cd", "export", "set") for step in found[:first])
    lines = _EXIT_CODE_LINE.sub("", output).splitlines(keepends=True)
    whole = True
    for words in through:
        if _hands_on_all(words, len(lines)):
            continue
        if words[0] != "tail" and "-last" not in map(str.lower, words):
            return False, ""
        whole, most = False, _most(words)
        lines = lines if alone else lines[-most:] if most else []
    return whole, "".join(lines)


def _speaks_for_all(found: list[Step], whole: bool, summaries: int, behind: str) -> bool:
    """Whether the summaries in a text speak for all that ``found`` tests. Of several runs, one
    may have ended without any, or its own may be cut off. A package's script may start several,
    and go on with something else: ``npm test`` in a workspace, ``mocha && tsc``."""
    runs = _suite_runs(found)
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


def _is_shown(step: Step, output: str) -> bool:
    """Whether all that ``step`` printed is in ``output``. Nobody waited for one that runs apart."""
    if step.writes or step.ends_in or step.status == "apart":
        return False
    lines = len(output.splitlines())
    return all(_hands_on_all(words, lines) for words in step.into)


def _hands_on_all(words: Sequence[str], lines: int) -> bool:
    """Whether a command prints all that it is given, if it printed ``lines`` lines."""
    return words[0] in _HANDS_ON or (words[0] in ("head", "tail") and lines < _most(words))


def _most(words: Sequence[str]) -> int:
    """How many lines ``head -5``, ``tail`` or ``Select-Object -Last 5`` prints at most. 0 if its
    options do not say."""
    given = re.match(r"-(?:n ?|last )?(\d+)\b", " ".join(words[1:]), re.IGNORECASE)
    return int(given[1]) if given else 0 if words[1:] else 10


#: Options that NARROW a test run to a subset. ``-m`` is deliberately absent: as a pytest
#: marker filter it narrows, but ``python -m pytest`` is the module launcher and the two are
#: indistinguishable by token alone, so counting it would call every ``python -m pytest`` run
#: scoped -- the single most common way to invoke a suite.
_SCOPE_FLAGS = frozenset({"-k", "--lf", "--last-failed", "--ff", "--failed-first", "--deselect"})
#: A positional argument with one of these extensions names a test FILE, not a tree.
_TEST_FILE_EXTS = frozenset({".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".rb", ".go"})


def _suite_run_is_scoped(command: str | list[Step]) -> bool:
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


def _selected_test_files(command: str | list[Step]) -> frozenset[str] | None:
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


def _is_a_test(path: str) -> bool:
    return _TEST_MODULE_RE.match(_basename_any(path)) is not None


def _shell_write_targets(command: str) -> list[str]:
    """Paths a shell command WRITES, as far as a token scan can tell (ADR-0140).

    ``RecipeCursor`` keyed "a runnable file was written" on the write/edit TOOLS alone, so a model
    that writes through the shell -- ``cat > solver.py << 'PYEOF'``, ``sed -i … test_x.py`` -- never
    armed the verify-before-finish gate at all. Measured on a live 35B model, which does exactly
    this: shell calls were 63% of its tool use and it appended a whole test file by heredoc.

    Recognized shapes, chosen because they are the ones models actually emit: a ``>``/``>>``
    redirect (which also covers every heredoc form, since ``cat > f << 'EOF'`` carries the
    redirect), and the verbs of :func:`_writes`. Everything else is ignored here -- a write hidden
    inside ``python -c`` or a ``patch`` stream is not named. A file the gate already watches is
    looked at on disk as well (ADR-0461).

    Returns raw tokens; the caller applies the SAME runnable test as :func:`_runnable_path`, so
    ``pytest > out.log`` and ``echo x >> notes.md`` arm nothing. The gate asks this of each step;
    the tests ask it of a command.
    """
    return [path for step in steps(command) for path, _ in _writes(step)]


def _moved_before(command: str) -> set[str]:
    """What ``cp``, ``install`` and ``mv`` write as far as the gate saw it before ADR-0461.

    Such a file is no text of the turn, if what they copy or move is none. The harness runs it all
    the same (ADR-0140). It may well do something, so no more of them are run than there were.
    """
    segments = [words for words in _segments(command) if words]
    named = [
        [word for word in words[1:] if not word.startswith("-")]
        for words in segments
        if _interpreter_name(words[0]) in ("cp", "install", "mv")
    ]
    return {words[-1].strip("'\"") for words in named if words}


#: What stands in quotes in a script.
_QUOTED = re.compile(r"""["'`]([^"'`\n]+)["'`]""")
#: With these an interpreter runs nothing.
_ASK_ABOUT_IT = frozenset({"-V", "-h", "-v", "--help", "--version"})


#: A path with one of these is only known to the shell.
_UNREAD = re.compile(r"[$`*?]")
#: What a script holds that may work in one folder only: it asks where it is, or takes a file from
#: beside it.
_KNOWS_ITS_PLACE = re.compile(
    r"__file__|__dirname|import\.meta|argv\[0\]|\$\{?0|BASH_SOURCE|PSScriptRoot|require_relative"
    r"""|["']\.\.?/|^\s*from\s+\.""",
    re.MULTILINE,
)


def _read(path: str) -> str | None:
    """The text of a file, or None if it cannot be read or is too long for a script."""
    try:
        if not os.path.isfile(path) or os.path.getsize(path) > 5_000_000:
            return None
        with open(path, encoding="utf-8", errors="backslashreplace", newline="") as file:
            return file.read()
    except OSError:
        return None


def _stamp(path: str) -> int:
    """When a file was last written, to the nanosecond, or 0 if it is not there."""
    try:
        return os.stat(path).st_mtime_ns
    except (OSError, ValueError):
        return 0


def _when(path: str | None) -> float:
    """When a file was last written, or 0 if it is not there."""
    try:
        return 0.0 if path is None else os.path.getmtime(path)
    except OSError:
        return 0.0


def _digest_of(text: str) -> str:
    """The same for two texts that differ in the empty lines at their end only, on Windows in any
    line end too: git writes its own there. Elsewhere a ``\\r`` breaks a shell script, and a blank
    behind a ``\\`` breaks any script."""
    if os.name == "nt":
        text = text.replace("\r\n", "\n")
    return hashlib.sha256(text.rstrip("\n").encode(errors="replace")).hexdigest()


def _native(path: str) -> str:
    """``path`` as this system writes it: ``c:/x`` for Git Bash's ``/c/x``."""
    path = os.path.expanduser(path)
    return re.sub(r"^/([a-zA-Z])(?=/|$)", r"\1:", path) if os.name == "nt" else path


def _same_file(one: str, other: str) -> bool:
    return os.path.normcase(os.path.realpath(one)) == os.path.normcase(os.path.realpath(other))


def _may_be(name: str, path: str) -> bool:
    """Whether ``name``, seen from a folder that nobody knows, may be the file ``path``: as far as
    both are written out, they end alike."""
    parts, known = re.split(r"[\\/]+", name), re.split(r"[\\/]+", path)
    if re.match(r"[\\/]|\w:", name):
        parts = parts[-1:]
    while any(re.search(r"^\.{0,2}$|[$`{*?~]", part) for part in parts[:-1]):
        parts = parts[1:]
    return known[-len(parts) :] == parts[-len(known) :]


_PATTERN = frozenset("*?[")


def _names_in(text: str, base: str) -> tuple[set[str], bool]:
    """The names in ``text`` that end in the file name ``base``, and whether it fits a pattern
    there. ``text`` may be long, and so may a word in it: a picture in base64. In what ``printf`` is
    given a name may stand behind a written ``\\n``."""
    name = re.compile(rf".*{re.escape(base)}(?![\w.-])")
    words = re.split(r"[\s'\"=,;()<>|&]+", text)
    found = [m[0] for m in map(name.match, (word for word in words if base in word)) if m]
    found += [word.rpartition("\\n")[2] for word in found]
    named = {word for word in found if _basename_any(word) == base}
    patterns = {_basename_any(word) for word in words if not _PATTERN.isdisjoint(word)}
    return named, any(fnmatch.fnmatch(base, pattern) for pattern in patterns)


def _writes(step: Step) -> Iterator[tuple[str, str | None]]:
    """The files that one command writes, each with the file whose text it gets: ``cp a b``."""
    yield from ((path, None) for path in step.writes)
    words = step.words[1:] if step.words[:2] == ["git", "mv"] else step.words
    program, named = _program(words[0]), [w for w in words[1:] if w and not w.startswith("-")]
    # `sed` only with an in-place flag: a plain `sed script file` READS the file.
    if program == "tee" or (
        program == "sed" and any(re.match(r"-\w*i|--in-place", word) for word in words[1:])
    ):
        yield from ((path, None) for path in named)
    elif program == "touch":  # a file that is there keeps its text
        yield from ((path, path) for path in named)
    elif program in ("cp", "install", "mv"):
        yield from ((named[-1], source) for source in named[:-1])


def _content(step: Step) -> str | None:
    """What a file holds that ``step`` writes, if it says so: ``cat > a.py <<E``."""
    return step.reads if step.words == ["cat"] or step.words[0] == "tee" else None


def _is_for_a_shell(step: Step, place: str, text: str) -> bool:
    """Whether a shell runs the file at ``place`` that ``step`` starts, and that holds ``text``. It
    runs one without a ``#!`` line itself if that is started by its own name: ``./go``, and
    ``./a.py`` too."""
    ext = os.path.splitext(place)[1].lower()
    itself = _basename_any(step.words[0]) == os.path.basename(place) and "\0" not in text
    return (
        ext in (".sh", ".bash")
        or _program(step.words[0]) in _INTERPRETER_BY_EXT[".sh"]
        or (not _FOR_ANOTHER.match(text) if text.startswith("#!") else itself)
    )


def _as_steps(call: ToolCall) -> list[Step]:
    """The commands of a shell call, or the one that would write what a write call does."""
    command, content = map(call.arguments.get, ("command", "content"))
    path = call.arguments.get("path") or call.arguments.get("file_path")
    if call.name in _RUN_TOOLS and isinstance(command, str):
        return steps(command)
    if call.name in _WRITE_TOOLS and isinstance(path, str) and isinstance(content, str):
        return [Step(["cat"], "open", "", (path,), content)]
    return []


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
    path: str | None = None
    if isinstance(result.data, dict):
        candidate = result.data.get("path")
        if isinstance(candidate, str):
            path = candidate
    if path is None:
        candidate = call.arguments.get("path")
        path = candidate if isinstance(candidate, str) else None
    if path is None:
        return None
    if _basename_any(path).lower() in _NOT_RUNNABLE_BASENAMES:
        return None
    return path if os.path.splitext(path)[1].lower() in _INTERPRETER_BY_EXT else None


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


@dataclass(eq=False)
class _Script:
    """One text of a runnable script that the turn wrote, and what is known of its runs.

    Times are counted in the commands that the turn ran.
    """

    #: Where it is. As the command wrote it, if that is all that can be told.
    path: str
    #: A digest of the text, or None: nobody has seen it yet.
    text: str | None
    #: ...and of the one that the command which wrote it says, if it says one.
    says: str | None
    born: int
    verified_at: int = 0  # when a run showed that it works, or 0
    #: Whether nobody saw how that run ended, and nobody asked. Then it says nothing of a copy.
    unseen: bool = False
    #: The last command that may have run it, as the model is told, and how that one stands,
    ran: tuple[str, str] | None = None
    #: when it may have, and when one did for certain, whether that is known to have failed, and
    #: whether the model was asked about it.
    ran_at: int = 0
    surely_at: int = 0
    failed: bool = False
    asked: bool = False
    #: Whether any of its runs is known to have failed. Then no word of the model settles it.
    refuted: bool = False
    #: Its runs in the command that is being read, and what else in that may have run it.
    runs: list[Step] = field(default_factory=list)
    doubts: list[Step] = field(default_factory=list)
    #: What was there before, if the turn did not write it for certain: a command in the background
    #: may not have done so after all, or it was found there.
    was: _Script | None = None
    #: Whether it has its name from another script, which a command copied or moved.
    renamed: bool = False
    #: Whether git put its text there and the turn has not seen it before. Then what is said here
    #: is what was known of the one in its place, and says nothing of a copy.
    lent: bool = False
    #: When a program last named it behind git or behind its run: that may have written it.
    named_at: int = 0
    #: When its file was last written, as the clock says, or 0: the gate has not seen that yet.
    stamp: int = 0
    #: When it was there no more, if it is not, and when a command last named it to remove it.
    left_at: int = 0
    removed_at: int = 0
    #: Whether git has it, in a commit or in its stash, and so still does if it is not there.
    kept: bool = False
    #: How it stood before the calls that are being observed.
    earlier: _Script | None = None


def _copy_of(script: _Script, path: str, text: str | None, born: int) -> _Script:
    """``script`` in another place. Its runs count there too if somebody saw how they ended."""
    return replace(
        script,
        path=path,
        text=text,
        born=born,
        verified_at=0 if script.unseen else script.verified_at,
        runs=[*script.runs],
        doubts=[*script.doubts],
        stamp=0,
    )


class _Run(NamedTuple):
    """The runs of one script in one command."""

    script: _Script
    steps: list[Step]
    #: What else in the command may have run it, and which command was the last before that one
    #: (``_Script.ran``).
    doubts: list[Step]
    earlier: tuple[str, str] | None
    #: How many steps of the command stand before what is behind the last of ``steps``.
    at: int
    #: Whether the command ran it for the gate before ADR-0460, which knew no script by a new name.
    before: bool


class _Ended(NamedTuple):
    """How a command ended, as far as anybody told."""

    output: str
    #: Whether that is all that it printed, whether it ended without an error, and whether it has
    #: ended at all.
    whole: bool
    well: bool
    over: bool


class _Sent(NamedTuple):
    """What a command that ends well can prove."""

    command: str
    #: That, as the model is told, and how it stands: the ``ran`` of its scripts.
    said: tuple[str, str]
    began_at: int
    #: When the gate had last looked at the files before that, in seconds.
    looked_at: float
    #: Its steps, and behind a script that a shell runs those of the script.
    steps: list[Step]
    #: When its last test runner started, if there is one, or 0.
    tested_at: int
    runs: list[_Run]
    #: The scripts that it writes.
    writes: list[_Script]


#: How a command stands (``_note_runs``) when nothing in its ending speaks against the script.
_ENDED_WELL = frozenset({"ended with exit code 0", "ended without an error"})


#: What a reply may hold that is not said to the reader: a span of reasoning, a comment.
_UNSAID_RE = re.compile(r"(?s)<think>.*?(?:</think>|\Z)|<!--.*?(?:-->|\Z)")
_FENCE_RE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")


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
        workspace_root: str | os.PathLike[str] | None = None,
    ) -> None:
        self.enabled = enabled
        self.attempt_cap = max(0, attempt_cap)
        self.acceptance = acceptance  # required substring in the run output, or None
        #: ADR-0141 (amended 2026-09-26): the test files the workspace holds, read on demand —
        #: a run "scoped" to every one of them ran the whole suite. ``None`` = no census.
        self._test_file_census = test_file_census
        #: How a background command stands, by task id: its status, exit code and output so far
        #: (ADR-0455). ``None`` for a task it does not know.
        self._background_run = background_run
        #: Where each command starts. Without it the cursor goes by the names in the commands and
        #: looks at no file (ADR-0461).
        self._root = None if workspace_root is None else os.path.abspath(workspace_root)
        #: When the turn started, and when the gate last looked at the files. Some file systems
        #: count in steps of two seconds.
        self._since = self._looked_at = time.time() - 2
        self.nudges = 0  # verification attempts spent (nudges + harness runs) toward the cap
        self._scripts: list[_Script] = []  # runnable scripts written this turn, the newest last
        #: Other texts that the turn knows, for they may come back or be copied: what stood in a
        #: script before, was in one that is gone, or was run without the turn having written it.
        #: That one was never ``born``.
        self._past: list[_Script] = []
        #: Of the command that is being read: the folders it makes, which may not be there yet, and
        #: the scripts that it may not have written, for it failed: those that are not there now,
        #: and those with a text from before the turn, or that ``sed`` may have left as they were.
        self._made: list[str | None] = []
        self._lost: list[_Script] = []
        self._released: list[str] = []  # paths a turn-end hook took over (ADR-0244)
        self._background: dict[str, _Sent] = {}  # by task id
        #: What those that still run hold up for now, read afresh each time the turn wants to end.
        self._alive: set[_Script] = set()
        self._suite_alive = False
        self.harness_runs = 0  # how many harness-issued verification runs were issued
        # A green run of a recognized test runner (pytest/unittest/jest/...) verifies the
        # written code THROUGH its tests — the modules are imported, never named as execution
        # tokens — so it satisfies the gate as a whole (see :func:`_runs_test_suite`). This is
        # what stops a create-with-tests turn that runs `pytest` green from falsely stalling as
        # recipe_stalled. It says nothing of a script that got its text later.
        self._green_at = 0  # when the last one ran, or 0,
        self._unscoped_at = 0  # ...and the last that did NOT narrow itself to a subset (ADR-0141)
        #: When each of them ran, and each that ``_spared_at`` is for, and whether it was green.
        self._suites: dict[int, bool] = {}
        self._now = 0  # counts the writes and the commands of the turn
        #: When the iteration that is being observed started, a test runner last ran, and a command
        #: that may change files without naming them.
        self._started_at = self._tested_at = self._stirred_at = 0
        self._formatted_at = 0  # ...and one that only lays them out anew,
        self._put_back_at = 0  # ...and git put a text there that it holds,
        self._kept_at = 0  # ...or took what was there into its keeping.
        #: How git may have taken the texts of the turn away since ``_started_at``. And what may
        #: have written files, when and which: git (:func:`_git_moves`) or a "program" any, and a
        #: step the one that it names.
        self._gits: list[str] = []
        self._writers: list[tuple[int, str, str | None]] = []
        #: When the command that is read last ran another text of a script, or (None) a suite did.
        self._apart: dict[_Script | None, int] = {}
        #: When a suite last ran that was green before ADR-0455, and whether the harness leaves its
        #: Python test files alone too: see :meth:`_count_as_before`.
        self._spared_at = 0
        self._spares_tests = False

    @property
    def wrote_runnable(self) -> bool:
        """Whether the gate holds a runnable script that was written this turn."""
        return bool(self._scripts)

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
        return bool(self._scripts) and not self._unverified()

    @property
    def _suite_verified(self) -> bool:
        """Whether a green suite saw every script as it is now."""
        return self._was_seen(self._green_at)

    def _was_seen(self, tested_at: int) -> bool:
        """Whether a suite that ran at ``tested_at`` saw every script as it is now."""
        return bool(self._scripts) and 0 < tested_at >= max(s.born for s in self._scripts)

    def _unverified(self) -> list[_Script]:
        """The scripts that still need a run that works, the newest first."""
        aside = self._aside()
        if aside and (self._suite_verified or self._suite_alive):
            return aside
        held = [s for s in reversed(self._scripts) if not s.verified_at and s not in self._alive]
        return held + aside

    def _aside(self) -> list[_Script]:
        """The scripts that git has, in its stash or on another branch, and that nothing shows to
        work. They are not in their place, but nobody removed them: they are not done."""
        if not self._kept_at:
            return []
        last = {script.path: script for script in self._past if script.born}
        others = [s for s in (*self._past, *self._scripts) if s.text and not s.unseen]
        worked = {script.text for script in others if script.verified_at}
        green = [at for at, passed in self._suites.items() if passed]
        return [
            script
            for script in reversed(last.values())
            if script.kept
            and not (script.verified_at or script in self._alive)
            and (script.text or script.says) not in worked
            and not any(script.born <= at < script.left_at for at in green)
            and not os.path.exists(script.path)
        ]

    @property
    def written_paths(self) -> list[str]:
        """Paths of the runnable scripts written this turn, in write order (deduped).

        The quality gate (seam A) reads these to score the ACTUAL work, not just the claimed text.
        """
        return list(dict.fromkeys([*self._released, *(script.path for script in self._scripts)]))

    def observe(self, calls: list[ToolCall], results: list[ToolResultBlock]) -> None:
        """Update state from one iteration's tool calls, in the order they were made."""
        if not self.enabled:
            return
        self._started_at = self._now
        self._gits = []
        for script in self._scripts:
            script.earlier = replace(script, earlier=None)
        by_id = {r.tool_use_id: r for r in results}
        for i, call in enumerate(calls):
            result = by_id.get(call.id)
            if result is None:
                continue
            command = call.arguments.get("command")
            if call.name in _RUN_TOOLS and isinstance(command, str):
                rest = [step for later in calls[i + 1 :] for step in _as_steps(later)]
                self._observe_command(command, result, rest)
            elif call.name in _WRITE_TOOLS and not result.is_error:
                path, text = _runnable_path(call, result), call.arguments.get("content")
                if path is not None:
                    self._now += 1
                    self._write(path, "", text=text if isinstance(text, str) else None)
        self._look_again()
        for script in self._scripts:
            script.stamp = _stamp(script.path)
        self._looked_at = time.time() - 2

    def _observe_command(self, command: str, result: ToolResultBlock, rest: list[Step]) -> None:
        """Go through what a command wrote and what it ran, in that order. ``rest`` came after it,
        before the gate looks at any file.

        A shell command can BE the write (ADR-0140). Keyed on the write TOOLS alone, this gate
        never armed for `cat > solver.py << 'PYEOF'` or `sed -i … test_x.py`, so a model that
        writes through the shell escaped the verify-before-finish obligation entirely -- not by
        defeating the check, but by never engaging it. Only a run behind a script's last write
        counts for it.

        A call that was refused ran nothing: it is an error without an exit code. A command
        stopped at its timeout has none either, but it ran, and one that broke off while it was
        started, whose result holds only the command, may have (ADR-0455).
        """
        data = result.data or {}
        output = _EXIT_CODE_LINE.sub("", result.output or "")
        output = output.replace("\r\n", "\n")  # Python's lines on Windows
        cut, code = bool(data.get("truncated")), data.get("exit_code")
        # A failed run verifies nothing — EXCEPT a usage refusal: an args-required script run
        # without arguments that prints its synopsis and exits nonzero has run and refused
        # CORRECTLY. Without this, the gate re-ran such a script to the attempt cap and bounced
        # the finish each time (measured 2026-08-25: drive-fetch.sh <file_id> — three identical
        # Usage exits). An explicit acceptance literal still demands a real green run.
        refusal = result.is_error and self.acceptance is None and _is_usage_refusal(output)
        broke_off = data.get("timed_out") or set(data) == {"command"}
        over = not data.get("background")  # else no file tells yet what the command did
        ended = _Ended(output, over and not cut, not result.is_error, over)
        found, line = self._steps(command, rest, ended)
        if not found or (result.is_error and code is None and not broke_off and not refusal):
            return
        for script in [*self._past, *self._scripts]:
            script.runs, script.doubts = [], []
        self._made, self._lost = [], []
        self._apart = {}
        before = self._now

        @functools.cache  # once for all its steps
        def in_line(base: str) -> tuple[set[str], bool]:
            names, fits = _names_in(line, base)
            return names, fits or _may_be_put_together(line, base)

        def named(base: str) -> set[str] | None:
            (names, fits), (others, fit) = in_line(base), _names_in(command, base)
            return None if fits or fit else (names | others) or None

        @functools.cache
        def moved() -> set[str]:
            return _moved_before(command)

        @functools.cache
        def folders() -> set[str | None]:
            return self._folders([step for step, _ in found])

        steps = [*(step for step, _ in found), *rest]
        only_git, gits = self._where_only_git(steps), [_git_moves(step) for step in steps]
        moves = bool(self._gits) or any(gits)
        ends = {
            self._at(path, step.folder): at
            for at, step in enumerate(steps if moves else ())
            for path, _ in _writes(step)
        }
        for at, (step, ours) in enumerate(found):
            self._now += 1
            if step.words[0] == "mkdir":
                self._made += [self._at(word, step.folder) for word in step.words[1:]]
            if _git_keeps(step):
                self._kept_at = self._now
            removed = {self._at(name, step.folder) or name for name in _removed_by(step)}
            for script in self._scripts if removed else ():
                if _is_among(removed, script.path):
                    script.removed_at = self._now
            for path, source in _writes(step):
                folder, sure, text = step.folder, not result.is_error, _content(step)
                if not self._may_be_in(folder):  # a `cd` before it may have failed
                    says = None if text is None else _digest_of(text)
                    since = self._looked_at if source is None else self._since
                    there = self._written_in(folders(), path, says, since) if over else None
                    folder = folder if over and there is None else there
                new = ours and (source in (None, path) or path in moved())
                by = _program(step.words[step.words[:2] == ["git", "mv"]])
                files = only_git.get(at, ())
                back = files is None or self._at(path, folder) in files
                self._write(
                    path, folder, source, text, sure=sure, ours=new, over=over, by=by, back=back
                )
                self._writers.append((self._now, "name", self._at(path, folder)))
            behind = [*filter(None, gits[at + 1 :])] if self._gits else []
            later = {path for path, i in ends.items() if i > at} if self._gits else set()
            away = self._away(behind, later, over=over)
            self._note_a_run(step, in_line, over=over, away=away)
            if gits[at]:
                self._gits = [] if gits[at] == "back" else [*self._gits, gits[at]]
        ran = [step for step, _ in found]
        self._follow(ran, line, before, named)
        self._now += 1  # when it was over, or left to itself
        if not over:
            stands = "is in the background"
        elif code is None:
            stands = "was cut off" if result.is_error else "ended"
        else:
            stands = f"ended with exit code {code}"
        said = (without_texts(command).strip(), stands)
        scripts = [*self._past, *self._scripts]
        by_name = _named_in_a_run(command, {_basename_any(script.path) for script in scripts})
        runs = [
            _Run(
                script,
                script.runs,
                script.doubts,
                script.ran,
                at=script.surely_at - before,
                before=_basename_any(script.path) in by_name and not script.renamed,
            )
            for script in scripts
            if script.runs or script.doubts
        ]
        # The usage text may be that of another script: `{ ./a.sh & }; ./b.sh`.
        refused = {
            run.script
            for run in (runs if refusal else ())
            if any(step.sure and _counts(step, output, run.before) for step in run.steps)
        }
        for script in scripts:
            tried = [*script.runs, *script.doubts]
            if tried and not _never_started(tried, command, output, code):
                script.ran = said
                script.failed, script.asked = result.is_error, False
                script.refuted |= result.is_error
                if script in refused:
                    script.verified_at = self._now
        self._scripts = [
            script
            for script in self._scripts
            if script not in self._lost
            or (script.ran and script.ran_at and self._may_be_there(script.path))
        ]
        tested_at = self._tested_at if self._tested_at > before else 0
        written = [script for script in self._scripts if script.born > before]
        sent = _Sent(command, said, before, self._looked_at, ran, tested_at, runs, written)
        if not result.is_error or refusal:
            passed = not result.is_error
            self._count_as_before(sent, output, named, over=over, passed=passed)
        if not over:
            # Answered before the command ended: judged when the turn wants to (ADR-0455).
            self._background[str(data.get("task_id"))] = sent
            return
        self._find(sent)
        if not result.is_error:
            self._credit(sent, output, cut=cut)
        for script in self._past:
            self._share(script)

    def _where_only_git(self, steps: list[Step]) -> dict[int, set[str | None] | None]:
        """Behind which of the ``steps`` git had the last word on a file, and nobody else another
        one: on any file, or on these scripts, which only ran there themselves."""
        behind: dict[int, set[str | None] | None] = {}
        files: set[str | None] | None = None
        for at, step in reversed([*enumerate(steps)]):
            changer = _may_change(step)
            if changer == "git":
                behind[at] = files
            elif changer:
                ran = {self._at(name, step.folder) for name in _run_by(step.words, step.reads)[0]}
                files = ran if files is None else files & ran
                if not (behind and files):
                    break
            if behind:
                behind[at] = files
        return behind

    def _away(
        self, behind: list[str], later: set[str | None], *, over: bool
    ) -> dict[_Script, bool]:
        """The scripts that may have had another text during a step which git took them away before,
        and whether that is certain: ``git stash && pytest && git stash pop``. ``behind`` has what
        git does behind the step (:func:`_git_moves`), and ``later`` the files that are written
        there. For ``over`` see :meth:`_meant`.

        It shows by a file that was written anew, and surely if it holds the same text again."""
        away: dict[_Script, bool] = {}
        back = bool(behind) and behind[0] != "away"
        for script in self._scripts if self._gits else ():
            if not back and script.path not in later:
                continue
            if not (over and script.stamp):  # nobody knows whether git wrote it
                if "away" in self._gits:
                    away[script] = False
            elif script.stamp != _stamp(script.path):
                pair = self._gits == ["away"] and behind == ["back"]
                away[script] = pair and script.text == self._digest(script.path)
        return away

    def _note_a_run(
        self,
        step: Step,
        in_line: Callable[[str], tuple[set[str], bool]],
        *,
        over: bool,
        away: dict[_Script, bool],
    ) -> None:
        """Mark the scripts that ``step`` runs or may run. ``in_line`` asks :func:`_names_in` of its
        command, with the text of the scripts that it runs. For ``over`` see :meth:`_meant`, and
        :meth:`_away` for those that are ``away``."""
        if _is_a_suite(step.words):
            if away:
                self._apart[None] = self._now
            else:
                self._tested_at = self._now
        changer = _may_change(step)
        if changer == "formatter":
            self._formatted_at = self._now
        elif changer == "git":
            self._put_back_at = self._now
        elif changer:
            self._stirred_at = self._now
        if by := _git_moves(step) or ("program" if changer == "program" else ""):
            self._writers.append((self._now, by, None))
        bare = _handed_on(step.words) == step.words
        for name in _run_by(step.words, step.reads)[0]:
            named = self._meant(name, step.folder, sure=True, over=over)
            copies = [] if named else self._copied(name, step.folder)
            there = named or copies
            # Where it is not there, only an exit status of its own tells that something ran, and
            # not that it was this script if it was named from the folder that the shell is in.
            meant = there or self._meant(name, step.folder)
            seen = there or (
                step.proven and not (bare and name in step.words and not os.path.isabs(name))
            )
            for script in meant:
                if away.get(script):
                    self._apart[script] = self._now
                    continue
                script.ran_at = self._now
                if seen and (copies or len(meant) == 1) and script not in away:
                    script.runs.append(step)
                    script.surely_at = self._now
                    if _is_named_behind_its_run(step, _basename_any(script.path)):
                        script.named_at = self._now
                else:
                    script.doubts.append(step)
            if not meant and (older := self._older_one(name, step.folder)):
                older.ran_at = older.surely_at = self._now
                older.runs.append(step)
                for script in self._aside() if older.text is None else ():
                    if _basename_any(script.path) == _basename_any(name):
                        script.ran_at = self._now  # as far as anybody can tell: see _look_again
                        script.doubts.append(step)
        if changer == "program" and self._put_back_at > self._started_at:
            texts = [_read(self._at(name, step.folder) or "") for name in _run_by(step.words)[0]]
            text = "\n".join([*step.words, step.reads, *filter(None, texts)])
            for script in self._scripts:
                if script.ran_at < self._now and _names_in(text, _basename_any(script.path))[0]:
                    script.named_at = self._now
        words = _handed_on(step.words)
        for script in self._scripts if words and not _is_a_handler(_tool(words)) else ():
            # What a step prints into a file is there once the step is over: it has not run that.
            earlier = max(script.born, script.ran_at) < self._now and not away.get(script)
            if earlier and self._may_run(step, words, script, in_line):
                script.ran_at = self._now
                script.doubts.append(step)

    def _follow(
        self, found: list[Step], line: str, before: int, named: Callable[[str], set[str] | None]
    ) -> None:
        """Mark the scripts that the steps ``found`` may run by another name, or out of a variable,
        a pipe or a file that the command writes (:func:`_may_have_run`). The first step ran at
        ``before`` + 1. ``named`` has the names by which the command may mean a script, or None."""
        bases = {_basename_any(script.path) for script in self._scripts}
        last = _may_have_run(found, line, bases)

        @functools.cache
        def others(program: str, since: int) -> tuple[list[Step], dict[str, int]]:
            steps = [step for step in found[since:] if step.words[0] != program]
            return steps, _may_have_run(steps, line, bases)

        for script in self._scripts:
            at = last.get(base := _basename_any(script.path), -1)
            later = before + 1 + at > max(script.born, script.ran_at, self._apart.get(script, 0))
            if at >= 0 and later and self._is_named(script, named, found):
                script.ran_at = before + 1 + at
                script.doubts.append(found[at])
            # Behind `python3 a*.py` a program that is not there does not mean that nothing ran.
            programs = {step.words[0] for step in (*script.runs, *script.doubts)}
            if len(programs) == 1 and _is_missing(*programs):
                steps, last_one = others(*programs, max(script.born - before, 0))
                if base in last_one and self._is_named(script, named, steps):
                    script.doubts.append(steps[last_one[base]])

    def _is_named(
        self, script: _Script, named: Callable[[str], set[str] | None], found: list[Step]
    ) -> bool:
        """Whether the steps ``found`` may mean ``script``: by a pattern, say (``named`` has no name
        then), or by a name that is no other file where the step runs that has it."""
        base = _basename_any(script.path)
        if (names := named(base)) is None:
            return True
        by_step = [
            (step, _names_in(" ".join([*step.words, step.reads]), base)[0]) for step in found
        ]
        if not any(own for _, own in by_step):
            by_step = [(step, names) for step in found]
        return any(
            script in self._meant(name, step.folder) for step, own in by_step for name in own
        )

    def _count_as_before(
        self,
        sent: _Sent,
        output: str,
        named: Callable[[str], set[str] | None],
        *,
        over: bool,
        passed: bool,
    ) -> None:
        """Note what the gate took for run before ADR-0455 in a command that ended without an error,
        or (not ``over``) that was sent to the background.

        That proves nothing here. But whatever way a command has of starting a script, the harness
        repeats no run that it did not repeat then: the model is asked about each script that this
        rule alone has seen. A suite that ``passed`` for that rule may have run them all. If it now
        shows no verdict, its Python test files are left to the harness: they are made to be run
        again, and they tell how the suite stands.
        """
        if self.acceptance is None or self.acceptance in output:
            names = {_basename_any(script.path) for script in self._scripts}
            seen = _named_in_a_run(sent.command, names, first=True)
            for script in self._scripts:
                behind = sent.steps[max(script.born - sent.began_at, 0) :]
                if (
                    script.ran is None
                    and script not in self._apart
                    and _basename_any(script.path) in seen
                    and not _only_handles(behind)
                    and self._is_named(script, named, behind)
                ):
                    script.ran = sent.said
                    sent.runs.append(_Run(script, [], [], None, at=0, before=True))
        passed = passed and self.acceptance is None and not _only_handles(sent.steps)
        passed = passed and (sent.tested_at > 0 or None not in self._apart)
        if passed and _passed_before(sent.command, output):
            self._spared_at = sent.tested_at or self._now
            self._suites.setdefault(self._spared_at, False)
            self._spares_tests = not over or _SUITE_FAILED.search(output) is not None

    def _steps(
        self, command: str, rest: list[Step], ended: _Ended
    ) -> tuple[list[tuple[Step, bool]], str]:
        """The commands of ``command``, and behind one that runs a shell script or a task those of
        that, each with whether the turn wrote it. Then the text of all of them. Of any other script
        that starts programs it reads what stands in quotes, which may be the name of one. ``rest``
        came after ``command``, which ``ended`` like that."""
        found: list[tuple[Step, bool]] = []
        room = MOST_ADDED
        lines: list[str] = []
        known: dict[str, list[str] | None] = {}  # the values of the variables by now

        cds: collections.Counter[str] = collections.Counter()  # into folders that are not there

        @functools.cache
        def complaints(program: str, of: str = "") -> int:
            """How often ``program`` says in the output that something is wrong with ``of``."""
            lines = re.findall(rf"(?i)\b(?:{program}) ?:(.*)", ended.output)
            name = re.compile(rf"(?<![\w.-]){re.escape(of)}(?![\w.-])" if of else "")
            return sum(name.search(line) is not None for line in lines)

        def failed(step: Step) -> bool:
            """Whether the output says so. A ``cd`` led to a folder that is not there then, and if
            nobody hears what it says, to one that never was."""
            if (program := _program(step.words[0]).lower()) not in CDS:
                return complaints(re.escape(program)) > 0
            to = folder_behind(step)
            place = None if to is None else self._at(to, "")
            if place is not None and os.path.isdir(place):
                return False
            if "/dev/null" in step.writes:
                return ended.over and place is not None and self._never_was(place)
            cds[name := _basename_any(place or step.words[-1])] += 1
            return place is not None and complaints("|".join(CDS), name) > 0

        given = steps(command, self._root or "", failed)
        if any(0 < complaints("|".join(CDS), name) < times for name, times in cds.items()):
            given = steps(command, self._root or "")  # nobody knows which of them failed
        given += rest
        said: dict[str | None, str | None] = {}  # what the command wrote into a file by now
        tasks: list[Ran] = []

        def text_of(place: str, at: int) -> str | None:
            """What the script holds that is run now. The command may never have got as far as to
            write what it says (``false && cat > a.sh <<E``), or write it anew later."""
            text, now = said.get(place), _read(place)
            same = text is None or now is None or _digest_of(text) == _digest_of(now)
            if text is None or now is None or same or not ended.over:
                return text or now
            later = [
                _digest_of(_content(step) or "")
                for step in given[at:]
                for path, _ in _writes(step)
                if self._at(path, step.folder) == place
            ]
            return text if _digest_of(now) in later else now

        @functools.cache
        def named_in(text: str) -> set[str]:
            """The turn's scripts that ``text`` names."""
            names = {_basename_any(script.path) for script in self._scripts}
            return {word for name in names for word in _names_in(text, name)[0]}

        def read(text: str) -> None:
            if text not in lines:
                lines.append(text)
                _learn(known, text)

        def add(
            step: Step, ours: bool, within: tuple[str, ...], at: int, quiet: bool = False
        ) -> None:
            nonlocal room
            step = step._replace(words=_in_braces(step.words))
            inner: list[tuple[Step, bool]] = []
            written = [self._at(path, step.folder) for path, _ in _writes(step)]
            said.update(dict.fromkeys(written, printed(step) or None))
            if not written:  # `bash <<E`, `cat <<E | bash`
                read(step.reads)
            code, behind = _given_code(_handed_on(step.words) or step.words, step.reads)
            starts = _starting(code)
            unread: list[tuple[Step, bool]] = []
            for name in _run_by(step.words)[0]:
                place = self._at(name, step.folder)
                if place is None or place in within or (text := text_of(place, at)) is None:
                    continue
                if len(within) >= 5 or room <= 0:  # it may run what it names
                    unread += [(Step([name], "open", step.folder), ours) for name in named_in(text)]
                    continue
                within = (*within, place)
                if _is_for_a_shell(step, place, text):
                    own = any(_same_file(script.path, place) for script in self._scripts)
                    read(text)
                    inner += [(one, own) for one in run_by_a_step(step, text)]
                    room -= len(inner)
                else:
                    starts = _starting(text)
                    in_quotes = _QUOTED.findall("\n".join(starts))
                    step = step._replace(reads=" ".join([step.reads, *in_quotes]))
            holds = functools.partial(text_of, at=at)
            # A task may start others, or itself.
            if len(tasks) < 50 and (task := self._task(step, ended, holds, quiet=quiet)):
                tasks.append(task)
                quiet = quiet or task.quiet
                for text, surely in task.commands:
                    read(text)
                    # It is only sure of a lost exit status if the runner tells that all went well.
                    status = ("proven" if step.lost else step.status) if surely else "open"
                    shell = step._replace(words=["sh"], folder=task.folder, status=status)
                    inner += [(one, False) for one in run_by_a_step(shell, text)]
                room -= len(inner)
            found.extend([(step, ours), *unread])
            if starts:  # what it is given may be what it starts: `python drive.py *.py`
                names = [word for word in behind if set(".$*?[") & set(word)]
                inner += [(Step([name], "open", step.folder), ours) for name in names]
            if not (_is_a_handler(_tool(step.words)) or _is_a_suite(step.words)):
                for words in _filled(step.words, known, min(room, _MOST_VALUES)):
                    inner.append((step._replace(words=words, status="open"), ours))
                    room -= 1
            for one, own in inner:
                add(one, own, within, at, quiet)

        read(without_texts(command))
        for i, step in enumerate(given[: len(given) - len(rest)]):
            add(step, True, (), i + 1)
        return found, "\n".join(lines)

    def _task(
        self, step: Step, ended: _Ended, holds: Callable[[str], str | None], *, quiet: bool
    ) -> Ran | None:
        """What ``step`` ran if it starts a task: ``make x``. If it does so in a ``quiet`` one, it
        prints no command. Tests that it runs by their name, ``npm test``, are the suite, whatever
        that is."""
        folder, words = step.folder, _handed_on(step.words)
        if folder is None or not words or _is_a_suite(words) or not runs_tasks(_program(words[0])):
            return None

        def text_of(path: str) -> str | None:
            place = self._at(path, folder)
            text = None if place is None else holds(place)
            return "" if text is None and place and os.path.exists(place) else text

        words = [_program(words[0]), *words[1:]]
        known = step.status in ("proven", "told")
        shown = ended.whole and not quiet and _is_shown(step, ended.output)
        ran = what_it_ran(words, ended.output, text_of, shown=shown, known=known, well=ended.well)
        if ran is None:
            return None
        where = posixpath.normpath(posixpath.join(folder, ran.folder))
        return ran._replace(folder="" if where == "." else where)

    def _at(self, path: str, folder: str | None) -> str | None:
        """Where ``path`` is for a command that runs in ``folder``, if that can be told."""
        path = _native(path)
        if self._root is None or _UNREAD.search(path):
            return None
        if folder is None and not os.path.isabs(path):
            return None
        place = os.path.join(_native(folder or ""), path)
        if "\0" in place or (os.name == "nt" and place.startswith("/")):
            return None  # no path, or Git Bash's `/tmp`
        return os.path.normpath(os.path.join(self._root, place))

    def _meant(
        self, name: str, folder: str | None, *, sure: bool = False, over: bool = True
    ) -> list[_Script]:
        """The written scripts that ``name`` may be for a command that runs in ``folder``. It is not
        ``sure`` that the command runs there, for ``uv run --directory`` say. While it is not
        ``over`` a file may be missing that it makes itself."""
        base = _basename_any(name)
        alike = [s for s in self._scripts if _basename_any(s.path) == base]
        place = self._at(name, folder) if alike else None
        if place is not None:
            for script in alike:
                if os.path.isabs(script.path) and _same_file(script.path, place):
                    return [script]
            if sure or os.path.exists(place):
                # Another file of that name, unless nobody knows where the script is.
                new = self._is_new(place) or not (over or os.path.exists(place))
                alike = [s for s in alike if not os.path.isabs(s.path) and new]
        return [script for script in alike if _may_be(name, script.path)]

    def _copied(self, name: str, folder: str | None) -> list[_Script]:
        """The written scripts whose text the file ``name`` holds, if it does the same there:
        ``cp a.sh b; bash b``."""
        if (place := self._at(name, folder)) is None or (text := self._digest(place)) is None:
            return []
        alike = [script for script in self._scripts if script.text == text]
        return [script for script in alike if self._works_alike(script.path, place)]

    def _older_one(self, name: str, folder: str | None) -> _Script | None:
        """The file ``name`` as a script, if the turn has not written it. The text of one that is
        gone by now is that of its new name: ``./old.sh; mv old.sh b.sh`` (:meth:`_write`)."""
        place = self._at(name, folder)
        if place is None:
            return None
        if _basename_any(name) == name and not (_is_runnable_target(name) or os.path.isfile(place)):
            return None  # `ls`
        # If the command may have written it itself, nobody knows which text ran.
        text = None if _when(place) >= self._looked_at else self._digest(place)
        if text is None and (aside := [s for s in self._aside() if s.path == place]):
            return aside[0]  # `git checkout side && python a.py; git checkout main`
        for script in self._past:
            if script.path == place and not script.born and script.text == text:
                return script
        self._past.append(_Script(place, text, None, 0))
        return self._past[-1]

    def _may_be_in(self, folder: str | None) -> bool:
        """Whether a command can have run in ``folder``: it is there, or the command makes it."""
        place = None if folder is None else self._at(folder, "")
        if place is None:
            return folder is not None
        return os.path.isdir(place) or self._is_made(place)

    def _folders(self, found: list[Step]) -> set[str | None]:
        """Where the shell may have been that ran ``found``, for each of its ``cd`` may have failed
        without a word. With None if that is not all: ``cd "$X"``, or a ``cd`` in a loop."""
        been: set[str | None] = {self._root}
        for step in found:
            been |= {step.folder} - {None}
            if _program(step.words[0]) in CDS:
                to = {folder_behind(step._replace(folder=one)) for one in been if one is not None}
                been |= {place for place in to if place is None or self._may_be_in(place)}
                if step.again or len(been) > 100:
                    return been | {None}
        return been

    def _never_was(self, place: str) -> bool:
        """Whether the folder ``place``, which is not there, was not there for the last command
        either: else the one around it would have changed since the gate last looked."""
        while place != (around := os.path.dirname(place)):
            if os.path.isdir(around):
                return _when(around) < self._looked_at
            place = around
        return False

    def _written_in(
        self, folders: set[str | None], path: str, says: str | None, since: float
    ) -> str | None:
        """In which of ``folders`` a command has written ``path``, where nobody can tell from its
        words: ``x && cd a; cat > b.py``. There it holds what the words say (``says``), or it was
        written ``since`` then if they say nothing. None if that is so in none of them."""
        places = {folder: self._at(path, folder) for folder in folders}
        there = {
            folder: _when(place)
            for folder, place in places.items()
            if _when(place) >= (since if says is None else self._since)
            and says in (None, self._digest(place))
        }
        return max(there, key=lambda folder: there[folder], default=None)

    def _find(self, sent: _Sent) -> None:
        """Look for what a command wrote that is over, where it is not in the folder that the words
        led to: a ``cd`` may have failed, and what is there be older. If it is nowhere, it never
        came to be written."""
        unseen = [script for script in sent.writes if script.text is None]
        folders = self._folders(sent.steps) if unseen else set()
        for script in unseen:
            step = sent.steps[script.born - sent.began_at - 1]
            for path, source in _writes(step):
                # Else only its name is known because it was moved: `mv a.py "$D"`.
                doubted = script.path == path and not self._may_be_in(step.folder)
                if doubted or script.path == self._at(path, step.folder):
                    since = sent.looked_at if source is None else self._since
                    there = self._written_in({step.folder}, path, script.says, since)
                    if there is None:
                        there = self._written_in(folders, path, script.says, since)
                    places = [self._at(path, folder) for folder in folders]
                    nowhere = [p for p in places if p and self._digest(p) is None]
                    gone = self._digest(script.path) is None
                    if gone and there is None and None not in folders and nowhere:
                        script.path = min(nowhere)
                    else:
                        script.path = self._at(path, there) or script.path

    def _write(
        self,
        path: str,
        folder: str | None,
        source: str | None = None,
        text: str | None = None,
        *,
        sure: bool = True,
        ours: bool = True,
        over: bool = True,
        by: str = "",
        back: bool = False,
    ) -> None:
        """Note that a tool, or a command in ``folder``, wrote ``path``: a new ``text``, whose runs
        are still to come, or that of the script ``source`` in a new place. ``by`` is its program.

        It is not ``sure`` that a command which failed got as far, and while it is not ``over`` the
        file does not tell. What is not ``ours``, a script that the turn did not write wrote it say,
        is new to the gate only if it is, or was, a script of the turn. If a copy holds another text
        by now, git may have put that ``back`` behind it.
        """
        origin = self._meant(source, folder) if source is not None else []
        origin = [script for script in origin if not script.lent]
        place = self._at(path, folder)
        if source is not None and place is not None and self._is_a_folder(place, path):
            place = os.path.join(place, _basename_any(source)) if origin else None
        # A target that still holds a shell expansion (`"$S/x.sh"`, `$(pwd)/x.py`, a backtick)
        # names a path only the MODEL's shell resolved. The harness re-runs a pending target in a
        # fresh shell where `S` is unset, gets `/x.sh`, and reports a failure the model never
        # caused (ADR-0246). Arming nothing here is ADR-0140's own safe direction for a write it
        # cannot follow. If it was a script that the gate holds, _look_again sees the new text.
        if _UNREAD.search(path) or not _is_runnable_target(place or path):
            gone = origin and not (over and os.path.exists(origin[0].path))
            if gone and by == "mv" and place is None:  # `mv a.py "$D"`: only its name is known now
                name = _basename_any(path)
                known = _is_runnable_target(name) and not _UNREAD.search(name)
                origin[0].path = name if known else _basename_any(origin[0].path)
                self._lost = [script for script in self._lost if script is not origin[0]]
            return
        before = self._meant(place or path, folder, sure=True)
        now = self._digest(place) if over else None
        says = None if text is None else _digest_of(text)
        same = bool(before and now) and now in (before[0].text, before[0].says)
        if source is not None and not same and _when(place) < self._looked_at:  # `mv` keeps a date
            for script in self._past:
                gone = script.text is None and not script.born
                if gone and script.path == self._at(source, folder):
                    script.text = now
        if not (ours or before) and (not origin or (now and not self._is_new(place))):
            return  # `git mv a.py old.py` may have failed
        if not before and source == path and place is not None and _read(place):
            return  # `touch` gives a file no text, and the turn has written none into this one
        if not sure and (now is None or not (before or self._is_new(place))):
            if now is None and not before and (origin or source is None):
                # `cat > a.py <<E` and `mv a.py out/`, before something failed.
                lost = _Script(place or path, None, says, self._now)
                self._lost.append(
                    _copy_of(origin[0], lost.path, None, self._now) if origin else lost
                )
                self._scripts.append(self._lost[-1])
            return
        holds = says  # ...if the command got as far as that
        if len(origin) == 1 and source != path:
            holds = origin[0].text or origin[0].says
        if not before and self._was_there(place, now, holds):
            return
        touched = before == origin and self._root is not None
        if before and (touched or same):
            if sure and before[0].unseen:  # like a new text it needs a run that somebody sees
                before[0].verified_at = 0
            return  # it left the text as it was
        # By now other calls of the iteration may have changed the file again.
        new = _Script(place or path, now if says == now else None, says, self._now)
        # If a program changed the script as well, that was before these runs of it or after them.
        ran = [step for script in origin for step in (*script.runs, *script.doubts)]
        if not over:
            new.was = next(iter(before), None)
            new.says = holds
            new.doubts = ran
        elif len(origin) == 1 and self._root is not None:
            if back:  # what is there now is git's: _look_again sees to that
                now = holds or now
            if not self._works_alike(origin[0].path, new.path):
                pass
            elif now in (origin[0].text or now, origin[0].says):
                new = _copy_of(origin[0], new.path, now, self._now)
                self._goes_on_in(origin[0], new)
            else:
                new.doubts = ran
            # `mv`. If nobody sees what came of it (`mv a.py b.py && rm b.py`), _look_again decides.
            if (now or place is None) and not os.path.exists(origin[0].path):
                before = [*before, *origin]
        new.renamed = bool(origin)
        if by == "sed" and not before:  # it may have changed nothing: then this text has run
            new.doubts = [s for old in self._past for s in old.runs if old.path == place]
        elif source is not None and not origin:
            # `cp old.py a.py && rm old.py`, `touch old.py && mv old.py a.py`: nobody can read now
            # what ran, nor whether it is what is there.
            places = {self._at(source, folder), place}
            for old in self._past:
                if old.path in places and old.text is None and not os.path.exists(old.path):
                    new.doubts, new.ran, new.ran_at = [*old.runs], old.ran, old.ran_at
        if not (sure or before or origin) and (by == "sed" or source is not None):
            self._lost.append(new)
        self._take(new, before)

    def _is_a_folder(self, place: str, path: str) -> bool:
        """Whether ``place``, which a command calls ``path``, is a folder, or will be."""
        return os.path.isdir(place) or path.endswith(("/", "\\")) or self._is_made(place)

    def _is_made(self, place: str) -> bool:
        """Whether the command makes the folder ``place``: ``mkdir -p a/b`` makes ``a`` too."""
        return any(f"{made}{os.sep}".startswith(f"{place}{os.sep}") for made in self._made)

    def _works_alike(self, old: str, new: str) -> bool:
        """Whether a script that was copied or moved from ``old`` to ``new`` does the same there."""
        folder, text = os.path.dirname(old), _read(new)
        if text is None or _is_a_test(old) != _is_a_test(new):
            return False
        return folder == os.path.dirname(new) or not (
            _KNOWS_ITS_PLACE.search(text)
            or any(
                os.path.exists(os.path.join(folder, name))
                for module in _IMPORTED_MODULES.findall(text)
                for name in (module.split(".")[0], module.split(".")[0] + ".py")
            )
        )

    def _take(self, new: _Script, before: list[_Script]) -> None:
        """Hold the script ``new`` in the place of those of ``before``."""
        self._let_go(before, self._now)
        self._scripts.append(new)

    def _let_go(self, scripts: Collection[_Script], at: int) -> None:
        """Hold the texts ``scripts`` no more, which were there until ``at``. They may come back, so
        what is known of them is kept."""
        for script in scripts:
            script.left_at = at
            if script.earlier is not None and script.ran_at >= at:  # what ran was the next text
                vars(script).update(vars(script.earlier), left_at=at)
        self._past += scripts
        self._scripts = [script for script in self._scripts if script not in scripts]

    def _look_again(self, ended: Collection[_Sent] = ()) -> None:
        """Compare the scripts with their files, now that the calls of one iteration are through, or
        that the commands of ``ended`` are, which ran in the background.

        A command may change a script without saying so, another script say. What ran before that
        says nothing of the new text. A formatter is trusted to leave what the text does. What a
        command in the background writes may be half there: that is looked at when it has ended.
        """
        if not ended and any(
            s.text is None or s.text != self._digest(s.path) for s in self._scripts
        ):
            ended = self._judge_background()
        since = min([self._started_at, *(sent.began_at for sent in ended)])
        stirred = self._stirred_at > since
        # Not so where a program has to show an output: then the file has to, whoever wrote it.
        put_back = self._put_back_at > since and self.acceptance is None
        changed_at = self._stirred_at if stirred else self._now
        wrote = [writer for writer in self._writers if writer[0] > since]
        if put_back:
            changed_at, moved, _ = [w for w in wrote if w[1] not in ("name", "program")][-1]
        # Behind `git commit -am x && git checkout main` it is not what the hook laid out.
        formatted = not stirred and self._formatted_at > (changed_at if put_back else since)

        def ran_too(old: _Script, new: _Script) -> None:
            """Note for ``new``, which came into the place of ``old``, the run of that, if the new
            text may have been there already. It surely was not before all that may have written
            the file, nor before a ``git stash pop``, unless git may have moved it earlier too."""
            first = since
            if put_back:
                no = ("name", "program") if moved == "back" else ()
                first = next(at for at, by, p in wrote if by not in no and p in (None, new.path))
            if old.ran_at <= first:
                return
            new.ran, new.ran_at, new.failed = old.ran, old.ran_at, old.failed
            new.refuted = old.failed
            own = old.verified_at >= old.surely_at >= changed_at > since
            if own and old.surely_at > old.named_at:
                new.verified_at = old.verified_at

        for sent in ended:
            self._find(sent)
        unfinished = {script for sent in self._background.values() for script in sent.writes}
        held = {script.path for script in self._scripts}
        for path in dict.fromkeys(old.path for old in self._past if old.born):
            back = _Script(path, self._digest(path), None, changed_at)
            back.was = self._known(back) if path not in held else None
            if back.was is not None:  # `git stash -u`, and later `git stash pop`
                for older in [s for s in self._past if s.path == path and not s.born]:
                    ran_too(older, back)  # as one that the turn did not write
                self._scripts.append(back)
                self._go_on(back)
        for script in list(self._scripts):
            if script.text is None and script not in unfinished:
                script.text = self._digest(script.path)
                if (
                    script.was is None
                    and any(script in sent.writes for sent in ended)
                    and self._was_there(script.path, script.text, script.says)
                ):
                    self._scripts.remove(script)
                self._go_on(script)
        for script in list(self._scripts):
            if script.text is None and script in unfinished:
                continue
            text = self._digest(script.path)
            if text is None:
                seen = script.text is not None or since < script.born < self._now
                if seen and self._is_gone(script):
                    self._share(script)
                    # What git has was not removed, and nobody may have run it yet (`_aside`).
                    kept = script.kept or self._kept_at > script.born
                    removed = script.removed_at > since
                    self._let_go([script], changed_at)
                    script.kept = kept and not removed
                continue
            if script.text in (None, text) or formatted:
                script.text = text
                continue
            at = max(changed_at, script.named_at)
            new = _Script(script.path, text, None, at, renamed=script.renamed, was=script)
            if put_back and at == changed_at and self._known(new) is None:
                new = replace(script, text=text, says=None, lent=True)
                self._goes_on_in(script, new)
            else:
                ran_too(script, new)
            self._let_go([script], at)
            self._scripts.append(new)
            self._go_on(new)
        last = {path: at for at, _, path in wrote}
        texts = {script.text or script.says for script in self._aside()}
        for old in self._past if texts else ():  # `git worktree add ../b side && python ../b/a.py`
            unread = old.text is None and not old.born and old.ran_at > since
            if unread and old.ran_at >= max(last.get(None, 0), last.get(old.path, 0)):
                now = self._digest(old.path)
                old.text = now if now in texts else None
        ran = [run.script for sent in ended for run in sent.runs]
        for script in [*ran, *self._past, *self._scripts]:
            self._share(script)

    def _known(self, script: _Script) -> _Script | None:
        """What is known of the text of ``script`` from when the turn had it there before."""
        alike = (s for s in reversed(self._past) if s.born and s.path == script.path)
        text = script.text
        return next(
            (s for s in alike if not s.lent and text is not None and text == (s.text or s.says)),
            None,
        )

    def _go_on(self, script: _Script) -> None:
        """Let ``script`` go on from what is known of its text: ``git stash pop`` puts it back, or a
        command in the background never came to write another one. A suite that ran in between says
        nothing of it, and one before that nothing of what the turn writes again."""
        was, script.was = script.was, None
        old = self._known(script)
        if old is None:
            return
        if was is not None and any(old.born <= at < old.left_at for at in self._suites):
            script.born = old.born
        script.kept = old.kept
        if script.ran is None:
            script.ran, script.ran_at, script.surely_at = old.ran, old.ran_at, old.surely_at
            script.failed, script.refuted, script.asked = old.failed, old.refuted, old.asked
        # A run that failed undoes nothing that counted until then, and brings nothing back.
        if not (script.verified_at or (script.failed and not (was and was.verified_at))):
            script.verified_at, script.unseen = old.verified_at, old.unseen
        if old in self._alive:
            self._alive.add(script)
        for sent in self._background.values():
            sent.runs[:] = [
                run._replace(script=script) if run.script is old else run for run in sent.runs
            ]

    def _share(self, script: _Script) -> None:
        """Let what is known of the run of ``script`` count for its copies, of which nobody knows
        that they ran: ``cp a.sh b.sh; ./b.sh`` may have run either, and ran the text of both."""
        for copy in self._scripts if not script.lent else ():
            unknown = not (copy.surely_at or copy.verified_at) and script.surely_at >= copy.ran_at
            if (
                script.ran is not None
                and (copy.ran is None or unknown)
                and copy.text == (script.text or script.says) is not None
                and self._works_alike(script.path, copy.path)
            ):
                copy.ran, copy.ran_at, copy.failed = script.ran, script.ran_at, script.failed
                copy.refuted |= script.refuted
                copy.verified_at = 0 if script.unseen else script.verified_at
                self._goes_on_in(script, copy)

    def _goes_on_in(self, script: _Script, copy: _Script) -> None:
        """Let a run of ``script`` that is still in the background count for its ``copy`` too, if
        somebody sees how it ends."""
        for sent in self._background.values():
            if copy not in [run.script for run in sent.runs]:
                sent.runs.extend(
                    [
                        run._replace(script=copy, before=False)
                        for run in sent.runs
                        if run.script is script
                    ]
                )

    def _digest(self, path: str | None) -> str | None:
        """A digest of what a file holds, or None if it is not there."""
        if self._root is None or path is None or not os.path.isabs(path):
            return None
        text = _read(path)
        return None if text is None else _digest_of(text)

    def _is_gone(self, script: _Script) -> bool:
        """Whether there is nothing left to verify: the file is not there, and no run of it is known
        to have failed that nothing has made good. The same text in another place, or what came of
        that, answers for it: ``cp a.py old.py``. A copy that nobody saw may never have been made.
        """
        path = script.path
        if self._root is None or not os.path.isabs(path) or os.path.exists(path):
            return False
        if script.text is None:
            return script.ran_at <= script.born or not script.refuted
        held = {other.path for other in self._scripts if other is not script}
        alike = [s for s in (*self._past, *self._scripts) if s.text == script.text]
        return not script.refuted or any(other.path in held for other in alike)

    def _may_be_there(self, path: str) -> bool:
        """Whether ``path`` is a file, or nobody knows in which folder it is."""
        return self._digest(path) is not None or not (self._root is None or os.path.isabs(path))

    def _is_new(self, path: str | None) -> bool:
        """Whether ``path`` was written in this turn."""
        return _when(path) >= self._since

    def _was_there(self, path: str | None, now: str | None, says: str | None) -> bool:
        """Whether a command never got as far as to write what it ``says``, for the file holds
        another text and is older than the turn: ``[ -f a.py ] || cat > a.py <<E``, or
        ``cp -n b.py a.py``."""
        return now is not None and says not in (None, now) and not self._is_new(path)

    def _may_run(
        self,
        step: Step,
        words: list[str],
        script: _Script,
        in_line: Callable[[str], tuple[set[str], bool]],
    ) -> bool:
        """Whether ``step`` may run ``script`` although it does not say so: in doubt, it does
        (ADR-0455). ``words`` are those of the step that some program in front only hands on.

        Any program that names it may, unless it is known to run nothing that it names: also by a
        name that it puts together, ``step$i.py`` say. So may one of which nobody can tell what it
        is, or what it is given to run, or that gets it by a pipe or ``xargs``: then the name may
        stand anywhere in the command (:meth:`_note_a_run`).
        """

        def may_be_any(word: str) -> bool:
            """``$f``, but not ``step$i.py``."""
            return _is_unsaid(word) and not _is_runnable_target(word)

        text = " ".join([*step.words, step.reads])
        unsaid = " ".join([*filter(_is_unsaid, step.words), step.reads])
        program, base = _program(words[0]), _basename_any(script.path)
        anywhere = _program(step.words[0]) == "xargs" or may_be_any(program)
        if program in _LANGUAGES:
            options, behind = _behind_options(words[1:], program)
            given = "".join(behind[:1])
            if _checks_only(program, options) or not _ASK_ABOUT_IT.isdisjoint(options):
                return False
            code, _ = _given_code(words, step.reads)
            if code and not code.startswith("$"):
                text = unsaid = " ".join(_starting(code))
            elif options[-1:] not in (["-c"], ["-m"]) and (
                may_be_any(given) or not (given or step.reads)
            ):
                anywhere = True
                if program in _INTERPRETER_BY_EXT[os.path.splitext(script.path)[1].lower()]:
                    return True
        names = _names_in(text, base)[0] | (in_line(base)[0] if anywhere else set())
        if any(script in self._meant(name, step.folder, sure=True) for name in names):
            return True
        return _may_be_put_together(unsaid, base) or (anywhere and in_line(base)[1])

    def _judge_background(self) -> list[_Sent]:
        """Ask how each command sent to the background stands, and return those that have ended.

        One that still runs is no failure, a server say, so it holds nothing back while it runs.
        One that ended by itself counts by its exit code, like any other. What cannot be told (the
        model stopped it, or the task table does not know it) counts as it did before ADR-0455.
        """
        self._alive = set()
        self._suite_alive = False
        ended = []
        for task_id, sent in list(self._background.items()):
            seen = self._background_run(task_id) if self._background_run is not None else None
            status, code, output = seen or ("unknown", None, "")
            output, cut = output.replace("\r\n", "\n"), _LEFT_OUT.match(output) is not None
            if status == "running":
                if self.acceptance is None or self.acceptance in output:
                    self._alive |= {
                        run.script
                        for run in sent.runs
                        if any(
                            step.sure and _counts(step, output, run.before, over=False)
                            for step in run.steps
                        )
                    }
                self._suite_alive |= self._was_seen(sent.tested_at) and self._suite_is_green(
                    sent, output, cut=cut, over=False
                )
                continue
            ended.append(self._background.pop(task_id))
            over = status == "completed"
            now = sent.said if code is None else (sent.said[0], f"ended with exit code {code}")
            for script, ran, doubts, earlier, *_ in sent.runs:
                never = _never_started([*ran, *doubts], sent.command, output, code)
                said = earlier if never else now
                failed = over and not never and code not in (0, None)
                if script.ran is sent.said:  # nothing ran it since
                    script.ran, script.failed = said, failed
                script.refuted |= failed
                for later in self._background.values():
                    later.runs[:] = [
                        run._replace(earlier=said)
                        if run.script is script and run.earlier is sent.said
                        else run
                        for run in later.runs
                    ]
            if not over or code == 0:
                self._credit(sent, output, cut=cut, over=over)
        return ended

    def _credit(self, sent: _Sent, output: str, *, cut: bool, over: bool = True) -> None:
        """Count a command that ended without an error. For ``cut`` and ``over`` see
        :func:`_counts`."""
        if self.acceptance is None or self.acceptance in output:
            for run in sent.runs:
                script = run.script
                worked = _worked(run, sent.steps, output, cut=cut, over=over)
                script.failed = not worked and (script.failed or worked is False)
                script.refuted = not worked and (script.refuted or script.failed)
                if worked:
                    ends = {step.status for step in run.steps if not _ends_well(step)}
                    if script.unseen or not script.verified_at:
                        script.unseen = ends.isdisjoint(("proven", "told"))
                    script.verified_at = self._now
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
        if self._suite_is_green(sent, output, cut=cut, over=over):
            self._green_at = max(self._green_at, sent.tested_at)
            self._suites[sent.tested_at] = True
            if not _suite_run_is_scoped(sent.steps) or self._selection_is_the_suite(sent.steps):
                self._unscoped_at = max(self._unscoped_at, sent.tested_at)

    def _suite_is_green(
        self, sent: _Sent, output: str, *, cut: bool = False, over: bool = True
    ) -> bool:
        """Whether ``sent`` shows that the tests pass with what was written before it."""
        return (
            self.acceptance is None
            and self.wrote_runnable
            and sent.tested_at > 0
            and _suite_run_is_green(sent.command, output, cut=cut, over=over, found=sent.steps)
        )

    def _selection_is_the_suite(self, command: str | list[Step]) -> bool:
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
        return self._suite_verified and not self._was_seen(self._unscoped_at)

    def needs_verification(self) -> bool:
        """True when the turn should not end yet: a runnable file written, not yet verified.

        Verification is satisfied by a per-target run OR a green test-runner run — see the
        :attr:`verified` property.
        """
        if ended := self._judge_background():
            self._look_again(ended)
        unfinished = self.wrote_runnable and not self.verified
        return self.enabled and (unfinished or bool(self._aside()))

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
        scripts = len(self._scripts) + len(self._aside())
        return self.nudges < max(self.attempt_cap, scripts) and (
            self._script_to_ask() is not None or not scripts
        )

    def pending_target(self) -> str | None:
        """The most-recently-written runnable script still needing verification, else None."""
        return next((script.path for script in self._unverified()), None)

    def unrun_target(self) -> str | None:
        """The newest written script that is neither verified nor run yet: the harness's to run."""
        spared = self._was_seen(self._spared_at)
        for script in self._unverified():
            place = script.path
            if spared and (self._spares_tests or not _is_a_test(place)):
                continue
            if script.ran is None and (self._root is None or self._digest(place) is not None):
                return place
        return None

    def already_ran(self, path: str) -> bool:
        """Whether ``path`` has run since it was last written, by whoever and however it ended.

        ADR-0455: a script may change files each time it runs (a one-time edit, an append), so the
        harness does not run one a second time. The model, which knows what it does, is asked.
        """
        return any(script.ran is not None for script in self._meant(path, ""))

    def _script_to_ask(self) -> _Script | None:
        """The newest unverified script the model still has something to be told about."""
        return next((script for script in self._unverified() if not script.asked), None)

    def _may_vouch(self, script: _Script) -> bool:
        """Whether the model's word can settle ``script``: its last command ended without an error.

        Not once it has failed as it now is: a later command may only have looked at it. And not
        where the turn demands an exact output, which only a run shows.
        """
        return (
            self.acceptance is None
            and not script.refuted
            and script.ran is not None
            and script.ran[1] in _ENDED_WELL
        )

    def _name(self, script: _Script) -> str:
        """The end of the script's path that no other script of the turn has."""
        parts = script.path.replace("\\", "/").split("/")
        others = [f"/{s.path}".replace("\\", "/") for s in self._scripts if s.path != script.path]
        ends = ["/".join(parts[at:]) for at in range(len(parts))][::-1]
        return next(
            (end for end in ends if not any(o.endswith(f"/{end}") for o in others)), ends[-1]
        )

    def take_answer(self, text: str) -> None:
        """Read the reply that wants to end the turn for the answer that :meth:`nudge` asks for.

        A script the model was asked about counts once the reply says, on a line of its own, that it
        worked and what shows it (ADR-0455). Any other reply leaves it unverified. That goes for the
        text that ran, so for a later copy too.
        """
        for script in self._unverified():
            if (
                script.asked
                and self._may_vouch(script)
                and _says_it_worked(text, self._name(script))
            ):
                script.verified_at, script.unseen = self._now, False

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
        scripts = [*self._scripts, *self._aside()]
        released = list(dict.fromkeys(script.path for script in scripts))
        self._released.extend(released)
        self._scripts, self._past = [], []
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
        script, aside = self._script_to_ask() or next(iter(self._unverified()), None), self._aside()
        alike: list[_Script] = []  # one command ran them all: one question is enough
        if script is not None and script.ran is not None:
            alike = [s for s in self._unverified() if s.ran == script.ran and not s.asked][::-1]
            for one in alike:
                one.asked = True
            script = next(iter(alike), script)
        elif script is not None and self._root is not None and self._digest(script.path) is None:
            # Nor can the harness find it: once is enough, for all that git took along.
            alike = [s for s in aside if s.ran is None][::-1] if script in aside else []
            for one in alike or [script]:
                one.asked = True
        hint = self._run_hint(script.path if script is not None else None)
        if script is not None and script.ran is not None:
            command, stands = script.ran
            how = "names" if _basename_any(script.path) in command else "may have run"
            if len(command) > 200:
                command = command[:200] + "..."
            asked = alike or [script]
            names = [self._name(one) for one in asked]
            if len(names) > 1:
                message = (
                    f"{_listed(names)} may have run, but nothing shows that they worked. The last "
                    f"command that {how} them was `{command}`, and it {stands}. Read what it "
                    "printed and decide for each: it failed, it did not start, or the exit code is "
                    "another command's. If one failed, fix the file. Then, and only if a second "
                    f"run of it is safe, run it by itself: for {names[0]}, {hint}. If a second run "
                    "would repeat a change, do not run it: check its result instead."
                )
            else:
                message = (
                    f"{names[0]} may have run, but nothing shows that it worked. The last command "
                    f"that {how} it was `{command}`, and it {stands}. Read what it printed and "
                    "decide: the script failed, it did not start, or the exit code is another "
                    "command's. If it failed, fix the file. Then, and only if a second run is "
                    f"safe, {hint}, with nothing after it. If a second run would repeat a change, "
                    "do not run it: check its result instead."
                )
            if vouched := [self._name(one) for one in asked if self._may_vouch(one)]:
                which = "If it did work" if len(names) == 1 else "For each that did work"
                message += (
                    f" {which}, say so in your answer, on a line of its own: "
                    f"`{vouched[0]} worked: yes, ` and then what shows it."
                )
        else:
            message = (
                "You created or edited a runnable script but have not run it successfully yet. "
                f"{hint} to verify it works; if it errors, fix "
                "the file and run it again. Do not finish until the program runs without error."
            )
        if names := [self._name(one) for one in alike if one in aside]:
            message += (
                f" Git may have {_listed(names)} in its stash or on another branch: bring that "
                "back before you run it."
            )
        if self.acceptance is not None:
            message += (
                f" The program must print `{self.acceptance}`; if it ran but did not "
                "produce that, fix it and run again."
            )
        return message
