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

import fnmatch
import functools
import hashlib
import importlib.util
import os
import posixpath
import re
import shlex
import shutil
import sys
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

from zakcode.agent.shell import (
    SHELLS,
    Step,
    behind_the_front,
    folder_behind,
    inside,
    printed,
    run_by_a_shell,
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


#: Programs and Python modules that run none of the files they name. These only read,
_READERS = frozenset(
    {
        *(":", "[", "[[", "ast", "awk", "bandit", "base64", "basename", "bat", "cat", "cd"),
        *("cksum", "cmp", "column", "comm", "cut", "diff", "dir", "dirname", "dis", "du", "echo"),
        *("egrep", "exit", "export", "false", "fgrep", "file", "flake8", "fold", "gc", "gci"),
        *("git add", "git commit", "git diff", "git log", "git push", "git show", "git status"),
        *("grep", "head", "hexdump", "jq", "json.tool", "less", "ls", "md5sum", "more", "mypy"),
        *("nl", "od", "paste", "popd", "printf", "pushd", "pwd", "pycodestyle", "pydocstyle"),
        *("pyflakes", "pylint", "pyright", "readlink", "realpath", "rg", "set", "sha1sum"),
        *("sha256sum", "shasum", "shellcheck", "sleep", "sls", "sort", "stat", "strings"),
        *("tabnanny", "tac", "tail", "test", "tokenize", "tr", "tree", "true", "type", "uniq"),
        *("wc", "which", "xxd"),
    }
)
#: these lay a file out anew and leave what it does,
_FORMATTERS = frozenset(
    {
        *("autoflake", "autopep8", "black", "eslint", "gofmt", "isort", "prettier", "pyupgrade"),
        *("ruff", "shfmt", "yapf"),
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
        *("code", "compileall", "copy", "curl", "dos2unix", "gh", "git", "gzip", "move", "nano"),
        *("py_compile", "ren", "rsync", "scp", "tar", "tsc", "unix2dos", "unzip", "vi", "vim"),
        "zip",
    }
)
_HANDLERS = _READERS | _FORMATTERS | _WRITERS | _CHANGERS
#: Behind a pipe these print only what they are given, and the last two print nothing.
_PASSES_ON = frozenset({"egrep", "fgrep", "grep", "head", "sed", "tail", "tee", ":", "true"})


def _handed_on(words: list[str]) -> list[str]:
    """The command that ``xargs``, ``find -exec``, ``git bisect run`` or ``uv run`` is given to run,
    else ``words``. ``xargs env`` runs what it reads."""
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


def _tool(words: list[str]) -> str:
    """The program that does the work of a command: ``ruff`` for ``uv run ruff``, ``black`` for
    ``python -m black``."""
    words = _handed_on(words)
    program = _program(words[0]) if words else ""
    options, behind = _behind_options(words[1:])
    first = "".join(behind[:1]).lower()
    if program in _INTERPRETERS and options[-1:] == ["-m"]:
        return first
    return f"git {first}" if program == "git" and f"git {first}" in _READERS else program


#: What changes where a shell finds a program, so that one may be there which is not found here.
_FINDS_ELSEWHERE = re.compile(
    r"PATH=|(?:^|[;&|({!]|\b(?:do|else|then))\s*(?:\.|eval|source)\s", re.MULTILINE
)


def _never_started(runs: list[Step], command: str, output: str, exit_code: int | None) -> bool:
    """Whether it is proven that a command which names a run of a script did not start it.

    One shape proves it: the command ended with 127, that code can only be the one attempt's own,
    the shell says that it did not find the attempt's program, and it is not found here either. A
    script that starts another program can print the shell's words and pass on its exit code, so
    neither is enough alone. Whatever is less clear may have run (ADR-0455).
    """
    if exit_code != 127 or [step.status for step in runs] != ["proven"]:
        return False
    if _FINDS_ELSEWHERE.search(command):
        return False
    head = runs[0].words[0]
    if ("/" in head and not os.path.isabs(head)) or shutil.which(head) is not None:
        return False
    return bool(
        re.search(
            rf": (?:line )?\d+: {re.escape(head)}: (?:command not found|not found|No such file)",
            output,
        )
    )


#: What :func:`zakcode.background.output_tail` puts above the end of a long output.
_LEFT_OUT = re.compile(r"\[\.\.\. \d+ earlier chars omitted;")
#: Words of a shell or an interpreter that did not find what it should start.
_NOT_FOUND = re.compile(
    r"(?:command|:) not found|: No such file or directory|can't open file|No module named"
    r"|Cannot find module|is not recognized as",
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
#: What ``time`` prints behind that: a shell's lines, and GNU's.
_TIMES = re.compile(r"\s*|(?:real|user|sys)\s+[\dhm.,]+s?|[\d.,]+user .*|\d+inputs\+.*")


def _worked(
    run: _Run, last: Step, output: str, *, cut: bool = False, over: bool = True
) -> bool | None:
    """Whether ``run``, in a command that ended without an error, shows that the script worked.
    ``last`` is the command's last step. None if nothing shows it. For ``cut`` and ``over`` see
    :func:`_counts`.

    What an exit status is not known of counts if it has run, unless the output says otherwise
    (ADR-0455): an uncaught error at its end. One further up may be that of a script that another
    script went on without, but not if nothing else prints there: then it went on itself.
    ``python3 a.py || python a.py`` may say "not found" of the first one only.
    """
    runs = [step for step in run.steps if _counts(step, output, cut=cut, over=over)]
    if not runs:
        return None
    statuses = {step.status for step in runs}
    if "proven" in statuses:
        return True
    if "told" in statuses:
        return _told(last, output)
    lines = output.splitlines()
    while lines and _TIMES.fullmatch(lines[-1]):
        lines.pop()
    if len(runs) > 1:
        heads = {step.words[0] for step in runs}
        lines = [
            line
            for line in lines
            if not _NOT_FOUND.search(line) or heads.isdisjoint(re.split(r"[\s:'\"]+", line))
        ]
    if _ENDS_IN_AN_ERROR.search("\n".join(lines)):
        return False
    if any(_NOT_FOUND.search(line) for line in lines):
        return None
    if not run.alone and any(map(_UNCAUGHT.match, lines)):
        return None
    return True if any(step.lost for step in runs) else None


def _told(last: Step, output: str) -> bool | None:
    """What the ``echo`` tells that ends a command: ``a; echo "exit=$?"`` the number that it
    prints, ``a || echo failed`` that it ran at all."""
    if last.words[0] != "echo" or last.writes:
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


def _executed_targets(
    command: str, targets: set[str], output: str = "", *, cut: bool = False, over: bool = True
) -> set[str]:
    """The subset of ``targets`` (basenames) that ``command`` actually *executes*.

    What counts is a run that the exit status speaks for (:mod:`zakcode.agent.shell`) or that has
    lost its own, as in ``python x.py | tail``, whatever stands in front of it: ``PYTHONPATH=.
    timeout 60 python x.py``. A run that a later command follows does not: ``python x.py; ls``. For
    the rest see :func:`_counts`. The gate asks this of each step; the tests ask it of a command.
    """
    return {
        base
        for step in steps(command)
        if step.status != "open" and _counts(step, output, cut=cut, over=over)
        for name in _run_by(step.words, step.reads)[0]
        if (base := _basename_any(name)) in targets
    }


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
    **dict.fromkeys(("bash", "dash", "ksh", "sh", "zsh"), re.compile(r"-\w*n\w*|noexec")),
    "node": re.compile(r"-c|--check"),
    "ruby": re.compile(r"-\w*c"),
}
#: Programs that run a script behind the word ``run``, and take its name without it too.
_RUN_SCRIPTS = frozenset({"bun", "coverage", "deno"})
#: Python modules that run the script they are given.
_SCRIPT_MODULES = frozenset({"cprofile", "coverage", "doctest", "pdb", "profile", "trace"})


#: As :func:`_program` names them.
_PYTHONS = frozenset({"py", "python"})


def _program(word: str) -> str:
    """:func:`_interpreter_name`, and ``python`` for ``python3.12``."""
    return re.sub(r"^python[\d.]+$", "python", _interpreter_name(word))


def _behind_options(words: list[str], program: str = "") -> tuple[list[str], list[str]]:
    """``words`` behind ``program`` up to where a script, a program or the value of ``-m`` or ``-c``
    stands, and from there on."""
    at = 0
    while at < len(words) and words[at].startswith(("-", "+")):
        option, value = words[at], "".join(words[at + 1 : at + 2])
        at += 1
        if (
            option in _PRELOAD_OPTIONS
            or (option in _VALUE_OPTIONS and not _is_runnable_target(value))
            or (program in SHELLS and re.fullmatch(r"[-+]\w*[oO]", option))  # `-eo pipefail`
        ):
            at += 1
    return words[:at], words[at:]


#: PowerShell's commands that do no more: ``Get-Content``, ``Test-Path``.
_HANDLING_CMDLET = re.compile(
    r"(?:add|compare|copy|format|get|move|new|out|remove|rename|select|set|test|unblock|write)-\w+"
)


def _only_handles(program: str) -> bool:
    """Whether ``program`` is known to run none of the files that it names."""
    return program in _HANDLERS or _HANDLING_CMDLET.fullmatch(program) is not None


def _is_known(program: str) -> bool:
    """Whether :func:`_run_by` can tell which script ``program`` runs, or that it runs none."""
    runs = _INTERPRETERS | _RUNNERS | _SCRIPT_MODULES | _TEST_RUNNER_HEADS | _TEST_RUNNER_MODULES
    return program in runs or _only_handles(program)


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
        known = inner and _is_known(_program(inner[0]))
        return _run_by(inner, reads) if known else (inner, True)
    if program in _RUN_SCRIPTS and rest[:1] == ["run"]:
        rest = rest[1:]
    if program in _TEST_RUNNER_HEADS:
        return [] if _runs_no_test(words) else rest, True
    if program not in _INTERPRETERS and program not in _SCRIPT_MODULES:
        inner = _handed_on(words)
        if inner != words:  # `xargs python ./x.py`
            rest = _run_by(inner)[0] if inner else []
        elif _is_known(program):
            rest = []
        return words[:1] + [word for word in rest if word.startswith(("./", ".\\"))], True
    options, behind = _behind_options(rest, program)
    named, last = "".join(behind[:1]), "".join(options[-1:])
    pairs = zip(options, options[1:], strict=False)
    loaded = [value for option, value in pairs if option in _PRELOAD_OPTIONS]
    if _checks_only(program, options):
        return loaded, True
    if last == "-m":
        if named in _TEST_RUNNER_MODULES and not _runs_no_test(behind):
            return behind[1:], True
        if named.lower() in _SCRIPT_MODULES:
            return _run_by(behind, reads)
        module = named.replace(".", "/")
        given = [] if _is_known(named.lower()) else behind[1:]
        return [f"{module}.py", f"{module}/__main__.py", *given], True
    if (last == "-c" and program in _PYTHONS) or (not behind and program not in SHELLS):
        modules = _IMPORTED_MODULES.findall(named or reads)
        return [module.replace(".", "/") + ".py" for module in modules], True
    # Of a shell's other options only long ones may take a value: `bash -e x`, `bash --rcfile y x`.
    valued = "--[^=]+" if program in SHELLS else "[-+][^=]+"
    if re.fullmatch(valued, last) and not _is_runnable_target(named):
        return [*list(filter(_is_runnable_target, behind))[:1], *loaded], False
    return [*behind[:1], *loaded], True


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


#: What could stand in front of a run that the gate saw before ADR-0460.
_OLD_FRONTS = frozenset({"env", "nohup", "time", "timeout"})


def _counts(step: Step, output: str, *, cut: bool = False, over: bool = True) -> bool:
    """Whether ``step`` ran the scripts that it names for a run, as far as its words and its text
    tell.

    The files that a suite names count if its exit status speaks for them. They don't where its
    text says that nothing was tested and the command may be why: ``jest x.js -t name``. The start
    of a long text (``cut``) cannot say that. One in the background that nobody saw end (not
    ``over``) has shown nothing: its files count where they did before ADR-0460. So does a script
    behind an option that nothing here knows, and one whose exit status is lost: ``a | tail``. None
    did in a group or in another script.
    """
    suite = _is_a_suite(step.words)
    if suite and over:
        return step.proven and (cut or _tested_something(output) or _runs_whole_files(step.words))
    if step.lost and step.inside:
        return False
    if not suite and not step.lost and _run_by(step.words, step.reads)[1]:
        return True
    heads = _INTERPRETERS | _RUNNERS | _TEST_RUNNER_HEADS
    seen = _OLD_FRONTS.issuperset(step.fronts) and _interpreter_name(step.words[0]) in heads
    return seen or any(word.startswith(("./", ".\\")) for word in step.words)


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
_SUITE_FAILED = re.compile(
    r"\b[1-9]\d*\s+(?:failed|errors?)\b|\bFAILED\s+\S+::"
    r"|\berrors?\s+during\s+collection\b|\bno\s+tests\s+ran\b"
    r"|^[ \t]*[1-9]\d* (?:fail|failing|tests? failed|uncaught exceptions?|unhandled rejections?)$"
    r"|^\S?[ \t]*(?:fail|cancelled) [1-9]\d*$"  # node --test
    r"|^\d+ examples?, [1-9]\d* failures?\b"  # rspec
    r"|^FAILED \([\w ]+=\d|^error: (?:test|\d+ targets?) failed\b"  # unittest, cargo
    r"|(?-i:^[ \t]*FAIL(?:$|[ \t]+(?:\S+[ \t]+)?\S*\.\w))"  # Go, jest, vitest: with a file or not
    # A run fails too where its tests cover too little. Of that, bun prints the table only.
    r"|^(?:\S )?(?:Jest|Error): .{0,40}\bcoverage\b.{0,80}\b(?:does not meet|not met)\b"
    r"|^FAIL Required test coverage\b|^Coverage failure: |^(?:-+\|){3}-+\n\n[ \t]*\d+ pass$"
    # Stopped before its end: pytest and rspec still sum up what had passed until then.
    r"|^(?:.*:\d+: )?KeyboardInterrupt$|^\(to show a full traceback on KeyboardInterrupt\b"
    r"|^(?=.{60})!+ .* !+$|^RSpec is shutting down\b",
    re.IGNORECASE | re.MULTILINE,
)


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
    whole, its_end = _shown(found, output) if over and not cut else (False, False)
    if _SUITE_FAILED.search(output) or (whole and not _tested_something(output)):
        return False
    if _was_a_suite(command, piped=True) and _PASSED_BEFORE.search(output):
        return True
    if whole and _PASSED_IF_WHOLE.search(output) and not _ENDED_EARLY.search(output):
        return True
    passed = _SUITE_PASSED.search(output)
    if passed is None or not its_end:
        return False
    above = output[: output.rfind("\n", 0, passed.start()) + 1].strip()
    counted = len(_TESTS_LINE.findall(output)) == len(_FILES_LINE.findall(output))
    return counted and (whole or above != "")


def _tested_something(output: str) -> bool:
    """Whether no runner says that it had no test to run or skipped each of them, or one says that
    a test passed."""
    if counted := _TESTS_LINE.findall(output):
        return any(" passed" in line for line in counted)
    passed = _SUITE_PASSED.search(output) or _SOME_PASSED.search(output)
    return passed is not None or not _NOTHING_TESTED.search(output)


def _shown(found: list[Step], output: str) -> tuple[bool, bool]:
    """Whether ``output`` is all that the suites among the steps ``found`` print, and whether it is
    the end of that, with no gap. What comes behind them may cut it, but ``| tail -20`` doesn't when
    it shows fewer lines."""
    first = next((at for at, step in enumerate(found) if _is_a_suite(step.words)), len(found))
    lines = _EXIT_CODE_LINE.sub("", output).splitlines()
    whole = its_end = True
    for words in (step.words for step in found[first:] if not _is_a_suite(step.words)):
        if not _hands_on_all(words, len(lines)):
            whole = False
            its_end = its_end and (words[0] == "tail" or "-last" in map(str.lower, words))
    return whole, its_end


def _is_shown(step: Step, output: str) -> bool:
    """Whether all that ``step`` printed is in ``output``. Nobody waited for one that runs apart."""
    if step.writes or step.status == "apart":
        return False
    lines = len(output.splitlines())
    return all(_hands_on_all(words, lines) for words in step.into)


def _hands_on_all(words: Sequence[str], lines: int) -> bool:
    """Whether a command prints all that it is given, if that was ``lines`` lines."""
    most = re.match(r"-(?:n ?)?(\d+)\b", " ".join(words[1:]))
    shorter = most is not None and lines < int(most[1])
    return words[0] in _HANDS_ON or (shorter and words[0] in ("head", "tail"))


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


#: What stands in quotes in a script, and the words of one that starts programs.
_QUOTED = re.compile(r"""["']([^"'\n]+)["']""")
_STARTS_PROGRAMS = re.compile(
    r"subprocess|\bsystem\b|popen|exec|spawn|runpy|import_module", re.IGNORECASE
)
_AWK_RUNS = re.compile(r"awk\b.*\bsystem\(", re.DOTALL)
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


def _when(path: str | None) -> float:
    """When a file was last written, or 0 if it is not there."""
    try:
        return 0.0 if path is None else os.path.getmtime(path)
    except OSError:
        return 0.0


def _digest_of(text: str) -> str:
    """The same for two texts that differ in their line ends and trailing blanks only."""
    lines = "\n".join(line.rstrip() for line in text.splitlines()).rstrip()
    return hashlib.sha256(lines.encode(errors="replace")).hexdigest()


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


def _names_in(text: str, base: str) -> tuple[set[str], bool]:
    """The names in ``text`` that end in the file name ``base``, and whether it fits a pattern
    there. ``text`` may be long, and so may a word in it: a picture in base64."""
    name = re.compile(rf".*{re.escape(base)}(?![\w.-])")
    words = [word for word in re.split(r"[\s'\"=,;()<>|&]+", text) if base in word]
    named = {m[0] for m in map(name.match, words) if m and _basename_any(m[0]) == base}
    patterns = {_basename_any(word) for word in text.split() if "*" in word}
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
    """Whether a shell runs the file at ``place`` that ``step`` starts, and that holds ``text``."""
    return (
        os.path.splitext(place)[1].lower() in (".sh", ".bash")
        or _program(step.words[0]) in _INTERPRETER_BY_EXT[".sh"]
        or not {".", "source"}.isdisjoint(step.fronts)
        or re.match(r"#!.*\b(?:ba|da|k|z)?sh\b", text) is not None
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
    #: Whether nobody saw how that run ended. Then it says nothing of a copy.
    unseen: bool = False
    #: The last command that may have run it, as the model is told, and how that one stands,
    ran: tuple[str, str] | None = None
    #: when it may have, and when one did for certain, whether that is known to have failed, and
    #: whether the model was asked about it.
    ran_at: int = 0
    surely_at: int = 0
    failed: bool = False
    asked: bool = False
    #: Its runs in the command that is being read, and whether that may have run it unsaid.
    runs: list[Step] = field(default_factory=list)
    doubt: bool = False
    #: What was there before a command in the background that may not have written it after all.
    was: _Script | None = None


def _copy_of(script: _Script, path: str, text: str | None, born: int) -> _Script:
    """``script`` in another place. Its runs count there too if somebody saw how they ended."""
    seen = [step for step in script.runs if not step.lost]
    return replace(
        script,
        path=path,
        text=text,
        born=born,
        verified_at=0 if script.unseen else script.verified_at,
        runs=seen,
        doubt=script.doubt or len(seen) < len(script.runs),
    )


class _Run(NamedTuple):
    """The runs of one script in one command."""

    script: _Script
    steps: list[Step]
    #: Whether nothing had run it before, and whether nothing behind them prints words of its own.
    first: bool
    alone: bool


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
    began_at: int
    #: Its steps, and behind a script that a shell runs those of the script.
    steps: list[Step]
    #: When its last test runner started, if there is one, or 0.
    tested_at: int
    runs: list[_Run]
    #: The scripts that it writes.
    writes: list[_Script]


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
        self._since = time.time() - 2  # some file systems count in steps of two seconds
        self.nudges = 0  # verification attempts spent (nudges + harness runs) toward the cap
        self._scripts: list[_Script] = []  # runnable scripts written this turn, the newest last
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
        self._replaced: list[_Script] = []  # what the command that is being read wrote anew
        self._now = 0  # counts the writes and the commands of the turn
        #: When the iteration that is being observed started, a test runner last ran, and a command
        #: that may change files without naming them.
        self._started_at = self._tested_at = self._stirred_at = 0
        self._formatted_at = 0  # ...and one that only lays them out anew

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
        return [s for s in reversed(self._scripts) if not s.verified_at and s not in self._alive]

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
        for script in self._scripts:
            script.runs, script.doubt = [], False
        self._replaced = []
        words = [step.words for step, _ in found]
        folders = {folder for step, _ in found for folder in (step.folder, folder_behind(step))}
        before = self._now
        in_line = functools.cache(functools.partial(_names_in, line))  # once for all its steps
        for step, ours in found:
            self._now += 1
            for path, source in _writes(step):
                folder, sure, text = step.folder, not result.is_error, _content(step)
                if folder is None and over:
                    folder = self._written_in(folders, path, text)
                self._write(path, folder, source, text, sure=sure, ours=ours, over=over)
            self._note_a_run(step, in_line)
        self._now += 1  # when it was over, or left to itself
        if not over:
            stands = "is in the background"
        elif code is None:
            stands = "was cut off" if result.is_error else "ended"
        else:
            stands = f"ended with exit code {code}"
        scripts = [*self._replaced, *self._scripts]
        runs = [
            _Run(
                script,
                script.runs,
                first=not script.ran and not script.doubt,
                alone=all(_tool(w) in _PASSES_ON for w in words[script.surely_at - before :]),
            )
            for script in scripts
            if script.runs
        ]
        never = [run.script for run in runs if _never_started(run.steps, command, output, code)]
        for script in scripts:
            if script.doubt or (script.runs and script not in never):
                script.ran = (without_texts(command).strip(), stands)
                script.failed, script.asked = result.is_error, False
                if refusal and any(step.status != "open" for step in script.runs):
                    script.verified_at = self._now
        tested_at = self._tested_at if self._tested_at > before else 0
        written = [script for script in self._scripts if script.born > before]
        sent = _Sent(command, before, [step for step, _ in found], tested_at, runs, written)
        if not over:
            # Answered before the command ended: judged when the turn wants to (ADR-0455).
            self._background[str(data.get("task_id"))] = sent
            return
        if not result.is_error:
            self._credit(sent, output, cut=cut)
        for script in self._replaced:
            self._share(script)

    def _note_a_run(self, step: Step, in_line: Callable[[str], tuple[set[str], bool]]) -> None:
        """Mark the scripts that ``step`` runs or may run. ``in_line`` asks :func:`_names_in` of its
        command, with the text of the scripts that it runs."""
        tool = _tool(step.words)
        if _is_a_suite(step.words):
            self._tested_at = self._now
        if tool in _FORMATTERS:
            self._formatted_at = self._now
        elif tool not in _READERS | _WRITERS or any(_UNREAD.search(p) for p, _ in _writes(step)):
            self._stirred_at = self._now
        bare = _handed_on(step.words) == step.words
        for name in _run_by(step.words, step.reads)[0]:
            named = self._meant(name, step.folder, sure=True)
            there = named or self._copied(name, step.folder)
            # Where it is not there, only an exit status of its own tells that something ran, and
            # not that it was this script if it was named from the folder that the shell is in.
            meant = there or self._meant(name, step.folder)
            seen = (named if step.lost else there) or (
                step.proven and not (bare and name in step.words and not os.path.isabs(name))
            )
            for script in meant:
                script.ran_at = self._now
                if len(meant) == 1 and seen:
                    script.runs.append(step)
                    script.surely_at = self._now
                else:
                    script.doubt = True
        for script in self._scripts:
            if script.ran_at != self._now and self._may_run(step, script, in_line):
                script.ran_at, script.doubt = self._now, True

    def _steps(
        self, command: str, rest: list[Step], ended: _Ended
    ) -> tuple[list[tuple[Step, bool]], str]:
        """The commands of ``command``, and behind one that runs a shell script or a task those of
        that, each with whether the turn wrote it. Then the text of all of them. Of any other script
        that starts programs it reads what stands in quotes, which may be the name of one. ``rest``
        came after ``command``."""
        found: list[tuple[Step, bool]] = []
        lines = [without_texts(command)]
        given = [*steps(command, self._root or ""), *rest]
        said: dict[str | None, str | None] = {}  # what the command wrote into a file by now
        tasks: list[Ran] = []

        def text_of(place: str, rest: list[Step]) -> str | None:
            """What the script holds that is run now. The command may never have got as far as to
            write what it says (``false && cat > a.sh <<E``), or write it anew later."""
            text, now = said.get(place), _read(place)
            same = text is None or now is None or _digest_of(text) == _digest_of(now)
            if text is None or now is None or same or not ended.over:
                return text or now
            later = [
                _digest_of(_content(step) or "")
                for step in rest
                for path, _ in _writes(step)
                if self._at(path, step.folder) == place
            ]
            return text if _digest_of(now) in later else now

        def add(
            step: Step, ours: bool, within: tuple[str, ...], rest: list[Step], shown: bool
        ) -> None:
            inner: list[tuple[Step, bool]] = []
            shown = shown and _is_shown(step, ended.output)
            written = [self._at(path, step.folder) for path, _ in _writes(step)]
            said.update(dict.fromkeys(written, printed(step) or None))
            if not written:  # `bash <<E`, `cat <<E | bash`
                lines.append(step.reads)
            for name in _run_by(step.words)[0] if len(within) < 5 else []:
                place = self._at(name, step.folder)
                if place is None or place in within or (text := text_of(place, rest)) is None:
                    continue
                within = (*within, place)
                if _is_for_a_shell(step, place, text):
                    known = any(_same_file(script.path, place) for script in self._scripts)
                    lines.append(text)
                    ran = inside(run_by_a_shell(step.words, text, step.folder, step.status))
                    inner += [(one, known) for one in ran]
                elif _STARTS_PROGRAMS.search(text):
                    step = step._replace(reads=" ".join([step.reads, *_QUOTED.findall(text)]))
            read = functools.partial(text_of, rest=rest)
            # A task may start others, or itself.
            if len(tasks) < 50 and (task := self._task(step, ended, read, shown=shown)):
                tasks.append(task)
                for text, surely in task.commands:
                    lines.append(text)
                    # It is only sure of a lost exit status if the runner tells that all went well.
                    status = ("proven" if step.lost else step.status) if surely else "open"
                    ran = inside(run_by_a_shell(["sh"], text, task.folder, status))
                    inner += [(one, False) for one in ran]
            found.append((step, ours))
            for one, known in inner:
                add(one, known, within, rest, shown)

        for i, step in enumerate(given[: len(given) - len(rest)]):
            add(step, True, (), given[i + 1 :], ended.whole)
        return found, "\n".join(lines)

    def _task(
        self, step: Step, ended: _Ended, read: Callable[[str], str | None], *, shown: bool
    ) -> Ran | None:
        """What ``step`` ran if it starts a task: ``make x``. Tests that it runs by their name,
        ``npm test``, are the suite, whatever that is."""
        folder, words = step.folder, _handed_on(step.words)
        if folder is None or not words or _is_a_suite(words) or not runs_tasks(_program(words[0])):
            return None

        def text_of(path: str) -> str | None:
            place = self._at(path, folder)
            text = None if place is None else read(place)
            return "" if text is None and place and os.path.exists(place) else text

        words = [_program(words[0]), *words[1:]]
        known = step.status in ("proven", "told")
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

    def _meant(self, name: str, folder: str | None, *, sure: bool = False) -> list[_Script]:
        """The written scripts that ``name`` may be for a command that runs in ``folder``. It is not
        ``sure`` that the command runs there, for ``uv run --directory`` say."""
        alike = [s for s in self._scripts if _basename_any(s.path) == _basename_any(name)]
        place = self._at(name, folder) if alike else None
        if place is not None:
            for script in alike:
                if os.path.isabs(script.path) and _same_file(script.path, place):
                    return [script]
            if sure or os.path.exists(place):
                # Another file of that name, unless nobody knows where the script is.
                alike = [s for s in alike if not os.path.isabs(s.path) and self._is_new(place)]
        return [script for script in alike if _may_be(name, script.path)]

    def _copied(self, name: str, folder: str | None) -> list[_Script]:
        """The written scripts whose text the file ``name`` holds, if it does the same there:
        ``cp a.sh b; bash b``."""
        if (place := self._at(name, folder)) is None:
            return []
        alike = [script for script in self._scripts if script.text == self._digest(place)]
        return [script for script in alike if self._works_alike(script.path, place)]

    def _written_in(self, folders: set[str | None], path: str, text: str | None) -> str | None:
        """In which of ``folders`` a command has just written ``path``, where nobody can tell from
        its words: ``x && cd a; cat > b.py``. None if it is in none of them."""
        places = {folder: self._at(path, folder) for folder in folders}
        says = None if text is None else _digest_of(text)
        return max(
            (folder for folder, place in places.items() if self._is_new(place)),
            key=lambda folder: (self._digest(places[folder]) == says, _when(places[folder])),
            default=None,
        )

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
    ) -> None:
        """Note that a tool, or a command in ``folder``, wrote ``path``: a new ``text``, whose runs
        are still to come, or that of the script ``source`` in a new place.

        It is not ``sure`` that a command which failed got as far, and while it is not ``over`` the
        file does not tell. What a script writes that is not ``ours``, for the turn did not write
        it, is new to the gate only if that is.
        """
        origin = self._meant(source, folder) if source is not None else []
        place = self._at(path, folder)
        if source is not None and place is not None and os.path.isdir(place):
            place = os.path.join(place, _basename_any(source)) if origin else None
        # A target that still holds a shell expansion (`"$S/x.sh"`, `$(pwd)/x.py`, a backtick)
        # names a path only the MODEL's shell resolved. The harness re-runs a pending target in a
        # fresh shell where `S` is unset, gets `/x.sh`, and reports a failure the model never
        # caused (ADR-0246). Arming nothing here is ADR-0140's own safe direction for a write it
        # cannot follow. If it was a script that the gate holds, _look_again sees the new text.
        if _UNREAD.search(path) or not _is_runnable_target(place or path):
            return
        before = self._meant(place or path, folder, sure=True)
        now = self._digest(place) if over else None
        says = None if text is None else _digest_of(text)
        if not before and not ours:
            return
        if not sure and (now is None or not (before or self._is_new(place))):
            return
        if not before and self._was_there(place, now, says):
            return
        touched = before == origin and self._root is not None
        if before and (touched or (now and now in (before[0].text, before[0].says))):
            return  # it left the text as it was
        # By now other calls of the iteration may have changed the file again.
        new = _Script(place or path, now if says == now else None, says, self._now)
        if not over:
            new.was = next(iter(before), None)
        elif len(origin) == 1 and self._root is not None:
            if now in (origin[0].text or now, origin[0].says) and self._works_alike(
                origin[0].path, new.path
            ):
                new = _copy_of(origin[0], new.path, now, self._now)
            if not os.path.exists(origin[0].path):  # `mv`
                before = [*before, *origin]
        self._take(new, before)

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
        self._replaced += before
        self._scripts = [*(script for script in self._scripts if script not in before), new]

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
        formatted = self._stirred_at <= since < self._formatted_at
        changed_at = self._stirred_at if self._stirred_at > since else self._now
        unfinished = {script for sent in self._background.values() for script in sent.writes}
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
                    self._scripts.remove(script)
                continue
            if script.text in (None, text) or formatted:
                script.text = text
                continue
            new = _Script(script.path, text, None, changed_at)
            if script.ran_at > since:  # it ran as well: before the change or after it
                new.ran, new.ran_at, new.failed = script.ran, script.ran_at, script.failed
                if script.verified_at >= script.surely_at >= self._stirred_at > since:
                    new.verified_at = script.verified_at
            self._take(new, [script])
        for script in [*(run.script for sent in ended for run in sent.runs), *self._scripts]:
            self._share(script)

    def _go_on(self, script: _Script) -> None:
        """Let ``script`` go on from what was there before, if the file still holds that text."""
        old, script.was = script.was, None
        while old is not None and script.text not in (old.text, old.says):
            old = old.was
        if old is None or script.text is None:
            return
        script.born = old.born
        if script.ran is None:
            script.ran, script.ran_at, script.failed = old.ran, old.ran_at, old.failed
            script.asked = old.asked
        script.verified_at = script.verified_at or old.verified_at
        if old in self._alive:
            self._alive.add(script)
        for sent in self._background.values():
            sent.runs[:] = [
                run._replace(script=script) if run.script is old else run for run in sent.runs
            ]

    def _share(self, script: _Script) -> None:
        """Let what is known of the run of ``script`` count for its copies, which never ran."""
        for copy in self._scripts:
            if (
                script.ran is not None
                and copy.ran is None
                and copy.text == (script.text or script.says) is not None
                and self._works_alike(script.path, copy.path)
            ):
                copy.ran, copy.ran_at, copy.failed = script.ran, script.ran_at, script.failed
                copy.verified_at = 0 if script.unseen else script.verified_at

    def _digest(self, path: str | None) -> str | None:
        """A digest of what a file holds, or None if it is not there."""
        if self._root is None or path is None or not os.path.isabs(path):
            return None
        text = _read(path)
        return None if text is None else _digest_of(text)

    def _is_gone(self, script: _Script) -> bool:
        """Whether there is nothing left to verify: the file is not there, and as far as anybody
        knows its last run did not fail."""
        path = script.path
        there = self._root is None or not os.path.isabs(path) or os.path.exists(path)
        return not there and not script.failed

    def _is_new(self, path: str | None) -> bool:
        """Whether ``path`` was written in this turn."""
        return _when(path) >= self._since

    def _was_there(self, path: str | None, now: str | None, says: str | None) -> bool:
        """Whether a command never got as far as to write what it ``says``, for the file holds
        another text and is older than the turn: ``[ -f a.py ] || cat > a.py <<E``."""
        return now is not None and says not in (None, now) and not self._is_new(path)

    def _may_run(
        self, step: Step, script: _Script, in_line: Callable[[str], tuple[set[str], bool]]
    ) -> bool:
        """Whether ``step`` may run ``script`` although it does not say so: in doubt, it does
        (ADR-0455).

        Any program that names it may, unless it is known to run nothing that it names. So may one
        that is named by a variable, and one that is given what it runs by a variable, a pipe or
        ``xargs``: then the name may stand anywhere in the command (:meth:`_note_a_run`).
        """
        words = _handed_on(step.words)
        text = " ".join([*step.words, step.reads])
        if not words or (_only_handles(_tool(words)) and not _AWK_RUNS.match(text)):
            return False
        program = _program(words[0])
        anywhere = _program(step.words[0]) == "xargs" or re.search(r"[$`{]", program) is not None
        if program in _INTERPRETERS:
            options, behind = _behind_options(words[1:], program)
            named = "".join(behind[:1])
            if _checks_only(program, options) or not _ASK_ABOUT_IT.isdisjoint(options):
                return False
            if options[-1:] not in (["-c"], ["-m"]) and (
                re.search(r"[$`{]", named) or not (named or step.reads)
            ):
                anywhere = True
                if program in _INTERPRETER_BY_EXT[os.path.splitext(script.path)[1].lower()]:
                    return True
        base = _basename_any(script.path)
        for names, fits in [_names_in(text, base), *([in_line(base)] if anywhere else [])]:
            if fits or any(script in self._meant(name, step.folder, sure=True) for name in names):
                return True
        return False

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
                        script
                        for script, ran, *_ in sent.runs
                        if any(
                            step.status != "open" and _counts(step, output, over=False)
                            for step in ran
                        )
                    }
                self._suite_alive |= self._was_seen(sent.tested_at) and self._suite_is_green(
                    sent, output, cut=cut, over=False
                )
                continue
            ended.append(self._background.pop(task_id))
            for script, ran, first, _ in sent.runs:
                if _never_started(ran, sent.command, output, code):
                    script.ran = None if first else script.ran
                elif script.ran is not None and code is not None:
                    script.ran = (script.ran[0], f"ended with exit code {code}")
                    script.failed = code != 0
            over = status == "completed"
            if not over or code == 0:
                self._credit(sent, output, cut=cut, over=over)
        return ended

    def _credit(self, sent: _Sent, output: str, *, cut: bool, over: bool = True) -> None:
        """Count a command that ended without an error. For ``cut`` and ``over`` see
        :func:`_counts`."""
        if self.acceptance is None or self.acceptance in output:
            for run in sent.runs:
                worked = _worked(run, sent.steps[-1], output, cut=cut, over=over)
                if worked:
                    run.script.verified_at = self._now
                    run.script.unseen = all(step.lost for step in run.steps)
                run.script.failed = worked is False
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
        return self.nudges < max(self.attempt_cap, len(self._scripts)) and (
            self._script_to_ask() is not None or not self._scripts
        )

    def pending_target(self) -> str | None:
        """The most-recently-written runnable script still needing verification, else None."""
        return next((script.path for script in self._unverified()), None)

    def unrun_target(self) -> str | None:
        """The newest written script that is neither verified nor run yet: the harness's to run."""
        for script in self._unverified():
            place = script.path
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
        released = list(dict.fromkeys(script.path for script in self._scripts))
        self._released.extend(released)
        self._scripts = []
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
        script = self._script_to_ask() or next(iter(self._unverified()), None)
        alike: list[_Script] = []  # one command ran them all: one question is enough
        if script is not None and script.ran is not None:
            alike = [s for s in self._unverified() if s.ran == script.ran and not s.asked][::-1]
            for one in alike:
                one.asked = True
            script = next(iter(alike), script)
        hint = self._run_hint(script.path if script is not None else None)
        if script is not None and script.ran is not None:
            command, stands = script.ran
            how = "names" if _basename_any(script.path) in command else "may have run"
            if len(command) > 200:
                command = command[:200] + "..."
            if len(alike) > 1:
                *names, last = [_basename_any(one.path) for one in alike]
                message = (
                    f"{', '.join(names)} and {last} may have run, but nothing shows that they "
                    f"worked. The last command that {how} them was `{command}`, and it {stands}. "
                    "Read what it printed and decide for each: it failed, it did not start, or the "
                    "exit code is another command's. If one failed, fix the file. Then, and only "
                    "if a second run of it is safe, run it by itself: for "
                    f"{_basename_any(script.path)}, {hint}. If a second run would repeat a change, "
                    "do not run it: check its result instead."
                )
            else:
                message = (
                    f"{_basename_any(script.path)} may have run, but nothing shows that it worked. "
                    f"The last command that {how} it was `{command}`, and it {stands}. Read what "
                    "it printed and decide: the script failed, it did not start, or the exit code "
                    "is another command's. If it failed, fix the file. Then, and only if a second "
                    f"run is safe, {hint}, with nothing after it. If a second run would repeat a "
                    "change, do not run it: check its result instead."
                )
        else:
            message = (
                "You created or edited a runnable script but have not run it successfully yet. "
                f"{hint} to verify it works; if it errors, fix "
                "the file and run it again. Do not finish until the program runs without error."
            )
        if self.acceptance is not None:
            message += (
                f" The program must print `{self.acceptance}`; if it ran but did not "
                "produce that, fix it and run again."
            )
        return message
