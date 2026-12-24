"""The Recipe Cursor (Slice 2): a verify-before-finish gate for create-and-run tasks.

A weak local model writes a file, claims success, and ends the turn over code it never
actually ran (or that is broken) — failures #2 (incoherent plan) and #5 (broken final
state). The cursor makes the HARNESS, not the model, own "done": once the model has
written a **runnable script** this turn (a file whose extension maps to a known interpreter
— ``.py``/``.js``/``.ts``/``.sh``/``.rb``/``.ps1``/... see :data:`_INTERPRETER_BY_EXT`),
the turn may not end ``completed`` until the model has RUN that file successfully (a
``bash``/``powershell`` result with no error whose command actually *executes* the written
file — run by an interpreter or directly, not merely ``echo``/``cat``-ing it). If it cannot
get there within ``attempt_cap`` nudges, the turn ends gracefully as ``recipe_stalled``
rather than deadlocking or claiming a false success.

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

import importlib.util
import os
import re
import shlex
import shutil
import sys
from collections.abc import Callable, Collection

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
#: Shells: a head that runs a script given to it as a file. ``-n`` makes it only check syntax,
#: so the file is a target of the check, not of a run.
_SHELL_INTERPRETERS = {"bash", "sh", "zsh", "pwsh", "powershell"}
#: Python modules run as ``python -m <module>`` that only LOOK at a script (compile it,
#: type-check it, syntax-check it) and never execute the file they are given. A ``-m`` whose
#: module is NOT here (``coverage``, ``cProfile``, ``trace``, ``pdb``, ``runpy``, ...) runs
#: the file behind it and must not blank the plain tokens.
_LOOK_ONLY_MODULES = {
    "py_compile",
    "compileall",
    "mypy",
    "pylint",
    "flake8",
    "pycodestyle",
    "pydocstyle",
    "pyflakes",
    "bandit",
    "ruff",
    "black",
    "isort",
    "yapf",
    "autopep8",
    "autoflake",
    "pyupgrade",
}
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
    # ``cat x.sh | bash``: the shell that runs it does not name it.
    piped = "|" in _tokenize(statement) and any(
        _interpreter_name(seg[0]) in _INTERPRETERS for seg in segments
    )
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
    head = tries[0][0].strip("'\"")
    if ("/" in head and not os.path.isabs(head)) or shutil.which(head) is not None:
        return False
    return bool(
        re.search(
            rf": (?:line )?\d+: {re.escape(head)}: (?:command not found|not found|No such file)",
            output,
        )
    )


#: Words of a shell or an interpreter that did not find what it should start.
_NOT_FOUND = re.compile(
    r"not found|: No such file or directory|can't open file|No module named|Cannot find module"
    r"|is not recognized as",
    re.IGNORECASE,
)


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


def _after_or(command: str, seg_index: int) -> bool:
    """Whether the segment at ``seg_index`` stands right after a ``||`` separator.

    A right-hand side of ``||`` runs only when the left side fails, so it does not prove a
    script ran — and a failed run verifies nothing anyway. Reads the same tokens as
    :func:`_segments`, so a ``||`` inside quotes or a here-document (data to both) counts
    the same way in each.
    """
    if seg_index <= 0:
        return False
    segs = 0
    for tok in _tokenize(command):
        if tok in _SEGMENT_SEPARATORS:
            if segs == seg_index - 1:
                return tok == "||"
            segs += 1
    return False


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


def _plain_tokens(body: list[str], head: str) -> list[str]:
    """The tokens of ``body`` that a successful (exit-0) run of them EXECUTES.

    Only the interpreter's OWN options — the leading run of words that begin with ``-``
    or ``+``, before the first non-option word — can make a command a look rather than a
    run. Behind the script's name, ``-c``/``-m``/``-n`` are the SCRIPT's arguments (a
    config file, a mode flag), not the interpreter's, so a good run like
    ``python3 edit.py -c config.yaml`` keeps its tokens.

    * ``-m <module>``: only a module in :data:`_LOOK_ONLY_MODULES` (a checker that
      compiles or type-checks but never runs the file) blanks the plain tokens. A module
      that RUNS the file behind it (``coverage run``, ``cProfile``, ``trace``, ``pdb``,
      ``runpy``) does not.
    * ``-c <snippet>``: the snippet runs code; the tokens after it are its arguments, not
      executed scripts — blanked.
    * A shell given ``-n`` (in any position among its own options, including ``-nx``,
      ``-xn``, and ``-o noexec``) only checks syntax — blanked.
    """
    if not body:
        return []
    # Split the interpreter's own options (leading run of +/- words) from the rest.
    at = 0
    while at < len(body) and (body[at].startswith("-") or body[at].startswith("+")):
        at += 1
    options, rest = body[:at], body[at:]
    # `-m` / `-c` are interpreter options only when they stand in the option run. The
    # module name behind `-m` is NOT an option, so it stands in ``rest`` when `-m` is the
    # last option (``python3 -m py_compile edit.py``); a value-taking option inside the
    # run (``python3 -W x -m mypy edit.py``) keeps its value in ``options``. A glued form
    # (``-mpy_compile``, ``-c'print(1)'``) is one token whose remainder is the module or
    # the snippet.
    for i, tok in enumerate(options):
        t = tok.strip().strip("'\"")
        if t == "-m" or (t.startswith("-m") and len(t) > 2):
            if t == "-m":
                if i + 1 < len(options):
                    module = options[i + 1].strip().strip("'\"")
                elif rest:
                    module = rest[0].strip().strip("'\"")
                else:
                    module = ""
            else:
                module = t[2:]
            if module.rsplit(".", 1)[-1].lower() in _LOOK_ONLY_MODULES:
                return []
        elif head in {"py", "python", "python2", "python3"} and (
            t == "-c" or (t.startswith("-c") and len(t) > 2)
        ):
            return []
    # Shell `-n` (or `-o noexec`) among the interpreter's own options: a value-taking
    # option's value does not start with `-`, so the option run is walked token by token
    # instead of by the split above.
    if head in _SHELL_INTERPRETERS:
        i = 0
        while i < len(body):
            t = body[i].strip().strip("'\"")
            if t == "-n" or (
                t.startswith("-") and len(t) > 2 and re.fullmatch(r"-[A-Za-z]*n[A-Za-z]*", t)
            ):
                return []
            if t == "-o":
                value = body[i + 1].strip().strip("'\"") if i + 1 < len(body) else ""
                if value == "noexec":
                    return []
                i += 2
                continue
            if not t.startswith("-"):
                break  # the script's name: everything behind it is the script's business
            i += 1
    return body


def _executed_targets(command: str, targets: set[str], *, unwrap: bool = True) -> set[str]:
    """The subset of ``targets`` (basenames) that ``command`` actually *executes*.

    Unlike a naive ``basename in command`` substring test, each target must appear as a
    whole path token in an execution position — run by an interpreter
    (``py``/``python``/``node``/...), by a package runner (``uv run x.py``), by a test runner
    that names it (``pytest test_x.py`` executes that module's tests — the module under test
    is only imported, and is credited through :func:`_runs_test_suite` instead), or directly
    (``./x.py`` / ``.\\x.py``) — within a single command segment. So a command that merely
    *names* the file (``echo``/``cat``/``ls``/``rm`` ``x.py``) does not count, and a longer
    unrelated filename (``aa.py`` for target ``a.py``) no longer false-positives.
    ``unwrap=False`` reads the command as the gate did before ADR-0455.
    """
    if not command or not targets:
        return set()
    executed: set[str] = set()
    for idx, seg in enumerate(
        map(_unwrapped, _segments(command)) if unwrap else _segments(command)
    ):
        if not seg:
            continue
        head = _interpreter_name(seg[0])
        if head in _INTERPRETERS or head in _TEST_RUNNER_HEADS:
            body = seg[1:]
        elif head in _RUNNERS and len(seg) >= 2 and _interpreter_name(seg[1]) == "run":
            body = seg[2:]
        else:
            body = []
        # `python -m pkg.mod` executes pkg/mod.py without ever naming the file: the module
        # path's last component is the executed basename (ADR-0114).
        module = ""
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
                for module_ in _IMPORTED_MODULES.findall(body[i + 1]):
                    if (b := module_.rsplit(".", 1)[-1] + ".py") in targets:
                        executed.add(b)
        if unwrap:
            # Reading the command as the gate reads it now: a command that merely LOOKS at a
            # script (compiles it, type-checks it, syntax-checks it, or runs a snippet that
            # ignores its name) is not a run of it, so it does not settle a failed run.
            # Only the interpreter's OWN options (before the first non-option word) make a
            # command a look: behind the script's name, `-c`/`-m`/`-n` are the script's
            # arguments, not the interpreter's. A `-m` tool that only LOOKS (a checker) runs
            # a MODULE, not a file; a `-m` tool that RUNS the file (coverage, cProfile,
            # trace, pdb, runpy) does not blank the tokens. A `-c` snippet runs code;
            # trailing tokens are its arguments. A shell given `-n` (or `-nx`, `-xn`,
            # `-o noexec`) only checks syntax. None of them may credit a target that stands
            # beside them; the module path and the import snippet above still do.
            behind_or = _after_or(command, idx)
            if behind_or:
                # The whole segment stands after `||`: it runs only when the left side
                # failed, and a failed run verifies nothing. No token in it proves a run.
                pass
            else:
                plain = _plain_tokens(body, head)
                executed |= {b for tok in plain if (b := _basename_any(tok)) in targets}
                # Direct execution: a ./x.py or .\x.py token counts where it can run.
                for tok in seg:
                    stripped = tok.strip().strip("'\"")
                    if (
                        stripped.startswith(("./", ".\\"))
                        and (b := _basename_any(stripped)) in targets
                    ):
                        executed.add(b)
        else:
            executed |= {b for tok in body if (b := _basename_any(tok)) in targets}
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


def _runs_test_suite(command: str) -> bool:
    """True if any segment of ``command`` invokes a recognized test runner.

    A green run of one satisfies the verify-before-finish gate (a test runner exercises the
    written modules through their tests, importing them rather than naming them as execution
    tokens). Covers bare runners (``pytest``), the ``<launcher> -m <module>`` form
    (``python -m pytest`` / ``py -m unittest``), and the ``<tool> test`` subcommand of common
    toolchains (``npm``/``pnpm``/``yarn`` ``test``, ``deno``/``bun``/``go`` ``test``,
    ``cargo test``, ``node --test``). Per-segment, so ``cd sub && pytest`` is handled, and an
    env-manager run-wrapper (``uv run pytest``, ``poetry run pytest``) is unwrapped first.
    """
    if not command:
        return False
    for seg in _segments(command):
        if not seg:
            continue
        # Strip an env-manager run-wrapper (`uv run pytest`, `poetry run pytest`, ...) so the
        # WRAPPED command is what we classify — mirrors _executed_targets' _RUNNERS handling.
        # zakcode's own CI runs `uv run pytest`; without this a green suite run through the
        # project's env manager is not credited as a suite, so the gate falls back to per-file
        # runs that fail on the project's dependencies and false-stalls a correct turn (ADR-0136).
        if (
            _interpreter_name(seg[0]) in _RUNNERS
            and len(seg) >= 2
            and _interpreter_name(seg[1]) == "run"
        ):
            seg = seg[2:]
            # Then drop the run-wrapper's OWN options, or a flag between `run` and the command
            # hides it: `uv run --no-sync pytest` is what this project's CI actually invokes,
            # and it classified as NOT a suite until 2026-09-11 -- the original fix below was
            # written against the flagless `uv run pytest` and measured only that. A
            # value-taking option in the separated form (`uv run --extra server pytest`) still
            # leaves its VALUE at the head and is NOT recognized; the `--opt=value` form is.
            while seg and seg[0].startswith("-"):
                seg = seg[1:]
            if not seg:
                continue
        head = _interpreter_name(seg[0])
        body = [t.strip().strip("'\"").lower() for t in seg[1:]]
        if head in _TEST_RUNNER_HEADS:
            return True
        # `python -m pytest` / `py -m unittest`: an interpreter head with `-m <runner module>`.
        if head in _INTERPRETERS and "-m" in body:
            i = body.index("-m")
            if i + 1 < len(body) and body[i + 1] in _TEST_RUNNER_MODULES:
                return True
        # `<tool> test` subcommand forms.
        if head in {"npm", "pnpm", "yarn"} and "test" in body:
            return True
        if head in {"deno", "bun", "go"} and body[:1] == ["test"]:
            return True
        if head == "cargo" and "test" in body:
            return True
        if head == "node" and "--test" in body:
            return True
    return False


#: A single ``|`` (not ``||``): the stage separator that DISCARDS the left side's exit status.
_PIPE_SPLIT = re.compile(r"(?<!\|)\|(?!\|)")
#: A test-runner summary that reports passes. Needed because a PIPED run's exit status is not the
#: runner's, so the verdict has to come from the text instead.
_SUITE_PASSED = re.compile(r"\b\d+\s+passed\b", re.IGNORECASE)
#: A summary (or per-test line) that reports failure. The counted forms require a NON-ZERO count,
#: so a runner that prints ``0 failed, 0 errors`` on a clean run is not read as red.
_SUITE_FAILED = re.compile(
    r"\b[1-9]\d*\s+(?:failed|errors?)\b"
    r"|\bFAILED\s+\S+::"
    r"|\berrors?\s+during\s+collection\b"
    r"|\bno\s+tests\s+ran\b",
    re.IGNORECASE,
)


def _suite_exit_belongs_to_the_runner(command: str) -> bool:
    """Whether the shell exit status the harness saw is the TEST RUNNER's own.

    ``pytest | tail -10`` reports *tail's* status, so a suite with failures exits 0 and the
    harness sees success. ``&&`` and ``;`` are fine: the shell returns the LAST segment's status
    and ``&&`` short-circuits on failure, so a red runner still propagates. Only a pipe whose
    final stage is something other than the runner throws the verdict away.
    """
    stages = _PIPE_SPLIT.split(command)
    return len(stages) == 1 or _runs_test_suite(stages[-1])


def _suite_run_is_green(command: str, output: str) -> bool:
    """Whether a recognized test-runner run actually DEMONSTRATES a green suite.

    Called only for a non-error result, so when the exit status is the runner's own it is 0 and
    the suite really did pass. When a pipe threw that status away the success is meaningless and
    the verdict has to come from the text, which is the whole of ADR-0139.
    """
    return _suite_exit_belongs_to_the_runner(command) or _piped_suite_output_is_green(output)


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
    Checked per segment and only on the segment the existing classifier already recognises
    as the runner, so a ``| grep foo.py`` downstream of a full run is not read as a selector.
    """
    for seg in _segments(command):
        if not seg or not _runs_test_suite(" ".join(seg)):
            continue
        for raw in seg:
            token = raw.strip().strip("'\"")
            if not token:
                continue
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

    Same walk as :func:`_suite_run_is_scoped` (runner segments only), so the two agree on
    what a selector is; this one collects where that one returns.
    """
    files: set[str] = set()
    for seg in _segments(command):
        if not seg or not _runs_test_suite(" ".join(seg)):
            continue
        for raw in seg:
            token = raw.strip().strip("'\"")
            if not token:
                continue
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
    """Read a piped run's verdict from its TEXT, since its exit status is not the runner's.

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
    ``pytest > out.log`` and ``echo x >> notes.md`` arm nothing.
    """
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
        #: Those that failed as they now are. Only a run that proves them or a new text ends that.
        self._failed: set[str] = set()
        #: What the gate counted as run before ADR-0455, kept by that rule alone. It proves nothing
        #: here. It bounds the harness: see :meth:`unrun_target`.
        self._counted_before: set[str] = set()
        self._suite_counted_before = False
        #: Commands sent to the background, by task id: the command (None once a script was written
        #: after it started, so it cannot speak for the suite), the basenames its end can prove, and
        #: those of them that no earlier command had run.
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
        return bool(self._targets) and self._targets <= self._verified | self._alive

    @property
    def written_paths(self) -> list[str]:
        """Absolute paths of the runnable scripts written this turn, in write order (deduped).

        The quality gate (seam A) reads these to score the ACTUAL work, not just the claimed text.
        """
        seen: dict[str, None] = {}
        for path in [*self._released, *self._abs_targets]:
            seen.setdefault(path, None)
        return list(seen)

    def observe(self, calls: list[ToolCall], results: list[ToolResultBlock]) -> None:
        """Update state from one iteration's *successful* tool calls."""
        if not self.enabled:
            return
        by_id = {r.tool_use_id: r for r in results}
        for call in calls:
            result = by_id.get(call.id)
            if result is None:
                continue
            command = call.arguments.get("command") if call.name in _RUN_TOOLS else None
            statements = _statements(command) if isinstance(command, str) else []
            if result.is_error:
                self._note_runs(statements, result)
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
                        self._verified |= _executed_targets(command, self._targets)
                        self._counted_before |= _executed_targets(
                            command, self._targets, unwrap=False
                        )
                continue
            if call.name in _WRITE_TOOLS:
                path = _runnable_path(call, result)
                if path is not None:
                    self.wrote_runnable = True
                    base = os.path.basename(path)
                    self._targets.add(base)
                    self._abs_targets.append(path)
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
                for written in _shell_write_targets(command):
                    if not _is_runnable_target(written):
                        continue
                    # A target that still holds a shell expansion (`"$S/x.sh"`, `$(pwd)/x.py`, a
                    # backtick) names a path only the MODEL's shell resolved. The harness re-runs
                    # a pending target in a fresh shell where `S` is unset, gets `/x.sh`, and
                    # reports a failure the model never caused (ADR-0246). Arming nothing here is
                    # ADR-0140's own safe direction for a write it cannot follow.
                    if "$" in written or "`" in written:
                        continue
                    self.wrote_runnable = True
                    base = os.path.basename(written)
                    self._targets.add(base)
                    self._abs_targets.append(written)
                    self._forget_runs(base)  # a fresh write must be re-verified
                    self._suite_verified = False  # ...and a prior green suite did not see it
                    self._suite_unscoped = False  # ADR-0141: scoped or not, it predates this
                if not self.wrote_runnable:
                    continue
                # Only a command that actually EXECUTES a written file verifies it (not one
                # that merely names it). With an acceptance string, the run output must ALSO
                # contain it (catches "exits 0 but prints the wrong thing"); without one,
                # exit-0 suffices.
                # Only a run the exit status can speak for: see _counted_parts (ADR-0455).
                executed: set[str] = set()
                for part in _counted_parts(statements):
                    executed |= _executed_targets(part, self._targets)
                ran_before = set(self._ran)
                executed &= self._note_runs(statements, result)
                self._count_as_before(command, result.output or "")
                data = result.data or {}
                if data.get("background"):
                    # Answered before the command ended: judged when the turn wants to (ADR-0455).
                    first = executed - ran_before
                    self._background[str(data.get("task_id"))] = (command, executed, first)
                    continue
                self._credit(command, executed, result.output or "")

    def _note_runs(self, statements: list[str], result: ToolResultBlock) -> set[str]:
        """Mark the written scripts a command may have run, however it ended; return them.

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
            stands = "is in the background"
        elif code is None:
            stands = "was cut off" if result.is_error else "ended"
        else:
            stands = f"ended with exit code {code}"
        ran: dict[str, tuple[str, str]] = {}
        for base in self._targets:
            shown = [statement for statement in statements if _may_run(statement, base)]
            if shown and not _never_started(statements, base, output, code):
                ran[base] = (shown[-1], stands)
        self._ran |= ran
        self._asked -= set(ran)
        if result.is_error:
            self._failed |= set(ran)
        return set(ran)

    def _count_as_before(self, command: str, output: str) -> None:
        """Note what the gate would have counted before ADR-0455 for a command without an error.

        That rule read the command as one line, here-document and all. So it saw runs that
        :func:`_may_run` does not see, and the model is asked about those too.
        """
        if self.acceptance is None or self.acceptance in output:
            counted = _executed_targets(command, self._targets, unwrap=False)
            self._counted_before |= counted
            for base in counted - set(self._ran):
                self._ran[base] = (" ".join(command.split()), "ended without an error")
                self._asked.discard(base)
        self._suite_counted_before |= self._suite_is_green(command, output)

    def _forget_runs(self, base: str) -> None:
        """A script was written: what ran or runs before it says nothing about the new text."""
        self._counted_before.discard(base)
        self._suite_counted_before = False
        self._verified.discard(base)
        self._ran.pop(base, None)
        self._asked.discard(base)
        self._failed.discard(base)
        for task_id, (_, executed, first) in self._background.items():
            self._background[task_id] = (None, executed - {base}, first - {base})

    def _judge_background(self) -> None:
        """Ask how each command sent to the background stands, now that the turn wants to end.

        One that still runs is no failure, a server say, so it holds nothing back while it runs.
        One that ended by itself counts by its exit code, like any other. What cannot be told (the
        model stopped it, or the task table does not know it) counts as it did before ADR-0455.
        """
        self._alive = set()
        self._suite_alive = False
        for task_id, (command, executed, first) in list(self._background.items()):
            seen = self._background_run(task_id) if self._background_run is not None else None
            status, code, output = seen or ("unknown", None, "")
            if status == "running":
                if self.acceptance is None or self.acceptance in output:
                    self._alive |= executed
                self._suite_alive |= self._suite_is_green(command, output)
                continue
            del self._background[task_id]
            statements = _statements(command or "")
            never = {b for b in executed if _never_started(statements, b, output, code)}
            for base in executed:
                if base in never & first:
                    self._ran.pop(base, None)
                elif base in self._ran and code is not None:
                    self._ran[base] = (self._ran[base][0], f"ended with exit code {code}")
                    if code != 0:
                        self._failed.add(base)
            if status != "completed" or code == 0:
                self._credit(command, executed - never, output)

    def _credit(self, command: str | None, executed: set[str], output: str) -> None:
        """Count a command that ended without an error: ``executed`` are the scripts it proves.

        ``command`` is None when it can no longer speak for the suite (see ``_background``).
        """
        if command is not None and _hides_a_start(command, output):
            executed = set()
        if self.acceptance is None or self.acceptance in output:
            self._verified |= executed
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
        if command is not None and self._suite_is_green(command, output):
            self._suite_verified = True
            if not _suite_run_is_scoped(command) or self._selection_is_the_suite(command):
                self._suite_unscoped = True

    def _suite_is_green(self, command: str | None, output: str) -> bool:
        return (
            self.acceptance is None
            and command is not None
            and _runs_test_suite(command)
            and _suite_run_is_green(command, output)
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
        return self.nudges < max(self.attempt_cap, len(self._targets)) and (
            self._target_to_ask() is not None or not self._targets
        )

    def pending_target(self) -> str | None:
        """The most-recently-written runnable script still needing verification, else None."""
        for path in reversed(self._abs_targets):
            if os.path.basename(path) not in self._verified | self._alive:
                return path
        return None

    def unrun_target(self) -> str | None:
        """The script that is the harness's to run, if there is one.

        It is the one that the gate would have run at this point before ADR-0455, the newest that
        its rule did not count, and only if it is neither verified nor run yet. So whatever way a
        command has of starting a script, the harness repeats no run that it did not repeat then.
        """
        if self._suite_counted_before:
            return None
        for path in reversed(self._abs_targets):
            base = os.path.basename(path)
            if base in self._counted_before:
                continue
            settled = base in self._verified | self._alive or self.already_ran(path)
            return None if settled else path
        return None

    def already_ran(self, path: str) -> bool:
        """Whether ``path`` has run since it was last written, by whoever and however it ended.

        ADR-0455: a script may change files each time it runs (a one-time edit, an append), so the
        harness does not run one a second time. The model, which knows what it does, is asked.
        """
        return os.path.basename(path) in self._ran

    def _target_to_ask(self) -> str | None:
        """The newest unverified script the model still has something to be told about."""
        for path in reversed(self._abs_targets):
            base = os.path.basename(path)
            if base not in self._verified | self._alive | self._asked:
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

    def take_answer(self, text: str) -> None:
        """Read the reply that wants to end the turn for the answer that :meth:`nudge` asks for.

        A script the model was asked about counts once the reply says, on a line of its own, that it
        worked and what shows it (ADR-0455). Any other reply leaves it unverified.
        """
        for base in self._asked - self._verified:
            if self._may_vouch(base) and _says_it_worked(text, base):
                self._verified.add(base)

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
            if len(command) > 200:
                command = command[:200] + "..."
            message = (
                f"{base} may have run, but nothing shows that it worked. The last command that "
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
