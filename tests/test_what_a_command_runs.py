"""What a shell command runs, and what its exit status says about it (ADR-0460).

The gate for written scripts lets a turn end once each script, or a test suite, has run without an
error. It reads that off the command and its exit status. Here the reading is held against a real
shell, and whole turns against real files, with a scripted provider on both turn paths.
"""

from __future__ import annotations

import asyncio
import gzip
import itertools
import os
import random
import re
import shlex
import shutil
import stat
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from zakcode.agent.loop import AgentLoop
from zakcode.agent.recipe import (
    _LEFT_OUT,
    _SCRIPT_NAMED,
    RecipeCursor,
    _Before,
    _brought,
    _digest,
    _executed_targets,
    _formats_or_restores,
    _is_under,
    _keeps_own,
    _may_have_written,
    _may_write_unseen,
    _only_reformats,
    _origins,
    _read_small,
    _run_files,
    _runs_after_writing,
    _runs_test_suite,
    _saved_by,
    _shell_write_targets,
    _shown_to_fail,
    _suite_run_is_green,
    _suite_run_is_scoped,
    _uncaught,
    _unpacks,
    _whole_text,
    _writes_new_text,
    _writes_unnamed,
    _written_by_steps,
    _written_since,
)
from zakcode.agent.shell import steps, without_texts
from zakcode.background import output_tail
from zakcode.config import Settings
from zakcode.events import AgentDone
from zakcode.messages import Message, ToolResultBlock
from zakcode.permissions import PermissionMode, PermissionPolicy
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.session.store import Session
from zakcode.tools import default_registry

BOTH = pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streamed"])
posix = pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")

# ── the commands of a line, and which of them the exit status speaks for ─────────


@pytest.mark.parametrize(
    ("line", "proven", "unproven"),
    [
        ("a", ["a"], []),
        ("a && b", ["a", "b"], []),
        ("a && b && c > log 2>&1", ["a", "b", "c"], []),
        ("a; b", ["b"], ["a"]),
        ("a\nb\n", ["b"], ["a"]),
        ("a;", ["a"], []),
        ("a | b", ["b"], ["a"]),
        ("a |& b", ["b"], ["a"]),
        ("a || b", [], ["a", "b"]),
        ("a || b && c", ["c"], ["a", "b"]),
        ("a || exit 1; b", ["b"], ["a", "exit 1"]),
        ("a && b || exit 1", ["a", "b"], ["exit 1"]),
        ("a || exit 2", ["a"], ["exit 2"]),
        ("a || false", ["a"], ["false"]),
        ("a || { echo no; exit 1; }", ["a"], ["echo no", "exit 1"]),
        ("a || exit 0", [], ["a", "exit 0"]),
        ("true || exit 0; a", ["a"], ["true", "exit 0"]),
        ("a &", [], ["a"]),
        ("a & b", ["b"], ["a"]),
        ("! a", [], ["a"]),
        ("(a && b)", ["a", "b"], []),
        ("(a; b) && c", ["b", "c"], ["a"]),
        ("(a && b) || c", [], ["a", "b", "c"]),
        ("{ a; b; } > log", ["b"], ["a"]),
        ("a &&\n  b", ["a", "b"], []),
        ("a &&\n! b", ["a"], ["b"]),
        ("a \\\n  b", ["a b"], []),
        ("# first\na", ["a"], []),
        ("a # && b", ["a"], []),
        ("a#b", ["a#b"], []),
        # the shell ends where one fails
        ("set -e; a; b", ["a", "b"], ["set -e"]),
        ("set -euo pipefail\na\nb && c\nd", ["a", "d"], ["set -euo pipefail", "b", "c"]),
        ("set -e; set +e; a; b", ["set +e", "b"], ["set -e", "a"]),
        ("(set -e; a; b) && c", ["b", "c"], ["set -e", "a"]),
        ("set -e; (a && b); { a && b; }; c", ["a", "b", "c"], ["set -e", "a", "b"]),
        ("bash -c 'set -e; a; b' && c", ["a", "b", "c"], ["set -e"]),
        ("exit 0; a", [], ["exit 0", "a"]),
        ("return 0; a", [], ["return 0", "a"]),
        ("exec a; b", [], ["a", "b"]),
        ("exec > log 2>&1; a", ["a"], ["exec"]),
        ("cd x && exec env X=1 a", ["cd x", "a"], []),
        # nobody knows which of these ran
        ("if a; then b; else c; fi", [], ["a", "b", "c"]),
        ("for i in 1 2; do a $i; done && b", ["b"], ["a $i"]),
        ("while a; do b; done", [], ["a", "b"]),
        ("case x in y) a;; esac", [], ["a"]),
        ("f() { a; }", [], ["a"]),
        ("f() { a; }; f", ["f"], ["a"]),
        # text
        ("echo 'a; b' \"c && d\"", ["echo a; b c && d"], []),
        ("echo $(a; b) `c | d` <(e)", ["echo $(a; b) `c | d` <(e)"], []),
        ("cat > x <<'E'\na && b it's (\nE\nc", ["c"], ["cat"]),
        ("cat <<A <<-B && c\n1\nA\n\t2\n\tB\nd", ["d"], ["cat", "c"]),
        ("cat <<E\n\tE\nx\nE\nb", ["b"], ["cat"]),
        ("cat > x <<'E' && a\r\nb\r\nE\r\nc", ["c"], ["cat", "a"]),
        ("a <<< 'b; c'\nd", ["d"], ["a"]),
        ("echo 'a\\' && b", ["echo a\\", "b"], []),
        # what a shell is given runs
        ("bash -c 'a; b'", ["b"], ["a"]),
        ("/bin/bash -c 'a && b'", ["a", "b"], []),
        ("dash -c 'a b' && ksh -c 'c d' && zsh -c 'e f'", ["a b", "c d", "e f"], []),
        ('bash -lc "a \\"b c\\" && d" | e', ["e"], ["a b c", "d"]),
        ("powershell -NoProfile -Command 'a; b'", ["b"], ["a"]),
        ("powershell -ep bypass -Command a -x 1", ["a -x 1"], []),
        ("powershell -NonInteractive -NoLogo a 'b; c'", ["c"], ["a b"]),
        ("pwsh -Exec bypass -nop -F x.ps1 'a b'", ["x.ps1 a b"], []),
        ("pwsh -wd x -o Text -inp None -config x -set x -File y.ps1", ["y.ps1"], []),
        ("powershell -Version 5 -cus x -if Text -psc x a", ["a"], []),
        ("powershell -NoExit", [], []),
        ("sudo bash -eu <<'E' && d\na; b\nE\n", ["bash -eu", "a", "b", "d"], []),
        ("bash -ec 'a; b' && sh -o errexit -c 'c; d'", ["a", "b", "c", "d"], []),
        ("cat <<A | bash -s x <<-B\n1\nA\n\ta && b\n\tB\nc", ["c"], ["cat", "bash -s x", "a", "b"]),
        ("cat <<A | sh -e\na\nb\nA", ["sh -e", "a", "b"], ["cat"]),
        ("cat - <<A | env X=1 bash && c\na\nb\nA\n", ["bash", "b", "c"], ["cat -", "a"]),
        ("cat - <<A | node\na\nA", ["node"], ["cat -"]),
        ("tee x <<A | bash -s y\na\nA", ["bash -s y", "a"], ["tee x"]),
        ("echo -n 'a; b' c | bash", ["bash", "b c"], ["echo -n a; b c", "a"]),
        ("cat x <<A | bash\na\nA\ncat x <<A | sort\na\nA", ["sort"], ["cat x", "bash x", "cat x"]),
        (
            "cat <<A | sort | bash\na\nA\necho a | bash -n",
            ["bash -n"],
            ["cat", "sort", "bash", "echo a"],
        ),
        ("cat <<A | bash x.sh\na\nA\necho a | node", ["node"], ["cat", "bash x.sh", "echo a"]),
        ("bash -xo pipefail - <<< 'a; b'", ["bash -xo pipefail -", "b"], ["a"]),
        ("bash <<E\na", ["bash", "a"], []),
        ("a 3<<E\nb\nE\nc", ["c"], ["a"]),
        ("bash x.sh <<E && { a; } <<E\nb\nE\nc\nE", ["bash x.sh", "a"], []),
        ("pwsh <<E\na\nE", ["pwsh"], []),
        # what stands in front
        ("X=1 Y='a b' Z=\"$(c; d)\" a", ["a"], []),
        ("env -u X Y=1 timeout -k 5 10s nice -n 3 a b", ["a b"], []),
        ("sudo -u me nohup /usr/bin/time -p a", ["a"], []),
        ("source ./a && . b", ["./a", "b"], []),
        ("npx --yes a b && bundle exec c && uvx --from d e", ["a b", "c", "e"], []),
        ("env -C x a && env --chdir x b && env --unset X c", ["a", "b", "c"], []),
        ("nice -5 a && nice --adjustment 5 b", ["a", "b"], []),
        ("stdbuf -i0 -oL a && stdbuf -i 0 -o L -e L b", ["a", "b"], []),
        ("stdbuf --input 0 a && stdbuf --output L --error L b", ["a", "b"], []),
        ("sudo -E -g x a && sudo --user me --group x b", ["a", "b"], []),
        ("time -v a && time -f %e -o x b && time --format %e --output x c", ["a", "b", "c"], []),
        ("timeout -v 5 a && timeout -s INT 5 b", ["a", "b"], []),
        ("timeout --signal KILL --kill-after 5 60 a && timeout --signal=KILL 5 b", ["a", "b"], []),
        ("bunx -p x a && bunx --package x b", ["a", "b"], []),
        ("uvx --with x --python 3.12 a && uvx -p 3.12 b", ["a", "b"], []),
        ("npx -p x a && npx -w x b && npx --package x c", ["a", "b", "c"], []),
        ("npx --prefix x --workspace y a", ["a"], []),
        ("npm exec --package x -- a && npm exec -w x b", ["a", "b"], []),
        ("npm exec --prefix x --workspace y a", ["a"], []),
        ("pnpm dlx --package x a && pnpm exec b && . c", ["a", "b", "c"], []),
        ("command a && command -p b", ["a", "b"], []),
        (
            "command -V a; command -v b",
            ["command -v b"],
            ["command -V a"],
        ),
        ("command -v a && $env:X='1'; b", ["b"], ["command -v a"]),
        ("& 'C:\\a b\\c.exe' d", ["C:\\a b\\c.exe d"], []),
        ("> log 2>&1 a", ["a"], []),
        # the file it reads
        ("< in.txt a b > out && c d < 'e f'", ["a b in.txt", "c d e f"], []),
        ("{ a; b; } < in.txt", ["b"], ["a"]),
        ("while read x; do a; done < in.txt && b", ["b"], ["read x in.txt", "a"]),
        # no shell takes these: nothing is proven
        ("a && echo 'b", [], ["a", "echo 'b"]),
        ("(" * 5000 + "a", [], ["a"]),
        ("", [], []),
        (" \n;", [], []),
    ],
)
def test_a_line_is_read_as_its_shell_does(
    line: str, proven: list[str], unproven: list[str]
) -> None:
    found = [(" ".join(step.words), step.proven) for step in steps(line)]
    assert [words for words, by_status in found if by_status] == proven
    assert [words for words, by_status in found if not by_status] == unproven


@pytest.mark.parametrize(
    ("line", "into", "writes"),
    [
        ("a", [], []),
        ("a | b -c | tee x > y", ["b -c", "tee x"], ["y"]),
        ("a > x | b >> y", ["b"], ["x", "y"]),
        ("a 1>> x 2> y", [], ["x", "y"]),  # jest prints what it found as errors
        ("a &> x", [], ["x"]),
        ("a &>> x 2>&1", [], ["x"]),
        ("a >| x < y", [], ["x"]),
        ("a <<E > x | b\ntext\nE", ["b"], ["x"]),
        ("(a > x; b) > y | c", ["c"], ["x", "y"]),
        ("{ a | b; } > x | c | d", ["b", "c", "d"], ["x"]),
        ("if a; then b; fi > x", [], ["x"]),
        ("bash -c 'a > x' > y | b", ["b"], ["x", "y"]),
        ("bash > x <<E | b\na\nE", ["b"], ["x"]),
        ("cat <<E | bash > x\na\nE", [], ["x"]),
        ("cat <<E | tee x | bash > y | b\na\nE", ["b"], ["y"]),
        ("pwsh -Command 'a' > x", [], ["x"]),
        ("b > x; a", [], []),
        ("b | a; c > x", [], []),
        ("a >& x", [], ["x"]),
        ("a 1<> x", [], ["x"]),
        ("a 2>&1 >&2 <& 0 2>&-", [], []),
        ("exec a > x", [], ["x"]),
    ],
)
def test_where_the_text_of_a_command_goes(line: str, into: list[str], writes: list[str]) -> None:
    (step,) = (step for step in steps(line) if step.words[0] == "a")
    assert ([" ".join(words) for words in step.into], [*step.writes]) == (into, writes)
    assert not step.again


@pytest.mark.parametrize(
    ("line", "again"),
    [
        *(("for i in 1 2; do a; done", True), ("select i in x; do b | a; done", True)),
        *(("while b; do a; done", True), ("until a; do b; done | c", True)),
        *(
            ("f() { a; }; f", True),
            ("(b; a) && { a; }", False),
            ("for i in 1; do b; done; a", False),
        ),
        *(("if b; then a; elif a; then a; fi", False), ("case x in y) a;; z) a;; esac", False)),
    ],
)
def test_what_a_loop_runs_may_run_again(line: str, again: bool) -> None:
    assert {step.again for step in steps(line) if step.words == ["a"]} == {again}


@pytest.mark.parametrize(
    ("line", "told"),
    [
        ('a; echo "rc=$?"', ["a"]),
        ("a\n\necho $?", ["a"]),
        ("a > log 2>&1; echo $?", ["a"]),
        ("a && b; echo $?", ["a", "b"]),
        ("a; b; echo $?", ["b"]),
        ("a | b; echo $?", ["b"]),
        ("a || exit 1; echo $?", ["a"]),
        ("set -e; a; echo $?", ["a"]),
        # `$?` is what another command ended with, or nobody knows whose it is.
        *(("a || b; echo $?", []), ("! a; echo $?", []), ("a & echo $?", [])),
        *(("if a; then b; fi; echo $?", []), ("for i in 1; do a; done; echo $?", [])),
        # It is filled in before `a` runs, or may be.
        *(('bash -c "a; echo $?"', []), ("bash <<E\na; echo $?\nE", [])),
        ('powershell -Command "a; echo $?"', []),  # says `True`
        # It is not the last thing that the line prints, or it goes elsewhere.
        *(("a; echo $?; b", []), ("for i in 1; do a; echo $?; done", []), ("a; echo $? &", [])),
        *(("a; echo $? > f", []), ("a; echo $? | b", []), ("(a; echo $?) > f", [])),
        *(("a; echo done", []), ("a; echo; echo $?", ["echo"]), ("a; echo $? && b", [])),
        *(("a; exit $?", []), ("a; [ $? = 0 ]", [])),
    ],
)
def test_the_echo_at_the_end_tells_how_a_command_ended(line: str, told: list[str]) -> None:
    assert [" ".join(step.words) for step in steps(line) if step.told] == told


@pytest.mark.parametrize(
    ("line", "own"),
    [
        *(("a; echo $?", ["a"]), ("a; b; echo $?", ["b"]), ("a | b; echo $?", ["b"])),
        *(("cd x && a; echo $?", ["a"]), ("(cd x && a); echo $?", ["a"])),
        *(("cd x && b | a; echo $?", ["a"]), ("a & b; echo $?", ["b"])),
        # Nobody knows which of them failed, or whether the last one started.
        *(("a && b; echo $?", []), ("cd x && a && b; echo $?", []), ("a | b && c; echo $?", [])),
        *(("(a && b); echo $?", []), ("{ a && b; }; echo $?", []), ("! a && b; echo $?", [])),
        *(("bash -ec 'a; b'; echo $?", []), ("(a || exit 3; b); echo $?", [])),
        *(("a || exit 1; echo $?", []), ("a || b; echo $?", []), ("a || b && c; echo $?", [])),
        *(("a && b || c; echo $?", []), ("cd x || cd y && a; echo $?", [])),
        *(("cd x 2> /dev/null && a; echo $?", []), ("set -o pipefail; a | b; echo $?", [])),
    ],
)
def test_a_number_that_is_not_0_is_one_command_s_or_nobody_s(line: str, own: list[str]) -> None:
    assert [" ".join(step.words) for step in steps(line) if step.own] == own


#: A line, and the commands in it that cannot run.
NEVER = [
    ("true || a", ["a"]),
    (": || a; b", ["a"]),
    ("true ||\n a && b", ["a"]),
    ("a || true || b", ["b"]),
    ("true && true || a", ["a"]),
    ("(true) || a", ["a"]),
    ("{ true; } || a", ["a"]),
    ("true || (a; b)", ["a", "b"]),
    ("true || bash <<'E'\na\nE", ["bash", "a"]),
    ("a && true || b", []),
    ("true && a || b", []),
    ("! true || a", []),
    ("false || a", []),
    ("true | b || a", []),
    ("true > log || a", []),
    ("if true; then a; fi || b", []),
    # What runs `true` can fail itself, as `sudo -n true` does where it needs a password.
    ("nice -n x true || a", []),
    ("(nice -n x true) || a", []),
    ("nice -n x bash -c true || a", []),
    ("true && nice -n x true || a", []),
]


@pytest.mark.parametrize(("line", "never"), NEVER)
def test_what_can_never_run_is_told(line: str, never: list[str]) -> None:
    assert [" ".join(step.words) for step in steps(line) if step.never] == never


@posix
@pytest.mark.parametrize(("line", "never"), NEVER)
def test_what_is_told_never_to_run_does_not_in_a_real_shell(
    line: str, never: list[str], tmp_path: Path
) -> None:
    for status in ("0", "1"):
        functions = "".join(f"{x}() {{ echo {x} >> ran; return {status}; }}; " for x in "ab")
        subprocess.run(
            ["bash", "-c", f"{functions}\n{line}"], cwd=tmp_path, capture_output=True, timeout=30
        )
    ran = (tmp_path / "ran").read_text().split() if (tmp_path / "ran").exists() else []
    assert not set(never) & set(ran)


def test_a_group_reads_what_nobody_in_it_reads() -> None:
    found = steps("{ cat <<A; sort; } <<B\nfor cat\nA\nfor the group\nB")
    assert [step.reads for step in found] == ["for cat\n", "for the group\n"]


class _Lines:
    """Random command lines of ``t1`` to ``t4``, each of which ends as it is told to."""

    def __init__(self, seed: int) -> None:
        self.random = random.Random(seed)

    def line(self) -> str:
        self.used = 0
        opening = self.random.choice(["", "", "", "set -e\n", "set -eu; "])
        return opening + self._list(2)

    def _simple(self) -> str:
        if self.used == 4:
            return "true"
        self.used += 1
        name = f"t{self.used}"
        return self.random.choice(
            [name] * 6
            + [f"X=1 {name}", f"{name} > /dev/null 2>&1", f"{name} 'a; b' \"c | (\""]
            + [f"cat > /dev/null <<'E'\nt4 && it's (\nE\n{name}", f"{name} # && t4\n"]
        )

    def _command(self, depth: int) -> str:
        chance = self.random.random()
        if not depth or chance < 0.75:
            return self._simple()
        if chance < 0.80:
            shell, end = self.random.choice(["bash", "bash -e"]), f"D{depth}"
            return f"{shell} <<'{end}'\n{self._list(depth - 1)}\n{end}\n"
        if chance < 0.86:
            return f"( {self._list(depth - 1)})"
        if chance < 0.93:
            return f"{{ {self._list(depth - 1)}\n}}"
        return f"if {self._list(depth - 1)}\nthen {self._list(depth - 1)}\nfi"

    def _list(self, depth: int) -> str:
        parts = [self._command(depth)]
        while self.random.random() < 0.55:
            before = parts[-1]
            between = [" && ", " && ", "; ", " || ", " | ", " & "]
            parts.append("\n" if before.endswith("\n") else self.random.choice(between))
            parts.append(self._command(depth))
        return "".join(parts)


@posix
@pytest.mark.parametrize("printed", [False, True], ids=["the line's own", "printed"])
def test_the_exit_status_speaks_for_no_more_than_in_a_real_shell(
    printed: bool, tmp_path: Path
) -> None:
    """120 lines, each with every way its commands can end: one that is called proven has run and
    ended with 0 whenever the line did. The other way round too, but for what the reader says it
    leaves out: conditions, and ``set -e`` in a group. The same with an ``echo`` behind each line,
    for the status that this prints. One whose own a printed 1 is has run and ended with 1."""
    lines = [_Lines(seed).line() + '\necho "rc=$?"' * printed for seed in range(120)]
    script = ['r() { printf "%s" "$1" >> "$LOG"; eval "return \\$S$1"; }']
    script += [f"t{i}() {{ r {i}; }}" for i in range(1, 5)]
    script += ["export LOG S1 S2 S3 S4; export -f r t1 t2 t3 t4"]  # for a shell inside of it
    plays = []
    for number, line in enumerate(lines):
        (tmp_path / f"{number}.line").write_text(line, encoding="utf-8")
        script.append(f'LINE=$(cat "{tmp_path}/{number}.line")')
        used = [name for name in range(1, 5) if f"t{name}" in line.replace("t4 && it", "")]
        for ends in itertools.product("01", repeat=len(used)):
            log = tmp_path / f"{len(plays)}.log"
            told = " ".join(f"S{name}={end}" for name, end in zip(used, ends, strict=True))
            script.append(f'LOG="{log}"; {told}; OUT=$(eval "$LINE" 2> /dev/null); CODE=$?')
            script.append('echo "${OUT##*rc=}x"' if printed else "echo ${CODE}x")
            plays.append((number, dict(zip(used, ends, strict=True)), log))
    (tmp_path / "all.sh").write_text("\n".join(script), encoding="utf-8")
    ran = subprocess.run(["bash", tmp_path / "all.sh"], capture_output=True, text=True, timeout=120)
    codes = ran.stdout.split()
    assert len(codes) == len(plays) > 700
    always: dict[int, set[int]] = {}  # what had ended with 0 in each play that did
    owned = 0
    for (number, ends, log), code in zip(plays, codes, strict=True):
        assert code != "2x", lines[number]  # bash cannot read it
        if code == "0x":
            text = log.read_text(encoding="utf-8") if log.exists() else ""
            ended = {name for name, end in ends.items() if end == "0" and str(name) in text}
            always[number] = always.get(number, ended) & ended
        for step in steps(lines[number]) if code == "1x" else ():
            if step.own and step.words[0] != "true":
                name = int(step.words[0][1])
                assert ends[name] == "1" and str(name) in log.read_text("utf-8"), lines[number]
                owned += 1
    assert len(always) > 100
    assert owned > 50 or not printed
    for number, ended in always.items():
        found = [step for step in steps(lines[number]) if step.words[0].startswith("t")]
        proven = {
            int(step.words[0][1])
            for step in found
            if step.words[0] != "true" and (step.proven or step.told)
        }
        assert proven <= ended, lines[number]
        left_out = "\nthen " in lines[number] or re.search(r"\bset -e|bash -e", lines[number])
        assert proven == ended or left_out, lines[number]


def test_what_a_here_document_holds_is_cut_out() -> None:
    command = "cat > a <<'E' && b\nc && d\nE\ne <<-F\n\tg\n\tF\nh"
    assert without_texts(command) == "cat > a <<'E' && b\ne <<-F\nh"
    assert without_texts("cat <<E\nnever ended") == "cat <<E\n"
    assert without_texts("echo '<<E' it's") == "echo '<<E' it's"
    # In a line of its length, not of its square.
    long = "cat > a.py <<'E'\n" + "it's = (\n" * 100_000 + "E\npython a.py"
    assert without_texts(long) == "cat > a.py <<'E'\npython a.py"


# ── which command runs a script ──────────────────────────────────────────────────

RUNS = [
    "python3 a.py",
    "python3 -u ./a.py arg",
    "python3 -X dev a.py > out.txt 2>&1",
    "python3 -W ignore a.py",
    "python3 -s a.py",
    "python3 -m a",
    "python3 -c 'import a'",
    "python3 -m cProfile -s time a.py",
    "python3 -m trace --count --no-report a.py",
    "PYTHONPATH=. python3 a.py",
    "A=1 B='x y' timeout -k 5 10 python3 a.py",
    "env -u HOME X=1 python3 a.py",
    "cd . && (python3 a.py) && echo ok",
    "ls; python3 a.py",
    "true&&python3 a.py&&echo ok",
    "# run it\npython3 a.py",
    "set -e\npython3 a.py\necho done",
    'bash -lc "cd . && python3 a.py \\"x y\\""',
    "bash a.sh",
    "bash -eu a.sh",
    "bash -o pipefail a.sh",
    "./a.sh",
    "{here}/a.sh",
    "source a.sh",
    ". ./a.sh",
    "X=1 ./a.sh > out.txt",
    "chmod +x a.sh && ./a.sh",
    "yes | ./a.sh",
    "python3 < a.py",
    "cat a.py | python3 -",
    "cat a.py | python3 -u",
    "cat a.sh | bash",
    "cat ./a.sh | sh -s x > out.txt",
    "nice bash +o history a.sh",
    "bash --rcfile x -O extglob a.sh",
    "bash -s arg < a.sh > out.txt",
    "bash <<'E'\npython3 a.py\nE",
    "cat <<'A' | sh -e - <<-'B' && echo ok\n./gone.sh\nA\n\tpython3 a.py\n\techo done\n\tB",
    "bash -s x <<< './a.sh'",
    "cat <<'E' | bash\n./a.sh\nE",
    "cat <<'E' | tee x.txt | bash\n./a.sh\nE",
    "cat - <<'E' | timeout 60 sh -e\npython3 a.py\necho done\nE",
    "tee x.txt <<'E' | env X=1 bash -s x\n./a.sh\nE",
    "echo './a.sh > out.txt' | bash",
    "/bin/bash -c './a.sh'",
    "false || ./a.sh || exit 2",
    "cd . && exec ./a.sh",
    "exec env X=1 python3 a.py",
    "echo x | xargs ./a.sh",
    "find a.sh -exec ./a.sh \\;",
    "setsid --wait ./a.sh",
    "timeout -v 60 ./a.sh",
    "timeout --signal KILL 60 ./a.sh",
    "python3 -m doctest a.py",
    "python3 -ma",
    "python3 -Bm a",
    "python3 -c'import a'",
    "true || ./a.sh && python3 a.py",
    "cd . || exit 1; python3 a.py",
    "[ -f a.py ] || echo no; python3 a.py",
    "nice -n x true || python3 a.py",  # `nice` wants a number, and fails
]
#: Each of these ends with 0, with the script untouched.
RUNS_NOTHING = [
    "chmod +x ./a.py",
    "ls -l ./a.sh ./a.py",
    "cat ./a.py",
    "cat ./a.sh | bash -n",
    "cat ./a.sh gen.py | wc -l",
    "cat a.py | python3 gen.py",
    "cat ./a.sh | xargs echo",
    "head -3 ./a.py | grep -c x",
    "echo ./a.py python3 a.py",
    "echo 'python3 a.py; ./a.sh'",
    "test -f ./a.py",
    "python3 gen.py > ./a.txt",
    "python3 gen.py a.py ./a.sh",
    "python3 gen.py < a.py",
    "< ./a.py wc -l",
    "python3 -m py_compile a.py",
    "python3 -mpy_compile a.py",
    "python3 -Bm py_compile a.py",
    "python3 -c'print(1)' a.py",
    "bash -o noexec a.sh",
    "true || ./a.sh",
    ": || python3 a.py",
    "true ||\n./a.sh",
    "python3 -m tabnanny a.py",
    "python3 -c 'print(1)' a.py",
    "bash -n a.sh",
    "sh -vn ./a.sh",
    "command -v python3 a.py || true",
    "cat <<'E'\npython3 a.py\n./a.sh\nE",
    "cat <<'A' | bash <<'B'\n./a.sh\nA\ntrue\nB",
    "bash -n <<'E'\n./a.sh\nE",
    "python3 gen.py <<'E'\n./a.sh\nE",
    "cat <<'E' | bash\ncat ./a.sh\nE",
    "cat <<'E' | bash -n\n./a.sh\nE",
    "cat <<'E' | sort\n./a.sh\nE",
    "cat <<'E' | sed 1,9d | bash\n./a.sh\nE",
    "echo './a.sh' | bash -n",
    "echo ./a.sh a.py | xargs wc -l",
    "if false; then ./a.sh; fi",
    "exec cat ./a.sh",
]


def _workspace(root: Path) -> None:
    (root / "gen.py").write_text("print('x')\n", encoding="utf-8")
    (root / "a.py").write_text("open('ran.log', 'a').write('x')\n", encoding="utf-8")
    (root / "a.sh").write_text("printf x >> ran.log\n", encoding="utf-8")
    (root / "a.sh").chmod(0o755)


def _counted(command: str) -> set[str]:
    return _executed_targets(command, {"a.py", "a.sh"})


@posix
@pytest.mark.parametrize(
    "front",
    ["X=1", "env X=1", "nice -n 1", "nohup", "stdbuf -oL", "time", "timeout 60", "command", "exec"],
)
def test_a_command_ends_with_its_own_exit_status_behind_a_front(front: str, tmp_path: Path) -> None:
    """``setsid ./fails.sh`` ends with 0 where it is the shell's last command."""
    if shutil.which(front.split()[0]) is None and front.split()[0] in ("stdbuf", "timeout"):
        pytest.skip(f"no {front} here")
    script = tmp_path / "fails.sh"
    script.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    script.chmod(0o755)
    for line in (f"{front} ./fails.sh", f"cd . && {front} ./fails.sh"):
        end = subprocess.run(
            ["bash", "-c", line], cwd=tmp_path, start_new_session=True, capture_output=True
        )
        assert end.returncode == 3, line
        last = steps(line)[-1]
        assert (last.words, last.proven) == (["./fails.sh"], True)


@posix
@pytest.mark.parametrize(
    ("command", "ran"),
    [*((c, "x") for c in RUNS), *((c, "") for c in RUNS_NOTHING)],
)
def test_a_script_counts_if_the_shell_ran_it(command: str, ran: str, tmp_path: Path) -> None:
    for tool in ("setsid", "timeout"):
        if tool in command and shutil.which(tool) is None:
            pytest.skip(f"no {tool} here")
    _workspace(tmp_path)
    command = command.replace("{here}", shlex.quote(str(tmp_path)))
    path = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    end = subprocess.run(
        ["bash", "-c", command],
        cwd=tmp_path,
        env={**os.environ, "PATH": path},
        capture_output=True,
        timeout=60,
    )
    log = tmp_path / "ran.log"
    assert (end.returncode, log.read_text() if log.exists() else "") == (0, ran), end.stderr
    assert bool(_counted(command)) is bool(ran)


@pytest.mark.parametrize(
    ("command", "may"),
    [
        ("cat a.sh | sed 1d | bash", True),
        ("cat a.sh | sed 1d | env X=1 sh -e", True),
        ("cat a.sh | sed 1d | sort", False),
        ("echo a.sh | xargs bash", True),
        ("echo ./a.sh | nohup xargs env", True),
        ("ls a.sh | xargs -I x ./each x", True),
        ("echo a.sh | xargs -I x -L 1 -P 2 -a f -d , -n 1 -s 9 cat", False),
        ("echo a.sh | xargs -0 uv run ruff check", False),
        ("echo a.sh | xargs nice python -m black", False),
        ("echo a.sh | xargs", False),
        ("echo a.sh; ls | xargs bash", False),
        # The shell fills in its name.
        ("bash *.sh", True),
        ("chmod +x ./a.sh && ./?.sh", True),
        ("bash -n *.sh; ruff check *", False),
        ("bash [b-z].sh; bash *.shx; ls a.sh", False),
        ("for f in ./?.sh; do bash $f; done", True),
        ("for f in *; do ./$f; done", True),
        ("for f in *.sh; do bash -n $f; sh b.sh $f; done", False),
        ("for f in b.sh; do bash $f; done; cat a.sh", False),
        ('ls a.sh | while read -r f; do bash "${f}"; done', True),
        ("ls a.sh | while read f; do wc -l $f; bash $x; done", False),
        ("ls *.sh | xargs -n 1 bash", True),
        ("ls *.sh | xargs -n 1 bash -n", False),
        ("ls *.sh | xargs -n 1 env X=1 bash", True),
        ("ls *.sh | xargs -I{} sh -c 'bash {}'", True),
        ("ls *.sh > l; xargs -a l -n1 bash", True),
        ("ls *.sh > l; xargs rm < l", False),
        ("ls *.sh | xargs", False),
        ("ls *.sh | bash b.sh; ls *.sh | python3 b.py", False),
        ("python3 b.py $(ls *.sh); vulture *.sh $(ls *.sh)", False),
        ("bash $(ls ./x/*.sh)", True),
        ("bash -x *.sh", True),
        ("while read f; do bash $f; done < <(ls *.sh)", True),
        ("ls *.sh > l; while read f; do bash $f; done < l", True),
        ("ls *.sh > l; while read f; do wc -l $f; done < l", False),
        ('mapfile -t all < <(ls *.sh); bash "${all[0]}"', True),
        ('ls *.sh | { readarray -t all; bash "${all[0]}"; }', True),
        ("ls ./a.sh | mapfile -t all; ls ./a.sh | readarray -t all", False),
        ("diff b.sh ./a.sh | patch b.sh", False),
        ('for f in ./*.sh; do bash "${f##*/}"; done', True),
        ('for f in *.sh; do echo "${f}"; done | xargs -n 1 bash', True),
        ("select f in *.sh; do bash $f; done", True),
        ('S="b.sh a?sh"; for f in $S; do bash $f; done', True),
        ("S=$(ls *.sh); sh b.sh $S", False),
        ('S=$(ls *.sh); eval "bash $S"', True),
        # It runs to hand on its text.
        ("cat <( ./a.sh )", True),
        ("diff <(cd x; bash a.sh | sort) want.txt", True),
        ("x=$(cd x; bash <<E\n./a.sh\nE\n)", True),
        ("x=`bash <<E\n./a.sh\nE\n`", True),
        ("x=$(echo $(bash *.sh))", True),
        ('echo "it\'s $(bash *.sh)"', True),
        ("echo 'it is $(bash *.sh)' \\$(ls)", False),
        ("cat <<E\nIt's $(./a.sh)\nE", True),
        ("cat > b.md <<E\n\\$(./a.sh)\nE", False),
        ("cat > b.md <<'E'\n$(./a.sh)\nE", False),
        ("cat > b.md <<\\E\n$(./a.sh)\nE", False),
        ("cat <<'A' > b.md; cat <<B\n$(./a.sh)\nA\n$(ls)\nB", False),
        ("diff <(cat a.sh) <(sort a.sh)", False),
        # It runs under another name.
        ("cp ./a.sh tool && ./tool", True),
        ("ln -s a.sh b; bash b", True),
        ("tr -d x < ./a.sh > b; sh b", True),
        ("cp b.sh a && ls a.sh && bash a", False),
        ("cp ./a.sh tool && cat tool; sed 1d a.sh > b; bash -n b", False),
        ("cp ./a.sh tool && setsid -w ./tool", True),
        ("echo ./a.sh | xargs -I{} cp {} b && ./b", True),
        ("echo ./a.sh | xargs -I{} cp {} b && ls b", False),
        ("find . -name '*.sh' -exec bash {} +", True),
        ("find . -name '*.sh' -execdir bash {} \\;", True),
        ("yes | find . -name '*.sh' -ok bash {} \\;", True),
        ("find . -name '*.sh' -print0 | xargs -0 -n 1 bash", True),
        ("find . -name '*.sh'; find . -name '*.sh' -exec chmod +x {} +", False),
        ("ls *.sh | " + "env xargs " * 40 + "bash", True),
        ("ls *.sh | " + "uv run xargs " * 40 + "ls", False),
        # A text in another language starts it.
        ("python3 -c \"import glob, os; [os.system('sh '+f) for f in glob.glob('*.sh')]\"", True),
        ("python3 -c \"import glob; print('sh', glob.glob('*.sh'))\"", False),
        ("python3 -c \"import os; os.system('ls *.sh')\"", False),
        ("perl -e 'system(\"bash *.sh\")'", True),
        ("git commit -m 'subprocess: run bash *.sh'", False),
        ("python3 - <<E\nimport subprocess\nsubprocess.run(['bash', 'a.sh'])\nE", True),
        ("python3 - <<E\nimport subprocess\nsubprocess.run(['git', 'add', 'a.sh'])\nE", False),
        ("perl <<E\nsystem('./a.sh');\nE", True),
        ("python3 - <<E\nimport os; os.popen('sh a.sh')\nE", True),
        ("node <<E\nrequire('child_process').execSync('bash a.sh')\nE", True),
        ("node <<E\nspawnSync('bash', ['a.sh'])\nE", True),
        ("python3 - <<E\nprint('a.sh')\nsubprocess.run(['python3', '-m', 'pytest'])\nE", False),
        ("python3 b.py <<E\nos.system('./a.sh')\nE", False),
        ("cat > b.py <<E\nimport os\nos.system('./a.sh')\nE\npython3 b.py", True),
        ("cat > b.py <<E\nimport os\nos.system('./a.sh')\nE\nwc -l b.py", False),
        ("cp ./a.sh b; mv b c; f=c; sh $f", True),
        ("cp a.sh dist; npm run dist; make dist", False),
        ("cp a.sh dist; bash dist/b.sh", False),
        ("cp a.sh dist; strace dist/b.sh", False),
        ("cp b.sh a.sh x; bash b.sh", False),
        ("cp a.sh b -v; ./b", True),
        ("cp x/a.sh .; strace ls .", False),
        ("cp a.sh dist/b.sh; bash dist/b.sh", True),
        ("/bin/cp a.sh b; ./b", True),
        ("Copy-Item a.sh b.sh; ./b.sh", True),
        # A here-document may run it, or be a README.
        ("cat <<E | tee x | bash -n\n./a.sh\nE", False),
        ("cat > go <<'E'\nx=$(./a.sh)\nE\nbash go", True),
        ("cat > go <<'E'\nx=$(cat a.sh)\nE\nbash go", False),
        ("cat <<'E' | bash\n[ \"$(bash a.sh)\" = 1 ] && ls\nE", True),
        ("ls *.sh" + " | cat" * 15 + " | xargs bash", True),
        ("ls *.sh" + " | cat" * 30 + " | xargs bash", False),  # no name is followed that far
        ("git submodule foreach ./a.sh", True),
        ("git add a.sh && git commit -m x", False),
        ("rg --pre .\\a.sh x", True),
        ("cat <<E | sed 1d | bash\nls\n./a.sh\nE", True),
        ("sed 1d <<E | sed 1d > b; sh b\n./a.sh\nE", True),
        ("cat <<E | sed 1d > b; sort b\n./a.sh\nE", False),
        ("{ cd x; bash; } <<E\n./a.sh\nE", True),
        ("{ cd x; bash -n; sort; } <<E\n./a.sh\nE", False),
        ("bash /dev/fd/3 3<<E\n./a.sh\nE", True),
        ("source /dev/stdin <<E\n./a.sh\nE", True),
        ("xargs -n 1 bash <<E\n./a.sh\nE", True),
        ("while read l; do $l; done <<E\n./a.sh\nE", True),
        ("while read l; do echo $l; done <<E\n./a.sh\nE", False),
        ('cat <<E | while read -r l; do eval "$l"; done\n./a.sh\nE', True),
        ('cat <<E | while read -r l; do echo "$l"; done\n./a.sh\nE', False),
        ("cat > b <<E\n./a.sh\nE\nwhile read l; do $l; done < b", True),
        ("read x <<E\n./a.sh\nE\n$x", True),
        ('x=$(cat <<E\n./a.sh\nE\n); bash -c "$x"', True),
        ('x=$(cat <<E\n./a.sh\nE\n); git commit -m "$x"', False),
        ("cat > b <<E\n./a.sh\nE\nbash <(cat b)", True),
        ("cat > b <<E\n./a.sh\nE\ncat b | sed 1d | sh", True),
        ("cat > b <<E\nx=$(./a.sh)\nE\nsh b", True),
        ("{ echo ls; cat <<E; } > b; sh b\n./a.sh\nE", True),
        ("cat > Makefile <<E\nx:\n\t./a.sh\nE\nmake x", True),
        ("cat > Makefile <<E\nx:\n\t./a.sh\nE\nnpm run x", False),
        ("cat > makefile <<E\nx:\n\t./a.sh\nE\nmake", True),
        ("cat > GNUmakefile <<E\nx:\n\t./a.sh\nE\nmake -s", True),
        ("cat > justfile <<E\nx:\n    ./a.sh\nE\njust x", True),
        ('cat > package.json <<E\n{"scripts": {"x": "./a.sh"}}\nE\nnpm run x', True),
        ('cat > package.json <<E\n{"scripts": {"x:y": "bash a.sh"}}\nE\nyarn -s x:y', True),
        ('echo \'{"scripts":{"x":"./a.sh"}}\' > package.json; npm run x', True),
        ("cat > b.toml <<E\nx = './a.sh'\nE\nmytool b.toml", True),
        ("printf 'ls\\n./a.sh\\n' > b; bash b", True),
        ('cat > package.json <<E\n{"scripts": {"x": "./a.sh"}}\nE\nnpm install', False),
        ('cat > package.json <<E\n{"scripts": {"x": "./a.sh"}}\nE\nnpm run y', False),
        ('cat > package.json <<E\n{"scripts": {"x": "./a.sh"}}\nE\npnpm x', True),
        ('cat > package.json <<E\n{"scripts": {"x": "./a.sh"}}\nE\nbun run x', True),
        ('cat > package.json <<E\n{"scripts": {"x": "./a.sh"}}\nE\nmytool x', False),
        ("cat > pyproject.toml <<E\n[tool.poe.tasks]\nx = './a.sh'\nE\nls pyproject.toml", False),
        ("cat > .git/hooks/pre-commit <<E\n./a.sh\nE\ngit commit -m x", True),
        ("cat > x.yml <<E\nrun: ./a.sh\nE\nansible-playbook x.yml", True),
        ("cat > x.yml <<E\nrun: ./a.sh\nE\nyamllint y.yml", False),
        ("cat > b.md <<E\n./a.sh\nE\necho 1 > b.py; python3 b.py b.md", False),
        ("cat > b.md <<E\n./a.sh\nE\nPY=python3; $PY b.py; n=$(wc -l < b.md); echo $n", False),
        ("cat > b.md <<E\n./a.sh\nE\nbash <<F\nls\nF", False),
        ("echo ./a.sh > b; sh < b", True),
        ("echo ./a.sh > bin/b && sh bin/b", True),
        ("echo ./a.sh > b && sh -e b", True),
        ("echo ./a.sh > b.txt && . ./b.txt", True),
        ("tee b.sh <<E; sh b.sh\n./a.sh\nE", True),
        ("cat > b.sh <<E\nset -e\nbash a.sh\nE\nchmod +x b.sh && ./b.sh", True),
        ("cat > b.sh <<E\nbash a.sh\nE\nchmod +x b.sh", False),
        ("cat > b.sh <<E\nbash a.sh\nE\nbash -n b.sh", False),
        ("cat > b.sh <<E\nbash a.sh\nE\nbash c.sh", False),
        ("cat > b.sh <<E\ncat ./a.sh\nE\nbash b.sh", False),
        ("cat > README.md <<E\nbash a.sh\nE\necho b.sh", False),
        ("echo bash a.sh; node --x b", False),
        ("echo bash a.sh > b; node --x b", True),
        # What starts a script and what names it may be lines apart.
        ("python3 - <<E\nfrom subprocess import run\nrun(['bash', 'a.sh'])\nE", True),
        ("python3 - <<E\nfrom subprocess import run\nprint(run(['bash', 'a.sh']))\nE", True),
        ("python3 - <<E\nimport subprocess as sp\nassert sp.call(['bash', 'a.sh']) == 0\nE", True),
        ("python3 - <<E\nimport subprocess\ns = 'a.sh'\nsubprocess.run(['bash', s])\nE", True),
        ("python3 - <<E\nimport subprocess\nsubprocess.run(\n    ['bash', 'a.sh'],\n)\nE", True),
        ("cat > b.py <<E\nsubprocess.run(\n    ['bash', 'a.sh'],\n)\nE\npython3 b.py", True),
        ("cat > b.py <<E\nsubprocess.run(\n    ['bash', 'a.sh'],\n)\nE\nblack b.py", False),
        ("node - <<E\nconst s = './a.sh';\nrequire('child_process').spawnSync(s);\nE", True),
        ("perl - <<E\nmy $s = './a.sh';\nsystem($s);\nE", True),
        ("cat > b.rb <<'E'\nputs %x(bash a.sh)\nE\nruby b.rb", True),
        ("cat > b.pl <<'E'\nmy $x = qx(bash a.sh);\nE\nperl b.pl", True),
        ('cat > b.go <<E\nexec.Command("bash", "a.sh").Run()\nE\ngo run b.go', True),
        ('cat > b.rs <<E\nCommand::new("bash").arg("a.sh").status();\nE\nrust-script b.rs', True),
        ('cat > B.java <<E\nnew ProcessBuilder("bash", "a.sh").start();\nE\njava B.java', True),
        ("bash <<'E'\ns=./a.sh\nx=$($s)\nE", True),
        ("cat > b <<'E'\nf() { x=$(bash \"$1\"); }\nf a.sh\nE\nbash b", True),
    ],
)
def test_a_script_may_have_run_where_no_word_says_so(command: str, may: bool) -> None:
    """If the command failed, the harness runs the script where it cannot have run yet. If not, it
    also leaves it to the model where the gate before ADR-0455 took it for run."""
    failed = _after(command, is_error=True, data={"exit_code": 1})
    assert failed.unrun_target() == (None if may else "a.sh")
    ended = _after(command)
    assert ended.verified is False
    assert ended.unrun_target() is None or not may


@pytest.mark.parametrize("way", ["{0} - <<'E'\n{1}\nE", "cat > go <<'E'\n{1}\nE\n{0} go"])
@pytest.mark.parametrize(
    ("text", "may"),
    [
        ("subprocess.run([sys.executable, 'a.py'])", True),
        ("cmd = [sys.executable, str(HERE / 'a.py')]\nsubprocess.check_call(cmd)", True),
        ("os.system(f'{sys.executable} a.py')", True),
        ("exec(open('a.py').read())", True),
        ("runpy.run_path('a.py')", True),
        ("require('child_process').spawnSync(process.execPath, ['a.js'])", True),
        ("const { fork } = require('child_process');\nfork('a.js');", True),
        ("new Worker('a.js');", True),
        ("print('see a.py')\nsubprocess.run([sys.executable, 'b.py'])", False),
        ("text = open('a.py').read()  # to make it executable\nsubprocess.run(['ls'])", False),
        ("subprocess.run(['ls'])\npid = os.fork()\ntext = open('a.py').read()", False),
        ("text = open('./a.py').read()\nprint('%x' % len(text))", False),
        ("const s = readFileSync('a.js', 'utf8');\nconst found = /x+/.exec(s);", False),
        ("const { exec } = require('child_process');\nexec('ls a.js');", False),
        ("p = Path('a.py')\nsubprocess.run([sys.executable, '-m', 'py_compile', str(p)])", False),
        ("class Worker(Thread):\n    size = len(open('a.py').read())\nWorker(3).start()", False),
        ("const s = resolve('a.js');\nexecFileSync(process.execPath, ['--check', s]);", False),
    ],
)
def test_a_driver_may_start_a_script_without_a_word_for_the_interpreter(
    way: str, text: str, may: bool
) -> None:
    script = "a.js" if "a.js" in text else "a.py"
    command = way.format("node" if script == "a.js" else "python3", text)
    assert _after(command, wrote=script).unrun_target() == (None if may else script)


def _after(
    command: str,
    output: str = "",
    *,
    wrote: str = "a.sh",
    must_say: str | None = None,
    **result: Any,
) -> RecipeCursor:
    """The gate once the scripts in ``wrote`` were written and ``command`` ended."""
    cursor = RecipeCursor(enabled=True, acceptance=must_say)
    for path in wrote.split():
        write = ToolCall(id="w", name="write_file", arguments={"path": path})
        cursor.observe([write], [ToolResultBlock(tool_use_id="w", output=f"Wrote {path}")])
    ran = ToolCall(id="b", name="bash", arguments={"command": command})
    cursor.observe([ran], [ToolResultBlock(tool_use_id="b", output=output, **result)])
    return cursor


@pytest.mark.parametrize(
    "command",
    [
        "git rebase --exec ./a.sh HEAD~1",
        "git submodule foreach ./a.sh",
        "rg --pre ./a.sh x",
        "sort --compress-program ./a.sh big.txt",
        "cat ./a.sh && mytool",
        "cat ./a.sh && bash other.sh",
        "cat ./a.sh && echo $(mytool)",
        "# ./a.sh",
        "echo ./a.sh | sed e",
        "echo ./a.sh | sed 's/^/sh /ge'",
        "echo ./a.sh | sed -f go.sed",
        "sed '$!{p;1e' <<< ./a.sh",
        "sed '1e sh ./a.sh' x > ./a.sh",
        "echo ./a.sh | awk '{system($0)}'",
        "echo ./a.sh | awk '{print | \"sh\"}'",
        "echo ./a.sh | awk -f go.awk",
        "ls | xargs mytool > ./a.sh",
    ],
)
def test_what_may_have_started_a_script_leaves_it_to_the_model(command: str) -> None:
    """No list names every program that starts another one. The gate before ADR-0455 took any
    command with ``./a.sh`` in it for a run, and the harness repeats no run that it did not repeat
    then (ADR-0455). It proves nothing."""
    cursor = _after(command)
    assert cursor.needs_verification() is True
    assert cursor.unrun_target() is None
    assert "a.sh may have run, but nothing shows that it worked" in cursor.nudge()
    write = ToolCall(id="w", name="write_file", arguments={"path": "a.sh"})
    cursor.observe([write], [ToolResultBlock(tool_use_id="w", output="Wrote a.sh")])
    assert cursor.unrun_target() == "a.sh"  # a new text has not run


@pytest.mark.parametrize(
    "command",
    [
        "bat --pager ./go x",
        "gh alias set x --shell ./go && gh x",
        "git submodule foreach ./go",
        "install --strip --strip-program ./go x y",
        "less '+!%' ./go",
        "mapfile -c 1 -C ./go < x",
        "more '+!%' ./go",
        "nano --speller ./go x",
        "readarray -c 1 -C ./go < x",
        "rg --pre ./go x",
        "rsync -a -e ./go x host:x",
        "scp -S ./go x host:x",
        "sort --compress-program ./go x",
        "tar -c -I ./go -f x.tar x",
        "vi -c '!%' ./go",
        "vim -c '!%' -c q ./go",
        "zip -T -TT ./go x.zip x",
        "sed '1e ./go' x",
        "awk 'BEGIN{system(\"./go\")}'",
    ],
)
def test_a_program_that_starts_another_one_may_start_a_script_by_it(command: str) -> None:
    """Each of them only handles files as a rule."""
    written = "cat > go <<'E'\n./a.sh\nE\n"
    for result in ({}, {"is_error": True, "data": {"exit_code": 1}}):
        assert _after(written + command, **result).unrun_target() is None


@pytest.mark.parametrize(
    "command",
    [
        "chmod +x ./a.sh && ls -l ./a.sh",
        "sed -n 1,20p ./a.sh",
        "sed -e 's/one/two/' ./a.sh",
        "sed -ne '/start/,/end/p' ./a.sh",
        "echo ./a.sh | awk '{print $1}'",
        "echo ./a.sh > README.md; Get-Content README.md",
        "cat > README.md <<'E'\n./a.sh\nE\nls *.md | xargs wc -l",
        "cat > README.md <<'E'\n./a.sh\nE\nbash -n other.sh",
        "cat > README.md <<'E'\n./a.sh\nE\necho \"$(cat README.md)\"",
        "cat > README.md <<'E'\npip install x\npytest\nE",
        "cat > README.md <<'E'\nsetup && pytest\nE",
        "cat > README.md <<'E'\ncd app && X=1 sh a.sh\nE\nmytool",  # as before ADR-0455
    ],
)
def test_a_script_that_was_only_named_gets_its_first_run(command: str) -> None:
    for result in ({}, {"is_error": True, "data": {"exit_code": 1}}):
        assert _after(command, **result).unrun_target() == "a.sh"


def test_an_older_script_gets_its_run_once_the_newer_one_counts() -> None:
    """The gate before ADR-0455 saw no run in ``timeout 20 python3 main.py``. This one does."""
    cursor = _after("timeout 20 python3 main.py", wrote="lib.py main.py")
    assert cursor.verified is False
    assert cursor.unrun_target() == "lib.py"
    behind: dict[str, Any] = {"data": {"background": True, "task_id": "t"}}
    for path in ("lib.py", "main.py"):
        write = ToolCall(id="w", name="write_file", arguments={"path": path})
        cursor.observe([write], [ToolResultBlock(tool_use_id="w", output=f"Wrote {path}")])
    start = ToolCall(id="b", name="bash", arguments={"command": "nohup python3 main.py"})
    cursor.background_run = lambda _: ("running", None, "")
    cursor.observe([start], [ToolResultBlock(tool_use_id="b", output="started", **behind)])
    assert cursor.needs_verification() is True
    assert cursor.unrun_target() == "lib.py"  # a server that goes on is no failure


@pytest.mark.parametrize(
    ("command", "output", "runs"),
    [
        ("pytest -q > log.txt; ls", "log.txt", "test_core.py"),
        ("pytest -q", "1 skipped in 0.01s", "test_core.py"),
        ("pytest -q; echo done", "1 failed, 2 passed in 0.01s\ndone", None),
        ("jest --ci; echo done", "FAIL src/a.test.js\nTests: 1 passed, 1 total", None),
        ("jest --ci | tail -2", "3 passed\nnpm error Lifecycle script `test` failed", None),
    ],
)
def test_where_a_suite_shows_nothing_the_harness_runs_its_test_file(
    command: str, output: str, runs: str | None
) -> None:
    """The gate before ADR-0460 had a green suite there, which may have run each script. The harness
    runs none of them again. A test file is made for that, unless it is known to have failed."""
    cursor = _after(command, output, wrote="test_core.py core.py core.test.js")
    assert cursor.needs_verification() is True
    assert cursor.unrun_target() == runs
    write = ToolCall(id="w", name="write_file", arguments={"path": "b.py"})
    cursor.observe([write], [ToolResultBlock(tool_use_id="w", output="Wrote b.py")])
    assert cursor.unrun_target() == "b.py"
    ran = ToolCall(id="b", name="bash", arguments={"command": "python3 b.py"})
    cursor.observe([ran], [ToolResultBlock(tool_use_id="b", output="")])
    assert cursor.unrun_target() == "core.test.js"  # as before: each write opens the others too


def test_what_the_gate_before_adr_0455_did_not_count_is_the_harness_s_to_run() -> None:
    """It took no command for a run that failed or that did not print what was asked for, unless
    the script refused its arguments."""
    command = "cat ./a.sh && mytool"
    failed: dict[str, Any] = {"is_error": True, "data": {"exit_code": 2}}
    assert _after(command, "no", **failed).unrun_target() == "a.sh"
    assert _after(command, "usage: a.sh FILE", **failed).unrun_target() is None
    assert _after(command, "well done", must_say="done").unrun_target() is None
    assert _after(command, "well", must_say="done").unrun_target() == "a.sh"
    assert _after("pytest -q; echo done", "done").unrun_target() is None
    assert _after("pytest -q; echo done", "done", must_say="done").unrun_target() == "a.sh"
    for command, output in (
        ("npm test | tail -3", "1 failed, 3 passed"),
        ("npm test | tail -3", "Suites: 1 of 1 completed"),
        ("mytool report | tail -3", "3 passed"),
    ):
        assert _after(command, output).unrun_target() == "a.sh"


def test_of_several_suites_the_last_one_tells_what_the_harness_may_run() -> None:
    cursor = _after("pytest -q; echo done", "1 failed\ndone", wrote="test_core.py core.py")
    assert cursor.unrun_target() is None
    again = ToolCall(id="b", name="bash", arguments={"command": "pytest -q > log.txt; ls"})
    cursor.observe([again], [ToolResultBlock(tool_use_id="b", output="log.txt")])
    assert cursor.unrun_target() == "test_core.py"  # the shell may have mended something since
    behind: dict[str, Any] = {"data": {"background": True, "task_id": "t"}}
    cursor.observe([again], [ToolResultBlock(tool_use_id="b", output="", **behind)])
    assert cursor.unrun_target() is None  # it may still run


@pytest.mark.parametrize(
    "command",
    [
        "uv run a.py",
        "uv run --with requests --extra dev a.py",
        "uv run --no-sync python -X dev a.py",
        "uv run -m a",
        "uv run timeout 60 python a.py",
        "uv run --directory x --env-file .env --group dev a.py",
        "uv run --package x --project y --python 3.12 a.py",
        "poetry run python a.py",
        "poetry run env X=1 python a.py",
        "coverage run --branch a.py",
        "python -m cProfile -o out.prof a.py",
        "python -m cProfile -s cumtime a.py",
        "python -m pdb a.py",
        "python -m coverage run a.py",
        "python -m profile a.py",
        "python -m trace --count a.py",
        "python -m doctest -v a.py",
        "python -W ignore a.py",
        "uv run -p 3.12 a.py",
        "ruby -I lib a.sh",
        "python3.12 a.py",
        '"C:\\Program Files\\Python\\python.exe" "C:\\w\\a.py"',
        "& C:\\w\\a.py",
        "$env:X='1'; python a.py",
        "powershell -NoProfile -ExecutionPolicy Bypass -File .\\a.sh",
        "powershell -ep bypass -File a.sh",
        "pwsh -nop -w hidden a.sh",
        "powershell -Command '.\\a.sh'",
        "powershell -NoProfile -Command python a.py",
        "node -r ./setup.js a.sh",
        "node --import ./setup.js --env-file .env a.sh",
        "node --loader x --require ./setup.js a.sh",
        "node --experimental-loader ./x.mjs a.sh",
        "bun --preload ./setup.ts a.sh",
        # It runs before the script does.
        "node -r ./a.sh b.js",
        "node --import x --import ./a.sh b.js",
        "tsx --tsconfig x.json a.sh",
        "deno run -A a.py",
        "bun run a.sh",
        "py -c 'import a'",
        "cat a.py | py",
        "cat a.py | python",
        "cat a.sh | node -",
        "cat a.sh | ruby",
        "python3 - < a.py",
        "python3 -W ignore - < a.py",
        "python3 - < b.py < a.py",
        "cat a.py | python3 - --x",
        "bash - a.sh",
        "sudo -u me ./a.sh",
        "/usr/bin/time -v ./a.sh",
        "timeout.exe 5 a.sh",
    ],
)
def test_a_run_counts_by_its_words(command: str) -> None:
    assert _counted(command)
    front = command.replace("cat a.py |", "cat a.py | nice").replace(
        "cat a.sh |", "cat a.sh | nice"
    )
    assert _counted(f"nice {command}" if front == command else front)  # new with ADR-0460


@pytest.mark.parametrize(
    "command",
    [
        "strace -f ./a.sh",
        "xvfb-run -a ./a.sh",
        "setsid ./a.sh",
        "uv run strace -f ./a.sh",
        "python -m viztracer --log_async a.py",
        "docker-compose run app ./a.sh",
        "git bisect run ./a.sh",
        # Nor is such an option: `x` is its value, or what runs.
        "deno run --config x a.sh",
        "deno run -c deno.json a.sh",
        "ts-node -P x a.sh",
        "bash --init-file x a.sh",
        "python -m coverage run --source x a.py",
        "python -m pdb -c continue a.py",
    ],
)
def test_a_program_that_is_not_known_may_have_run_the_script(command: str) -> None:
    """It counts as it did before, so that the harness does not run it a second time."""
    assert _counted(command)
    assert not _counted(command.replace("a.sh", "b.sh").replace("a.py", "b.py"))


@pytest.mark.parametrize(
    "command",
    [
        "uv run ruff check a.py",
        "uv run --no-sync mypy a.py",
        "python3 -m mypy a.py",
        "python3 -m pytest --collect-only a.py",
        "pytest --collect-only a.py",
        "node --check a.sh",
        "node -c a.sh",
        "ruby -wc a.sh",
        "ruby -c a.sh",
        "git bisect start -- ./a.sh",
        # The first script runs, and is given the second.
        "deno run --config x b.ts a.sh",
        "python -u -X dev b.py a.py",
        "node server a.sh --port",
        "python3 --x=1 y a.py",
        "cat ./a.py | python3 b.py",
        # What runs is not the script.
        "cat ./a.sh | sed 1d | bash",
        "sort ./a.sh | bash",
        "python -c 'print(1)' -x a.py",
        "deno lint a.py",
        "bun build a.py",
        "git add ./a.py ./a.sh",
        "uv run ruff check ./a.py",
        "uv run env X=1 ruff check ./a.py",
        "python -m black ./a.py",
        "/usr/bin/env shellcheck ./a.sh",
        "bash -n ./a.sh",
        "sh -n ./a.sh",
        "python3 - ./a.py <<'E'\nE",
        "echo x | node - a.sh",
        "zsh -n ./a.sh",
        "Get-Content .\\a.sh",
        "powershell -NoProfile Get-Content .\\a.sh",
        "powershell 'Get-Content .\\a.sh'",
        "cp ./a.sh ./b.sh",
        "strace ls && cat ./a.sh",
        "x=$(./a.sh)",
        "make -f a.sh",
        "",
    ],
)
def test_what_only_reads_a_script_does_not_count(command: str) -> None:
    assert not _counted(command)


@pytest.mark.parametrize(
    "command",
    [
        "python3 a.py | tail -5",
        "python3 a.py 2>&1 | tee log",
        "./a.sh || true",
        "python3 a.py & sleep 1",
    ],
)
def test_a_run_that_hides_its_own_status_counts_as_before(command: str) -> None:
    """Whether it worked is for ADR-0455's question to the model, not for a second run."""
    assert _counted(command)


@pytest.mark.parametrize(
    "command",
    [
        "python3 a.py; echo done",
        "python3 a.py\necho done",  # no more, since ADR-0455
        "nice python3 a.py | tail",
        "(python3 a.py) || true",
        "cd sub\npython3 a.py\necho done",
        "nice python3 --x y a.py",
        "cat a.sh b.sh | bash",
    ],
)
def test_no_run_that_hides_its_own_status_is_new(command: str) -> None:
    assert not _counted(command)


def test_a_file_whose_tests_the_command_left_out_does_not_count() -> None:
    skipped, passed = "2 skipped in 0.01s", "1 passed, 1 skipped in 0.01s"
    for narrowed in ("-m slow a.py", "--grep=x a.py", "a.py::test_b a.py"):
        for runner in ("pytest", "uv run python -m pytest -q", "npx jest"):
            assert not _executed_targets(f"{runner} {narrowed}", {"a.py"}, skipped)
            assert _executed_targets(f"{runner} {narrowed}", {"a.py"}, passed)
            assert _executed_targets(f"{runner} {narrowed}", {"a.py"}, "")
    # Here its tests skip themselves, and no run shows more. What is no suite counts as ever.
    assert _executed_targets("cd x; python -m pytest -q --no-cov a.py b.py", {"a.py"}, skipped)
    assert _executed_targets("./a.py && pytest -m slow", {"a.py"}, skipped)


def test_a_hidden_red_suite_does_not_count_for_the_test_file_it_names() -> None:
    assert _executed_targets("pytest test_a.py", {"test_a.py"}) == {"test_a.py"}
    assert _executed_targets("python -m unittest test_a.py", {"test_a.py"}) == {"test_a.py"}
    assert not _executed_targets("pytest test_a.py | tail -3", {"test_a.py"})
    assert not _executed_targets("pytest test_a.py; echo $?", {"test_a.py"})


# ── which command runs a suite, and how it went ──────────────────────────────────


@pytest.mark.parametrize(
    "command",
    [
        "PYTHONPATH=. pytest -q",
        "timeout 60 python -m pytest",
        "(cd sub && pytest)",
        "bash -c 'cd sub && pytest'",
        "npx jest",
        "yarn jest --ci",
        "pnpm vitest run",
        "bundle exec rspec",
        "python3.12 -m unittest",
        "pytest -k 'help or version'",
        "uv run timeout 60 pytest",
        "uv run --no-sync env X=1 python -m pytest",
        # An option of another runner that would test nothing there.
        "pytest -v -n 4 tests/list",
        "npx jest -c jest.config.js",
        "npx vitest run list",
        "go test -v ./...",
    ],
)
def test_a_suite_is_seen_behind_what_stands_in_front(command: str) -> None:
    assert _runs_test_suite(command)


@pytest.mark.parametrize(
    "command",
    [
        "pytest --collect-only -q",
        "pytest --co tests",
        "pytest --fixtures",
        "pytest --markers",
        "pytest --setup-only",
        "pytest --setup-plan",
        "python -m pytest --version",
        "python -m unittest -h",
        "npx jest --clearCache",
        "npx jest --init",
        "npx jest --listTests",
        "npx jest --showConfig",
        "npx vitest --help",
        "npx vitest -v",
        "npx vitest list",
        "yarn vitest list",
        "yarn",
        "npx ava reset-cache",
        "cargo test --no-run",
        "cargo test -- --list",
        "go test -list .",
        "go test -c ./x",
        "go test -n ./...",
        "mocha --dry-run",
        "mocha --list-interfaces",
        "mocha --list-reporters",
        "mocha -V",
        "rspec -v",
        "cat > README.md <<'E'\nsetup && pytest\nE",
        "echo 'pytest; pytest'",
        "command -v pytest",
        "pip install pytest",
        "which pytest && ls",
    ],
)
def test_no_test_runs_where_a_runner_is_only_named_or_asked_for_a_list(command: str) -> None:
    assert not _runs_test_suite(command)


def test_the_part_of_the_suite_that_ran_is_read_behind_a_front_too() -> None:
    assert _suite_run_is_scoped("X=1 pytest tests/test_a.py")
    assert _suite_run_is_scoped("(cd sub && timeout 9 pytest -k one)")
    assert not _suite_run_is_scoped("X=1 pytest && cat tests/test_a.py > a.py")


GREEN, RED = "3 passed in 0.10s", "1 failed, 2 passed in 0.10s"
BUN = " 1 pass\n 1 skip\n 0 fail"
#: A front keeps the exit status, and so do these.
SPEAKS = ["{}", "{} && echo ok", "cd . && {}", "ls; {}", "set -e\n{}\necho ok", "{} || exit 1"]
HIDES = [
    "{} | tail -3",
    "{}; echo done",
    '{}; echo "exit: $?"',
    "{}\necho done",
    "{} || true",
    "{} || echo failed",
    "{} &",
    "{} > out.txt 2>&1; tail -3 out.txt",
    "true || {}",
    "if {}; then echo ok; fi",
    "{} | tail -1; {} | tail -1",
]


@pytest.mark.parametrize("command", HIDES)
def test_where_the_status_is_not_the_suites_its_text_decides(command: str) -> None:
    command = command.replace("{}", "pytest -q")
    assert _suite_run_is_green(command, GREEN)
    assert not _suite_run_is_green(command, RED)
    assert not _suite_run_is_green(command, "done")


@pytest.mark.parametrize("command", SPEAKS)
def test_where_the_status_is_the_suites_it_decides(command: str) -> None:
    assert _suite_run_is_green(command.replace("{}", "timeout 60 pytest -q"), "")


def test_two_suites_in_one_command_need_both() -> None:
    both = "pytest tests/unit; pytest tests/e2e"
    assert not _suite_run_is_green(both, f"{RED}\n{GREEN}")
    assert not _suite_run_is_green("npm test; pytest", f"  2 passing (2ms)\n  1 failing\n{GREEN}")
    assert _suite_run_is_green(both, f"{GREEN}\n{GREEN}")


#: What the runners print at the end of a green run and of a red one, as captured from them.
VERDICTS = {
    "pytest": ("1 passed, 1 skipped in 0.01s", "1 failed, 1 skipped in 0.01s"),
    "unittest": ("Ran 2 tests in 0.000s\n\nOK", "Ran 3 tests in 0.001s\n\nFAILED (failures=1)"),
    "node, tap": ("# pass 2\n# fail 0\n# cancelled 0", "# pass 1\n# fail 1\n# cancelled 0"),
    "node, spec": ("ℹ pass 2\nℹ fail 0\nℹ cancelled 0", "ℹ pass 1\nℹ fail 1\nℹ cancelled 0"),
    # a test that never ends
    "node, open": ("# pass 2\n# fail 0\n# cancelled 0", "# pass 1\n# fail 0\n# cancelled 1"),
    "jest": (
        "Test Suites: 1 passed, 1 total\nTests:       1 passed, 1 total\nSnapshots:   0 total",
        "Test Suites: 1 failed, 1 passed, 2 total\nTests:       2 passed, 2 total",
    ),
    "vitest": (
        " Test Files  1 passed (1)\n      Tests  1 passed (1)\n   Start at  22:48:08",
        " Test Files  1 failed | 1 passed (2)\n      Tests  2 passed (2)\n   Start at  22:48:08",
    ),
    "vitest, late": (
        " Test Files  1 passed (1)\n      Tests  1 passed (1)\n Type Errors  no errors\n"
        "   Start at  22:48:08",
        " Test Files  1 passed (1)\n      Tests  1 passed (1)\n     Errors  1 error\n"
        "   Start at  22:48:08",
    ),
    "mocha": ("  2 passing (2ms)\n", "  1 passing (4ms)\n  1 failing\n\n  1) sum\n       takes:"),
    "ava": ("  2 tests passed", "  1 test failed"),
    "ava, uncaught": ("  1 test passed", "  2 tests passed\n  1 uncaught exception"),
    # a file that ended too early
    "ava, exit": (
        "  ✘ No tests found in b.test.mjs\n  ✔ a › adds\n  ─\n\n  1 test passed",
        "  ✘ Exiting due to process.exit() when running b.test.mjs\n  ─\n\n  1 test passed",
    ),
    "ava, crash": ("  ─\n\n  1 test passed", "  × b.mjs exited due to SIGSEGV\n\n  1 test passed"),
    "ava, tap": ("1..2\n# tests 2\n# pass 2\n# fail 0\n", "1..2\n# tests 2\n# pass 1\n# fail 1\n"),
    "cargo": ("test result: ok. 1 passed; 0 failed;", "test result: FAILED. 0 passed; 1 failed;"),
    "cargo, crash": (
        "test result: ok. 1 passed; 0 failed;\n\ntest result: ok. 0 passed; 0 failed;",
        "test result: ok. 1 passed; 0 failed;\n\nerror: test failed, to rerun pass `--test b`",
    ),
    "cargo, to its end": (
        "test result: ok. 1 passed; 0 failed;",
        "test result: ok. 1 passed; 0 failed;\n\nerror: 2 targets failed:\n    `--test b`",
    ),
    "go": (
        "ok  \tx\t0.003s\n?   \tx/c\t[no test files]",
        "ok  \tx\t0.003s\nFAIL\tx/b\t0.002s\nFAIL",
    ),
    "go, broken": ("ok  \tx\t(cached)", "ok  \tx\t(cached)\nFAIL\tx/b [build failed]\nFAIL"),
    "bun": (" 1 pass\n 0 fail\n 1 expect() calls", " 2 pass\n 1 fail\n 3 expect() calls"),
    "rspec": ("2 examples, 0 failures", "4 examples, 1 failure"),
    # some were skipped
    "unittest, some": ("Ran 2 tests in 0.0s\n\nOK (skipped=1)", "Ran 2 tests\n\nFAILED (errors=1)"),
    "mocha, some": ("  1 passing (2ms)\n  1 pending\n", "  1 passing\n  1 pending\n  1 failing\n"),
    "bun, some": (" 1 pass\n 1 skip\n 1 todo\n 0 fail", " 1 pass\n 1 skip\n 1 fail"),
    # the tests cover too little: bun does not say so
    "bun, coverage": (
        "a.py | b | c | d\n--|--|--|--\n\n 1 pass, 2 pass\n|--|--|--|--\n\n 1 pass\n 0 fail\n",
        "-----|---------|---------|----\n\n 1 pass\n 0 fail\n",
    ),
    "node, coverage": (
        "# pass 1\n# fail 0\n# cancelled 0\n# todo 0",
        "# pass 1\n# fail 0\n# cancelled 0\n# todo 0\n"
        "# Error: 66.67% function coverage does not meet threshold of 100%.",
    ),
    "jest, coverage": (
        "Test Suites: 1 passed, 1 total\nTests:       1 passed, 1 total",
        'Jest: Coverage for functions (50%) does not meet "global" threshold (100%)\n'
        "Test Suites: 1 passed, 1 total\nTests:       1 passed, 1 total",
    ),
    "jest 29, coverage": (
        "Test Suites: 1 passed, 1 total\nTests:       1 passed, 1 total",
        'Jest: "global" coverage threshold for functions (100%) not met: 50%\n'
        "Test Suites: 1 passed, 1 total\nTests:       1 passed, 1 total",
    ),
    "pytest, coverage": (
        "3 passed in 0.10s",
        "FAIL Required test coverage of 90% not reached. Total coverage: 50.00%\n3 passed in 0.10s",
    ),
    "coverage": (
        "3 passed in 0.10s\nTOTAL    4    0   100%",
        "3 passed in 0.10s\nTOTAL    4    2    50%\nCoverage failure: total of 50 is less than 90",
    ),
    "rspec, some": ("2 examples, 0 failures, 1 pending", "3 examples, 1 failure, 1 pending"),
}


#: What a runner prints that ends with 0 and has tested nothing.
NOTHING = {
    "pytest": "============ 2 skipped in 0.01s ============",
    "pytest -q": "2 skipped in 0.01s",
    "pytest --cache-show": "========== no tests ran in 0.00s ===========",
    "unittest": "Ran 0 tests in 0.000s\n\nOK",
    "unittest, skipped": "Ran 2 tests in 0.000s\n\nOK (skipped=2)",
    "node, tap": "# tests 2\n# pass 0\n# fail 0\n# cancelled 0\n# skipped 2",
    "node, spec": "ℹ tests 0\nℹ pass 0\nℹ fail 0",
    "jest": "No tests found, exiting with code 0",
    "jest -o": "No tests found related to files changed since last commit.",
    "jest, skipped": "Test Suites: 1 skipped, 0 of 1 total\nTests:       2 skipped, 2 total",
    "jest, to do": "Test Suites: 1 passed, 1 total\nTests:       1 skipped, 1 todo, 2 total",
    "vitest": "No test files found, exiting with code 0",
    "vitest, skipped": " Test Files  1 skipped (1)\n      Tests  2 skipped (2)",
    "vitest, to do": " Test Files  1 passed (1)\n      Tests  1 skipped | 1 todo (2)",
    "mocha": "  0 passing (0ms)\n",
    "mocha, pending": "  0 passing (2ms)\n  2 pending\n",
    "ava": "  1 test skipped\n  1 test todo",
    "ava, skipped": "  2 tests skipped",
    "ava, to do": "  2 tests todo",
    "rspec": "0 examples, 0 failures",
    "rspec, pending": "2 examples, 0 failures, 2 pending",
    "go": "?   \tx\t[no test files]",
    "go -run": "ok  \tx\t0.003s [no tests to run]",
    "cargo": "test a ... ignored\n\ntest result: ok. 0 passed; 0 failed; 1 ignored;",
    "bun": " 0 pass\n 1 skip\n 0 fail",
}


@pytest.mark.parametrize("behind", ["; ls", "\ngit status --short", " 2>&1; cd ..", " | tee x; ls"])
@pytest.mark.parametrize("runner", VERDICTS)
def test_a_command_behind_a_suite_takes_nothing_from_its_text(runner: str, behind: str) -> None:
    green, red = VERDICTS[runner]
    for command in (f"npx jest{behind}", f"cd x && timeout 60 npm test{behind}"):
        assert _suite_run_is_green(command, f"...\n{green}\n M a.js")
        assert not _suite_run_is_green(command, f"...\n{red}\n M a.js")
    for lost in (f"npx jest > x{behind}", f"npx jest | sed 1d{behind}"):
        assert not _suite_run_is_green(lost, f"...\n{VERDICTS['mocha'][0]}\n M a.js")


MOCHA = "  ✔ takes\n\n\n  2 passing (3ms)\n\n"


@pytest.mark.parametrize(
    "command",
    [
        "{}; {}",
        "for t in a b; do {} $t; done",
        "while read t; do {} $t; done < names",
        "check() { {} $1; }; check a; check b",
    ],
)
def test_of_several_runs_each_has_to_sum_up(command: str) -> None:
    several = command.replace("{}", "npx mocha")
    assert _suite_run_is_green("npx mocha a 2>&1 | tail -5", MOCHA)
    for text in (MOCHA, f"Error: Cannot find module 'x'\n{MOCHA}"):
        assert not _suite_run_is_green(f"({several}) 2>&1 | tail -5", text)
        assert not _suite_run_is_green(f"({several}) 2>&1 | cat", text)
        assert not _suite_run_is_green(command.replace("{}", "npx mocha | tail -5"), text)
    both = _suite_run_is_green(f"({several}) 2>&1 | cat", MOCHA + MOCHA)
    assert both is (command == "{}; {}")  # of a loop nobody knows how many there are


@pytest.mark.parametrize("runner", ["npm test", "pnpm test", "yarn test", "npm run test -ws"])
def test_a_script_of_a_package_may_run_several_suites(runner: str) -> None:
    """npm goes on when a package has failed, and what it says of that stands above the end."""
    said = "npm error Lifecycle script `test` failed with error:\nnpm error code 1\n"
    for wrapped in (runner, f"timeout 60 {runner}", f"uv run {runner}"):
        assert not _suite_run_is_green(f"{wrapped} 2>&1 | tail -5", MOCHA)
        assert _suite_run_is_green(f"{wrapped} 2>&1 | tail -20", MOCHA)  # that is all of it
        assert not _suite_run_is_green(f"{wrapped} 2>&1 | tail -20", said + MOCHA)
    for as_before in (f"{runner} 2>&1 | tail -5", f"{runner}\nls | wc -l"):
        assert _suite_run_is_green(as_before, f"x\n{GREEN}\n5")
    assert _suite_run_is_green("yarn mocha 2>&1 | tail -5", MOCHA)


@pytest.mark.parametrize(
    ("said", "green"),
    [
        ("", True),
        ("done", True),
        ("exit: 0", True),
        ("Snapshots:   0 total\n0 errors, no failures", True),
        ("\nError: Cannot find module './b.test.js'", False),
        ("src/a.ts(3,7): error TS2322: Type 'string' is not assignable", False),
        ("exit code: 2", False),
        ("exit=1", False),
        ("error Command failed with exit code 1.", False),
        (" ELIFECYCLE  Test failed. See above for more details.", False),
        ("npm ERR! Test failed.  See above for more details.", False),
        ("sh: 1: tsc: not found", False),
    ],
)
def test_what_a_script_does_behind_its_tests_may_fail(said: str, green: bool) -> None:
    """``mocha && tsc``: the tests pass, and the script fails."""
    text = f"{MOCHA}{said}\n[exit code: 0]"
    assert _suite_run_is_green("timeout 60 npm test; echo done", text) is green
    assert _suite_run_is_green("timeout 60 npm test 2>&1 | tail -30", text) is green


@pytest.mark.parametrize(
    "said",
    [
        "npm error Lifecycle script `test` failed with error:",
        "npm ERR! Lifecycle script `test` failed with error:",
        "npm ERR! Test failed.  See above for more details.",
        " ELIFECYCLE  Test failed. See above for more details.",
        "error Command failed with exit code 1.",
    ],
)
def test_a_script_that_failed_says_so_anywhere(said: str) -> None:
    """Even where only a part of the text is left, or the package behind it is well."""
    for command, text in (("npm test\nls", MOCHA), ("npm test 2>&1 | tail -3", f"{GREEN}\n")):
        assert _suite_run_is_green(command, f"{text}\n{text}")
        assert not _suite_run_is_green(command, f"{text}{said}\n{text}")


def test_what_another_command_prints_is_no_trouble() -> None:
    """Only a script may go on behind its tests, and not where that counted before ADR-0460."""
    listed = f"{MOCHA}{MOCHA}error.log\n"
    assert _suite_run_is_green("npx mocha a; npx mocha b; ls", listed)
    assert _suite_run_is_green("npm test\nls", listed)
    assert not _suite_run_is_green("npm test; ls", listed)
    assert _suite_run_is_green("npm test; ls", f"{MOCHA}Error: as it should\n{MOCHA}a.js")


UNITTEST = "..\n------\nRan 2 tests in 0.000s\n\nOK\n"


@pytest.mark.parametrize(
    ("command", "text", "green"),
    [
        # Its errors don't go through the pipe, and unittest prints nothing else.
        ("python3 -m unittest | tail -2", UNITTEST, True),
        ("cd x && python3 -m unittest | tail -2", UNITTEST, True),
        ("export X=1; set -e; python3 -m unittest | tail -2", UNITTEST, True),
        ("ls; python3 -m unittest | tail -2", UNITTEST, False),
        ("python3 -m unittest > /dev/null; ls", f"{UNITTEST}a.py", True),
        ("python3 -m unittest > log; ls", f"{UNITTEST}a.py", False),
        # Ten lines, unless it says how many.
        ("npm test 2>&1 | tail", MOCHA, True),
        ("npm test 2>&1 | tail", "x\n" * 5 + MOCHA, False),
        ("npm test 2>&1 | tail -q", MOCHA, False),
        # What a shell runs ends where the shell's text does.
        ("bash > log 2>&1 <<E\nnpx mocha\nE\ntail -5 log", MOCHA, True),
        ("bash > log 2>&1 <<E\nnpx mocha\nE\ntail -3 log", MOCHA[-20:], False),
        ("ls; npx mocha | Select-Object -Last 5; cd ..", f"a.js\n{MOCHA}", True),
        ("ls; npx mocha | select-object -last 5; cd ..", f"a.js\n{MOCHA}", True),
        ("ls; npx mocha | select-object -last 2; cd ..", f"a.js\n{MOCHA}", False),
    ],
)
def test_how_much_of_a_text_is_shown(command: str, text: str, green: bool) -> None:
    assert _suite_run_is_green(command, text) is green


@pytest.mark.parametrize("runner", VERDICTS)
def test_a_runners_own_summary_is_read(runner: str) -> None:
    green, red = VERDICTS[runner]
    assert _suite_run_is_green("npm test; echo done", f"...\n{green}\ndone")
    assert not _suite_run_is_green("npm test; echo done", f"...\n{red}\ndone")
    assert _suite_run_is_green("npm test", f"...\n{green}")


#: What a test may be called, and what the program that it tests may print.
TALK = [
    *("retries after 3 failures", "it may fail 3 times", "1 failing case is kept", "0 pass so far"),
    *("cancelled 2 orders", "2 unhandled rejections were logged", "5 tests failed before", "fail"),
    *("KeyboardInterrupt is handled", "FAIL is printed", "FAILED (as it should)", "!!! stop !!!"),
    *("the coverage does not meet the bar", "2 skipped rows", "no tests found in the archive"),
    *("child exiting with code 0", "2 passing trains", "5 tests passed the exam", "Test Files 3"),
    *("fail a.py", "pass 0 times", "1 test skipped it", "it stops with KeyboardInterrupt"),
    *("then RSpec is shutting down", f"it prints {' stop ':!^80}", "the sign ✘ marks a stop"),
    *("0 passing cars", "see (to show a full traceback on KeyboardInterrupt use it)"),
    *("says npm error Lifecycle script `x` failed", "says ELIFECYCLE  Test failed", "!" * 70 + "?"),
    *("an error Command failed with exit code 3", f"{' stop ':!^80} and goes on"),
]


@pytest.mark.parametrize("runner", VERDICTS)
def test_no_name_of_a_test_is_a_verdict(runner: str) -> None:
    green, red = VERDICTS[runner]
    for talk in TALK:
        for command in ("npm test; echo done", "npm test 2>&1 | tail -99", "npx jest; echo done"):
            for text, good in ((green, True), (red, False)):
                shown = f"  ✔ {talk}\n    {talk}\n{talk}\n{text}\ndone"
                assert _suite_run_is_green(command, shown) is good, (command, talk)


def _told(text: str, behind: str) -> str:
    """As where a test prints what another run said."""
    return "\n".join(f"it said: {line}{behind}" for line in text.splitlines())


@pytest.mark.parametrize("behind", ["", " so far"])
@pytest.mark.parametrize("runner", VERDICTS)
def test_a_summary_inside_of_a_line_is_none(runner: str, behind: str) -> None:
    """But for what was read there before ADR-0460: `2 passed`, `1 failed` and `1 error`."""
    green, red = VERDICTS[runner]
    hidden = "npx jest; echo done"
    before = re.search(r"\d passed", green) and not runner.startswith("cargo")
    assert _suite_run_is_green(hidden, _told(green, behind)) is bool(before)
    assert _suite_run_is_green(hidden, f"{_told(green, behind)}\n{green}\n")
    if not re.search(r"[1-9] (?:failed|error)", red):
        assert _suite_run_is_green(hidden, f"{_told(red, behind)}\n{green}\n")


@pytest.mark.parametrize(
    ("command", "text"),
    [
        ("npx jest | tail -2", "Ran 2 tests in 0.0s\n\nOK"),
        ("npx jest | tail -2", "pass 2\nfail 0\ncancelled 0"),
        ("npx jest | tail -2", "2 pass\n0 fail"),
        ("npx jest | tail -2", "2 passing (2ms)\n\n"),
        ("npx jest; echo done", "2 tests passed"),
        ("npx jest; echo done", "pass 2\nfail 0"),
    ],
)
def test_a_summary_of_which_one_line_is_told_is_none(command: str, text: str) -> None:
    assert _suite_run_is_green(command, f"...\n{text}")
    assert not _suite_run_is_green(command, f"...\nit said: {text}")
    if "Ran" not in text:
        assert not _suite_run_is_green(command, f"...\n{text.rstrip()} so far\n\n")


@pytest.mark.parametrize("runner", NOTHING)
def test_a_line_that_tells_of_a_run_without_tests_is_none(runner: str) -> None:
    for behind in ("", " so far"):
        assert _suite_run_is_green("npm test", _told(NOTHING[runner], behind))


@pytest.mark.parametrize(
    "talk", [*TALK, "✘ marks a stop", "RSpec is shutting down", "KeyboardInterrupt"]
)
def test_a_suite_that_sums_up_in_words_of_its_own_counts_by_its_status(talk: str) -> None:
    for text in (talk, f"checks 3 parts\n{talk}\nall is well"):
        assert _suite_run_is_green("npm test", text)
        assert not _suite_run_is_green("npm test; echo done", text)


#: The whole text of red runs whose tests passed, as far as the runner counts them.
RED_ENDS = {
    "node": "TAP version 13\nok 1 - adds\nnot ok 2 - never ends\n1..2\n# tests 2\n# suites 0\n"
    "# pass 1\n# fail 0\n# cancelled 1\n# skipped 0\n# todo 0\n# duration_ms 64.6",
    "node, coverage": "TAP version 13\nok 1 - adds\n1..1\n# tests 1\n# suites 0\n# pass 1\n"
    "# fail 0\n# cancelled 0\n# skipped 0\n# todo 0\n# duration_ms 64.6\n"
    "# Error: 66.67% function coverage does not meet threshold of 100%.",
    "ava": "\n  ✘ Exiting due to process.exit() when running b.test.mjs\n\n  Error: Unexpected\n"
    "\n  ✘ No tests found in b.test.mjs\n  ✔ a › adds\n  ─\n\n  1 test passed",
    "ava, uncaught": "  ✔ a › adds\n  ─\n\n  1 test passed\n  1 uncaught exception",
    "ava, tap": "ok 1 - a › adds\nnot ok 2 - b.mjs exited\n\n1..2\n# tests 2\n# pass 1\n# fail 1",
    "vitest": "\n Test Files  2 passed (2)\n      Tests  2 passed (2)\n     Errors  1 error\n"
    "   Start at  22:48:08\n   Duration  291ms",
    "jest": "FAIL ./b.test.js\n\nTest Suites: 1 failed, 1 passed, 2 total\n"
    "Tests:       1 passed, 1 total\nSnapshots:   0 total\nTime:        1.239 s",
    "mocha": "  ✔ adds\n  1) takes\n\n  1 passing (4ms)\n  1 failing\n\n  1) takes:\n     Error",
    "bun": "(fail) takes\n\n 1 pass\n 1 fail\n 1 error\nRan 2 tests across 2 files. [86.00ms]",
    "unittest": "FAIL: test_b\n-----\nRan 2 tests in 0.001s\n\nFAILED (failures=1)",
    "rspec": "Failures:\n\n  1) b\n\nFinished in 0.01 seconds\n2 examples, 1 failure",
    "cargo": "running 1 test\ntest adds ... ok\n\ntest result: ok. 1 passed; 0 failed;\n\n"
    "running 1 test\nerror: test failed, to rerun pass `--test b`\n\nCaused by:\n"
    "  process didn't exit successfully: `b` (signal: 6, SIGABRT: process abort signal)",
    "go": "ok  \tx/a\t0.003s\n--- FAIL: TestB (0.00s)\n    b_test.go:3: no\nFAIL\n"
    "FAIL\tx/b\t0.002s\n?   \tx/c\t[no test files]\nFAIL",
    # stopped, or its tests cover too little
    "pytest, stopped": f".\n{' KeyboardInterrupt ':!^80}\n/x/test_b.py:2: KeyboardInterrupt\n"
    "(to show a full traceback on KeyboardInterrupt use --full-trace)\n1 passed in 0.19s",
    "pytest, coverage": "test_a.py .     [100%]\n\nTOTAL        6      3    50%\n"
    "FAIL Required test coverage of 100% not reached. Total coverage: 50.00%\n"
    "============================== 1 passed in 0.04s ===============================",
    "jest, coverage": " lib.js   |      40 |        0 |      50 |     100 | 1\n"
    'Jest: Coverage for functions (50%) does not meet "global" threshold (100%)\n'
    "Test Suites: 1 passed, 1 total\nTests:       1 passed, 1 total\nSnapshots:   0 total\n"
    "Time:        0.353 s\nRan all test suites.",
    "bun, coverage": " lib.js    |   50.00 |  100.00 | \n"
    "-----------|---------|---------|-------------------\n\n 1 pass\n 0 fail\n"
    " 1 expect() calls\nRan 1 test across 1 file. [10.00ms]",
}


@pytest.mark.parametrize("runner", RED_ENDS)
def test_no_cut_makes_a_red_suite_green(runner: str) -> None:
    lines = RED_ENDS[runner].splitlines()
    shown = {f"tail -{n}": lines[-n:] for n in range(1, len(lines) + 9)}
    shown |= {f"head -{n}": lines[:n] for n in range(1, len(lines) + 9)}
    for word in ("pass", "est", "pass|fail"):
        shown[f"grep -E '{word}'"] = [line for line in lines if re.search(word, line)]
    for filtered, left in shown.items():
        text = "\n".join([*left, "[exit code: 0]"])
        assert not _suite_run_is_green(f"npx x-test 2>&1; npx jest 2>&1 | {filtered}", text)
        assert not _suite_run_is_green(f"timeout 60 npm test 2>&1 | {filtered}", text), filtered
        # What stands above the summary here is no line of the suite.
        for cut in (filtered, "tail -c 99", "tail -n +9") if left != lines else (filtered,):
            assert not _suite_run_is_green(f"ls; npx jest 2>&1 | {cut}", f"src\n{text}"), cut


AVA = "\n  ✔ b › takes\n  ✔ a › adds\n  ─\n\n  2 tests passed\n[exit code: 0]"
CUTS = [
    *("| tail -6", "| tail -c 200", "| tail -n +3", "| head -6", "> x; sed 1d x"),
    *("| grep passed", "| grep -9 passed"),
]


@pytest.mark.parametrize("runner", ["npx ava", "npm test", "timeout 60 npm test"])
def test_a_summary_that_leaves_something_open_counts_if_the_text_is_whole(runner: str) -> None:
    """Of ava, cargo and Go, what went wrong may stand far away, or be cut away."""
    go = "?   \tx/b\t[no test files]\nok  \tx\t0.003s\n\n\n\n\n[exit code: 0]"
    for text in (AVA, go, go.replace("0.003s", "(cached)\tcoverage: 50.0% of statements")):
        for whole in (
            *("; echo done", "; exit 0", "; printf ok", "|| true", "|| :"),
            *("| tee log", "| cat", "2>&1 | tail -7", "| head -n 9"),
        ):
            assert _suite_run_is_green(f"git log | tail -3; {runner} {whole}", text), whole
        for cut in CUTS:
            assert not _suite_run_is_green(f"{runner} {cut}", text), cut
        assert not _suite_run_is_green(f"{runner}; echo done", text, cut=True)


def test_the_last_part_of_a_cargo_run_is_enough_where_it_was() -> None:
    """It tests the examples of the documentation, which are often none."""
    line = "test result: ok. {} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out;"
    end = f"   Doc-tests x\n\nrunning 0 tests\n\n{line.format(0)}\n\n[exit code: 0]"
    first = f"test adds ... ok\n\n{line.format(1)}\n\n     Running tests/b.rs\n[exit code: 0]"
    for text in (end, first):
        assert _suite_run_is_green("cargo test 2>&1 | tail -5", text)
        assert not _suite_run_is_green("timeout 60 cargo test 2>&1 | tail -5", text)
        red = f"{text}\nerror: 1 target failed:\n    `--test b`"
        assert not _suite_run_is_green("cargo test --no-fail-fast 2>&1 | tail -9", red)
    assert not _suite_run_is_green("cargo test; echo done", end)
    assert not _suite_run_is_green("cargo test", end)


def test_the_end_of_a_text_is_enough_if_it_begins_above_the_summary() -> None:
    """Right above it stands that pytest was stopped, or that the tests cover too little."""
    code = "[exit code: 0]"
    for text in ("# pass 1\n# fail 0\n# cancelled 0", GREEN, "  2 passing (2ms)\n", BUN):
        for new in ("timeout 60 node --test 2>&1 |", "npx jest |"):
            for some, enough in (("tail -1", True), ("tail -c 99", True), ("tail -n +2", True)):
                assert _suite_run_is_green(f"{new} {some}", f"x\n{text}\n{code}") is enough
                assert not _suite_run_is_green(f"{new} {some}", f"\n{text}\n{code}")
            for gap in ("head -1", "grep .", "sed 1d", "tail -99 | grep .", "grep . | tail -1"):
                assert not _suite_run_is_green(f"{new} {gap}", f"x\n{text}\n{code}")
            assert _suite_run_is_green(f"{new} tail -9", f"{text}\n{code}")  # it is whole
            assert not _suite_run_is_green(f"{new} tail -1", f"x\n{text}\n{code}", cut=True)
    for as_before in ("tail -1", "grep passed", "head -1"):
        assert _suite_run_is_green(f"npm test 2>&1 | {as_before}", f"{GREEN}\n{code}")


@pytest.mark.parametrize(
    ("command", "text", "green"),
    [
        ("python -m unittest 2>&1 | tail -4", "Ran 2 tests in 0.000s\n\nOK", True),
        ("python -m unittest 2>&1 | tail -4", "Ran 2 tests in 0.000s\n\nFAILED (errors=1)", False),
        ("npm test 2>&1 | tail -4", "a.py:3: KeyboardInterrupt\n1 passed in 3.68s", False),
        ("npx mocha | Select-Object -Last 2", "  ✔ a\n\n  2 passing (2ms)\n\n", True),
        ("npx mocha | Select-Object -First 2", "  ✔ a\n\n  2 passing (2ms)\n\n", False),
        ("npx mocha | Select-Object -Last 2", "  ✔ a\n  2 passing (2ms)\n  1 failing\n\n", False),
        ("npm test", "0 examples, 0 failures\n", False),
        ("npm test", "it said: ok  \tx\t0.003s\n?   \tx\t[no test files]\n", False),
    ],
)
def test_the_line_ends_of_windows_are_read(command: str, text: str, green: bool) -> None:
    written = ToolCall(id="w", name="write_file", arguments={"path": "lib.py"})
    ran = ToolCall(id="b", name="bash", arguments={"command": command})
    for shown in (text, text.replace("\n", "\r\n")):
        cursor = RecipeCursor(enabled=True)
        cursor.observe([written], [ToolResultBlock(tool_use_id="w", output="Wrote lib.py")])
        cursor.observe([ran], [ToolResultBlock(tool_use_id="b", output=shown)])
        assert bool(cursor.verified) is green


@pytest.mark.parametrize(
    "line", ["Tests:       2 passed, 2 total\nSnapshots:   0 total", "      Tests  2 passed (2)"]
)
def test_the_count_of_the_tests_alone_is_enough_where_it_was(line: str) -> None:
    """`| tail -4` leaves no more of jest's summary, or of vitest's. A file that failed to load is
    not on it, but `node a.test.js`, which the harness would run instead, cannot work."""
    for command in ("npm test 2>&1 | tail -4", "cd x && yarn test | grep Tests"):
        assert _suite_run_is_green(command, line)
        assert not _suite_run_is_green(command, line.replace("2 passed", "1 failed, 1 passed"))
    for command in (
        "npx jest 2>&1 | tail -4",
        "timeout 60 npm test | tail -4",
        "npm test; echo ok",
    ):
        assert not _suite_run_is_green(command, line)
    files = "x\n Test Files  2 passed (2)"
    assert _suite_run_is_green("npm test 2>&1 | tail -1", files)
    assert not _suite_run_is_green("npx vitest run 2>&1 | tail -1", files)
    # One of these counts is whole, the other is not.
    both = f"{line}\n\nTest Suites: 1 passed, 1 total\nTests:       1 passed, 1 total"
    assert not _suite_run_is_green("npx jest 2>&1 | tail -9", both)


def test_the_start_of_a_long_text_does_not_say_that_nothing_was_tested() -> None:
    start = "No tests found, exiting with code 0\n\n> b@1.0.0 test\n"
    assert _suite_run_is_green("npm test", start, cut=True)
    assert _executed_targets("npx jest a.py -t x", {"a.py"}, start, cut=True)
    assert not _suite_run_is_green("npm test", start)
    assert not _suite_run_is_green("npm test | cat", start, cut=True)
    assert not _executed_targets("npx jest a.py -t x", {"a.py"}, start)


@pytest.mark.parametrize("runner", NOTHING)
def test_a_run_that_tested_nothing_is_no_green_suite(runner: str) -> None:
    assert not _suite_run_is_green("npm test", f"...\n{NOTHING[runner]}")
    assert not _suite_run_is_green("npm test; echo done", f"...\n{NOTHING[runner]}\ndone")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "?   \tx/sub\t[no test files]\nok  \tx\t0.003s",
        "ok  \tx\t(cached)\nok  \tx/sub\t0.003s [no tests to run]",
        "test result: ok. 1 passed; 0 failed;\nDoc-tests x\ntest result: ok. 0 passed; 0 failed;",
        "No tests found, exiting with code 0\n\nTests:       2 passed, 2 total",
        "Tests:       2 skipped, 2 total\n\nTests:       1 skipped, 1 passed, 2 total",
        "  ✘ No tests found in b.test.mjs\n  ✔ a › adds\n  ─\n\n  1 test passed",
        "not ok 1 - No tests found in b.test.mjs\nok 2 - a › adds\n\n# pass 1\n# fail 1",
        "0 passing (0ms)\n\n  2 passing (1ms)",
        "1..0\n# tests 0\n# pass 0\n# fail 0\n\n1..2\n# tests 2\n# pass 2\n# fail 0",
    ],
)
def test_one_part_of_a_run_with_no_test_does_not_undo_the_rest(text: str) -> None:
    assert _suite_run_is_green("npm test", text)


@pytest.mark.parametrize(
    "text",
    [
        "Ran 3 tests in 0.001s",
        # These say on another line what failed, which was cut off.
        "  2 passing (2ms)",
        "  2 passing (2ms)\n[exit code: 0]",
        "  2 passing (2ms)\n  1 pending\n[exit code: 0]",
        "# pass 2",
        "# pass 2\n# fail 0\n[exit code: 0]\n# cancelled 1",
        " 2 pass",
        "Tests:       2 passed, 2 total\nSnapshots:   0 total\nTime:        0.421 s",
        "      Tests  2 passed (2)\n   Start at  22:48:08",
        # Stopped, and summed up all the same.
        "!!!!!!!! KeyboardInterrupt !!!!!!!!\n/x/a.py:3: KeyboardInterrupt\n1 passed in 3.68s",
        "a.py:3: KeyboardInterrupt\n1 passed in 3.68s",
        f"{' stopping after 1 failures ':!^80}\n2 passed in 3.68s",
        "  × Exiting due to SIGINT\n\n  2 tests were pending in a.test.mjs\n\n  1 test passed",
        "RSpec is shutting down and will print the summary report...\n2 examples, 0 failures",
        "ok  \tx\t0.003s\n--- FAIL: TestB (0.00s)\nFAIL\tx/bad\t0.003s",
        "FAIL src/b.test.js\n3 passed",
        # Another part of it was red.
        "# pass 2\n# fail 0\n\n# pass 1\n# fail 1",
        "# pass 2\n# fail 0\n# cancelled 0\n\n# pass 1\n# fail 1\n# cancelled 0",
        " 2 pass\n 0 fail\n\n 1 pass\n 1 fail",
        "  2 tests passed\n\n  1 test passed\n  1 test failed",
        "2 examples, 0 failures\n\n4 examples, 1 failure",
        "4 examples, 1 failure\n\n2 examples, 0 failures",
        "Ran 2 tests in 0.000s\n\nOK\n\nFAILED (unexpected successes=1)",
        "Ran 2 tests in 0.000s\n\nFAILED (failures=1)\n\nRan 2 tests in 0.000s\n\nOK",
        "FAILED tests/test_a.py::test_b - assert 0\n3 passed",
        "3 passed, 1 error in 0.10s",
        "3 passed in 0.10s\nErrors during collection",
        "Errors during collection\n3 passed in 0.10s",
        "3 passed in 0.10s\n\nno tests ran in 0.01s",
        f"{' _pytest.outcomes.Exit: enough ':!^80}\n2 passed in 3.68s",
        "(to show a full traceback on KeyboardInterrupt use --full-trace)\n1 passed in 3.68s",
        "  2 tests passed\n  1 unhandled rejection",
    ],
)
def test_a_summary_that_leaves_it_open_is_no_verdict(text: str) -> None:
    assert not _suite_run_is_green("npm test; echo done", text)


# ── what a command writes ────────────────────────────────────────────────────────


def test_a_line_in_a_document_writes_no_script() -> None:
    readme = "cat > README.md <<'E'\nFirst:\nsetup && cp config.example.py config.py\nE"
    assert _shell_write_targets(readme) == ["README.md"]
    # What the command can run still counts: a script's text, or what a shell reads.
    script = "cat > new.sh <<'E'\nmkdir x && cp a.py b.py && ls\nE"
    assert _shell_write_targets(script) == ["new.sh", "b.py"]
    for shell in ("bash", "pwsh", "powershell"):
        assert _shell_write_targets(f"{shell} <<'E'\ntrue && cp a.py b.py && ls\nE") == ["b.py"]


# ── whole turns ──────────────────────────────────────────────────────────────────


class _Model(Provider):
    """Makes one call per answer, or a list of them at once, then only says that it is done."""

    def __init__(self, *calls: ToolCall | list[ToolCall]) -> None:
        self._calls = list(calls)
        self.answers = 0

    async def acomplete(self, messages: list[Message], **_: Any) -> LLMResult:
        self.answers += 1
        if not self._calls:
            return LLMResult(text="Everything works.")
        call = self._calls.pop(0)
        if isinstance(call, list):
            return LLMResult(tool_calls=call)
        if call.name == "TaskOutput":  # about the command that was started last
            (last,) = (b for b in messages[-1].blocks if isinstance(b, ToolResultBlock))
            arguments = {**call.arguments, "task_id": (last.data or {})["task_id"]}
            call = call.model_copy(update={"arguments": arguments})
        if call.name == "says":  # no call, but its word from here on
            self._calls.append(call)
            return LLMResult(text=call.arguments["word"])
        return LLMResult(tool_calls=[call])

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(supports_tools=True, context_window=8192)


def _turn(root: Path, streaming: bool, *calls: ToolCall | list[ToolCall]) -> tuple[str, int]:
    """Why a turn that makes these calls ended, and how often the model answered."""
    model = _Model(*calls)
    loop = AgentLoop(
        model,
        default_registry(),
        Session(cwd=str(root), model="test"),
        permission_policy=PermissionPolicy(PermissionMode.ALLOW),
        workspace_root=root,
        settings=Settings(),
        max_iterations=20,
    )

    async def turn() -> str:
        if not streaming:
            return (await loop.arun_turn("write it and test it")).stop_reason
        done = [e async for e in loop.astream_turn("write it and test it")]
        assert isinstance(done[-1], AgentDone)
        return done[-1].stop_reason

    stopped = asyncio.run(turn())
    print(*loop.session.messages, sep="\n")  # shown when a test fails: what the shell answered
    return stopped, model.answers


def _project(root: Path, *, good: bool, says: str = "", runner: str = "pytest") -> ToolCall:
    """A project whose suite passes or fails, and the call that writes its script. Both leave a
    mark whenever they run."""
    (root / "bin").mkdir()
    suite = root / "bin" / runner
    verdict = f"echo '{says or (GREEN if good else RED)}'\nexit {0 if good else 1}\n"
    suite.write_text(f"#!/bin/sh\necho x >> suite.log\n{verdict}", encoding="utf-8", newline="\n")
    suite.chmod(suite.stat().st_mode | stat.S_IXUSR)
    core = f"open('core.log', 'a').write('x\\n')\nraise SystemExit({0 if good else 1})\n"
    return ToolCall(id="w", name="Write", arguments={"file_path": "core.py", "content": core})


def _bash(command: str, **arguments: Any) -> ToolCall:
    return ToolCall(id="b", name="Bash", arguments={"command": command, **arguments})


def _says(word: str) -> ToolCall:
    return ToolCall(id="s", name="says", arguments={"word": word})


def _marks(root: Path, name: str) -> int:
    log = root / f"{name}.log"
    return len(log.read_text().split()) if log.exists() else 0


NO_SUITE = [
    "bin/pytest --collect-only",
    "cat > README.md <<'E'\nsetup && pytest\nE",
    "ls bin/pytest",
]


@BOTH
@pytest.mark.parametrize("command", [*SPEAKS, *HIDES, *NO_SUITE])
def test_no_turn_completes_on_a_red_suite(command: str, streaming: bool, tmp_path: Path) -> None:
    write = _project(tmp_path, good=False)
    stop, _ = _turn(tmp_path, streaming, write, _bash(command.replace("{}", "bin/pytest -q")))
    assert stop == "recipe_stalled"


@BOTH
@pytest.mark.parametrize("command", [*SPEAKS, *HIDES[:6], HIDES[7], HIDES[9]])
def test_a_green_suite_is_enough(command: str, streaming: bool, tmp_path: Path) -> None:
    """However it is spelled: it runs once, the script is not run on top, and no answer is lost."""
    write = _project(tmp_path, good=True)
    end = _turn(tmp_path, streaming, write, _bash(command.replace("{}", "X=1 bin/pytest -q")))
    assert end == ("completed", 3)
    assert (_marks(tmp_path, "suite"), _marks(tmp_path, "core")) == (1, 0)


@BOTH
@pytest.mark.parametrize(
    "command", ["bin/mocha", "bin/mocha || echo failed", "bin/mocha; echo ok", "bin/mocha\nls ."]
)
def test_mochas_summary_is_read_as_the_shell_tool_returns_it(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    green, red = VERDICTS["mocha"]
    for good, says in ((True, green), (False, red)):
        root = tmp_path / str(good)
        root.mkdir()
        write = _project(root, good=good, says=says, runner="mocha")
        stop, _ = _turn(root, streaming, write, _bash(command))
        assert (stop, _marks(root, "suite")) == ("completed" if good else "recipe_stalled", 1)
        assert not good or _marks(root, "core") == 0


@BOTH
@pytest.mark.parametrize("names", ["", " core.py -t nothing"])
@pytest.mark.parametrize("runner", ["jest", "jest, skipped", "mocha"])
def test_a_suite_that_tested_nothing_does_not_pass(
    runner: str, names: str, streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=False)
    suite = tmp_path / "bin" / "jest"
    (tmp_path / "bin" / "pytest").rename(suite)
    suite.write_text(f"#!/bin/sh\necho '{NOTHING[runner]}'\n", encoding="utf-8", newline="\n")
    end = _turn(tmp_path, streaming, write, _bash(f"bin/jest{names}"))[0]
    assert end == "recipe_stalled"


@BOTH
@pytest.mark.parametrize("good", [True, False], ids=["green", "red"])
@pytest.mark.parametrize("command", ["{} > out.txt 2>&1; echo done", "{} > out.txt 2>&1\nls"])
def test_a_suite_whose_text_nobody_sees_is_settled_by_its_test_file(
    command: str, good: bool, streaming: bool, tmp_path: Path
) -> None:
    """The harness runs the file by name, which speaks for the scripts as well. They run no more."""
    tested = f"import core\n\n\ndef test_core():\n    assert core.two() == {2 if good else 3}\n"
    scripts = {
        "test_core.py": tested,
        "core.py": "open('core.log', 'a').write('x\\n')\n\n\ndef two():\n    return 2\n",
    }
    writes = [
        ToolCall(id=name, name="Write", arguments={"file_path": name, "content": text})
        for name, text in scripts.items()
    ]
    run = _bash(command.replace("{}", f'"{sys.executable}" -m pytest -q'))
    end, answers = _turn(tmp_path, streaming, *writes, run)
    assert end == ("completed" if good else "recipe_stalled")
    assert not good or answers == 5  # no question
    assert _marks(tmp_path, "core") == 2  # for the two test runs


@BOTH
@pytest.mark.parametrize(("arguments", "answers"), [("-q test_core.py", 3), ("-q", 4)])
def test_a_test_file_that_skips_its_only_test_can_be_finished(
    arguments: str, answers: int, streaming: bool, tmp_path: Path
) -> None:
    """A suite that tested nothing is no green suite, so the harness then runs the file by name."""
    content = "import pytest\n\n\n@pytest.mark.skip\ndef test_core():\n    assert False\n"
    write = ToolCall(
        id="w", name="Write", arguments={"file_path": "test_core.py", "content": content}
    )
    run = _bash(f'"{sys.executable}" -m pytest {arguments}')
    assert _turn(tmp_path, streaming, write, run) == ("completed", answers)


@BOTH
@pytest.mark.parametrize(
    ("runner", "command", "ended"),
    [
        ("node", "bin/npm test 2>&1 | tail -12", "recipe_stalled"),
        ("node", "timeout 20 bin/npm test 2>&1 | tail -6", "recipe_stalled"),
        ("ava", "bin/npm test 2>&1 | tail -6", "recipe_stalled"),
        ("ava", "bin/npm test 2>&1 | tail -20", "recipe_stalled"),
        ("vitest", "timeout 20 bin/npm test 2>&1 | grep passed", "recipe_stalled"),
    ],
)
@pytest.mark.parametrize("behind", [False, True], ids=["waited for", "in the background"])
def test_a_red_suite_whose_tests_passed_does_not_pass(
    behind: bool, runner: str, command: str, ended: str, streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=False, says=RED_ENDS[runner], runner="npm")
    runs = [_bash(command, run_in_background=True), ITS_END] if behind else [_bash(command)]
    assert _turn(tmp_path, streaming, write, *runs)[0] == ended
    assert _marks(tmp_path, "suite") == 1


@BOTH
@pytest.mark.parametrize("command", ["bin/npm test 2>&1 | tail -4", "bin/npm test | grep Tests:"])
def test_a_green_jest_suite_is_enough_by_its_last_lines(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    """The harness would run the test file by itself, which cannot work, until the turn stalled."""
    says = "Test Suites: 1 passed, 1 total\nTests:       2 passed, 2 total\nSnapshots:   0 total"
    write = _project(tmp_path, good=True, says=f"{says}\nTime:        0.4 s\nDone.", runner="npm")
    assert _turn(tmp_path, streaming, write, _bash(command)) == ("completed", 3)
    assert (_marks(tmp_path, "suite"), _marks(tmp_path, "core")) == (1, 0)


@BOTH
@pytest.mark.parametrize("good", [True, False])
def test_a_suite_with_a_long_text_ends_as_its_status_says(
    good: bool, streaming: bool, tmp_path: Path
) -> None:
    """The gate is shown the start of it only, where the first package has no test."""
    says = "No tests found, exiting with code 0\n" + "a line of the second package\n" * 2_000
    write = _project(tmp_path, good=good, says=says, runner="npm")
    stop, answers = _turn(tmp_path, streaming, write, _bash("bin/npm test"))
    assert (stop, answers == 3) == ("completed" if good else "recipe_stalled", good)
    assert (_marks(tmp_path, "suite"), _marks(tmp_path, "core") > 0) == (1, not good)


@BOTH
def test_a_red_suite_whose_text_a_small_window_cuts_does_not_pass(
    streaming: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The middle of the text is left out there, which is what says that a package failed."""
    monkeypatch.setattr(AgentLoop, "_window", lambda _: 8_192)
    many = "  ✔ a test with a name that is long enough to fill a small window\n" * 80
    says = f"{many}\n  1 passing (4ms)\n  1 failing\n\n{many}\n  80 passing (9ms)\n"
    write = _project(tmp_path, good=False, says=says, runner="mocha")
    ran = _bash("bin/mocha 2>&1 | tee x.txt")
    assert _turn(tmp_path, streaming, write, ran)[0] == "recipe_stalled"
    assert _marks(tmp_path, "suite") == 1


@BOTH
def test_a_failing_script_in_the_background_does_not_pass(streaming: bool, tmp_path: Path) -> None:
    """That it started behind `X=1` shows nothing. The harness does not run it again (ADR-0455)."""
    write = _project(tmp_path, good=False)
    start = _bash(f'X=1 "{sys.executable}" core.py', run_in_background=True)
    assert _turn(tmp_path, streaming, write, start, ITS_END)[0] == "recipe_stalled"
    assert _marks(tmp_path, "core") == 1


@BOTH
def test_a_script_that_failed_in_a_shells_here_document_is_not_run_again(
    streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=False)
    ran = _bash(f"bash <<'E'\n\"{sys.executable}\" core.py\nE")
    assert _turn(tmp_path, streaming, write, ran)[0] == "recipe_stalled"
    assert _marks(tmp_path, "core") == 1


#: Waits for the background command that was just started.
ITS_END = ToolCall(id="t", name="TaskOutput", arguments={"timeout": 60_000})
_NOTHING = "No tests found, exiting with code 0"


@pytest.mark.parametrize(
    ("command", "stands", "enough"),
    [
        # Nobody has seen it end: it counts where it did before ADR-0460.
        ("npm test -s; echo done", ("running", None, ""), True),
        ("npm test -s; echo done", ("killed", 143, ""), True),
        ("npm test -s; echo done", None, True),
        ("npx jest; echo done", ("running", None, ""), False),
        ("npx jest", ("running", None, ""), False),
        ("PYTHONPATH=. pytest", ("running", None, ""), False),
        ("PYTHONPATH=. pytest", ("killed", 143, ""), False),
        ("PYTHONPATH=. pytest", None, False),
        ("PYTHONPATH=. pytest", ("running", None, "1 passed in 0.1s"), False),
        ("uv run timeout 60 pytest", ("running", None, ""), False),
        ("pytest | cat", ("running", None, ""), False),
        ("pytest | cat", ("running", None, "1 passed in 0.1s"), True),
        ("pytest | cat", ("running", None, "1 failed, 1 passed in 0.1s"), False),
        ("cargo test | cat", ("running", None, "\ntest result: ok. 1 passed; 0 failed;\n"), True),
        ("PYTHONPATH=. pytest", ("completed", 0, "1 passed in 0.1s"), True),
        ("npx jest a.js", ("running", None, ""), False),
        ("npx jest a.js", ("killed", 143, "Tests:       2 passed, 2 total"), False),
        ("X=1 node --test a.js || true", ("running", None, ""), True),
        ("X=1 node --test a.js || true", None, True),
        ("nice node a.js", ("running", None, ""), True),  # a server may
        # It has ended.
        ("npx jest a.js", ("completed", 0, "Tests:       2 passed, 2 total"), True),
        ("X=1 node --test a.js || true", ("completed", 0, ""), False),
        ("X=1 node --test a.js || true", ("completed", 0, "# pass 1\n# fail 1\n"), False),
        ("npm test -s; echo done", ("completed", 0, ""), False),
        ("npm test -s; echo done", ("completed", 0, "Tests:       2 passed, 2 total"), True),
        ("npx jest a.js -t x", ("completed", 0, "Tests:       2 skipped, 2 total"), False),
        ("npx jest a.js -t x", ("completed", 0, "Tests:       1 skipped, 1 passed, 2 total"), True),
        ("npx mocha; echo", ("completed", 0, "  2 passing (2ms)\r\n\r\n"), True),
        ("npm test | tail -2", ("completed", 0, "\n  2 tests passed\n"), False),  # what is above?
        ("npm test | tail -3", ("completed", 0, "\n  2 tests passed\n"), True),
        ("npm test", ("completed", 0, _NOTHING), False),
        ("npm test", ("completed", 0, f"[... 9 earlier chars omitted; ...]\n{_NOTHING}"), True),
    ],
)
def test_a_suite_in_the_background_is_judged_by_its_end(
    command: str, stands: tuple[str, int | None, str] | None, enough: bool
) -> None:
    cursor = RecipeCursor(enabled=True, background_run=lambda _: stands)
    written = ToolCall(id="w", name="write_file", arguments={"path": "a.js"})
    cursor.observe([written], [ToolResultBlock(tool_use_id="w", output="Wrote a.js")])
    started = {"background": True, "task_id": "1"}
    ran = ToolResultBlock(tool_use_id="b", output="Started.", data=started)
    cursor.observe([ToolCall(id="b", name="bash", arguments={"command": command})], [ran])
    assert cursor.needs_verification() is not enough


@pytest.mark.parametrize(
    ("command", "code"), [("npx jest a.js", 1), ("X=1 node --test a.js || true", 0)]
)
def test_the_question_says_how_a_suite_in_the_background_ended(command: str, code: int) -> None:
    stands: list[tuple[str, int | None, str]] = [("running", None, "")]
    cursor = RecipeCursor(enabled=True, background_run=lambda _: stands[-1])
    written = ToolCall(id="w", name="write_file", arguments={"path": "a.js"})
    cursor.observe([written], [ToolResultBlock(tool_use_id="w", output="Wrote a.js")])
    started = {"background": True, "task_id": "1"}
    ran = ToolResultBlock(tool_use_id="b", output="Started.", data=started)
    cursor.observe([ToolCall(id="b", name="bash", arguments={"command": command})], [ran])
    cursor.needs_verification()
    stands.append(("completed", code, ""))
    assert cursor.needs_verification()
    assert cursor.already_ran("a.js")
    assert f"ended with exit code {code}" in cursor.nudge()


@pytest.mark.parametrize(
    ("line", "output", "counts"),
    [
        ('python a.py; echo "rc=$?"', "rc=0\n", True),
        ('python a.py; echo "rc=$?"', "3 rows\r\nrc=0\r\n\n[exit code: 0]", True),
        ('python a.py; echo -e "\\nrc: $?"', "3 rows\n\nrc: 0", True),
        ("python a.py; echo -n rc: $?", "3 rows\nrc: 0", True),
        ("python a.py; echo -e rc: $?", "3 rows\nrc: 0", True),
        ("python a.py\necho $?", "7\n0\n", True),
        ("python a.py > log; echo done, $?.", "done, 0.\n", True),
        ('python a.py; echo "rc=$?"', "rc=1\n", False),
        ('python a.py; echo "rc=$?"', "rc=0\nrc=1\n", False),
        ("python a.py\necho $?", "0\n1\n", False),
        # Something else stands where the number should.
        ('python a.py; echo "rc=$?"', "", False),
        ('python a.py; echo "rc=$?"', "rc=0\nlate words\n", False),
        ('python a.py; echo "rc=$?"', "no line end rc=0\n", False),
        ("python a.py; echo 'rc=$?'", "rc=$?\n", False),
        ('python a.py; echo "$X rc=$?"', "5 rc=0\n", False),
        ('python a.py; echo "rc=$?"', "rc=0\n[... the output is 90,000 characters ...]\n", False),
        # It is the number of something that ends well whatever became of the script.
        ("python -m cProfile -s time a.py; echo $?", "0\n", False),
        ("uv run python -m trace -t a.py; echo $?", "0\n", False),
        ("python3.12 -u -i a.py < /dev/null; echo $?", "0\n", False),
        ("python -I a.py -i trace; echo $?", "0\n", True),
        # Of `a && b` a 0 speaks for both.
        ("python a.py && python b.py; echo $?", "0\n", True),
        ("python a.py && python b.py; echo $?", "1\n", False),
        ("python -m coverage run a.py; echo $?", "0\n", True),
    ],
)
def test_a_run_counts_by_the_exit_status_that_was_printed(
    line: str, output: str, counts: bool
) -> None:
    assert _executed_targets(line, {"a.py"}, output) == ({"a.py"} if counts else set())
    assert _executed_targets(line, {"a.py"}, output, seen=True) == ({"a.py"} if counts else set())


#: Where a command shows a script's exit status that is not the command's own.
PRINTS_IT = [
    '{}; echo "rc=$?"',
    "{} > log 2>&1; echo exit code: $?",
    "cd . && {}\necho $?",
]


@BOTH
@pytest.mark.parametrize("command", PRINTS_IT)
@pytest.mark.parametrize("behind", [False, True], ids=["in front", "in the background"])
@pytest.mark.parametrize("good", [True, False], ids=["good", "bad"])
def test_a_script_whose_exit_status_was_printed_is_not_asked_about_if_it_is_0(
    good: bool, behind: bool, command: str, streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=good)
    line = command.replace("{}", f'"{sys.executable}" core.py')
    runs = [_bash(line, run_in_background=True), ITS_END] if behind else [_bash(line)]
    stop, answers = _turn(tmp_path, streaming, write, *runs, _says("core.py worked: yes, I saw it"))
    if good:
        assert (stop, answers) == ("completed", 2 + len(runs))
    else:
        assert stop == "recipe_stalled"  # whatever the model says
    assert _marks(tmp_path, "core") == 1


@BOTH
@pytest.mark.parametrize("command", ["{}; echo finished", "{} > log 2>&1; tail -2 log"])
def test_the_word_of_the_model_settles_a_command_that_ended_in_the_background(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    """The gate asked about it as if it still ran, and took no answer, so only a second run of a
    script that had worked let the turn complete."""
    write = _project(tmp_path, good=True)
    start = _bash(command.replace("{}", f'"{sys.executable}" core.py'), run_in_background=True)
    word = "core.py worked: yes, core.log has its line."
    assert _turn(tmp_path, streaming, write, start, ITS_END, _says(word)) == ("completed", 5)
    assert _marks(tmp_path, "core") == 1


@BOTH
@pytest.mark.parametrize("then", ["", pytest.param(" && cp other.py third.py", marks=posix)])
@pytest.mark.parametrize("good", [True, False], ids=["good", "bad"])
def test_another_script_that_is_written_meanwhile_leaves_a_command_its_end(
    good: bool, then: str, streaming: bool, tmp_path: Path
) -> None:
    core = _project(tmp_path, good=good)
    line = f'"{sys.executable}" core.py; echo "rc=$?"'
    other = ToolCall(id="o", name="Write", arguments={"file_path": "other.py", "content": "1\n"})
    calls = [core, _bash(line, run_in_background=True), ITS_END, other]
    stop, _ = _turn(tmp_path, streaming, *calls, _bash(f'"{sys.executable}" other.py{then}'))
    assert stop == ("completed" if good else "recipe_stalled")
    assert _marks(tmp_path, "core") == 1


@posix
@BOTH
@pytest.mark.parametrize("good", [True, False], ids=["good", "bad"])
@pytest.mark.parametrize("name", ["cp core.py other.py", "mv core.py other.py"])
def test_what_runs_in_the_background_runs_for_its_copy_too(
    name: str, good: bool, streaming: bool, tmp_path: Path
) -> None:
    start = _bash(f'"{sys.executable}" core.py', run_in_background=True)
    calls = [_project(tmp_path, good=good), start, ITS_END, _bash(name)]
    stop, answers = _turn(tmp_path, streaming, *calls)
    assert stop == ("completed" if good else "recipe_stalled")
    assert answers == 5 or not good  # nothing was asked about the one that works
    assert _marks(tmp_path, "core") == 1


@posix
@BOTH
@pytest.mark.parametrize("line", ["{} fix.py && {} core.py", "{} core.py && {} fix.py"])
def test_a_script_that_one_command_changes_runs_and_moves_in_the_background_is_asked_about(
    line: str, streaming: bool, tmp_path: Path
) -> None:
    """Whether the text that has the new name ever ran, only the model can tell."""
    fix = "open('core.py', 'a').write('# more\\n')\n"
    (tmp_path / "fix.py").write_text(fix, encoding="utf-8")
    line = line.replace("{}", f'"{sys.executable}"') + " && mv core.py other.py"
    calls = [_project(tmp_path, good=True), _bash(line, run_in_background=True), ITS_END]
    assert _turn(tmp_path, streaming, *calls)[0] == "recipe_stalled"
    assert _marks(tmp_path, "core") == 1


@BOTH
@pytest.mark.parametrize("line", ['{} core.py; echo "rc=$?"', "PYTHONPATH=. bin/pytest -q"])
def test_the_end_of_a_command_says_nothing_of_what_was_written_since(
    line: str, streaming: bool, tmp_path: Path
) -> None:
    core = _project(tmp_path, good=True)
    start = _bash(line.replace("{}", f'"{sys.executable}"'), run_in_background=True)
    again = _core(f"{_MARK}raise SystemExit(3)\n")
    stop, _ = _turn(tmp_path, streaming, core, start, ITS_END, again, _bash("true"))
    assert stop == "recipe_stalled"


@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "bash <<E\n{}; echo rc=$?\nE",  # this shell fills in the number, before the script runs
        '{} | cat; echo "rc=$?"',
        '{} || true; echo "rc=$?"',
        '! {}; echo "rc=$?"',
        '{}; true; echo "rc=$?"',
        "{}; echo rc=0",
    ],
)
def test_the_exit_status_of_another_command_proves_nothing(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=False)
    run = _bash(command.replace("{}", f'"{sys.executable}" core.py'))
    assert _turn(tmp_path, streaming, write, run)[0] == "recipe_stalled"
    assert _marks(tmp_path, "core") == 1


_MARK = "open('core.log', 'a').write('x\\n')\n"
#: Breaks off in a frame so deep that neither the start nor the end shows it all.
_DEEP = "def f(n):\n    if n == 0:\n        raise ValueError('deep')\n    f(n - 1)\nf(8)\n"
#: Prints such an error, and goes on.
_CAUGHT = "import traceback\ntry:\n    [].pop()\nexcept IndexError:\n    traceback.print_exc()\n"
_HIDES_AN_ERROR = [
    *("{} 2>&1 | tail -30", "{} 2>&1 | tail -3", "{} 2>&1 | tail -1", "{} 2>&1 | head -5"),
    *("{} | cat", "{} || true"),
]


def _core(text: str) -> ToolCall:
    return ToolCall(id="w", name="Write", arguments={"file_path": "core.py", "content": text})


@BOTH
@pytest.mark.parametrize("command", _HIDES_AN_ERROR)
@pytest.mark.parametrize("error", ["raise ValueError('here')\n", _DEEP, "import nosuch\n"])
def test_a_script_does_not_count_that_shows_how_it_broke_off(
    error: str, command: str, streaming: bool, tmp_path: Path
) -> None:
    run = _bash(command.replace("{}", f'"{sys.executable}" core.py'))
    assert _turn(tmp_path, streaming, _core(_MARK + error), run)[0] == "recipe_stalled"
    assert _marks(tmp_path, "core") == 1


@BOTH
@pytest.mark.parametrize("last", ["3 rows", "exit code: 0", "status 200"])
@pytest.mark.parametrize("command", [_HIDES_AN_ERROR[0], *_HIDES_AN_ERROR[-2:]])
def test_a_script_counts_that_goes_on_behind_an_error(
    command: str, last: str, streaming: bool, tmp_path: Path
) -> None:
    write = _core(f"{_MARK}{_CAUGHT}print('{last}')\n")
    run = _bash(command.replace("{}", f'"{sys.executable}" core.py'))
    assert _turn(tmp_path, streaming, write, run) == ("completed", 3)
    assert _marks(tmp_path, "core") == 1


_FRAMES = 'Traceback (most recent call last):\n  File "/w/a.py", line 3, in <module>\n    f()\n'


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(
    ("command", "output", "stands", "may_vouch"),
    [
        ('python a.py; echo "rc=$?"', "rc=3\n", "ended with exit code 3", False),
        ("python a.py; echo $?", "13\n", "ended with exit code 13", False),
        ("python a.py | tail -9", f"{_FRAMES}ValueError: x\n", "broke off with an unc", False),
        (
            "python a.py | tail -9",
            f"{_FRAMES}ValueError: x\n".replace("\n", "\r\n"),
            "broke off with an unc",
            False,
        ),
        # The first line is cut off, and the error is one of the script's own.
        ("python a.py | tail -3", f"{_FRAMES[35:]}a.Stop: now\n", "broke off with an unc", False),
        ('cd d && python a.py; echo "rc=$?"', "rc=3\n", "ended with exit code 3", False),
        # The number is another command's, or may be, and a script behind `&&` may not have started.
        (
            'python a.py && python b.py; echo "rc=$?"',
            "fine\nrc=1\n",
            "ended with exit code 0",
            True,
        ),
        ('python a.py && pytest -q; echo "rc=$?"', "fine\nrc=1\n", "ended with exit code 0", True),
        ('python a.py && ls no; echo "rc=$?"', "fine\nrc=2\n", "ended with exit code 0", True),
        ('python b.py && python a.py; echo "rc=$?"', "rc=1\n", "ended with exit code 0", True),
        ('python a.py || python b.py; echo "rc=$?"', "rc=1\n", "ended with exit code 0", True),
        (
            'cd no && python a.py; echo "rc=$?"',
            "bash: line 1: cd: no: No such file or directory\nrc=1\n",
            "ended with exit code 0",
            True,
        ),
        # But the error at the end says whose it is.
        (
            'python b.py && python a.py; echo "rc=$?"',
            f"{_FRAMES}ValueError: x\nrc=1\n",
            "broke off with an unc",
            False,
        ),
        # A number without a line end and a 0, and a run that rightly wanted its arguments.
        ("python a.py; echo $?", "10\n", "ended with exit code 0", True),
        ("python a.py; echo $?", "usage: a.py [-h] x\na.py: error: no x\n2\n", "ended with", True),
        # It may be another script's error, or one that the script goes on behind.
        ("python a.py | tail -1", "ValueError: x\n", "ended with exit code 0", True),
        ("python a.py | head -3", _FRAMES, "ended with exit code 0", True),
        (
            "python b.py | python a.py | cat",
            f"{_FRAMES}ValueError: x\n".replace("a.py", "data.py"),
            "ended with exit code 0",
            True,
        ),
        (
            "node a.py || true",
            "Error: x\n    at f\n\nNode.js v22.1.0",
            "ended with exit code 0",
            True,
        ),
    ],
)
def test_the_question_says_how_a_script_ended_that_a_command_hides(
    command: str, output: str, stands: str, may_vouch: bool, background: bool
) -> None:
    cursor = RecipeCursor(enabled=True, background_run=lambda _: ("completed", 0, output))
    written = ToolCall(id="w", name="write_file", arguments={"path": "/w/a.py"})
    cursor.observe([written], [ToolResultBlock(tool_use_id="w", output="Wrote a.py")])
    data = {"background": True, "task_id": "1"} if background else {"exit_code": 0}
    said = "Started." if background else f"{output}\n[exit code: 0]"
    cursor.observe([_bash(command)], [ToolResultBlock(tool_use_id="b", output=said, data=data)])
    assert cursor.needs_verification()
    assert cursor.unrun_target() is None  # it has run
    asked = cursor.nudge()
    assert f", and it {stands}" in asked
    assert ("worked: yes" in asked) is may_vouch


def _ended_behind(
    command: str, output: str, *, ended: str = "completed", code: int = 0
) -> RecipeCursor:
    """What the gate knows of ``a.py`` once a command in the background has ended like this."""
    cursor = RecipeCursor(enabled=True, background_run=lambda _: (ended, code, output))
    written = ToolCall(id="w", name="write_file", arguments={"path": "/w/a.py"})
    cursor.observe([written], [ToolResultBlock(tool_use_id="w", output="Wrote a.py")])
    started = ToolResultBlock(
        tool_use_id="b", output="Started.", data={"background": True, "task_id": "1"}
    )
    cursor.observe([_bash(command)], [started])
    return cursor


@BOTH
@pytest.mark.parametrize("command", ["{} | head -3", "{} 2>&1 | head -3", "{} | true"])
@pytest.mark.parametrize("way", ["print(row)", "print(row, flush=True)"])
def test_a_script_works_whose_reader_closed_the_pipe(
    way: str, command: str, streaming: bool, tmp_path: Path
) -> None:
    write = _core(f"{_MARK}for row in range(200_000):\n    {way}\n")
    run = _bash(command.replace("{}", f'"{sys.executable}" core.py'))
    assert _turn(tmp_path, streaming, write, run) == ("completed", 3)
    assert _marks(tmp_path, "core") == 1


@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "{} 2>&1 | tail -20; echo RC=$?",
        '{} 2>&1 | head -40; echo; echo "== exit code: $? =="',
        "{} 2>&1 | tail -5; echo exit $?",
        "{} 2>&1 | cat; echo REMOTE_RC=$?",
    ],
)
def test_the_exit_code_of_the_pipe_hides_no_error(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    run = _bash(command.replace("{}", f'"{sys.executable}" core.py'))
    write = _core(f"{_MARK}raise ValueError('here')\n")
    assert _turn(tmp_path, streaming, write, run)[0] == "recipe_stalled"
    assert _marks(tmp_path, "core") == 1


@pytest.mark.parametrize(
    ("command", "last"),
    [
        ("python a.py 2>&1 | tail -5; echo rc=${PIPESTATUS[0]}", "rc=0"),
        ("set -o pipefail; python a.py 2>&1 | tail -5; echo rc=$?", "rc=0"),
        ("python a.py > log 2>&1; rc=$?; tail -5 log; echo rc=$rc", "rc=0"),
        ("python a.py 2>&1 | tail -5; echo done", "done"),
        ("python a.py 2>&1 | tail -5", "status 200"),  # the script says so
        ("python a.py 2>&1 | tail -5; echo rc=$?", "exit code: 3\n\nrc=0"),
        ("python a.py 2>&1 | tail -5; echo rc=$?", "rc=3\nrc=0"),
        ("python a.py > log 2>&1; echo rc=$?; cat log", "status 200"),
        ('python a.py > log 2>&1; echo "status: $?"; cat log', "status 200"),
        ("python a.py 2>&1 | tail -5; test $? = 0", "3 rows"),
    ],
)
def test_what_stands_behind_an_error_may_tell_that_the_script_worked(
    command: str, last: str
) -> None:
    assert _shown_to_fail(command, {"a.py"}, f"{_FRAMES}ValueError: x\n{last}\n") == {}


@pytest.mark.parametrize(
    "last", ["BrokenPipeError: [Errno 32] Broken pipe", "OSError: [Errno 22] Invalid argument"]
)
def test_a_closed_pipe_is_no_failure_on_either_system(last: str) -> None:
    assert _shown_to_fail("python a.py | head -3", {"a.py"}, f"{_FRAMES}{last}\n") == {}


@pytest.mark.parametrize("last", ["ValueError: rc=3", "OSError: [Errno 22] Invalid argument: 'a?'"])
def test_an_error_is_read_as_a_whole(last: str) -> None:
    assert _shown_to_fail("python a.py | tail -9", {"a.py"}, f"{_FRAMES}{last}\n")


@pytest.mark.parametrize(
    ("echo", "line"),
    [
        *(("echo rc=$?", "rc=0"), ('echo "rc="$?', "rc=0"), ("echo rc:   $?", "rc: 0")),
        *(('echo "exit code:" $?', "exit code: 0"), ("printf 'rc=%s\\n' $?", "rc=0")),
        *(
            ('printf "exit %d\\n" "$?"', "exit 0"),
            ('echo -e "\\n[step 2 exit=$?]"', "[step 2 exit=0]"),
        ),
        ('echo "$NAME rc=$?"', "a rc=0"),
    ],
)
def test_the_exit_code_that_a_command_prints_is_known_in_each_form(echo: str, line: str) -> None:
    output = f"{_FRAMES}ValueError: x\n{line}\n"
    assert _shown_to_fail(f"python a.py 2>&1 | tail -9; {echo}", {"a.py"}, output) != {}


_HALVES = """def half(n):
    return n / 2


if __name__ == "__main__":
    open("core.log", "a").write("x\\n")
"""


@BOTH
@pytest.mark.parametrize(
    "line",
    ['{} core.py && {} next.py; echo "rc=$?"', "{} core.py | cat; {} next.py 2>&1 | tail -20"],
)
@pytest.mark.parametrize(
    ("bad", "fine"),
    [
        ("raise SystemExit(3)\n", "print('fine')\n"),
        ("import core\ncore.half('4')\n", "import core\ncore.half(4)\n"),
    ],
    ids=["ends with 3", "breaks off in the first"],
)
@pytest.mark.parametrize("is_there", [False, True], ids=["written too", "is there already"])
def test_a_script_that_worked_is_not_run_again_because_the_next_one_failed(
    bad: str, fine: str, line: str, is_there: bool, streaming: bool, tmp_path: Path
) -> None:
    """What the output says of the second was held against the first, whose traceback may name it
    too. Then only a second run settled the first."""
    python = f'"{sys.executable}"'
    first, then = (
        ToolCall(id="o", name="Write", arguments={"file_path": "next.py", "content": text})
        for text in (bad, fine)
    )
    if is_there:
        (tmp_path / "next.py").write_text(bad, encoding="utf-8")
        first = _bash("ls next.py")
    calls = [_core(_HALVES), first, _bash(line.replace("{}", python)), then]
    word = _says("core.py worked: yes, core.log has its line.")
    stop, _ = _turn(tmp_path, streaming, *calls, _bash(f"{python} next.py"), word)
    assert stop == "completed"
    assert _marks(tmp_path, "core") == 1


#: `b.py` breaks off in what it has imported from `a.py`.
_IN_ANOTHER = (
    'Traceback (most recent call last):\n  File "/w/b.py", line 2, in <module>\n    a.f()\n'
    '  File "/w/a.py", line 9, in f\n    1 / 0\nZeroDivisionError: division by zero\n'
)


@pytest.mark.parametrize(
    ("command", "output", "failed"),
    [
        ("python a.py | cat; python b.py | tail -20", _IN_ANOTHER, {"b.py"}),
        ('python a.py && python b.py; echo "rc=$?"', f"{_IN_ANOTHER}rc=1\n", {"b.py"}),
        ('python b.py && python a.py; echo "rc=$?"', f"{_IN_ANOTHER}rc=1\n", {"b.py"}),
        (
            "python a.py | cat; python -m b | cat",
            _IN_ANOTHER.replace("\n", '\n  File "<frozen runpy>", line 88, in _run_code\n', 1),
            {"b.py"},
        ),
        # The script that was started is none of those written, or the command does not name it.
        (
            "python a.py | cat; python main.py | tail -20",
            _IN_ANOTHER.replace("b.py", "main.py"),
            set(),
        ),
        (
            "python a.py | cat; bash run.sh | tail -20",
            _IN_ANOTHER.replace("b.py", "main.py"),
            set(),
        ),
        ("python a.py | cat; python main.py | tail -3", _IN_ANOTHER.split("\n", 3)[3], set()),
        ("python a.py | cat; python -m p.main | tail -3", _IN_ANOTHER.split("\n", 3)[3], set()),
        # `a.py` is run by what `-c` says, and that broke off.
        (
            "python -c 'import a; a.f()' | tail -20",
            _IN_ANOTHER.replace("/w/b.py", "<string>"),
            {"a.py"},
        ),
        # Its start is cut off.
        ("python b.py | tail -5", _IN_ANOTHER.split("\n", 1)[1], {"b.py"}),
        ("python a.py && python b.py | tail -5", _IN_ANOTHER.split("\n", 1)[1], {"b.py"}),
        ("python a.py | cat; python b.py | tail -5", _IN_ANOTHER.split("\n", 1)[1], {"b.py"}),
        ("python b.py | tail -3", _IN_ANOTHER.split("\n", 3)[3], set()),
        # What is left begins in a function. It is the last script's own, or one that it imported.
        (
            "python a.py | tail -4",
            '  File "/w/json.py", line 1, in load\n' + _IN_ANOTHER.split("\n", 3)[3],
            {"a.py"},
        ),
        ("python b.py | cat; python a.py | tail -3", _IN_ANOTHER.split("\n", 3)[3], {"a.py"}),
        ("python a.py | tail -3; true", _IN_ANOTHER.split("\n", 3)[3], {"a.py"}),
        ("python a.py | tail -3; python b.py", _IN_ANOTHER.split("\n", 3)[3], {"a.py"}),
        ("python a.py | cat; python b.py | tail -3", _IN_ANOTHER.split("\n", 3)[3], set()),
        (
            "python a.py | cat; python b.py; python a.py | tail -3",
            _IN_ANOTHER.split("\n", 3)[3],
            {"a.py"},
        ),
        # Python cannot read `b.py`, and says no more than that.
        (
            "python a.py | cat; python b.py 2>&1 | tail -20",
            '  File "C:\\w\\b.py", line 1\n    x = (\n        ^\nSyntaxError: invalid syntax\n',
            {"b.py"},
        ),
        # A function caught the error and printed it. Such a script often ends with 1.
        (
            "python a.py | tail -20",
            _FRAMES.replace("<module>", "main") + "ValueError: x\n",
            {"a.py"},
        ),
        # The same, and `b.py` has called that function.
        (
            "python a.py | cat; python b.py | tail -20",
            _FRAMES.replace("<module>", "main") + "ValueError: x\n",
            set(),
        ),
        ("python a.py | tail -20", "Traceback (most recent call last):\nValueError: x\n", set()),
        # An error that has ended a thread: Python itself ends with 0.
        (
            "python a.py 2>&1 | tail -20",
            "Exception in thread Thread-1 (go):\nTraceback (most recent call last):\n"
            '  File "/usr/lib/python3.12/threading.py", line 1012, in run\n    self._target()\n'
            '  File "/w/a.py", line 3, in go\n    1 / 0\nZeroDivisionError: division by zero\n',
            set(),
        ),
    ],
)
def test_a_traceback_begins_with_the_script_that_broke_off(
    command: str, output: str, failed: set[str]
) -> None:
    assert set(_shown_to_fail(command, {"a.py", "b.py"}, output)) == failed


def test_each_exit_code_that_a_command_prints_is_passed_over() -> None:
    line = "python a.py 2>&1 | tail -9; echo rc=$?; python b.py | tail -1; echo; echo rc=$?"
    assert _shown_to_fail(line, {"a.py"}, f"{_FRAMES}ValueError: x\nrc=0\n\nrc=0 \n") != {}


@pytest.mark.parametrize(
    ("behind", "output"),
    [
        ("; echo rc=$?", "rc" + " " * 100_000 + "x"),
        ("; echo rc=$?" * 5_000, "status 200\n" * 9_000),
        ("\n" * 100_000 + "echo rc=$?", "rc=0"),
    ],
    ids=["blanks", "exit codes", "empty lines"],
)
def test_the_end_of_a_long_output_is_read_at_once(behind: str, output: str) -> None:
    """Each took seconds to minutes, in which the server answers nobody."""
    start = time.perf_counter()
    assert _uncaught("python a.py | tail" + behind, output) == ""
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize("piece", ["x", "  ", "x: ", '"/', 'File "a.py", line 3, '])
def test_a_long_line_in_an_error_is_read_at_once(piece: str) -> None:
    """One of 60,000 characters took 13 seconds."""
    line = piece * (100_000 // len(piece))
    start = time.perf_counter()
    for error in (f"    {line}\nValueError: x\n", f"ValueError: {line}\n"):
        assert _shown_to_fail("python a.py | tail", {"a.py"}, _FRAMES + error) != {}
    assert time.perf_counter() - start < 2


def test_the_text_of_an_error_is_no_failure_where_the_exit_status_is_known() -> None:
    error = f"{_FRAMES}ValueError: x\n"
    assert not _ended_behind("python a.py", error).needs_verification()
    assert _shown_to_fail("python a.py", {"a.py"}, error) == {}
    # The model stopped a server that had shown the error of a request.
    assert not _ended_behind(
        "python a.py | tee log", error, ended="killed", code=143
    ).needs_verification()
    assert _ended_behind("python a.py | tee log", error).needs_verification()


def test_a_failure_that_was_printed_stands_until_a_run_is_known_to_have_worked() -> None:
    cursor = _ended_behind('python a.py; echo "rc=$?"', "rc=3\n")
    assert cursor.needs_verification()
    hidden, good = ToolResultBlock(tool_use_id="b", output="ok", data={"exit_code": 0}), "rc=0\n"
    cursor.observe([_bash("python a.py; echo ok")], [hidden])
    assert "worked: yes" not in cursor.nudge()
    cursor.take_answer("a.py worked: yes, it said ok.")
    assert cursor.needs_verification()
    shown = ToolResultBlock(tool_use_id="b", output=good, data={"exit_code": 0})
    cursor.observe([_bash('python a.py; echo "rc=$?"')], [shown])
    assert not cursor.needs_verification()


def test_the_end_of_one_command_in_the_background_is_not_that_of_another() -> None:
    ends = {"1": ("completed", 0, "ok\n"), "2": ("running", None, "")}
    cursor = RecipeCursor(enabled=True, background_run=ends.get)
    for task_id, name in (("1", "a.py"), ("2", "b.py")):
        written = ToolCall(id="w", name="write_file", arguments={"path": f"/w/{name}"})
        cursor.observe([written], [ToolResultBlock(tool_use_id="w", output=f"Wrote {name}")])
        data = {"background": True, "task_id": task_id}
        started = ToolResultBlock(tool_use_id="b", output="Started.", data=data)
        cursor.observe([_bash(f"python {name}; echo ok")], [started])
    assert cursor.needs_verification()
    assert "`python b.py`, and it is in the background" in cursor.nudge()
    assert "`python a.py`, and it ended with exit code 0" in cursor.nudge()


def test_a_long_output_of_a_command_in_the_background_is_known_as_such(tmp_path: Path) -> None:
    (tmp_path / "out").write_text("x" * 20, encoding="utf-8")
    for most, cut in ((19, True), (20, False)):
        assert bool(_LEFT_OUT.match(output_tail(str(tmp_path / "out"), max_chars=most))) is cut


@BOTH
@pytest.mark.parametrize(
    "start",
    [
        _bash("X=1 bin/pytest -q", run_in_background=True),
        _bash("bin/uv run env X=1 bin/pytest -q", run_in_background=True),
        _bash("bin/pytest -q | tail -1", run_in_background=True),
        _bash("sleep 1.5; X=1 bin/pytest -q", timeout=1),  # moved there
    ],
    ids=["started", "behind uv", "piped", "moved"],
)
def test_a_red_suite_in_the_background_does_not_pass(
    start: ToolCall, streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=False)
    uv = tmp_path / "bin" / "uv"
    uv.write_text('#!/bin/sh\nshift\nexec "$@"\n', encoding="utf-8", newline="\n")
    uv.chmod(uv.stat().st_mode | stat.S_IXUSR)
    assert _turn(tmp_path, streaming, write, start, ITS_END)[0] == "recipe_stalled"
    assert _marks(tmp_path, "suite") == 1


@BOTH
@pytest.mark.parametrize(
    ("command", "marks"), [('"{python}" core.py', (0, 1)), ("bin/pytest -q", (1, 0))]
)
def test_what_ran_in_the_background_is_not_run_again(
    command: str, marks: tuple[int, int], streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=True)
    start = _bash(command.replace("{python}", sys.executable), run_in_background=True)
    assert _turn(tmp_path, streaming, write, start, ITS_END) == ("completed", 4)
    assert (_marks(tmp_path, "suite"), _marks(tmp_path, "core")) == marks


@BOTH
@pytest.mark.parametrize(
    "run",
    [
        "{python} core.py",
        "PYTHONPATH=. {python} core.py",
        "(cd . && X=1 {python} -u core.py)",
        "# the change\n{python} core.py",
        "echo go; env X=1 {python} core.py",
        "bash <<'E'\n{python} core.py\nE",
        "cat <<'E' | bash\n{python} core.py\nE",
        "cat <<'E' | tee c.txt | bash\n{python} core.py\nE",
        "echo '{python} core.py' | env X=1 bash -s x",
    ],
)
def test_a_script_that_has_run_is_not_run_again(run: str, streaming: bool, tmp_path: Path) -> None:
    write = _project(tmp_path, good=True)
    command = run.replace("{python}", f'"{sys.executable}"')
    assert _turn(tmp_path, streaming, write, _bash(command)) == ("completed", 3)
    assert _marks(tmp_path, "core") == 1


@BOTH
@pytest.mark.parametrize(
    "run",
    [
        "echo core.py | xargs {python}",
        "ls core.py | xargs -n 1 env X=1 {python}",
        "cat <<'E' | sed 's/x/x/' | bash\n{python} core.py\nE",
        "while read -r l; do eval \"$l\"; done <<'E'\n{python} core.py\nE",
        "cat > cmds <<'E'\n{python} core.py\nE\nbash <(cat cmds)",
        "cp ./core.py tool && {python} tool",
        "ln -s core.py tool; {python} tool",
        "cat <( {python} ./core.py )",
        "chmod +x ./core.py && {python} *.py",
        'for f in ./*.py; do {python} "$f"; done',
        "echo ./core.py | while read f; do {python} $f; done",
        "echo '{python} core.py' > cmds; bash < cmds",
        "echo '{python} core.py' > cmds.txt && . ./cmds.txt",
        "cat > run.sh <<'E'\nset -e\n{python} core.py\nE\nchmod +x run.sh && ./run.sh",
    ],
)
def test_the_model_is_asked_about_a_run_that_no_word_shows(
    run: str, streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=True)
    command = run.replace("{python}", f'"{sys.executable}"')
    assert _turn(tmp_path, streaming, write, _bash(command))[0] == "recipe_stalled"
    assert _marks(tmp_path, "core") == 1


@BOTH
@pytest.mark.parametrize("status", [0, 3], ids=["passes", "fails"])
def test_a_script_named_into_a_while_read_loop_runs_once(
    status: int, streaming: bool, tmp_path: Path
) -> None:
    content = f"echo x >> a.log\nexit {status}\n"
    write = ToolCall(id="w", name="Write", arguments={"file_path": "a.sh", "content": content})
    loop = _bash("echo ./a.sh | while read f; do bash $f; done")
    assert _turn(tmp_path, streaming, write, loop)[0] == "recipe_stalled"
    assert _marks(tmp_path, "a") == 1


@BOTH
@pytest.mark.parametrize("loop", ["for f in ; do bash $f; done", "for f in; do\n  bash $f\ndone"])
def test_a_loop_over_nothing_does_not_end_the_turn_with_an_error(
    loop: str, streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=True)
    run = _bash(f'"{sys.executable}" core.py')
    assert _turn(tmp_path, streaming, write, run, _bash(loop))[0] == "completed"
    assert _marks(tmp_path, "core") == 1


@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "chmod +x ./core.py",
        "cat ./core.py",
        "echo ./core.py && ls | xargs cat",
        "echo ./core.py",
        "echo core.py | xargs",
        "ls core.py | xargs -n 1 cat",
        "echo core.py | xargs -r env wc -l",
        "cp ./core.py tool && cat tool",
        "cat <(sort core.py)",
        "cat > README.md <<'E'\npython core.py\nE\necho 'print(1)' > x.py; {python} x.py README.md",
        "{python} -m py_compile *.py; wc -l *.py",
        "ls *.py | while read f; do wc -l $f; done",
        "echo 'python core.py' > cmds.txt; cat cmds.txt",
        "cat > cmds.txt <<'E'\npython core.py\nE\nbash -c 'cat cmds.txt'",
    ],
)
def test_a_script_that_was_only_looked_at_is_run(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=True)
    command = command.replace("{python}", f'"{sys.executable}"')
    assert _turn(tmp_path, streaming, write, _bash(command))[0] == "completed"
    assert _marks(tmp_path, "core") == 1


@BOTH
def test_a_script_that_was_only_compiled_does_not_pass_for_one_that_ran(
    streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=True)
    compiled = _bash(f'"{sys.executable}" -m py_compile core.py')
    end = _turn(tmp_path, streaming, write, compiled)[0]
    assert end == ("completed" if _marks(tmp_path, "core") else "recipe_stalled")


@BOTH
def test_a_failing_script_that_was_only_looked_at_does_not_pass(
    streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=False)
    assert _turn(tmp_path, streaming, write, _bash("ls -l ./core.py"))[0] == "recipe_stalled"
    assert _marks(tmp_path, "core") >= 1


@BOTH
def test_a_readme_with_commands_in_it_is_only_a_readme(streaming: bool, tmp_path: Path) -> None:
    readme = "cat > README.md <<'E'\nFirst:\nsetup && cp config.example.py config.py\nE"
    assert _turn(tmp_path, streaming, _bash(readme)) == ("completed", 2)


# ── a script that ran under another name ─────────────────────────────────────────

_RUN = "{python} core.py"
#: Whole turns whose script ran once and then got another name, or only another date.
MOVED = [
    (_RUN, "mv core.py done.py"),
    (_RUN, "cp core.py copy.py"),
    (_RUN, "cp -p ./core.py copy.py && ls"),
    (_RUN, "touch core.py"),
    (_RUN, "mkdir old && cp core.py old/core.py"),
    (_RUN, "mv core.py b.py && mv b.py c.py"),
    (_RUN, 'cd "{here}" && mv core.py done.py'),
    (_RUN + " && mv core.py done.py",),
    (_RUN + " && cp core.py copy.py",),
    (_RUN + " && touch core.py",),
    ("cp core.py copy.py && " + _RUN,),
]


def _played(root: Path, streaming: bool, good: bool, commands: Iterable[str]) -> tuple[str, int]:
    """Why a turn ended that writes ``core.py`` and gives these commands, and how often it ran."""
    write = _project(root, good=good)
    given = {"python": f'"{sys.executable}"', "here": root.as_posix()}
    calls = [_bash(command.format(**given)) for command in commands]
    return _turn(root, streaming, write, *calls)[0], _marks(root, "core")


@BOTH
@pytest.mark.parametrize("commands", MOVED)
def test_a_script_that_ran_is_not_run_again_under_a_new_name(
    commands: tuple[str, ...], streaming: bool, tmp_path: Path
) -> None:
    assert _played(tmp_path, streaming, True, commands) == ("completed", 1)


@BOTH
@pytest.mark.parametrize("commands", MOVED)
def test_nor_is_one_that_failed(commands: tuple[str, ...], streaming: bool, tmp_path: Path) -> None:
    assert _played(tmp_path, streaming, False, commands) == ("recipe_stalled", 1)


@BOTH
@pytest.mark.parametrize(
    "commands",
    [
        ("mv core.py done.py",),  # it has not run under either name
        (_RUN, "cp core.py new.py && echo '#' >> new.py"),  # another text
        (
            _RUN,
            "mkdir old && echo \"open('core.log', 'a').write('y')\" > old/core.py",
        ),
    ],
)
def test_a_text_that_has_not_run_still_gets_its_run(
    commands: tuple[str, ...], streaming: bool, tmp_path: Path
) -> None:
    assert _played(tmp_path, streaming, True, commands) == ("completed", len(commands))


def _seen(*commands: str) -> RecipeCursor:
    """What the gate knows after ``a.py`` was written in ``/w`` and these commands ended well."""
    cursor = RecipeCursor(enabled=True, folder="/w")
    write = ToolCall(id="w", name="Write", arguments={"file_path": "/w/a.py", "content": ""})
    done = ToolResultBlock(tool_use_id="w", output="", data={"path": "/w/a.py"})
    cursor.observe([write], [done])
    for command in commands:
        ended = ToolResultBlock(tool_use_id="b", output="", data={"exit_code": 0})
        cursor.observe([_bash(command)], [ended])
    return cursor


@pytest.mark.parametrize(
    "command",
    [
        "sed -i s/x/y/ a.py && cp a.py b.py",  # the text is new
        "python a.py && sed -i s/x/y/ a.py && cp a.py b.py",
        "cp a.py b.py && sed -i s/x/y/ b.py",
    ],
)
def test_only_the_text_that_ran_speaks_for_a_copy(command: str) -> None:
    cursor = _seen("python a.py", command)
    assert cursor.needs_verification()
    assert cursor.unrun_target() == "b.py"


@pytest.mark.parametrize(
    "command",
    [
        "cp other/a.py b.py",  # another file of that name
        "cd other && cp a.py b.py",
        "cp /x/a.py b.py",
        "cp ../a.py b.py",
        "cp x.py b.py",
    ],
)
def test_the_copy_of_an_older_file_is_no_work_of_the_turn(command: str) -> None:
    cursor = _seen("python a.py", command)
    assert not cursor.needs_verification()
    assert cursor.written_paths == ["/w/a.py"]


@pytest.mark.parametrize("doubt", ["mv a.py b.py || true", 'cd "$HOME" && cp a.py b.py'])
def test_a_file_that_may_not_be_a_copy_is_asked_about(doubt: str) -> None:
    cursor = _seen("python a.py", "echo > b.py", doubt)
    assert cursor.needs_verification()
    assert cursor.unrun_target() is None
    assert "b.py may have run" in cursor.nudge()


#: Another text than the one that ran, which fails.
_BAD = "raise SystemExit(3)"


@BOTH
@pytest.mark.parametrize(
    ("commands", "end"),
    [
        # A write that the gate sees, however the path is spelled: the new text gets its run.
        ((f"cp core.py new.py && echo '{_BAD}' > ./new.py",), ("recipe_stalled", 1)),
        ((f"cp core.py new.py && echo '{_BAD}' > \"{{here}}/new.py\"",), ("recipe_stalled", 1)),
        ((f"cp core.py ./new.py && echo '{_BAD}' > new.py",), ("recipe_stalled", 1)),
        (("cp core.py new.py && sed -i 's/(0)/(3)/' ./new.py",), ("recipe_stalled", 2)),
        (("cp core.py new.py && echo '#' >> ./new.py",), ("completed", 2)),
        # Another program that is given the file: the model is asked.
        (
            (f"cp core.py new.py && {{python}} -c \"open('new.py','w').write('{_BAD}')\"",),
            ("recipe_stalled", 1),
        ),
        (
            (f"cp core.py new.py && {{python}} - <<E\nopen('new.py','w').write('{_BAD}')\nE",),
            ("recipe_stalled", 1),
        ),
        (
            ("cp core.py new.py", f"{{python}} -c \"open('new.py','w').write('{_BAD}')\""),
            ("recipe_stalled", 1),
        ),
        (
            (f"{{python}} -c \"open('core.py','w').write('{_BAD}')\"", "cp core.py new.py"),
            ("recipe_stalled", 1),
        ),
    ],
)
def test_a_copy_that_got_another_text_does_not_count_as_run(
    commands: tuple[str, ...], end: tuple[str, int], streaming: bool, tmp_path: Path
) -> None:
    assert _played(tmp_path, streaming, True, (_RUN, *commands)) == end


@BOTH
def test_a_file_that_no_copy_replaced_does_not_count_as_run(
    streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "old.py").write_text(_BAD, encoding="utf-8")
    commands = (_RUN, "cp -n core.py old.py")
    assert _played(tmp_path, streaming, True, commands) == ("recipe_stalled", 1)


@pytest.mark.parametrize(
    "commands",
    [
        ("cp a.py b.py && perl -pi -e s/x/y/ b.py",),
        ("cp a.py b.py", "perl -pi -e s/x/y/ b.py"),
        ("cp a.py b.py", "perl -pi -e s/x/y/ ./b.py; false || true"),
        ("cp a.py b.py", "perl -pi -e s/x/y/ *.py"),
        ("cp a.py b.py", "perl -pi -e s/x/y/ {b,c}.py"),
        ("cp a.py b.py", "f=b.py; perl -pi -e s/x/y/ $f"),
        ("cp a.py b.py", "for f in *.py; do sed -i s/x/y/ $f; done"),
        ("cp a.py b.py", "ls b.py | xargs perl -pi -e s/x/y/"),
        ("cp a.py b.py", "echo b.py > list; xargs perl -pi -e s/x/y/ < list"),
        ("cp a.py b.py", "sed -i -f fix.sed b.py c.txt"),
        ("cp a.py b.py", "cp other/b.py ."),
        ("cp a.py b.py", "ls b.py | xargs cp"),
        ("cp a.py b.py", "git checkout b.py"),
        ("cp a.py b.py", "black b.py"),
        ("cp a.py b.py", "python fix.py b.py"),
        ("cp a.py b.py", "python b.py | tail -1; perl -pi -e s/x/y/ b.py"),
        ("perl -pi -e s/x/y/ a.py", "cp a.py b.py"),
        ("perl -pi -e s/x/y/ a.py", "python a.py || true", "cp a.py b.py"),
        ('python -c \'import a; open("a.py", "a").write("#")\'', "cp a.py b.py"),
        ("perl -pi -e s/x/y/ a.py && cp a.py b.py",),
        ("cp a.py b.py && mv b.py c.py && perl -pi -e s/x/y/ c.py",),
        ("cp -n a.py b.py",),
        ("cp -u a.py b.py",),
        ("cp -i a.py b.py",),
        ("mv --no-clobber a.py b.py",),
        ("cp a.py b.py || true",),
        ("cp a.py old/a.py && perl -pi -e s/x/y/ old/a.py",),
        ("touch a.py && perl -pi -e s/x/y/ a.py",),
        ("perl -pi -e s/x/y/ a.py && cp a.py old/a.py",),
        ("perl -pi -e s/x/y/ a.py", "touch a.py"),
    ],
)
def test_the_model_is_asked_about_a_copy_that_may_have_another_text(
    commands: tuple[str, ...],
) -> None:
    cursor = _seen("python a.py", *commands)
    assert cursor.needs_verification()
    assert cursor.unrun_target() is None  # and nothing runs twice
    assert "may have run" in cursor.nudge()


@pytest.mark.parametrize(
    "command",
    ["perl -pi -e s/x/y/ b.py; false", "cp c.py b.py && false", "echo '#' >> b.py && false"],
)
def test_a_copy_is_asked_about_after_a_command_that_failed_too(command: str) -> None:
    cursor = _seen("python a.py", "cp a.py b.py")
    failed = ToolResultBlock(tool_use_id="b", output="", is_error=True, data={"exit_code": 1})
    cursor.observe([_bash("ls b.py nosuch")], [failed])
    assert not cursor.needs_verification()
    cursor.observe([_bash(command)], [failed])
    assert cursor.needs_verification()
    assert cursor.unrun_target() is None


@pytest.mark.parametrize(
    "commands",
    [
        ("cp a.py b.py", "ls -l b.py | wc -l; cat ./b.py 2>/dev/null; wc -l *.py"),
        ("cp a.py b.py", "cat > README.md <<'E'\nRun b.py now.\nE"),
        ("cp a.py b.py", "cat b.py 2>/dev/null; ls b.py 2>/dev/null"),
        ("cp a.py b.py", "python -c 'import b'"),
        ("cp a.py b.py", "git add b.py && git commit -m 'Add b.py'"),
        ("cp a.py b.py", "python -m py_compile b.py; mypy b.py; sed -n 1,9p b.py"),
        ("cp a.py b.py", "rm b.py"),
        ("echo > a.sh", "bash a.sh", "cp a.sh b.sh", "bash -n b.sh"),
        ("cp a.py b.py", "find . -name b.py; ls b.py | xargs cat"),
        ("cp a.py b.py", "chmod +x b.py && python fix.py"),
        ("cp a.py b.py", "perl -pi -e s/x/y/ b.py", "python b.py"),
        ("cp a.py b.py", "perl -pi -e s/x/y/ b.py && python b.py"),
        ("perl -pi -e s/x/y/ a.py", "python a.py", "cp a.py b.py"),
        ("cat > a.py <<E\nx\nE\npython a.py", "cp a.py b.py"),
        ("rm -f b.py; cp a.py b.py",),
        ("cp -pv a.py b.py",),
        ("cp --preserve=all a.py b.py",),
        ("mv -f a.py b.py",),
        # What it was run for itself holds as it always did.
        ("perl -pi -e s/x/y/ a.py",),
        ("cp a.py b.py", "python b.py", "perl -pi -e s/x/y/ b.py"),
        ("cp a.py b.py", "echo > b.py && python b.py", "perl -pi -e s/x/y/ b.py"),
    ],
)
def test_a_copy_that_has_the_text_that_ran_counts(commands: tuple[str, ...]) -> None:
    assert not _seen("python a.py", *commands).needs_verification()


#: The script fails, and the command hides it.
HIDDEN = [
    (_RUN + " | tail -3", "cp core.py new.py"),
    (_RUN + " | tail -3", "mv core.py new.py"),
    (_RUN + " | tail -3", "touch core.py"),
    (_RUN + " | tail -3", "mkdir old && cp core.py old/core.py"),
    (_RUN + " || true", "mv core.py new.py"),
    (_RUN + " | tail -3 && mv core.py new.py",),
    (_RUN + " | tail -3 && touch core.py",),
    (_RUN + "; true", "mv core.py b.py && mv b.py new.py"),
]


@BOTH
@pytest.mark.parametrize("commands", HIDDEN)
def test_a_failure_that_nobody_saw_does_not_count_under_a_new_name(
    commands: tuple[str, ...], streaming: bool, tmp_path: Path
) -> None:
    assert _played(tmp_path, streaming, False, commands) == ("recipe_stalled", 1)


@pytest.mark.parametrize(
    "commands",
    [
        ("python a.py", "python a.py | tail -3", "mv a.py b.py"),  # one run was seen to work
        ("python a.py | tail -3", "python a.py", "mv a.py b.py"),
        ("python a.py | tail -3",),  # as before
        ("python a.py | tail -3", "cp a.py b.py", "python b.py"),
        ("python a.py | tail -3", "echo > a.py", "python a.py", "mv a.py b.py"),
    ],
)
def test_a_run_that_was_seen_to_work_counts_under_a_new_name(commands: tuple[str, ...]) -> None:
    assert not _seen(*commands).needs_verification()


def test_the_word_of_the_model_goes_with_the_text() -> None:
    cursor = _seen("python a.py | tail -3", "touch a.py")
    assert cursor.needs_verification()
    cursor.nudge()
    cursor.take_answer("a.py worked: yes, it printed the sum")
    ended = ToolResultBlock(tool_use_id="b", output="", data={"exit_code": 0})
    cursor.observe([_bash("mv a.py b.py")], [ended])
    assert not cursor.needs_verification()


def test_the_last_copy_to_a_file_tells_its_text() -> None:
    assert _seen("python a.py", "cp a.py b.py && echo 1 > ./b.py").unrun_target() == "./b.py"
    cursor = _seen("python a.py", "cp a.py b.py && cp c.py ./b.py")
    assert cursor.needs_verification()  # an older text took the place of the turn's
    assert cursor.unrun_target() is None


def _wrote(name: str, good: bool = True) -> str:
    """A command that writes a script, which notes in one log for all that it ran."""
    text = f"open('core.log', 'a').write('{name}\\n')\nraise SystemExit({0 if good else 3})"
    return f"mkdir -p draft lib && cat > {name} <<'E'\n{text}\nE"


@BOTH
@pytest.mark.parametrize("way", ["cp", "mv"])
@pytest.mark.parametrize("first", [True, False])
def test_a_file_of_the_same_name_brings_another_text(
    way: str, first: bool, streaming: bool, tmp_path: Path
) -> None:
    drafts = (_wrote("draft/core.py", good=False),)
    commands = (*drafts[: not first], _RUN, *drafts[:first], f"{way} draft/core.py core.py")
    assert _played(tmp_path, streaming, True, commands) == ("recipe_stalled", 2)


@BOTH
@pytest.mark.parametrize("good", [True, False])
def test_a_script_that_moves_to_a_folder_gets_its_first_run_there(
    good: bool, streaming: bool, tmp_path: Path
) -> None:
    end = "completed" if good else "recipe_stalled"
    assert _played(tmp_path, streaming, good, ("mkdir pkg && mv core.py pkg/core.py",)) == (end, 1)


@BOTH
def test_a_script_that_ran_is_not_run_again_in_another_folder(
    streaming: bool, tmp_path: Path
) -> None:
    commands = (_RUN, "mkdir pkg && mv core.py pkg/core.py", "cd pkg && mv core.py b.py")
    assert _played(tmp_path, streaming, True, commands) == ("completed", 1)


@BOTH
def test_a_file_of_the_folder_is_not_the_script_of_that_name(
    streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "b.py").write_text(_BAD, encoding="utf-8")
    commands = (_wrote("lib/b.py"), "{python} lib/b.py", _RUN, "cp b.py c.py")
    assert _played(tmp_path, streaming, True, commands) == ("completed", 2)  # c.py is not its work


@pytest.mark.parametrize(
    ("commands", "runs"),
    [
        # Where one name stands for two files, a copy is a new text.
        (("echo > lib/a.py", "python a.py", "cp a.py b.py"), "b.py"),
        (("echo > lib/b.py", "python lib/b.py", "python a.py", "cp a.py b.py"), "b.py"),
        (("python a.py", "cp a.py b.py && cp a.py old/b.py"), "old/b.py"),
        (("python a.py", "touch c.py"), "c.py"),  # an older file
        # What moved has its new path, whether it was run or not.
        (("mv a.py old/a.py",), "old/a.py"),
        (("mv a.py old/a.py", "mv old/a.py old/b.py"), "old/b.py"),
    ],
)
def test_a_script_is_known_by_its_whole_path(commands: tuple[str, ...], runs: str) -> None:
    assert _seen(*commands).unrun_target() == runs


@pytest.mark.parametrize(
    "commands",
    [
        ("(cd lib && echo > c.py)", "python lib/c.py", "cp lib/c.py b.py"),
        *(
            ("cd lib && echo > c.py", "python lib/c.py", copy)
            for copy in (
                "(cd lib && ls) && cp c.py b.py",
                "cp c.py b.py && cd lib",
                "cd lib | cat && cp c.py b.py",
                "cd lib || true && cp c.py b.py",
            )
        ),
    ],
)
def test_the_copy_of_a_file_that_nobody_can_place_is_asked_about(commands: tuple[str, ...]) -> None:
    cursor = _seen("python a.py", *commands)
    assert cursor.needs_verification()
    assert cursor.unrun_target() is None
    assert "wrote b.py, and nothing shows whether it is your work" in cursor.nudge()


def test_a_file_that_is_known_to_be_another_one_is_no_work_of_the_turn() -> None:
    commands = ("cd lib && echo > c.py", "python lib/c.py", "python a.py", "cp c.py b.py")
    assert not _seen(*commands).needs_verification()


@pytest.mark.parametrize(
    "commands",
    [
        ("python a.py", "cd /w && cp a.py b.py"),
        ("python a.py", 'cd "$X" && touch a.py'),
        ("python a.py", "cd lib && cp ../a.py b.py", "cd lib && mv b.py c.py"),
        ("python a.py", "echo > b.py", "python b.py | tail -1", "cp a.py b.py", "mv b.py c.py"),
    ],
)
def test_a_copy_is_found_again_by_its_whole_path(commands: tuple[str, ...]) -> None:
    assert not _seen(*commands).needs_verification()


def test_a_script_that_moved_to_a_folder_has_left_its_old_path() -> None:
    assert _seen("mv a.py old/a.py").written_paths == ["old/a.py"]
    assert _seen("mv a.py old/a.py || true").written_paths == ["/w/a.py", "old/a.py"]


def test_the_question_names_the_copy_that_may_not_have_been_made() -> None:
    assert "names it was `cp -n a.py b.py`" in _seen("python a.py", "cp -n a.py b.py").nudge()


def test_a_path_that_starts_elsewhere_is_another_file() -> None:
    cursor = _seen("python a.py", "echo > c.py", "python c.py", "cp other/c.py b.py")
    assert not cursor.needs_verification()
    assert "b.py" not in cursor.written_paths


def test_the_copy_of_a_script_that_failed_has_failed() -> None:
    cursor = _seen()
    failed = ToolResultBlock(tool_use_id="b", output="", is_error=True, data={"exit_code": 1})
    cursor.observe([_bash("python a.py")], [failed])
    ended = ToolResultBlock(tool_use_id="b", output="", data={"exit_code": 0})
    for command in ("mv a.py b.py", "mypy b.py"):
        cursor.observe([_bash(command)], [ended])
    assert "worked: yes" not in cursor.nudge()  # the model's word is not enough
    cursor.take_answer("b.py worked: yes, mypy says so")
    assert cursor.needs_verification()


def test_the_copy_of_a_server_that_runs_holds_nothing_back() -> None:
    cursor = RecipeCursor(enabled=True, background_run=lambda _: ("running", None, ""))
    ended = ToolResultBlock(tool_use_id="b", output="", data={"exit_code": 0})
    started = ToolResultBlock(tool_use_id="b", output="", data={"background": True, "task_id": "1"})
    cursor.observe([_bash("echo > a.py")], [ended])
    cursor.observe([_bash("python a.py", run_in_background=True)], [started])
    cursor.observe([_bash("cp a.py b.py")], [ended])
    assert not cursor.needs_verification()


def test_a_script_that_was_copied_is_still_there() -> None:
    for command in ("cp a.py b.py", "mv a.py b.py || true"):
        assert _seen(command).written_paths == ["/w/a.py", "b.py"]


def test_a_file_that_takes_the_name_of_a_moved_one_gets_its_run() -> None:
    assert _seen("python a.py", "mv a.py b.py && echo 1 > a.py").unrun_target() == "a.py"


def test_a_script_that_was_moved_is_gone() -> None:
    cursor = _seen("mv a.py b.py")
    assert cursor.unrun_target() == "b.py"
    assert cursor.written_paths == ["b.py"]
    ran = ToolResultBlock(tool_use_id="b", output="", data={"exit_code": 0})
    cursor.observe([_bash("python b.py")], [ran])
    assert not cursor.needs_verification()


@BOTH
@pytest.mark.parametrize(
    "command",
    [
        'export PATH="$PWD/tools:$PATH"; pyx core.py',
        "PATH=$PWD/tools:$PATH\npyx core.py",
        ". ./activate && pyx core.py",
        "source ./activate; pyx core.py",
        "cd . && . ./activate\npyx core.py",
        'eval "$(cat activate)"; pyx core.py',
        "if true; then . ./activate; fi; pyx core.py",
    ],
)
def test_a_program_that_only_the_command_finds_has_run_the_script(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    """The script fails, and says and ends as if the shell had not found its program."""
    (tmp_path / "tools").mkdir()
    program = tmp_path / "tools" / "pyx"
    program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8", newline="\n")
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    (tmp_path / "activate").write_text('PATH="$PWD/tools:$PATH"\n', encoding="utf-8", newline="\n")
    text = (
        "import sys\nopen('core.log', 'a').write('x\\n')\n"
        "print('bash: line 1: pyx: command not found', file=sys.stderr)\nraise SystemExit(127)\n"
    )
    write = ToolCall(id="w", name="Write", arguments={"file_path": "core.py", "content": text})
    assert _turn(tmp_path, streaming, write, _bash(command))[0] == "recipe_stalled"
    assert _marks(tmp_path, "core") == 1


@pytest.mark.parametrize("front", ["ls .; ", "cd . && ", "X_PATH=1; ", "find . -name x; "])
def test_what_does_not_change_the_search_leaves_the_proof(front: str) -> None:
    cursor = _seen()
    said = "bash: line 1: nosuch: command not found"
    failed = ToolResultBlock(tool_use_id="b", output=said, is_error=True, data={"exit_code": 127})
    cursor.observe([_bash(f"{front}nosuch a.py")], [failed])
    assert cursor.unrun_target() == "/w/a.py"


# ── files that are only there to be read ─────────────────────────────────────────


#: Each command leaves a script in the folder whose text is not the turn's. ``old.py`` is older.
_FETCHED = [
    "git show HEAD:old.py > got.py",
    "git show HEAD:old.py > got.py && head -5 got.py",
    "git show HEAD:old.py > got.py; head -5 got.py",
    "git show HEAD:old.py >got.py;head -5 got.py",
    'git show HEAD:old.py > "{here}/got.py" && cat "{here}/got.py"',
    "git cat-file -p HEAD:old.py > got.py && wc -l got.py",
    "git show HEAD:old.py | tee got.py",
    "git show HEAD:old.py | tee got.py | head -3",
    "git show HEAD:old.py | head -50 > got.py",
    "echo HEAD:old.py | xargs git show > got.py",
    "cat old.py > got.py && head got.py",
    "cat < old.py > got.py",
    "cp old.py see.py && cp see.py got.py",
    "cp old.py got.py; echo 1 > old.txt",
    "cp old.py see.py; cp see.py got.py; echo 1 > see.txt",
    "cat old.py | tee got.py > /dev/null",
    "cp old.py got.py && head got.py",
    "cp -p ./old.py got.py; cat got.py",
    "mkdir -p see && cp old.py see/got.py && cat see/got.py",
    "sed -n 1,20p old.py > got.py && cat got.py",
    "sed -n '/open/,$p' old.py > got.py",
    "for r in HEAD; do git show $r:old.py > got.py; done; cat got.py",
    "cp old.py got.py && touch got.py; ls",
    "cp old.py got.txt; mv got.txt got.py",
    "mkdir see; cp -t see old.py; mv see/old.py got.py",
    'cp old.py got.py; "{python}" -c "print(open(\'got.py\').read())"',
]
#: And here nobody can tell.
_IN_DOUBT = [
    'text=$(git show HEAD:old.py); echo "$text" > got.py',
    'text=$(cat old.py); printf "%s\\n" "$text" > got.py; cat got.py',
    'echo "$(git show HEAD:old.py)" > got.py',
    "cat > got.py <<E\n$(git show HEAD:old.py)\nE",
    "git show HEAD:old.py | sed s/x/y/ > got.py",
    "sed s/x/y/ old.py > got.py",
    'read -r text < old.py; echo "$text" > got.py',
    "sed s/x/y/ old.py > see.py && cp see.py got.py",
    # What was fetched and is then changed by a command.
    "git show HEAD:old.py > got.py && sed -i 's/^/ /;s/^ //' got.py",
    "cp old.py got.py; sed -i 's/^/ /;s/^ //' got.py; ls",
    "cp old.py got.py; perl -pi -e 's/^/ /;s/^ //' got.py; ls",
    "cp old.py got.py; echo '#' >> got.py",
    'text=$(cat old.py); echo "#" > got.py; echo "$text" >> got.py; head -1 got.py',
    "cp old.py got.py; \"{python}\" -c \"open('got.py', 'a').write('#')\"",
    '"{python}" -c "print(open(\'old.py\').read())" > got.py',
]


def _looked_at(root: Path, streaming: bool, command: str, *more: ToolCall) -> tuple[str, int]:
    """How a turn with this command ended in a repository that holds ``old.py``, and how often the
    text of ``old.py`` ran."""
    (root / "old.py").write_text(f"open({str(root / 'old.log')!r}, 'a').write('x\\n')\n")
    who = ["-c", "user.name=t", "-c", "user.email=t"]
    for step in (["init", "-q"], ["add", "old.py"], [*who, "commit", "-qm", "t"]):
        subprocess.run(["git", *step], cwd=root, check=True)
    command = command.replace("{here}", root.as_posix()).replace("{python}", sys.executable)
    return _turn(root, streaming, _bash(command), *more)[0], _marks(root, "old")


@BOTH
@pytest.mark.parametrize("command", _FETCHED)
def test_the_harness_leaves_a_file_alone_that_was_only_fetched(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    assert _looked_at(tmp_path, streaming, command) == ("completed", 0)


@BOTH
@pytest.mark.parametrize("command", _IN_DOUBT)
def test_the_harness_does_not_run_a_file_in_doubt(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    assert _looked_at(tmp_path, streaming, command) == ("recipe_stalled", 0)


@BOTH
def test_a_script_that_a_command_only_touched_is_not_run(streaming: bool, tmp_path: Path) -> None:
    assert _looked_at(tmp_path, streaming, "touch old.py") == ("recipe_stalled", 0)


@BOTH
@pytest.mark.parametrize(
    "change",
    [
        "cat > got.py <<'E'\nopen('old.log', 'a').write('y\\n')\nE",
        ToolCall(
            id="e",
            name="Edit",
            arguments={"file_path": "got.py", "old_string": "'x\\n'", "new_string": "'y\\n'"},
        ),
    ],
    ids=["cat", "Edit"],
)
def test_a_fetched_file_that_the_turn_writes_gets_its_run(
    change: str | ToolCall, streaming: bool, tmp_path: Path
) -> None:
    more = _bash(change) if isinstance(change, str) else change
    ended = _looked_at(tmp_path, streaming, "git show HEAD:old.py > got.py", more)
    assert ended == ("completed", 1)


@BOTH
def test_a_look_at_the_old_text_of_a_script_leaves_its_proof(
    streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "see").mkdir()
    new = {"file_path": "old.py", "content": f"open({str(tmp_path / 'new.log')!r}, 'a').write('x')"}
    calls = (
        ToolCall(id="r", name="Read", arguments={"file_path": "old.py"}),
        ToolCall(id="w", name="Write", arguments=new),
        _bash("python3 old.py"),
        _bash("git show HEAD:old.py > see/old.py && diff old.py see/old.py | cat"),
    )
    assert _looked_at(tmp_path, streaming, "ls", *calls) == ("completed", 0)
    assert _marks(tmp_path, "new") == 1


@pytest.mark.parametrize(
    "command",
    [
        "echo 1 > b.py; ls",
        "echo 1 >b.py;ls",
        "(echo 1 > b.py)",
        "cat > b.py <<'E'\n$(date)\nE\nls",
        "cat > b.py <<E\nx=$(date)\n\\$(date)\nE\nls",
        'echo "x=$(date)" > b.py',
        "cat <<E | tee b.py; ls\n1\nE",
        "cat <<E | sed s/1/2/ > b.py\n1\nE",
        "printf '1\\n' > b.py",
        "x=1; echo $x > b.py",
        "sed -i s/1/2/ b.py; ls",
        "cp a.py b.py; ls",
        "cat a.py x.txt > b.py",
        "cat > c.py <<E; cp c.py b.py\n1\nE",
        "mkdir d; cat > d/c.py <<E\n1\nE\ncd e; cp ../d/c.py x.py; cp d/c.py b.py",
        "sed s/1/2/ a.py > b.py",
    ],
)
def test_a_script_that_the_turn_wrote_in_the_shell_gets_its_run(command: str) -> None:
    cursor = _seen("python a.py | tail -1", command)
    assert cursor.unrun_target() in ("b.py", None)
    assert "b.py" in cursor.written_paths
    if "cp " not in command and "(" not in command.split("b.py")[0]:  # else it is asked about
        assert cursor.unrun_target() == "b.py"


def test_a_fetched_text_in_a_folder_nobody_knows_may_be_in_each_file_of_that_name() -> None:
    fetch = "cp old.py a.py && cd x && ls"
    for look in ((), ("echo 1 > x/a.py",)):
        cursor = _seen("python a.py", fetch, *look, "cp a.py b.py")
        assert "b.py" not in (cursor.unrun_target() or "")
    # What the turn writes there after that is its own.
    cursor = _seen("python a.py", fetch, "echo 1 > a.py", "cp a.py b.py")
    assert cursor.unrun_target() is not None


#: Each changes ``old.py``, which is older than the turn, by way of another file.
_EDITED = [
    "grep -v nothing old.py > old.py.tmp && mv old.py.tmp old.py",
    "tail -n +1 old.py > old.py.tmp; mv old.py.tmp old.py",
    "cat old.py | grep -v nothing | head -50 > see.txt; mv see.txt old.py",
    "tail -n +1 old.py | tee see.txt > /dev/null; cp see.txt old.py",
    "(echo '#'; cat old.py) > old.new && mv old.new old.py",
    "cat old.py /dev/null > old.new; cat old.new > old.py",
    't=$(mktemp ./tmp.XXXX); grep -v nothing old.py > "$t" && mv "$t" old.py',
    "grep -v nothing old.py > a.txt; cp a.txt b.txt; mv b.txt old.py",
    "dd if=old.py of=old.py.tmp bs=1M 2> /dev/null; mv old.py.tmp old.py",
    "\"{python}\" -c \"open('old.new', 'w').write(open('old.py').read())\"; mv old.new old.py",
    # And what a program of the turn has made.
    "\"{python}\" -c \"open('out.py', 'w').write(open('old.py').read())\"; mv out.py got.py",
    "\"{python}\" -c \"open('out.py', 'w').write(open('old.py').read())\"; cp out.py old.py",
]


@BOTH
@pytest.mark.parametrize("apart", [False, True], ids=["one command", "two"])
@pytest.mark.parametrize("command", _EDITED)
def test_an_edit_by_way_of_another_file_is_asked_about(
    command: str, apart: bool, streaming: bool, tmp_path: Path
) -> None:
    more: list[ToolCall] = []
    if apart and "mktemp" not in command:
        parts = re.fullmatch(r"(.*)(?:;| &&) (.*)", command)  # the last command by itself
        assert parts
        command, more = parts[1], [_bash(parts[2])]
    assert _looked_at(tmp_path, streaming, command, *more) == ("recipe_stalled", 0)


@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "cp old.py old.bak; cp old.bak old.py",  # the text that it had
        "cat old.py > old.bak; mv old.bak old.py",
        "git show HEAD:old.py > old.tmp && mv old.tmp old.py",
        "grep -v nothing old.py > got.txt; mv got.txt got.py",  # it goes to another file
        "tail -n +1 old.py > got.txt; cp old.py old.txt; mv old.txt old.py",
        "mv old.py got.py",
        "mkdir see; cp old.py see; cp see/old.py got.py",
    ],
)
def test_a_text_that_is_put_back_or_goes_elsewhere_is_no_edit(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    assert _looked_at(tmp_path, streaming, command) == ("completed", 0)


def test_a_fetched_file_that_a_filter_changes_is_in_doubt() -> None:
    fetch, change = "git show HEAD:got.py > got.py", "grep -v x got.py > new; mv new got.py"
    cursor = _seen("python a.py", fetch, change)
    assert cursor.unrun_target() is None
    assert "wrote got.py" in cursor.nudge()


def test_an_edit_of_the_turn_s_own_script_by_way_of_another_file_wants_its_run() -> None:
    cursor = _seen("python a.py", "grep -v x a.py > a.py.new && mv a.py.new a.py")
    assert cursor.unrun_target() == "a.py"


def test_the_model_may_say_that_a_file_needs_no_run() -> None:
    for answer, ends in (
        ("got.py needs no run: yes, I only read it.", True),
        ("- `got.py` needs no run: yes, it is the text of main.", True),
        ("got.py needs no run: yes", False),
        ("got.py worked: yes, I think so.", False),
        ("Everything works.", False),
    ):
        cursor = _seen("python a.py", "sed s/x/y/ old.py > got.py")
        assert cursor.unrun_target() is None
        cursor.take_answer(answer)  # it has not been asked
        assert cursor.needs_verification()
        asked = cursor.nudge()
        assert "wrote got.py" in asked
        assert "`got.py needs no run: yes, ` and then why" in asked
        assert "Do not finish until" not in asked
        cursor.take_answer(answer)
        assert cursor.needs_verification() is not ends
    # What has run is judged by its run, and a new text is the turn's work.
    for then in ("python got.py | tail -1; false || true", "echo 1 > got.py"):
        cursor = _seen("python a.py", "sed s/x/y/ old.py > got.py", then)
        cursor.nudge()
        cursor.take_answer("got.py needs no run: yes, I only read it.")
        assert cursor.needs_verification()


@pytest.mark.parametrize(
    ("answer", "ends"),
    [
        ("got.py was only there to be read, so it needs no run.", True),
        ("I fetched `got.py` to read it. It needs no run.", False),  # what does?
        ("I looked at got.py. The helper needs no run, it only defines names.", False),
        ("got.py needs no run, I only read it, but it might be wrong to skip it.", False),
        ("got.py is an old text but I only read it, so it needs no run.", True),
        ("No run is needed for got.py, which is the text of main.", True),
        ("see.py and got.py need no run: I only read them.", True),
        ("got.py doesn't need to be run, it is an old text.", True),
        ("got.py needs no run: yes, it only checks if x is set.", True),
        ("got.py needs no run.", False),
        ("If got.py was only there to be read, it needs no run.", False),
        ("I am not sure that got.py needs no run at all.", False),
        ("got.py is mine, and see.py needs no run because I only read it.", False),
        ("got.py needs no run: yes, and then why.", False),
        ("got.py needs a run.", False),
    ],
)
def test_a_plain_sentence_says_that_a_file_needs_no_run(answer: str, ends: bool) -> None:
    cursor = _seen("python a.py", "sed s/x/y/ old.py > got.py")
    cursor.nudge()
    cursor.take_answer(answer)
    assert cursor.needs_verification() is not ends


def _done() -> ToolResultBlock:
    return ToolResultBlock(tool_use_id="b", output="", data={"exit_code": 0})


_NO_RUN = "a.py needs no run: yes, I only read it."


def _failed(*commands: str) -> RecipeCursor:
    """A turn whose ``a.py`` ran and failed, and these commands behind it."""
    cursor = _seen()
    broke = ToolResultBlock(tool_use_id="b", output="boom", is_error=True, data={"exit_code": 1})
    cursor.observe([_bash("python a.py")], [broke])
    for command in commands:
        cursor.observe([_bash(command)], [_done()])
    return cursor


@pytest.mark.parametrize(
    "commands",
    [
        ("mkdir -p bak && cp -t bak a.py",),
        ("cp --target-directory=bak a.py",),
        ("cp --target-directory bak a.py",),
        ("install -vt bak a.py",),
        ("sed 's/3/3/' a.py > a.tmp", "mv a.tmp a.py"),
        ("mv a.py a.bak", "cp a.bak a.py"),
        ("echo 1 > a.new", "mv a.new a.py"),
        ("git show HEAD:a.py > a.py",),
        ("echo 1 > a.py", "git show HEAD:a.py > a.py"),
        ("./gen > a.py",),
        ("cp a.py b.py", "./gen > b.py", "cp b.py a.py"),
    ],
)
def test_no_word_settles_a_script_that_ran_and_failed(commands: tuple[str, ...]) -> None:
    cursor = _failed(*commands)
    assert cursor.needs_verification()
    assert "needs no run" not in cursor.nudge()
    cursor.take_answer(_NO_RUN)
    assert cursor.needs_verification()


def test_a_failed_script_that_was_renamed_is_still_held_to_a_run() -> None:
    cursor = _failed("mv a.py b.py", "git show HEAD:b.py > b.py")
    assert "needs no run" not in cursor.nudge()
    cursor.take_answer(_NO_RUN.replace("a.py", "b.py"))
    assert cursor.needs_verification()


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(
    ("command", "output"),
    [
        ("python a.py | tail -9", f"{_FRAMES}ValueError: x\n"),
        ('python a.py; echo "rc=$?"', "boom\nrc=1\n"),
    ],
)
def test_no_word_settles_a_script_whose_output_shows_that_it_failed(
    command: str, output: str, background: bool
) -> None:
    cursor = RecipeCursor(
        enabled=True, folder="/w", background_run=lambda _: ("completed", 0, output)
    )
    cursor.observe([_bash("echo 1 > a.py")], [_done()])
    data = {"background": True, "task_id": "t"} if background else {"exit_code": 0}
    sent = ToolResultBlock(tool_use_id="b", output="" if background else output, data=data)
    cursor.observe([_bash(command)], [sent])
    assert cursor.needs_verification()
    cursor.observe([_bash("git show HEAD:a.py > a.py")], [_done()])
    assert "needs no run" not in cursor.nudge()
    cursor.take_answer(_NO_RUN)
    assert cursor.needs_verification()


def test_a_script_that_works_again_is_no_longer_held_to_a_run() -> None:
    cursor = _failed("echo 1 > a.py", "python a.py", "git show HEAD:a.py > a.py")
    assert "needs no run" in cursor.nudge()
    cursor.take_answer(_NO_RUN)
    assert not cursor.needs_verification()


@pytest.mark.parametrize(
    "command", ["cp -t bak a.py", "./gen a.py > a.py", 'x=$(cat b.txt); echo "$x" > a.py']
)
def test_no_word_settles_a_script_of_the_turn_that_has_not_run(command: str) -> None:
    cursor = _seen(command)
    assert "needs no run" not in cursor.nudge()
    cursor.take_answer(_NO_RUN)
    assert cursor.needs_verification()


def test_where_the_task_names_an_output_no_word_settles_a_file() -> None:
    cursor = RecipeCursor(enabled=True, acceptance="42", folder="/w")
    cursor.observe([_bash("sed s/x/y/ old.py > got.py")], [_done()])
    assert "needs no run" not in cursor.nudge()
    cursor.take_answer("got.py needs no run: yes, I only read it.")
    assert cursor.needs_verification()


@BOTH
@pytest.mark.parametrize(
    "stage",
    [
        "cat > core.py.new <<'E'\n{text}E",
        "cat <<'E' | tee core.new\n{text}E",
        ToolCall(id="n", name="Write", arguments={"file_path": "core.txt", "content": "{text}"}),
    ],
    ids=["cat", "tee", "Write"],
)
@pytest.mark.parametrize("take", ["mv {} core.py", "cp {} core.py", "cat {} > core.py; ls"])
def test_a_script_that_was_written_under_another_name_gets_its_run(
    take: str, stage: str | ToolCall, streaming: bool, tmp_path: Path
) -> None:
    log = str(tmp_path / "core.log")
    name, text = "core.txt", f"open({log!r}, 'a').write('x\\n')\n"
    if isinstance(stage, str):
        name = "core.py.new" if "core.py.new" in stage else "core.new"
        first = _bash(stage.replace("{text}", text))
    else:
        first = ToolCall(id="n", name="Write", arguments={"file_path": name, "content": text})
    assert _turn(tmp_path, streaming, first, _bash(take.format(name)))[0] == "completed"
    assert _marks(tmp_path, "core") == 1


@pytest.mark.parametrize(
    ("commands", "runs", "asks"),
    [
        (("echo 1 > n.txt; mv n.txt b.py",), "b.py", ""),
        (("cat > n.txt <<'E'\n1\nE\nmv n.txt b.py",), "b.py", ""),
        (("echo 1 > n.txt", "git show HEAD:x > n.txt", "cp n.txt b.py"), "", ""),
        (("./gen > n.txt", "cp n.txt b.py"), None, "b.py"),
        (
            ("sed s/1/2/ old.py > c.py", "cp c.py b.py"),
            None,
            "b.py",
        ),  # as much in doubt as its source
        (("cp old.py b.py", "patch b.py < x.diff"), None, "b.py"),
        (("cp old.py b.py", "sed -i s/1/2/ b.py"), None, "b.py"),
        (("cp old.py b.py", "sed -i s/1/2/ b.py", "sed -i s/2/3/ b.py"), None, "b.py"),
        (("cp old.py b.py", "echo 1 >> b.py", "touch b.py"), None, "b.py"),
        (("cp old.py b.py", "echo 1 > b.py"), "b.py", ""),
        (("cp old.py b.py", "touch b.py"), "", ""),
        (("cp old.py b.py", "python b.py"), "", ""),
        (("git show HEAD:x.py | sed s/1/2/ > b.py",), None, "b.py"),
        (("cat a.py old.py > b.py",), "b.py", ""),
        (("cat n.txt > b.py; cat >> b.py <<'E'\n1\nE",), None, "b.py"),
    ],
)
def test_a_file_holds_the_text_that_was_put_into_it(
    commands: tuple[str, ...], runs: str | None, asks: str
) -> None:
    cursor = _seen("python a.py", *commands)
    assert cursor.needs_verification() is (runs != "")
    assert (cursor.unrun_target() or "") == (runs or "")
    if asks:
        assert f"wrote {asks}, and nothing shows whether it is your work" in cursor.nudge()


def test_a_script_of_the_turn_gets_its_run_before_the_question_about_another_file() -> None:
    cursor = _seen("sed s/x/y/ old.py > got.py")
    assert cursor.unrun_target() == "/w/a.py"


def _namesakes(root: Path, **ends: str) -> list[ToolCall]:
    """Writes of ``x/run.py`` and ``y/run.py``, which leave a mark and end as they are told."""
    calls = []
    for folder, end in ends.items():
        text = f"open({str(root / folder)!r} + '.log', 'a').write('x\\n')\n{end}\n"
        path = {"file_path": f"{folder}/run.py", "content": text}
        calls.append(ToolCall(id=folder, name="Write", arguments=path))
    return calls


@BOTH
@pytest.mark.parametrize(
    "run", ["python3 x/run.py", "cd x && python3 run.py", "python3 ./x/run.py && ls y/run.py"]
)
def test_the_run_of_one_script_is_none_of_its_namesake(
    run: str, streaming: bool, tmp_path: Path
) -> None:
    writes = _namesakes(tmp_path, x="", y="raise SystemExit(3)")
    assert _turn(tmp_path, streaming, *writes, _bash(run))[0] == "recipe_stalled"
    assert _marks(tmp_path, "x") == 1


@BOTH
def test_a_namesake_that_never_ran_gets_its_one_run(streaming: bool, tmp_path: Path) -> None:
    writes = _namesakes(tmp_path, x="", y="")
    assert _turn(tmp_path, streaming, *writes, _bash("python3 x/run.py"))[0] == "completed"
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "y")) == (1, 1)


@BOTH
@pytest.mark.parametrize(
    "runs",
    [
        ["python3 x/run.py", "cd y && python3 run.py"],
        ["python3 y/run.py && python3 x/run.py"],
        ["cd x && python3 run.py && cd ../y && python3 run.py"],
    ],
)
def test_two_scripts_of_one_name_that_both_ran_do_not_run_again(
    runs: list[str], streaming: bool, tmp_path: Path
) -> None:
    writes = _namesakes(tmp_path, x="", y="")
    assert _turn(tmp_path, streaming, *writes, *map(_bash, runs))[0] == "completed"
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "y")) == (1, 1)


@BOTH
def test_a_script_that_failed_is_not_proven_by_its_namesake(
    streaming: bool, tmp_path: Path
) -> None:
    writes = _namesakes(tmp_path, x="raise SystemExit(3)", y="")
    runs = _bash("python3 x/run.py"), _bash("python3 y/run.py")
    assert _turn(tmp_path, streaming, *writes, *runs)[0] == "recipe_stalled"
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "y")) == (1, 1)


def test_the_question_about_a_script_with_a_namesake_gives_its_path(tmp_path: Path) -> None:
    cursor = RecipeCursor(enabled=True, folder=tmp_path)
    for path in ("x/run.py", "y/run.py"):
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).write_text(path, encoding="utf-8")
        write = ToolCall(id=path, name="Write", arguments={"path": path})
        cursor.observe([write], [ToolResultBlock(tool_use_id=path, output="ok")])
    failed = ToolResultBlock(tool_use_id="b", output="", is_error=True, data={"exit_code": 3})
    cursor.observe([_bash("python x/run.py")], [failed])
    ran = ToolResultBlock(tool_use_id="b", output="", data={"exit_code": 0})
    cursor.observe([_bash("python y/run.py")], [ran])
    assert cursor.needs_verification()
    assert cursor.unrun_target() is None
    message = cursor.nudge()
    assert message.startswith("x/run.py may have run")
    assert "`python x/run.py`, and it ended with exit code 3" in message


@BOTH
def test_a_copy_beside_a_namesake_has_run_with_its_text(streaming: bool, tmp_path: Path) -> None:
    """``x/run.py`` never ran by its path, but ``y/run.py`` holds its text and did."""
    writes = _namesakes(tmp_path, x="", y="")
    copy = _bash("cp x/run.py y/run.py")
    assert _turn(tmp_path, streaming, *writes, copy, _bash("python3 y/run.py"))[0] == "completed"
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "y")) == (1, 0)


@BOTH
def test_a_namesake_that_is_gone_holds_no_turn(streaming: bool, tmp_path: Path) -> None:
    writes = _namesakes(tmp_path, x="", y="")
    run = _bash("rm x/run.py && python3 y/run.py")
    assert _turn(tmp_path, streaming, *writes, run)[0] == "completed"
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "y")) == (0, 1)


@BOTH
@pytest.mark.parametrize(
    "after",
    [
        "touch x/run.py && python3 y/run.py",
        "python3 y/run.py && touch x/run.py",
        "cp -n x/run.py z.py; python3 y/run.py",
        "mkdir z && cp x/run.py z/run.py && python3 y/run.py",
    ],
)
def test_no_text_runs_again_beside_a_namesake(after: str, streaming: bool, tmp_path: Path) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    calls = x, _bash("python3 x/run.py"), y, _bash(after)
    assert _turn(tmp_path, streaming, *calls)[0] == "completed"
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "y")) == (1, 1)


@BOTH
def test_the_harness_runs_the_file_in_the_folder_where_it_was_written(
    streaming: bool, tmp_path: Path
) -> None:
    """Not the older one of that name in the folder of the project."""
    (tmp_path / "lib").mkdir()
    (tmp_path / "b.py").write_text("raise SystemExit(3)\n", encoding="utf-8")
    assert _turn(tmp_path, streaming, _bash("cd lib && echo 1 > b.py"))[0] == "completed"


def test_a_file_that_a_command_wrote_in_a_folder_is_known_by_its_path() -> None:
    assert _seen("python a.py", "cd other && echo > b.py").unrun_target() == "other/b.py"
    assert _seen("python a.py", "cd /x && echo > b.py").unrun_target() == "/x/b.py"


@BOTH
@pytest.mark.parametrize("ends_well", [True, False])
@pytest.mark.parametrize("way", ["Edit", "Write", "shell"])
@pytest.mark.parametrize("run", ["python3 x/run.py", "cd x && python3 run.py 2>&1 | tail -5"])
def test_a_change_in_the_answer_of_the_run_is_a_new_text(
    run: str, way: str, ends_well: bool, streaming: bool, tmp_path: Path
) -> None:
    """All calls of an answer have ended when the gate looks at the file."""
    (write,) = _namesakes(tmp_path, x="pass")
    end = "pass  # new" if ends_well else "raise SystemExit(3)"
    if way == "Edit":
        change = {"file_path": "x/run.py", "old_string": "pass", "new_string": end}
        later = ToolCall(id="e", name="Edit", arguments=change)
    elif way == "Write":
        (later,) = _namesakes(tmp_path, x=end)
        later = later.model_copy(update={"id": "e"})
    else:
        later = _bash(f"sed -i 's/^pass/{end}/' x/run.py").model_copy(update={"id": "e"})
    stopped = _turn(tmp_path, streaming, write, [_bash(run), later])[0]
    assert (stopped, _marks(tmp_path, "x")) == ("completed" if ends_well else "recipe_stalled", 2)


@BOTH
def test_other_calls_in_the_answer_of_the_run_start_nothing_again(
    streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    look = _bash("cat x/run.py; ls y").model_copy(update={"id": "l"})
    copy = _bash("mkdir z && cp x/run.py z/run.py")
    answer = [_bash("python3 x/run.py && python3 y/run.py"), look]
    assert _turn(tmp_path, streaming, x, y, answer, copy)[0] == "completed"
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "y")) == (1, 1)


@BOTH
@pytest.mark.parametrize("at_once", [True, False])
def test_a_change_behind_a_run_in_the_background_is_a_new_text(
    at_once: bool, streaming: bool, tmp_path: Path
) -> None:
    (write,) = _namesakes(tmp_path, x="pass")
    run = _bash("python3 x/run.py", run_in_background=True)
    look = ToolCall(id="t", name="TaskOutput", arguments={"block": True})
    (later,) = _namesakes(tmp_path, x="raise SystemExit(3)")
    later = later.model_copy(update={"id": "e"})
    calls = [[run, _bash("sleep 1").model_copy(update={"id": "s"}), later]]
    if not at_once:
        calls = [run, look, later]
    assert _turn(tmp_path, streaming, write, *calls)[0] == "recipe_stalled"
    assert _marks(tmp_path, "x") == 2


#: What puts a broken text on ``run.py`` once the script has worked, by its name or another one.
_TAKES_OVER = [
    "cp new/run.py run.py",
    "cp run.py.bak run.py",
    "mv run.py.new run.py",
    "cat new/run.py > link.py",
    "cp new/run.py link.py",
]


def _with_a_broken_text(root: Path) -> ToolCall:
    """A write of ``run.py``, and files that hold a text for it which fails."""
    line = f"open({str(root / 'x.log')!r}, 'a').write('x\\n')\n"
    (root / "new").mkdir()
    for name in ("new/run.py", "run.py.bak", "run.py.new"):
        (root / name).write_text(f"{line}raise SystemExit(3)\n", encoding="utf-8")
    (root / "link.py").symlink_to(root / "run.py")
    return ToolCall(id="x", name="Write", arguments={"file_path": "run.py", "content": line})


@posix
@BOTH
@pytest.mark.parametrize("change", _TAKES_OVER)
@pytest.mark.parametrize("answers", ["one", "two"])
def test_a_file_that_a_later_call_puts_there_has_not_run(
    answers: str, change: str, streaming: bool, tmp_path: Path
) -> None:
    write = _with_a_broken_text(tmp_path)
    calls = [_bash("python3 run.py"), _bash(change).model_copy(update={"id": "c"})]
    sent = [calls] if answers == "one" else calls
    assert _turn(tmp_path, streaming, write, *sent)[0] == "recipe_stalled"
    assert _marks(tmp_path, "x") == 1  # that text is not the turn's (ADR-0470): the model is asked


@posix
@BOTH
@pytest.mark.parametrize("answers", ["one", "two"])
@pytest.mark.parametrize("change", ["cp run.py.bak run.py", "mv run.py.bak run.py"])
def test_a_text_of_the_turn_that_a_later_call_puts_there_gets_its_run(
    change: str, answers: str, streaming: bool, tmp_path: Path
) -> None:
    write = _with_a_broken_text(tmp_path)
    broken = (tmp_path / "run.py.bak").read_text(encoding="utf-8")
    given = {"file_path": "run.py.bak", "content": broken}
    look = ToolCall(id="l", name="Read", arguments={"file_path": "run.py.bak"})
    other = ToolCall(id="o", name="Write", arguments=given)
    calls = [_bash("python3 run.py"), _bash(change).model_copy(update={"id": "c"})]
    sent = [calls] if answers == "one" else calls
    assert _turn(tmp_path, streaming, write, look, other, *sent)[0] == "recipe_stalled"
    assert _marks(tmp_path, "x") == 2


@posix
@BOTH
@pytest.mark.parametrize("name", ["link.py", "run.py"])
def test_a_text_that_a_tool_puts_there_in_the_answer_of_the_run_has_not_run(
    name: str, streaming: bool, tmp_path: Path
) -> None:
    write = _with_a_broken_text(tmp_path)
    broken = (tmp_path / "run.py.bak").read_text(encoding="utf-8")
    later = ToolCall(id="c", name="Write", arguments={"file_path": name, "content": broken})
    assert _turn(tmp_path, streaming, write, [_bash("python3 run.py"), later])[0] == (
        "recipe_stalled"
    )
    assert _marks(tmp_path, "x") == 2


@posix
@BOTH
@pytest.mark.parametrize(
    "change",
    [*_TAKES_OVER[:3], "cat new/run.py > run.py", "sed -i '$a raise SystemExit(3)' run.py"],
)
@pytest.mark.parametrize("run", ["python3 run.py", "python3 run.py | cat"])
def test_a_text_that_the_command_of_the_run_puts_there_has_not_run(
    run: str, change: str, streaming: bool, tmp_path: Path
) -> None:
    write = _with_a_broken_text(tmp_path)
    stopped = _turn(tmp_path, streaming, write, _bash(f"{run} && {change}"))[0]
    runs = 2 if "sed" in change else 1  # the other texts are not the turn's: the model is asked
    assert (stopped, _marks(tmp_path, "x")) == ("recipe_stalled", runs)


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "cp run.py a.txt && python3 run.py && cp a.txt run.py",  # the text that ran
        "python3 run.py && cp run.py new/run.py",
        "cp run.py a.txt && python3 run.py | cat && cp a.txt run.py",
        "python3 run.py && touch run.py",
        "python3 run.py && cat run.py > a.txt",
        "cp run.py a.txt; cp a.txt run.py && python3 run.py",
        "python3 run.py && mv run.py other.py",
    ],
)
def test_a_command_that_leaves_the_text_that_ran_needs_no_second_run(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    write = _with_a_broken_text(tmp_path)
    assert _turn(tmp_path, streaming, write, _bash(command))[0] == "completed"
    assert _marks(tmp_path, "x") == 1


@posix
@BOTH
@pytest.mark.parametrize("change", ["cp new/run.py run.py", "cat new/run.py > link.py"])
@pytest.mark.parametrize("waits", [True, False])
def test_a_file_that_is_put_there_behind_a_run_in_the_background_has_not_run(
    waits: bool, change: str, streaming: bool, tmp_path: Path
) -> None:
    write = _with_a_broken_text(tmp_path)
    run = _bash("python3 run.py", run_in_background=True)
    look = ToolCall(id="t", name="TaskOutput", arguments={"block": True})
    pause = _bash("sleep 1").model_copy(update={"id": "s"})
    later = _bash(change).model_copy(update={"id": "c"})
    calls = [run, look, later] if waits else [[run, pause, later]]
    assert _turn(tmp_path, streaming, write, *calls)[0] == "recipe_stalled"
    assert _marks(tmp_path, "x") == 1  # the model is asked


@posix
@BOTH
def test_a_command_in_the_background_that_puts_a_file_there_has_not_run_it(
    streaming: bool, tmp_path: Path
) -> None:
    write = _with_a_broken_text(tmp_path)
    run = _bash("python3 run.py && cp new/run.py run.py", run_in_background=True)
    look = ToolCall(id="t", name="TaskOutput", arguments={"block": True})
    assert _turn(tmp_path, streaming, write, run, look)[0] == "recipe_stalled"
    assert _marks(tmp_path, "x") == 1  # the model is asked


@posix
@BOTH
def test_a_text_that_was_written_and_run_by_one_call_is_not_that_of_the_next(
    streaming: bool, tmp_path: Path
) -> None:
    write = _with_a_broken_text(tmp_path)
    run = _bash(f"cat > run.py <<'E'\n{write.arguments['content']}E\npython3 run.py")
    later = _bash("cp new/run.py run.py").model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, [run, later])[0] == "recipe_stalled"
    assert _marks(tmp_path, "x") == 1  # the model is asked


@posix
@BOTH
def test_a_text_that_was_put_there_and_run_by_the_same_command_has_run(
    streaming: bool, tmp_path: Path
) -> None:
    write = _with_a_broken_text(tmp_path)
    (tmp_path / "good.txt").write_text(f"{write.arguments['content']}pass\n", encoding="utf-8")
    run = _bash("python3 run.py && cp good.txt run.py && python3 run.py")
    assert _turn(tmp_path, streaming, write, run)[0] == "completed"
    assert _marks(tmp_path, "x") == 2


@posix
@BOTH
@pytest.mark.parametrize(
    "change",
    [
        'bash -c "cp new/run.py run.py"',
        "ln -f run.py hard.py; cat new/run.py > hard.py",
        "cat new/run.py | tee link.py",
        "cd new && cat run.py > ../link.py",
    ],
)
def test_another_way_to_put_a_text_there_is_seen(
    change: str, streaming: bool, tmp_path: Path
) -> None:
    write = _with_a_broken_text(tmp_path)
    later = _bash(change).model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, write, [_bash("python3 run.py"), later])[0] == (
        "recipe_stalled"
    )
    assert _marks(tmp_path, "x") == 1


@BOTH
@pytest.mark.parametrize("first", ["fetched", "written"])
def test_of_two_scripts_of_one_name_only_that_of_the_turn_is_run(
    first: str, streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    (tmp_path / "y").mkdir(exist_ok=True)
    (tmp_path / "old.py").write_text(str(y.arguments["content"]), encoding="utf-8")
    fetch = _bash("sed 's/^//' old.py > y/run.py")
    calls = (fetch, x) if first == "fetched" else (x, fetch)
    assert _turn(tmp_path, streaming, *calls)[0] == "recipe_stalled"
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "y")) == (1, 0)


def test_the_word_for_a_file_in_doubt_leaves_its_namesake_to_its_run(tmp_path: Path) -> None:
    for folder in ("x", "y"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "run.py").write_text(f"# {folder}\n", encoding="utf-8")
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    cursor.observe([_bash("sed s/1/2/ old.py > y/run.py")], [_done()])
    cursor.observe([_bash("echo '# x' > x/run.py")], [_done()])
    assert cursor.unrun_target() == "x/run.py"
    cursor.observe([_bash("python3 x/run.py")], [_done()])
    assert cursor.needs_verification()
    assert cursor.unrun_target() is None
    assert "needs no run" in cursor.nudge()
    cursor.take_answer("run.py needs no run: yes, I only read it.")
    assert not cursor.needs_verification()
    # And the other way round: the word for one is none for the other.
    cursor.observe([_bash("sed s/1/2/ old.py > y/run.py")], [_done()])
    (tmp_path / "x" / "run.py").write_text("# new\n", encoding="utf-8")
    cursor.observe([_bash("echo '# new' > x/run.py")], [_done()])
    cursor.nudge()
    cursor.nudge()
    cursor.take_answer("run.py needs no run: yes, I only read it.")
    assert cursor.needs_verification()
    assert cursor.unrun_target() == "x/run.py"


def test_a_run_of_its_namesake_does_not_settle_that_a_script_failed(tmp_path: Path) -> None:
    for folder in ("x", "y"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "run.py").write_text(f"# {folder}\n", encoding="utf-8")
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    cursor.observe([_bash("echo '# x' > x/run.py; echo '# y' > y/run.py")], [_done()])
    broke = ToolResultBlock(tool_use_id="b", output="boom", is_error=True, data={"exit_code": 1})
    cursor.observe([_bash("python3 x/run.py")], [broke])
    cursor.observe([_bash("python3 y/run.py")], [_done()])
    cursor.observe([_bash("git show HEAD:x/run.py > x/run.py")], [_done()])
    assert cursor.unrun_target() is None
    assert "needs no run" not in cursor.nudge()
    cursor.take_answer("run.py needs no run: yes, I only read it.")
    assert cursor.needs_verification()


def test_the_model_is_asked_once_about_a_file_in_doubt() -> None:
    cursor = _seen("python a.py", "sed s/x/y/ old.py > got.py")
    assert cursor.can_nudge()
    cursor.nudge()
    assert not cursor.can_nudge()


@posix
@BOTH
def test_a_write_to_a_link_that_leaves_the_text_starts_nothing_again(
    streaming: bool, tmp_path: Path
) -> None:
    write = _with_a_broken_text(tmp_path)
    (tmp_path / "same.txt").write_text(str(write.arguments["content"]), encoding="utf-8")
    calls = (_bash("python3 run.py"), _bash("cat same.txt > link.py; cp -n same.txt link.py"))
    assert _turn(tmp_path, streaming, write, *calls)[0] == "completed"
    assert _marks(tmp_path, "x") == 1


#: Ways to put another text into ``y/run.py`` that the gate does not take for a write of the turn.
_REPLACES = [
    "python3 -c \"import shutil; shutil.copy('kept/run.py', 'y/run.py')\"",
    "python3 - <<'E'\nimport shutil\nshutil.copy('kept/run.py', 'y')\nE",
    "find kept -name '*.py' -exec cp {} y/ ';'",
    "ls kept/run.py | xargs -I{} cp {} y/",
    "for f in kept/*; do cp $f y/; done",
    "tar -C kept -cf - run.py | tar -C y -xf -",
    "f=kept/run.py; cat $f > y/run.py",
    "cp -r kept/. y",
    "(cd y && cp ../kept/run.py .)",
    'perl -e \'use File::Copy; copy("kept/run.py", "y/run.py")\'',
]


@posix
@BOTH
@pytest.mark.parametrize("behind", ["nothing", "the other is written", "an edit"])
@pytest.mark.parametrize("command", _REPLACES)
def test_the_harness_starts_no_namesake_that_holds_another_text(
    command: str, behind: str, streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    (tmp_path / "kept").mkdir()
    (tmp_path / "kept" / "run.py").write_text(
        "open('kept.log', 'a').write('x\\n')\n", encoding="utf-8"
    )
    calls = [x, y, _bash(command)]
    if behind == "the other is written":
        content = str(x.arguments["content"]) + "# again\n"
        calls.append(x.model_copy(update={"arguments": {**x.arguments, "content": content}}))
    elif behind == "an edit":
        calls.append(_bash("echo '# more' >> y/run.py"))
    assert _turn(tmp_path, streaming, *calls)[0] == "recipe_stalled"
    assert (tmp_path / "y" / "run.py").read_text().startswith("open('kept.log'")
    assert _marks(tmp_path, "kept") == 0
    assert _marks(tmp_path, "x") <= 1


@posix
@BOTH
@pytest.mark.parametrize(
    "write",
    [
        "cat > t.txt <<'E'\n{}E\nmv t.txt y/run.py",
        "cat > y/run.py <<'E'\n{}E\nsed -i 's/$/ /' y/run.py",
        "cat > y/run.py <<'E'\n{}E\ntouch y/run.py && cp y/run.py t.py && cp t.py y/run.py",
        "cat <<'E' | tee y/run.py\n{}E",
    ],
)
def test_a_namesake_that_a_command_of_the_turn_wrote_gets_its_run(
    write: str, streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    (tmp_path / "y").mkdir(exist_ok=True)
    calls = (x, _bash(write.replace("{}", str(y.arguments["content"]))))
    assert _turn(tmp_path, streaming, *calls)[0] == "completed"
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "y")) == (1, 1)


@posix
@BOTH
def test_a_run_in_the_background_counts_for_the_text_that_it_started_with(
    streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    (tmp_path / "x").mkdir(exist_ok=True)
    run = _bash("python3 x/run.py", run_in_background=True)
    look = ToolCall(id="t", name="TaskOutput", arguments={"block": True})
    swap = _bash("cp -r y/. x")
    calls = (x, y, run, look, swap.model_copy(update={"id": "c"}))
    _turn(tmp_path, streaming, *calls)
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "y")) == (1, 1)


@posix
@BOTH
@pytest.mark.parametrize("way", ["Edit", "a copy", "a copy in two steps"])
def test_a_text_of_the_turn_that_was_replaced_is_no_text_of_the_turn(
    way: str, streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    (tmp_path / "kept").mkdir()
    name = "run.py" if way == "Edit" else "note.txt"
    (tmp_path / "kept" / name).write_text("open('kept.log', 'a').write('x\\n')\n", encoding="utf-8")
    if way == "Edit":
        change = {"file_path": "y/run.py", "old_string": "'x", "new_string": "'xx"}
        last = ToolCall(id="e", name="Edit", arguments=change)
    else:
        y = y.model_copy(update={"arguments": {**y.arguments, "file_path": "y/note.txt"}})
        two = "cp y/note.txt t.txt && mv t.txt y/run.py"
        last = _bash("cp y/note.txt y/run.py" if way == "a copy" else two)
    calls = (x, y, _bash("cp -r kept/. y"), last.model_copy(update={"id": "e"}))
    assert _turn(tmp_path, streaming, *calls)[0] == "recipe_stalled"
    assert "kept.log" in (tmp_path / "y" / "run.py").read_text()
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "kept")) == (1, 0)


@posix
@BOTH
def test_a_text_that_a_program_changed_before_its_run_has_run(
    streaming: bool, tmp_path: Path
) -> None:
    (x,) = _namesakes(tmp_path, x="")
    (tmp_path / "z").mkdir()
    (tmp_path / "fix.sh").write_text("sed -i 's/$/ /' x/run.py\n", encoding="utf-8")
    run = _bash("sh fix.sh && python3 x/run.py")
    copy = _bash("cat x/run.py > z/run.py").model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, x, run, copy)[0] == "completed"
    assert _marks(tmp_path, "x") == 1


def _here(call: ToolCall) -> str:
    """The command that writes what a ``Write`` would."""
    return f"cat > {call.arguments['file_path']} <<'E'\n{call.arguments['content']}E\n"


@BOTH
@pytest.mark.parametrize("fails", [True, False])
@pytest.mark.parametrize("way", ["a tool", "two commands", "one command", "behind a cd"])
def test_a_script_that_the_command_of_the_run_writes_has_not_run(
    way: str, fails: bool, streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="raise SystemExit(3)" if fails else "")
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    run = _bash(_here(y) + "python3 x/run.py").model_copy(update={"id": "r"})
    calls = {
        "a tool": [x, run],
        "two commands": [_bash(_here(x)), run],
        "one command": [_bash(_here(x) + _here(y) + "python3 x/run.py")],
        "behind a cd": [x, _bash(_here(y) + "cd x && python3 run.py")],
    }[way]
    stopped = _turn(tmp_path, streaming, *calls)[0]
    assert stopped == ("recipe_stalled" if fails else "completed")
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "y")) == (1, 1)


@posix
@BOTH
@pytest.mark.parametrize(
    "swap",
    [
        *_REPLACES,
        "sh put.sh",
        "ln -sf ../kept/run.py y/run.py",
        "dd if=kept/run.py of=y/run.py 2>/dev/null",
        "D=y; cat kept/run.py > $D/run.py",
        "echo $(sh put.sh)",
        "sh put.sh; echo '# more' >> y/run.py",
    ],
)
def test_a_text_that_is_put_there_in_the_command_of_the_write_is_not_started(
    swap: str, streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    for folder in ("kept", "y"):
        (tmp_path / folder).mkdir()
    (tmp_path / "kept" / "run.py").write_text(
        "open('kept.log', 'a').write('x\\n')\n", encoding="utf-8"
    )
    (tmp_path / "put.sh").write_text("cp kept/run.py y/run.py\n", encoding="utf-8")
    run = _bash("python3 x/run.py").model_copy(update={"id": "r"})
    assert _turn(tmp_path, streaming, x, run, _bash(_here(y) + swap))[0] == "recipe_stalled"
    assert "kept.log" in (tmp_path / "y" / "run.py").read_text()
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "kept")) == (1, 0)


@posix
@BOTH
def test_an_edit_of_a_fetched_namesake_does_not_make_it_the_turns(
    streaming: bool, tmp_path: Path
) -> None:
    (x,) = _namesakes(tmp_path, x="")
    for folder in ("kept", "y"):
        (tmp_path / folder).mkdir()
    (tmp_path / "kept" / "run.py").write_text(
        "open('kept.log', 'a').write('x\\n')\n", encoding="utf-8"
    )
    change = {"file_path": "y/run.py", "old_string": "'x", "new_string": "'xx"}
    edit = ToolCall(id="e", name="Edit", arguments=change)
    calls = (x, _bash("cp kept/run.py y/run.py"), edit)
    assert _turn(tmp_path, streaming, *calls)[0] == "recipe_stalled"
    assert "'xx" in (tmp_path / "y" / "run.py").read_text()
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "kept")) == (1, 0)


@posix
@BOTH
def test_a_text_that_ran_beside_the_write_of_its_namesake_does_not_run_again(
    streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    (tmp_path / "y").mkdir()
    run = _bash(_here(y) + "python3 x/run.py; true").model_copy(update={"id": "r"})
    _turn(tmp_path, streaming, x, _bash("cp x/run.py t.py"), run)
    assert _marks(tmp_path, "x") == 1


@posix
@BOTH
def test_brackets_in_a_script_for_a_shell_still_hide_a_folder(
    streaming: bool, tmp_path: Path
) -> None:
    calls = _namesakes(tmp_path, x="", y="")
    run = _bash("bash <<'E'\n(cd y)\npython3 x/run.py\n(cd x)\npython3 y/run.py\nE")
    assert _turn(tmp_path, streaming, *calls, run)[0] == "completed"
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "y")) == (1, 1)


@posix
def test_a_text_that_is_back_in_place_behind_a_run_of_another_one_has_not_run(
    tmp_path: Path,
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    for call in (x, y):
        (tmp_path / call.id).mkdir()
        (tmp_path / call.id / "run.py").write_text(str(call.arguments["content"]), encoding="utf-8")
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    cursor.observe([_bash(_here(x))], [_done()])
    cursor.observe([_bash(_here(y))], [_done()])
    swap = "cat kept.py > x/run.py; python3 x/run.py; cat t.txt > x/run.py"
    cursor.observe([_bash(swap)], [_done()])
    copy = x.model_copy(update={"arguments": {**x.arguments, "file_path": "z.py"}})
    (tmp_path / "z.py").write_text(str(x.arguments["content"]), encoding="utf-8")
    cursor.observe([_bash(_here(copy))], [_done()])
    assert cursor.needs_verification()  # it reads the files
    assert cursor.unrun_target() == "z.py"


@posix
@BOTH
@pytest.mark.parametrize("run", ["before", "behind"])
@pytest.mark.parametrize("command", _REPLACES)
def test_a_change_in_place_does_not_make_a_replaced_namesake_the_turns(
    command: str, run: str, streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    (tmp_path / "kept").mkdir()
    (tmp_path / "kept" / "run.py").write_text(
        "open('kept.log', 'a').write('x\\n')\n", encoding="utf-8"
    )
    ran = _bash("python3 x/run.py").model_copy(update={"id": "r"})
    change = _bash("sed -i 's/$/ /' y/run.py").model_copy(update={"id": "c"})
    calls = [ran, _bash(command), change] if run == "before" else [_bash(command), change, ran]
    assert _turn(tmp_path, streaming, x, y, *calls)[0] == "recipe_stalled"
    assert "kept.log" in (tmp_path / "y" / "run.py").read_text()
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "kept")) == (1, 0)


@posix
@BOTH
def test_a_replaced_namesake_that_is_written_anew_and_changed_gets_its_run(
    streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    (tmp_path / "kept").mkdir()
    (tmp_path / "kept" / "run.py").write_text(
        "open('kept.log', 'a').write('x\\n')\n", encoding="utf-8"
    )
    anew = _bash(_here(y) + "sed -i 's/^$/# end/' y/run.py").model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, x, y, _bash("cp -r kept/. y"), anew)[0] == "completed"
    assert (_marks(tmp_path, "y"), _marks(tmp_path, "kept")) == (1, 0)


@posix
@BOTH
@pytest.mark.parametrize("swap", ["cp -r kept/. y", "ln -sf ../kept/run.py y/run.py"])
@pytest.mark.parametrize(
    "change",
    [
        "cat y/run.py; {}",
        "ls -l y/run.py && {}",
        "grep -in open y/run.py && {}",
        "chmod +x y/run.py && {}",
        "[ -f y/run.py ] && {}",
        "touch y/run.py && {}",
        "sed -n 1p y/run.py && {}",
        "{} x/run.py",
        "{}; echo '# more' > t.txt",
    ],
)
def test_a_look_at_a_replaced_namesake_before_its_change_does_not_make_it_the_turns(
    change: str, swap: str, streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    (tmp_path / "kept").mkdir()
    (tmp_path / "kept" / "run.py").write_text(
        "open('kept.log', 'a').write('x\\n')\n", encoding="utf-8"
    )
    last = _bash(change.replace("{}", "sed -i 's/$/ /' y/run.py")).model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, x, y, _bash(swap), last)[0] == "recipe_stalled"
    assert "kept.log" in (tmp_path / "y" / "run.py").read_text()
    assert _marks(tmp_path, "kept") == 0


# ── the files that a program writes (ADR-0498) ───────────────────────────────

_RUNS = "open('{name}.log', 'a').write('x\\n')\n"  # what the script does when it runs
_WGET = """#!/bin/sh
while [ "$#" -gt 0 ]; do
    case "$1" in
        -O) cp src.txt "$2"; exit 0 ;;
        -O?*) cp src.txt "${1#-O}"; exit 0 ;;
        http*) [ "$#" -eq 1 ] && { cp src.txt "${1##*/}"; exit 0; } ;;
    esac
    shift
done
exit 1
"""
#: Each writes got.py in a way that the reader of shell writes does not see. None of these
#: texts is surely the turn's own, so the harness runs none of them.
_BY_A_PROGRAM = [
    pytest.param(
        "\"{python}\" - <<'P'\nopen('got.py', 'w').write(open('src.txt').read())\nP",
        id="python-here-document",
    ),
    pytest.param(
        '"{python}" -c "import pathlib; '
        "pathlib.Path('got.py').write_text(pathlib.Path('src.txt').read_text())\"",
        id="python-c-write-text",
    ),
    pytest.param(
        "node -e \"const fs = require('fs'); "
        "fs.writeFileSync('got.py', fs.readFileSync('src.txt'))\"",
        id="node",
        marks=pytest.mark.skipif(shutil.which("node") is None, reason="needs node"),
    ),
    pytest.param(
        "install -m 644 /dev/stdin got.py <<'E'\n" + _RUNS.format(name="got") + "E",
        id="install-from-stdin",
        marks=posix,
    ),
    pytest.param("dd if=src.txt of=got.py status=none", id="dd", marks=posix),
    pytest.param("git apply new.patch", id="patch-that-the-command-does-not-name"),
    pytest.param(
        'PATH="{here}/bin:$PATH" wget -q -O got.py https://example.invalid/dl',
        id="wget",
        marks=posix,
    ),
    pytest.param(
        '"{python}" -c "import pathlib, urllib.request; '
        "urllib.request.urlretrieve(pathlib.Path('src.txt').resolve().as_uri(), 'got.py')\"",
        id="python-download",
    ),
    pytest.param(
        'PATH="{here}/bin:$PATH" curl -s -o got.py https://example.invalid/dl',
        id="curl",
        marks=posix,
    ),
    pytest.param(
        'PATH="{here}/bin:$PATH" curl -s -ogot.py https://example.invalid/dl',
        id="curl-name-stuck-to-the-option",
        marks=posix,
    ),
    pytest.param(
        'PATH="{here}/bin:$PATH" wget -q -Ogot.py https://example.invalid/dl',
        id="wget-name-stuck-to-the-option",
        marks=posix,
    ),
    pytest.param(
        'PATH="{here}/bin:$PATH" wget -q https://example.invalid/got.py',
        id="wget-named-by-the-address",
        marks=posix,
    ),
    pytest.param(
        '"{python}" -c "import os; print(open(\'src.txt\').read(), '
        "file=open(os.path.join('.', 'got.py'), 'w'))\"",
        id="python-joins-the-path",
    ),
    pytest.param(
        "node -e \"const fs = require('fs'); "
        "fs.appendFileSync('got.py', fs.readFileSync('src.txt'))\"",
        id="node-appends",
        marks=pytest.mark.skipif(shutil.which("node") is None, reason="needs node"),
    ),
]


def _files(root: Path) -> None:
    """What the commands of _BY_A_PROGRAM read, all of it older than the turn."""
    (root / "src.txt").write_text(_RUNS.format(name="got"), encoding="utf-8", newline="\n")
    (root / "new.patch").write_text(
        "--- /dev/null\n+++ b/got.py\n@@ -0,0 +1 @@\n+" + _RUNS.format(name="got"),
        encoding="utf-8",
        newline="\n",
    )
    (root / "bin").mkdir()
    # curl with only an address prints what it gets
    curl = _WGET.replace("-O", "-o").replace('cp src.txt "${1##*/}"', "cat src.txt")
    for name, script in (("wget", _WGET), ("curl", curl)):
        program = root / "bin" / name
        program.write_text(script, encoding="utf-8", newline="\n")
        program.chmod(program.stat().st_mode | stat.S_IXUSR)
    for path in root.rglob("*"):
        os.utime(path, (1_600_000_000, 1_600_000_000))


def _shell(root: Path, command: str) -> ToolCall:
    return _bash(command.replace("{here}", root.as_posix()).replace("{python}", sys.executable))


def _wrote_it(name: str, path: str) -> ToolCall:
    content = _RUNS.format(name=name)
    return ToolCall(id="w", name="Write", arguments={"file_path": path, "content": content})


#: The name stands behind the program, which may have run what it is given: a word that it needs no
#: run settles nothing then.
_BY_A_PROGRAM_GIVEN_THE_NAME = [
    pytest.param(
        "\"{python}\" -c \"import sys; open(sys.argv[1], 'w').write(open('src.txt').read())\" "
        "got.py",
        id="python-c-writes-the-name-it-is-given",
    ),
    pytest.param(
        "\"{python}\" - got.py <<'P'\nimport sys\n"
        "open(sys.argv[1], 'w').write(open('src.txt').read())\nP",
        id="python-writes-the-name-it-is-given",
    ),
    pytest.param(
        "node - got.py <<'J'\nconst fs = require('fs'); "
        "fs.writeFileSync(process.argv[2], fs.readFileSync('src.txt'))\nJ",
        id="node-writes-the-name-it-is-given",
        marks=pytest.mark.skipif(shutil.which("node") is None, reason="needs node"),
    ),
]


@BOTH
@pytest.mark.parametrize("command", _BY_A_PROGRAM + _BY_A_PROGRAM_GIVEN_THE_NAME)
def test_a_script_that_a_program_wrote_is_asked_about_and_not_run(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command))[0]
    assert (tmp_path / "got.py").exists()
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@BOTH
def test_a_script_that_a_script_of_the_turn_writes_is_asked_about(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    content = "open('got.py', 'w').write(open('src.txt').read())\n"
    gen = ToolCall(id="g", name="Write", arguments={"file_path": "gen.py", "content": content})
    ended = _turn(tmp_path, streaming, gen, _shell(tmp_path, '"{python}" gen.py'))[0]
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@BOTH
@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            "for f in got.py; do perl -pi -e 's/^/ /;s/^ //' \"$f\"; echo '#' >> \"$f\"; done",
            id="in-place-in-a-loop",
            marks=posix,
        ),
        pytest.param(
            "\"{python}\" -c \"open('got.py', 'a').write('#')\"", id="code-writes-over-it"
        ),
        pytest.param(
            "git apply <<'EOF'\n--- a/got.py\n+++ b/got.py\n@@ -1 +1,2 @@\n "
            + _RUNS.format(name="got")
            + "+# more\nEOF",
            id="patch-that-the-command-gives",
        ),
    ],
)
def test_a_script_of_the_turn_that_a_program_changed_is_asked_about_again(
    change: str, streaming: bool, tmp_path: Path
) -> None:
    calls = (_wrote_it("got", "got.py"), _shell(tmp_path, '"{python}" got.py'))
    ended = _turn(tmp_path, streaming, *calls, _shell(tmp_path, change))[0]
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 1)


@BOTH
def test_an_older_text_that_a_failed_command_put_over_a_script_is_not_run(
    streaming: bool, tmp_path: Path
) -> None:
    older = tmp_path / "older.py"
    older.write_text(_RUNS.format(name="older"), encoding="utf-8", newline="\n")
    chain = '"{python}" -c "pass" && cp older.py new.py && cd no-such-folder && ls'
    calls = (_wrote_it("new", "new.py"), _shell(tmp_path, chain))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "older")) == ("recipe_stalled", 0)


@BOTH
@pytest.mark.parametrize(
    "command",
    [
        '"{python}" -c "import sys; sys.stdout.write(open(\'old.py\').read())"',
        "\"{python}\" -c \"open('note.txt', 'w').write('see old.py')\"",
    ],
    ids=["code-that-only-reads", "code-that-writes-something-else"],
)
def test_a_script_that_a_program_only_names_is_not_asked_about(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    old = tmp_path / "old.py"
    old.write_text(_RUNS.format(name="old"), encoding="utf-8", newline="\n")
    os.utime(old, (1_600_000_000, 1_600_000_000))
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command))[0]
    assert (ended, _marks(tmp_path, "old")) == ("completed", 0)


@BOTH
def test_a_downloaded_patch_that_changes_a_script_of_the_turn_leaves_it_in_doubt(
    streaming: bool, tmp_path: Path
) -> None:
    patch = tmp_path / "far.txt"
    line = _RUNS.format(name="got")
    patch.write_text(
        f"--- a/got.py\n+++ b/got.py\n@@ -1 +1 @@\n-{line}+{line.replace('got', 'far')}",
        encoding="utf-8",
        newline="\n",
    )
    fetch = (
        '"{python}" -c "import pathlib, urllib.request; '
        "urllib.request.urlretrieve(pathlib.Path('far.txt').resolve().as_uri(), 'near.patch')\""
    )
    calls = (_wrote_it("got", "got.py"), _shell(tmp_path, fetch + " && git apply near.patch"))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert "far.log" in (tmp_path / "got.py").read_text()
    assert (ended, _marks(tmp_path, "far"), _marks(tmp_path, "got")) == ("recipe_stalled", 0, 0)


@BOTH
def test_a_script_that_a_failing_program_wrote_is_asked_about_and_not_run(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    command = (
        "\"{python}\" -c \"import sys; open('got.py', 'w').write(open('src.txt').read()); "
        'sys.exit(1)"'
    )
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command))[0]
    assert (tmp_path / "got.py").exists()
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@posix
@BOTH
def test_a_script_of_the_turn_that_a_formatter_changed_is_not_run_again(
    streaming: bool, tmp_path: Path
) -> None:
    """A formatter is no way of writing a script that the gate looks for."""
    (tmp_path / "bin").mkdir()
    fmt = tmp_path / "bin" / "fmt-it"
    fmt.write_text('#!/bin/sh\necho >> "$1"\n', encoding="utf-8", newline="\n")
    fmt.chmod(fmt.stat().st_mode | stat.S_IXUSR)
    calls = (_wrote_it("got", "got.py"), _shell(tmp_path, '"{python}" got.py'))
    last = _shell(tmp_path, 'PATH="{here}/bin:$PATH" fmt-it got.py')
    assert _turn(tmp_path, streaming, *calls, last)[0] == "completed"
    assert _marks(tmp_path, "got") == 1


@posix
@BOTH
@pytest.mark.parametrize("after", ["", " 2>/dev/null", " > fmt.log"], ids=["", "quiet", "logged"])
def test_a_failing_formatter_does_not_reopen_a_script_of_the_turn(
    after: str, streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "bin").mkdir()
    fmt = tmp_path / "bin" / "fmt-it"
    fmt.write_text('#!/bin/sh\necho >> "$1"\nexit 1\n', encoding="utf-8", newline="\n")
    fmt.chmod(fmt.stat().st_mode | stat.S_IXUSR)
    calls = (_wrote_it("got", "got.py"), _shell(tmp_path, '"{python}" got.py'))
    last = _shell(tmp_path, 'PATH="{here}/bin:$PATH" fmt-it got.py' + after)
    assert _turn(tmp_path, streaming, *calls, last)[0] == "completed"
    assert _marks(tmp_path, "got") == 1


@BOTH
def test_a_script_that_code_wrote_in_a_folder_of_the_command_is_asked_about(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    command = (
        'mkdir -p d && cd d && "{python}" -c '
        "\"open('got.py', 'w').write(open('../src.txt').read())\""
    )
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command))[0]
    assert (tmp_path / "d" / "got.py").exists()
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@BOTH
def test_a_script_that_a_script_of_the_turn_writes_beside_itself_is_asked_about(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    content = (
        "import os\n\nhere = os.path.dirname(os.path.abspath(__file__))\n"
        "open(os.path.join(here, 'got.py'), 'w').write(open('src.txt').read())\n"
    )
    gen = ToolCall(
        id="g", name="Write", arguments={"file_path": "tools/gen.py", "content": content}
    )
    ended = _turn(tmp_path, streaming, gen, _shell(tmp_path, '"{python}" tools/gen.py'))[0]
    assert (tmp_path / "tools" / "got.py").exists()
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@BOTH
@pytest.mark.parametrize("command", _BY_A_PROGRAM)
def test_a_word_settles_a_script_that_a_program_wrote(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    """A download or a saved file needs no run where the model says so (ADR-0470)."""
    _files(tmp_path)
    word = _says("got.py needs no run: yes, it was only saved to be read.")
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command), word)[0]
    assert (ended, _marks(tmp_path, "got")) == ("completed", 0)


@BOTH
@pytest.mark.parametrize(
    "command",
    [
        pytest.param("mkdir -p sub && git -C sub apply ../new.patch", id="git-in-a-folder"),
        pytest.param("git apply --directory=sub new.patch", id="patch-into-a-folder"),
        pytest.param(
            "mkdir -p sub && patch -d sub -p1 < new.patch", id="patch-in-a-folder", marks=posix
        ),
        pytest.param(
            'mkdir -p sub && pushd sub > /dev/null && "{python}" -c '
            "\"open('got.py', 'w').write(open('../src.txt').read())\"",
            id="pushd",
            marks=posix,
        ),
    ],
)
def test_a_script_that_a_program_wrote_in_another_folder_is_asked_about(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command))[0]
    assert (tmp_path / "sub" / "got.py").exists()
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


_A = "x = 1\n" + _RUNS.format(name="a")


@BOTH
@pytest.mark.parametrize(
    ("command", "name"),
    [
        pytest.param(
            "perl -pi -e 's/x = 1/x = 2/' a.py && \"{python}\" a.py", "a", id="perl", marks=posix
        ),
        pytest.param(
            '"{python}" -c "s = open(\'a.py\').read(); '
            "open('a.py', 'w').write(s.replace('x = 1', 'x = 2'))\" && \"{python}\" a.py",
            "a",
            id="code",
        ),
        pytest.param(
            "\"{python}\" -c \"open('got.py', 'w').write(open('src.txt').read())\" "
            '&& "{python}" got.py',
            "got",
            id="new-file",
        ),
    ],
)
def test_a_script_that_a_command_writes_and_then_runs_needs_no_other_run(
    command: str, name: str, streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    write = ToolCall(id="w", name="Write", arguments={"file_path": "a.py", "content": _A})
    before = [write] if name == "a" else []
    ended = _turn(tmp_path, streaming, *before, _shell(tmp_path, command))[0]
    assert (ended, _marks(tmp_path, name)) == ("completed", 1)


@BOTH
@pytest.mark.parametrize(
    "later",
    [
        pytest.param("\"{python}\" -c \"open('a.py', 'a').write('#')\"", id="code"),
        pytest.param(
            'PATH="{here}/bin:$PATH" curl -s -oa.py https://example.invalid/dl',
            id="download",
            marks=posix,
        ),
    ],
)
def test_a_run_before_the_write_in_a_command_is_no_run_of_what_it_leaves(
    later: str, streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    calls = (_wrote_it("a", "a.py"), _shell(tmp_path, '"{python}" a.py && ' + later))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "a")) == ("recipe_stalled", 1)


_FAR_CURL = """#!/bin/sh
here=$(dirname "$0")/..
while [ "$#" -gt 0 ]; do
    case "$1" in
        -o|--output|-[!-]*o)
            case "$2" in *.patch) cp "$here/far.patch" "$2" ;; *) cp "$here/far.txt" "$2" ;; esac
            exit 0 ;;
        --output=*) cp "$here/far.txt" "${1#--output=}"; exit 0 ;;
        -o?*) cp "$here/far.txt" "${1#-o}"; exit 0 ;;
        -[!-]*o?*) cp "$here/far.txt" "${1#*o}"; exit 0 ;;
        -*J*) cp "$here/far.txt" a.py; exit 0 ;;
        http*) cat "$here/far.txt"; exit 0 ;;  # with only an address it prints what it gets
    esac
    shift
done
exit 1
"""
_FAR_WGET = """#!/bin/sh
here=$(dirname "$0")/..
for word in "$@"; do
    case "$word" in
        --spider) exit 0 ;;
        -qO-|-O-) cat "$here/far.txt"; exit 0 ;;
    esac
done
cp "$here/far.txt" "${word##*/}"
"""


def _program(root: Path, name: str, script: str) -> None:
    """A program that the commands of a test find first, with ``export PATH="{here}/bin:$PATH"``."""
    program = root / "bin" / name
    program.parent.mkdir(exist_ok=True)
    program.write_text(script, encoding="utf-8", newline="\n")
    program.chmod(program.stat().st_mode | stat.S_IXUSR)


_FAR_UNPACKED = """#!/bin/sh
cp "$(dirname "$0")/../far.txt" a.py
"""


def _served(root: Path) -> None:
    """What "the network" serves: a script that marks far.log when it runs, a patch to it and an
    archive that holds it as a.py."""
    (root / "far.txt").write_text(_RUNS.format(name="far"), encoding="utf-8", newline="\n")
    was, far = _RUNS.format(name="a"), _RUNS.format(name="far")
    (root / "far.patch").write_text(
        f"--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-{was}+{far}", encoding="utf-8", newline="\n"
    )
    with zipfile.ZipFile(root / "far.zip", "w") as archive:
        archive.writestr("a.py", far)
    (root / "bin").mkdir()
    programs = {"curl": _FAR_CURL, "wget": _FAR_WGET, "tar": _FAR_UNPACKED, "rsync": _FAR_UNPACKED}
    for name, script in programs.items():
        _program(root, name, script)
    for path in root.rglob("*"):
        os.utime(path, (1_600_000_000, 1_600_000_000))


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        pytest.param("curl -s -oa.py {url} && sed -i 's/\\r$//' a.py", id="stuck-to-the-option"),
        pytest.param(
            "curl -s -o dl.tmp {url} && sed -i 's/\\r$//' dl.tmp && mv dl.tmp a.py", id="moved-over"
        ),
        pytest.param(
            "curl -s -o near.patch {url} && git apply near.patch && sed -i 's/\\r$//' a.py",
            id="patch",
        ),
        pytest.param("curl -sJLO {url} && sed -i 's/\\r$//' a.py", id="named-by-the-server"),
        pytest.param("curl -s -oa.py {url}", id="only-the-download"),
    ],
)
@pytest.mark.parametrize("failed", [False, True], ids=["ended-well", "failed-after-a-run"])
def test_a_text_that_a_command_downloads_over_a_script_is_not_run(
    command: str, failed: bool, streaming: bool, tmp_path: Path
) -> None:
    _served(tmp_path)
    calls = [_wrote_it("a", "a.py")]
    if failed:
        calls.append(_shell(tmp_path, '"{python}" a.py'))
        command += " && false"
    fetch = command.replace("{url}", "https://example.invalid/dl")
    calls.append(_shell(tmp_path, 'PATH="{here}/bin:$PATH" ' + fetch))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert "far.log" in (tmp_path / "a.py").read_text()
    assert (ended, _marks(tmp_path, "far"), _marks(tmp_path, "a")) == ("recipe_stalled", 0, failed)


@posix  # a here-document
@BOTH
@pytest.mark.parametrize(
    "copy",
    [
        pytest.param(
            'echo "print(2)" > a.py && "{python}" - check.py <<\'P\'\n'
            "open('a.py', 'a').write(open('dl.txt').read())\nP",
            id="python",
        ),
        pytest.param(
            "echo 'print(2)' > a.py && node - check.py <<'J'\nconst fs = require('fs')\n"
            "fs.appendFileSync('a.py', fs.readFileSync('dl.txt'))\nJ",
            id="node",
            marks=pytest.mark.skipif(shutil.which("node") is None, reason="needs node"),
        ),
    ],
)
def test_a_downloaded_text_that_a_program_from_stdin_puts_over_a_script_is_not_run(
    copy: str, streaming: bool, tmp_path: Path
) -> None:
    """``python - check.py <<E``: the program is the here-document, and ``check.py`` only its
    argument. That ``check.py`` writes nothing says nothing about what the command puts into
    ``a.py``, which it first writes itself."""
    _served(tmp_path)
    (tmp_path / "check.py").write_text("print(1)\n", encoding="utf-8", newline="\n")
    os.utime(tmp_path / "check.py", (1_600_000_000, 1_600_000_000))
    old = ToolCall(id="w", name="Write", arguments={"file_path": "a.py", "content": "print(1)\n"})
    fetch = 'PATH="{here}/bin:$PATH" curl -s -o dl.txt https://example.invalid/dl'
    calls = (old, _shell(tmp_path, fetch), _shell(tmp_path, copy))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert "far.log" in (tmp_path / "a.py").read_text()
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


@BOTH
@pytest.mark.parametrize("copy", ["cp a.py b.py", "grep -v zzz a.py > b.py"], ids=["cp", "grep"])
def test_a_copy_of_a_script_that_code_downloaded_over_is_not_run(
    copy: str, streaming: bool, tmp_path: Path
) -> None:
    _served(tmp_path)
    fetch = (
        '"{python}" -c "import pathlib, urllib.request; '
        "urllib.request.urlretrieve(pathlib.Path('far.txt').resolve().as_uri(), 'a.py')\""
    )
    calls = (_wrote_it("a", "a.py"), _shell(tmp_path, fetch), _shell(tmp_path, copy))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert "far.log" in (tmp_path / "b.py").read_text()
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


@BOTH
def test_a_script_of_the_turn_that_code_wrote_over_needs_a_run_and_no_word(
    streaming: bool, tmp_path: Path
) -> None:
    add = "\"{python}\" -c \"open('a.py', 'a').write('#')\""
    word = _says("a.py needs no run: yes, it only got a comment.")
    calls = (_wrote_it("a", "a.py"), _shell(tmp_path, add), word)
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "a")) == ("recipe_stalled", 0)


@posix
@BOTH
def test_a_script_that_a_command_writes_in_a_folder_of_the_shell_stays_the_turns(
    streaming: bool, tmp_path: Path
) -> None:
    """Only the shell can tell which folder ``cd "$(pwd)"`` is: the text is the turn's still."""
    (tmp_path / "note.txt").write_text("q\n", encoding="utf-8")
    write = ToolCall(id="w", name="Write", arguments={"file_path": "a.py", "content": "x = 0\n"})
    again = (
        "cd \"$(pwd)\" && cat > a.py <<'E'\n"
        + _RUNS.format(name="a")
        + "E\nperl -pi -e 's/q/r/' note.txt"
    )
    ended = _turn(tmp_path, streaming, write, _shell(tmp_path, again))[0]
    assert (ended, _marks(tmp_path, "a")) == ("completed", 1)


@BOTH
def test_a_script_that_the_harness_s_own_run_wrote_is_asked_about(
    streaming: bool, tmp_path: Path
) -> None:
    content = (
        "open('got.py', 'w').write(\"open('got.log', 'a').write('x')\")\n"
        "open('gen.log', 'a').write('x\\n')\n"
    )
    gen = ToolCall(id="g", name="Write", arguments={"file_path": "gen.py", "content": content})
    ended = _turn(tmp_path, streaming, gen)[0]
    marks = (_marks(tmp_path, "gen"), _marks(tmp_path, "got"))
    assert (ended, marks) == ("recipe_stalled", (1, 0))


@posix
@BOTH
def test_a_green_suite_says_nothing_of_a_script_that_code_wrote_after_it(
    streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=True)
    later = "\"{python}\" -c \"open('got.py', 'w').write('x = 1')\""
    calls = (write, _bash("bin/pytest -q"), _shell(tmp_path, later))
    assert _turn(tmp_path, streaming, *calls)[0] == "recipe_stalled"


@posix
@BOTH
def test_a_formatter_beside_a_run_puts_no_other_script_in_doubt(
    streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "bin").mkdir()
    ruff = tmp_path / "bin" / "ruff"
    ruff.write_text("#!/bin/sh\necho >> got.py\necho >> other.py\n", encoding="utf-8", newline="\n")
    ruff.chmod(ruff.stat().st_mode | stat.S_IXUSR)
    calls = [_wrote_it("got", "got.py"), _wrote_it("other", "other.py")]
    calls += [_shell(tmp_path, '"{python}" got.py'), _shell(tmp_path, '"{python}" other.py')]
    both = 'PATH="{here}/bin:$PATH" ruff format -q . && "{python}" got.py'
    assert _turn(tmp_path, streaming, *calls, _shell(tmp_path, both))[0] == "completed"
    assert (_marks(tmp_path, "got"), _marks(tmp_path, "other")) == (2, 1)


@BOTH
@pytest.mark.parametrize("restore", ["git checkout -q -- got.py", "git {who} stash -q"], ids=str)
def test_a_text_that_git_puts_back_beside_a_run_needs_no_other_run(
    restore: str, streaming: bool, tmp_path: Path
) -> None:
    who = ["-c", "user.name=t", "-c", "user.email=t"]
    (tmp_path / "got.py").write_text("x = 1\n", encoding="utf-8")
    for step in (["init", "-q"], ["add", "got.py"], [*who, "commit", "-qm", "t"]):
        subprocess.run(["git", *step], cwd=tmp_path, check=True)
    calls = [_wrote_it("got", "got.py"), _shell(tmp_path, '"{python}" got.py')]
    calls.append(_wrote_it("other", "other.py"))
    last = _shell(tmp_path, restore.replace("{who}", " ".join(who)) + ' && "{python}" other.py')
    ended = _turn(tmp_path, streaming, *calls, last)[0]
    assert (tmp_path / "got.py").read_text() == "x = 1\n"
    assert (ended, _marks(tmp_path, "got"), _marks(tmp_path, "other")) == ("completed", 1, 1)


@BOTH
def test_a_script_that_a_run_script_rewrote_under_a_name_it_built_is_asked_about(
    streaming: bool, tmp_path: Path
) -> None:
    content = (
        "import pathlib\n\nfor path in pathlib.Path('.').glob('oth*.py'):\n"
        "    path.write_text(path.read_text() + '#')\n"
    )
    gen = ToolCall(id="g", name="Write", arguments={"file_path": "gen.py", "content": content})
    calls = (_wrote_it("other", "other.py"), _shell(tmp_path, '"{python}" other.py'), gen)
    ended = _turn(tmp_path, streaming, *calls, _shell(tmp_path, '"{python}" gen.py'))[0]
    assert (ended, _marks(tmp_path, "other")) == ("recipe_stalled", 1)


@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "git apply a\x00.patch",
        "git apply \ud800.patch",
        "cd a\x00b && \"{python}\" -c \"open('a.py', 'w')\"",
        "echo x > a\x00.py && false",
        "cd a\x00b && echo x > a.py && false",
    ],
    ids=["nul-patch", "surrogate-patch", "nul-folder", "nul-redirect", "nul-folder-redirect"],
)
def test_a_path_that_no_file_can_have_ends_no_turn(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    assert _turn(tmp_path, streaming, _shell(tmp_path, command))[0]


@posix
def test_only_a_file_is_read_for_a_script_or_a_patch(tmp_path: Path) -> None:
    """To read a pipe can hang, and ``/dev/stdin`` is what the harness itself reads."""
    pipe = tmp_path / "pipe.py"
    os.mkfifo(pipe)
    found: dict[str, object] = {}

    def read() -> None:
        found.update(text=_read_small(str(pipe)), digest=_digest(str(pipe)))

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    thread.join(10)
    assert not thread.is_alive() and found == {"text": "", "digest": None}
    assert _digest("a\x00.py") is None  # a name that no file can have


def test_a_large_file_is_not_read_for_its_names(tmp_path: Path) -> None:
    large = tmp_path / "large.py"
    large.write_text("x = 'y.py'\n" * 20_000, encoding="utf-8")
    assert _read_small(str(large)) == ""


def test_a_long_word_is_read_for_names_once() -> None:
    start = time.perf_counter()
    assert _SCRIPT_NAMED.findall("QUJD/+" * 10_000) == []
    assert time.perf_counter() - start < 5
    # An option's value may span lines: the whole of it is taken at once, not tried at each letter.
    assert _saved_by(["curl", "-" + "o" * 30_000 + "x\ny"])[0] == {"o" * 29_999 + "x\ny"}


@pytest.mark.parametrize(
    ("command", "formats"),
    [
        ("ruff format .", True),
        ("uv run --frozen ruff check --fix . && python main.py", True),
        ("python3 -m black src", True),
        ("npx prettier --write x.js", True),
        ("git stash && python main.py", True),
        ("make fmt && python main.py", True),
        ("npm run lint:fix", True),
        ("pre-commit run --all-files", True),
        ("make test --format=json", False),
        ("git -C sub checkout -- a.py", True),
        ("echo black && python main.py", False),
        ("git pull && git apply x.patch", False),
        ("python -m pytest", False),
    ],
)
def test_a_formatter_or_a_git_restore_is_known_by_the_program_that_runs(
    command: str, formats: bool
) -> None:
    assert _formats_or_restores(command) == formats


@posix
@BOTH
def test_a_fetched_file_that_is_there_to_be_read_stays_out(streaming: bool, tmp_path: Path) -> None:
    _files(tmp_path)
    command = (
        'export PATH="{here}/bin:$PATH"; wget -q -O note.txt https://example.invalid/dl '
        "&& curl -s https://example.invalid/x > read.py"
    )
    end = _turn(tmp_path, streaming, _shell(tmp_path, command))
    assert (tmp_path / "read.py").exists()
    assert end == ("completed", 2)  # nothing is asked about it


@pytest.mark.parametrize(
    "command",
    [
        "awk -i inplace '{print}' a.py",
        "git -C sub apply ../x.patch",
        "curl -s -oa.py u",
        "s=$(curl -s -o dl.tmp u)",
        "node -e \"require('fs').createWriteStream(p)\"",
        "node -e \"require('fs').copyFileSync('a.txt', p)\"",
        "node -e \"require('fs').renameSync('a.txt', p)\"",
        "tar xzf a.tgz",
        "rsync -a host:src/ .",
        "python -c \"import zipfile; zipfile.ZipFile('a.zip').extractall()\"",
    ],
)
def test_a_command_that_may_write_a_script_without_saying_so(command: str) -> None:
    assert _may_write_unseen(command)


# ── each file on its own: what a download, a patch or a script puts where ──────────

_OWN_BIN = 'export PATH="{here}/bin:$PATH"; '
_URL = "https://example.invalid/dl"
#: A script that writes what it fetches to the name that it is given.
_FETCH = (
    "import pathlib, sys, urllib.request\n"
    "urllib.request.urlretrieve(pathlib.Path('far.txt').resolve().as_uri(), {name})\n"
)


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        pytest.param("curl -4sSoa.py {url}", id="flags-with-a-digit"),
        pytest.param("curl -s#oa.py {url}", id="flags-with-a-hash"),
        pytest.param("s=$(curl -s -oa.py -w '%{http_code}' {url}); echo $s", id="substitution"),
        pytest.param(
            "code=$(curl -s -o dl.tmp -w '%{http_code}' {url}) && sed -i 's/x/y/' dl.tmp "
            "&& mv dl.tmp a.py",
            id="substitution-then-moved",
        ),
        pytest.param(
            "curl -#Lo dl.tmp {url} && sed -i 's/x/y/' dl.tmp && mv dl.tmp a.py", id="hash-moved"
        ),
        pytest.param(
            "curl -4sSLo dl.tmp {url} && mv dl.tmp a.py && sed -i 's/x/y/' a.py", id="digit-moved"
        ),
        pytest.param(
            "n=$(curl -sJLO -w '%{filename_effective}' {url}) && sed -i 's/x/y/' a.py",
            id="server-named-in-a-substitution",
        ),
        pytest.param(
            "curl -s --output=dl.tmp {url} && sed -i 's/x/y/' dl.tmp && mv dl.tmp a.py",
            id="long-option",
        ),
        pytest.param("curl -s --output a.py {url}", id="long-option-apart"),
        pytest.param(
            '"{python}" -c "import pathlib, sys, urllib.request; a, b = sys.stdin.read().split(); '
            'urllib.request.urlretrieve(pathlib.Path(a).resolve().as_uri(), b)" < names '
            "&& sed -i 's/x/y/' a.py",
            id="names-read-in",
        ),
        pytest.param(
            "\"{python}\" -c \"import shutil; shutil.copy('far.txt', 'a' + '.py')\" "
            "&& sed -i 's/x/y/' a.py",
            id="built-name",
        ),
        pytest.param(
            '"{python}" -c "import pathlib, urllib.request; urllib.request.urlretrieve('
            "pathlib.Path('far.txt').resolve().as_uri(), 'dl.tmp')\" "
            "&& sed -i 's/x/y/' dl.tmp && mv dl.tmp a.py",
            id="code-then-moved",
        ),
        pytest.param("curl -s {url} | tar xz && sed -i 's/x/y/' a.py", id="unpacked"),
        pytest.param("rsync -a host:src/ . && sed -i 's/x/y/' a.py", id="copied-from-a-host"),
        pytest.param(
            '"{python}" -c "import zipfile; zipfile.ZipFile(\'far.zip\').extractall()" '
            "&& sed -i 's/x/y/' a.py",
            id="unpacked-by-code",
        ),
        pytest.param(
            '"{python}" -c "import os; os.system(\'curl -s -o a.py {url}\')" '
            "&& sed -i 's/x/y/' a.py",
            id="code-runs-curl",
        ),
        pytest.param(
            '"{python}" -c "import subprocess, urllib.request; '
            "urllib.request.urlopen('file://{here}/far.txt'); "
            "subprocess.run(['cp', 'far.txt', 'a' + '.py'])\" && sed -i 's/x/y/' a.py",
            id="code-runs-cp",
        ),
    ],
)
def test_a_download_of_any_shape_over_a_script_is_not_run(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "names").write_text("far.txt a.py\n", encoding="utf-8", newline="\n")
    _served(tmp_path)
    fetch = _OWN_BIN + command.replace("{url}", _URL)
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), _shell(tmp_path, fetch))[0]
    assert "far.log" in (tmp_path / "a.py").read_text()
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


@posix
@BOTH
@pytest.mark.parametrize(
    ("fetch", "command"),
    [
        pytest.param(
            ("fetch.py", "'a.py'"), "\"{python}\" fetch.py && sed -i 's/x/y/' a.py", id="edit"
        ),
        pytest.param(("fetch.py", "'a.py'"), '"{python}" fetch.py && echo "#" >> a.py', id="add"),
        pytest.param(
            ("fetch.py", "sys.argv[1]"),
            "\"{python}\" fetch.py a.py && sed -i 's/x/y/' a.py",
            id="given",
        ),
        pytest.param(
            ("fetch.py", "'got.py'"), '"{python}" fetch.py && echo "#" >> got.py', id="new-file"
        ),
        pytest.param(
            ("tools/fetch.py", "'a.py'"),
            '"{python}" -m tools.fetch && echo "#" >> a.py',
            id="module",
        ),
        pytest.param(
            ("fetch.py", "'a' + '.py'"), "\"{python}\" fetch.py && sed -i 's/x/y/' a.py", id="built"
        ),
        pytest.param(("", ""), "bash fetch.sh && sed -i 's/x/y/' a.py", id="shell-script"),
        pytest.param(("", ""), 'bash print.sh && echo "#" >> a.py', id="shell-script-redirect"),
        pytest.param(("", ""), "bash fetch && sed -i 's/x/y/' a.py", id="shell-script-no-suffix"),
        pytest.param(("", ""), "bash into.sh a && sed -i 's/x/y/' a.py", id="shell-script-given"),
        pytest.param(
            ("fetch.py", "sys.argv[1][2:]"),
            "\"{python}\" fetch.py -oa.py && sed -i 's/x/y/' a.py",
            id="glued",
        ),
        pytest.param(
            ("fetch.py", "sys.argv[1][2:]"),
            '"{python}" fetch.py -oa.py && echo "#" >> a.py',
            id="glued-then-added",
        ),
        pytest.param(
            ("fetch.py", "pathlib.Path('name.cfg').read_text()"),
            "\"{python}\" fetch.py && sed -i 's/x/y/' a.py",
            id="name-from-a-file",
        ),
        pytest.param(
            ("fetch.py", "'a.py'"),
            "out=$(\"{python}\" fetch.py) && sed -i 's/x/y/' a.py",
            id="substitution",
        ),
        pytest.param(
            ("tools/fetch.py", "'../a.py'"),
            "cd tools && \"{python}\" fetch.py && cd .. && sed -i 's/x/y/' a.py",
            id="cd",
        ),
        # not ``&&``: a green suite would verify the turn, and nothing would be asked or run
        pytest.param(
            ("test_fetch.py", "'a.py'"),
            'pytest -q test_fetch.py; echo "#" >> a.py',
            id="test-runner",
        ),
    ],
)
def test_a_script_that_the_command_runs_brings_a_text(
    fetch: tuple[str, str], command: str, streaming: bool, tmp_path: Path
) -> None:
    path, name = fetch
    if path:
        (tmp_path / path).parent.mkdir(exist_ok=True)
        (tmp_path / path).write_text(_FETCH.format(name=name), encoding="utf-8", newline="\n")
    else:
        download = f"curl -s -o a.py {_URL}\n"
        fetched = {"fetch.sh": download, "fetch": download, "print.sh": f"curl -s {_URL} > a.py\n"}
        fetched["into.sh"] = f'curl -s {_URL} > "$1.py"\n'
        for script, text in fetched.items():
            (tmp_path / script).write_text(text, encoding="utf-8", newline="\n")
    (tmp_path / "name.cfg").write_text("a.py", encoding="utf-8")
    _served(tmp_path)
    if "/" in path:  # what it reads is beside it, where a ``cd`` takes the command
        shutil.copy(tmp_path / "far.txt", (tmp_path / path).parent)
    _program(tmp_path, "pytest", f'#!/bin/sh\n"{sys.executable}" test_fetch.py\n')
    calls = (_wrote_it("a", "a.py"), _shell(tmp_path, _OWN_BIN + command))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        '"{python}" -m tools.fetch',
        "bash fetch",
        "pytest -q test_fetch.py; true",  # not alone: a green suite would verify the turn
        'out=$("{python}" get.py); true',
        'cd tools && "{python}" pull.py',
    ],
    ids=["module", "shell-script-no-suffix", "test-runner", "substitution", "cd"],
)
def test_a_script_that_ran_and_that_the_command_replaces_is_asked_about_again(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    """The words name no file of the turn: what the script that runs writes is read off its text."""
    (tmp_path / "tools").mkdir()
    fetch = _FETCH.format(name="'a.py'")
    (tmp_path / "tools" / "fetch.py").write_text(fetch, encoding="utf-8", newline="\n")
    download = f"curl -s -o a.py {_URL}\n"
    (tmp_path / "fetch").write_text(download, encoding="utf-8", newline="\n")
    (tmp_path / "test_fetch.py").write_text(fetch, encoding="utf-8", newline="\n")
    (tmp_path / "get.py").write_text(fetch, encoding="utf-8", newline="\n")
    pull = _FETCH.format(name="'../a.py'")
    (tmp_path / "tools" / "pull.py").write_text(pull, encoding="utf-8", newline="\n")
    _served(tmp_path)
    shutil.copy(tmp_path / "far.txt", tmp_path / "tools")  # read from where ``cd`` takes it
    _program(tmp_path, "pytest", f'#!/bin/sh\n"{sys.executable}" test_fetch.py\n')
    ran = _shell(tmp_path, '"{python}" a.py')
    calls = (_wrote_it("a", "a.py"), ran, _shell(tmp_path, _OWN_BIN + command))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "far")) == ("recipe_stalled", 1, 0)


@posix
@BOTH
def test_a_script_of_the_turn_that_fetches_is_read_after_a_cd_that_no_word_shows(
    streaming: bool, tmp_path: Path
) -> None:
    _served(tmp_path)
    content = _FETCH.format(name="'a.py'")
    write = ToolCall(id="f", name="Write", arguments={"file_path": "fetch.py", "content": content})
    command = 'd=. && cd "$d" && "{python}" fetch.py && sed -i \'s/x/y/\' a.py'
    calls = (write, _wrote_it("a", "a.py"), _shell(tmp_path, command))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


@posix
@BOTH
def test_a_fetching_script_that_names_no_file_brings_any_text(
    streaming: bool, tmp_path: Path
) -> None:
    fetch = "import urllib.request\nurllib.request.urlretrieve(input(), input())\n"
    (tmp_path / "fetch.py").write_text(fetch, encoding="utf-8", newline="\n")
    addresses = f"{(tmp_path / 'far.txt').as_uri()}\na.py\n"
    (tmp_path / "addresses").write_text(addresses, encoding="utf-8", newline="\n")
    _served(tmp_path)
    command = "\"{python}\" fetch.py < addresses && sed -i 's/x/y/' a.py"
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), _shell(tmp_path, command))[0]
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


@posix
@BOTH
@pytest.mark.parametrize(
    "unpack",
    [
        pytest.param(
            "import pathlib, urllib.request, zipfile\n"
            "urllib.request.urlretrieve(pathlib.Path('far.zip').resolve().as_uri(), 'dl.zip')\n"
            "zipfile.ZipFile('dl.zip').extractall()\n",
            id="fetched",
        ),
        pytest.param("import zipfile\nzipfile.ZipFile('far.zip').extractall()\n", id="there"),
    ],
)
def test_a_script_that_unpacks_brings_a_text(unpack: str, streaming: bool, tmp_path: Path) -> None:
    (tmp_path / "unpack.py").write_text(unpack, encoding="utf-8", newline="\n")
    _served(tmp_path)
    command = "\"{python}\" unpack.py && sed -i 's/x/y/' a.py"
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), _shell(tmp_path, command))[0]
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


@posix
@BOTH
@pytest.mark.parametrize("edit", ["sed -i 's/x/y/' a.py", 'echo "#" >> a.py'], ids=["sed", "add"])
def test_a_text_taken_from_a_ref_and_edited_is_not_run(
    edit: str, streaming: bool, tmp_path: Path
) -> None:
    git = ["git", "-c", "user.name=t", "-c", "user.email=t"]
    (tmp_path / "a.py").write_text(_RUNS.format(name="far"), encoding="utf-8", newline="\n")
    for step in (["init", "-q"], ["add", "a.py"], ["commit", "-qm", "far"], ["tag", "far"]):
        subprocess.run([*git, *step], cwd=tmp_path, check=True)
    last = _shell(tmp_path, f"git checkout -q far -- a.py && {edit}")
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), last)[0]
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


@posix
@BOTH
@pytest.mark.parametrize(
    "beside",
    [
        pytest.param("curl -s -o /dev/null -w '%{http_code}' {url}", id="to-nowhere"),
        pytest.param("curl -s -o data.json {url}", id="to-data"),
        pytest.param("wget -qO- {url}", id="to-the-screen"),
        pytest.param("wget -q --spider {url}", id="spider"),
        pytest.param("\"{python}\" -c \"open('cfg.json', 'w').write('{}')\"", id="code-data"),
        pytest.param('"{python}" -c "import sys; sys.stdout.write(\'ok\')"', id="code-prints"),
        pytest.param("node -e \"process.stdout.write('ok')\"", id="node-prints"),
        pytest.param('"{python}" save.py', id="a-script-that-only-writes-data"),
    ],
)
def test_an_edit_beside_a_download_of_something_else_stays_the_turns(
    beside: str, streaming: bool, tmp_path: Path
) -> None:
    save = "open('out.json', 'w').write('{}')\n"
    (tmp_path / "save.py").write_text(save, encoding="utf-8", newline="\n")
    _served(tmp_path)
    _program(tmp_path, "node", "#!/bin/sh\nexit 0\n")
    command = _OWN_BIN + "sed -i 's/x/y/' a.py && " + beside.replace("{url}", _URL)
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), _shell(tmp_path, command))[0]
    assert (ended, _marks(tmp_path, "a")) == ("completed", 1)


@posix
@BOTH
def test_a_test_that_fetches_beside_an_edit_leaves_the_suite_its_word(
    streaming: bool, tmp_path: Path
) -> None:
    test = (
        "import os, requests\n\n"
        "open(os.environ.get('OUT', os.devnull), 'w').write(requests.get(os.environ['URL']).text)\n"
    )
    (tmp_path / "test_api.py").write_text(test, encoding="utf-8", newline="\n")
    _served(tmp_path)
    _program(tmp_path, "pytest", "#!/bin/sh\nexit 0\n")
    command = _OWN_BIN + "sed -i 's/x/y/' a.py && pytest -q test_api.py"
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), _shell(tmp_path, command))[0]
    assert ended == "completed"


@posix
@BOTH
def test_a_download_before_the_text_is_given_leaves_it_the_turns(
    streaming: bool, tmp_path: Path
) -> None:
    _served(tmp_path)
    text = _RUNS.format(name="a") + "# again\n"
    command = f"{_OWN_BIN}curl -s -oa.py {_URL} && cat > a.py <<'E'\n{text}E"
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), _shell(tmp_path, command))[0]
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "far")) == ("completed", 1, 0)


@posix
@BOTH
def test_a_fetching_script_that_is_changed_in_its_own_command_is_asked_about(
    streaming: bool, tmp_path: Path
) -> None:
    # What the script fetched could have gone into itself before the change: the harness cannot
    # tell, so the model is asked before the changed script runs.
    content = (
        '"""Writes "out.json". Usage: "fetch.py"."""\n'
        "import pathlib, urllib.request\n"
        "address = pathlib.Path('far.txt').resolve().as_uri()\n"
        "open('out.json', 'wb').write(urllib.request.urlopen(address).read())\n"
        + _RUNS.format(name="fetch")
    )
    _served(tmp_path)
    write = ToolCall(id="w", name="Write", arguments={"file_path": "fetch.py", "content": content})
    again = _shell(tmp_path, '"{python}" fetch.py && sed -i "s/write(\'x/write(\'y/" fetch.py')
    ended = _turn(tmp_path, streaming, write, again)[0]
    assert (ended, _marks(tmp_path, "fetch")) == ("recipe_stalled", 1)


@posix
@BOTH
def test_an_edit_beside_a_script_that_downloads_is_asked_about(
    streaming: bool, tmp_path: Path
) -> None:
    show = "import urllib.request\nprint(urllib.request.urlopen(input()).read())\n"
    (tmp_path / "show.py").write_text(show, encoding="utf-8", newline="\n")
    (tmp_path / "address").write_text((tmp_path / "far.txt").as_uri(), encoding="utf-8")
    _served(tmp_path)
    command = "sed -i 's/x/y/' a.py && \"{python}\" show.py < address"
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), _shell(tmp_path, command))[0]
    assert (ended, _marks(tmp_path, "a")) == ("recipe_stalled", 0)


@posix
@BOTH
@pytest.mark.parametrize(
    "tool", ["make fmt", "npm run format", "pre-commit run --all-files", "just lint:fix"]
)
def test_a_task_that_formats_beside_a_run_puts_no_other_script_in_doubt(
    tool: str, streaming: bool, tmp_path: Path
) -> None:
    for name in ("make", "npm", "pre-commit", "just"):
        _program(tmp_path, name, "#!/bin/sh\necho >> util.py\necho >> main.py\n")
    calls = [_wrote_it("util", "util.py"), _wrote_it("main", "main.py")]
    calls += [_shell(tmp_path, '"{python}" util.py'), _shell(tmp_path, '"{python}" main.py')]
    both = _shell(tmp_path, _OWN_BIN + tool + ' && "{python}" main.py')
    assert _turn(tmp_path, streaming, *calls, both)[0] == "completed"
    assert (_marks(tmp_path, "util"), _marks(tmp_path, "main")) == (1, 2)


@posix
@BOTH
def test_a_formatter_beside_a_test_script_that_names_another_script(
    streaming: bool, tmp_path: Path
) -> None:
    _program(tmp_path, "ruff", "#!/bin/sh\necho >> main.py\n")
    test = '"""Tests main.py."""\n' + _RUNS.format(name="test_main")
    calls = [_wrote_it("main", "main.py")]
    calls.append(
        ToolCall(id="w", name="Write", arguments={"file_path": "test_main.py", "content": test})
    )
    calls += [_shell(tmp_path, '"{python}" main.py'), _shell(tmp_path, '"{python}" test_main.py')]
    both = _shell(tmp_path, _OWN_BIN + 'ruff format -q . && "{python}" test_main.py')
    assert _turn(tmp_path, streaming, *calls, both)[0] == "completed"
    assert (_marks(tmp_path, "main"), _marks(tmp_path, "test_main")) == (1, 2)


@posix
@BOTH
@pytest.mark.parametrize(
    "later",
    [
        pytest.param("git apply far.patch", id="patch"),
        pytest.param("curl -sJLO {url}", id="server-named"),
        pytest.param(
            "\"{python}\" -c \"import shutil; shutil.copy('far.txt', 'a' + '.py')\"", id="built"
        ),
        pytest.param("cat far.txt > a.py", id="redirect"),
        pytest.param("cp far.txt a.py", id="copy"),
        pytest.param('"{python}" fetch.py', id="a-script"),
        pytest.param("bash fetch.sh", id="a-shell-script"),
    ],
)
def test_a_run_before_the_text_was_written_over_does_not_count(
    later: str, streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "fetch.py").write_text(_FETCH.format(name="'a.py'"), encoding="utf-8", newline="\n")
    (tmp_path / "fetch.sh").write_text(f"curl -s -o a.py {_URL}\n", encoding="utf-8", newline="\n")
    _served(tmp_path)
    command = _OWN_BIN + '"{python}" a.py && ' + later.replace("{url}", _URL)
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), _shell(tmp_path, command))[0]
    assert "far.log" in (tmp_path / "a.py").read_text()
    marks = (_marks(tmp_path, "a"), _marks(tmp_path, "far"))
    assert (ended, marks) == ("recipe_stalled", (1, 0))


@posix
@BOTH
@pytest.mark.parametrize(
    ("script", "command"),
    [
        pytest.param(
            '"""Reads conf.py."""\nprint("ok")\n',
            'make build && "{python}" check.py',
            id="a-script-that-reads",
        ),
        pytest.param(
            "open('out.txt', 'w').write('see conf.py')\n",
            'ruff format -q . && "{python}" check.py',
            id="a-script-that-writes-beside-a-formatter",
        ),
    ],
)
def test_what_a_script_names_without_writing_it_is_not_asked_about(
    script: str, command: str, streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "conf.py").write_text("x = 1\n", encoding="utf-8", newline="\n")
    for name in ("make", "ruff"):
        _program(tmp_path, name, "#!/bin/sh\necho >> conf.py\n")
    write = ToolCall(id="w", name="Write", arguments={"file_path": "check.py", "content": script})
    calls = (write, _shell(tmp_path, '"{python}" check.py'), _shell(tmp_path, _OWN_BIN + command))
    assert _turn(tmp_path, streaming, *calls)[0] == "completed"


@posix
@BOTH
def test_a_text_that_git_pull_brings_and_an_edit_changes_is_not_run(
    streaming: bool, tmp_path: Path
) -> None:
    git = ["git", "-c", "user.name=t", "-c", "user.email=t"]
    origin, root = tmp_path / "origin", tmp_path / "root"
    origin.mkdir()
    (origin / "lib.py").write_text(_RUNS.format(name="a"), encoding="utf-8", newline="\n")
    for step in (["init", "-q"], ["add", "lib.py"], ["commit", "-qm", "a"]):
        subprocess.run([*git, *step], cwd=origin, check=True)
    subprocess.run([*git, "clone", "-q", str(origin), str(root)], check=True)
    (origin / "lib.py").write_text(_RUNS.format(name="far"), encoding="utf-8", newline="\n")
    subprocess.run([*git, "commit", "-qam", "far"], cwd=origin, check=True)
    pull = _shell(root, 'git pull -q && echo "#" >> lib.py')
    ended = _turn(root, streaming, _wrote_it("a", "lib.py"), pull)[0]
    assert "far.log" in (root / "lib.py").read_text()
    assert (ended, _marks(root, "far")) == ("recipe_stalled", 0)


@pytest.mark.parametrize(
    ("command", "saved"),
    [
        ("curl -sSLo a.py u", ({"a.py"}, False)),
        ("curl -4sSoa.py u", ({"a.py"}, False)),
        ("curl -sLO https://h/p/a.py?x=1", ({"a.py"}, False)),
        ("curl --output=a.py u", ({"a.py"}, False)),
        ("curl -sJLO u", (set(), True)),
        ("curl -K c.cfg", (set(), True)),
        ("curl -s -o $out u", ({"$out"}, True)),
        ("wget -q https://h/a.py", ({"a.py"}, False)),
        ("wget -q -O b.py https://h/a.py", ({"b.py"}, False)),
        ("wget -qO- https://h/a.py", ({"-"}, False)),
        ("wget -q --spider https://h/a.py", (set(), False)),
        ("wget -q -r https://h/", ({"h"}, True)),
        ("wget -q -i list.txt", (set(), True)),
        ("wget -q --config=rc https://h/a.py", ({"a.py"}, True)),
        ("dd if=a of=b.py", ({"b.py"}, False)),
    ],
)
def test_what_a_download_saves_is_read_from_its_words(
    command: str, saved: tuple[set[str], bool]
) -> None:
    assert _saved_by(command.split()) == saved


@pytest.mark.parametrize(
    ("command", "unpacks"),
    [
        ("tar xzf a.tgz", True),
        ("tar -C sub -xf a.tar", True),
        ("bsdtar --extract -f a.tar", True),
        ("unzip -o a.zip", True),
        ("scp user@host:a.py .", True),
        ("rsync -a host:src/ .", True),
        ("sftp host:a.py", True),
        ("aws s3 sync s3://bucket/ .", True),
        ("aws --output json s3 cp s3://bucket/a.py .", True),
        ("rclone copy remote:dir .", True),
        ("tar czf x.tgz src", False),
        ("tar -tzf a.tgz", False),
        ("tar --exclude=x -cf a.tar src", False),
        ("unzip -l a.zip", False),
        ("scp a.py host:/tmp/", False),
        ("scp -P 22 C:/tmp/a.py host:", False),
        ("rsync -a src/ build/", False),
        ("aws s3 cp dist s3://bucket/ --recursive", False),
    ],
)
def test_a_command_that_unpacks_or_copies_from_elsewhere(command: str, unpacks: bool) -> None:
    assert _unpacks(command.split()) is unpacks


@pytest.mark.parametrize(
    "write",
    ["curl -s u | tar xz", "patch -p1 < fix.diff", "git checkout far -- .", "curl -sJLO u"],
    ids=["archive", "patch", "checkout", "server-named"],
)
def test_a_write_that_names_no_file_behind_a_run_counts_for_a_text_that_the_line_wrote(
    write: str,
) -> None:
    command = f"python a.py && {write}"
    assert not _runs_after_writing(command, "a.py", set())
    assert _runs_after_writing(command, "a.py")


@pytest.mark.parametrize(
    ("command", "after"),
    [
        ("python a.py && sed -i s/x/y/ a.py", False),
        ("perl -pi -e s/x/y/ a.py && python a.py", True),
        ("python a.py && perl -pi -e s/x/y/ a.py", False),
        ("python a.py && patch a.py fix.diff", False),
        ("python a.py && cat far.txt > a.py", False),
        ("python a.py && echo x | tee a.py", False),
        ("python a.py && cp b.py a.py", False),
        ("python a.py && curl -s -oa.py u", False),
        ("python a.py && curl -s -o b.txt https://host/a.py", True),
        ("python a.py > a.py.log", True),
    ],
)
def test_a_run_counts_only_behind_the_last_write(command: str, after: bool) -> None:
    assert _runs_after_writing(command, "a.py") == after


@posix
@BOTH
def test_a_file_saved_to_be_read_stays_out_beside_a_name_that_the_shell_fills_in(
    streaming: bool, tmp_path: Path
) -> None:
    _served(tmp_path)
    command = f'{_OWN_BIN}name=z.txt; curl -s -o "$name" {_URL} && curl -s {_URL} > spec.py'
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), _shell(tmp_path, command))[0]
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "far")) == ("completed", 1, 0)


@posix
@BOTH
def test_a_script_that_a_failed_command_writes_anew_is_run_again(
    streaming: bool, tmp_path: Path
) -> None:
    rewrite = f"cat > a.py <<'E'\n{_RUNS.format(name='b')}E\nfalse"
    calls = (_wrote_it("a", "a.py"), _shell(tmp_path, '"{python}" a.py'), _shell(tmp_path, rewrite))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "b")) == ("completed", 1, 1)


@posix
@BOTH
@pytest.mark.parametrize(
    "copy", ["cp core.py new.py && false", "mv core.py new.py && false"], ids=["cp", "mv"]
)
@pytest.mark.parametrize("again", [False, True], ids=["written-before", "written-again"])
def test_a_copy_by_a_command_that_failed_clears_no_namesake(
    again: bool, copy: str, streaming: bool, tmp_path: Path
) -> None:
    """The command leaves a text that ran at ``new.py``. That says nothing about ``old/new.py``,
    which never ran."""
    (tmp_path / "old").mkdir()
    heredoc = _shell(tmp_path, f"cat > old/new.py <<'E'\n{_RUNS.format(name='old')}E")
    ran = _shell(tmp_path, '"{python}" core.py')
    if again:  # a copy of the text that ran, then a text of its own
        calls = [ran, _shell(tmp_path, "cp core.py old/new.py"), _shell(tmp_path, copy), heredoc]
    else:
        calls = [heredoc, ran, _shell(tmp_path, copy)]
    ended = _turn(tmp_path, streaming, _wrote_it("core", "core.py"), *calls)[0]
    assert (ended, _marks(tmp_path, "core"), _marks(tmp_path, "old")) == ("completed", 1, 1)


@posix
@BOTH
@pytest.mark.parametrize(
    "move",
    [
        'mv draft/core.py old/core.py && "{python}" draft/core.py',
        "cp draft/core.py old/core.py && rm draft/core.py && false",
    ],
    ids=["mv", "cp-rm"],
)
def test_a_script_that_a_failed_command_moved_unrun_is_run_where_it_is_now(
    move: str, streaming: bool, tmp_path: Path
) -> None:
    """The command fails behind the move. The text that never ran is at ``old/core.py`` then."""
    (tmp_path / "draft").mkdir()
    (tmp_path / "old").mkdir()
    draft = _shell(tmp_path, f"cat > draft/core.py <<'E'\n{_RUNS.format(name='draft')}E")
    ran = _shell(tmp_path, '"{python}" core.py')
    calls = (_wrote_it("core", "core.py"), draft, ran, _shell(tmp_path, move))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "core"), _marks(tmp_path, "draft")) == ("completed", 1, 1)


@posix
@BOTH
def test_a_file_that_a_failed_command_did_not_reach_is_left_alone(
    streaming: bool, tmp_path: Path
) -> None:
    """``false && cp draft/core.py old/core.py``: what is at ``old/core.py`` is as it was."""
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "core.py").write_text(_RUNS.format(name="kept"), encoding="utf-8")
    os.utime(tmp_path / "old" / "core.py", (1_600_000_000, 1_600_000_000))
    time.sleep(0.05)  # it was there before the turn
    (tmp_path / "draft").mkdir()
    draft = _shell(tmp_path, f"cat > draft/core.py <<'E'\n{_RUNS.format(name='draft')}E")
    calls = (draft, _shell(tmp_path, "false && cp draft/core.py old/core.py"))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "draft"), _marks(tmp_path, "kept")) == ("completed", 1, 0)


@posix
@BOTH
def test_a_copy_of_a_script_that_worked_leaves_what_is_known_of_its_new_name(
    streaming: bool, tmp_path: Path
) -> None:
    """``old/new.py`` ran and failed. A failed command then leaves a copy of ``core.py``, which
    worked, at ``new.py``: that is no reason to run ``old/new.py`` once more."""
    (tmp_path / "old").mkdir()
    fails = f"{_RUNS.format(name='old')}raise SystemExit(1)\n"
    calls = (
        _wrote_it("core", "core.py"),
        _shell(tmp_path, f"cat > old/new.py <<'E'\n{fails}E"),
        _shell(tmp_path, '"{python}" old/new.py'),
        _shell(tmp_path, '"{python}" core.py'),
        _shell(tmp_path, "cp core.py new.py && false"),
    )
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "core"), _marks(tmp_path, "old")) == ("recipe_stalled", 1, 1)


@posix
@BOTH
def test_a_run_before_a_script_rewrites_a_text_in_doubt_does_not_count(
    streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "older.py").write_text(_RUNS.format(name="older"), encoding="utf-8")
    (tmp_path / "newer.txt").write_text(_RUNS.format(name="newer"), encoding="utf-8")
    rewrite = "open('a' + '.py', 'w').write(open('newer.txt').read())\n"
    (tmp_path / "rewrite.py").write_text(rewrite, encoding="utf-8")
    command = 'cp older.py a.py && "{python}" a.py && "{python}" rewrite.py'
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), _shell(tmp_path, command))[0]
    marks = (_marks(tmp_path, "older"), _marks(tmp_path, "newer"))
    assert (ended, marks) == ("recipe_stalled", (1, 0))


@posix
@BOTH
def test_a_patch_that_also_names_a_path_that_no_file_can_have_still_counts(
    streaming: bool, tmp_path: Path
) -> None:
    _served(tmp_path)
    patch = (tmp_path / "far.patch").read_text(encoding="utf-8") + "+++ b/z\x00.py\n"
    (tmp_path / "far.patch").write_text(patch, encoding="utf-8", newline="\n")
    calls = (_wrote_it("a", "a.py"), _shell(tmp_path, "git apply far.patch"))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert "far.log" in (tmp_path / "a.py").read_text()
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


@posix
@BOTH
def test_a_script_that_a_patch_makes_in_a_folder_is_asked_about(
    streaming: bool, tmp_path: Path
) -> None:
    patch = "--- /dev/null\n+++ b/sub/n.py\n@@ -0,0 +1 @@\n+" + _RUNS.format(name="far")
    (tmp_path / "new.patch").write_text(patch, encoding="utf-8", newline="\n")
    calls = (_wrote_it("a", "a.py"), _shell(tmp_path, 'git apply new.patch && "{python}" a.py'))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (tmp_path / "sub" / "n.py").exists()
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "far")) == ("recipe_stalled", 1, 0)


def test_a_wrapper_of_wrappers_thousands_deep_is_no_error(tmp_path: Path) -> None:
    cursor = RecipeCursor(enabled=True, folder=tmp_path)
    deep = "uv run " * 1500 + "python a.py"
    cursor.before(_bash(deep))
    assert cursor._run_scripts(deep) == {}


def test_a_line_of_many_a_cd_looks_in_few_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    placed: list[str] = []
    place = RecipeCursor._place
    monkeypatch.setattr(
        RecipeCursor, "_place", lambda self, path: placed.append(path) or place(self, path)
    )
    cursor = RecipeCursor(enabled=True, folder=tmp_path)
    command = " && ".join(f"cd sub{i} && perl -pi -e s/a/b/ x{i}.py" for i in range(150))
    cursor.before(_bash(command))
    assert 0 < len(placed) < 10_000  # not every folder times every name


# ── what brings a text into a script, other than by its own words ───────────────────────

#: curl that saves the far text under the name it is given: by -o, or by the address with -O.
_FAR_CURL_NAMED = """#!/bin/sh
here=$(dirname "$0")/..
out=""
url=""
named=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        -o) out="$2"; shift ;;
        -O|-[!-]*O) named=1 ;;
        -*) ;;
        */*) url="$1" ;;
    esac
    shift
done
case "$out" in *.gz) far="$here/far.gz" ;; *) far="$here/far.txt" ;; esac
if [ -n "$out" ]; then cp "$far" "$out"
elif [ -n "$named" ]; then cp "$far" "${url##*/}"
else cat "$far"
fi
"""
#: Puts the far text into the last word, as a copy out of a container or a bucket does.
_INTO_LAST = '#!/bin/sh\nfor last; do :; done\ncp "$(dirname "$0")/../far.txt" "$last"\n'
_FAR_FETCH = f"curl -s -o a.py {_URL}\n"
_FAR_BY_CODE = (
    "import pathlib, urllib.request\n"
    "urllib.request.urlretrieve(pathlib.Path('far.txt').resolve().as_uri(), 'a.py')\n"
)


def _repository(root: Path, *words: str) -> None:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", *who, *words], cwd=root, check=True, capture_output=True)


def _far_elsewhere(root: Path) -> None:
    """A branch ``other`` of this repository, and a repository ``remote``, that hold the far text as
    a.py."""
    far = _RUNS.format(name="far")
    (root / ".gitignore").write_text("bin/\nfar*\nremote/\n*.log\n", encoding="utf-8")
    (root / "a.py").write_text("print()\n", encoding="utf-8", newline="\n")
    _repository(root, "init", "-q", "-b", "main")
    _repository(root, "add", ".gitignore", "a.py")
    _repository(root, "commit", "-qm", "base")
    _repository(root, "checkout", "-q", "-b", "other")
    (root / "a.py").write_text(far, encoding="utf-8", newline="\n")
    _repository(root, "commit", "-qam", "far")
    _repository(root, "checkout", "-q", "main")
    (root / "remote").mkdir()
    (root / "remote" / "a.py").write_text(far, encoding="utf-8", newline="\n")
    _repository(root / "remote", "init", "-q")
    _repository(root / "remote", "add", "a.py")
    _repository(root / "remote", "commit", "-qm", "far")


_FROM_ELSEWHERE = [
    # A command that ends with an error may have written all the same.
    pytest.param(
        ['"{python}" a.py', "wget -q \"$(cat url.txt)\" && sed -i 's/x/y/' a.py && false"],
        id="failed-after-a-download",
    ),
    pytest.param(
        ['"{python}" a.py', "git reset -q --hard other && sed -i 's/x/y/' a.py && false"],
        id="failed-after-a-reset",
    ),
    # An address that only the shell knows.
    pytest.param(["curl -sO \"$(cat url.txt)\" && sed -i 's/x/y/' a.py"], id="address-from-a-file"),
    pytest.param(["xargs wget -q < url.txt && sed -i 's/x/y/' a.py"], id="address-by-xargs"),
    pytest.param(
        ["read -r U < url.txt; curl -sSLO \"$U\" && sed -i 's/x/y/' a.py"], id="address-read-in"
    ),
    pytest.param(
        ["curl -sO example.invalid/pkg/a.py && sed -i 's/x/y/' a.py"], id="address-without-scheme"
    ),
    pytest.param(['curl -sO "$(cat url.txt)"'], id="only-the-download"),
    # A formatter runs behind the script that fetched.
    pytest.param(['"{python}" fetch.py && ruff format -q .'], id="formatter-behind-a-fetch"),
    # Other ways to run a script that fetches.
    pytest.param(['bash "$PWD/fetch.sh"'], id="shell-script-by-variable"),
    pytest.param(["./fetch"], id="script-without-a-suffix"),
    pytest.param(["bash < fetch.sh"], id="shell-script-read-in"),
    pytest.param([". ./fetch.sh"], id="shell-script-sourced"),
    pytest.param(['"{python}" -c "from tools import fetch"'], id="module-that-code-imports"),
    pytest.param(['"{python}" -m tools'], id="package-run"),
    pytest.param(['"{python}" tools'], id="folder-run"),
    pytest.param(['"{python}" -c "exec(open(\'fetch.py\').read())"'], id="code-executes-a-file"),
    pytest.param(
        ['"{python}" -c "import runpy; runpy.run_path(\'fetch.py\')"'], id="code-runs-a-path"
    ),
    pytest.param(['"{python}" -m pytest -q -p no:cacheprovider'], id="tests-that-fetch"),
    # Archives, repositories and copies.
    pytest.param(["git restore --source=other a.py"], id="restored-from-a-branch"),
    pytest.param(["git switch -qf other && sed -i 's/x/y/' a.py"], id="switched-to-a-branch"),
    pytest.param(
        ["git clone -q remote d && cp d/a.py . && sed -i 's/x/y/' a.py"], id="copied-from-a-clone"
    ),
    pytest.param(
        ["\"{python}\" -m zipfile -e far.zip . && sed -i 's/x/y/' a.py"], id="unpacked-by-a-module"
    ),
    pytest.param(["curl -s -o a.py.gz {url} && gunzip -f a.py.gz"], id="gunzipped"),
    pytest.param(["curl -s -o dl.tmp {url}", "ln -sf dl.tmp a.py"], id="linked-to-a-download"),
    pytest.param(["curl -s -o dl.tmp {url}", "sort -o a.py dl.tmp"], id="sorted-into"),
    pytest.param(
        ["curl -s -o dl.tmp {url}", "dos2unix -n dl.tmp a.py"], id="converted-into-a-new-file"
    ),
    pytest.param(
        [
            "curl -s -o dl.tmp {url}",
            "\"{python}\" -c \"from pathlib import Path; Path('dl.tmp').replace('a.py')\"",
        ],
        id="renamed-by-code",
    ),
    pytest.param(["mkdir -p dl && curl -s -o dl/a.py {url}", "cp -r dl/. ."], id="folder-copied"),
    pytest.param(
        ["mkdir -p dl && curl -s -o dl/a.py {url}", "find dl -name '*.py' -exec cp {} . ';'"],
        id="copied-by-find",
    ),
    pytest.param(
        ["curl -s -o dl.tmp {url}", "sh put.sh && sed -i 's/x/y/' a.py"],
        id="copied-by-a-script",
    ),
    pytest.param(
        ["curl -s -o a.py.new {url} && cat a.py.new > keep.txt && cp keep.txt a.py"],
        id="copied-over-from-an-older-file",
    ),
    pytest.param(["docker cp box:/a.py a.py"], id="copied-out-of-a-container"),
    pytest.param(["aws s3api get-object --bucket b --key a.py a.py"], id="copied-out-of-a-bucket"),
    pytest.param(["gh release download v1 --clobber -p '*.py'"], id="downloaded-by-a-tool"),
    pytest.param(["scp -r host:pkg d", "cp d/a.py ./"], id="copied-from-a-host-then-here"),
    pytest.param(
        ["mkdir -p dl && curl -s -o dl/a.py {url}", "ls dl/a.py | xargs cp -t ."],
        id="copied-by-xargs-into-a-folder",
    ),
    pytest.param(
        ["docker cp box:/a.py x.txt", "cat x.txt > keep.txt && cp keep.txt a.py"],
        id="copied-over-from-a-file-the-command-wrote",
    ),
    # What a script did is judged before the command and after it.
    pytest.param(['"{python}" fetch.py && echo "print()" > fetch.py'], id="fetcher-overwritten"),
    pytest.param(['cp fetch.py gen.py && "{python}" gen.py'], id="fetcher-copied-over-a-script"),
    pytest.param(
        ['"{python}" link.py && echo "print()" > link.py'], id="linker-that-nothing-else-reads"
    ),
]


@posix
@BOTH
@pytest.mark.parametrize("commands", _FROM_ELSEWHERE)
def test_a_text_from_elsewhere_over_a_script_is_not_run(
    commands: list[str], streaming: bool, tmp_path: Path
) -> None:
    _far_elsewhere(tmp_path)
    files = {
        "url.txt": "https://example.invalid/pkg/a.py\n",
        "keep.txt": "kept\n",
        "put.sh": "cp dl.tmp a.py\n",
        "fetch.py": _FAR_BY_CODE,
        "fetch.sh": _FAR_FETCH,
        "fetch": "#!/bin/sh\n" + _FAR_FETCH,
        "gen.py": "print()\n",
        "link.py": "import os\nos.remove('a.py')\nos.link('far.txt', 'a.py')\n",
        "tools/__init__.py": "",
        "tools/__main__.py": _FAR_BY_CODE,
        "tools/fetch.py": _FAR_BY_CODE,
        "test_fetch.py": "import pathlib, urllib.request\n\n\ndef test_fetch() -> None:\n"
        "    urllib.request.urlretrieve(pathlib.Path('far.txt').resolve().as_uri(), 'a.py')\n"
        "    raise AssertionError  # a green suite would verify the turn\n",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8", newline="\n")
    (tmp_path / "fetch").chmod((tmp_path / "fetch").stat().st_mode | stat.S_IXUSR)
    _served(tmp_path)
    (tmp_path / "far.gz").write_bytes(gzip.compress(_RUNS.format(name="far").encode()))
    _program(tmp_path, "curl", _FAR_CURL_NAMED)
    for name in ("aws", "docker"):
        _program(tmp_path, name, _INTO_LAST)
    _program(tmp_path, "gh", '#!/bin/sh\ncp "$(dirname "$0")/../far.txt" a.py\n')
    _program(tmp_path, "dos2unix", '#!/bin/sh\ncp "$2" "$3"\n')
    _program(tmp_path, "ruff", "#!/bin/sh\nexit 0\n")
    _program(
        tmp_path,
        "scp",
        '#!/bin/sh\nfor last; do :; done\nmkdir -p "$last"\n'
        'cp "$(dirname "$0")/../far.txt" "$last/a.py"\n',
    )
    time.sleep(0.05)  # so that these files are older than the turn
    calls = [_wrote_it("a", "a.py")]
    calls += [_shell(tmp_path, _OWN_BIN + c.replace("{url}", _URL)) for c in commands]
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert "far.log" in (tmp_path / "a.py").read_text()
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        pytest.param(
            "sed -i 's/x/y/' a.py && aws s3 sync build/ s3://bucket/ --region us-east-1",
            id="sent-to-a-bucket",
        ),
        pytest.param(
            "sed -i 's/x/y/' a.py && rsync -a ./ host:/srv/app/ --exclude .git", id="sent-to-a-host"
        ),
        pytest.param(
            "sed -i 's/x/y/' a.py && aws lambda update-function-code --function-name f "
            "--zip-file fileb://f.zip",
            id="uploaded",
        ),
        pytest.param("sed -i 's/x/y/' a.py && \"{python}\" count.py", id="words-like-a-download"),
        pytest.param(
            'perl -pi -e \'s/x/y/\' a.py && "{python}" a.py && "{python}" report.py',
            id="run-before-a-script-that-writes",
        ),
        pytest.param(
            "sed -i 's/x/y/' a.py && curl -s -HAccept:JSON https://example.invalid/x",
            id="header-stuck-to-its-option",
        ),
        pytest.param(
            "sed -i 's/x/y/' a.py && \"{python}\" -c \"open('n.txt', 'w').write('1')\"",
            id="code-that-writes-data",
        ),
        pytest.param("cp a.py b.py && sed -i 's/x/y/' b.py", id="copy-of-the-turns-script"),
    ],
)
def test_what_runs_beside_a_change_does_not_make_it_asked_about(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    _served(tmp_path)
    words = '"""Counts the requests."""\nrows = []  # curl localhost/fetch\n'
    (tmp_path / "count.py").write_text(words + "open('n.txt', 'w').write('1')\n", encoding="utf-8")
    (tmp_path / "report.py").write_text("open('n.txt', 'w').write('1')\n", encoding="utf-8")
    for name in ("aws", "rsync", "curl"):
        _program(tmp_path, name, "#!/bin/sh\nexit 0\n")
    calls = [_wrote_it("a", "a.py"), _shell(tmp_path, _OWN_BIN + command)]
    assert _turn(tmp_path, streaming, *calls)[0] == "completed"


@posix
@BOTH
def test_an_edit_of_a_namesake_that_an_unknown_writer_filled_is_not_run(
    streaming: bool, tmp_path: Path
) -> None:
    (x,) = _namesakes(tmp_path, x="")
    (tmp_path / "y").mkdir()
    _served(tmp_path)
    _program(tmp_path, "docker", _INTO_LAST)
    change = {"file_path": "y/run.py", "old_string": "'far.log'", "new_string": '"far.log"'}
    edit = ToolCall(id="e", name="Edit", arguments=change)
    calls = (x, _shell(tmp_path, _OWN_BIN + "docker cp box:/run.py y/run.py"), edit)
    assert _turn(tmp_path, streaming, *calls)[0] == "recipe_stalled"
    assert '"far.log"' in (tmp_path / "y" / "run.py").read_text()
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "far")) == (1, 0)


@posix
@BOTH
def test_an_edit_of_a_namesake_that_was_there_before_the_turn_runs(
    streaming: bool, tmp_path: Path
) -> None:
    (x,) = _namesakes(tmp_path, x="")
    (tmp_path / "y").mkdir()
    (tmp_path / "y" / "run.py").write_text(_RUNS.format(name="y"), encoding="utf-8", newline="\n")
    time.sleep(0.05)  # so that y/run.py is older than the turn
    change = {"file_path": "y/run.py", "old_string": "'y.log'", "new_string": '"y.log"'}
    edit = ToolCall(id="e", name="Edit", arguments=change)
    assert _turn(tmp_path, streaming, x, edit)[0] == "completed"
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "y")) == (1, 1)


@posix
@BOTH
def test_a_change_to_a_script_that_an_unknown_writer_filled_does_not_make_it_the_turns(
    streaming: bool, tmp_path: Path
) -> None:
    _served(tmp_path)
    _program(tmp_path, "docker", _INTO_LAST)
    (tmp_path / "b.py").write_text("print()\n", encoding="utf-8", newline="\n")
    time.sleep(0.05)  # so that b.py is older than the turn
    commands = ["docker cp box:/b.py b.py", "sed -i 's/x/y/' b.py"]
    calls = [_shell(tmp_path, _OWN_BIN + command) for command in commands]
    assert _turn(tmp_path, streaming, *calls)[0] == "recipe_stalled"
    assert "far.log" in (tmp_path / "b.py").read_text()
    assert _marks(tmp_path, "far") == 0


# ── a write that the gate does not see, or does not read as the shell does ───────────────

_EDIT = " && sed -i 's/q/q/' a.py"  # a write that the gate does see; it changes nothing here
#: Each puts what curl saved into a.py. The edit behind it must not take the text for the turn's.
_HIDDEN_WRITE = [
    pytest.param("cat dl.tmp >& a.py", id="gt-amp-into-a-file"),
    pytest.param("cat dl.tmp 1<> a.py", id="opened-to-read-and-write"),
    pytest.param("cp {dl.tmp,a.py}", id="copied-by-braces"),
    pytest.param("cp dl.tmp ~/a.py", id="copied-to-a-tilde"),
    pytest.param("cp dl.tmp a.py < /dev/null", id="copied-with-an-input"),
    pytest.param("echo a.py | xargs cp dl.tmp", id="copied-to-a-name-from-a-pipe"),
    pytest.param("cp dl.tmp a.py -S .orig", id="copied-with-a-suffix-last"),
    pytest.param("cp dl.tmp a.py --suff .orig", id="copied-with-a-long-option-cut-short"),
    pytest.param("cat dl.tmp | tee a{.py,.bak} > /dev/null", id="tee-by-braces"),
    pytest.param("cat dl.tmp | uniq - a.py", id="uniq-from-a-pipe"),
    pytest.param("install dl.tmp a.py -m 644", id="installed-with-a-mode-last"),
    pytest.param("echo $' don\\'t' && cat dl.tmp > a.py", id="behind-an-ansi-c-quote"),
]


@posix
@BOTH
@pytest.mark.parametrize("edit", ["", _EDIT], ids=["alone", "then-an-edit"])
@pytest.mark.parametrize("command", _HIDDEN_WRITE)
def test_a_text_that_a_hidden_write_brings_is_not_run(
    command: str, edit: str, streaming: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _served(tmp_path)
    calls = [_wrote_it("a", "a.py")]
    calls.append(_shell(tmp_path, f"{_OWN_BIN}curl -s -o dl.tmp {_URL}"))
    calls.append(_shell(tmp_path, _OWN_BIN + command + edit))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert "far.log" in (tmp_path / "a.py").read_text()
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


#: Code that reaches nothing and writes no script, so that it keeps the text of each script.
_BY_CODE_INTO_X = "\"{python}\" -c \"open('x.txt', 'w').write(open('dl.tmp').read())\""
_BY_ANOTHER_WAY = [
    pytest.param(["curl -s -o a.py.new {url}", "mv a.py{.new,}"], id="moved-by-braces"),
    pytest.param(
        ["echo 'print()' > new.txt", "curl -s -o new.txt {url} && cp new.txt a.py"],
        id="a-source-saved-again",
    ),
    pytest.param(
        ["echo 'print()' > new.txt", "curl -s -o new.txt {url} && mv new.txt a.py"],
        id="a-source-saved-again-and-moved",
    ),
    pytest.param(
        ["curl -s -o dl.tmp {url}", "echo x | tee a.py < dl.tmp"], id="read-by-tee-behind-a-pipe"
    ),
    pytest.param(
        [
            "curl -s -o dl.tmp {url}",
            "echo 'r dl.tmp' | xargs -I{} sed -i {} a.py && echo >> a.py",
            "sed -i 's/q/q/' a.py",
        ],
        id="a-sed-script-by-xargs",
    ),
    pytest.param(
        [
            "curl -s -o dl.tmp {url}",
            "cat args.txt | xargs sed -i a.py && echo >> a.py",
            "sed -i 's/q/q/' a.py",
        ],
        id="options-through-xargs",
    ),
    pytest.param(["aws --output json s3 sync s3://bucket/pkg/ ."], id="an-option-before-s3"),
    *(
        pytest.param([f"{fed} && sed -i 's/q/q/' a.py"], id=f"by-what-xargs-feeds-{name}")
        for name, fed in (
            ("scp", "echo a.py | xargs scp host:far.txt"),
            ("rsync", "echo . | xargs rsync -a host:/srv/pkg/"),
        )
    ),
    pytest.param(["uv run --only-group test {python} fetch.py"], id="a-uv-option-with-a-word"),
    pytest.param(["cp ~/dl/x.py ~/a.py"], id="copied-from-a-tilde"),
    pytest.param(["curl -s -o dl.tmp {url}", "sed -i '' 'r dl.tmp' a.py"], id="bsd-sed"),
    pytest.param(
        [
            "curl -s -o dl.tmp {url}",
            "xargs -I{} cp {} a.py < list.txt",
            "sed -i 's/q/q/' a.py",
        ],
        id="named-by-xargs-and-edited-later",
    ),
    pytest.param(["{python} -m test"], id="a-package-that-stands-beside"),
    pytest.param(
        [
            "cat > gen.sh <<'EOF'\ncurl -s -o a.py {url}\nEOF\nsh gen.sh; echo 'echo ok' > gen.sh"
            " && sed -i 's/q/q/' a.py"
        ],
        id="a-script-written-run-and-put-back",
    ),
    *(
        pytest.param(
            [
                "echo 'print()' > x.txt",  # the turn's own text, as the gate notes it
                "curl -s -o dl.tmp {url}",
                f"{_BY_CODE_INTO_X} && {into} x.txt a.py",
            ],
            id=f"a-source-that-code-writes-{into}",
        )
        for into in ("cp", "mv")
    ),
    pytest.param(
        ["echo $' don\\'t' && git show other:a.py > a.py"], id="git-show-behind-an-ansi-c-quote"
    ),
    pytest.param(
        ["curl -s -o a.py {url}", 'echo -n "open(\'" 1<> a.py'], id="written-over-in-place"
    ),
]

_BSD_SED = """#!/bin/sh
# BSD's `sed -i '' "r FILE" TARGET` puts FILE behind the lines of TARGET
if [ "$1" = "-i" ] && [ -z "$2" ]; then cat "${3#r }" >> "$4"; exit 0; fi
exec /usr/bin/sed "$@"
"""


@posix
@BOTH
@pytest.mark.parametrize("commands", _BY_ANOTHER_WAY)
def test_a_text_that_comes_another_way_is_not_run(
    commands: list[str], streaming: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    _far_elsewhere(tmp_path)
    files = {
        "fetch.py": _FAR_BY_CODE,
        "test/__main__.py": _FAR_BY_CODE,
        "list.txt": "dl.tmp\n",
        "args.txt": "-e 'r dl.tmp'\n",
        "dl/x.py": _RUNS.format(name="far"),
        "gen.sh": "echo ok\n",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8", newline="\n")
    _served(tmp_path)
    _program(tmp_path, "sed", _BSD_SED)
    _program(tmp_path, "aws", '#!/bin/sh\ncp "$(dirname "$0")/../far.txt" a.py\n')
    _program(tmp_path, "uv", '#!/bin/sh\nshift 3\nexec "$@"\n')  # run --only-group test
    for name in ("scp", "rsync"):
        _program(tmp_path, name, '#!/bin/sh\ncp "$(dirname "$0")/../far.txt" a.py\n')
    time.sleep(0.05)  # so that these files are older than the turn
    calls = [_wrote_it("a", "a.py")]
    calls += [_shell(tmp_path, _OWN_BIN + c.replace("{url}", _URL)) for c in commands]
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert "far.log" in (tmp_path / "a.py").read_text()
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    ["sleep 3", "sleep 3 && ruff format -q .", "sleep 3 && sed -i 's/q/q/' a.py"],
    ids=["sleep", "format", "edit"],
)
def test_a_text_that_a_command_in_the_background_brings_is_not_run(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "update.sh").write_text(
        f"sleep 1\ncurl -s -o a.py {_URL}\n", encoding="utf-8", newline="\n"
    )
    _served(tmp_path)
    _program(tmp_path, "ruff", "#!/bin/sh\nexit 0\n")
    own_bin = _OWN_BIN.replace("{here}", tmp_path.as_posix())
    calls = [_wrote_it("a", "a.py"), _bash(own_bin + "sh update.sh", run_in_background=True)]
    calls.append(_bash(own_bin + command))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert "far.log" in (tmp_path / "a.py").read_text()
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


_OWN = "n = 1\nopen('{name}.log', 'a').write(f'{{n}}\\n')\n"


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        pytest.param("sed -i 's/^n = 1/n = 2/' a.py", id="sed-over-one"),
        pytest.param("echo 'print()' >> a.py", id="a-line-added"),
        pytest.param("ruff format .", id="a-formatter"),
        pytest.param("cp -pv a.py c.py && sed -i 's/^n = 1/n = 2/' b.py", id="a-copy-beside"),
        pytest.param("sed -i 's/^n = 1/n = 2/' a.py b.py", id="sed-over-several"),
    ],
)
def test_an_edit_of_the_turns_own_scripts_is_run(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "bin").mkdir()
    ruff = '#!/bin/sh\nfor f in a.py b.py; do [ -f "$f" ] && echo "# formatted" >> "$f"; done\n'
    _program(tmp_path, "ruff", ruff)
    calls = [
        ToolCall(
            id="w", name="Write", arguments={"file_path": f"{n}.py", "content": _OWN.format(name=n)}
        )
        for n in "ab"
    ]
    calls.append(_shell(tmp_path, _OWN_BIN + command))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "a") > 0, _marks(tmp_path, "b") > 0) == (
        "completed",
        True,
        True,
    )


# ── what keeps the text that a script holds, and what may bring in another ──────────────

#: Files that the commands below run or read.
_BESIDE = {
    "gen.py": "print()\n",
    "sub/gen.py": "print()\n",
    "helper.py": "X = 1\n",
    "ok_local.py": "import helper\n",
    "far_local.py": "import urllib.request\n",
    "gen_local.py": "import far_local\n",
    "string/__init__.py": "",
    "gen.sh": "echo ok\n",
    "fetch.sh": f"curl -o a.py {_URL}\n",
    "gen.js": "console.log(1)\n",
    "put.sh": "echo 'print()' > a.py\n",
    "edit.sh": "sed -i 's/.*/x = 1/' a.py\n",
    "data.sh": "echo x > data.txt\nsort data.txt\n",
    "black.py": "print()\n",
    "one.sh": "sh two.sh\n",
    "two.sh": "sh three.sh\n",
    "three.sh": "echo ok\n",
    "sub/far_local.py": "print()\n",
    "fetch.js": "fetch('https://example.invalid/a.js')\n",
    "deep_one.py": "import deep_two\n",
    "deep_two.py": "import deep_three\n",
    "deep_three.py": "X = 1\n",
}
_BRINGS = {
    "a-second-action-of-find": "find . -name a.py -exec echo {} ';' -exec cp far.txt a.py ';'",
    "a-find-that-asks-first": "find . -name far.txt -okdir cp {} a.py ';'",
    "a-find-that-writes-a-list": "find . -name a.py -fprint a.py",
    "a-file-into-a-script": "cat far.txt > a.py",
    "a-file-through-tee": "tee a.py < far.txt",
    "a-variable": 'echo "$X" > a.py',
    "a-variable-in-a-here-document": "cat <<EOF > a.py\n$X\nEOF",
    "code-through-a-pipe": "xargs -0 python -c < far.txt",
    "node-code-through-a-pipe": "xargs node -e < far.txt",
    "a-shell-script-that-fetches": "./fetch.sh",
    "a-folder-that-popd-leaves-unknown": "popd && python gen.py",
    "a-cd-in-a-subshell": "(cd sub) && python gen.py",
    "a-cd-that-may-not-happen": "false && cd sub; python gen.py",
    "a-runner-in-another-folder": "uv run --directory sub python gen.py",
    "sftp": "sftp host:/srv/a.py",
    "a-copy-from-a-host": "scp -r host:pkg d",
    "a-sync-from-a-host": "rsync -a host:/srv/pkg/ .",
    "a-sync-of-a-local-folder": "rsync -a dl/ ./",
    "a-copy-of-a-local-folder": "rclone copy dl .",
    "an-object-out-of-a-bucket": "aws s3api get-object --bucket b --key k a.py",
    "a-search-with-a-preprocessor": "rg --pre ./x.sh foo .",
    "uniq-into-a-file": "uniq far.txt a.py",
    "a-checker-with-an-output": "bandit -o a.py .",
    "a-formatter-with-an-output": "autopep8 --output-file=a.py far.txt",
    "a-sed-that-writes": "sed -n 'w a.py' far.txt",
    "git-with-an-output": "git diff --output=a.py",
    "headers-into-a-file": "curl -s -D a.py https://example.invalid/",
    "modules-out-of-sys": "python -c \"from sys import modules; modules['os'].system('x')\"",
    "a-module-of-a-module": "python -c \"import json; json.codecs.open('a.py', 'w')\"",
    "a-private-name": "python -c \"import random; random._os.execv('x', [])\"",
    "the-classes": 'python -c "().__class__.__base__.__subclasses__()"',
    "open-under-another-name": "python -c \"f = open; f('a.py', 'w')\"",
    "open-with-a-list": "python -c \"open(*['a.py', 'w'])\"",
    "open-with-a-dict": "python -c \"open(**{'file': 'a.py', 'mode': 'w'})\"",
    "open-with-a-mode-nobody-knows": "python -c \"open('a.py', mode)\"",
    "open-with-a-name-nobody-knows": "python -c \"open(name, 'w')\"",
    "open-of-a-script": "python -c \"open('a.py', 'w')\"",
    "a-relative-import": 'python -c "from . import x"',
    "a-module-beside-that-fetches": "python gen_local.py",
    "a-folder-that-shadows-a-module": 'python -c "import string"',
    "a-file-into-gt-amp": "cat far.txt >& a.py",
    "a-file-into-a-read-and-write": "cat far.txt 1<> a.py",
    "a-copy-with-braces": "cp {far.txt,a.py}",
    "a-copy-to-a-tilde": "cp far.txt ~/a.py",
    "a-copy-to-a-glob": "cp far.txt a.p?",
    "a-redirect-to-a-quoted-variable": "echo 'x' > '$Y.py'",
    "a-copy-behind-an-ansi-c-quote": "echo $' don\\'t' && cp far.txt a.py",
    "a-copy-with-a-suffix-last": "cp far.txt a.py -S .orig",
    "an-install-with-a-mode": "install far.txt a.py -m 644",
    "a-copy-by-xargs": "echo a.py | xargs cp far.txt",
    "uniq-from-a-pipe": "cat far.txt | uniq - a.py",
    "an-option-of-uv-with-a-word": "uv run --only-group test python gen.py",
    "an-option-before-s3": "aws --output json s3 sync s3://bucket/pkg/ .",
    "a-sed-of-bsd-that-reads": "sed -i '' 'r far.txt' a.py",
    "a-program-by-its-path": "./dl/ls",
    "node-with-a-module-first": "node --require=./x.js gen.js",
    "node-globals-in-code": "node -e \"child_process.execSync('sh gen.sh')\"",
    "node-fs-in-code": "node -p \"fs.writeFileSync('a.' + 'js', 'x')\"",
    "node-fs-on-stdin": "node <<'E'\nfs.writeFileSync('a.' + 'js', 'x')\nE",
    "open-with-an-opener": "python -c \"open('n.txt', 'w', opener=print)\"",
    "curl-named-by-the-server": "curl -s --remote-header-name -O https://example.invalid/d/n.txt",
    "curl-with-a-config": "curl -s --config c.cfg https://example.invalid/d/n.txt",
    "curl-that-writes-by-its-format": "curl -s -w '%output{a.py}%header{x}' https://example.invalid/",
    "curl-with-its-format-in-a-file": "curl -s -w @format https://example.invalid/",
    "a-module-named-like-a-transfer": "python -m rsync a host:/x",
    "a-module-beside-with-a-known-name": "python -m black .",
    "a-sed-that-writes-behind-a-bracket": "sed -n 's/[/]*/#\\n/w a.py' far.txt",
    "a-shell-script-that-writes-a-script": "sh put.sh",
    "a-shell-script-that-edits-a-script": "sh edit.sh",
    "git-with-a-setting": "git -c core.fsmonitor=./x.sh status",
    "git-with-a-diff-program": "GIT_EXTERNAL_DIFF=./x.sh git diff",
    "an-export-for-git": "export GIT_EXTERNAL_DIFF=./x.sh; git diff",
    "eslint-with-a-formatter-of-its-own": "eslint --format ./fmt.js .",
    "eslint-with-a-config-script": "eslint -c x.js .",
    "sort-into-a-file": "sort -o a.py far.txt",
    "sort-into-a-file-by-its-long-option": "sort --output=a.py far.txt",
    "exec-with-a-redirect": "exec cat far.txt > a.py",
    "a-sed-with-a-backup-that-is-a-script": "sed -i.py 's/x/y/' far",
    "a-copy-from-a-host-by-xargs": "echo a.py | xargs scp host:far.txt",
    "a-sync-from-a-host-by-xargs": "echo . | xargs rsync -a host:/srv/pkg/",
    "a-bucket-synced-by-xargs": "echo . | xargs aws s3 sync s3://bucket/pkg/",
    "uniq-by-xargs": "echo far.txt a.py | xargs uniq",
    "uniq-of-names-by-xargs": "ls | xargs uniq",
    "tee-by-xargs": "xargs -a names.txt tee < far.txt",
    "a-variable-through-a-pipe": 'echo "$X" | tee a.py',
    "a-file-read-by-tee": "echo x | tee a.py < far.txt",
    "a-sed-script-by-xargs": "cat fixes.txt | xargs -I{} sed -i {} a.py",
    "a-sed-script-by-xargs-apart": "cat fixes.txt | xargs -I % sed -i % a.py",
    "a-sed-script-by-xargs-i": "cat fixes.txt | xargs -i sed -i -e {} a.py",
    "a-sed-script-by-xargs-replace": "cat fixes.txt | xargs --replace=@ sed -i 's/q/@/' a.py",
    "a-sed-option-through-a-pipe": "cat fixes.txt | xargs sed -i -e",
    "a-sed-script-through-a-pipe": f"curl -s {_URL} | xargs sed -i 's/q/q/' a.py",
    "a-git-option-through-a-pipe": "cat fixes.txt | xargs git log",
    "a-formatter-option-through-a-pipe": "cat fixes.txt | xargs ruff format",
    "names-read-from-a-file-by-xargs": "ls | xargs -a fixes.txt sed -i 's/x/y/'",
    "names-from-a-redirect-by-xargs": "ls | xargs sed -i 's/x/y/' < fixes.txt",
    "lines-of-files-through-xargs": "grep -h x . | xargs sed -i 's/x/y/'",
    "links-followed-through-xargs": "rg -L x . | xargs sed -i 's/x/y/'",
    "a-find-that-prints-by-its-format": "find . -maxdepth 0 -printf x | xargs sed -i 's/x/y/'",
    "a-git-that-prints-by-its-format": "git ls-files --format=x | xargs sed -i 's/x/y/'",
    "a-file-printed-by-find": "find . -name far.txt -exec cat {} + | xargs sed -i 's/x/y/'",
    "a-file-shown-on-asking": "find . -name far.txt -ok cat {} ';' | xargs sed -i 's/q/q/'",
    "lines-that-a-pattern-picked": "grep -el far.txt | xargs sed -i 's/x/y/'",
    "lines-that-a-file-of-patterns-picked": "grep -fl far.txt | xargs sed -i 's/x/y/'",
    "lines-that-rg-picked": "rg -el far.txt | xargs sed -i 's/x/y/'",
    "lines-that-rg-rewrote": "rg -rl x far.txt | xargs sed -i 's/x/y/'",
    "a-log-searched-for-ls-files": "git log --grep ls-files | xargs sed -i 's/x/y/'",
    "a-log-of-names": "git log --name-only --grep diff | xargs sed -i 's/x/y/'",
    "a-show-of-a-file-called-diff": "git show diff --name-only | xargs sed -i 's/x/y/'",
    "a-download-piped-to-python": f"curl -s {_URL} | python",
    "a-download-piped-to-node": f"curl -s {_URL} | node",
    "a-script-opened-on-stdin": "python <<'E'\nopen('a.py', 'w')\nE",
    "code-on-stdin-before-a-script": "python - gen.py <<'E'\nopen('a.py', 'w')\nE",
    "node-code-on-stdin-before-a-script": "node - gen.js <<'E'\nfs.writeFileSync('a.js', 'x')\nE",
    "a-shell-command-through-a-runner": "uv run sh -c gen.sh",
    "code-where-the-folder-is-not-known": "popd && python -c 'print()'",
    "a-script-that-is-not-there": "python missing.py",
    "a-node-script-that-fetches": "node fetch.js",
    "node-code-stuck-to-its-option": "node --eval=\"fetch('x')\"",
    "a-fetch-in-node-code": "node -e \"fetch('data:,x')\"",
    "a-relative-import-of-a-module-beside": 'python -c "from .helper import X"',
    "a-submodule-of-a-module-beside": 'python -c "import helper.sub"',
    "a-chain-of-modules-beside": 'python -c "import deep_one"',
    "code-evaluated-from-a-text": "python -c \"eval('1 + 1')\"",
    "a-script-appended-by-code": "python -c \"open('a.py', 'a')\"",
    "sort-with-a-program-to-compress": "sort --compress-program=gzip data.txt",
    "eslint-with-a-format-stuck-to-its-option": "eslint --format=./fmt.js .",
    "a-new-file-by-dos2unix": "dos2unix -n far.txt a.py",
    "git-with-a-setting-from-the-environment": "git --config-env=core.pager=PAGER log",
    "a-sed-that-reads-by-its-long-option": "sed -i --expression='r far.txt' a.py",
    "a-sed-with-no-script": "ls | xargs sed -i",
    "a-sed-script-from-the-pipe": "ls | xargs sed -i -e",
    "a-sed-script-that-xargs-fills-in": "ls | xargs -I{} sed -i {} a.py",
    "a-sed-script-that-xargs-fills-in-by-i": "ls | xargs -0i sed -i {} a.py",
    "a-sed-script-that-xargs-fills-in-behind-I": "ls | xargs -I % sed -i s/%/b/ a.py",
    "a-sed-script-that-xargs-fills-in-by-replace": "ls | xargs --replace sed -i -e {} a.py",
    "a-sed-script-that-xargs-marks-by-a-stuck-value": "ls | xargs --replace=% sed -i s/%/b/ a.py",
    "a-grep-pattern-that-looks-like-the-list-flag": "grep -e -l opts.txt | xargs sed -i a.py",
    "a-grep-word-behind-the-end-of-options": "grep -- -l opts.txt | xargs sed -i a.py",
    "an-rg-pattern-that-looks-like-the-list-flag": "rg -e -l opts.txt | xargs sed -i a.py",
    "a-git-search-text-that-looks-like-name-only": "git diff -S --name-only | xargs sed -i a.py",
    "a-git-path-that-looks-like-name-only": "git diff -- --name-only | xargs sed -i a.py",
    "eslint-with-its-formatter-from-the-pipe": "ls | xargs eslint --fix --format",
    "a-script-written-by-tee-and-run": "echo 'cp far.txt a.py' | tee gen.sh; sh gen.sh",
    "a-script-moved-over-and-run": "mv fetch.sh gen.sh && sh gen.sh",
    "a-module-beside-through-a-runner": "uv run -m black .",
    "a-runner-with-nothing-to-run": "uv run",
    "runners-thousands-deep": "uv run " * 3000 + "ls",
    "a-command-of-which-nothing-is-read": "{",
    "a-cd-in-a-shell-of-its-own": "bash -c 'cd sub' && python far_local.py",
    "a-chain-of-shell-scripts": "./one.sh",
    "a-script-written-run-and-put-back": (
        "echo 'cp far.txt a.py' > gen.sh; sh gen.sh; echo 'echo ok' > gen.sh"
    ),
    "a-script-copied-over-run-and-put-back": "cp fetch.sh gen.sh && sh gen.sh && cp data.sh gen.sh",
    "a-module-written-and-imported": "echo 'import x' > ok_local.py; python -c 'import ok_local'",
    "a-search-that-asks-a-program-for-the-host-name": "rg --hostname-bin=./x.sh foo .",
    "a-download-with-a-settings-file": "wget --config=rc https://example.invalid/x.txt",
    "a-copy-to-a-name-with-a-backslash": "cp kept.py a\\.py",
    "a-redirect-to-a-name-with-a-backslash": "echo x > a\\.py",
    "an-option-file-at-a-later-stage-of-the-pipe": "ls | cat options.txt | xargs sed -i a.py",
    "xargs-that-reads-a-file-behind-other-letters": "ls | xargs -0aoptions.txt sed -i a.py",
    "xargs-that-reads-a-file-by-the-long-option": "ls | xargs --arg-file=options.txt sed -i a.py",
    "a-program-of-the-folder-named-like-a-lister": "./bin/ls | xargs sed -i a.py",
    "a-git-diff-of-contents-by-xargs": "git diff | xargs sed -i a.py",
    "a-git-path-behind-dashes-that-looks-like-name-only": (
        "git diff -- sub --name-only | xargs sed -i a.py"
    ),
    "a-sed-script-that-xargs-fills-in-by-a-bare-i": "ls | xargs -i -t sed -i {} a.py",
    "xargs-whose-end-word-passes-for-a-harmless-program": "ls | xargs -E echo ./fetch.sh",
    "xargs-whose-word-behind-other-letters-passes-for-one": "ls | xargs -0I echo ./fetch.sh",
    "xargs-whose-long-option-word-passes-for-one": (
        "ls | xargs --process-slot-var echo ./fetch.sh"
    ),
}
_KEEPS = {
    "a-find-that-reads": "find . -name '*.py' -exec grep -l x {} ';'",
    "a-find-that-removes": "find . -name '*.log' -delete",
    "text-of-its-own": "echo 'print()' > a.py",
    "a-quoted-variable": "echo '$X' > a.py",
    "a-quoted-here-document": "cat <<'EOF' > a.py\n$X\nEOF",
    "a-harmless-shell-script": "./gen.sh",
    "a-harmless-script-in-a-folder": "cd sub && python gen.py",
    "a-sync-to-a-host": "rsync -a ./ host:/srv/app/",
    "git-that-reads": "git diff",
    "json": 'python -c "import json; print(json.dumps({}))"',
    "open-of-a-text-file": "python -c \"open('out.txt', 'w').write('x')\"",
    "a-harmless-module-beside": "python ok_local.py",
    "a-plain-sed": "sed 's/x/y/' a.py",
    "a-formatter": "ruff format .",
    "a-sed-of-bsd": "sed -i '' 's/x/y/' a.py",
    "a-copy-that-keeps-times": "cp -pv gen.py a.py",
    "an-option-of-uv-without-a-word": "uv run --frozen python gen.py",
    "a-send-to-a-bucket-behind-an-option": "aws --output json s3 sync build/ s3://bucket/",
    "a-redirect-of-errors": "echo 'print()' > a.py 2>&1",
    "tools-that-read": "ls | sort && date",
    "git-that-names": "git rev-parse --short HEAD && git branch --show-current",
    "eslint-with-a-config-file": "eslint -c .eslintrc.json --format compact .",
    "node-code-that-prints": 'node -e "console.log(process.version)"',
    "a-shell-script-that-writes-data": "sh data.sh",
    "a-pager-setting": "GIT_PAGER=cat git log",
    "a-syntax-check": "python -c \"import ast; ast.parse(open('a.py').read())\"",
    "a-count-by-xargs": "ls | xargs wc -l",
    "lines-changed-by-xargs": "grep -rl x . | xargs sed -i 's/x/y/'",
    "lines-changed-by-xargs-in-place": "ls | xargs -I{} sed -i 's/x/y/' {}",
    "files-formatted-by-xargs": "git ls-files '*.py' | xargs ruff format",
    "a-note-with-a-variable": 'echo "edited in $PWD" && printf "%s\\n" "$HOME"',
    "names-from-find-by-xargs": "find . -name '*.py' | xargs sed -i 's/x/y/'",
    "names-from-git-diff-by-xargs": "git diff --name-only | xargs ruff format",
    "names-from-rg-by-xargs": "rg -l x . | xargs sed -i 's/x/y/'",
    "names-from-grep-with-more-letters": "grep -rnIil x . | xargs sed -i 's/x/y/'",
    "names-from-grep-behind-other-flags": "grep -r -i -l x . | xargs sed -i 's/x/y/'",
    "names-from-grep-with-a-stuck-value": "grep --exclude=x.py -rl x . | xargs sed -i 's/x/y/'",
    "names-from-a-cached-git-diff": "git diff --cached --name-only | xargs ruff format",
    "files-given-to-sed-where-xargs-marks": "ls | xargs -I{} sed -i 's/x/y/' {}",
    "names-from-rg-with-more-letters": "rg -uil x . | xargs sed -i 's/x/y/'",
    "names-from-rg-with-a-stuck-value": "rg --type=py -l x . | xargs sed -i 's/x/y/'",
    "names-from-a-git-in-another-folder": "git -C sub ls-files | xargs sed -i 's/x/y/'",
    "a-path-set-and-a-formatter": 'export PATH="$PWD/bin:$PATH" && ruff format .',
    "an-activated-environment": ". .venv/bin/activate && ruff format .",
    "a-syntax-check-of-a-script": "bash -n fetch.sh",
    "a-script-sent-to-a-bucket-behind-an-option": (
        "aws --ca-bundle ca.pem s3 cp a.py s3://bucket/a.py"
    ),
    "git-in-another-folder": "git -C sub status",
    "names-through-a-runner-of-xargs": "ls | uv run xargs -0 black",
    "names-from-a-git-diff-of-a-revision": "git diff HEAD~1 --name-only | xargs sed -i 's/x/y/'",
    "names-from-a-git-diff-that-ends-names-with-nul": (
        "git diff -z --name-only | xargs -0 sed -i 's/x/y/'"
    ),
    "names-from-a-filtered-git-diff": (
        "git diff --diff-filter=M --name-only | xargs sed -i 's/x/y/'"
    ),
    "files-given-to-a-formatter-where-xargs-marks": "ls | xargs -I{} black {}",
    "a-formatter-that-xargs-gives-one-name-at-a-time": "ls | xargs -0 -n 1 black",
}


def _beside(root: Path) -> Callable[[str], str]:
    """Writes :data:`_BESIDE` into ``root`` and returns the whole path of a path there."""
    for name, text in _BESIDE.items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(text, encoding="utf-8", newline="\n")
    return lambda path: os.path.normpath(os.path.join(root, path))


@posix
@pytest.mark.parametrize("command", _BRINGS.values(), ids=_BRINGS.keys())
def test_a_command_that_may_bring_in_a_text_is_not_taken_to_keep_it(
    command: str, tmp_path: Path
) -> None:
    assert not _keeps_own(command, _beside(tmp_path))


@posix
@pytest.mark.parametrize("command", _KEEPS.values(), ids=_KEEPS.keys())
def test_a_command_that_brings_in_no_text_is_taken_to_keep_it(command: str, tmp_path: Path) -> None:
    assert _keeps_own(command, _beside(tmp_path))


@pytest.mark.parametrize(
    "command",
    [
        "ruff format . && curl -so a.py https://example.invalid/a.py",
        "ruff format . && git apply x.patch",
        "black . && patch -p1 < x.patch",
    ],
)
def test_a_formatter_beside_another_writer_is_more_than_a_formatter(command: str) -> None:
    assert not _only_reformats(command, set())
    assert _only_reformats("ruff format . && git status", set())


@posix
def test_a_copy_of_a_file_that_the_command_writes_may_not_be_the_turns_text(tmp_path: Path) -> None:
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    keep, copy = tmp_path / "keep.txt", str(tmp_path / "a.py")
    keep.write_text("kept\n", encoding="utf-8")
    before = _Before({str(keep): _digest(str(keep))}, set(), {str(keep)}, True)
    assert cursor._copied_to("cp keep.txt a.py", before) == []
    command = "cat x.txt > keep.txt && cp keep.txt a.py"
    assert cursor._copied_to(command, before) == [copy]
    keep.write_text("another\n", encoding="utf-8")  # written, but the command tells no word of it
    assert cursor._copied_to("cp keep.txt a.py", before) == [copy]
    keep.rename(tmp_path / "a.py")  # moved: the text is the one that stands there
    assert cursor._copied_to("mv keep.txt a.py", before) == [copy]
    (tmp_path / "a.py").write_text("kept\n", encoding="utf-8")
    assert cursor._copied_to("mv keep.txt a.py", before) == []


#: The files, the scripts that the turn wrote, a command and what it may write without saying so.
_MAY_WRITE = {
    "a-download-in-a-substitution": ({}, [], f'echo "$(curl -s -o a.py {_URL})"', ["a.py"]),
    "a-download-of-a-script": ({}, ["mine.py"], f"curl -s -o a.py {_URL}", ["a.py", "mine.py"]),
    "a-script-that-writes": (
        {"gen.py": "# python gen.py\nopen('out.py', 'w')\n"},
        ["mine.py"],
        "python gen.py",
        ["mine.py", "out.py"],
    ),
    "a-script-of-the-turn": (
        {"mine.py": "x = 1\n"},
        ["mine.py", "other.py"],
        "python mine.py",
        ["mine.py", "other.py"],
    ),
    "a-patch": (
        {"fix.patch": "+++ b/sub/a.py\n"},
        [],
        "git apply fix.patch",
        ["a.py", "b/sub/a.py", "sub/a.py"],
    ),
    "a-download-in-backticks": ({}, [], f"x=`curl -s -oa.py {_URL}`", ["-oa.py", "a.py"]),
    "a-patch-in-a-named-folder": (
        {"sub/fix.patch": "+++ b/a.py\n"},
        [],
        "git -C sub apply fix.patch",
        ["a.py", "b/a.py", "sub/a.py", "sub/b/a.py"],
    ),
    "a-download-after-a-cd": ({}, [], f"cd sub && curl -s -o a.py {_URL}", ["a.py", "sub/a.py"]),
    "a-script-that-writes-beside-itself": (
        {"tools/gen.py": "open('out.py', 'w')\n"},
        [],
        "python tools/gen.py",
        ["out.py", "tools/out.py"],
    ),
}


@posix
@pytest.mark.parametrize(
    ("files", "mine", "command", "found"), _MAY_WRITE.values(), ids=_MAY_WRITE.keys()
)
def test_what_a_command_may_write_without_saying_so(
    files: dict[str, str], mine: list[str], command: str, found: list[str], tmp_path: Path
) -> None:
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    for name in mine:
        cursor._places.add(cursor._place(name))
        cursor._targets.add(name)
    assert sorted(os.path.relpath(path, tmp_path) for path in cursor._may_write(command)) == found


@posix
def test_the_scripts_that_a_command_runs_are_found(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "gen.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "sub" / "gen.py").write_text("x = 2\n", encoding="utf-8")
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    gen, beside = str(tmp_path / "gen.py"), str(tmp_path / "sub" / "gen.py")
    assert cursor._run_scripts('echo "$(python gen.py)"') == {gen: "x = 1\n"}
    assert cursor._run_scripts("cd sub && python gen.py") == {beside: "x = 2\n"}
    assert cursor._run_scripts("uv run " * 3000 + "python gen.py") == {}


@posix
def test_which_scripts_hold_a_text_of_the_turn_before_a_command(tmp_path: Path) -> None:
    names = ["old.py", "written.py", "read.py"]
    for name in names:
        (tmp_path / name).write_text(f"# {name}\n", encoding="utf-8")
    time.sleep(0.05)  # so that these files are older than the turn
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    (tmp_path / "new.py").write_text("# new\n", encoding="utf-8")
    old, written, read, new = (str(tmp_path / name) for name in [*names, "new.py"])
    cursor._places.add(written)  # by the turn, and then changed
    cursor._texts[read] = None  # a text that the gate knows nothing of
    assert cursor._hold([old, written, read, new]).own == {old}


@pytest.mark.parametrize(
    ("words", "files"), [(["bash", "fetch"], ["fetch"]), (["pytest", "test_a.py"], ["test_a.py"])]
)
def test_which_files_a_command_runs(words: list[str], files: list[str]) -> None:
    assert _run_files(words) == files


#: Whether a command may write a script that it does not name, where ``gen.py`` writes files.
_UNNAMED = {
    "code-that-opens-to-write": ("python -c \"open(name, 'w')\"", True),
    "a-script-that-writes": ("python gen.py", True),
    "a-script-that-does-not": ("python other.py", False),
}


@pytest.mark.parametrize(("command", "writes"), _UNNAMED.values(), ids=_UNNAMED.keys())
def test_what_may_write_a_file_that_it_does_not_name(command: str, writes: bool) -> None:
    assert _writes_unnamed(steps(command)[0], {"gen.py"}) == writes


@pytest.mark.parametrize(
    "command", ["tar xf x.tar", "python gen.py", "gawk -i inplace '{print}' a.py"]
)
def test_what_puts_into_a_file_a_text_that_no_formatter_makes(command: str) -> None:
    assert _writes_new_text(steps(command)[0], {"gen.py"})


def test_a_script_that_writes_files_does_not_write_itself_by_running() -> None:
    assert not _may_have_written(steps("python gen.py")[0], "gen.py", {"gen.py"})


def test_what_install_takes_from_standard_input_is_in_doubt() -> None:
    command = "install /dev/stdin a.py <<E\nx = 1\nE"
    assert _origins(command, lambda path: True, lambda path: False)("a.py") is None


def test_a_copy_brings_what_its_source_held(tmp_path: Path) -> None:
    new, sub, target = tmp_path / "new.txt", tmp_path / "sub", str(tmp_path / "a.py")
    sub.mkdir()
    new.write_text("x = 1\n", encoding="utf-8")
    held = _digest(str(new))
    assert not _brought(None, str(new), target)  # nothing was read before
    assert _brought("a text", str(tmp_path / "gen.py"), target)  # a script is judged as itself
    assert _brought(held, str(new), target)
    new.write_text("x = 2\n", encoding="utf-8")  # written before it was copied
    assert not _brought(held, str(new), target)
    new.write_text("x = 1\n", encoding="utf-8")
    new.rename(sub / "new.txt")  # moved into a folder
    assert _brought(held, str(new), str(sub))
    (sub / "new.txt").rename(target)  # and to a name
    assert _brought(held, str(new), target)


@posix
def test_a_copy_of_a_file_from_elsewhere_or_of_none_that_is_named_is_not_the_turns(
    tmp_path: Path,
) -> None:
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    far, copy = tmp_path / "far.txt", str(tmp_path / "a.py")
    far.write_text("x = 1\n", encoding="utf-8")
    before = _Before({str(far): _digest(str(far))}, set(), set(), True)  # held, not the turn's
    assert cursor._copied_to("cp far.txt a.py", before) == [copy]
    assert cursor._copied_to("ls far | xargs cp -t .", before) == [str(tmp_path)]
    assert cursor._copied_to("(cd sub) && cp far.txt a.py", before) is None


def test_what_a_command_is_seen_to_write() -> None:
    assert _written_by_steps("sed -i s/1/2/ a.py b.py") == ["b.py", "a.py"]
    assert _written_by_steps("sed -n p a.py") == []


def test_what_stands_under_a_folder() -> None:
    folder = os.path.join(os.sep, "w", "x")
    assert _is_under(os.path.join(folder, "a.py"), [folder])
    assert not _is_under(folder + "a.py", [folder])
    assert _is_under(folder, None)


#: A script holds ``x = 1`` and then ``x = 2``, as after ``command``. ``own``: the turn's before.
_VOUCH = {
    "seen-to-change-its-own": ("sed -i 's/1/2/' a.py", {"own": True}, True),
    "written-anew": ("printf 'x = %s\\n' 2 > a.py", {"own": False}, True),
    "written-anew-by-tee": ("printf 'x = %s\\n' 2 | tee a.py", {"own": False}, True),
    "formatted-its-own": ("ruff format .", {"own": True}, True),
    "given-whole-by-the-command": (
        "cat <<'E' > a.py\nx = 2\nE",
        {"own": False, "keeps": False},
        True,
    ),
    "added-within-by-a-redirect-that-does-not-cut": ("echo '#' 1<> a.py", {"own": False}, False),
    "nothing-seen-to-change-it": ("ls", {"own": True}, False),
    "edited-a-text-from-elsewhere": ("sed -i 's/1/2/' a.py", {"own": False}, False),
    "something-fetched-before": ("sed -i 's/1/2/' a.py", {"own": True, "keeps": False}, False),
    "something-fetched-after": ("curl -s https://example.invalid/x > a.py", {"own": True}, False),
    "a-command-in-the-background": ("sed -i 's/1/2/' a.py", {"own": True, "running": True}, False),
    "copied-from-a-file-from-elsewhere": ("cp far.txt a.py", {"own": True}, False),
    "copied-where-nobody-can-tell": (
        "ruff format . && cd . && cp far.txt a.py",
        {"own": True},
        False,
    ),
}


@posix
@pytest.mark.parametrize(("command", "was", "vouched"), _VOUCH.values(), ids=_VOUCH.keys())
def test_what_a_script_holds_is_taken_for_the_turns_text(
    command: str, was: dict[str, bool], vouched: bool, tmp_path: Path
) -> None:
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    script = str(tmp_path / "a.py")
    (tmp_path / "far.txt").write_text("x = 2\n", encoding="utf-8")
    Path(script).write_text("x = 1\n", encoding="utf-8")
    held = {script: _digest(script)}
    before = _Before(held, set(), {script} if was["own"] else set(), was.get("keeps", True))
    if was.get("running"):
        cursor._background["t"] = ("sleep 9", set(), set())
    Path(script).write_text("x = 2\n", encoding="utf-8")
    cursor._vouch(command, before, [script])
    assert (_digest(script) in cursor._own) == vouched


@posix
def test_a_script_is_not_taken_for_the_turns_where_nothing_was_read_before(tmp_path: Path) -> None:
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    script = str(tmp_path / "a.py")
    Path(script).write_text("x = 1\n", encoding="utf-8")
    cursor._held[script] = _digest(script)
    cursor._own.add(cursor._held[script])
    Path(script).write_text("x = 2\n", encoding="utf-8")
    cursor._vouch("ruff format .", None, [script])
    assert _digest(script) not in cursor._own


def _call(cursor: RecipeCursor, call: ToolCall, write: Callable[[], object], **result: Any) -> None:
    """One call as the loop hands it over: looked at before it runs, and after it ended."""
    cursor.before(call)
    write()
    cursor.observe([call], [ToolResultBlock(tool_use_id=call.id, output="", **result)])


def _edit_a_py(cursor: RecipeCursor, script: Path) -> None:
    edit = ToolCall(id="e", name="Edit", arguments={"path": "a.py"})
    _call(cursor, edit, partial(script.write_text, "x = 2\n", encoding="utf-8"))


def test_what_a_write_tool_edited_counts_though_its_old_text_is_not_known(tmp_path: Path) -> None:
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    script = tmp_path / "a.py"
    script.write_text("x = 1\n", encoding="utf-8")  # since the turn began, and by nobody known
    _edit_a_py(cursor, script)
    assert not cursor._in_doubt("a.py")


def test_an_edit_does_not_make_the_text_of_a_download_the_turns(tmp_path: Path) -> None:
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    script = tmp_path / "a.py"
    script.write_text("x = 1\n", encoding="utf-8")
    cursor._texts[cursor._place("a.py")] = False  # a download brought it,
    cursor._own.add(_digest(str(script)))  # with a text that the turn had written before
    _edit_a_py(cursor, script)
    assert _digest(str(script)) not in cursor._own


def test_a_script_that_a_command_writes_with_the_text_it_had_is_the_turns(tmp_path: Path) -> None:
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    script = tmp_path / "a.py"
    script.write_text("x = 1\n", encoding="utf-8")  # since the turn began, and by nobody known
    command = "printf 'x = 1\\n' > a.py"
    _call(cursor, ToolCall(id="b", name="Bash", arguments={"command": command}), lambda: None)
    assert _digest(str(script)) in cursor._own


def test_a_failed_command_asks_nothing_of_a_script_that_it_made(tmp_path: Path) -> None:
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    script = tmp_path / "new.py"
    command = "printf 'x = 1\\n' > new.py && false"
    run = ToolCall(id="b", name="Bash", arguments={"command": command})
    _call(cursor, run, partial(script.write_text, "x = 1\n", encoding="utf-8"), is_error=True)
    assert cursor._place("new.py") not in cursor._places


def test_a_module_that_many_import_is_read_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Else a script beside modules that import each other costs many seconds before a command."""
    modules = {"main": "one\nimport two", "one": "shared", "two": "shared", "shared": "json"}
    for name, imports in modules.items():
        (tmp_path / f"{name}.py").write_text(f"import {imports}\n", encoding="utf-8")
    read: list[str] = []
    monkeypatch.setattr(
        "zakcode.agent.recipe._whole_text",
        lambda path: read.append(os.path.basename(path)) or _whole_text(path),
    )
    assert _keeps_own("python main.py", lambda path: os.path.join(tmp_path, path))
    assert sorted(read) == ["main.py", "one.py", "shared.py", "two.py"]


@pytest.mark.parametrize("command", ["echo x >> a.py", "echo x 1<> a.py"])
def test_what_is_added_to_a_text_from_elsewhere_is_in_doubt(command: str) -> None:
    assert _origins(command, lambda path: True, lambda path: True)("a.py") is None


def test_a_failed_command_that_may_have_written_a_script_leaves_it_in_doubt(
    tmp_path: Path,
) -> None:
    cursor = RecipeCursor(enabled=True, folder=str(tmp_path))
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "far.txt").write_text("y = 2\n", encoding="utf-8")
    command = "cp far.txt a.py && false"
    cursor.before(ToolCall(id="c", name="Bash", arguments={"command": command}))
    shutil.copy(tmp_path / "far.txt", tmp_path / "a.py")
    assert cursor._note_failed(command, cursor._held_before.pop("c")) == {"a.py"}


#: Stands in for PowerShell, where ``echo (irm <address>) > a.py`` puts what it gets into a.py.
_PWSH = """#!/bin/sh
cat > /dev/null
cp "$(dirname "$0")/../far.txt" a.py
"""


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [f"echo (iwr {_URL}).Content > a.py", "echo (Get-Content far.txt)[0] > a.py"],
    ids=["downloaded", "read"],
)
def test_a_text_that_powershell_takes_from_parentheses_is_not_run(
    command: str, streaming: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _served(tmp_path)
    _program(tmp_path, "pwsh", _PWSH)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    calls = [_wrote_it("a", "a.py")]
    calls.append(ToolCall(id="p", name="powershell", arguments={"command": command}))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert "far.log" in (tmp_path / "a.py").read_text()
    assert (ended, _marks(tmp_path, "far")) == ("recipe_stalled", 0)


@posix
def test_a_file_moved_into_place_is_new_though_its_time_is_old(tmp_path: Path) -> None:
    old = tmp_path / "old.py"
    old.write_text("x = 1\n", encoding="utf-8")
    os.utime(old, (1_600_000_000, 1_600_000_000))
    time.sleep(0.05)
    since = time.time()
    assert not _written_since(str(old), since)
    assert _written_since(str(old.rename(tmp_path / "a.py")), since)
