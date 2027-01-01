"""What a shell command runs, and what its exit status says about it (ADR-0460).

The gate for written scripts lets a turn end once each script, or a test suite, has run without an
error. It reads that off the command and its exit status. Here the reading is held against a real
shell, and whole turns against real files, with a scripted provider on both turn paths.
"""

from __future__ import annotations

import asyncio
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
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from zakcode.agent.loop import AgentLoop
from zakcode.agent.recipe import (
    _LEFT_OUT,
    _SCRIPT_NAMED,
    _STUCK_NAME,
    _WRITES_LATER,
    RecipeCursor,
    _digest,
    _executed_targets,
    _fetches,
    _inner_redirects,
    _read_small,
    _runs_test_suite,
    _sed_files,
    _shell_write_targets,
    _shown_to_fail,
    _suite_run_is_green,
    _suite_run_is_scoped,
    _uncaught,
    _without_addresses,
)
from zakcode.agent.shell import in_substitutions, steps, without_texts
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


class _Late(_Model):
    """Takes a moment for each answer, as a model does."""

    async def acomplete(self, messages: list[Message], **kwargs: Any) -> LLMResult:
        await asyncio.sleep(1)
        return await super().acomplete(messages, **kwargs)


def _turn(
    root: Path,
    streaming: bool,
    *calls: ToolCall | list[ToolCall],
    model_type: type[_Model] = _Model,
) -> tuple[str, int]:
    """Why a turn that makes these calls ended, and how often the model answered."""
    model = model_type(*calls)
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


def _seen(
    *commands: str, folder: Path | str = "/w", holds: dict[str, str] | None = None
) -> RecipeCursor:
    """What the gate knows after ``a.py`` was written in ``folder`` and these commands ended well.
    No command runs: ``holds`` are the texts that stand there, for a command that writes one."""
    for name, text in (holds or {}).items():
        (Path(folder) / name).write_text(text, encoding="utf-8")
    cursor = RecipeCursor(enabled=True, folder=str(folder))
    path = f"{folder}/a.py"
    write = ToolCall(id="w", name="Write", arguments={"file_path": path, "content": ""})
    done = ToolResultBlock(tool_use_id="w", output="", data={"path": path})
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
        ("cp a.py b.py", "sed -i s/x/y/ b.py c.txt"),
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


def test_a_fetched_text_in_a_folder_nobody_knows_may_be_in_each_file_of_that_name(
    tmp_path: Path,
) -> None:
    fetch = "cp old.py a.py && cd x && ls"
    for look in ((), ("echo 1 > x/a.py",)):
        cursor = _seen("python a.py", fetch, *look, "cp a.py b.py")
        assert "b.py" not in (cursor.unrun_target() or "")
    # What the turn writes there after that is its own.
    commands = ("python a.py", fetch, "echo 1 > a.py", "cp a.py b.py")
    cursor = _seen(*commands, folder=tmp_path, holds={"a.py": "1\n"})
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


def test_the_model_may_say_that_a_file_needs_no_run(tmp_path: Path) -> None:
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
        commands = ("python a.py", "sed s/x/y/ old.py > got.py", then)
        cursor = _seen(*commands, folder=tmp_path, holds={"got.py": "1\n"})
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
    commands: tuple[str, ...], runs: str | None, asks: str, tmp_path: Path
) -> None:
    holds = {"b.py": "1\n"} if "echo 1 > b.py" in commands else {}
    cursor = _seen("python a.py", *commands, folder=tmp_path, holds=holds)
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
@pytest.mark.parametrize(
    "commands",
    [
        [
            "cp kept/run.py y/run.py",
            "echo x > y/run.py && echo z >> log.txt && rm y/run.py",
            "sed -n 'w y/run.py' kept/run.py && touch y/run.py",
        ],
        [
            "cp kept/run.py y/run.py",
            "cp y/run.py y/held && echo x > y/run.py && echo z >> log.txt && rm y/run.py",
            "python3 restore.py && touch y/run.py",
        ],
    ],
    ids=["written back by sed", "written back by a program"],
)
def test_a_file_that_is_gone_is_not_taken_for_the_turns_text(
    commands: list[str], streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _kept(tmp_path)
    back = "import os\nos.replace('y/held', 'y/run.py')\n"
    (tmp_path / "restore.py").write_text(back, encoding="utf-8")
    calls = [_bash(text).model_copy(update={"id": str(at)}) for at, text in enumerate(commands)]
    assert _turn(tmp_path, streaming, y, *calls)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
@pytest.mark.parametrize("look", ["", "ls; "])
@pytest.mark.parametrize("script", ["w n.txt", "1,$w n.txt", "s/x/x/w n.txt", "/o/{p;w n.txt\n}"])
def test_a_file_that_sed_may_write_holds_no_text_that_is_known(
    script: str, look: str, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _kept(tmp_path)
    write = f"sed -n '{script}' kept/run.py"
    commands = ["echo a > n.txt", write, look + 'grep "" n.txt > y/run.py']
    calls = [_bash(text).model_copy(update={"id": str(at)}) for at, text in enumerate(commands)]
    assert _turn(tmp_path, streaming, y, *calls)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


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


#: One command each, run after the turn has written ``y/run.py``.
_OVERWRITES = [
    "cd y && cp ../kept/run.py . && cd ..",
    "(cd y && cp ../kept/run.py .)",
    "cd y && cp ../kept/run.py . && chmod +x run.py && cd ..",
    "cd y && cp ../kept/run.py . && sed -i 's/$/ /' run.py",
    "cd y && cp ../kept/run.py . && sed -i 's/$/ /' run.py && cd ..",
    "sed -n 'w y/run.py' kept/run.py",
    "echo hi; sed '' kept/run.py > y/run.py",
    "cp kept/run.py y",
    "cp -t y kept/run.py",
    "cp -r kept/. y && sed -i 's/$/ /' y/run.py",
    "cat kept/run.py >& y/run.py",
    "cat kept/run.py 1<> y/run.py",
    "cp kept/run.py y/run.py; false",
    "echo '# d' > y/run.py; cp kept/run.py y",
    "echo '# x' > y/run.py && cd y && cp ../kept/run.py . && cd ..",
    "sed -n 'w y/run.py' kept/run.py; mkdir -p t; cd t; echo 'print(1)' > run.py",
    "cat kept/run.py >& y/run.py; mkdir -p t && cd t && echo 'print(1)' > run.py",
]


def _kept(root: Path) -> None:
    """``kept/run.py``, a script that the turn did not write, which leaves a mark when it runs."""
    (root / "kept").mkdir()
    text = f"open({str(root / 'kept')!r} + '.log', 'a').write('x\\n')\n"
    (root / "kept" / "run.py").write_text(text, encoding="utf-8")


@posix
@BOTH
@pytest.mark.parametrize("command", _OVERWRITES)
def test_the_harness_starts_no_lone_script_that_holds_another_text(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _kept(tmp_path)
    assert _turn(tmp_path, streaming, y, _bash(command))[0] == "recipe_stalled"
    assert "kept" in (tmp_path / "y" / "run.py").read_text()
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
@pytest.mark.parametrize(
    "change",
    [
        "sed 's/$/ /' y/run.py > t && cat t > y/run.py",
        "grep . y/run.py > t && cat t > y/run.py",
        "head -9 y/run.py > t; cat t > y/run.py",
        "echo '# x' | tee y/run.py -a",
    ],
)
def test_a_replaced_namesake_that_goes_by_way_of_another_file_stays_replaced(
    change: str, streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    _kept(tmp_path)
    last = _bash(change).model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, x, y, _bash("cp -r kept/. y"), last)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "sed -i 's/$/ /' z/run.py",
        "if false\nthen\necho '# x' > z/run.py\nfi\nsed -i 's/$/ /' z/run.py",
    ],
    ids=["changed", "behind a branch"],
)
def test_a_file_copied_into_a_new_folder_and_changed_there_is_not_started(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (x,) = _namesakes(tmp_path, x="")
    _kept(tmp_path)
    copy = _bash("mkdir -p z && cp -r kept/. z")
    change = _bash(command).model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, x, copy, change)[0] == "recipe_stalled"
    assert (_marks(tmp_path, "x"), _marks(tmp_path, "kept")) == (1, 0)


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "cd y && cat > run.py <<'E'\n{}E",
        "cd y && sed -i 's/$/ /' run.py",
        "cat > y/new.py <<'E'\n{}E\ncd y && cp new.py run.py",
        "mkdir -p z && cat > z/run.py <<'E'\n{}E\ncd z && cp run.py ../y && cd ..",
        "mkdir -p z && cp y/run.py z && sed -i 's/$/ /' y/run.py",
    ],
)
def test_a_script_that_the_turn_wrote_again_behind_a_cd_is_started(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    change = _bash(command.replace("{}", str(y.arguments["content"])))
    assert _turn(tmp_path, streaming, y, change)[0] == "completed"
    assert _marks(tmp_path, "y") == 1


@posix
@BOTH
@pytest.mark.parametrize(
    "commands",
    [
        [
            "cp kept/run.py helper.py",
            "false && echo x > helper.py",
            "cp helper.py y/run.py",
        ],
        ["cp kept/run.py y/run.py", "false && echo x > y/run.py"],
        ["cp kept/run.py y", "grep -q nothing y/run.py && echo x > y/run.py"],
        ["cp kept/run.py y/run.py", "echo '# x' > y/run.py; sed -i '1r kept/run.py' y/run.py"],
        [
            "cp kept/run.py y/run.py",
            "echo '# x' > y/run.py; sed -n 'w y/run.py' kept/run.py; sed -i 's/$/ /' y/run.py",
        ],
        [
            "cp kept/run.py y/run.py",
            "echo '# x' > y/run.py; cat kept/run.py 1<> y/run.py; sed -i 's/$/ /' y/run.py",
        ],
        ["cp kept/run.py y/run.py", "set -C; echo '# x' > y/run.py; sed -i 's/$/ /' y/run.py"],
        [
            "cp kept/run.py y/run.py",
            "if false\nthen\necho '# x' > y/run.py\nfi\nsed -i 's/$/ /' y/run.py",
        ],
        ["cp kept/run.py y/run.py", "(exit; echo '# x' > y/run.py); sed -i 's/$/ /' y/run.py"],
        [
            "cp kept/run.py y/run.py",
            "echo '# x' | tee --append y/run.py; sed -i 's/$/ /' y/run.py",
        ],
        [
            "cp kept/run.py y/run.py",
            "cat kept/run.py x/run.py > y/run.py; sed -i 's/$/ /' y/run.py",
        ],
        ["cp kept/run.py y/run.py", "false && echo x > y/run.py; true"],
    ],
    ids=[
        "into a helper",
        "after a copy",
        "into the folder",
        "read in",
        "written",
        "redirected",
        "not overwritten",
        "a branch",
        "a subshell",
        "appended",
        "joined",
        "skipped",
    ],
)
def test_a_later_command_does_not_make_another_text_the_turns(
    commands: list[str], streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    _kept(tmp_path)
    calls = [_bash(c).model_copy(update={"id": f"c{at}"}) for at, c in enumerate(commands)]
    assert _turn(tmp_path, streaming, x, y, *calls)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "cd y && ls && cd .. && sed -i 's/$/ /' y/run.py",
        "(cd y && ls) && sed -i 's/$/ /' y/run.py && sed -n '1p' y/run.py",
        "cd y; cd ..; sed -i 's/$/ /' y/run.py && cat y/run.py",
        "cd y && cd .. && sed -i 's/$/ /' y/run.py && echo \"(done)\"",
        "set -e\ncd y && cd ..\nchmod +x y/run.py && sed -i 's/$/ /' y/run.py",
        "set -euo pipefail; cd y; cd ..; sed -i 's/$/ /' y/run.py; "
        "grep -n 'open(' y/run.py | head -3",
        "(cd y && ls 2>&1) && sed -i 's/$/ /' y/run.py 2>&1 && cat y/run.py >/dev/null || true",
        "# one more space (each line)\ncd y\ncd ..\nsed -i 's/$/ /' y/run.py  # (again)",
        "cd y && cat > run.py <<'E'\n{}E\ncd ..",
        "cd y && cat > run.py <<'E'\n{}# again\nE\ncd .. && python3 -c pass",
    ],
)
def test_a_script_written_behind_a_cd_and_back_is_started_and_no_other(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    (tmp_path / "run.py").write_text(
        f"open({str(tmp_path / 'root')!r} + '.log', 'a').write('x\\n')\n", encoding="utf-8"
    )
    change = _bash(command.replace("{}", str(y.arguments["content"])))
    assert _turn(tmp_path, streaming, y, change)[0] == "completed"
    assert (_marks(tmp_path, "y"), _marks(tmp_path, "root")) == (1, 0)


@posix
@BOTH
@pytest.mark.parametrize(
    ("command", "ends", "ran"),
    [
        ("cd y && ls && cd .. && sed -i 's/$/ /' y/run.py", "completed", 1),
        ("cd y && sed -i 's/$/ /' run.py && cd ..", "recipe_stalled", 0),
    ],
    ids=["a path that names it", "a path that does not"],
)
def test_an_edit_where_the_folder_cannot_be_told_is_read_by_a_path_that_names_the_script(
    command: str, ends: str, ran: int, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    assert _turn(tmp_path, streaming, y, _bash(command))[0] == ends
    assert _marks(tmp_path, "y") == ran


@posix
@BOTH
@pytest.mark.parametrize(
    ("script", "first", "last"),
    [
        (
            "run.py",
            "cd sub; cat ../kept/run.py > run.py",
            "echo '#' > run.py; sed -i '1r kept/run.py' run.py; cd sub",
        ),
        (
            "y/run.py",
            "cd sub; cat ../kept/run.py > y/run.py",
            "echo '#' > y/run.py; sed -i '1r kept/run.py' y/run.py; cd .",
        ),
        (
            "run.py",
            "cd sub; cat ../kept/run.py > run.py",
            "echo '#' > run.py; python3 tools/gen.py; sed -i 's/$/ /' run.py; cd sub",
        ),
    ],
    ids=["read in at the root", "read in, in a folder", "written by a program"],
)
def test_a_doubt_where_the_folder_cannot_be_told_is_not_lifted_by_an_edit(
    script: str, first: str, last: str, streaming: bool, tmp_path: Path
) -> None:
    _kept(tmp_path)
    (tmp_path / "sub" / "y").mkdir(parents=True)
    (tmp_path / "tools").mkdir()
    gen = "import shutil\nshutil.copy('kept/run.py', 'run.py')\n"
    (tmp_path / "tools" / "gen.py").write_text(gen, encoding="utf-8")
    text = f"open({str(tmp_path / 'own')!r} + '.log', 'a').write('x\\n')\n"
    write = ToolCall(id="w", name="Write", arguments={"file_path": script, "content": text})
    stale = _bash(first).model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, stale, write, _bash(last))[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "cd y && echo '#' > run.py && "
        "cat <(exec >/dev/null 2>&1; sleep 0.3; cat ../kept/run.py >> run.py)",
        "(cd y && echo '#' > run.py && { sleep 0.3; python3 ../put.py; } >/dev/null 2>&1 &)",
        "{ x=$(sleep 0.3; cp kept/run.py y/run.py); } >/dev/null 2>&1 &",
        ": <(exec >/dev/null 2>&1; sleep 0.3; cp kept/run.py y/run.py)",
        "{ x=$(sleep 0.3; cat kept/run.py | tee y/run.py); } >/dev/null 2>&1 &",
        "{ x=$(sleep 0.3; sed -i '1r kept/run.py' y/run.py); } >/dev/null 2>&1 &",
        "{ x=$(sleep 0.3; ln -sf ../kept/run.py y/run.py); } >/dev/null 2>&1 &",
    ],
    ids=["appended", "in the background", "copied", "copied to a sink", "teed", "edited", "linked"],
)
def test_what_is_left_running_puts_no_text_over_a_script_that_is_then_started(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _kept(tmp_path)
    put = "import shutil\nshutil.copy('../kept/run.py', 'run.py')\n"
    (tmp_path / "put.py").write_text(put, encoding="utf-8")
    change = _bash(command).model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, y, change, model_type=_Late)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
@pytest.mark.parametrize(
    ("later", "ends"),
    [([], "recipe_stalled"), (["cd lib && cat notes.txt > run.py"], "recipe_stalled")],
    ids=["alone", "and another"],
)
def test_the_harness_starts_no_file_of_the_same_name_in_another_folder(
    later: list[str], ends: str, streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "run.py").write_text(
        f"open({str(tmp_path / 'root')!r} + '.log', 'a').write('x\\n')\n", encoding="utf-8"
    )
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "notes.txt").write_text("notes\n", encoding="utf-8")
    write = _bash("mkdir -p d && cd d && cat > run.py <<'E'\nprint(1)\nE\n")
    calls = [_bash(command).model_copy(update={"id": "c"}) for command in later]
    assert _turn(tmp_path, streaming, write, *calls)[0] == ends
    assert _marks(tmp_path, "root") == 0


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "mkdir -p kept && (cd kept && ls) && cat > new.py <<'E'\n{}E\n",
        "mkdir -p kept && cd kept && ls; cd .. && cat > new.py <<'E'\n{}E\n",
    ],
)
def test_a_script_written_from_the_workspace_after_a_look_elsewhere_is_started(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    text = f"open({str(tmp_path / 'new')!r} + '.log', 'a').write('x\\n')\n"
    assert _turn(tmp_path, streaming, _bash(command.replace("{}", text)))[0] == "completed"
    assert _marks(tmp_path, "new") == 1


@posix
@BOTH
@pytest.mark.parametrize(
    ("command", "said", "ran"),
    [
        ("mkdir -p d && cd d && cat > main.py <<'E'\nraise SystemExit(3)\nE\n", "main.py", 1),
        ("find y -name 'r*.py' | xargs sed -i 's/$/ /'", "run.py", 0),
    ],
    ids=["a folder that cannot be told", "a program wrote over it"],
)
def test_the_models_word_does_not_settle_what_it_cannot_know(
    command: str, said: str, ran: int, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    word = _says(f"{said} needs no run: yes, it is only a helper.")
    assert _turn(tmp_path, streaming, y, _bash(command), word)[0] == "recipe_stalled"
    assert _marks(tmp_path, "y") == ran


@posix
@BOTH
@pytest.mark.parametrize(
    "back",
    [
        "cd . && cat > y/run.py <<'E'\n{}# again\nE\n",  # a whole text, given here
        "cp y/run.bak y/run.py",  # a text of the turn, by a copy
    ],
    ids=["given", "copied"],
)
def test_a_replaced_script_that_holds_a_text_of_the_turn_again_is_started(
    back: str, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _kept(tmp_path)
    keep = _bash("cp y/run.py y/run.bak")
    replace = _bash("cp -r kept/. y").model_copy(update={"id": "c"})
    command = back.replace("{}", str(y.arguments["content"]))
    again = _bash(command).model_copy(update={"id": "d"})
    assert _turn(tmp_path, streaming, y, keep, replace, again)[0] == "completed"
    assert (_marks(tmp_path, "y"), _marks(tmp_path, "kept")) == (1, 0)


@posix
@BOTH
def test_a_script_that_a_program_puts_back_to_a_text_of_the_turn_is_started(
    streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    keep = _bash("mkdir bak && cp y/run.py bak && echo 'print(1)' > y/run.py")
    back = _bash("cp bak/* y").model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, y, keep, back)[0] == "completed"
    assert _marks(tmp_path, "y") == 1


@posix
@BOTH
def test_a_folder_copy_over_the_file_that_the_same_command_wrote_leaves_it_unstarted(
    streaming: bool, tmp_path: Path
) -> None:
    _kept(tmp_path)
    write = _bash("mkdir -p y && echo '# d' > y/run.py && cp kept/run.py y")
    assert _turn(tmp_path, streaming, write)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "mv y/run.py.new y/run.py",
        "cp data/*.csv . && sed -i 's/$/ /' y/run.py",
        "sed -i 's/$/ /' y/run.py data/a.csv",
        "cp y/run.py . && sed -i 's/$/ /' y/run.py",
    ],
)
def test_a_command_that_brings_no_text_to_a_script_leaves_it_to_be_started(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.csv").write_text("a\n", encoding="utf-8")
    assert _turn(tmp_path, streaming, y, _bash(command))[0] == "completed"
    assert _marks(tmp_path, "y") == 1


#: A change in place that leaves a text the command does not hold, so that only the write in front
#: of it can tell whose text it is.
_CHANGE = "sed -i 's/$/  # z/' y/run.py"
#: Each run after a copy has put the text of ``kept/run.py`` into ``y/run.py``: a write that the
#: shell may not make, or one that may bring another text, and then a change in place.
_UNSURE = {
    "two writes": "echo '# x' > no/e > y/run.py; {}",
    "an error stream": "echo '# x' 2>no/e > y/run.py; {}",
    "a here-document": "cat 2>no/e > y/run.py <<'E'\n# x\nE\n{}",
    "another descriptor": "echo '# x' >&9 > y/run.py; {}",
    "a duplication that is none": "echo '# x' 2>&1x > y/run.py; {}",
    "a carriage return": "echo '# x' > y/run.py\r\n{}",
    "behind exec": "exec true; echo '# x' > y/run.py; {}",
    "behind a step that failed": "mkdir y && echo '# x' > y/run.py; {}",
    "behind one on the line before": "mkdir y &&\necho '# x' > y/run.py; {}",
    "behind a mode": "chmod 444 y/run.py; echo '# x' > y/run.py; chmod 644 y/run.py; {}",
    "two files": "cat x/run.py kept/run.py > y/run.py; {}",
    "two files through sed": "sed 's/a/a/' x/run.py kept/run.py > y/run.py; {}",
    "written by sed": "echo '# x' > y/run.py; sed -i 'w y/run.py' kept/run.py; {}",
    "filled in": "echo '# x' > y/run.py; sed -i \"s/$SCRIPT/x/\" kept/run.py; {}",
    "substituted": (
        "cat > y/run.py <<'E'\n# x\nE\ncat > notes <<N\n$(ln -f kept/run.py y/run.py)\nN\n{}"
    ),
    "a text the shell cannot fill in": "cat <<E > y/run.py\n# ${x.y}\nE\n{}",
    "a quoted ending with a carriage return": "cat > y/run.py <<'E\r'\n# x\nE\n{}\nE\r",
    "a text that ends later than it seems": "cat > notes <<E\na \\\nE\necho '# x' > y/run.py\n{}",
    "behind a subscript": "echo '# x' > y/run.py && {} && printf -v 'a[$(cp kept/r* y)]' x",
    "read in by sed": "cat > y/run.py <<'E'\n# x\nE\nsed -i 'r kept/run.py' y/run.py; {}",
    "behind a choice in a text": (
        "echo '# x' > y/run.py && {}; cat > n <<E\n"
        "$(case a in a) cp kept/run.py y/run.py;; esac)\nE"
    ),
}


@posix
@BOTH
@pytest.mark.parametrize("way", _UNSURE)
def test_a_write_that_may_not_have_happened_brings_no_run_of_another_text(
    way: str, streaming: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCRIPT", "^//w y/run.py\ns/zzz")
    # A lone script is judged by its text alone; a namesake also by what is known of its text.
    ends = {"x": "", "y": ""} if "x/run.py" in _UNSURE[way] else {"y": ""}
    writes = _namesakes(tmp_path, **ends)
    _kept(tmp_path)
    copy = _bash("cp kept/run.py y/run.py")
    change = _bash(_UNSURE[way].replace("{}", _CHANGE)).model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, *writes, copy, change)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
@pytest.mark.parametrize("env", ["", "set -o noclobber\n"], ids=["clobber", "noclobber"])
@pytest.mark.parametrize(
    "command",
    [
        "cat <<'E' > y/run.py\n{text}E\nsed -i 's/$/  # z/' y/run.py",
        "cat > y/run.py <<-\"E\" && sed -E -i 's/$/  # z/' y/run.py\n{text}E",
    ],
    ids=["the text first", "joined"],
)
def test_the_words_of_a_write_and_an_edit_do_not_make_a_replaced_namesake_the_turns(
    command: str, env: str, streaming: bool, tmp_path: Path
) -> None:
    """Such a line may leave the other text where it was, as where ``noclobber`` keeps ``cat``
    from writing: what the file holds decides, and an edited text is not one the command gives."""
    x, y = _namesakes(tmp_path, x="", y="")
    _kept(tmp_path)
    if env:
        (tmp_path / ".zakcode").mkdir()
        (tmp_path / ".zakcode" / "env").write_text(env, encoding="utf-8")
    anew = _bash(command.replace("{text}", str(y.arguments["content"])))
    anew = anew.model_copy(update={"id": "c"})
    copy = _bash("cp kept/run.py y/run.py")
    assert _turn(tmp_path, streaming, x, y, copy, anew)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
def test_a_write_into_a_file_that_was_closed_is_not_believed(
    streaming: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = os.access

    def closed(path: Any, mode: int, **kwargs: Any) -> bool:
        if mode == os.W_OK and os.path.islink(path):  # a link to a file of somebody else
            return False
        return real(path, mode, **kwargs)

    monkeypatch.setattr(os, "access", closed)
    x, y = _namesakes(tmp_path, x="", y="")
    _kept(tmp_path)
    anew = _bash(_here(y) + _CHANGE).model_copy(update={"id": "c"})
    link = _bash("ln -sf ../kept/run.py y/run.py")
    assert _turn(tmp_path, streaming, x, y, link, anew)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "cd y && echo 'print(1)' > run.py && v=$(cp -r ../kept/. .)",
        "cd y && echo 'print(1)' > run.py && v=`cp -r ../kept/. .`",
        'cd y && echo x > run.py && echo "$(cp -r ../kept/. .)"',
        "cd y && echo x > run.py && v=$(python3 ../put.py)",
        "echo 'print(1)' > y/run.py && v=$(cp -r kept/. y)",
        "echo 'print(1)' > y/run.py && v=$(cd y && cp ../kept/run.py .)",
        "echo 'print(1)' > y/run.py && cat <(cd y && mv ../kept/run.py .)",
        "v=`cd y && cp ../kept/run.py .` && sed -i 's/$/ /' y/run.py",
        "cd y && echo x > run.py && v=$(cat ../kept/run.py > run.py) && sed -i 's/$/ /' run.py",
        "cd y && echo x > run.py && v=$(true; cat ../kept/run.py > run.py)",
        "cd y && echo x > run.py && cat <(cat ../kept/run.py > run.py)",
        "cd y && sed -i 's/$/ /' run.py && v=$(true; cat ../kept/run.py > run.py)",
        "cd y && echo x > run.py && v=$(true; cat ../kept/run.py >& run.py)",
        "v=$(cd y && cat ../kept/run.py > run.py)",
        "echo x > y/run.py && v=$(cd y && cat ../kept/run.py > run.py)",
        "cd y && echo x > new.py && v=$(true; cat ../kept/run.py > new.py)",
    ],
    ids=[
        "copied",
        "in backticks",
        "in a word",
        "by a program",
        "with no cd",
        "behind a cd of its own",
        "moved",
        "edited behind",
        "by a redirect, then edited",
        "by a redirect behind a word",
        "by a redirect in a process",
        "by a redirect behind an edit",
        "by a redirect of another spelling",
        "by a redirect behind a cd of its own",
        "by a redirect from a folder of its own",
        "by a redirect onto a new file",
    ],
)
def test_what_a_substitution_puts_over_a_script_is_not_started(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _kept(tmp_path)
    put = "import shutil\nshutil.copy('../kept/run.py', 'run.py')\n"
    (tmp_path / "put.py").write_text(put, encoding="utf-8")
    change = _bash(command).model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, y, change)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "cd y && sed -i 's/$/ /' run.py && python3 ../put.py '(v2)'",
        "cd y && echo 'print(1)' > run.py && python3 ../put.py",
        "cd y && echo 'print(1)' > run.py && sed -n 'w run.py' ../kept/run.py",
        "cd y && sed -i 's/$/ /' run.py && sed -n 'w run.py' ../kept/run.py  # (again)",
        "cd y && echo 'x = (1)' >> run.py && sed -i '1r ../kept/run.py' run.py",
        "cd y && sed -i 's/$/ /' run.py && cp -r ../kept/. \"$(pwd)\"",
        "cd y && echo 'print(1)' > run.py && cp ../kept/run.py \"$PWD/run.py\"",
        "cd y && cat ../kept/run.py 1<> run.py && echo 'done (ok)'",
        "cd y && echo 'print(1)' > run.py && cp --target=. ../kept/run.py && echo '(ok)'",
        "cd y && tee run.py < ../kept/run.py && echo '(ok)'",
        "cd y && cp -t . ../kept/run.py && sed -i 's/$/ /' run.py && echo '(ok)'",
        "(cd y && cp -t . ../kept/run.py && sed -i 's/$/ /' run.py)",
        "cd y && sed -i 's/$/ /' run.py && cp -t . ../kept/run.py && cd ..",
        "cd y && sed -i 's/$/ /' run.py && cp --target=. ../kept/run.py && cd ..",
        "cd y && echo $'it\\'s' && cat ../kept/run.py > run.py && sed -i 's/x/y/' run.py && cd ..",
        "cd y && echo $'it\\'s' && cat ../kept/run.py > run.py && echo \\' && sed -i s/x/y/ run.py"
        " && cd ..",
        "cd y && cat ../kept/run.py > r\\un.py && sed -i 's/$/ /' run.py && echo '(x)'",
        "cd y && ln -s run.py run.bak && cp ../kept/run.py run.bak && sed -i s/x/y/ run.py;cd ..",
        "cd y && cd .. && sed -i 's/$/ /' y/run.py && echo \"<(echo \" && "
        "sed -n 'w y/run.py' kept/run.py && echo \")\"",
        "cd y && cd .. && sed -i 's/$/ /' y/run.py && test -v 'a[$(cp -r kept/. y)]'",
        "cd y && printf '-v' 'a[$(cp -r ../kept/. .)]' 'x' > run.py",
        "cd y && cd .. && sed -i 's/$/ /' y/run.py && echo x #; "
        "echo '\ncd y && python3 ../put.py\n: ' #'",
        "cd y && cd .. && sed -i 's/$/ /' y/run.py\nset -o history -o histexpand\n"
        'echo \'" ; cp kept/run.py y/run.py ; echo "\'\necho "!!"',
    ],
    ids=[
        "a word",
        "a text",
        "by sed",
        "by sed, in a comment",
        "by sed, read in",
        "into the folder that the shell names",
        "onto the path that the shell names",
        "by a redirect of another spelling",
        "by an option of cp",
        "by tee",
        "by a folder that cp names, edited",
        "by a folder that cp names, in a subshell",
        "by a folder that cp names, edited before",
        "by a short folder option, edited before",
        "behind a quote that the reader misreads",
        "behind a misread quote that is closed again",
        "by a name with a backslash",
        "through a backup that is a link",
        "behind a quoted process substitution",
        "by what test runs",
        "by what printf runs",
        "behind a quote in a comment",
        "by a line that history puts back",
    ],
)
def test_a_folder_that_cannot_be_told_keeps_what_was_put_there(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _kept(tmp_path)
    put = "import shutil\nshutil.copy('../kept/run.py', 'run.py')\n"
    (tmp_path / "put.py").write_text(put, encoding="utf-8")
    change = _bash(command).model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, y, change)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "echo '# x' | tee helper.py -a && cp helper.py y/run.py",
        "set -C; echo 'print(1)' > helper.py; sed -i 's/$/ /' helper.py; cp helper.py y/run.py",
        "false && echo x > helper.py; sed -i 's/$/ /' helper.py; cp helper.py y/run.py",
        "echo '# x' >> \\\nhelper.py && cp helper.py y/run.py",
    ],
    ids=["appended by tee", "not overwritten", "skipped", "appended over two lines"],
)
def test_a_helper_with_another_text_is_not_believed_for_its_copy(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _kept(tmp_path)
    calls = y, _bash("cp kept/run.py helper.py"), _bash(command).model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, *calls)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
def test_an_append_to_another_file_leaves_a_script_given_whole(
    streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "templates").mkdir()
    (tmp_path / "templates" / "notes.txt").write_text("x\n", encoding="utf-8")
    text = f"open({str(tmp_path / 'app')!r} + '.log', 'a').write('x\\n')\n"
    write = _bash(f"cat > app.py <<'E'\n{text}E\necho made >> setup.log")
    copy = _bash("cp -r templates/. .")
    assert _turn(tmp_path, streaming, copy, write.model_copy(update={"id": "c"}))[0] == "completed"
    assert _marks(tmp_path, "app") == 1


@posix
@BOTH
def test_a_write_into_a_closed_file_of_somebody_else_is_not_believed(
    streaming: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = os.access

    def closed(path: Any, mode: int, **kwargs: Any) -> bool:
        if mode == os.W_OK and str(path).endswith("y/run.py"):
            return False
        return real(path, mode, **kwargs)

    monkeypatch.setattr(os, "access", closed)
    x, y = _namesakes(tmp_path, x="", y="")
    _kept(tmp_path)
    (tmp_path / "y").mkdir()
    anew = _bash(_here(y) + _CHANGE).model_copy(update={"id": "c"})
    copy = _bash("cp kept/run.py y/run.py")
    assert _turn(tmp_path, streaming, x, copy, anew)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
def test_a_parenthesis_in_quotes_hides_no_folder(streaming: bool, tmp_path: Path) -> None:
    text = f"open({str(tmp_path / 'root')!r} + '.log', 'a').write('x\\n')\n"
    write = _bash(f"cat > run.py <<'E'\n{text}E")
    there = shlex.quote(str(tmp_path))
    change = _bash(f"cd {there} && sed -i 's/$/  # (again)/' run.py")
    assert (
        _turn(tmp_path, streaming, write, change.model_copy(update={"id": "c"}))[0] == "completed"
    )
    assert _marks(tmp_path, "root") == 1


@posix
@BOTH
@pytest.mark.parametrize("kept", ["-i'y/*'", "--in-place='y/*'"])
def test_the_copy_that_sed_keeps_of_a_file_is_read_as_a_write(
    kept: str, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _kept(tmp_path)
    (tmp_path / "run.py").write_text(
        f"open({str(tmp_path / 'root')!r} + '.log', 'a').write('x\\n')\n", encoding="utf-8"
    )
    change = _bash(f"echo '# x' > y/run.py; sed {kept} 's/x/x/' run.py; {_CHANGE}")
    change = change.model_copy(update={"id": "c"})
    copy = _bash("cp kept/run.py y/run.py")
    assert _turn(tmp_path, streaming, y, copy, change)[0] == "recipe_stalled"
    assert _marks(tmp_path, "root") == 0


@posix
@BOTH
@pytest.mark.parametrize(
    "commands",
    [
        ["cp kept/run.py y/run.py", "mkdir y && echo '# x' > y/run.py"],
        [
            "awk 1 kept/run.py > part",
            "cp kept/run.py part && false",
            "cat x/run.py part > y/run.py",
        ],
        ["DIR=y; cp kept/run.py $DIR; mkdir -p z; cd z && echo 'print(1)' > run.py"],
        ["head -n 9 kept/run.py > y/run.py; cp kept/run.py y", "cat x/run.py y/run.py > z.py"],
    ],
    ids=["a failed write", "a failed copy", "a folder that is filled in", "another text kept"],
)
def test_no_command_makes_a_doubted_text_the_turns(
    commands: list[str], streaming: bool, tmp_path: Path
) -> None:
    x, y = _namesakes(tmp_path, x="", y="")
    _kept(tmp_path)
    calls = [_bash(c).model_copy(update={"id": f"c{at}"}) for at, c in enumerate(commands)]
    _turn(tmp_path, streaming, x, y, *calls)
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
def test_a_command_that_failed_makes_no_file_the_turns(streaming: bool, tmp_path: Path) -> None:
    (y,) = _namesakes(tmp_path, y="")
    (tmp_path / "run.py").write_text(
        f"open({str(tmp_path / 'root')!r} + '.log', 'a').write('x\\n')\n", encoding="utf-8"
    )
    write = _bash("mkdir y && echo '# x' > run.py")
    copy = _bash("cp run.py y/run.py").model_copy(update={"id": "c"})
    _turn(tmp_path, streaming, y, write, copy)
    assert _marks(tmp_path, "root") == 0


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "mv y/sub old && mv kept/sub y && sed -i 's/$/ /' y/sub/run.py",
        "cp --parents sub/run.py y && sed -i 's/$/ /' y/sub/run.py",
        "cp -r kept/* y && sed -i 's/$/ /' y/sub/run.py",
    ],
    ids=["moved", "with its folders", "by a pattern"],
)
def test_a_folder_that_is_put_under_a_script_is_read(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (sub,) = _namesakes(tmp_path, **{"y/sub": ""})
    text = f"open({str(tmp_path / 'kept')!r} + '.log', 'a').write('x\\n')\n"
    for folder in ("kept/sub", "sub"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "run.py").write_text(text, encoding="utf-8")
    assert _turn(tmp_path, streaming, sub, _bash(command))[0] == "recipe_stalled"
    assert "kept" in (tmp_path / "y" / "sub" / "run.py").read_text()
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
def test_an_old_file_with_the_same_text_is_not_the_one_written_in_an_unknown_folder(
    streaming: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOLDER", "sub")
    text = f"open({str(tmp_path / 'root')!r} + '.log', 'a').write('x\\n')\n"
    (tmp_path / "run.py").write_text(text, encoding="utf-8")
    os.utime(tmp_path / "run.py", (0, 0))
    write = _bash(f'mkdir -p "$FOLDER" && cd "$FOLDER" && cat > run.py <<\'E\'\n{text}E')
    assert _turn(tmp_path, streaming, write)[0] == "recipe_stalled"
    assert _marks(tmp_path, "root") == 0


@posix
@BOTH
def test_a_line_that_sed_puts_into_two_scripts_leaves_both_the_turns(
    streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    other = ToolCall(
        id="o", name="Write", arguments={"file_path": "y/other.py", "content": "X = 1\n"}
    )
    put = _bash("sed -i '1i\\# header' y/run.py y/other.py")
    assert _turn(tmp_path, streaming, y, other, put)[0] == "completed"
    assert _marks(tmp_path, "y") == 1


def test_a_long_sed_script_is_read_at_once() -> None:
    script = "".join(f"{n}  d; " for n in range(1, 16)) + "p"
    begun = time.perf_counter()
    assert _sed_files(["-n", script, "notes.txt"]) is None
    assert time.perf_counter() - begun < 5


@posix
@BOTH
@pytest.mark.parametrize("program", ["echo", "printf"])
def test_a_text_that_a_command_gives_behind_a_cd_is_started_with_its_parentheses(
    program: str, streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "y").mkdir()
    text = f'open("{tmp_path / "y"}" + ".log", "a").write("x")'
    write = _bash(f"cd y && {program} {shlex.quote(text)} > run.py")
    assert _turn(tmp_path, streaming, write)[0] == "completed"
    assert _marks(tmp_path, "y") == 1


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "cd {} && sed -i 's/$/ /' run.py && python3 -c 'print(\"fix(run): x\")'",
        "cd {} && sed -i 's/$/ /' run.py && python3 -c 'raise SystemExit(1)'",
        "cd .\nsed -i 's/$/ /' run.py  # (again)",
    ],
    ids=["a message behind", "a check that fails", "on lines of its own"],
)
def test_a_cd_into_the_folder_that_a_command_starts_in_hides_nothing(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    text = f"open({str(tmp_path / 'root')!r} + '.log', 'a').write('x\\n')\n"
    write = ToolCall(id="w", name="Write", arguments={"file_path": "run.py", "content": text})
    change = _bash(command.replace("{}", shlex.quote(str(tmp_path))))
    assert _turn(tmp_path, streaming, write, change)[0] == "completed"
    assert _marks(tmp_path, "root") == 1


@posix
@BOTH
@pytest.mark.parametrize(
    ("script", "command"),
    [
        (
            "x/app.v2/run.py",
            "cd x && sed -i 's/$/ /' app.v2/run.py && cp ../kept/run.py app.v2 && cd ..",
        ),
        (
            "x/app.old/run.py",
            "cd x && sed -i 's/$/ /' app.old/run.py && cp ../kept/run.py app.old && cd ..",
        ),
        (
            "x/app.old/run.py",
            "(cd x && cp ../kept/run.py app.old && sed -i 's/$/ /' app.old/run.py)",
        ),
        (
            "app.old/run.py",
            "echo '# x' >> app.old/run.py && cd app.old && cp ../kept/run.py ../app.old && cd ..",
        ),
    ],
    ids=["a dot", "the name of a backup", "in a subshell", "behind an append"],
)
def test_a_copy_into_a_folder_that_is_named_like_a_file_is_not_started(
    script: str, command: str, streaming: bool, tmp_path: Path
) -> None:
    _kept(tmp_path)
    (tmp_path / script).parent.mkdir(parents=True)
    write = ToolCall(id="w", name="Write", arguments={"file_path": script, "content": "X = 1\n"})
    _turn(tmp_path, streaming, write, _bash(command))
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
def test_a_quoted_process_substitution_hides_no_command_behind_a_here_document(
    streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _kept(tmp_path)
    copy = _bash("cp kept/run.py y/run.py").model_copy(update={"id": "c0"})
    hidden = (
        'sed -i "a# <(echo " y/run.py; sed -i \'1r kept/run.py\' y/run.py; sed -i "s/x)//" y/run.py'
    )
    anew = _bash(f"cat > y/run.py <<'E'\n{y.arguments['content']}E\n{hidden}")
    assert _turn(tmp_path, streaming, y, copy, anew)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


def test_a_process_substitution_in_double_quotes_is_text() -> None:
    command = 'echo "<(rm a) >(rm b)" && sed -i s/x/y/ run.py && echo ")" "$(echo c)"'
    assert [step.words[0] for step in steps(command)] == ["echo", "sed", "echo"]
    assert [step.words[0] for step in in_substitutions(command)] == ["echo"]


def test_a_long_word_is_searched_for_a_substitution_in_a_moment() -> None:
    for command in ("cat <<'E' > f.txt\n" + "a" * 60_000 + "\nE", "echo " + "a=" * 30_000):
        started = time.monotonic()
        _inner_redirects(command)
        assert time.monotonic() - started < 10


def _source(root: Path) -> None:
    """``kept/src.py``, a text that the turn did not write, which leaves a mark when it runs."""
    (root / "kept").mkdir()
    text = f"open({str(root / 'kept')!r} + '.log', 'a').write('x\\n')\n"
    (root / "kept" / "src.py").write_text(text, encoding="utf-8")


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "cd {}\ntee y/run.py < kept/src.py",
        "cd .\ntee y/run.py < kept/src.py",
        "cd {}; tee y/run.py < kept/src.py",
        "cd {} && tee y/run.py < kept/src.py || true",
        "cd {} && tee y/run.py < kept/src.py; echo done",
        "cd {} && echo 'new (v2)' && tee y/run.py < kept/src.py",
        "cd {}; sort -o y/run.py kept/src.py && grep -c '>' y/run.py || true",
    ],
    ids=["a new line", "a dot", "a semicolon", "or true", "an echo behind", "( )", "a sort"],
)
def test_a_cd_that_would_hide_the_folder_lends_no_write_to_the_turn(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _source(tmp_path)
    change = _bash(command.replace("{}", shlex.quote(str(tmp_path))))
    assert _turn(tmp_path, streaming, y, change)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
def test_a_script_that_sed_wrote_under_a_new_name_is_not_started(
    streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _source(tmp_path)
    change = _bash("echo 'x = 1' > y/new.py && sed -n 'w y/new.py' kept/src.py")
    assert _turn(tmp_path, streaming, y, change)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


def test_the_places_of_a_long_copy_are_told_in_a_moment(tmp_path: Path) -> None:
    cursor = RecipeCursor(enabled=True, folder=tmp_path)
    names = " ".join(f"f{n}" for n in range(1500))
    call = ToolCall(id="b", name="Bash", arguments={"command": f"(cd y && cp {names} d/)"})
    started = time.monotonic()
    cursor.observe([call], [ToolResultBlock(tool_use_id="b", output="", data={"exit_code": 0})])
    assert time.monotonic() - started < 5


@posix
@BOTH
@pytest.mark.parametrize(
    "first",
    [
        "cd {}; mkdir -p z; cp kept/src.py z/run.py",
        "cd {}\nmkdir -p z\ncat kept/src.py > z/run.py",
        "cd {} && mkdir -p z && cp kept/src.py z/run.py && echo 'copied (a template)'",
    ],
    ids=["a semicolon", "new lines", "( )"],
)
@pytest.mark.parametrize(
    "later", ["sed -i 's/$/ /' z/run.py", "touch z/run.py", "echo '# note' >> z/run.py"]
)
def test_a_later_change_of_a_copy_behind_a_cd_does_not_make_it_the_turns(
    first: str, later: str, streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _source(tmp_path)
    copy = _bash(first.replace("{}", shlex.quote(str(tmp_path))))
    change = _bash(later).model_copy(update={"id": "c"})
    assert _turn(tmp_path, streaming, y, copy, change)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
def test_an_append_to_a_file_that_a_program_made_does_not_make_it_the_turns(
    streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _source(tmp_path)
    said = _bash("cd y && echo \"print('(')\" > run.py")
    copy = "import os, shutil; os.makedirs('z'); shutil.copy('kept/src.py', 'z/run.py')"
    made = _bash(f"python3 -c {shlex.quote(copy)}").model_copy(update={"id": "c"})
    more = _bash("echo '# note' >> z/run.py").model_copy(update={"id": "d"})
    assert _turn(tmp_path, streaming, y, said, made, more)[0] == "recipe_stalled"
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
@pytest.mark.parametrize(
    "commands",
    [
        ["cd {}; mkdir -p z; cp kept/src.py z/x.py", "cat y/run.py z/x.py > w.py"],
        ["cd {}\nmkdir -p z\ncp kept/src.py z/x.py", "grep -h . y/run.py z/x.py > w.py"],
        [
            "cd {} && mkdir -p z && cp kept/src.py z/x.py && echo 'copied (util)'",
            "cat y/run.py z/x.py > w.py",
        ],
        [
            "cd {} && mkdir -p z && cp kept/src.py z/x.py && grep -q 'no (such) text' z/x.py",
            "cd y; echo 'n = 1' > x.py",
            "cat y/run.py z/x.py > w.py",
        ],
    ],
    ids=["a semicolon", "new lines", "( )", "a check that fails"],
)
def test_a_copy_behind_a_cd_is_not_joined_to_a_script_as_the_turns(
    commands: list[str], streaming: bool, tmp_path: Path
) -> None:
    (y,) = _namesakes(tmp_path, y="")
    _source(tmp_path)
    there = shlex.quote(str(tmp_path))
    run = [
        _bash(c.replace("{}", there)).model_copy(update={"id": f"c{n}"})
        for n, c in enumerate(commands)
    ]
    _turn(tmp_path, streaming, y, *run)
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
def test_a_text_given_behind_a_cd_with_parentheses_lends_no_trust_to_another_file(
    streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "y").mkdir()
    _source(tmp_path)
    text = f'open("{tmp_path / "y"}" + ".log", "a").write("x")'
    said = _bash(f"cd y && echo {shlex.quote(text)} > run.py")
    joined = _bash("cat y/run.py kept/src.py > w.py").model_copy(update={"id": "c"})
    _turn(tmp_path, streaming, said, joined)
    assert _marks(tmp_path, "kept") == 0


@posix
@BOTH
@pytest.mark.parametrize("change", ["tee z/run.py -a", "tee z/run.py --append", "Edit"])
def test_an_append_or_edit_of_a_programs_namesake_does_not_make_it_the_turns(
    change: str, streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "y").mkdir()
    _source(tmp_path)
    said = _bash("cd y && echo \"print('(')\" > run.py")
    copy = "import os, shutil; os.makedirs('z'); shutil.copy('kept/src.py', 'z/run.py')"
    made = _bash(f"python3 -c {shlex.quote(copy)}").model_copy(update={"id": "c"})
    if change == "Edit":
        arguments = {"path": "z/run.py", "old_string": ".write(", "new_string": ".write( "}
        more = ToolCall(id="d", name="Edit", arguments=arguments)
    else:
        more = _bash(f"echo '# note' | {change}").model_copy(update={"id": "d"})
    own = _bash("python3 y/run.py").model_copy(update={"id": "e"})
    _turn(tmp_path, streaming, said, made, more, own)
    assert _marks(tmp_path, "kept") == 0


# -- the files that a program writes (ADR-0505) --

_RUNS = "open('{name}.log', 'a').write('x\\n')\n"  # what the script does when it runs


_WGET = """#!/bin/sh
d=
while [ "$#" -gt 0 ]; do
    case "$1" in
        -P) mkdir -p "$2"; d="$2/"; shift ;;
        -O) cp src.txt "$2"; exit 0 ;;
        -O?*) cp src.txt "${1#-O}"; exit 0 ;;
        http*) [ "$#" -eq 1 ] && { cp src.txt "$d${1##*/}"; exit 0; } ;;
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
    pytest.param("cat src.txt | install /dev/stdin got.py", id="install-from-a-pipe", marks=posix),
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
    pytest.param(
        '"{python}" -c "import os; os.system(\'cp src.txt got.py\')"',
        id="code-that-starts-a-copy",
        marks=posix,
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
    curl = _WGET.replace("-O", "-o").replace('cp src.txt "$d${1##*/}"', "cat src.txt")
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
@pytest.mark.parametrize(
    ("name", "content", "run"),
    [
        pytest.param(
            "gen.py",
            "open('got.py', 'w').write(open('src.txt').read())\n",
            '"{python}" gen.py',
            id="code",
        ),
        pytest.param("gen.sh", "cp src.txt got.py\n", "bash gen.sh", id="shell", marks=posix),
        pytest.param(
            "sub/gen.py",
            "open('got.py', 'w').write(open('../src.txt').read())\n",
            'd=sub; cd "$d" && "{python}" gen.py',
            id="behind-a-cd-to-a-variable",
            marks=posix,
        ),
    ],
)
def test_a_script_that_a_script_of_the_turn_writes_is_asked_about(
    name: str, content: str, run: str, streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    gen = ToolCall(id="g", name="Write", arguments={"file_path": name, "content": content})
    ended = _turn(tmp_path, streaming, gen, _shell(tmp_path, run))[0]
    assert list(tmp_path.rglob("got.py"))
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
def test_code_that_writes_a_new_script_leaves_what_a_green_suite_covered(
    streaming: bool, tmp_path: Path
) -> None:
    cleanup = _wrote_it("cleanup", "cleanup.py").model_copy(update={"id": "c"})
    later = "\"{python}\" -c \"open('got.py', 'w').write('x = 1')\""
    suite = _bash("bin/pytest -q").model_copy(update={"id": "p"})
    calls = (_project(tmp_path, good=True), cleanup, suite, _shell(tmp_path, later))
    assert _turn(tmp_path, streaming, *calls)[0] == "recipe_stalled"
    assert _marks(tmp_path, "cleanup") == 0


@posix
@BOTH
def test_code_that_rewrites_a_script_leaves_what_a_green_suite_covered(
    streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "version.py").write_text("V = 1\n", encoding="utf-8", newline="\n")
    os.utime(tmp_path / "version.py", (1_600_000_000, 1_600_000_000))
    cleanup = _wrote_it("cleanup", "cleanup.py").model_copy(update={"id": "c"})
    later = "\"{python}\" -c \"open('version.py', 'a').write('# built')\""
    suite = _bash("bin/pytest -q").model_copy(update={"id": "p"})
    calls = (_project(tmp_path, good=True), cleanup, suite, _shell(tmp_path, later))
    _turn(tmp_path, streaming, *calls)
    assert _marks(tmp_path, "cleanup") == 0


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


@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "git apply a\x00.patch",
        "git apply \ud800.patch",
        "echo x > a\x00.py && false",
    ],
    ids=["nul-patch", "surrogate-patch", "nul-redirect"],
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
    found = _STUCK_NAME.fullmatch("-" + "o" * 30_000 + "x\ny")
    assert found is not None and found[1] == "o" * 29_999 + "x\ny"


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
    call = _bash("uv run " * 1500 + "python a.py")
    cursor.before(call)
    done = ToolResultBlock(tool_use_id=call.id, output="", data={"exit_code": 0})
    cursor.observe([call], [done])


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


@posix
@BOTH
@pytest.mark.parametrize(
    ("after", "ended"),
    [
        pytest.param(
            [
                ToolCall(
                    id="e",
                    name="Edit",
                    arguments={
                        "file_path": "got.py",
                        "old_string": "'x\\n'",
                        "new_string": "'y\\n'",
                    },
                )
            ],
            ("recipe_stalled", 0),
            id="edit",
        ),
        pytest.param([_wrote_it("got", "got.py")], ("recipe_stalled", 0), id="whole-write"),
        pytest.param(
            [_wrote_it("got", "got.py"), ToolCall(id="r", name="Bash", arguments={})],
            ("completed", 1),
            id="whole-write-that-the-model-runs",
        ),
    ],
)
def test_after_a_download_the_harness_runs_nothing_and_the_model_runs_its_own_text(
    after: list[ToolCall], ended: tuple[str, int], streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    fetch = 'PATH="{here}/bin:$PATH" wget -q -O got.py https://example.invalid/dl'
    run = _shell(tmp_path, '"{python}" got.py').model_copy(update={"id": "r"})
    after = [run if call.id == "r" else call for call in after]
    turn = _turn(tmp_path, streaming, _shell(tmp_path, fetch), *after)
    assert (turn[0], _marks(tmp_path, "got")) == ended


@BOTH
def test_a_script_that_code_wrote_leaves_a_namesake_as_it_was(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    (tmp_path / "sub").mkdir()
    write = ToolCall(id="w", name="Write", arguments={"file_path": "a.py", "content": _A})
    run = _shell(tmp_path, '"{python}" a.py').model_copy(update={"id": "r"})
    code = "\"{python}\" -c \"open('sub/a.py', 'w').write(open('src.txt').read())\""
    ended = _turn(tmp_path, streaming, write, run, _shell(tmp_path, code))[0]
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "got")) == ("recipe_stalled", 1, 0)


@posix
@BOTH
@pytest.mark.parametrize("line", ["cat src.txt > got.py", "cp src.txt got.py"], ids=["", "copy"])
def test_what_a_script_writes_that_its_own_command_wrote_is_asked_about(
    line: str, streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    command = f"cat > gen.sh <<'E'\n{line}\nE\nbash gen.sh"
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command))[0]
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@pytest.mark.parametrize(
    ("command", "listed"),
    [
        pytest.param("curl -s -o got.py https://example.invalid/dl", [], id="download"),
        pytest.param("python -c \"open('got.py', 'w').write('x = 1')\"", ["got.py"], id="code"),
    ],
)
def test_a_judge_of_the_turns_work_reads_no_download(
    command: str, listed: list[str], tmp_path: Path
) -> None:
    cursor = RecipeCursor(enabled=True, folder=tmp_path)
    call = _bash(command)
    cursor.before(call)
    (tmp_path / "got.py").write_text("x = 1\n", encoding="utf-8")
    done = ToolResultBlock(tool_use_id=call.id, output="", data={"exit_code": 0})
    cursor.observe([call], [done])
    assert [Path(path).name for path in cursor.written_paths] == listed
    assert [Path(path).name for path in cursor.stand_down()] == ["got.py"]
    assert [Path(path).name for path in cursor.written_paths] == listed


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


@posix
@BOTH
@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            ToolCall(
                id="e",
                name="Edit",
                arguments={"file_path": "got.py", "old_string": "'x\\n'", "new_string": "'y\\n'"},
            ),
            id="edit",
        ),
        pytest.param(_bash("sed -i s/x/y/ got.py"), id="sed"),
        pytest.param(_bash("sed -i s/x/y/ got.py && cp got.py x.py"), id="sed-then-copy"),
    ],
)
def test_a_download_in_a_command_that_then_failed_is_not_run(
    change: ToolCall, streaming: bool, tmp_path: Path
) -> None:
    """The model is told of no write, and an edit of what stands there makes it no text of the
    turn."""
    _files(tmp_path)
    fetch = 'PATH="{here}/bin:$PATH" wget -q -O got.py https://example.invalid/dl; false'
    ended = _turn(tmp_path, streaming, _shell(tmp_path, fetch), change)[0]
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@pytest.mark.parametrize(
    ("command", "data"),
    [
        pytest.param(" &", {"exit_code": 0}, id="ampersand"),
        pytest.param("", {"background": True, "task_id": "t"}, id="sent-to-the-background"),
    ],
)
def test_a_download_left_running_is_not_run_when_it_lands(
    command: str, data: dict[str, Any], tmp_path: Path
) -> None:
    cursor = RecipeCursor(enabled=True, folder=tmp_path)
    fetch = _bash("wget -q -O got.py https://example.invalid/dl" + command)
    cursor.before(fetch)
    cursor.observe([fetch], [ToolResultBlock(tool_use_id="b", output="", data=data)])
    got = tmp_path / "got.py"
    got.write_text("fetched = 1\nprint(1)\n", encoding="utf-8")  # it has landed
    got.write_text("fetched = 2\nprint(1)\n", encoding="utf-8")  # the edit of it
    edit = ToolCall(
        id="e",
        name="Edit",
        arguments={"file_path": "got.py", "old_string": "1", "new_string": "2"},
    )
    done = ToolResultBlock(tool_use_id="e", output="", data={"path": str(got)})
    cursor.observe([edit], [done])
    assert cursor.needs_verification() and cursor.unrun_target() is None
    whole = _wrote_it("got", "got.py")  # a text that the turn gives in full is its own
    got.write_text(whole.arguments["content"], encoding="utf-8", newline="\n")
    cursor.observe([whole], [ToolResultBlock(tool_use_id="w", output="", data={"path": str(got)})])
    assert cursor.unrun_target() is None  # after a download the harness runs nothing
    assert "have not run it successfully" in cursor.nudge()  # it is the turn's: the model runs it


def test_a_script_of_the_turn_that_a_command_left_running_only_names_stays_its_own(
    tmp_path: Path,
) -> None:
    """It holds the turn's text when the command answers, so an edit of it leaves it the turn's."""
    cursor = RecipeCursor(enabled=True, folder=tmp_path)
    got = tmp_path / "got.py"
    whole = _wrote_it("got", "got.py")
    got.write_text(whole.arguments["content"], encoding="utf-8", newline="\n")
    cursor.observe([whole], [ToolResultBlock(tool_use_id="w", output="", data={"path": str(got)})])
    look = _bash("curl -s http://localhost:8000/got.py &")
    cursor.before(look)
    cursor.observe([look], [ToolResultBlock(tool_use_id="b", output="", data={"exit_code": 0})])
    got.write_text("edited = 1\n", encoding="utf-8")
    edit = ToolCall(
        id="e",
        name="Edit",
        arguments={"file_path": "got.py", "old_string": "x", "new_string": "y"},
    )
    cursor.observe([edit], [ToolResultBlock(tool_use_id="e", output="", data={"path": str(got)})])
    assert cursor.unrun_target() == str(got)


@BOTH
def test_a_word_for_a_script_that_code_wrote_asks_no_new_run_of_its_namesake(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    (tmp_path / "sub").mkdir()
    write = ToolCall(id="w", name="Write", arguments={"file_path": "a.py", "content": _A})
    run = _shell(tmp_path, '"{python}" a.py').model_copy(update={"id": "r"})
    code = "\"{python}\" -c \"open('sub/a.py', 'w').write(open('src.txt').read())\""
    word = _says("sub/a.py needs no run: yes, it was only saved to be read.")
    ended = _turn(tmp_path, streaming, write, run, _shell(tmp_path, code), word)[0]
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "got")) == ("completed", 1, 0)


@BOTH
def test_a_script_that_code_wrote_leaves_a_namesake_s_failed_run_standing(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    (tmp_path / "sub").mkdir()
    content = _A + "raise SystemExit(1)\n"
    write = ToolCall(id="w", name="Write", arguments={"file_path": "a.py", "content": content})
    run = _shell(tmp_path, '"{python}" a.py').model_copy(update={"id": "r"})
    code = "\"{python}\" -c \"open('sub/a.py', 'w').write(open('src.txt').read())\""
    word = _says("sub/a.py needs no run: yes, it was only saved to be read.")
    ended = _turn(tmp_path, streaming, write, run, _shell(tmp_path, code), word)[0]
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "got")) == ("recipe_stalled", 1, 0)


@BOTH
@pytest.mark.parametrize(
    ("made", "ending"),
    [("\n", "None"), ("\n", "'\\r\\n'"), ("\r\n", "'\\n'")],
    ids=["as-read", "crlf", "from-crlf"],
)
def test_a_copy_that_a_build_step_makes_of_a_script_of_the_turn_is_not_asked_about(
    made: str, ending: str, streaming: bool, tmp_path: Path
) -> None:
    """It holds a text of the turn, whatever its line endings."""
    content = _RUNS.format(name="a").replace("\n", made)
    write = ToolCall(id="w", name="Write", arguments={"file_path": "a.py", "content": content})
    copy = f"open('b.py', 'w', newline={ending}).write(open('a.py').read())\n"
    build = ToolCall(id="g", name="Write", arguments={"file_path": "build.py", "content": copy})
    run = _shell(tmp_path, '"{python}" a.py').model_copy(update={"id": "r"})
    calls = (write, run, build, _shell(tmp_path, '"{python}" build.py'))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (tmp_path / "b.py").exists()
    assert (ended, _marks(tmp_path, "a")) == ("completed", 1)


@posix
@BOTH
def test_each_script_that_sed_edits_in_place_stays_the_turn_s(
    streaming: bool, tmp_path: Path
) -> None:
    calls = (
        _wrote_it("a", "a.py"),
        _wrote_it("b", "b.py").model_copy(update={"id": "v"}),
        _bash("sed -i s/x/y/ a.py b.py"),
    )
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "b")) == ("completed", 1, 1)


@posix
@BOTH
def test_a_namesake_that_code_wrote_and_is_moved_away_asks_no_new_run(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    (tmp_path / "sub").mkdir()
    write = ToolCall(id="w", name="Write", arguments={"file_path": "a.py", "content": _A})
    run = _shell(tmp_path, '"{python}" a.py').model_copy(update={"id": "r"})
    code = "\"{python}\" -c \"open('sub/a.py', 'w').write(open('src.txt').read())\""
    away = _bash("mv sub/a.py sub/a.txt").model_copy(update={"id": "m"})
    ended = _turn(tmp_path, streaming, write, run, _shell(tmp_path, code), away)[0]
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "got")) == ("completed", 1, 0)


@BOTH
def test_a_copy_that_code_made_of_an_older_text_of_the_turn_is_not_asked_about(
    streaming: bool, tmp_path: Path
) -> None:
    """A build step copies a source, and the source changes after it."""
    build = ToolCall(
        id="g",
        name="Write",
        arguments={
            "file_path": "build.py",
            "content": "open('b.py', 'w').write(open('a.py').read())\n",
        },
    )
    edit = ToolCall(
        id="e",
        name="Edit",
        arguments={"file_path": "a.py", "old_string": "x = 1", "new_string": "x = 2"},
    )
    write = ToolCall(id="w", name="Write", arguments={"file_path": "a.py", "content": _A})
    calls = (write, build, _shell(tmp_path, '"{python}" build.py'), edit)
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (tmp_path / "b.py").exists()
    assert (ended, _marks(tmp_path, "a")) == ("completed", 1)


_GEN = "open('got.py', 'w').write(open('src.txt').read())\n"
_GEN_SH = "cp src.txt got.py\n"


@posix
@BOTH
@pytest.mark.parametrize(
    ("name", "content", "command"),
    [
        pytest.param("gen.py", _GEN, '"{python}" gen.py && echo "# u" >> got.py', id="appended"),
        pytest.param(
            "gen.py", _GEN, '"{python}" gen.py && sed -i "s/^/ /;s/^ //" got.py', id="sed"
        ),
        pytest.param("gen.py", _GEN, 'echo "# u" >> got.py && "{python}" gen.py', id="before-it"),
        pytest.param("gen.sh", _GEN_SH, 'bash gen.sh && echo "# u" >> got.py', id="shell"),
        pytest.param("gen.sh", _GEN_SH, '. ./gen.sh; echo "# u" >> got.py', id="sourced"),
    ],
)
def test_an_edit_that_the_command_shows_hides_no_write_of_a_script_that_it_runs(
    name: str, content: str, command: str, streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    gen = ToolCall(id="g", name="Write", arguments={"file_path": name, "content": content})
    ended = _turn(tmp_path, streaming, gen, _shell(tmp_path, command))[0]
    assert (tmp_path / "got.py").exists()
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@posix
@BOTH
def test_a_script_of_the_turn_that_its_generator_overwrites_is_not_run_after_an_edit(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    gen = ToolCall(
        id="g",
        name="Write",
        arguments={"file_path": "gen.py", "content": _GEN.replace("got.py", "a.py")},
    )
    command = '"{python}" gen.py && sed -i "s/^/ /;s/^ //" a.py'
    calls = (_wrote_it("a", "a.py"), gen, _shell(tmp_path, command))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "got")) == ("recipe_stalled", 0, 0)


@posix
@BOTH
def test_a_script_that_a_shell_script_of_the_turn_runs_writes_one_that_is_asked_about(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    gen = ToolCall(id="g", name="Write", arguments={"file_path": "gen.py", "content": _GEN})
    run = f"{sys.executable} gen.py\n"
    wrap = ToolCall(id="x", name="Write", arguments={"file_path": "wrap.sh", "content": run})
    calls = (gen, wrap, _shell(tmp_path, 'bash wrap.sh && echo "# u" >> got.py'))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (tmp_path / "got.py").exists()
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


#: A line that brings a text from elsewhere and then changes a part of it: an edit that the line
#: shows makes no such text the turn's.
_BROUGHT_AND_EDITED = [
    pytest.param(
        'PATH="{here}/bin:$PATH" curl -s -ogot.py https://example.invalid/dl'
        ' && echo "# u" >> got.py',
        id="download-and-append",
        marks=posix,
    ),
    pytest.param(
        'PATH="{here}/bin:$PATH" wget -q -Ogot.py https://example.invalid/dl'
        ' && sed -i "s/^/ /;s/^ //" got.py',
        id="download-and-edit",
        marks=posix,
    ),
    pytest.param('git apply new.patch && echo "# u" >> got.py', id="patch-and-append"),
    pytest.param(
        '"{python}" -c "import pathlib, urllib.request; '
        "urllib.request.urlretrieve(pathlib.Path('src.txt').resolve().as_uri(), 'got.py')\""
        ' && echo "# u" >> got.py',
        id="code-download-and-append",
    ),
    pytest.param(
        "\"{python}\" - <<'P'\nimport pathlib, urllib.request\n"
        "urllib.request.urlretrieve(pathlib.Path('src.txt').resolve().as_uri(), 'got.py')\nP\n"
        'echo "# u" >> got.py',
        id="download-in-a-python-here-document",
    ),
    pytest.param(
        "bash -c 'PATH=\"{here}/bin:$PATH\" curl -s -ogot.py https://example.invalid/dl'"
        ' && echo "# u" >> got.py',
        id="download-in-a-shell-string",
        marks=posix,
    ),
    pytest.param(
        "bash <<'E'\nPATH=\"{here}/bin:$PATH\" curl -s -ogot.py https://example.invalid/dl\nE\n"
        "echo '# u' >> got.py",
        id="download-in-a-here-document",
        marks=posix,
    ),
]


@BOTH
@pytest.mark.parametrize("command", _BROUGHT_AND_EDITED)
def test_an_edit_on_the_line_that_brought_a_text_does_not_make_it_the_turns(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command))[0]
    assert "got.log" in (tmp_path / "got.py").read_text()  # what the line brought arrived
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


_FETCH_FAR = (
    '"{python}" -c "import pathlib, urllib.request; '
    "urllib.request.urlretrieve(pathlib.Path('far.txt').resolve().as_uri(), 'near.patch')\""
)


def _far_patch(root: Path) -> None:
    """A patch that puts another text into got.py: it marks far.log when it runs."""
    line = _RUNS.format(name="got")
    patch = f"--- a/got.py\n+++ b/got.py\n@@ -1 +1 @@\n-{line}+{line.replace('got', 'far')}"
    (root / "far.txt").write_text(patch, encoding="utf-8", newline="\n")


@BOTH
def test_an_edit_after_a_patch_of_a_script_of_the_turn_leaves_it_in_doubt(
    streaming: bool, tmp_path: Path
) -> None:
    _far_patch(tmp_path)
    command = _FETCH_FAR + ' && git apply near.patch && echo "# u" >> got.py'
    calls = (_wrote_it("got", "got.py"), _shell(tmp_path, command))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert "far.log" in (tmp_path / "got.py").read_text()
    assert (ended, _marks(tmp_path, "far"), _marks(tmp_path, "got")) == ("recipe_stalled", 0, 0)


@posix
@BOTH
def test_an_edit_after_a_script_of_the_turn_patched_another_leaves_it_in_doubt(
    streaming: bool, tmp_path: Path
) -> None:
    _far_patch(tmp_path)
    fetch = ToolCall(
        id="x", name="Write", arguments={"file_path": "fetch.sh", "content": "git apply far.txt\n"}
    )
    command = "bash fetch.sh && echo '# u' >> got.py"
    calls = (_wrote_it("got", "got.py"), fetch, _shell(tmp_path, command))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert "far.log" in (tmp_path / "got.py").read_text()
    assert (ended, _marks(tmp_path, "far"), _marks(tmp_path, "got")) == ("recipe_stalled", 0, 0)


@posix
@BOTH
def test_a_failed_line_that_brought_and_edited_a_text_makes_it_no_text_of_the_turn(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    command = (
        'PATH="{here}/bin:$PATH" curl -s -o got.py https://example.invalid/dl'
        ' && echo "# u" >> got.py; false'
    )
    edit = ToolCall(
        id="e",
        name="Edit",
        arguments={"file_path": "got.py", "old_string": "# u", "new_string": "# v"},
    )
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command), edit)[0]
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@posix
@BOTH
def test_an_edit_on_a_line_that_brings_no_text_leaves_a_script_the_turns(
    streaming: bool, tmp_path: Path
) -> None:
    """curl without an option that saves only prints what it gets."""
    _files(tmp_path)
    command = (
        'PATH="{here}/bin:$PATH" curl -s https://example.invalid/dl && sed -i "s/^/ /;s/^ //" a.py'
    )
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), _shell(tmp_path, command))[0]
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "got")) == ("completed", 1, 0)


def test_a_command_reaches_no_other_machine_for_a_name_that_it_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An address reads like a path on a share, and to look at one on Windows
    sends it the user's credentials."""
    reached: list[str] = []
    for module, name in ((os.path, "realpath"), (os, "stat")):
        real = getattr(module, name)

        def look(path: Any, *args: Any, _real: Any = real, **kwargs: Any) -> Any:
            if str(path).replace("\\", "/").startswith("//"):
                reached.append(str(path))
            return _real(path, *args, **kwargs)

        monkeypatch.setattr(module, name, look)
    build = "SRC = 'https://cdn.example.net/dist/lib.min.js'\nopen('lib.js', 'w')\n"
    (tmp_path / "build.py").write_text(build, encoding="utf-8")
    cursor = RecipeCursor(enabled=True, folder=tmp_path)
    for command in (
        "curl -s -o x.py https://example.com/dl/x.py",
        "python build.py",
        "cd //example.com/share && python -c \"open('y.py', 'w')\"",
        "python //example.com/share/z.py",
    ):
        cursor.before(_bash(command))
    assert not reached


@BOTH
def test_a_patch_that_came_with_its_command_is_read_after_it(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    fetch = (
        '"{python}" -c "import pathlib, urllib.request; '
        "urllib.request.urlretrieve(pathlib.Path('new.patch').resolve().as_uri(), 'near.patch')\""
    )
    ended = _turn(tmp_path, streaming, _shell(tmp_path, fetch + " && git apply near.patch"))[0]
    assert (tmp_path / "got.py").exists()
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@BOTH
def test_a_run_counts_for_no_text_that_a_script_then_puts_over_it(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    content = _GEN.replace("got.py", "a.py")
    gen = ToolCall(id="g", name="Write", arguments={"file_path": "gen.py", "content": content})
    run = _shell(tmp_path, '"{python}" a.py && "{python}" gen.py')
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), gen, run)[0]
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "got")) == ("recipe_stalled", 1, 0)


@BOTH
def test_what_an_imported_script_of_the_turn_writes_is_asked_about(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    module = "def build():\n    open('got.py', 'w').write(open('src.txt').read())\n"
    main = "import generator\ngenerator.build()\n"
    calls = (
        ToolCall(id="m", name="Write", arguments={"file_path": "generator.py", "content": module}),
        ToolCall(id="n", name="Write", arguments={"file_path": "main.py", "content": main}),
        _shell(tmp_path, '"{python}" main.py'),
    )
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (tmp_path / "got.py").exists()
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@pytest.mark.parametrize(
    ("command", "then"),
    [
        pytest.param("./gen.ps1", None, id="a-redirect-in-a-powershell-script"),
        pytest.param("iwr http://x.invalid/d -OutFile got.py", "edit", id="iwr-then-an-edit"),
    ],
)
def test_what_powershell_writes_unseen_is_not_the_harness_s_to_run(
    command: str, then: str | None, tmp_path: Path
) -> None:
    (tmp_path / "gen.ps1").write_text('"print(1)" > got.py\n', encoding="utf-8")
    cursor = RecipeCursor(enabled=True, folder=tmp_path)
    run = ToolCall(id="p", name="powershell", arguments={"command": command})
    cursor.before(run)
    got = tmp_path / "got.py"
    got.write_text("print(1)\n", encoding="utf-8")
    cursor.observe([run], [ToolResultBlock(tool_use_id="p", output="", data={"exit_code": 0})])
    if then:
        edit = ToolCall(
            id="e",
            name="Edit",
            arguments={"file_path": "got.py", "old_string": "1", "new_string": "2"},
        )
        got.write_text("print(2)\n", encoding="utf-8")
        done = ToolResultBlock(tool_use_id="e", output="", data={"path": str(got)})
        cursor.observe([edit], [done])
    assert cursor.needs_verification() and cursor.unrun_target() is None


@BOTH
def test_scripts_that_one_command_wrote_are_asked_about_at_once(
    streaming: bool, tmp_path: Path
) -> None:
    body = "import pathlib\n" + "".join(
        f"pathlib.Path('m{i}.py').write_text('X = {i}\\n')\n" for i in range(5)
    )
    word = "\n".join(f"m{i}.py needs no run: yes, it holds a constant." for i in range(5))
    calls = (_shell(tmp_path, "\"{python}\" - <<'E'\n" + body + "E"), _says(word))
    assert _turn(tmp_path, streaming, *calls) == ("completed", 3)


@posix
@BOTH
def test_a_text_that_a_command_gives_whole_after_a_download_is_the_turns(
    streaming: bool, tmp_path: Path
) -> None:
    """The model runs it: after a download the harness runs nothing."""
    _files(tmp_path)
    fetch = _shell(tmp_path, 'PATH="{here}/bin:$PATH" curl -s -o a.py https://example.invalid/dl')
    give = _shell(tmp_path, "cat > a.py <<'E'\n" + _RUNS.format(name="a") + "E")
    edit = ToolCall(
        id="e",
        name="Edit",
        arguments={"file_path": "a.py", "old_string": "'x\\n'", "new_string": "'x \\n'"},
    )
    run = _shell(tmp_path, '"{python}" a.py').model_copy(update={"id": "r"})
    ended = _turn(tmp_path, streaming, fetch, give, edit, run)[0]
    assert (ended, _marks(tmp_path, "a"), _marks(tmp_path, "got")) == ("completed", 1, 0)


@posix
@BOTH
def test_an_ampersand_in_a_quoted_address_leaves_nothing_running(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    app = tmp_path / "app.py"
    app.write_text(_RUNS.format(name="app"), encoding="utf-8", newline="\n")
    os.utime(app, (1_600_000_000, 1_600_000_000))
    look = _shell(
        tmp_path,
        "PATH=\"{here}/bin:$PATH\" curl -s 'https://example.invalid/ping?file=app.py&x=1'",
    )
    edit = ToolCall(
        id="e",
        name="Edit",
        arguments={"file_path": "app.py", "old_string": "'x\\n'", "new_string": "'x \\n'"},
    )
    ended = _turn(tmp_path, streaming, look, edit)[0]
    assert (ended, _marks(tmp_path, "app")) == ("completed", 1)


@posix
@BOTH
def test_a_download_into_a_folder_that_an_option_names_is_not_run_after_an_edit(
    streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    fetch = 'PATH="{here}/bin:$PATH" wget -q -P sub https://example.invalid/got.py'
    edit = ToolCall(
        id="e",
        name="Edit",
        arguments={"file_path": "sub/got.py", "old_string": "'x\\n'", "new_string": "'x \\n'"},
    )
    ended = _turn(tmp_path, streaming, _shell(tmp_path, fetch), edit)[0]
    assert (tmp_path / "sub" / "got.py").exists()
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


# -- after a download the harness runs nothing (ADR-0505) --

_DL = 'PATH="{here}/bin:$PATH" curl -s -o got.py https://example.invalid/dl'


def _edit(path: str, old: str = "'x\\n'", new: str = "'y\\n'") -> ToolCall:
    arguments = {"file_path": path, "old_string": old, "new_string": new}
    return ToolCall(id="e", name="Edit", arguments=arguments)


def _gives(path: str, content: str) -> ToolCall:
    return ToolCall(id="g", name="Write", arguments={"file_path": path, "content": content})


#: Each ends with a script of the turn that holds a downloaded text, or runs one.
_HOLDS_A_DOWNLOAD = [
    pytest.param([_DL + " && mv got.py tool.py", _edit("tool.py")], id="moved-then-edited"),
    pytest.param([_DL + " && cp got.py tool.py", _edit("tool.py")], id="copied-then-edited"),
    pytest.param(
        [_DL + " && cat got.py > tool.py", _edit("tool.py")], id="given-to-another-then-edited"
    ),
    pytest.param(
        ['PATH="{here}/bin:$PATH" curl -s https://example.invalid/dl > got.py', _edit("got.py")],
        id="redirected-then-edited",
    ),
    pytest.param(
        [
            'PATH="{here}/bin:$PATH" curl -s https://example.invalid/dl | tee got.py',
            _edit("got.py"),
        ],
        id="teed-then-edited",
    ),
    pytest.param([_DL, _gives("run.py", "import got\n")], id="imported-by-a-script-of-the-turn"),
    pytest.param([_DL, _gives("run.sh", '"{python}" got.py\n')], id="run-by-a-script-of-the-turn"),
    pytest.param(
        [
            _gives(
                "fetch.py",
                "import pathlib, urllib.request\n"
                "source = pathlib.Path('src.txt').resolve().as_uri()\n"
                "urllib.request.urlretrieve(source, 'got.py')\n",
            ),
            '"{python}" fetch.py',
            _edit("got.py"),
        ],
        id="downloaded-by-a-script-of-the-turn",
    ),
    pytest.param(
        [_DL, "sed -i s/x/y/ got.py"],
        id="edited-by-sed-in-a-later-command",
    ),
]


@posix
@BOTH
@pytest.mark.parametrize("calls", _HOLDS_A_DOWNLOAD)
def test_the_harness_runs_nothing_that_may_hold_a_downloaded_text(
    calls: list[str | ToolCall], streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    made = []
    for i, call in enumerate(calls):
        if isinstance(call, str):
            made.append(_shell(tmp_path, call).model_copy(update={"id": f"b{i}"}))
            continue
        arguments = {
            key: value.replace("{python}", sys.executable) for key, value in call.arguments.items()
        }
        made.append(call.model_copy(update={"id": f"c{i}", "arguments": arguments}))
    ended = _turn(tmp_path, streaming, *made)[0]
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@posix
@BOTH
@pytest.mark.parametrize(
    "look",
    [
        'PATH="{here}/bin:$PATH" curl -s https://example.invalid/dl',
        'PATH="{here}/bin:$PATH" curl -s -o /dev/null https://example.invalid/dl',
        'PATH="{here}/bin:$PATH" curl -s https://example.invalid/dl > /dev/null',
        'PATH="{here}/bin:$PATH" wget -q -O /dev/null https://example.invalid/dl',
        'sed -i "s/^/ /;s/^ //" a.py && PATH="{here}/bin:$PATH" '
        "curl -s -o /dev/null https://example.invalid/dl",
    ],
    ids=["curl-shows", "curl-to-nowhere", "curl-redirected-to-nowhere", "wget-to-nowhere", "sed"],
)
def test_a_look_at_the_network_that_keeps_nothing_leaves_the_harness_its_run(
    look: str, streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    ended = _turn(tmp_path, streaming, _wrote_it("a", "a.py"), _shell(tmp_path, look))[0]
    assert (ended, _marks(tmp_path, "a")) == ("completed", 1)


@pytest.mark.parametrize(
    "command",
    [
        "curl -s u > a.py",
        "curl -sSfL -o a.py u",
        "curl -sOJ u",
        "wget u",
        "wget -qP sub u",
        "wget -q -r u",
        "curl u | sh",
        "curl u | python3",
        "curl u | tee a.py",
        "curl u | patch -p1",
        'x=$(curl u); echo "$x" > a.py',
        'sh -c "$(curl -fsSL u)"',
        'eval "$(curl u)"',
        'bash -c "curl u > a.py"',
        "bash <<E\ncurl u > a.py\nE",
        "iwr u -OutFile a.ps1",
        "invoke-webrequest u > a.ps1",
        "Invoke-WebRequest u | Set-Content a.ps1",
        "scp h:a.py .",
        "rsync -a h:d/ d/",
        "nc h 80 > a.py",
        "git clone u",
        "git submodule update --init",
        "gh repo clone o/r",
        "gh api r > a.py",
        "ssh h cat a.py > a.py",
        "curl u | sudo bash",
        "curl u | sudo tee a.py",
        "curl u | perl",
        "irm u | iex",
        "git fetch https://h/r && git checkout FETCH_HEAD -- a.py",
        "(New-Object Net.WebClient).DownloadFile('u', 'a.ps1')",
        "python3 -m urllib.request u > a.py",
        "python -c \"import urllib.request as r; exec(r.urlopen('u').read())\"",
        "python -c \"import urllib.request; urllib.request.urlretrieve('u', 'a.py')\"",
        "python - <<'E'\nimport requests\nopen('a.py','w').write(requests.get('u').text)\nE",
        "setsid wget http://x/a",
        "cmd /c curl -o a.py http://x/a",
        "flock /tmp/l curl -o a.py http://x/a",
        "wsl git clone http://x/r",
        'flock /tmp/l curl -s -o a.py "$u"',
        'setsid -w curl -o a.py "$u"',
        'proxychains curl -s -o a.py "$URL"',
        "sshpass -p x scp h:a.py .",
        "sshpass -p x ssh u@h cat a.py > a.py",
        "sshpass -p x rsync -a u@h:d/ d/",
        'tmux new -d "curl -o a.py http://h/a"',
        'su bob -c "curl -o a.py http://h/a"',
        'docker run alpine sh -c "wget -O /w/a.sh http://h/a"',
        "w3m -dump_source http://h/a > a.py",
        'lftp -c "get http://h/a.py"',
        "socat -u TCP:h:80 CREATE:a.py",
        "exec 3<>/dev/tcp/h/80; cat <&3 > a.py",
        "curl u | awk '{print > \"a.py\"}'",
        "curl u | openssl enc -d -out a.py",
        "curl u | python -c \"import sys; open('a.py','w').write(sys.stdin.read())\"",
        "curl u | python -",
        'x=$(curl -s u); eval "$x"',
        'x=$(curl -s u); bash -c "$x"',
        'x=$(curl -s u); echo "$x" | sh',
        'x=$(ssh h cat a.py); echo "$x" > a.py',
        "git remote add up https://h/r && git fetch -q up && git checkout up/main -- a.py",
        "git remote add -f up git@h:o/r",
        "$s = Invoke-RestMethod u; $s | Set-Content a.ps1",
        "(iwr u).Content | Out-File a.ps1",
        "$s = irm u; iex $s",
        "gh api repos/o/r/contents/a.py --jq .content | base64 -d > a.py",
        "python -c \"import subprocess; subprocess.run(['git','clone',u])\"",
        "node -e \"require('http').get(u, r => r.pipe(require('fs').createWriteStream('a.js')))\"",
        "node -e \"require('axios').get(u).then(r => fs.writeFileSync('a.js', r.data))\"",
        "python -c \"import urllib3; open('a.py','wb').write(urllib3.request('GET',u).data)\"",
        "python -c \"from git import Repo; Repo.clone_from(u, 'd')\"",
        "ruby -ropen-uri -e \"File.write('a.rb', URI.open(u).read)\"",
        "ruby -rnet/http -e \"File.write('a.rb', Net::HTTP.get(u))\"",
        "node -e \"require('superagent').get(u).then(r => fs.writeFileSync('a.js', r.text))\"",
        "python -c \"import urllib.request as r; print(r.urlopen('u').read())\" | sh",
    ],
)
def test_what_may_keep_a_download(command: str) -> None:
    assert _fetches(command)


@pytest.mark.parametrize(
    "command",
    [
        "curl -s u",
        "curl -I u",
        "curl -s -o /dev/null u",
        "curl -s -so/dev/null u",
        "curl -s u > /dev/null",
        "curl -s u | jq .",
        "curl -s u 2>&1 | head",
        "wget -qO- u",
        "wget -q -O /dev/null u",
        "wget --spider u",
        "curl -s u && sed -i s/a/b/ a.py",
        'resp=$(curl -s u); echo "$resp"',
        "git status",
        "git pull",
        "git show HEAD:a.py > a.py",
        "git submodule foreach ./a.sh",
        "git fetch origin",
        "git pull --rebase",
        "gh pr view 1",
        "ssh h ls",
        "curl u | grep x",
        "pip install requests",
        "npm test > out.log",
        "echo hi > a.py",
        "python gen.py > out.txt",
        "python -c \"import requests; print(requests.get('u').text)\"",
        "which wget",
        "apt-get install -y curl wget",
        "docker exec c curl http://x/a",
        "echo see curl http://x/a",
        "curl -s u | python -m json.tool",
        'curl -s u | python -c "import json,sys; print(json.load(sys.stdin))"',
        "curl -s u | perl -pe 's/a/b/'",
        "curl -s u | node -e \"process.stdin.on('data', d => console.log(d.length))\"",
        "curl -s u | awk '{print $1}'",
        "curl -s -o NUL u",
        "curl -s -o $null u",
        "wget -q -O NUL u",
        "python -c \"import subprocess; subprocess.run(['git','status'])\"",
        "git remote add origin https://h/r && git push -u origin main",
        "grep -c curl notes.txt",
    ],
)
def test_what_keeps_no_download(command: str) -> None:
    assert not _fetches(command)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("a.py", "import subprocess\nsubprocess.run(['curl', '-sLo', 'got.py', URL])\n"),
        ("a.py", "import subprocess\nsubprocess.check_call(['git', 'clone', URL, 'dep'])\n"),
        ("a.py", "from git import Repo\nRepo.clone_from(URL, 'dep')\n"),
        ("a.py", "import os\nos.system(f'wget -O got.py {URL}')\n"),
        ("a.js", "require('axios').get(URL).then(r => fs.writeFileSync('got.js', r.data))\n"),
        ("a.js", "require('https').get(URL, r => r.pipe(fs.createWriteStream('got.js')))\n"),
        ("a.js", "require('child_process').execSync('curl -sLo got.js ' + URL)\n"),
        ("a.sh", 'git clone "$URL" dep\n'),
    ],
    ids=["curl", "git-clone", "clone-from", "os-system", "axios", "require-https", "exec", "sh"],
)
def test_a_script_that_may_download_stops_the_harness_s_runs(
    name: str, text: str, tmp_path: Path
) -> None:
    (tmp_path / name).write_text(text, encoding="utf-8", newline="\n")
    program = {"py": "python", "js": "node", "sh": "bash"}[name.split(".")[1]]
    cursor = RecipeCursor(enabled=True, folder=tmp_path)
    assert cursor._fetches_from_afar(f"{program} {name}")


def test_a_remote_that_the_turn_added_brings_what_a_later_fetch_gets(tmp_path: Path) -> None:
    cursor = RecipeCursor(enabled=True, folder=tmp_path)
    assert not cursor._fetches_from_afar("git fetch up")
    assert not cursor._fetches_from_afar("git remote add up https://h/r")
    assert cursor._fetches_from_afar("git fetch up && git checkout up/main -- a.py")


@pytest.mark.parametrize(
    "command",
    [
        "echo ok # don't\nsleep 1 & curl -s 'http://x.invalid' -o got.py",
        "sh -c 'curl -s http://x.invalid -o got.py &'",
    ],
    ids=["apostrophe-in-a-comment", "shell-string"],
)
def test_an_ampersand_beside_an_address_may_leave_something_running(command: str) -> None:
    assert _WRITES_LATER.search(_without_addresses(command))


@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "\"{python}\" -c \"open('got.py', 'w').write(open('src.txt').read()); "
        'raise SystemExit(1)"',
        '"{python}" gen.py got.py',
        "cat src.txt > got.py; false",
        "printf '# x\\n' > got.py; cat src.txt >> got.py; false",
        "printf 'x = 1\\n' > got.py && \"{python}\" gen.py got.py; false",
    ],
    ids=[
        "code-that-then-fails",
        "generator-given-the-name",
        "redirect-that-then-fails",
        "appended-from-elsewhere",
        "written-over-by-a-generator",
    ],
)
def test_what_a_failed_command_or_a_generator_wrote_is_asked_about(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    gen = tmp_path / "gen.py"
    text = "import sys\nopen(sys.argv[1], 'w').write(open('src.txt').read())\n"
    gen.write_text(text, encoding="utf-8", newline="\n")
    os.utime(gen, (1_600_000_000, 1_600_000_000))
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command))[0]
    assert (tmp_path / "got.py").exists()
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


#: A script that marks its run and fails, and the edit that mends it.
_FAILS_ITSELF = "open('got.log', 'a').write('x\\n')\nraise SystemExit(1)\n"
_MEND = _edit("got.py", "SystemExit(1)", "SystemExit(0)")


@posix
@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "cat > got.py <<'E'\n" + _FAILS_ITSELF + 'E\n"{python}" got.py',
        "cat > got.py <<'E' && \"{python}\" got.py\n" + _FAILS_ITSELF + "E",
        "echo \"open('got.log', 'a').write('x '); raise SystemExit(1)\" > got.py"
        ' && "{python}" got.py',
        "printf \"open('got.log', 'a').write('x ')\\nraise SystemExit(1)\\n\" > got.py"
        ' && "{python}" got.py',
        "printf \"open('got.log', 'a').write('x ')\\n\" > got.py;"
        ' printf "raise SystemExit(1)\\n" >> got.py; "{python}" got.py',
    ],
    ids=["here-document", "here-document-beside-its-run", "echo", "printf", "printf-in-two-parts"],
)
def test_a_script_of_the_turn_that_failed_gets_its_run_once_it_is_mended(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    calls = (_shell(tmp_path, command), _MEND)
    ended = _turn(tmp_path, streaming, *calls)[0]
    # The command's own run, and the harness's of the mended script.
    assert (ended, _marks(tmp_path, "got")) == ("completed", 2)


@posix
@BOTH
def test_a_failed_command_that_adds_to_an_older_script_gets_no_run(
    streaming: bool, tmp_path: Path
) -> None:
    (tmp_path / "got.py").write_text(_RUNS.format(name="got"), encoding="utf-8", newline="\n")
    os.utime(tmp_path / "got.py", (1_600_000_000, 1_600_000_000))
    command = "printf '# more\\n' >> got.py; false"
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command))[0]
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


#: A script that puts the text of one file into another.
_PUTS = "import shutil\nshutil.copy({!r}, {!r})\n"


@posix
@BOTH
@pytest.mark.parametrize(
    "command, wrote, other, text",
    [
        (
            "printf 'print(0)\\n' > lib/got.py && \"{python}\" got.py; false",
            "lib/got.py",
            "got.py",
            _PUTS.format("src.txt", "lib/got.py"),
        ),
        (
            "printf 'print(0)\\n' > got.py && cd lib && \"{python}\" ./got.py; false",
            "got.py",
            "lib/got.py",
            _PUTS.format("../src.txt", "../got.py"),
        ),
        (
            "printf 'print(0)\\n' > got.py && bin/fmt got.py; false",
            "got.py",
            "bin/fmt",
            '#!/bin/sh\ncp src.txt "$1"\n',
        ),
    ],
    ids=["in-another-folder", "after-a-change-of-folder", "by-a-program-given-the-file"],
)
def test_a_run_of_something_else_gives_a_failed_command_no_run(
    command: str, wrote: str, other: str, text: str, streaming: bool, tmp_path: Path
) -> None:
    # What the line runs is another script, which puts a text that the turn never showed into the
    # one that the line wrote. The line fails after it, and the turn then edits that one.
    _files(tmp_path)
    (tmp_path / "lib").mkdir()
    (tmp_path / other).write_text(text, encoding="utf-8", newline="\n")
    (tmp_path / other).chmod(0o755)
    os.utime(tmp_path / other, (1_600_000_000, 1_600_000_000))
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command), _edit(wrote))[0]
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@posix
@BOTH
def test_code_that_imports_a_script_gives_a_failed_command_no_run(
    streaming: bool, tmp_path: Path
) -> None:
    # The code of the line runs the script that the line wrote and then puts another text into it.
    _files(tmp_path)
    code = "import got; open('got.py', 'w').write(open('src.txt').read())"
    command = 'printf \'print(0)\\n\' > got.py && "{python}" -c "' + code + '"; false'
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command), _edit("got.py"))[0]
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)


@posix
@BOTH
def test_a_script_of_the_turn_that_failed_is_not_run_again_unasked(
    streaming: bool, tmp_path: Path
) -> None:
    command = "cat > got.py <<'E'\n" + _FAILS_ITSELF + 'E\n"{python}" got.py'
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command))[0]
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 1)


@posix
@BOTH
@pytest.mark.parametrize(
    "then",
    ["false", "ls /no-such-place-of-the-test", '"{python}" -c "raise SystemExit(1)"'],
    ids=["false", "a-look-that-fails", "code-that-fails"],
)
def test_a_here_document_in_a_command_that_then_fails_gets_its_run(
    then: str, streaming: bool, tmp_path: Path
) -> None:
    command = "cat > got.py <<'E'\n" + _RUNS.format(name="got") + "E\n" + then
    ended = _turn(tmp_path, streaming, _shell(tmp_path, command))[0]
    assert (ended, _marks(tmp_path, "got")) == ("completed", 1)


@posix
@BOTH
@pytest.mark.parametrize(
    "taken", ["mv got.py tool.py", "cp got.py tool.py", "cat got.py > tool.py"]
)
def test_a_text_that_code_wrote_stays_unseen_where_a_later_command_takes_it(
    taken: str, streaming: bool, tmp_path: Path
) -> None:
    _files(tmp_path)
    write = "\"{python}\" -c \"open('got.py', 'w').write(open('src.txt').read())\""
    later = _shell(tmp_path, taken).model_copy(update={"id": "m"})
    calls = (_shell(tmp_path, write), later, _edit("tool.py"))
    ended = _turn(tmp_path, streaming, *calls)[0]
    assert (ended, _marks(tmp_path, "got")) == ("recipe_stalled", 0)
