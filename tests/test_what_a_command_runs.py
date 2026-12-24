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
import time
from pathlib import Path
from typing import Any

import pytest

from zakcode.agent import recipe
from zakcode.agent.loop import AgentLoop
from zakcode.agent.recipe import (
    _LEFT_OUT,
    RecipeCursor,
    _executed_targets,
    _names_in,
    _runs_test_suite,
    _shell_write_targets,
    _suite_run_is_green,
    _suite_run_is_scoped,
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
        ("echo $(a; b) `c | d` <(e)", ["echo $(a; b) `c | d` <(e)"], ["a", "b", "c", "d", "e"]),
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
        ("time (a; b) && c", ["b", "c"], ["a"]),
        ("time { a; } && time for i in 1 2; do b; done", ["a"], ["b"]),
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
        ("pwsh <<E\na\nE", ["pwsh"], ["a"]),  # does it read that?
        ("a && false || b", ["b"], ["a", "false"]),
        ("false || a || exit 1", ["a"], ["false", "exit 1"]),
        # what stands in front
        ("X=1 Y='a b' Z=\"$(c; d)\" a", ["a"], ["c", "d"]),
        ("x=$(a; b)", ["b"], ["a"]),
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
        ("while read x; do a; done < in.txt && b", ["b"], ["read x", "a"]),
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
def test_the_exit_status_speaks_for_no_more_than_in_a_real_shell(tmp_path: Path) -> None:
    """120 lines, each with every way its commands can end: one that is called proven has run and
    ended with 0 whenever the line did. The other way round too, but for what the reader says it
    leaves out: conditions, and ``set -e`` in a group."""
    lines = [_Lines(seed).line() for seed in range(120)]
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
            script.append(f'LOG="{log}"; {told}; (eval "$LINE") > /dev/null 2>&1; echo $?')
            plays.append((number, dict(zip(used, ends, strict=True)), log))
    (tmp_path / "all.sh").write_text("\n".join(script), encoding="utf-8")
    ran = subprocess.run(["bash", tmp_path / "all.sh"], capture_output=True, text=True, timeout=120)
    codes = ran.stdout.split()
    assert len(codes) == len(plays) > 700
    always: dict[int, set[int]] = {}  # what had ended with 0 in each play that did
    for (number, ends, log), code in zip(plays, codes, strict=True):
        assert code != "2", lines[number]  # bash cannot read it
        if code == "0":
            text = log.read_text(encoding="utf-8") if log.exists() else ""
            ended = {name for name, end in ends.items() if end == "0" and str(name) in text}
            always[number] = always.get(number, ended) & ended
    assert len(always) > 100
    for number, ended in always.items():
        found = [step for step in steps(lines[number]) if step.words[0].startswith("t")]
        proven = {
            int(step.words[0][1]) for step in found if step.words[0] != "true" and step.proven
        }
        assert proven <= ended, lines[number]
        left_out = "\nthen " in lines[number] or re.search(r"\bset -e|bash -e", lines[number])
        assert proven == ended or left_out, lines[number]


@pytest.mark.parametrize(
    ("line", "folders"),
    [
        ("t; cd a; t", ["", "a"]),
        ("cd a && t; t", ["a", "a"]),
        ("cd ./a/b/.. && t && cd . && t && cd .. && t", ["a", "a", ""]),
        ("cd /x; cd a && t", ["/x/a"]),
        ("mkdir -p a && cd a && t; t", ["a", "a"]),
        ("(cd a && t); t", ["a", ""]),
        ("{ cd a; t; } && t", ["a", "a"]),
        ("cd a | t; t", ["", ""]),
        ("cd a & t", [""]),
        ("x=$(cd a; t); t", ["a", ""]),
        ("bash -c 'cd a; t'; t", ["a", ""]),
        ("cd a || exit 1; t", ["a"]),
        ("cd a || t", [""]),
        ("f() { cd a; }; t", [""]),
        ("for x in 1 2; do cd a; t; cd ..; done; t", ["a", ""]),
        # Nobody knows where these are.
        ('cd "$X"; t', [None]),
        ("cd; t", [None]),
        ("cd -; t", [None]),
        ("t && cd a; t", ["", None]),
        ("t && cd a && t || t; t", ["", "a", None, None]),
        ("{ cd a; t; } || t", ["a", None]),
        ("if t; then cd a; fi; t", ["", None]),
        ("for x in 1 2; do cd a; t; done; t", [None, None]),
    ],
)
def test_a_command_runs_where_each_cd_before_it_leads(line: str, folders: list[str | None]) -> None:
    assert [step.folder for step in steps(line) if step.words == ["t"]] == folders


class _Walks(_Lines):
    """Such lines that change the folder as well. Each folder that they name is there."""

    def _simple(self) -> str:
        if self.random.random() < 0.55:
            return super()._simple()
        folder = self.random.choice(["a", "b", "./a", "a/b", ".", "a/..", '"b"', "b/", "~/a", "~"])
        return self.random.choice([f"cd {folder}"] * 4 + ["pushd a > log", "mkdir -p a", "true"])


@posix
def test_no_command_runs_elsewhere_than_the_reader_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """80 lines with every way their commands can end. None is no answer, so never a wrong one."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for folder in itertools.product("ab", repeat=6):
        tmp_path.joinpath("home", *folder).mkdir(parents=True, exist_ok=True)
    lines = [_Walks(seed).line() for seed in range(80)]
    script = ['r() { echo "$1 $PWD" >> "$LOG"; eval "return \\$S$1"; }']
    script += [f"t{i}() {{ r {i}; }}" for i in range(1, 5)]
    script += ["export LOG S1 S2 S3 S4; export -f r t1 t2 t3 t4"]
    plays = []
    for number, line in enumerate(lines):
        (tmp_path / f"{number}.line").write_text(line, encoding="utf-8")
        script.append(f'LINE=$(cat "{tmp_path}/{number}.line")')
        for ends in itertools.product("01", repeat=4):
            log = tmp_path / f"{len(plays)}.log"
            told = " ".join(f"S{name}={end}" for name, end in enumerate(ends, 1))
            script.append(f'LOG="{log}"; {told}; (cd ~; eval "$LINE"; wait) > /dev/null 2>&1')
            plays.append((number, log))
    (tmp_path / "all.sh").write_text("\n".join(script), encoding="utf-8")
    subprocess.run(["bash", tmp_path / "all.sh"], timeout=120)
    home, seen, said = os.environ["HOME"], 0, 0
    for number, log in plays:
        ran = [line.split(" ", 1) for line in log.read_text().splitlines()] if log.exists() else []
        for name, where in ran:
            folders = {s.folder for s in steps(lines[number]) if s.words[0] == f"t{name}"}
            there = {os.path.normpath(os.path.join(home, f)) for f in folders if f is not None}
            seen, said = seen + 1, said + (None not in folders)
            assert None in folders or where in there, lines[number]
    assert seen > 1000
    assert said / seen > 0.8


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
        ("echo a.sh; ls | xargs bash", True),
        ("xargs env <<E\n./a.sh\nE", True),
        ("echo ./a.sh | pwsh", True),
        ("mkdir s && cd s && echo ./a.sh | bash", True),
        ("cat <<E | bash\nfor f in ./a.sh; do $f; done\nE", True),
        ("cat > b <<E\nfor f in ./a.sh; do $f; done\nE\nbash b", True),
        ("cat > b <<E\nX=./a.sh\n$X\nE\nbash b", True),
        ("X=a.sh; bash -eo pipefail $X", True),
        ("cat > b <<E\nX=./a.sh\ncat $X\nE\nbash b", False),
        ("cat > b <<E\nfor f in ./a.sh; do $f; done\nE\nls | xargs env", False),
        ('cat > b <<E\n#!/usr/bin/env python3\n"""\n./a.sh\n"""\nE\nchmod +x b && ./b', False),
        ("cat > b.sh <<E\nbash a.sh\nE\nchmod +x b.sh", False),
        ("cat > b.sh <<E\nbash a.sh\nE\nbash -n b.sh", False),
        ("cat > b.sh <<E\nbash a.sh\nE\nbash c.sh", False),
        ("cat > b.sh <<E\ncat ./a.sh\nE\nbash b.sh", False),
        ("cat > README.md <<E\nbash a.sh\nE\necho b.sh", False),
        ("echo bash a.sh; node --x b", False),
    ],
)
def test_a_script_may_have_run_where_no_word_says_so(
    command: str, may: bool, tmp_path: Path
) -> None:
    cursor = _after(command, tmp_path)
    assert (cursor.already_ran("a.sh"), cursor.verified) == (may, False)


@pytest.mark.parametrize(
    "command",
    [
        "echo ./a.sh > b; sh < b",
        "echo ./a.sh > bin/b && sh bin/b",
        "echo ./a.sh > b && sh -e b",
        "echo ./a.sh > b && bash -eo pipefail b",
        "echo ./a.sh > b && bash +O extglob b",
        "echo ./a.sh > b.txt && . ./b.txt",
        "mkdir s; cd s; echo ../a.sh | bash",
        "tee b.sh <<E; sh b.sh\n./a.sh\nE",
        "cat > b.sh <<E\nset -e\nbash a.sh\nE\nchmod +x b.sh && ./b.sh",
    ],
)
def test_what_a_command_writes_and_runs_shows_the_run(command: str, tmp_path: Path) -> None:
    assert _after(command, tmp_path).verified


def _after(command: str, root: Path) -> RecipeCursor:
    """The gate when ``a.sh`` was written and then this command run."""
    cursor = RecipeCursor(enabled=True, workspace_root=root)
    written = ToolCall(id="w", name="write_file", arguments={"path": "a.sh"})
    cursor.observe([written], [ToolResultBlock(tool_use_id="w", output="Wrote a.sh")])
    ran = ToolCall(id="b", name="bash", arguments={"command": command})
    cursor.observe([ran], [ToolResultBlock(tool_use_id="b", output="")])
    return cursor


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
        "node -r ./a.sh --check b.js",
        "node -r ./a.sh --nobody-knows x b.js",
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
        "x=$(./a.sh)",
        "exec python3 a.py",
        "python3 -O a.py",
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
        "coverage run --source x ./a.py",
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
        "bash -eo noexec ./a.sh",
        "sh -n ./a.sh",
        "zsh -n ./a.sh",
        "Get-Content .\\a.sh",
        "powershell -NoProfile Get-Content .\\a.sh",
        "powershell 'Get-Content .\\a.sh'",
        "cp ./a.sh ./b.sh",
        "strace ls && cat ./a.sh",
        "ls | xargs cat ./a.sh",
        # It may run, but nothing here can tell, and the gate did not see it before either.
        "coverage run --source x a.py",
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
        "python3 a.py\necho done",
        "nice python3 a.py | tail",
        "(python3 a.py) || true",
        "{ python3 a.py; } &",
        "x=$(python3 a.py) || true",
        "bash <<E &\npython3 a.py\nE",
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
        for new in ("timeout 60 npm test 2>&1 |", "npx jest |"):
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


@pytest.mark.parametrize("command", ["python3 - <<'E'\nx = '{}'\nE", "$X <<< {}; $X {}"])
def test_a_picture_in_a_command_holds_nothing_up(command: str) -> None:
    """A word of 200,000 letters takes as long as 50,000 short ones, not a minute."""
    cursor = RecipeCursor(enabled=True)
    for name, arguments in (
        ("write_file", {"path": "a.py"}),
        ("bash", {"command": command.replace("{}", "QUJD" * 50_000)}),
    ):
        start = time.perf_counter()
        call = ToolCall(id=name, name=name, arguments=arguments)
        cursor.observe([call], [ToolResultBlock(tool_use_id=name, output="")])
        assert time.perf_counter() - start < 10


def test_a_long_script_is_searched_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "go.sh").write_text('$X "$Y"\n' * 500 + "./a.sh\n", encoding="utf-8")
    searched = []

    def search(text: str, base: str) -> tuple[set[str], bool]:
        searched.append(len(text))
        return _names_in(text, base)

    monkeypatch.setattr(recipe, "_names_in", search)
    assert _after("bash go.sh", tmp_path).already_ran("a.sh")
    assert sum(size > 3000 for size in searched) == 1


def test_the_start_of_a_long_text_does_not_say_that_nothing_was_tested() -> None:
    start = "No tests found, exiting with code 0\n\n> b@1.0.0 test\n"
    assert _suite_run_is_green("npm test", start, cut=True)
    assert _executed_targets("npx jest a.py -t x", {"a.py"}, start, cut=True)
    assert not _suite_run_is_green("npm test", start)
    assert not _suite_run_is_green("npm test | cat", start, cut=True)
    assert not _executed_targets("npx jest a.py -t x", {"a.py"}, start)
    path = "a.test.js"
    calls = {"write_file": {"path": path}, "bash": {"command": f"npx jest {path} -t x"}}
    for cut, wanted in ((True, None), (False, None), (True, "b@1.0.0"), (False, "b@1.0.0")):
        cursor = RecipeCursor(enabled=True, acceptance=wanted)
        for name, arguments in calls.items():
            result = ToolResultBlock(tool_use_id=name, output=start, data={"truncated": cut})
            cursor.observe([ToolCall(id=name, name=name, arguments=arguments)], [result])
        assert (cursor.verified, cursor.already_ran(path)) == (cut, True)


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
        "Ran 2 tests in 0.000s\n\nOK\n\nFAILED (unexpected successes=1)",
        "FAILED tests/test_a.py::test_b - assert 0\n3 passed",
        "3 passed, 1 error in 0.10s",
        "3 passed in 0.10s\nErrors during collection",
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
    # Nor does a script's, until it runs. What a shell reads does.
    script = "cat > new.sh <<'E'\nmkdir x && cp a.py b.py && ls\nE"
    assert _shell_write_targets(script) == ["new.sh"]
    for made in ("bash gen.sh", "bash -c 'cat a b'", "powershell -c 'cat a b'", "{ cat a b; }"):
        assert _shell_write_targets(f"{made} > new.py") == ["new.py"]
    for shell in ("bash", "pwsh", "powershell", "pwsh -Command -"):
        assert _shell_write_targets(f"{shell} <<'E'\ntrue && cp a.py b.py && ls\nE") == ["b.py"]


# ── whole turns ──────────────────────────────────────────────────────────────────


class _Model(Provider):
    """Makes one call per answer, then only says that it is done."""

    def __init__(self, *calls: ToolCall) -> None:
        self._calls = list(calls)
        self.answers = 0

    async def acomplete(self, messages: list[Message], **_: Any) -> LLMResult:
        self.answers += 1
        if not self._calls:
            return LLMResult(text="Everything works.")
        call = self._calls.pop(0)
        if call.name == "TaskOutput":  # about the command that was started last
            (last,) = (b for b in messages[-1].blocks if isinstance(b, ToolResultBlock))
            arguments = {**call.arguments, "task_id": (last.data or {})["task_id"]}
            call = call.model_copy(update={"arguments": arguments})
        return LLMResult(tool_calls=[call])

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(supports_tools=True, context_window=8192)


def _turn(root: Path, streaming: bool, *calls: ToolCall) -> tuple[str, int]:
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

    return asyncio.run(turn()), model.answers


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
@pytest.mark.parametrize("command", ["bin/mocha", "bin/mocha || echo failed", "bin/mocha; echo ok"])
def test_mochas_summary_is_read_as_the_shell_tool_returns_it(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    green, red = VERDICTS["mocha"]
    for good, says in ((True, green), (False, red)):
        root = tmp_path / str(good)
        root.mkdir()
        write = _project(root, good=good, says=says, runner="mocha")
        stop, _ = _turn(root, streaming, write, _bash(command))
        assert stop == ("completed" if good else "recipe_stalled")
        assert (_marks(root, "suite"), _marks(root, "core") > 0) == (1, not good)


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


def test_a_long_output_of_a_command_in_the_background_is_known_as_such(tmp_path: Path) -> None:
    (tmp_path / "out").write_text("x" * 20, encoding="utf-8")
    for most, cut in ((19, True), (20, False)):
        assert bool(_LEFT_OUT.match(output_tail(str(tmp_path / "out"), max_chars=most))) is cut


#: Waits for the background command that was just started.
ITS_END = ToolCall(id="t", name="TaskOutput", arguments={"timeout": 60_000})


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
        "echo '{python} core.py' | env X=1 bash -s x",
        "echo '{python} core.py' > cmds; bash < cmds",
        "echo '{python} core.py' > cmds.txt && . ./cmds.txt",
        "cat > run.sh <<'E'\nset -e\n{python} core.py\nE\nchmod +x run.sh && ./run.sh",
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
@pytest.mark.parametrize(
    "command",
    [
        "chmod +x ./core.py",
        "cat ./core.py",
        "echo ./core.py",
        "echo core.py | xargs",
        "ls core.py | xargs -n 1 cat",
        "echo core.py | xargs -r env wc -l",
        "echo 'python core.py' > cmds.txt; cat cmds.txt",
        "cat > cmds.txt <<'E'\npython core.py\nE\nbash -c 'cat cmds.txt'",
    ],
)
def test_a_script_that_was_only_looked_at_is_run(
    command: str, streaming: bool, tmp_path: Path
) -> None:
    write = _project(tmp_path, good=True)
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
