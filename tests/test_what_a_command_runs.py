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
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from zakcode.agent.loop import AgentLoop
from zakcode.agent.recipe import (
    _executed_targets,
    _runs_test_suite,
    _shell_write_targets,
    _suite_run_is_green,
    _suite_run_is_scoped,
)
from zakcode.agent.shell import steps, without_texts
from zakcode.config import Settings
from zakcode.events import AgentDone
from zakcode.messages import Message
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
        ("exec a; b", [], ["exec a", "b"]),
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
        ("a <<< 'b; c'\nd", ["d"], ["a"]),
        ("echo 'a\\' && b", ["echo a\\", "b"], []),
        # what a shell is given runs
        ("bash -c 'a; b'", ["b"], ["a"]),
        ('bash -lc "a \\"b c\\" && d" | e', ["e"], ["a b c", "d"]),
        ("powershell -NoProfile -Command 'a; b'", ["b"], ["a"]),
        ("sudo bash -eu <<'E' && d\na; b\nE\n", ["bash -eu", "a", "b", "d"], []),
        ("bash -ec 'a; b' && sh -o errexit -c 'c; d'", ["a", "b", "c", "d"], []),
        ("cat <<A | bash -s x <<-B\n1\nA\n\ta && b\n\tB\nc", ["c"], ["cat", "bash -s x", "a", "b"]),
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
    "bash -s arg < a.sh > out.txt",
    "bash <<'E'\npython3 a.py\nE",
    "cat <<'A' | sh -e - <<-'B' && echo ok\n./gone.sh\nA\n\tpython3 a.py\n\techo done\n\tB",
    "bash -s x <<< './a.sh'",
]
#: Each of these ends with 0, with the script untouched.
RUNS_NOTHING = [
    "chmod +x ./a.py",
    "ls -l ./a.sh ./a.py",
    "cat ./a.py",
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
    "if false; then ./a.sh; fi",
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
    ("command", "ran"),
    [*((c, "x") for c in RUNS), *((c, "") for c in RUNS_NOTHING)],
)
def test_a_script_counts_if_the_shell_ran_it(command: str, ran: str, tmp_path: Path) -> None:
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
    "command",
    [
        "uv run a.py",
        "uv run --with requests --extra dev a.py",
        "uv run --no-sync python -X dev a.py",
        "uv run -m a",
        "poetry run python a.py",
        "coverage run --branch a.py",
        "python3.12 a.py",
        '"C:\\Program Files\\Python\\python.exe" "C:\\w\\a.py"',
        "& C:\\w\\a.py",
        "$env:X='1'; python a.py",
        "powershell -NoProfile -ExecutionPolicy Bypass -File .\\a.sh",
        "powershell -Command '.\\a.sh'",
        "node -r ./setup.js a.sh",
        "deno run -A a.py",
        "sudo -u me ./a.sh",
        "timeout.exe 5 a.sh",
    ],
)
def test_a_run_counts_by_its_words(command: str) -> None:
    assert _counted(command)


@pytest.mark.parametrize(
    "command",
    [
        "uv run ruff check a.py",
        "uv run --no-sync mypy a.py",
        "python3 -m mypy a.py",
        "python3 -m pytest --collect-only a.py",
        "pytest --collect-only a.py",
        "node --check a.sh",
        "ruby -wc a.sh",
        "deno lint a.py",
        "bun build a.py",
        "git add ./a.py ./a.sh",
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
        "python3 a.py\necho done",
    ],
)
def test_a_run_that_hides_its_own_status_counts_as_before(command: str) -> None:
    """Whether it worked is for ADR-0455's question to the model, not for a second run."""
    assert _counted(command)


@pytest.mark.parametrize(
    "command",
    [
        "python3 a.py; echo done",
        "nice python3 a.py | tail",
        "(python3 a.py) || true",
        "cd sub\npython3 a.py\necho done",
    ],
)
def test_no_run_that_hides_its_own_status_is_new(command: str) -> None:
    assert not _counted(command)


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
    ],
)
def test_a_suite_is_seen_behind_what_stands_in_front(command: str) -> None:
    assert _runs_test_suite(command)


@pytest.mark.parametrize(
    "command",
    [
        "pytest --collect-only -q",
        "python -m pytest --version",
        "npx jest --listTests",
        "cargo test --no-run",
        "go test -list .",
        "mocha --dry-run",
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
    "unittest": ("Ran 2 tests in 0.000s\n\nOK", "Ran 3 tests in 0.001s\n\nFAILED (failures=1)"),
    "node, tap": ("# pass 2\n# fail 0\n# cancelled 0", "# pass 1\n# fail 1\n# cancelled 0"),
    "node, spec": ("ℹ pass 2\nℹ fail 0\nℹ cancelled 0", "ℹ pass 1\nℹ fail 1\nℹ cancelled 0"),
    "jest": ("Tests:       1 passed, 1 total", "Tests:       1 failed, 1 passed, 2 total"),
    "vitest": ("      Tests  1 passed (1)", "      Tests  1 failed | 1 passed (2)"),
    "ava": ("  2 tests passed", "  1 test failed"),
    "cargo": ("test result: ok. 1 passed; 0 failed;", "test result: FAILED. 0 passed; 1 failed;"),
    "bun": (" 1 pass\n 0 fail\n 1 expect() calls", " 2 pass\n 1 fail\n 3 expect() calls"),
    "rspec": ("2 examples, 0 failures", "4 examples, 1 failure"),
}


@pytest.mark.parametrize("runner", VERDICTS)
def test_a_runners_own_summary_is_read(runner: str) -> None:
    green, red = VERDICTS[runner]
    assert _suite_run_is_green("npm test; echo done", f"...\n{green}\ndone")
    assert not _suite_run_is_green("npm test; echo done", f"...\n{red}\ndone")


@pytest.mark.parametrize(
    "text",
    [
        "Ran 0 tests in 0.000s\n\nOK",
        "Ran 3 tests in 0.001s",
        # These say on another line what failed, which was cut off.
        "  2 passing (2ms)",
        "# pass 2",
        " 2 pass",
        "ok  \tx\t0.003s\n--- FAIL: TestB (0.00s)\nFAIL\tx/bad\t0.003s",
        "FAIL src/b.test.js\n3 passed",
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
    assert _shell_write_targets("bash <<'E'\ntrue && cp a.py b.py && ls\nE") == ["b.py"]


# ── whole turns ──────────────────────────────────────────────────────────────────


class _Model(Provider):
    """Makes one call per answer, then only says that it is done."""

    def __init__(self, *calls: ToolCall) -> None:
        self._calls = list(calls)
        self.answers = 0

    async def acomplete(self, messages: list[Message], **_: Any) -> LLMResult:
        self.answers += 1
        if self._calls:
            return LLMResult(tool_calls=[self._calls.pop(0)])
        return LLMResult(text="Everything works.")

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


def _project(root: Path, *, good: bool) -> ToolCall:
    """A project whose suite passes or fails, and the call that writes its script. Both leave a
    mark whenever they run."""
    (root / "bin").mkdir()
    runner = root / "bin" / "pytest"
    verdict = f"echo '{GREEN if good else RED}'\nexit {0 if good else 1}\n"
    runner.write_text(f"#!/bin/sh\necho x >> suite.log\n{verdict}", encoding="utf-8", newline="\n")
    runner.chmod(runner.stat().st_mode | stat.S_IXUSR)
    core = f"open('core.log', 'a').write('x\\n')\nraise SystemExit({0 if good else 1})\n"
    return ToolCall(id="w", name="Write", arguments={"file_path": "core.py", "content": core})


def _bash(command: str) -> ToolCall:
    return ToolCall(id="b", name="Bash", arguments={"command": command})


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
    "run",
    [
        "{python} core.py",
        "PYTHONPATH=. {python} core.py",
        "(cd . && X=1 {python} -u core.py)",
        "# the change\n{python} core.py",
        "echo go; env X=1 {python} core.py",
    ],
)
def test_a_script_that_has_run_is_not_run_again(run: str, streaming: bool, tmp_path: Path) -> None:
    write = _project(tmp_path, good=True)
    command = run.replace("{python}", f'"{sys.executable}"')
    assert _turn(tmp_path, streaming, write, _bash(command)) == ("completed", 3)
    assert _marks(tmp_path, "core") == 1


@BOTH
@pytest.mark.parametrize(
    "command",
    ["chmod +x ./core.py", "cat ./core.py", "echo ./core.py"],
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
