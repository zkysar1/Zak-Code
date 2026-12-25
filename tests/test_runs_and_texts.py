"""Which run counts for which text of a script (ADR-0461).

A turn that wrote a script ends once the script has run without an error. Here whole turns write,
run, change, move and remove scripts, with a scripted provider and the real tools, on both turn
paths. Each script leaves a mark whenever it runs, so what ran twice shows, and so does what never
ran.
"""

from __future__ import annotations

import asyncio
import itertools
import os
import random
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from zakcode.agent import recipe, shell
from zakcode.agent.loop import AgentLoop
from zakcode.agent.recipe import RecipeCursor
from zakcode.agent.shell import MOST_ADDED, Step, steps
from zakcode.config import Settings
from zakcode.events import AgentDone
from zakcode.messages import Message, ToolResultBlock
from zakcode.permissions import PermissionMode, PermissionPolicy
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.session.store import Session
from zakcode.tools import default_registry

posix = pytest.mark.skipif(os.name == "nt", reason="Windows keeps the folder that a shell is in")

PYTHON = f'"{sys.executable}"'


class _Model(Provider):
    """Makes the calls it is given, one answer for each list of them, then only says that it is
    done, or what else it is given to say. It waits for what it sent to the background."""

    def __init__(self, calls: list[list[ToolCall]], says: str) -> None:
        self.calls = list(calls)
        self.says = says
        self.loop: AgentLoop | None = None
        self.asked: list[str] = []

    async def acomplete(self, messages: list[Message], **_: Any) -> LLMResult:
        assert self.loop is not None
        tasks = self.loop.background_tasks
        for _ in range(1000):
            if not any(tasks.status(task)[0] == "running" for task in tasks.records()):
                break
            await asyncio.sleep(0.02)
        if self.calls:
            return LLMResult(tool_calls=self.calls.pop(0))
        self.asked = [m.text for m in messages if m.role == "user" and "Hint: " in (m.text or "")]
        return LLMResult(text=self.says)

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(supports_tools=True, context_window=8192)


class _Turn:
    """One turn in a workspace. ``ran`` holds the marks that the scripts left, in order."""

    def __init__(self, root: Path, streaming: bool) -> None:
        self.root = root / "the work"
        self.root.mkdir()
        self.log = root / "log.txt"
        self.streaming = streaming
        self.asked: list[str] = []
        self.says = "Everything is done."

    def good(self, mark: str = "a") -> str:
        return f"open({self.log.as_posix()!r}, 'a').write({mark!r})\n"

    def quiet(self, mark: str = "a") -> str:
        """A script that fails without a word."""
        return self.good(mark) + "raise SystemExit(2)\n"

    def loud(self, mark: str = "a") -> str:
        return self.good(mark) + "raise ValueError('no')\n"

    def old(self, path: str, text: str) -> None:
        """Put a file there that is older than the turn."""
        file = self.root / path
        file.parent.mkdir(exist_ok=True)
        file.write_text(text, encoding="utf-8")
        os.utime(file, (0, 0))

    def commit(self) -> None:
        """Make the workspace a repository that holds what is there by now."""
        for line in ("init -q -b main", "config user.name x", "config user.email x@example.com"):
            subprocess.run(["git", *line.split()], cwd=self.root, check=True)
        for line in ("add .", "commit -q -m x"):
            subprocess.run(["git", *line.split()], cwd=self.root, check=True)

    @staticmethod
    def write(path: str, text: str) -> ToolCall:
        return ToolCall(id="w", name="Write", arguments={"file_path": path, "content": text})

    @staticmethod
    def sh(command: str, **more: Any) -> ToolCall:
        command = re.sub(r"\bpython ", lambda _: f"{PYTHON} ", command)
        return ToolCall(id="b", name="Bash", arguments={"command": command, **more})

    @staticmethod
    def here(path: str, text: str) -> str:
        return f"cat > {path} <<'PY'\n{text}PY\n"

    def play(self, *calls: ToolCall | list[ToolCall]) -> tuple[str, str]:
        """Why the turn ended that makes these calls, and which scripts ran."""
        answers = [call if isinstance(call, list) else [call] for call in calls]
        for i, call in enumerate(call for answer in answers for call in answer):
            call.id = f"c{i}"
        model = _Model(answers, self.says)
        model.loop = loop = AgentLoop(
            model,
            default_registry(),
            Session(cwd=str(self.root), model="test"),
            permission_policy=PermissionPolicy(PermissionMode.ALLOW),
            workspace_root=self.root,
            settings=Settings(),
            max_iterations=30,
        )

        async def turn() -> str:
            if not self.streaming:
                return (await loop.arun_turn("write it and run it")).stop_reason
            done = [event async for event in loop.astream_turn("write it and run it")][-1]
            assert isinstance(done, AgentDone)
            return done.stop_reason

        reason, self.asked = asyncio.run(turn()), model.asked
        # To be read where a test fails.
        for block in (block for message in loop.session.messages for block in message.blocks):
            if isinstance(block, ToolResultBlock):
                print(block.output)
        for file in sorted(path for path in self.root.rglob("*") if path.is_file()):
            if ".git" not in file.parts:
                print(file, file.read_bytes()[:500])
        return reason, self.log.read_text(encoding="utf-8") if self.log.exists() else ""


@pytest.fixture(params=[False, True], ids=["buffered", "streamed"])
def turn(request: pytest.FixtureRequest, tmp_path: Path) -> _Turn:
    way = request.param
    if way is None:
        way = sum(request.node.callspec.indices.values()) % 2 == 1
    return _Turn(tmp_path, way)


#: For the tables that take longest: their rows go one of the two ways by turns. They differ in the
#: commands, which both ways give to the same code.
one_way = pytest.mark.parametrize("turn", [None], indirect=True, ids=["one way"])


# ── a run counts behind the script's last write ──────────────────────────────────


@pytest.mark.parametrize(
    "behind",
    [
        "cp a.py b.py",
        "mv a.py b.py",
        "mkdir done; mv a.py done/",
        "touch a.py",
        "cat a.py > x; cat x > a.py",
        "sed -i s/nothing/else/ a.py",
    ],
)
def test_work_that_can_only_be_done_once_is_not_done_a_second_time(
    turn: _Turn, behind: str
) -> None:
    """The second run would fail, and the turn would end as if the work was not done."""
    once = turn.good() + "import os\nos.mkdir('made')\n"
    calls = turn.write("a.py", once), turn.sh("python a.py"), turn.sh(behind)
    assert turn.play(*calls) == ("completed", "a")
    assert not turn.asked


@one_way
@pytest.mark.parametrize(
    ("commands", "reason"),
    [
        (["python a.py"], "completed"),
        (["git stash -q", "git stash pop -q", "python a.py"], "completed"),
        (["git stash -q", "git stash pop -q && python a.py"], "completed"),
        # Here the turn has changed it since, so that it did not count any more.
        (["echo 'x = 1' > a.py", "git checkout -q a.py && python a.py"], "recipe_stalled"),
        (["echo 'x = 1' > a.py", "cp backup a.py && python a.py"], "recipe_stalled"),
    ],
)
def test_nor_does_a_second_run_that_fails_undo_it(
    turn: _Turn, commands: list[str], reason: str
) -> None:
    """A text that has worked once counts, as before ADR-0461, also if git held it away since."""
    turn.old("a.py", turn.good("o"))
    turn.commit()
    once = turn.good() + "import os\nos.mkdir('made')\n"
    calls = [turn.write("a.py", once), turn.sh("python a.py"), turn.sh("cp a.py backup")]
    if "checkout" in commands[-1]:
        calls.append(turn.sh("git add a.py; git commit -q -m y"))
    assert turn.play(*calls, *map(turn.sh, commands)) == (reason, "aa")


def test_what_failed_in_the_command_that_wrote_it_holds_the_turn(turn: _Turn) -> None:
    both = turn.here("a.py", turn.quiet()) + "python a.py"
    assert turn.play(turn.sh(both)) == ("recipe_stalled", "a")  # not run a second time
    assert "`cat > a.py <<'PY'" in turn.asked[0]
    assert "ended with exit code 2" in turn.asked[0]


def test_a_fix_that_ran_ends_the_turn_and_one_that_did_not_is_run(turn: _Turn) -> None:
    broken = turn.sh(turn.here("a.py", turn.quiet()) + "python a.py")
    fixed = turn.here("a.py", turn.good("b"))
    assert turn.play(broken, turn.sh(fixed + "python a.py")) == ("completed", "ab")
    turn.log.unlink()
    assert turn.play(broken, turn.sh(fixed)) == ("completed", "ab")


@pytest.mark.parametrize("joint", [" && ", "\n", "; "])
def test_a_change_behind_the_run_is_run_again(turn: _Turn, joint: str) -> None:
    call = turn.sh(f"python a.py{joint}echo 'raise SystemExit(2)' >> a.py")
    assert turn.play(turn.write("a.py", turn.good()), call) == ("recipe_stalled", "aa")


def test_a_change_in_front_of_the_run_is_seen_with_it(turn: _Turn) -> None:
    ran = turn.sh("python a.py")
    failed = turn.sh("echo 'raise SystemExit(2)' >> a.py && python a.py")
    assert turn.play(turn.write("a.py", turn.good()), ran, failed) == ("recipe_stalled", "aa")
    turn.log.unlink()
    worked = turn.sh("echo '# more' >> a.py && python a.py")
    assert turn.play(turn.write("a.py", turn.good()), ran, worked) == ("completed", "aa")


def test_calls_of_one_answer_count_in_their_order(turn: _Turn) -> None:
    good, bad = turn.write("a.py", turn.good()), turn.write("a.py", turn.quiet("b"))
    ran = turn.sh("python a.py")
    assert turn.play([good, ran, bad]) == ("recipe_stalled", "ab")
    turn.log.unlink()
    good, ran = turn.write("a.py", turn.good()), turn.sh("python a.py")
    assert turn.play([bad, good, ran]) == ("completed", "a")


# ── a text that stays the same keeps its run ─────────────────────────────────────


@one_way
@pytest.mark.parametrize(
    "command",
    [
        "touch a.py",
        "sed -i 's/@@/else/' *.py",
        "cp a.py kept.txt && mv kept.txt a.py",
        "mv a.py b.py",
        "mkdir -p sub && mv a.py sub/",
        "mkdir -p sub && cp a.py sub/b.py",
        "mkdir -p sub && cd sub && mv ../a.py b.py",
        "git status; rm -f gone.py",
        "ruff format -q a.py || true",
    ],
)
def test_what_leaves_a_text_as_it_was_costs_no_second_run(turn: _Turn, command: str) -> None:
    calls = turn.write("a.py", turn.good()), turn.sh("python a.py"), turn.sh(command)
    assert turn.play(*calls) == ("completed", "a")


@pytest.mark.parametrize("joint", [" && ", None], ids=["one command", "two"])
def test_the_run_of_a_script_counts_for_a_copy_from_before(turn: _Turn, joint: str | None) -> None:
    lines = ["cp a.py b.py", "python a.py"]
    calls = [turn.sh(line) for line in (lines if joint is None else [joint.join(lines)])]
    assert turn.play(turn.write("a.py", turn.good()), *calls) == ("completed", "a")


def test_a_script_written_again_as_it_was_is_not_run_again(turn: _Turn) -> None:
    write, again = (turn.write("a.py", turn.good()) for _ in range(2))
    assert turn.play(write, turn.sh("python a.py"), again) == ("completed", "a")


@pytest.mark.parametrize(
    "command", ["touch a.py", "sed -i 's/@@/x/' a.py", "cp a.py b; mv b a.py", None]
)
def test_nor_is_it_done_if_nobody_saw_how_the_run_ended(turn: _Turn, command: str | None) -> None:
    """Before ADR-0461 the harness ran it again. Here the model is asked."""
    write, again = (turn.write("a.py", turn.quiet()) for _ in range(2))
    calls = write, turn.sh("python a.py | tail -3"), again if command is None else turn.sh(command)
    assert turn.play(*calls) == ("recipe_stalled", "a")
    assert "a.py may have run, but" in turn.asked[0]


def test_a_write_that_failed_takes_nothing_back(turn: _Turn) -> None:
    calls = turn.write("a.py", turn.good()), turn.sh("python a.py | tail -3")
    assert turn.play(*calls, turn.sh("cp a.py a.py")) == ("completed", "a")


def test_a_script_that_was_run_and_moved_in_one_command_is_done(turn: _Turn) -> None:
    move = turn.sh("mkdir -p sub && python a.py && mv a.py sub/b.py")
    assert turn.play(turn.write("a.py", turn.good()), move) == ("completed", "a")


def test_a_move_in_the_same_answer_is_followed(turn: _Turn) -> None:
    ran = turn.sh(turn.here("a.py", turn.good()) + "python a.py")
    move = turn.sh("mkdir sub && mv a.py sub/")
    assert turn.play([ran, turn.sh("touch a.py"), move]) == ("completed", "a")


@pytest.mark.parametrize(
    "text",
    ["import beside\n", "print(__file__)\n", "open('../x.txt').close()\n"],
)
def test_a_copy_that_may_do_something_else_there_is_run(turn: _Turn, text: str) -> None:
    (turn.root / "beside.py").write_text("", encoding="utf-8")
    (turn.root / "sub").mkdir()
    (turn.root.parent / "x.txt").write_text("", encoding="utf-8")
    (turn.root / "x.txt").write_text("", encoding="utf-8")
    (turn.root / "sub" / "beside.py").write_text("", encoding="utf-8")
    calls = turn.write("a.py", turn.good() + text), turn.sh("python a.py"), turn.sh("cp a.py sub/")
    assert turn.play(*calls) == ("completed", "aa")


@pytest.mark.parametrize(
    ("more", "line", "ends"),
    [
        ("", "cp a.py b.txt; python b.txt", "completed"),
        ("", "ln -s a.py b; python b", "completed"),
        ("", "mkdir sub; cp a.py sub/b; python sub/b", "completed"),
        ("print(__file__)\n", "mkdir sub; cp a.py sub/b; python sub/b", "recipe_stalled"),
    ],
)
def test_a_copy_that_no_name_shows_as_a_script_runs_for_it(
    turn: _Turn, more: str, line: str, ends: str
) -> None:
    """It is asked about if the text may do something else there. None of them runs again."""
    calls = turn.write("a.py", turn.good() + more), turn.sh(line)
    assert turn.play(*calls) == (ends, "a")


@pytest.mark.parametrize(
    "line",
    [
        "cp a.py b.py && python b.py",
        "cat a.py > b.py && python b.py",
        "mkdir -p out && cp a.py out/ && python out/a.py",
    ],
)
def test_the_run_of_a_copy_counts_for_the_script(turn: _Turn, line: str) -> None:
    assert turn.play(turn.write("a.py", turn.good()), turn.sh(line)) == ("completed", "a")


@one_way
@pytest.mark.parametrize(
    "commands",
    [
        ["cp a.py b.py && echo 'raise SystemExit(2)' >> ./b.py"],
        ["cp a.py b.py && echo 'raise SystemExit(2)' >> \"$PWD/b.py\""],
        ["cp a.py b.py && sed -i '$ a raise SystemExit(2)' ./b.py"],
        ["cp a.py b.py && python -c \"open('b.py', 'a').write('raise SystemExit(2)')\""],
        ["cp a.py b.py", "python -c \"open('b.py', 'a').write('raise SystemExit(2)')\""],
    ],
)
def test_a_copy_that_is_changed_gets_its_run(turn: _Turn, commands: list[str]) -> None:
    calls = turn.write("a.py", turn.good()), turn.sh("python a.py")
    assert turn.play(*calls, *map(turn.sh, commands)) == ("recipe_stalled", "aa")


def test_the_run_of_a_copy_counts_for_each_script_with_its_text(turn: _Turn) -> None:
    line = "mkdir -p src && cp a.py src && cp -r src out && python out/a.py"
    assert turn.play(turn.write("a.py", turn.good()), turn.sh(line)) == ("completed", "a")


@one_way
@pytest.mark.parametrize(
    ("commands", "ran"),
    [
        (["cp old.py c.py && python old.py"], "o"),
        (["cp old.py c.py", "python old.py"], "o"),
        (["python old.py && cp old.py c.py"], "o"),
        (["python old.py", "cat old.py > c.py"], "o"),
        (["python old.py && mv old.py c.py"], "o"),  # nobody can read what it held by then
        (["python old.py; cp nosuch old.py; cp old.py c.py && rm old.py"], "o"),
        (["python old.py", "mkdir sub && mv old.py sub/c.py"], "o"),
        (["python old.py", "sed -i 's/@@/x/' old.py"], "o"),
        # Each of these has a text that did not run, or never started.
        (["python old.py && cp old.py c.py", "echo '# more' >> c.py"], "oo"),
        (["python old.py && mv old.py c.py && echo '# more' >> c.py"], "oo"),
        (["python old.py", "echo '# more' >> old.py && mv old.py c.py"], "oo"),
        (["python old.py && echo '# more' >> old.py && cp old.py c.py && rm old.py"], "oo"),
        (
            [
                "python old.py",
                "python -c \"open('old.py', 'a').write('#')\" && cp old.py c.py && rm old.py",
            ],
            "oo",
        ),
        (["python old.py", "python -c \"open('old.py', 'a').write('#')\" && cp old.py c.py"], "oo"),
        (["python old.py && python -c \"open('old.py', 'a').write('#')\" && cp old.py c.py"], "oo"),
        (["python3.99 old.py", "cp old.py c.py"], "o"),
        (["cat old.py", "cp old.py c.py"], "o"),
    ],
)
def test_the_run_of_a_script_from_before_the_turn_counts_for_its_copy(
    turn: _Turn, commands: list[str], ran: str
) -> None:
    turn.old("old.py", turn.good("o"))
    assert turn.play(*map(turn.sh, commands)) == ("completed", ran)


@pytest.mark.parametrize(
    "commands",
    [
        ["python old.py && cp old.py c.py && rm old.py"],
        ["python old.py", "cp old.py c.py && rm old.py"],
        ["python old.py | tail -3", "mkdir sub && cp old.py sub/c.py && rm old.py"],
        ["python old.py", "touch old.py", "cp old.py c.py && rm old.py"],
        ["cp old.py bak; python old.py", "cp bak old.py", "cp old.py c.py && rm old.py"],
    ],
)
def test_the_model_is_asked_about_the_copy_of_a_script_that_ran_and_is_gone(
    turn: _Turn, commands: list[str]
) -> None:
    """All in one answer: by the time that the gate looks, nobody can read what ran."""
    turn.old("old.py", turn.good("o"))
    assert turn.play([turn.sh(command) for command in commands]) == ("recipe_stalled", "o")
    assert "c.py may have run, but" in turn.asked[0]


@pytest.mark.parametrize(
    "commands",
    [
        ["cp old.py c.py && python c.py"],
        ["python old.py", "mv old.py c.py"],
        ["python old.py | tail -3", "mv old.py c.py"],
        ["python old.py & wait", "cp old.py c.py"],
    ],
)
def test_and_if_that_failed_the_model_is_asked_about_the_copy(
    turn: _Turn, commands: list[str]
) -> None:
    turn.old("old.py", turn.quiet("o"))
    assert turn.play(*map(turn.sh, commands)) == ("recipe_stalled", "o")
    assert "c.py" in turn.asked[0]


@one_way
@pytest.mark.parametrize(
    ("command", "ran"),
    [
        ("git mv old.py c.py", ""),
        ("git mv old.py sub/c.py; git status --short", ""),
        ("ls; cp old.py c.py; ls", ""),  # nor did it before ADR-0461
        ("git mv a.py b.py", "a"),
        ("python a.py && git mv a.py b.py", "a"),
        ("git mv a.py b.py && python b.py", "a"),
        ("git mv -f a.py old.py", "a"),
        ("git mv -f old.py a.py", "o"),
    ],
)
def test_git_moves_what_the_turn_wrote_and_what_it_did_not(
    turn: _Turn, command: str, ran: str
) -> None:
    """The harness does not run a script that only got another name. It may well do something."""
    turn.old("old.py", turn.good("o"))
    (turn.root / "sub").mkdir()
    calls = [turn.sh(f"git init -q && git add *.py && {command}")]
    if "a.py" in command:
        calls.insert(0, turn.write("a.py", turn.good()))
    assert turn.play(*calls) == ("completed", ran)


SUITE = "python -m pytest -q -p no:cacheprovider"


@one_way
@pytest.mark.parametrize(
    ("commands", "ran"),
    [
        (["git stash", "ls", "git stash pop"], "a"),
        (["git stash", "python a.py", "git stash pop"], "ao"),
        (["git stash && python a.py", "git stash pop"], "ao"),
        (["git stash && python a.py; git stash pop"], "ao"),
        (["git stash", "git stash pop", "git stash"], "a"),
        (["git stash", SUITE, "git stash pop"], "a"),
        (["git checkout a.py"], "a"),
        (["git -C . reset --hard && python -c 'print(1)'"], "a"),
        (["git commit -am y", "git revert --no-edit HEAD"], "a"),
        (["git checkout -b x && git commit -am y", "git checkout main", "git merge x"], "a"),
        # But the text of a patch is a new one.
        (["git diff > x.diff; git apply -R x.diff"], "ao"),
    ],
)
@pytest.mark.parametrize("line_ends", ["false", "true"])
def test_a_script_that_ran_is_not_run_again_for_what_git_puts_there(
    turn: _Turn, commands: list[str], ran: str, line_ends: str
) -> None:
    turn.old("a.py", turn.good("o"))
    turn.old("test_a.py", "def test_it():\n    pass\n")
    turn.commit()
    subprocess.run(["git", "config", "core.autocrlf", line_ends], cwd=turn.root, check=True)
    calls = turn.write("a.py", turn.good()), turn.sh("python a.py"), *map(turn.sh, commands)
    assert turn.play(*calls) == ("completed", ran)


@one_way
@pytest.mark.parametrize(
    ("commands", "ends", "ran"),
    [
        (["cp a.py b.py; git checkout -q ."], "completed", "a"),
        (["mv a.py b.py && git checkout -q b.py"], "completed", "a"),
        (["cp a.py b.py", "git stash"], "completed", "a"),
        (["cp a.py b.py; python b.py; git stash"], "completed", "aa"),
        # Git leaves a file alone that it does not know, so another program's text may be there.
        (["cp a.py n.py; python gen.py; git stash"], "recipe_stalled", "a"),
        (["cp a.py n.py; python n.py; python gen.py; git stash"], "recipe_stalled", "aa"),
        (["cp a.py n.py; python gen.py n.py; git stash"], "recipe_stalled", "a"),
        (["cp a.py n.py; git stash; python gen.py"], "recipe_stalled", "a"),
    ],
)
def test_what_git_puts_back_behind_a_copy_is_not_run(
    turn: _Turn, commands: list[str], ends: str, ran: str
) -> None:
    """The commands are one answer's. What git brings is from before the turn."""
    turn.old("b.py", turn.good("o"))
    turn.old("gen.py", "open('n.py', 'w').write('raise SystemExit(2)')\n")
    turn.commit()
    calls = turn.write("a.py", turn.good()), turn.sh("python a.py"), [*map(turn.sh, commands)]
    assert turn.play(*calls) == (ends, ran)


@one_way
@pytest.mark.parametrize(
    ("behind", "ends", "ran"),
    [
        (
            "python - <<'E'\nopen('a.py', 'a').write('raise SystemExit(2)')\nE",
            "recipe_stalled",
            "ao",
        ),
        ("python -c \"open('a.py', 'a').write('raise SystemExit(2)')\"", "recipe_stalled", "ao"),
        ("python bad.py", "recipe_stalled", "ao"),
        ("python a.py && python bad.py", "recipe_stalled", "ao"),
        ("python fix.py && python a.py", "completed", "ao"),
        ("python bad.py && git checkout -q a.py", "completed", "a"),
        # These write nothing there.
        ("python -m py_compile a.py", "completed", "a"),
        ("bash -n a.py; ls a.py", "completed", "a"),
        ("python other.py '*.py'", "completed", "a"),
        ("python a.py | cat", "completed", "ao"),
        (SUITE, "completed", "a"),
    ],
)
def test_what_a_program_makes_of_a_text_from_git_is_another_one(
    turn: _Turn, behind: str, ends: str, ran: str
) -> None:
    """The model puts its script back as it was, and edits it with a program."""
    turn.old("a.py", turn.good("o"))
    turn.old("test_a.py", "def test_it():\n    pass\n")
    turn.old("bad.py", "open('a.py', 'a').write('raise SystemExit(2)')\n")
    turn.old("fix.py", "open('a.py', 'a').write('# better')\n")
    turn.old("other.py", "print('hi')\n")
    turn.commit()
    calls = turn.write("a.py", turn.good()), turn.sh("python a.py")
    assert turn.play(*calls, turn.sh(f"git checkout -q a.py && {behind}")) == (ends, ran)


@one_way
@pytest.mark.parametrize("command", ['python -c "{}"', "env python - <<'E'\n{}\nE"])
@pytest.mark.parametrize(
    ("code", "ends"),
    [
        ("import a; open('a.py', 'a').write('raise SystemExit(2)'); import os", "recipe_stalled"),
        ("import a; open('a.py', 'a').write('raise SystemExit(2)'); import a", "recipe_stalled"),
        ("__import__('a'); open('a.py', 'a').write('raise SystemExit(2)')", "recipe_stalled"),
        ("import a; print(open('a.py').read())", "completed"),
        ("open('a.py', 'a').write('# more'); import a", "completed"),
    ],
)
def test_a_program_may_load_a_script_and_change_it_then(
    turn: _Turn, command: str, code: str, ends: str
) -> None:
    calls = turn.write("a.py", turn.good()), turn.sh(command.format(code))
    assert turn.play(*calls) == (ends, "a")


@pytest.mark.parametrize(
    "command", ["./tool.sh ./a.py", "bash tool.sh a.py", "bash tool.sh ./a.py"]
)
@pytest.mark.parametrize(
    ("tool", "ends", "ran"),
    [('cat "$1"', "recipe_stalled", ""), (f'{PYTHON} "$1"', "completed", "a")],
)
def test_a_script_runs_what_it_is_given_or_not(
    turn: _Turn, command: str, tool: str, ends: str, ran: str
) -> None:
    turn.old("tool.sh", f"#!/bin/sh\n{tool}\n")
    (turn.root / "tool.sh").chmod(0o755)
    assert turn.play(turn.write("a.py", turn.good()), turn.sh(command)) == (ends, ran)


def test_a_program_may_do_so_behind_a_runner_too() -> None:
    [step] = steps("uv run python -c \"import a; open('a.py', 'a')\"")
    assert recipe._is_named_behind_its_run(step, "a.py")


@one_way
@pytest.mark.parametrize("commands", [["git stash && python a.py"], ["git stash", "python a.py"]])
def test_an_older_script_that_git_puts_back_may_fail(turn: _Turn, commands: list[str]) -> None:
    """The turn's own has run well, and an older one is not its work."""
    turn.old("a.py", turn.loud("o"))
    turn.commit()
    calls = turn.write("a.py", turn.good()), turn.sh("python a.py"), *map(turn.sh, commands)
    assert turn.play(*calls) == ("completed", "ao")


@pytest.mark.parametrize("ends", [0, 1])
def test_a_script_that_the_hook_of_a_commit_lays_out_anew_keeps_its_run(
    turn: _Turn, ends: int
) -> None:
    """Whether the hook lets the commit through or not."""
    turn.old("a.py", turn.good("o"))
    turn.commit()
    hook = turn.root / ".git/hooks/pre-commit"
    hook.parent.mkdir(exist_ok=True)
    hook.write_bytes(f"#!/bin/sh\necho '# x' >> a.py\nexit {ends}\n".encode())
    hook.chmod(0o755)
    calls = turn.write("a.py", turn.good()), turn.sh("python a.py"), turn.sh("git commit -am y")
    assert turn.play(*calls) == ("completed", "a")
    assert "# x" in (turn.root / "a.py").read_text(encoding="utf-8")


@one_way
@pytest.mark.parametrize(
    ("commands", "ran"),
    [
        (["python a.py"], "oa"),
        ([SUITE], "a"),
        ([], "a"),
    ],
)
@pytest.mark.parametrize("joint", [" && ", None], ids=["one command", "two"])
def test_what_runs_while_git_holds_the_turns_text_says_nothing_of_it(
    turn: _Turn, commands: list[str], ran: str, joint: str | None
) -> None:
    """The model saw that all was well before its change, and never tried that itself."""
    turn.old("a.py", turn.good("o"))
    turn.old("test_a.py", "def test_it():\n    pass\n")
    turn.commit()
    lines = ["git stash", *commands]
    lines = [*(lines if joint is None else [joint.join(lines)]), "git stash pop"]
    calls = turn.write("a.py", turn.quiet()), *map(turn.sh, lines)
    assert turn.play(*calls) == ("recipe_stalled", ran)
    assert "exit code 2" in turn.asked[0]


def test_what_runs_in_front_of_the_command_that_puts_it_back_was_the_other_text(
    turn: _Turn,
) -> None:
    turn.old("a.py", turn.good("o"))
    turn.commit()
    lines = "git stash", "python a.py && git stash pop"
    calls = turn.write("a.py", turn.good()), *map(turn.sh, lines)
    assert turn.play(*calls) == ("completed", "oa")  # its first run, by the harness


@pytest.mark.parametrize(
    "commands",
    [
        ["git stash && python a.py && git stash pop"],
        ["git stash push -q; python a.py | tail -3; git stash pop -q"],
        ["git stash -q; for f in a.py; do python $f; done; git -C . stash apply -q"],
        ["git diff > x.diff; git apply -R x.diff && python a.py && git apply x.diff"],
        [["git stash -q", "python a.py", "git stash pop -q"]],
    ],
)
@pytest.mark.parametrize("works", [True, False])
def test_what_runs_in_one_command_while_git_holds_the_turns_text_says_nothing_of_it(
    turn: _Turn, commands: list[Any], works: bool
) -> None:
    """The file is as it was when the command is over, so only what git was told shows it."""
    turn.old("a.py", turn.good("o"))
    turn.commit()
    text = turn.good() if works else turn.quiet()
    lines = [turn.sh(c) if isinstance(c, str) else [*map(turn.sh, c)] for c in commands]
    ends = "completed" if works else "recipe_stalled"
    assert turn.play(turn.write("a.py", text), *lines) == (ends, "oa")  # by the harness


@one_way
@pytest.mark.parametrize("joint", [" && ", "; "])
@pytest.mark.parametrize("works", [True, False])
@pytest.mark.parametrize("by", ["git", "hand"])
def test_a_suite_that_runs_while_git_holds_a_test_says_nothing_of_it(
    turn: _Turn, joint: str, works: bool, by: str
) -> None:
    turn.old("test_a.py", "def test_it():\n    pass\n")
    turn.commit()
    away, back = "git stash", "git stash pop"
    if by == "hand":
        away, back = "cp test_a.py x.txt; git checkout -q test_a.py", "cp x.txt test_a.py"
    calls = (
        turn.write("test_a.py", f"def test_it():\n    assert {works}\n"),
        turn.sh(joint.join([away, SUITE, back])),
    )
    assert turn.play(*calls)[0] == ("completed" if works else "recipe_stalled")


@pytest.mark.parametrize("joint", [" && ", "; "])
def test_a_suite_under_a_stash_leaves_a_script_its_first_run(turn: _Turn, joint: str) -> None:
    turn.old("a.py", turn.good("o"))
    turn.old("test_a.py", "def test_it():\n    pass\n")
    turn.commit()
    line = joint.join(["git stash", SUITE, "git stash pop"])
    assert turn.play(turn.write("a.py", turn.good()), turn.sh(line)) == ("completed", "a")
    assert not turn.asked


def test_a_program_may_have_written_what_runs_between_a_stash_and_its_pop(turn: _Turn) -> None:
    turn.old("gen.py", f"open('a.py', 'w').write({turn.good('t')!r})\n")
    turn.old("x.txt", "1\n")
    turn.commit()
    line = "git stash push x.txt && python gen.py && python a.py && git stash pop"
    calls = turn.write("a.py", turn.good()), turn.write("x.txt", "2\n"), turn.sh(line)
    assert turn.play(*calls) == ("recipe_stalled", "t")
    assert "a.py may have run, but" in turn.asked[0]


@one_way
@pytest.mark.parametrize(
    "commands",
    [
        ["git commit -qam x", "git checkout -q side && python a.py && git checkout -q main"],
        ["git commit -qam x && git switch -q side && python a.py && git switch -q main"],
        ["git commit -qam x", "git reset -q --hard HEAD~1; python a.py; git reset -q --hard @{1}"],
        ["git stash && git checkout side && python a.py && git checkout main && git stash pop"],
        ["cp a.py x.txt; git checkout -q a.py && python a.py; cp x.txt a.py"],
        ["cp a.py x.txt; git restore a.py && python a.py; mv x.txt a.py"],
        ["git stash", "git checkout -q side && python a.py && git stash pop"],
        [["cp a.py x.txt; git checkout -q a.py", "python a.py", "cp x.txt a.py"]],
        ["git diff > x.diff; git checkout -q a.py && python a.py; git apply x.diff"],
        ["git stash && python a.py && git checkout side && git stash pop"],
        ["git stash && python a.py && git checkout side", "git checkout main && git stash pop"],
    ],
)
def test_a_run_of_which_git_may_have_changed_the_text_is_asked_about(
    turn: _Turn, commands: list[Any]
) -> None:
    """In the commands of the turn above git did so for certain."""
    turn.old("a.py", turn.good("o"))
    turn.commit()
    subprocess.run(["git", "branch", "side"], cwd=turn.root, check=True)
    lines = [turn.sh(c) if isinstance(c, str) else [*map(turn.sh, c)] for c in commands]
    calls = turn.write("a.py", turn.quiet()), *lines
    assert turn.play(*calls) == ("recipe_stalled", "o")
    assert "a.py may have run, but" in turn.asked[0]


@pytest.mark.parametrize("how", ["same answer", "same command", "background"])
def test_nobody_knows_yet_whether_git_took_that_text_away(turn: _Turn, how: str) -> None:
    turn.old("a.py", turn.good("o"))
    turn.commit()
    write, line = turn.write("a.py", turn.good()), "git stash && python a.py && git stash pop"
    calls: dict[str, list[Any]] = {
        "same answer": [[write, turn.sh(line)]],
        "same command": [turn.sh(turn.here("a.py", turn.good()) + line)],
        "background": [write, turn.sh(line, run_in_background=True), turn.sh("sleep 1")],
    }
    assert turn.play(*calls[how]) == ("recipe_stalled", "o")
    assert "a.py may have run, but" in turn.asked[0]


@pytest.mark.parametrize("copy", ["cp", "cp -p"])
def test_nobody_knows_that_of_a_copy_from_the_same_command_either(turn: _Turn, copy: str) -> None:
    """It is a new file, which git leaves there."""
    turn.old("a.py", turn.good("o"))
    turn.commit()
    line = f"{copy} a.py b.py && git stash && python b.py && git stash pop"
    calls = turn.write("a.py", turn.good()), turn.sh(line)
    assert turn.play(*calls) == ("recipe_stalled", "a")
    assert "b.py may have run, but" in turn.asked[0]


@one_way
@pytest.mark.parametrize(
    "commands",
    [
        ["git checkout -q side && python a.py && git checkout -q main"],
        ["git checkout -q -b x && python a.py && git checkout -q main"],
        ["git checkout -q side && python a.py && git stash -q && git stash pop -q"],
        ["git stash && git stash pop && python a.py && git stash && git stash pop"],
        ["git stash && git stash pop && python a.py && git checkout -q side"],
        ["git stash push -q x.txt", "touch a.py && python a.py && git stash pop"],
        ["git stash push -q x.txt && python a.py && git stash pop -q"],
        ["git add . && git stash -k && python a.py && git reset -q --hard && git stash pop"],
        ["git stash list && python a.py && git stash list"],
        ["git stash -q", "git stash pop -q && python a.py && git checkout -q -b x"],
        ["git stash -q", "git stash apply -q && python a.py && git stash drop -q"],
        ["git stash -q", "git stash pop -q && python a.py && git reset -q"],
        ["git diff a.py >x.diff; git checkout a.py", "git apply x.diff && python a.py && git log"],
        ["git diff a.py >x.diff; git checkout a.py", "patch -p1 <x.diff && python a.py && git log"],
    ],
)
def test_a_run_of_the_turns_text_counts_whatever_git_does_around_it(
    turn: _Turn, commands: list[str]
) -> None:
    turn.old("a.py", turn.good("o"))
    turn.old("x.txt", "1\n")
    turn.commit()
    subprocess.run(["git", "branch", "side"], cwd=turn.root, check=True)
    calls = turn.write("x.txt", "2\n"), turn.write("a.py", turn.good()), *map(turn.sh, commands)
    assert turn.play(*calls) == ("completed", "a")
    assert not turn.asked


def test_a_run_counts_between_two_branches_if_the_script_came_with_the_same_answer(
    turn: _Turn,
) -> None:
    """A switch leaves a text alone that is not committed, and a stash may take it."""
    turn.old("a.py", turn.good("o"))
    turn.commit()
    subprocess.run(["git", "branch", "side"], cwd=turn.root, check=True)
    line = "git checkout -q side && python a.py && git checkout -q main"
    calls = [turn.write("a.py", turn.good()), turn.sh(line)]
    assert turn.play(calls) == ("completed", "a")
    assert not turn.asked


@pytest.mark.parametrize("works", [True, False])
@pytest.mark.parametrize("joint", [" && ", None], ids=["one command", "three"])
def test_the_text_behind_a_commit_and_a_checkout_is_not_the_one_committed(
    turn: _Turn, works: bool, joint: str | None
) -> None:
    """The hook of a commit may lay a script out anew. But then git put the older one there, and
    the run of that says nothing of the turn's, which is on the other branch."""
    turn.old("a.py", turn.good("o"))
    turn.commit()
    lines = ["git checkout -q -b y", "git commit -q -a -m y", "git checkout -q main"]
    lines = lines if joint is None else [joint.join(lines)]
    lines += ["python a.py", "git checkout -q y"]
    text = turn.good() if works else turn.quiet()
    calls = turn.write("a.py", text), *map(turn.sh, lines)
    assert turn.play(*calls) == ("completed" if works else "recipe_stalled", "oa")


@pytest.mark.parametrize("behind", ["", "git checkout -q -b x", "git stash list"])
@pytest.mark.parametrize(
    ("away", "back"),
    [
        ("git stash -q -u", "git stash pop -q"),
        ("git checkout -q -b y && git add . && git commit -q -m y && git checkout -q main", "y"),
        ("mv a.py x.txt", "mv x.txt a.py"),
        ("tar -cf x.tar a.py && rm a.py", "tar -xf x.tar"),
    ],
)
def test_a_new_script_that_comes_back_and_runs_in_one_command_has_run(
    turn: _Turn, away: str, back: str, behind: str
) -> None:
    turn.old("x.txt", "")
    turn.commit()
    back = "git checkout -q y" if back == "y" else back
    line = " && ".join(filter(None, [back, "python a.py", behind]))
    calls = turn.write("a.py", turn.good()), turn.sh(away), turn.sh(line)
    assert turn.play(*calls) == ("completed", "a")
    assert not turn.asked
    turn.log.unlink()
    turn.root = turn.root.with_name("other")
    turn.root.mkdir()
    turn.old("x.txt", "")
    turn.commit()
    calls = turn.write("a.py", turn.quiet()), turn.sh(away), turn.sh(line.replace(" && ", "; "))
    assert turn.play(*calls) == ("recipe_stalled", "a")


@one_way
@pytest.mark.parametrize(
    ("away", "line"),
    [
        ("git stash -q -u", "git stash pop -q && python a.py && git checkout -q side"),
        ("mv a.py x.txt", "cp x.txt a.py; python a.py; git checkout -q side"),
        ("tar -cf x.tar a.py && rm a.py", "tar -xf x.tar && python a.py && git switch -q side"),
    ],
)
def test_a_run_between_two_steps_that_may_have_brought_the_text_is_not_repeated(
    turn: _Turn, away: str, line: str
) -> None:
    """Nobody knows whether ``a.py`` came with the first, or is on the other branch."""
    turn.old("x.txt", "")
    turn.commit()
    subprocess.run(["git", "branch", "side"], cwd=turn.root, check=True)
    calls = turn.write("a.py", turn.good()), turn.sh(away), turn.sh(line)
    assert turn.play(*calls) == ("recipe_stalled", "a")
    assert "a.py may have run, but" in turn.asked[0]


@pytest.mark.parametrize(
    "lines",
    [
        # The text of the turn came with the stash, whatever ran before that.
        ["git stash", "python b.py; python a.py; git stash pop"],
        # And here with the other branch, for the copy has another name.
        [
            "git checkout -b y && git commit -qam y && git checkout main",
            "cp b.py c.py && python a.py && git checkout y",
        ],
    ],
)
def test_what_ran_in_front_of_the_only_step_that_can_have_brought_the_text_is_another_one(
    turn: _Turn, lines: list[str]
) -> None:
    turn.old("a.py", turn.good("o"))
    turn.old("b.py", "print(1)\n")
    turn.commit()
    calls = turn.write("a.py", turn.good()), *map(turn.sh, lines)
    assert turn.play(*calls) == ("completed", "oa")


@pytest.mark.parametrize(
    ("command", "moves"),
    [
        ("git stash", "away"),
        ("git stash -u -m 'my stash'", "away"),
        ("git -C a stash push x.py", "away"),
        ("git stash save x", "away"),
        ("env A=1 git stash", "away"),
        ("git apply -R x.diff", "away"),
        ("patch --reverse -p1 -i x.diff", "away"),
        ("git stash pop", "back"),
        ("git stash apply stash@{1}", "back"),
        ("git apply x.diff", "back"),
        ("patch -p1 -i x.diff", "back"),
        ("git stash branch x", "either"),
        ("git checkout main", "either"),
        ("git checkout -- a.py", "either"),
        ("git checkout -b x origin/main", "either"),
        ("git switch -", "either"),
        ("git restore a.py", "either"),
        ("git reset --hard", "either"),
        ("git merge x", "either"),
        ("git pull", "either"),
        ("git stash -k", ""),
        ("git stash list", ""),
        ("git stash drop", ""),
        ("git checkout -q -b x", ""),
        ("git switch -c x", ""),
        ("git reset HEAD~1", ""),
        ("git status", ""),
        ("git", ""),
        ("ls stash", ""),
    ],
)
def test_what_a_step_of_git_may_do_to_the_texts_of_the_turn(command: str, moves: str) -> None:
    [step] = steps(command)
    assert recipe._git_moves(step) == moves
    assert not moves or recipe._may_change(step)


def test_a_suite_does_not_count_for_a_text_that_the_turn_writes_again(
    cursor: RecipeCursor, tmp_path: Path
) -> None:
    """Other files may have changed with it. If git puts it back, they come back as well."""
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "tee a.py")
    _observe(cursor, "pytest -q", "3 passed in 0.10s")
    assert not cursor.needs_verification()
    for text in ("x = 22\n", "x = 1\n"):
        (tmp_path / "a.py").write_text(text, encoding="utf-8")
        _observe(cursor, "tee a.py")
    assert cursor.unrun_target() is not None


def test_a_text_that_git_puts_back_has_lost_its_exit_status_still(
    cursor: RecipeCursor, tmp_path: Path
) -> None:
    """So the model is asked about its copy, as if it had never been away."""
    script = tmp_path / "a.sh"
    script.write_text("true\n", encoding="utf-8")
    _observe(cursor, "tee a.sh")
    _observe(cursor, "./a.sh | tail -3")
    script.write_text("echo old\n", encoding="utf-8")
    _observe(cursor, "git stash")
    script.write_text("true\n", encoding="utf-8")
    _observe(cursor, "git stash pop")
    assert not cursor.needs_verification()
    (tmp_path / "b.sh").write_text("true\n", encoding="utf-8")
    _observe(cursor, "cp a.sh b.sh")
    assert cursor.needs_verification()
    assert cursor.unrun_target() is None


def test_a_suite_that_saw_the_turns_text_goes_on_counting_when_git_puts_it_back(
    turn: _Turn,
) -> None:
    """Even if the tests fail without it."""
    turn.old("a.py", turn.good("o") + "x = 1  # of another length: Python goes by that\n")
    turn.old("test_a.py", "from a import x\n\n\ndef test_it():\n    assert x == 2\n")
    turn.commit()
    changed = turn.write("a.py", turn.good() + "x = 2\n")
    tested = [turn.sh(SUITE), turn.sh("git stash"), turn.sh(SUITE), turn.sh("git stash pop")]
    assert turn.play(changed, *tested) == ("completed", "ao")


def test_what_failed_stays_open_when_git_takes_it_away(turn: _Turn) -> None:
    turn.old("a.py", turn.good("o"))
    turn.commit()
    calls = turn.write("a.py", turn.quiet()), turn.sh("python a.py"), turn.sh("git checkout a.py")
    assert turn.play(*calls) == ("recipe_stalled", "a")
    assert "a.py may have run, but" in turn.asked[0]


def test_a_copy_does_not_get_the_run_of_a_text_that_git_took_away(turn: _Turn) -> None:
    turn.old("a.py", turn.quiet("o"))
    turn.commit()
    ran = turn.write("a.py", turn.good()), turn.sh("python a.py")
    copied = turn.sh("git checkout a.py"), turn.sh("cp a.py b.py")
    assert turn.play(*ran, *copied) == ("recipe_stalled", "ao")
    assert "b.py" in turn.asked[0]


def test_a_new_script_comes_back_with_its_run(turn: _Turn) -> None:
    turn.old("x.txt", "")
    turn.commit()
    calls = turn.write("a.py", turn.good()), turn.sh("python a.py"), turn.sh("git stash -u")
    assert turn.play(*calls, turn.sh("ls"), turn.sh("git stash pop")) == ("completed", "a")
    turn.log.unlink()
    calls = turn.write("b.py", turn.quiet()), turn.sh("git stash -u"), turn.sh("git stash pop")
    assert turn.play(*calls) == ("recipe_stalled", "a")


#: Commits the new script on another branch, and leaves that.
_LEFT = "git checkout -q -b o && git add . && git commit -qm x && git checkout -q main"
#: Behind each of these a new script is not there any more, but git has it.
_KEPT = [
    ["git stash -u"],
    ["git add n.py; git stash push -m n"],
    [_LEFT],
    ["git add . && git commit -qm x && git branch o && git reset -q --hard HEAD~1"],
    ["git checkout -q -b o", "git add . && git commit -qm x", "git checkout -q main"],
    ["git stash -u", "git stash pop", "git stash -u"],
    [_LEFT, "git checkout -q o", "git checkout -q main"],
    [_LEFT, "rm -f n.py"],
]


@pytest.mark.parametrize("commands", _KEPT)
def test_a_new_script_that_nobody_ran_is_not_done_because_git_has_it(
    turn: _Turn, commands: list[str]
) -> None:
    turn.old("a.py", turn.good("o"))
    turn.commit()
    calls = turn.write("n.py", turn.good()), *map(turn.sh, commands)
    assert turn.play(*calls) == ("recipe_stalled", "")
    assert len(turn.asked) == 1
    assert "have not run it" in turn.asked[0]
    assert "Git may have n.py in its stash or on another branch" in turn.asked[0]


@one_way
@pytest.mark.parametrize(
    ("command", "name"),
    [
        ("mv n.py m.py; git stash -u", "m.py"),
        ("mkdir d && mv n.py d/ && git stash -u", "n.py"),
        ("mkdir d; git mv -f n.py d/m.py || mv n.py d/m.py; git stash -u", "m.py"),
    ],
)
def test_nor_because_it_got_a_new_name(turn: _Turn, command: str, name: str) -> None:
    turn.old("a.py", turn.good("o"))
    turn.commit()
    assert turn.play(turn.write("n.py", turn.good()), turn.sh(command)) == ("recipe_stalled", "")
    assert len(turn.asked) == 1
    assert f"Git may have {name} in its stash or on another branch" in turn.asked[0]


@one_way
@pytest.mark.parametrize("script", ["good", "quiet"])
@pytest.mark.parametrize("commands", _KEPT)
def test_nor_if_nobody_saw_how_its_run_ended(turn: _Turn, commands: list[str], script: str) -> None:
    turn.old("a.py", turn.good("o"))
    turn.commit()
    first, *more = commands
    calls = [turn.write("n.py", getattr(turn, script)()), turn.sh(f"python n.py | cat; {first}")]
    assert turn.play(*calls, *map(turn.sh, more)) == ("recipe_stalled", "a")
    assert len(turn.asked) == 1
    assert "n.py may have run, but" in turn.asked[0]
    assert "Git may have n.py in its stash or on another branch" in turn.asked[0]


@one_way
@pytest.mark.parametrize(
    ("path", "command"),
    [
        ("n.py", "rm n.py"),
        ("n.py", "rm -f ./n.py"),
        ("n.py", "rm n*.py"),
        ("n.py", "unlink n.py"),
        ("n.py", "git rm -q n.py"),
        ("n.py", "git -C . rm -q n.py"),
        ("n.py", "rm n.py; git commit -qam y"),
        ("n.py", "mv n.py n.txt"),
        ("n.py", "git mv n.py n.txt"),
        ("d/n.py", "rm d/n.py"),
        ("d/n.py", "rm d/*"),
        ("d/n.py", "rm -r d"),
        ("d/n.py", "rm -rf ./d*/"),
        ("d/n.py", "cd d && rm n.py"),
    ],
)
def test_a_script_that_the_turn_removes_holds_it_no_more_although_git_has_it(
    turn: _Turn, path: str, command: str
) -> None:
    turn.old("a.py", turn.good("o"))
    turn.old("d/x.txt", "")
    turn.commit()
    committed = turn.sh("git add . && git commit -qm x")
    assert turn.play(turn.write(path, turn.good()), committed, turn.sh(command)) == (
        "completed",
        "",
    )
    assert not turn.asked


@one_way
def test_nor_does_a_script_that_is_gone_and_that_git_never_had(turn: _Turn) -> None:
    turn.old("x.txt", "")
    turn.commit()
    gone = "python -c \"import os; os.remove('n.py')\""
    calls = turn.sh("git commit -q --allow-empty -m x"), turn.write("n.py", turn.good())
    assert turn.play(*calls, turn.sh(f"git stash list; {gone}")) == ("completed", "")
    assert not turn.asked


@one_way
@pytest.mark.parametrize(
    ("path", "command"),
    [
        ("n.py", "rm a.py"),
        ("n.py", "touch d/n.py; rm d/n.py"),
        ("n.py", "touch n.txt; rm n.t*"),
        ("n.py", "rm d/*"),
        ("n.py", "rm -r d"),
        ("n.py", "mv a.py b.txt"),
        ("n.py", "git rm -q a.py"),
        ("d/n.py", "rm d/x.txt"),
        ("d/n.py", "git -C d rm -q x.txt"),
        ("n.py", "git add n.py; git rm -q --cached n.py"),  # the file stays
    ],
)
def test_but_not_one_that_removes_another_file(turn: _Turn, path: str, command: str) -> None:
    turn.old("a.py", turn.good("o"))
    turn.old("d/x.txt", "")
    turn.commit()
    calls = turn.write(path, turn.good()), turn.sh(command), turn.sh("git stash -u")
    assert turn.play(*calls) == ("recipe_stalled", "")
    assert str(Path(path)) in turn.asked[0]


@pytest.mark.parametrize(
    ("script", "commands", "ends", "ran"),
    [
        # Where it is back the harness runs it, once.
        ("good", ["git checkout -q o"], "completed", "a"),
        ("good", ["git merge -q o"], "completed", "a"),
        ("quiet", ["git checkout -q o"], "recipe_stalled", "a"),
        # The model may run it there, and leave it again.
        ("good", ["git checkout -q o && python n.py && git checkout -q main"], "completed", "a"),
        ("good", ["git checkout -q o", "python n.py", "git checkout -q main"], "completed", "a"),
        (
            "good",
            ["git checkout -q o && python n.py && git checkout -q main", "git checkout -q o"],
            "completed",
            "a",
        ),
        (
            "quiet",
            ["git checkout -q o && python n.py && git checkout -q main"],
            "recipe_stalled",
            "a",
        ),
        (
            "quiet",
            ["git checkout -q o && python n.py; git checkout -q main"],
            "recipe_stalled",
            "a",
        ),
        # Or in another place.
        ("good", ["git worktree add -q ../w o && python ../w/n.py"], "completed", "a"),
        ("good", ["git worktree add -q ../w o && (cd ../w && python n.py)"], "completed", "a"),
        (
            "good",
            ["git worktree add -q ../w o", "python ../w/n.py", "git worktree remove ../w"],
            "completed",
            "a",
        ),
        ("good", ["git show o:n.py > m.py && python m.py"], "completed", "a"),
        ("quiet", ["git worktree add -q ../w o && python ../w/n.py"], "recipe_stalled", "a"),
        # None of these runs it.
        ("good", ["python n.py"], "recipe_stalled", ""),
        ("good", ["cp a.py ../n.py && python ../n.py"], "recipe_stalled", "o"),
        ("good", ["cp a.py ../n.py && python ../n.py; rm ../n.py"], "recipe_stalled", "o"),
        (
            "good",
            ["git worktree add -q ../w side && python ../w/n.py && git -C ../w checkout -q o"],
            "recipe_stalled",
            "s",
        ),
    ],
)
def test_a_script_that_git_has_can_be_run_where_it_is(
    turn: _Turn, script: str, commands: list[str], ends: str, ran: str
) -> None:
    turn.old("a.py", turn.good("o"))
    turn.commit()
    turn.old("n.py", turn.good("s"))  # another one, on another branch
    for line in ("checkout -q -b side", "add n.py", "commit -q -m s", "checkout -q main"):
        subprocess.run(["git", *line.split()], cwd=turn.root, check=True)
    calls = turn.write("n.py", getattr(turn, script)()), turn.sh(_LEFT)
    assert turn.play(*calls, *map(turn.sh, commands)) == (ends, ran)
    assert len(turn.asked) == (ends != "completed")


@one_way
@pytest.mark.parametrize(
    "command",
    [
        "python lib/n.py",
        "python a.py | cat",
        "git worktree add -q ../w o && python ../w/a.py",
    ],
)
def test_a_run_of_another_file_is_none_of_it(turn: _Turn, command: str) -> None:
    turn.old("a.py", turn.good("o"))
    turn.old("lib/n.py", turn.good("o"))
    turn.commit()
    calls = turn.write("n.py", turn.good()), turn.sh(_LEFT), turn.sh(command)
    assert turn.play(*calls) == ("recipe_stalled", "o")
    assert "have not run it" in turn.asked[0]


@one_way
def test_nor_is_a_run_that_was_over_before_the_file_got_its_text(turn: _Turn) -> None:
    turn.old("a.py", turn.good("o"))
    turn.old("lib/n.py", turn.good("o"))
    turn.commit()
    calls = turn.write("n.py", turn.good()), turn.sh(_LEFT)
    late = turn.sh("python lib/n.py && git show o:n.py > lib/n.py")
    assert turn.play(*calls, late) == ("recipe_stalled", "o")


@one_way
def test_a_script_that_changed_itself_has_not_run_as_it_is_now(turn: _Turn) -> None:
    """Nobody knows what a file held that the same command brought and ran, but for what git has."""
    itself = "open('s.py', 'a').write('# more\\n')\n"
    turn.old("s.py", turn.good("s") + itself)
    turn.commit()
    calls = turn.write("n.py", turn.good()), turn.sh(_LEFT)
    ran = turn.sh("git worktree add -q ../w o && cd ../w && python s.py")
    assert turn.play(*calls, ran, turn.sh("cp ../w/s.py c.py")) == ("recipe_stalled", "ss")
    assert ["c.py" in asked for asked in turn.asked] == [False]


def test_the_model_can_say_that_a_script_worked_which_ran_where_nobody_can_look(
    turn: _Turn,
) -> None:
    """It ran in a folder that the same command removes: nobody can read which text that was."""
    turn.old("a.py", turn.good("o"))
    turn.commit()
    there = "git worktree add -q ../w o && python ../w/n.py && git worktree remove --force ../w"
    calls = turn.write("n.py", turn.good()), turn.sh(_LEFT), turn.sh(there)
    turn.says = "n.py worked: yes, it wrote its mark."
    assert turn.play(*calls) == ("completed", "a")
    assert "n.py may have run, but" in turn.asked[0]
    assert "`n.py worked: yes, `" in turn.asked[0]


@pytest.mark.parametrize(
    ("commands", "ends", "ran"),
    [
        ([SUITE, _LEFT], "completed", ""),
        ([_LEFT, SUITE], "recipe_stalled", ""),
        ([SUITE + " > log.txt || true", _LEFT], "recipe_stalled", ""),
        ([SUITE, "echo '# more' >> n.py", _LEFT], "recipe_stalled", ""),
        # The suite counts for what is there: m.py. The model is asked about n.py alone.
        ([_LEFT, "echo 'x = 1' > m.py", SUITE], "recipe_stalled", ""),
        ([_LEFT, "echo 'x = 1' > m.py"], "recipe_stalled", ""),
    ],
)
def test_a_suite_counts_for_a_new_script_only_while_it_is_there(
    turn: _Turn, commands: list[str], ends: str, ran: str
) -> None:
    turn.old("test_a.py", "def test_it():\n    pass\n")
    turn.commit()
    calls = turn.sh(SUITE), turn.write("n.py", turn.good()), *map(turn.sh, commands)
    assert turn.play(*calls) == (ends, ran)
    assert len(turn.asked) == (ends != "completed")
    assert all("n.py" in asked and "m.py" not in asked for asked in turn.asked)


@one_way
@pytest.mark.parametrize(
    ("commands", "ran"),
    [
        (["N", "cp n.py m.py && python m.py", _LEFT], "n"),
        (["N", "git stash -u", "git stash pop && python n.py && cp n.py m.py", "RM"], "n"),
        (["N git stash -u", "M"], "n"),
        # Another text has taken its place.
        (["N", "git stash -u", "N2"], "2"),
        # Nobody could read its text, but the run that somebody saw was of it.
        (["cp a.py n.py && python n.py && git stash -u"], "o"),
        (
            [f"cp a.py n.py && {_LEFT}", "git checkout -q o && python n.py && git checkout -q -"],
            "o",
        ),
    ],
)
def test_nobody_is_asked_about_a_text_that_has_worked(
    turn: _Turn, commands: list[str], ran: str
) -> None:
    turn.old("a.py", turn.good("o"))
    turn.commit()
    texts = {
        "N2": turn.here("n.py", turn.good("2")),
        "N": turn.here("n.py", turn.good("n")),
        "M": turn.here("m.py", turn.good("n")),
        "RM": "python -c 'import os; os.remove(\"m.py\")'",
    }
    calls = [turn.sh(re.sub(r"^(N2?|M|RM)\b", lambda m: texts[m[0]], c)) for c in commands]
    assert turn.play(*calls) == ("completed", ran)
    assert not turn.asked


@one_way
def test_but_about_one_whose_run_nobody_saw_to_its_end(turn: _Turn) -> None:
    turn.old("a.py", turn.good("o"))
    turn.commit()
    calls = (
        turn.write("n.py", turn.good()),
        turn.sh("git stash -u"),
        turn.write("m.py", turn.good()),
    )
    assert turn.play(*calls, turn.sh("python m.py | tail -3")) == ("recipe_stalled", "a")
    assert "Git may have n.py in its stash" in turn.asked[0]


def test_nor_is_a_server_asked_about_that_still_runs(tmp_path: Path) -> None:
    script = tmp_path / "a.sh"
    script.write_text("read x\n", encoding="utf-8")
    status = "running"
    cursor = RecipeCursor(
        enabled=True, workspace_root=tmp_path, background_run=lambda _: (status, None, "")
    )
    _observe(cursor, "tee a.sh")
    _observe(cursor, "./a.sh", background=True, task_id="t", exit_code=None)
    script.unlink()
    _observe(cursor, "git stash -u")
    assert not cursor.needs_verification()


@pytest.mark.parametrize("ran", ["", "python a.py | cat; python b.py | cat; python c.py | cat;"])
def test_one_question_is_about_all_that_git_took_along(turn: _Turn, ran: str) -> None:
    turn.old("x.txt", "")
    turn.commit()
    calls = [turn.write(f"{name}.py", turn.good(name)) for name in "abc"]
    ends = "recipe_stalled", "abc" if ran else ""
    assert turn.play(*calls, turn.sh(f"{ran} git stash -u")) == ends
    assert len(turn.asked) == 1
    assert ("a.py, b.py and c.py may have run, but" in turn.asked[0]) == bool(ran)
    assert "Git may have a.py, b.py and c.py in its stash or on another" in turn.asked[0]


@one_way
def test_and_about_what_ran_with_it_and_stayed(turn: _Turn) -> None:
    turn.old("x.txt", "")
    turn.commit()
    calls = turn.write("a.py", turn.good("a")), turn.write("b.py", turn.good("b"))
    ran = turn.sh("python a.py | cat; python b.py | cat; git stash push -u b.py")
    assert turn.play(*calls, ran) == ("recipe_stalled", "ab")
    assert len(turn.asked) == 1
    assert "b.py and a.py may have run, but" in turn.asked[0]
    assert "Git may have b.py in its stash or on another branch" in turn.asked[0]


@one_way
def test_but_not_about_one_that_ran_and_one_that_did_not(turn: _Turn) -> None:
    turn.old("x.txt", "")
    turn.commit()
    calls = turn.write("a.py", turn.good("a")), turn.write("b.py", turn.good("b"))
    assert turn.play(*calls, turn.sh("python a.py | cat; git stash -u")) == ("recipe_stalled", "a")
    assert ["may have run" in asked for asked in turn.asked] in ([True, False], [False, True])


@one_way
def test_each_script_that_git_took_along_by_itself_is_asked_about(turn: _Turn) -> None:
    """There are more of them than attempts for one script (ADR-0135)."""
    turn.old("x.txt", "")
    turn.commit()
    calls = []
    for name in "abcde":
        calls += [turn.write(f"{name}.py", turn.good(name))]
        calls += [turn.sh(f"python {name}.py | cat; git stash -u")]
    assert turn.play(*calls) == ("recipe_stalled", "abcde")
    assert [asked.count("may have run") for asked in turn.asked] == [1] * 5


def test_what_git_has_is_released_as_well(cursor: RecipeCursor, tmp_path: Path) -> None:
    """A hook that refuses the end of the turn takes over what is unfinished (ADR-0244)."""
    script = tmp_path / "a.sh"
    script.write_text("true\n", encoding="utf-8")
    _observe(cursor, "tee a.sh")
    script.unlink()
    _observe(cursor, "git stash -u")
    assert cursor.needs_verification()
    assert cursor.unrun_target() is None
    assert cursor.can_nudge()
    cursor.nudge()
    assert not cursor.can_nudge()
    assert cursor.stand_down() == [str(script)]
    assert not cursor.needs_verification()


@pytest.mark.parametrize(
    ("first", "ends", "ran"), [("good", "completed", "ab"), ("quiet", "recipe_stalled", "ab")]
)
def test_a_text_that_the_turn_writes_again_has_run(
    turn: _Turn, first: str, ends: str, ran: str
) -> None:
    """The harness ran it again before ADR-0461."""
    write, again = (turn.write("a.py", getattr(turn, first)()) for _ in range(2))
    other = turn.write("a.py", turn.good("b"))
    calls = write, turn.sh("python a.py"), other, turn.sh("python a.py"), again
    assert turn.play(*calls) == (ends, ran)


@one_way
@pytest.mark.parametrize(
    "command",
    [
        "{}mkdir -p out && mv a.py out/ && python out/a.py",
        "{}mkdir -p out && mv a.py out; python out/a.py",
        "mkdir -p x/y; {}mv a.py x; mv x/a.py x/y; python x/y/a.py",
        '{}mkdir "$PWD/out"; mv a.py "$PWD/out"; python out/a.py',
        "D=out; mkdir $D; {}mv a.py $D/; python out/a.py",
        "D=out; mkdir $D; {}mv a.py $D/b.py; python $D/b.py",
        "{}mv a.py b.py; mv b.py c.py; python c.py",
    ],
)
@pytest.mark.parametrize(("text", "ends"), [("good", "completed"), ("quiet", "recipe_stalled")])
@pytest.mark.parametrize("background", [False, True])
def test_a_script_that_is_written_moved_and_run_in_one_command_is_followed(
    turn: _Turn, command: str, text: str, ends: str, background: bool
) -> None:
    """Also if the command failed then, or while it still runs, and no file tells where it is."""
    line = command.replace("{}", turn.here("a.py", getattr(turn, text)()))
    assert turn.play(turn.sh(line, run_in_background=background)) == (ends, "a")


@pytest.mark.parametrize(
    "command",
    [
        "{}python -c \"import os; os.mkdir('out')\"; mv a.py out/",  # the slash says what `out` is
        "D=out; mkdir $D; {}cp a.py $D/",  # and the original stays where it was
    ],
)
def test_the_harness_finds_what_a_command_in_the_background_wrote(
    turn: _Turn, command: str
) -> None:
    line = command.replace("{}", turn.here("a.py", turn.good())) + "; touch over"
    waits = turn.sh("until [ -f over ]; do sleep 0.1; done; sleep 0.3")
    assert turn.play(turn.sh(line, run_in_background=True), waits) == ("completed", "a")


@pytest.mark.parametrize(
    ("command", "ends", "ran", "questions"),
    [
        ("{}mv a.py b.py; false", "completed", "a", 0),
        ("{}mkdir out; mv a.py out; false", "completed", "a", 0),
        # Whether it was that run which failed, only the model can tell.
        ("{}python a.py && mv a.py b.py && false", "recipe_stalled", "a", 1),
        ("false && {}mv a.py b.py", "completed", "", 0),
        ("mkdir out; false && {}mv a.py out", "completed", "", 0),
        ("{}python a.py; rm a.py; false", "completed", "a", 0),
        # Nor can the harness find it. One question is enough.
        ("D=out; mkdir $D; {}mv a.py $D/", "recipe_stalled", "", 1),
    ],
)
def test_so_is_one_that_a_command_moved_which_failed(
    turn: _Turn, command: str, ends: str, ran: str, questions: int
) -> None:
    line = command.replace("{}", turn.here("a.py", turn.good()))
    assert turn.play(turn.sh(line)) == (ends, ran)
    assert len(turn.asked) == questions


@one_way
@pytest.mark.parametrize("behind", [False, True], ids=["awaited", "in the background"])
@pytest.mark.parametrize(
    "command",
    [
        "git mv a.py old.py",
        "cp -n a.py old.py; true",
        "mv -n a.py sub/; true",
        "[ -f sub/a.py ] || cp a.py sub/a.py",
        "false && mv a.py old.py; true",
        "cat nosuch && cd sub\nmv ../a.py .; true",
    ],
)
def test_an_old_script_that_a_move_left_alone_is_not_run(
    turn: _Turn, command: str, behind: bool
) -> None:
    for path in ("old.py", "sub/a.py"):
        turn.old(path, turn.good("o"))
    write = turn.write("a.py", turn.good())
    move = turn.sh(command, run_in_background=behind)
    assert turn.play(turn.sh("git init -q"), write, move) == ("completed", "a")
    turn.log.unlink()
    assert turn.play(write, turn.sh("python a.py"), move) == ("completed", "a")


@one_way
@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(
    ("command", "text", "ends"),
    [
        ("python fix.py && python a.py && mv a.py b.py", "good", "recipe_stalled"),
        ("python a.py && python fix.py && mv a.py b.py", "good", "recipe_stalled"),
        ("python fix.py; python a.py | tail -3; mv a.py b.py", "quiet", "recipe_stalled"),
        ("python fix.py; bash tool.sh", "good", "recipe_stalled"),
        # Nothing has run it yet.
        ("python fix.py && mv a.py b.py", "good", "completed"),
        ("python fix.py && mv a.py b.py", "quiet", "recipe_stalled"),
    ],
)
def test_a_script_that_a_program_changed_too_may_have_run_before_it_moved(
    turn: _Turn, command: str, text: str, ends: str, background: bool
) -> None:
    """In which order that was, only the model can tell. It is not run again."""
    turn.old("fix.py", "open('a.py', 'a').write('# more\\n')\n")
    turn.old("tool.sh", f"{PYTHON} a.py\nmv a.py b.py\n")
    write = turn.write("a.py", getattr(turn, text)())
    assert turn.play(write, turn.sh(command, run_in_background=background)) == (ends, "a")


@pytest.mark.parametrize(
    ("command", "ends", "ran"),
    [
        ("python old.py && sed -i 's/@@/x/' old.py", "recipe_stalled", "o"),  # nothing to change
        ("python old.py && echo '# more' >> old.py", "completed", "oo"),
        ("sed -i 's/@@/x/' old.py", "completed", "o"),
    ],
)
def test_an_old_script_that_ran_and_was_edited_in_one_command_is_asked_about(
    turn: _Turn, command: str, ends: str, ran: str
) -> None:
    turn.old("old.py", turn.good("o"))
    assert turn.play(turn.sh(command)) == (ends, ran)


@one_way
@pytest.mark.parametrize(
    ("command", "ends", "ran"),
    [
        ("cp old.py b.py && false", "completed", ""),
        ("mv old.py b.py; false", "completed", ""),
        ("cp old.py old.bak && mv old.bak old.py && false", "completed", ""),
        ("sed -i 's/@@/x/' old.py && grep -q x= old.py", "completed", ""),
        ("python old.py && sed -i 's/@@/x/' old.py && false", "completed", "o"),
        ("sed -i 's/@@/x/' old.py && python3.99 old.py", "completed", ""),
        ("cp old.py b.py && python old.py && false", "completed", "o"),
        # That the turn did write, and here the script ran as `sed` or `cp` left it.
        ("echo '# more' >> old.py; false", "completed", "o"),
        ("sed -i 's/@@/x/' old.py && python old.py && false", "recipe_stalled", "o"),
        ("cp old.py b.py && python b.py && false", "recipe_stalled", "o"),
    ],
)
def test_an_old_script_that_a_failed_command_may_have_left_alone_is_not_run(
    turn: _Turn, command: str, ends: str, ran: str
) -> None:
    turn.old("old.py", turn.good("o"))
    assert turn.play(turn.sh(command)) == (ends, ran)


@pytest.mark.parametrize("ends", ["true", "false"])
def test_a_copy_that_may_do_something_else_gets_its_run_whatever_the_command_ended_with(
    turn: _Turn, ends: str
) -> None:
    text = turn.good() + "print(__file__)\n"
    calls = turn.write("a.py", text), turn.sh("python a.py")
    copies = turn.sh(f"mkdir sub; cp a.py sub/b.py; {ends}")
    assert turn.play(*calls, copies) == ("completed", "aa")


@pytest.mark.parametrize(
    ("command", "ran"),
    [
        ("ls", "a"),
        ("sed -i 's/@@/x/' a.py", "a"),
        ("cp old.py a.py", "o"),
        ("cp a.py b.py", "a"),
        ("mv a.py b.py", "a"),
    ],
)
def test_a_script_of_the_turn_is_held_on_if_the_command_that_changed_it_failed(
    turn: _Turn, command: str, ran: str
) -> None:
    turn.old("old.py", turn.quiet("o"))
    calls = turn.write("a.py", turn.quiet() + "# @@\n"), turn.sh(f"{command}; false")
    assert turn.play(*calls) == ("recipe_stalled", ran)


@pytest.mark.parametrize("line", ["bash tool.sh", "python a.py; bash tool.sh"])
def test_a_script_that_a_foreign_one_moves_is_still_the_turns(turn: _Turn, line: str) -> None:
    turn.old("tool.sh", "mv a.py b.py\n")
    assert turn.play(turn.write("a.py", turn.quiet()), turn.sh(line)) == ("recipe_stalled", "a")


def test_a_test_does_not_get_the_run_of_a_script(turn: _Turn) -> None:
    text = f"def test_it():\n    {turn.good('t')}"
    calls = turn.write("a.py", text), turn.sh("python a.py"), turn.sh("cp a.py test_a.py")
    assert turn.play(*calls) == ("completed", "t")


# ── a change that no command names ───────────────────────────────────────────────


def test_a_script_that_another_one_changed_is_run_again(turn: _Turn) -> None:
    fix = turn.write("fix.py", "open('a.py', 'a').write('raise SystemExit(2)\\n')\n")
    calls = turn.write("a.py", turn.good()), turn.sh("python a.py"), fix, turn.sh("python fix.py")
    assert turn.play(*calls) == ("recipe_stalled", "aa")


def test_a_script_that_was_changed_and_run_in_one_command_is_done(turn: _Turn) -> None:
    fix = turn.write("fix.py", "open('a.py', 'a').write('# more\\n')\n")
    both = turn.sh("python fix.py && python a.py")
    assert turn.play(turn.write("a.py", turn.good()), fix, both) == ("completed", "a")


def test_a_script_that_was_run_and_changed_in_one_command_is_asked_about(turn: _Turn) -> None:
    """The run may have been in front of the change or behind it, as far as anybody can tell."""
    fix = turn.write("fix.py", "open('a.py', 'a').write('raise SystemExit(2)\\n')\n")
    calls = turn.write("a.py", turn.good()), fix, turn.sh("python a.py && python fix.py")
    assert turn.play(*calls) == ("recipe_stalled", "a")
    assert "a.py may have run" in turn.asked[0]


def test_a_doubtful_run_behind_the_change_is_asked_about(turn: _Turn) -> None:
    fix = turn.write("fix.py", "open('a.py', 'a').write('raise SystemExit(2)\\n')\n")
    writes = turn.write("a.py", turn.good()), turn.write("lint.py", "print('fine')\n"), fix
    line = turn.sh("python a.py && python fix.py && python lint.py a.py")
    assert turn.play(*writes, line) == ("recipe_stalled", "a")
    assert "a.py may have run" in turn.asked[0]


def test_a_pattern_that_changed_a_script_arms_the_gate_again(turn: _Turn) -> None:
    edit = turn.sh("sed -i 's/$/ # more/' *.py")
    calls = turn.write("a.py", turn.good()), turn.sh("python a.py"), edit
    assert turn.play(*calls) == ("completed", "aa")


# ── a script is known by where it is ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "run", ["python x/run.py", "cd x && python run.py", "(cd x; python run.py)"]
)
def test_the_run_of_one_script_is_none_of_its_namesake(turn: _Turn, run: str) -> None:
    writes = turn.write("x/run.py", turn.good()), turn.write("y/run.py", turn.quiet("b"))
    assert turn.play(*writes, turn.sh(run)) == ("recipe_stalled", "ab")


def test_two_scripts_of_one_name_each_need_their_run(turn: _Turn) -> None:
    writes = turn.write("x/run.py", turn.good()), turn.write("y/run.py", turn.good("b"))
    runs = turn.sh("python x/run.py"), turn.sh("cd y && python run.py")
    assert turn.play(*writes, *runs) == ("completed", "ab")


def test_an_old_file_of_the_same_name_is_not_the_script(turn: _Turn) -> None:
    turn.old("old/run.py", "")
    calls = turn.write("run.py", turn.quiet()), turn.sh("python old/run.py")
    assert turn.play(*calls) == ("recipe_stalled", "a")


@one_way
@pytest.mark.parametrize("behind", [False, True], ids=["awaited", "in the background"])
def test_neither_is_one_that_was_there_for_a_moment(turn: _Turn, behind: bool) -> None:
    """When the gate looks, the file that ran is no longer there, or not yet."""
    turn.old("make.py", f"open('run.py', 'w').write({turn.good('m')!r})\n")
    turn.old("clean.py", "import os\nos.remove('run.py')\n")
    line = "python make.py && python run.py && python clean.py"
    line = f"sleep 1 && {line}" if behind else line
    calls = turn.write("x/run.py", turn.quiet()), turn.sh(line, run_in_background=behind)
    assert turn.play(*calls) == ("recipe_stalled", "m")
    assert "run.py may have run" in turn.asked[0]


def test_a_script_is_found_by_its_full_path_too(turn: _Turn) -> None:
    run = turn.sh(f"cd / && python {shlex.quote((turn.root / 'a.py').as_posix())}")
    assert turn.play(turn.write("a.py", turn.good()), run) == ("completed", "a")


@pytest.mark.parametrize(
    ("path", "run"),
    [
        ("sub/a.py", "python link/a.py"),
        ("sub/a.py", "python link/a.py | tail -3"),  # counts for the very script, not for a copy
        ("sub/go.sh", "bash link/go.sh"),  # what a script of the turn writes needs its run too
    ],
)
def test_a_script_is_found_through_a_link(turn: _Turn, path: str, run: str) -> None:
    (turn.root / "sub").mkdir()
    try:
        (turn.root / "link").symlink_to(turn.root / "sub", target_is_directory=True)
    except OSError:
        pytest.skip("this system makes no links")
    text = turn.good() if path == "sub/a.py" else turn.here("a.py", turn.good())
    assert turn.play(turn.write(path, text), turn.sh(run)) == ("completed", "a")


#: Behind the first nobody can tell from the words where the shell is. The second only it knows.
_SOMEWHERE = ["mkdir -p sub; test -d sub && cd sub; ", "mkdir -p sub; X=sub; cd $X; "]


@one_way
@pytest.mark.parametrize(
    "line",
    [
        "mkdir -p sub && cd sub && {}",
        _SOMEWHERE[0] + "{}",
        "mkdir sub; cd nosuch || cd sub\n{}",
        "mkdir sub; cd nosuch 2> /dev/null; cd sub\n{}",
        "mkdir sub; cd sub && cat nosuch\n{}",
    ],
)
@pytest.mark.parametrize("behind", ["", "touch ../a.py"])
def test_a_script_written_in_another_folder_is_run_there(
    turn: _Turn, line: str, behind: str
) -> None:
    first = turn.write("a.py", turn.good("r")), turn.sh("python a.py")
    second = turn.sh(line.replace("{}", turn.here("a.py", turn.good())) + behind)
    assert turn.play(*first, second) == ("completed", "ra")


@pytest.mark.parametrize("to", _SOMEWHERE)
@pytest.mark.parametrize("run", ["python sub/a.py", "cd sub && python a.py", "{}python a.py"])
def test_a_script_written_nobody_knows_where_gets_its_run(turn: _Turn, to: str, run: str) -> None:
    write = turn.sh(to + turn.here("a.py", turn.good()))
    assert turn.play(write, turn.sh(run.replace("{}", to))) == ("completed", "a")


@pytest.mark.parametrize(
    "line",
    [
        _SOMEWHERE[0] + "{}",
        "mkdir sub; cd nosuch || cd sub\n{}",
        "mkdir -p sub/x && cd sub/x; {}",
        "mkdir -p sub/x; cd sub; {}",
    ],
)
def test_so_is_one_that_the_background_wrote_there(turn: _Turn, line: str) -> None:
    first = turn.write("a.py", turn.good("r")), turn.sh("python a.py")
    second = line.replace("{}", turn.here("a.py", turn.good()))
    assert turn.play(*first, turn.sh(second, run_in_background=True)) == ("completed", "ra")


@one_way
@pytest.mark.parametrize("behind", [False, True], ids=["awaited", "in the background"])
@pytest.mark.parametrize(
    ("line", "ends", "ran"),
    [
        ("{}", "recipe_stalled", "r"),  # the other one is not run a second time in its place
        ("{}python a.py", "completed", "ra"),
        ("X=.; cd $X; {}", "completed", "ra"),
        ("X=.; cd $X; echo '# more' >> a.py", "completed", "rr"),
    ],
)
def test_a_script_of_the_same_name_that_is_nobody_knows_where_is_another_one(
    turn: _Turn, line: str, ends: str, ran: str, behind: bool
) -> None:
    first = turn.write("a.py", turn.good("r")), turn.sh("python a.py")
    line = line if "X=" in line else _SOMEWHERE[1] + line
    second = turn.sh(line.replace("{}", turn.here("a.py", turn.good())), run_in_background=behind)
    assert turn.play(*first, second) == (ends, ran)


@pytest.mark.parametrize("behind", [False, True], ids=["awaited", "in the background"])
def test_a_run_nobody_knows_where_that_failed_is_not_run_again(turn: _Turn, behind: bool) -> None:
    line = _SOMEWHERE[1] + turn.here("a.py", turn.quiet()) + "python a.py"
    assert turn.play(turn.sh(line, run_in_background=behind)) == ("recipe_stalled", "a")


@one_way
@pytest.mark.parametrize("behind", [False, True], ids=["awaited", "in the background"])
@pytest.mark.parametrize(("text", "reason"), [("good", "completed"), ("quiet", "recipe_stalled")])
@pytest.mark.parametrize(
    "front",
    [
        "cd nosuch\n",
        "cd nosuch && ls\n",
        "cd nosuch || true\n",
        "cd sub && cd ../nosuch; cd .. && ls\n",
        "mkdir sub && cd sub\n",  # it is there, so `mkdir` fails
        "cat nosuch && cd sub\n",
    ],
)
def test_a_script_written_behind_a_cd_that_failed_is_held_where_it_is(
    turn: _Turn, front: str, text: str, reason: str, behind: bool
) -> None:
    turn.old("sub/old.txt", "")
    write = front + turn.here("a.py", getattr(turn, text)())
    assert turn.play(turn.sh(write, run_in_background=behind)) == (reason, "a")
    turn.log.unlink()
    both = turn.sh(write + "python a.py", run_in_background=behind)
    assert turn.play(both) == (reason, "a")  # not run a second time


@one_way
@pytest.mark.parametrize("behind", [False, True], ids=["awaited", "in the background"])
@pytest.mark.parametrize(
    ("line", "ends", "ran"),
    [
        ("cat nosuch && cd sub\n{good}", "completed", "ra"),
        ("cat nosuch && cd sub\n{quiet}", "recipe_stalled", "ra"),
        ("cat nosuch && cd sub\n{good}mv a.py b.py", "completed", "ra"),
        ("cat nosuch && cd sub\necho '# more' >> a.py", "completed", "rr"),
        ("cat nosuch || cd sub\necho '# more' >> a.py", "completed", "ro"),
        ("cat nosuch && cd sub\nsed -i 's/$/ /' a.py", "completed", "rr"),
        ("cat nosuch && cd sub\necho >> a.py", "completed", "r"),  # it does the same
        ("for d in nosuch sub; do cd $d; {good}done", "completed", "ra"),
        ('D=$(echo sub); cd "$D"; {good}', "recipe_stalled", "r"),
        # These wrote nothing.
        ("cd nosuch 2> /dev/null && {good}", "completed", "r"),
        ("cat nosuch && cd sub\ncat > no/a.py <<< 'x = 1'\nls", "completed", "r"),
    ],
)
def test_an_older_script_of_its_name_is_not_taken_for_it(
    turn: _Turn, line: str, ends: str, ran: str, behind: bool
) -> None:
    """What a command wrote is not what was there before in the folder that its words lead to."""
    turn.old("sub/a.py", turn.good("o"))
    first = turn.write("a.py", turn.good("r")), turn.sh("python a.py")
    for text in ("good", "quiet"):
        line = line.replace(f"{{{text}}}", turn.here("a.py", getattr(turn, text)()))
    assert turn.play(*first, turn.sh(line, run_in_background=behind)) == (ends, ran)


@one_way
@pytest.mark.parametrize("behind", [False, True], ids=["awaited", "in the background"])
@pytest.mark.parametrize(("text", "ends"), [("good", "completed"), ("quiet", "recipe_stalled")])
@pytest.mark.parametrize("moved", [False, True], ids=["written", "moved"])
def test_nor_is_it_if_the_turn_has_no_other_one(
    turn: _Turn, moved: bool, text: str, ends: str, behind: bool
) -> None:
    turn.old("sub/b.py", turn.good("o"))
    text = getattr(turn, text)()
    line = "cat nosuch && cd sub\n" + ("mv a.py b.py" if moved else turn.here("b.py", text))
    first = [turn.write("a.py", text)] if moved else []
    assert turn.play(*first, turn.sh(line, run_in_background=behind)) == (ends, "a")


def test_a_script_is_held_that_a_program_goes_on_to_change(turn: _Turn) -> None:
    turn.old("sub/fix.py", "open('a.py', 'a').write('# more\\n')\n")
    line = "cd sub; " + turn.here("a.py", turn.good()) + "python fix.py"
    assert turn.play(turn.sh(line, run_in_background=True)) == ("completed", "a")


@pytest.mark.parametrize("behind", [False, True], ids=["awaited", "in the background"])
def test_a_script_that_nobody_can_find_is_asked_about(turn: _Turn, behind: bool) -> None:
    turn.old("sub/old.txt", "")
    line = 'D=$(echo sub); cd "$D"; ' + turn.here("a.py", turn.good())
    assert turn.play(turn.sh(line, run_in_background=behind)) == ("recipe_stalled", "")
    assert len(turn.asked) == 1


@one_way
@pytest.mark.parametrize(
    ("line", "ends"),
    [
        ("{good}false", "completed"),
        ("{quiet}false", "recipe_stalled"),
        ("{quiet}python a.py", "recipe_stalled"),
        ("{good}mv a.py b.py; false", "completed"),
    ],
)
def test_a_script_behind_a_cd_that_nobody_hears_is_held_where_it_is(
    turn: _Turn, line: str, ends: str
) -> None:
    """Also if the command failed, and the shell may have been there for all that it says."""
    for text in ("good", "quiet"):
        line = line.replace(f"{{{text}}}", turn.here("a.py", getattr(turn, text)()))
    assert turn.play(turn.sh("cd nosuch 2> /dev/null; " + line)) == (ends, "a")


@posix  # Git Bash alone knows where `/no` would be
@one_way
@pytest.mark.parametrize(
    "command",
    [
        "cd /no/such 2> /dev/null; python a.py",
        "cd /no/such &> /dev/null && ls; python a.py",
        "cd /no/such 2> /dev/null; {}python a.py",
        "cd /no/such 2> /dev/null; cd /no/such; python a.py",
        "cd nosuch 2> /dev/null; python a.py",
    ],
)
def test_a_cd_that_nobody_hears_has_failed_if_its_folder_never_was(
    turn: _Turn, command: str
) -> None:
    line = command.replace("{}", turn.here("a.py", turn.good()))
    write = turn.write("a.py", turn.good())
    aged = turn.sh("touch -d 2020-01-01 .")  # no file has come or gone here for long
    assert turn.play(write, aged, turn.sh(line)) == ("completed", "a")
    assert not turn.asked


@posix
@one_way
@pytest.mark.parametrize(
    ("command", "behind"),
    [
        ("cd sub 2> /dev/null; python a.py && rm -r ../sub", False),
        ("cd sub 2> /dev/null; python a.py && mv ../sub ../x", False),
        # In the background it may still come to be there.
        ("sleep 0.5; cp -r sub x; cd x 2> /dev/null; python a.py", True),
    ],
)
def test_but_not_if_it_was_there_or_may_be_yet(turn: _Turn, command: str, behind: bool) -> None:
    turn.old("sub/a.py", turn.good("o"))
    calls = turn.write("a.py", turn.good()), turn.sh("touch -d 2020-01-01 .")
    line = turn.sh(command, run_in_background=behind)
    assert turn.play(*calls, line) == ("recipe_stalled", "o")  # `a.py` has not run


def test_a_run_behind_a_cd_that_failed_is_known(turn: _Turn) -> None:
    write = turn.write("a.py", turn.good() + "import os\nos.mkdir('made')\n")
    run = turn.sh("cd nosuch && cp b.py a.py\npython a.py")
    assert turn.play(write, run, write) == ("completed", "a")
    assert not turn.asked


@one_way
@pytest.mark.parametrize(
    ("line", "ends", "ran"),
    [
        ("mkdir -p sub && cd sub; python a.py", "completed", "ar"),
        ("cd no/sub; cd sub; python a.py", "completed", "ar"),
        # The folder is gone again. The shell complained about `bc`, not about `b`.
        pytest.param(
            "mkdir b; cd bc; cd b; rmdir ../b; python ../sub/a.py", "completed", "ar", marks=posix
        ),
        pytest.param(  # ...nor did `cat`
            "mkdir b; cd b; cat b; rmdir ../b; python ../sub/a.py", "completed", "ar", marks=posix
        ),
        # Nobody knows to which of the two it could not go.
        pytest.param(
            "mkdir -p b/x; cp old.py b/x/a.py; cd no/x; cd b/x; python a.py && rm -r ../../b",
            "recipe_stalled",
            "o",
            marks=posix,
        ),
    ],
)
def test_of_two_scripts_of_one_name_the_folder_tells_which_one_ran(
    turn: _Turn, line: str, ends: str, ran: str
) -> None:
    turn.old("old.py", turn.good("o"))
    first = turn.write("a.py", turn.good("r")), turn.write("sub/a.py", turn.good())
    assert turn.play(*first, turn.sh(line)) == (ends, ran)


def test_an_old_file_is_not_run_in_its_place(turn: _Turn) -> None:
    turn.old("a.py", turn.good("o"))
    write = turn.sh(_SOMEWHERE[1] + turn.here("a.py", turn.good()))
    assert turn.play(write) == ("recipe_stalled", "")
    ran = turn.sh("python a.py")  # nor is its run that of the new one
    assert turn.play(turn.sh(_SOMEWHERE[1] + turn.here("a.py", turn.good())), ran) == (
        "recipe_stalled",
        "o",
    )


# ── a script that is not there ───────────────────────────────────────────────────


def test_a_script_that_was_run_and_removed_holds_no_turn(turn: _Turn) -> None:
    probe = turn.sh(turn.here("t.py", turn.good()) + "python t.py\nrm t.py")
    assert turn.play(probe) == ("completed", "a")


def test_neither_does_one_that_never_ran_nor_one_that_was_never_written(turn: _Turn) -> None:
    assert turn.play(turn.write("t.py", turn.good()), turn.sh("rm t.py")) == ("completed", "")
    unwritten = turn.sh("false && " + turn.here("t.py", turn.good()))
    assert turn.play(unwritten) == ("completed", "")


@pytest.mark.parametrize("behind", [False, True], ids=["awaited", "in the background"])
@pytest.mark.parametrize("line", ["[ -f a.py ] || {}", "false && {}", "false && {}true"])
def test_an_old_script_that_was_not_written_after_all_is_not_run(
    turn: _Turn, line: str, behind: bool
) -> None:
    turn.old("a.py", turn.good("o"))
    write = turn.sh(line.replace("{}", turn.here("a.py", turn.good())), run_in_background=behind)
    assert turn.play(write) == ("completed", "")


def test_nor_is_one_that_was_not_edited_after_all(turn: _Turn) -> None:
    turn.old("a.py", turn.good("o"))
    assert turn.play(turn.sh("grep -q @@ a.py && sed -i 's/@@/x/' a.py")) == ("completed", "")


@pytest.mark.parametrize("text", ["quiet", "loud"])
@pytest.mark.parametrize("removal", ["rm t.py", "rm t.py && false && {}"])
def test_one_that_failed_does_although_it_was_removed(turn: _Turn, text: str, removal: str) -> None:
    written = turn.write("t.py", getattr(turn, text)())
    removed = turn.sh(removal.replace("{}", turn.here("t.py", turn.good())))
    assert turn.play(written, turn.sh("python t.py"), removed) == ("recipe_stalled", "a")


def test_a_failure_that_the_removal_hides_is_read_from_the_output(turn: _Turn) -> None:
    probe = turn.sh(turn.here("t.py", turn.loud()) + "python t.py\nrm t.py")
    assert turn.play(probe) == ("recipe_stalled", "a")


# ── what a green suite covers ────────────────────────────────────────────────────


@one_way
@pytest.mark.parametrize(
    ("line", "background", "ran"),
    [
        ("{}python p.py; rm p.py", False, "tp"),
        ("python -m pytest -q && {}python p.py; rm p.py", False, "ttp"),
        ("false && {}true", False, "t"),
        ("sed -i 's/@@/x/' a.py", True, "t"),
        ("python fix.py && python -m pytest -q", False, "tt"),
        ("{}python p.py", False, "tpt"),  # a script that stays is one that it did not see
        ("echo '# more' >> a.py", False, "tat"),
        ("python -m pytest -q && python fix.py", False, "ttat"),
        ("mv a.py b.py", False, "tat"),  # what imports it finds it no more
    ],
)
def test_a_suite_covers_what_is_there_as_it_saw_it(
    turn: _Turn, line: str, background: bool, ran: str
) -> None:
    turn.old("fix.py", "open('a.py', 'a').write('# more\\n')\n")
    test = turn.write("test_a.py", turn.good("t") + "def test_it():\n    pass\n")
    probe = line.replace("{}", turn.here("p.py", turn.good("p")))
    calls = turn.write("a.py", turn.good()), test, turn.sh("python -m pytest -q")
    assert turn.play(*calls, turn.sh(probe, run_in_background=background)) == ("completed", ran)


# ── an exit status that is lost ──────────────────────────────────────────────────

_WENT_ON = """import traceback
try:
    1 / 0
except ZeroDivisionError:
    traceback.print_exc()
print("went on")
"""


@one_way
@pytest.mark.parametrize(
    ("text", "command", "ends"),
    [
        ("good", 'python a.py; echo "exit=$?"', "completed"),
        ("quiet", 'python a.py; echo "exit=$?"', "recipe_stalled"),
        ("good", "python a.py || echo failed", "completed"),
        ("quiet", "python a.py || echo failed", "recipe_stalled"),
        ("loud", "python a.py 2>&1 | tail -5", "recipe_stalled"),
        ("loud", "python a.py || true", "recipe_stalled"),
        ("loud", "python a.py || ls", "recipe_stalled"),
        ("loud", "time python a.py || true", "recipe_stalled"),
        ("loud", "time -p python a.py | cat", "recipe_stalled"),
        ("good", "python3.99 a.py || python a.py", "completed"),
        ("quiet", "python3.99 a.py || python a.py | tail -3", "recipe_stalled"),
        ("good", "chmod +x a.py && python a.py || true", "completed"),
        ("good", "mkdir -p b && cp a.py b/ && cd b && python a.py", "completed"),
        ("good", "x=$(python a.py)", "completed"),
        ("good", "cat ./a.py | python - | tail -3", "completed"),
        ("loud", "cat a.py | python - 2>&1 | tail -3", "recipe_stalled"),
        ("good", "set -e\npython a.py\necho done", "completed"),
        ("good", "time (cd . && python a.py) && echo done", "completed"),
        # What could not be told: the model is asked.
        ("good", "python a.py; ls", "recipe_stalled"),
        ("good", "python a.py || echo failed && echo hi", "recipe_stalled"),
        ("quiet", "{ python a.py || echo failed; } || echo oops", "recipe_stalled"),
        ("quiet", "(python a.py; echo $?) | cat", "recipe_stalled"),
        ("good", 'x=$(python a.py); echo "$x"', "recipe_stalled"),
        ("quiet", "x=$(python a.py || echo failed)", "recipe_stalled"),
        ("quiet", 'python -m cProfile a.py; echo "exit=$?"', "recipe_stalled"),
        ("quiet", 'find a.py -exec python ./{} \\;; echo "exit=$?"', "recipe_stalled"),
        # The shell around it fills in the number, before the script has run.
        ("quiet", 'bash -c "python a.py; echo exit=$?"', "recipe_stalled"),
        ("quiet", "bash <<E\npython a.py\necho exit=$?\nE", "recipe_stalled"),
        ("quiet", "cat <<E | sh\npython a.py; echo $?\nE", "recipe_stalled"),
    ],
)
def test_what_is_known_of_a_run_that_lost_its_status(
    turn: _Turn, text: str, command: str, ends: str
) -> None:
    calls = turn.write("a.py", getattr(turn, text)()), turn.sh(command)
    assert turn.play(*calls) == (ends, "a")
    assert len(turn.asked) == (ends != "completed")


@one_way
@pytest.mark.parametrize(
    "command",
    [
        "(python a.py) | tail -3",
        "( python ./a.py ) | tail -3",
        "{ python a.py; } || true",
        "sh -c 'python a.py' | tail -3",
        "python - <<E | tail -3\nimport a\nE",
        "timeout -k 5 60 python a.py || true",
        "time -p python a.py | cat",
        "mv a.py b.py; python b.py | tail -3",
        "x=$(python a.py) || true",
        "(cd . && python a.py) & wait",
        "bash go | tail -3",
        ". ./go || true",
        "bash < go & wait",
        "cp a.py b.py; python b.py | tail -3",
        "python a.py | tail -3; cp a.py b.py",
        "python a.py | tail -3; mv a.py b.py",
    ],
)
def test_a_failure_that_nobody_saw_is_asked_about(turn: _Turn, command: str) -> None:
    """A lost exit status counts where it did before ADR-0460, for a script that the command names
    in plain words. For what it runs in a group or another script, or for a copy, it does not."""
    turn.old("go", "python a.py\n")
    calls = turn.write("a.py", turn.quiet()), turn.sh(command)
    assert turn.play(*calls) == ("recipe_stalled", "a")
    assert len(turn.asked) == 1


@pytest.mark.parametrize(
    "command", ["bash <<< ./a.sh &", "echo ./a.sh | bash -s x &", "(./a.sh) &", "bash ./go &"]
)
def test_nor_does_one_count_that_another_shell_ran_in_the_background(
    cursor: RecipeCursor, tmp_path: Path, command: str
) -> None:
    for name, text in ("a.sh", "exit 2\n"), ("go", "./a.sh\n"):
        (tmp_path / name).write_text(text, encoding="utf-8")
    _observe(cursor, "echo 'exit 2' > a.sh; chmod +x a.sh")
    _observe(cursor, command)
    assert cursor.needs_verification()
    assert cursor.unrun_target() is None


@pytest.mark.parametrize(
    "front",
    [
        *("mkdir made", "chmod +x gone", "cp gone kept", "ls gone"),
        *("test -e gone", "ls gone 2> /dev/null"),  # these do not say why
    ],
)
def test_a_script_behind_a_command_that_failed_has_not_run(turn: _Turn, front: str) -> None:
    """What the command prints is the only sign of it, if there is one."""
    (turn.root / "made").mkdir()
    calls = turn.write("a.py", turn.good()), turn.sh(f"{front} && python a.py || true")
    assert turn.play(*calls) == ("recipe_stalled", "")
    assert len(turn.asked) == 1


def test_a_script_that_says_it_found_something_missing_is_asked_about(turn: _Turn) -> None:
    text = turn.good() + "raise SystemExit('settings.toml not found')\n"
    calls = turn.write("a.py", text), turn.sh("python a.py 2>&1 | tail -3")
    assert turn.play(*calls) == ("recipe_stalled", "a")


@pytest.mark.parametrize("runs", ["python a.py | tail -3", "python a.py; python a.py | tail -3"])
def test_nor_does_the_copy_of_a_later_answer_count(turn: _Turn, runs: str) -> None:
    calls = turn.write("a.py", turn.quiet()), turn.sh(runs)
    marks = "a" * runs.count("python")
    assert turn.play(*calls, turn.sh("cp a.py b.py")) == ("recipe_stalled", marks)
    assert "b.py may have run, but" in turn.asked[0]


def test_nor_does_the_copy_of_an_earlier_one(turn: _Turn) -> None:
    writes = turn.write("a.py", turn.quiet()), turn.write("b.py", turn.quiet())
    assert turn.play(*writes, turn.sh("python a.py | tail -3")) == ("recipe_stalled", "a")
    assert "b.py may have run, but" in turn.asked[0]


@pytest.mark.parametrize("last", ["&& python a.py", '; python a.py; echo "exit=$?"'])
def test_the_copy_counts_if_one_of_the_runs_was_seen(turn: _Turn, last: str) -> None:
    calls = turn.write("a.py", turn.good()), turn.sh(f"python a.py | tail -3 {last}")
    assert turn.play(*calls, turn.sh("cp a.py b.py")) == ("completed", "aa")


@pytest.mark.parametrize("command", ["cp a.py b.py", "mv a.py b.py"])
def test_what_may_have_run_may_have_done_so_by_its_new_name(turn: _Turn, command: str) -> None:
    calls = turn.write("a.py", turn.good()), turn.sh(f"ls a.py | xargs python ; {command}")
    assert turn.play(*calls) == ("recipe_stalled", "a")
    assert "b.py may have run, but" in turn.asked[0]


@pytest.mark.parametrize("command", ["python a.py", "./each a.py"])
def test_one_question_covers_a_run_and_the_copy_behind_it(turn: _Turn, command: str) -> None:
    """An older run of that text, which failed, is out of date for both."""
    calls = turn.write("a.py", turn.loud()), turn.sh("python a.py")
    assert turn.play(*calls, turn.sh(f"{command}; cp a.py b.py; true"))[0] == "recipe_stalled"
    assert len(turn.asked) == 1
    assert "a.py and b.py may have run, but" in turn.asked[0]


def test_nor_does_an_old_file_with_the_same_text(turn: _Turn) -> None:
    turn.old("old.py", turn.quiet())
    calls = turn.write("a.py", turn.quiet()), turn.sh("python old.py || true")
    assert turn.play(*calls) == ("recipe_stalled", "a")
    assert "a.py may have run, but" in turn.asked[0]


def test_an_attempt_that_found_no_interpreter_is_no_run(turn: _Turn) -> None:
    calls = turn.write("a.py", turn.good()), turn.sh("nosuchpython a.py || ls")
    assert turn.play(*calls) == ("recipe_stalled", "")


@pytest.mark.parametrize(
    "command",
    [
        "nosuchrunner run a.py",
        "cd . && X=1 nosuchrunner --quiet $PWD/a.py",
        "nosuchrunner a.py; nosuchrunner b.py a.py",
        "nosuchrunner <<'E'\npython a.py\nE",
    ],
)
def test_a_program_that_is_not_there_has_run_nothing(turn: _Turn, command: str) -> None:
    calls = turn.write("a.py", turn.good()), turn.sh(command)
    assert turn.play(*calls) == ("completed", "a")
    assert turn.asked == []


def test_an_error_that_a_script_logs_and_goes_on_from_is_none(turn: _Turn) -> None:
    run = turn.sh("python a.py 2>&1 | tail -20")
    assert turn.play(turn.write("a.py", turn.good() + _WENT_ON), run) == ("completed", "a")


def test_an_error_that_the_next_command_talks_over_is_one(turn: _Turn) -> None:
    run = turn.sh("{ python a.py; echo done; } 2>&1 | tail -20")
    assert turn.play(turn.write("a.py", turn.loud()), run) == ("recipe_stalled", "a")


def test_an_exit_status_that_the_script_prints_is_not_the_shells(turn: _Turn) -> None:
    text = turn.good() + "print('exit=0')\nraise SystemExit(2)\n"
    calls = turn.write("a.py", text), turn.sh('python a.py; echo "exit=$?"')
    assert turn.play(*calls) == ("recipe_stalled", "a")


# ── a script that runs a script ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("driver", "ends"),
    [
        ("set -e\npython a.py\necho ok\n", "completed"),
        ("echo go\npython a.py\n", "completed"),
        ("cd . && exec python a.py\n", "completed"),
        ("python a.py\necho ok\n", "recipe_stalled"),  # it may have failed
    ],
)
def test_a_shell_script_shows_what_it_runs(turn: _Turn, driver: str, ends: str) -> None:
    go = turn.write("go.sh", driver.replace("python ", f"{PYTHON} "))
    assert turn.play(turn.write("a.py", turn.good()), go, turn.sh("bash go.sh")) == (ends, "a")


@one_way
@pytest.mark.parametrize(
    ("name", "run"),
    [
        ("go", "bash go"),
        ("go.txt", "sh -e < go.txt"),
        ("go.txt", ". ./go.txt"),
        ("go", "chmod +x go && ./go"),
        ("go.txt", "chmod +x go.txt && ./go.txt"),
    ],
)
def test_so_does_a_file_of_any_name_that_a_shell_runs(turn: _Turn, name: str, run: str) -> None:
    for first in ("#!/usr/bin/env bash\n", ""):
        go = turn.write(name, f"{first}set -e\n{PYTHON} a.py\n")
        assert turn.play(turn.write("a.py", turn.good()), go, turn.sh(run)) == ("completed", "a")
        turn.log.unlink()


def test_a_file_that_no_shell_runs_shows_no_run(turn: _Turn) -> None:
    line = f"echo '{PYTHON} a.py' > go.txt; cat go.txt; python -c 'print(1)' go.txt"
    assert turn.play(turn.write("a.py", turn.good()), turn.sh(line)) == ("completed", "a")
    turn.log.unlink()
    go = turn.write("go", f"#!/bin/cat\n{PYTHON} a.py\n")
    calls = turn.write("a.py", turn.good("b")), go, turn.sh("chmod +x go && ./go")
    assert turn.play(*calls) == ("completed", "b")


def test_a_python_script_that_starts_another_leaves_a_doubt(turn: _Turn) -> None:
    turn.old("drive.py", "import subprocess, sys\nsubprocess.run([sys.executable, 'a.py'])\n")
    calls = turn.write("a.py", turn.good()), turn.sh("python drive.py")
    assert turn.play(*calls) == ("recipe_stalled", "a")
    assert len(turn.asked) == 1


@pytest.mark.parametrize(
    "driver",
    [
        "import subprocess\nprint('next is ./a.py')\nsubprocess.run(['git', 'status'])\n",
        "import subprocess\nsubprocess.run(['git', 'status', 'a.py'])\n",
        "import a\n",
    ],
)
def test_a_python_script_that_starts_something_else_leaves_none(turn: _Turn, driver: str) -> None:
    """The harness runs a.py. A module that a script imports runs then as a script, too."""
    turn.old("drive.py", driver)
    reason, ran = turn.play(turn.write("a.py", turn.good()), turn.sh("python drive.py"))
    assert (reason, ran) == ("completed", "aa" if "import a\n" in driver else "a")
    assert not turn.asked


def test_a_driver_that_was_written_in_the_same_command_is_read_too(turn: _Turn) -> None:
    driver = f"set -e\n{PYTHON} a.py\n"
    both = turn.sh(turn.here("a.py", turn.good()) + turn.here("go.sh", driver) + "bash go.sh")
    assert turn.play(both) == ("completed", "a")


@one_way
@pytest.mark.parametrize(
    ("text", "command"),
    [
        ('exec "$@"', "bash go.sh python a.py"),
        ('set -e\npython "$1"\necho "$1 is over"', "bash -u go.sh ./a.py more"),
        ("python ${1} --at=$2", "bash -eo pipefail go.sh a.py 'x y'"),
        ("python $*", "chmod +x go.sh && ./go.sh a.py x"),
        ('python "$1"', "bash -s a.py < go.sh"),
        ("", "bash -s a.py x <<'E'\nset -e\npython \"$1\"\necho $2\nE"),
        ('python "$1"', "cat go.sh | bash -es -- a.py x"),
        ('python "$2"', 'bash -c "$(cat go.sh)" name x a.py'),
        ("python $1", "bash -c 'python $1' name a.py"),
    ],
)
def test_a_shell_script_is_read_with_what_it_is_given(turn: _Turn, text: str, command: str) -> None:
    turn.old("go.sh", turn.sh(f"#!/bin/bash\n{text}\n").arguments["command"])
    known = "$(cat" not in command
    ends = ("completed", "a") if known else ("recipe_stalled", "a")
    assert turn.play(turn.write("a.py", turn.good()), turn.sh(command)) == ends
    assert len(turn.asked) == (not known)
    turn.log.unlink()
    assert turn.play(turn.write("a.py", turn.quiet()), turn.sh(command)) == ("recipe_stalled", "a")


def test_functions_that_call_the_next_one_twice_add_no_end_of_commands() -> None:
    calls = "".join(f"f{at + 1}() {{ f{at}; f{at}; }}\n" for at in range(13))
    found = steps(f"f0() {{ ./a.sh; }}\n{calls}f13; f13\n./b.sh")
    assert len(found) < MOST_ADDED + 100  # and not 73,700
    assert found[-1].words == ["./b.sh"]


def test_scripts_that_start_the_next_one_many_times_are_not_all_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, then in itertools.pairwise("abcdef"):
        (tmp_path / f"{name}.sh").write_text(f"bash {then}.sh\n" * 6, encoding="utf-8")
    read = []

    def run_by_a_step(step: Step, text: str) -> list[Step]:
        read.append(text)
        return shell.run_by_a_step(step, text)

    monkeypatch.setattr(recipe, "run_by_a_step", run_by_a_step)
    _observe(RecipeCursor(enabled=True, workspace_root=tmp_path), "touch a.sh; bash a.sh")
    assert MOST_ADDED / 6 <= len(read) < MOST_ADDED / 6 + 5  # and not 1,555


@one_way
@pytest.mark.parametrize(
    ("files", "command", "asked"),
    [
        ({"5.sh": "python a.py"}, "bash 1.sh", 0),
        ({"5.sh": "bash 6.sh", "6.sh": "python a.py"}, "bash 1.sh", 1),
        ({"5.sh": "", "long.sh": "true\n" * MOST_ADDED}, "bash long.sh; bash go.sh", 1),
        ({"5.sh": "", "long.sh": "true\n" * MOST_ADDED}, "bash long.sh; python a.py", 0),
    ],
)
def test_a_script_that_is_not_read_any_more_leaves_a_doubt(
    turn: _Turn, files: dict[str, str], command: str, asked: int
) -> None:
    files |= {f"{at}.sh": f"bash {at + 1}.sh" for at in range(1, 5)} | {"go.sh": "python a.py"}
    for name, text in files.items():
        turn.old(name, turn.sh(text).arguments["command"])
    ends = "recipe_stalled" if asked else "completed"
    assert turn.play(turn.write("a.py", turn.good()), turn.sh(command)) == (ends, "a")
    assert len(turn.asked) == asked


def test_a_driver_is_read_as_it_was_when_it_ran(turn: _Turn) -> None:
    ran = turn.sh(turn.here("go.sh", f"set -e\n{PYTHON} a.py\n") + "bash go.sh")
    later = turn.write("go.sh", "true\n")  # the file holds this when the gate looks
    assert turn.play(turn.write("a.py", turn.good()), [ran, later]) == ("completed", "a")
    turn.log.unlink()
    later = turn.sh(turn.here("go.sh", "true\n") + "bash go.sh")
    assert turn.play(turn.write("a.py", turn.good()), [ran, later]) == ("completed", "a")


@pytest.mark.parametrize("in_one", [False, True])
def test_a_driver_that_was_never_written_anew_is_read_as_it_is(turn: _Turn, in_one: bool) -> None:
    go = f"set -e\n{PYTHON} a.py\n"
    line = "test -d nowhere && " + turn.here("go.sh", "true\n") + "bash go.sh"
    ran = [turn.sh(turn.here("go.sh", go) + line)]
    if not in_one:
        ran = [turn.write("go.sh", go), turn.sh(line)]
    assert turn.play(turn.write("a.py", turn.good()), *ran) == ("completed", "a")


@pytest.mark.parametrize(
    ("command", "how"),
    [
        ("python a.py > 1; python b.py > 2; echo", "names"),
        ('for f in *.py; do python "$f"; done', "may have run"),
        ("ls *.py | xargs -n1 python ", "may have run"),
        ("find . -name '*.py' -exec python {} \\;", "may have run"),
    ],
)
def test_one_question_covers_all_that_one_command_ran(turn: _Turn, command: str, how: str) -> None:
    writes = turn.write("a.py", turn.good()), turn.write("b.py", turn.good("b"))
    reason, ran = turn.play(*writes, turn.sh(command))
    assert (reason, sorted(ran)) == ("recipe_stalled", ["a", "b"])
    assert len(turn.asked) == 1
    assert "a.py and b.py may have run, but" in turn.asked[0]
    assert f"The last command that {how} them was `" in turn.asked[0]


# ── a name that is put together ──────────────────────────────────────────────────


def _starts_each(name: str) -> str:
    """A Python text that starts the script ``name`` for each ``n``."""
    return f"import subprocess, sys\nfor n in (1, 2):\n  subprocess.run([sys.executable, {name}])\n"


@one_way
@pytest.mark.parametrize(
    "command",
    [
        "for i in 1 2; do python s$i.py; done",
        "for i in 1 2; do\n  python ./s${i}.py &\ndone\nwait",
        "n=1; python s$n.py; n=2; python s$n.py",
        "for i in {1..2}; do python s$i.py; done",
        "i=1; while [ $i -le 2 ]; do python s$i.py; i=$((i+1)); done",
        "for ((i=1; i<=2; i++)); do python s$i.py; done",
        "go() { python s$1.py; }; go 1; go 2",
        "printf '1\\n2\\n' | xargs -I% python s%.py",
        "python - <<'E'\n" + _starts_each('f"s{n}.py"') + "E",
        "cat > all.py <<'E'\n" + _starts_each('"s" + str(n) + ".py"') + "E\npython all.py",
        "for f in all; do bash $f.sh; done",
    ],
)
def test_scripts_whose_names_are_put_together_are_not_run_again(turn: _Turn, command: str) -> None:
    turn.old("all.sh", turn.sh("for i in 1 2; do python s$i.py; done\n").arguments["command"])
    writes = [turn.write(f"s{n}.py", turn.good(n)) for n in "12"]
    reason, ran = turn.play(*writes, turn.sh(command))
    assert (reason, sorted(ran)) == ("recipe_stalled", ["1", "2"])
    assert len(turn.asked) == 1
    assert "s1.py and s2.py may have run, but" in turn.asked[0]


def test_one_that_it_does_not_mean_gets_its_run(turn: _Turn) -> None:
    turn.says = "s1.py worked: yes, its mark is there\ns2.py worked: yes, so is this one"
    writes = [turn.write(f"s{n}.py", turn.good(n)) for n in "123"]
    calls = *writes, turn.sh("for i in 1 2; do python s$i.py; done")
    assert turn.play(*calls) == ("completed", "123")
    assert len(turn.asked) == 1


# ── what the model says to a question ────────────────────────────────────────────

LOOP = 'for f in {}; do python "$f"; done'


@pytest.mark.parametrize(
    ("says", "ends"),
    [
        ("a.py worked: yes, its mark is there\nb.py worked: yes, so is this one", "completed"),
        ("a.py worked: yes, its mark is there", "recipe_stalled"),
    ],
)
def test_each_script_of_one_question_needs_its_answer(turn: _Turn, says: str, ends: str) -> None:
    turn.says = says
    writes = turn.write("a.py", turn.good()), turn.write("b.py", turn.good("b"))
    assert turn.play(*writes, turn.sh(LOOP.format("*.py"))) == (ends, "ab")
    assert len(turn.asked) == 1
    assert "For each that did work, say so in your answer" in turn.asked[0]


@pytest.mark.parametrize(
    ("says", "ends"),
    [
        ("x/a.py worked: yes, there is an x\n./y/a.py worked: yes, there is a y", "completed"),
        ("a.py worked: yes, there is an x and a y", "recipe_stalled"),
        ("x/a.py worked: yes, there is an x", "recipe_stalled"),
    ],
)
def test_an_answer_says_which_namesake_it_means(turn: _Turn, says: str, ends: str) -> None:
    turn.says = says
    writes = turn.write("x/a.py", turn.good("x")), turn.write("y/a.py", turn.good("y"))
    assert turn.play(*writes, turn.sh(LOOP.format("*/a.py"))) == (ends, "xy")
    assert "x/a.py and y/a.py may have run, but" in turn.asked[0]
    assert "`x/a.py worked: yes, `" in turn.asked[0]


@pytest.mark.parametrize(
    "command",
    [
        "python a.py 2>&1 | tail -5",
        "python a.py; echo $?",
        "python a.py || echo failed",
        "python a.py & wait",
    ],
)
def test_no_answer_settles_a_script_that_is_known_to_have_failed(turn: _Turn, command: str) -> None:
    """ADR-0455 holds it by an exit code. Here its text tells it, or what the shell prints."""
    turn.says = "a.py worked: yes, it did all that it should"
    failing = turn.write("a.py", turn.loud())
    assert turn.play(failing, turn.sh(command)) == ("recipe_stalled", "a")
    assert turn.asked and "worked: yes" not in turn.asked[-1]


def test_a_failure_goes_with_the_text(turn: _Turn) -> None:
    turn.says = "a.py worked: yes, it did all that it should\nb.py worked: yes, it did too"
    calls = "python a.py", "cp a.py b.py", LOOP.format("b.py") + "; true"
    reason, ran = turn.play(turn.write("a.py", turn.quiet()), *map(turn.sh, calls))
    assert (reason, ran) == ("recipe_stalled", "aa")
    assert "worked: yes" not in turn.asked[-1]


def test_a_failure_stays_when_another_script_changes_the_text(turn: _Turn) -> None:
    turn.old("fix.py", "open('a.py', 'a').write('# mended\\n')\n")
    turn.says = "a.py worked: yes, it did all that it should"
    run = turn.sh("python a.py 2>&1 | tail -5; python fix.py")
    assert turn.play(turn.write("a.py", turn.loud()), run)[0] == "recipe_stalled"


def test_a_failure_stays_with_the_copy_when_the_script_is_mended(turn: _Turn) -> None:
    turn.says = "b.py worked: yes, it did all that it should"
    failing = [turn.write(name, turn.loud()) for name in ("a.py", "b.py")]
    mended = turn.write("a.py", turn.good()), turn.sh("python a.py")
    run = turn.sh("python a.py 2>&1 | tail -5")
    assert turn.play(failing, run, *mended)[0] == "recipe_stalled"


def test_a_failure_stays_when_the_background_writes_no_new_text(turn: _Turn) -> None:
    turn.says = "a.py worked: yes, it did all that it should"
    line = "false && " + turn.here("a.py", turn.good())
    calls = turn.sh("python a.py 2>&1 | tail -5"), turn.sh(line, run_in_background=True)
    assert turn.play(turn.write("a.py", turn.loud()), *calls)[0] == "recipe_stalled"


def test_a_failure_is_over_once_the_script_has_worked(turn: _Turn) -> None:
    turn.says = "b.py worked: yes, its mark is there"
    text = f"open('there').close()\n{turn.good()}"
    calls = "python a.py", "touch there; python a.py | cat", "cp a.py b.py; " + LOOP.format("b.py")
    assert turn.play(turn.write("a.py", text), *map(turn.sh, calls)) == ("completed", "aa")
    assert len(turn.asked) == 1 and "b.py may have run" in turn.asked[0]


def test_a_question_names_the_last_command_that_may_have_run_the_script(turn: _Turn) -> None:
    """Also if another script with the same text is known to have run before."""
    writes = turn.write("a.py", turn.good()), turn.write("b.py", turn.good())
    calls = "python a.py; ls", "./each b.py; ls", "ls"
    assert turn.play(*writes, *map(turn.sh, calls)) == ("recipe_stalled", "a")
    assert "The last command that names it was `./each b.py; ls`" in turn.asked[0]


def test_an_answer_about_a_copy_goes_for_the_next_one(cursor: RecipeCursor, tmp_path: Path) -> None:
    """The run before the first copy had lost its end, so that it counted for no copy."""
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "tee a.py")
    _observe(cursor, "python3 a.py | tail -3")
    assert not cursor.needs_verification()
    (tmp_path / "a.py").rename(tmp_path / "b.py")
    _observe(cursor, "mv a.py b.py")
    assert cursor.needs_verification()
    cursor.nudge()
    cursor.take_answer("b.py worked: yes, x is 1")
    (tmp_path / "b.py").rename(tmp_path / "c.py")
    _observe(cursor, "mv b.py c.py")
    assert not cursor.needs_verification()


@one_way
@pytest.mark.parametrize(
    ("command", "ran"),
    [
        ("touch old.py", ""),
        ("python old.py; touch old.py", "o"),
        ("touch old.py; python old.py && ls", "o"),
        ("touch new.py", ""),  # an empty script says nothing when it runs
    ],
)
@pytest.mark.parametrize("background", [False, True])
def test_a_script_that_is_only_touched_is_none_that_the_turn_wrote(
    turn: _Turn, command: str, ran: str, background: bool
) -> None:
    """So the harness does not run it. It may well do something."""
    turn.old("old.py", turn.good("o"))
    calls = turn.sh(command, run_in_background=background), turn.sh("sleep 1")
    assert turn.play(*calls[: 1 + background]) == ("completed", ran)


@pytest.mark.parametrize("text", ["", "x = 1\n"])
def test_a_script_that_touch_makes_is_one_of_the_turn(
    cursor: RecipeCursor, tmp_path: Path, text: str
) -> None:
    (tmp_path / "new.py").touch()
    _observe(cursor, "touch new.py")
    (tmp_path / "new.py").write_text(text, encoding="utf-8")  # by a program that nobody named
    assert cursor.needs_verification()
    assert cursor.unrun_target() is not None


@pytest.mark.parametrize("says", ["a.py worked: yes, x is 1", "Everything is done."])
def test_an_answer_goes_for_a_later_copy_too(
    cursor: RecipeCursor, tmp_path: Path, says: str
) -> None:
    """And if it does not answer the question, that is not asked again under another name."""
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "tee a.py")
    _observe(cursor, LOOP.format("a.py"))
    assert cursor.needs_verification()
    cursor.nudge()
    cursor.take_answer(says)
    (tmp_path / "a.py").rename(tmp_path / "b.py")
    _observe(cursor, "mv a.py b.py")
    assert cursor.needs_verification() is ("worked" not in says)
    assert not cursor.can_nudge()


@pytest.mark.parametrize(
    ("command", "counts"),
    [
        ("python3.99 a.py || python3 a.py", True),
        ("python3.99 a.py || python3.98 a.py || python3 a.py", True),
        ("cd . && python3.99 a.py || (cd . && python3 a.py)", False),
        ("ls; python3.99 a.py || python3 a.py", True),
        # Another command came last, or may have, or hides how this one ended.
        ("python3.99 a.py || python3 a.py || true", False),
        ("python3.99 a.py || python3 a.py | tail -3", False),
        ("python3.99 a.py || python3 a.py &", False),
        ("(python3.99 a.py || python3 a.py) | tail -3", False),
        ("python3.99 a.py; ls || python3 a.py", False),
        ("python3.99 a.py | cat || python3 a.py", False),
        ("{ python3.99 a.py & } || python3 a.py", False),
        ("python3.99 a.py || ! python3 a.py", False),
        ("! python3.99 a.py || python3 a.py", False),
        ("python3.99 a.py || python3 -m cProfile a.py", False),
        # One command that is read twice, with the variable and with a value that it may have.
        ("D=. ls; python3.99 $D/a.py | tail -3", False),
    ],
)
def test_one_of_the_runs_worked_if_the_command_ended_with_it(
    cursor: RecipeCursor, tmp_path: Path, command: str, counts: bool
) -> None:
    """And if not, what the shell says of the one that did not start leaves the other in doubt."""
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "tee a.py")
    _observe(cursor, command, "bash: line 1: python3.99: command not found\n")
    assert cursor.needs_verification() is not counts
    assert cursor.unrun_target() is None


@pytest.mark.parametrize(
    ("line", "statuses"),
    [
        ("a || b", "hidden else"),
        ("a || b || c", "hidden open else"),
        ("a && b || c", "hidden open else"),
        ("a || { b; c; }", "hidden open else"),
        ("(a || b) && c", "hidden else proven"),
        ("a || bash -c b", "hidden else"),
        # Something else ends in its place, or nobody waits for it.
        ("(a || b) | c", "hidden open proven"),
        ("(a || b) &", "hidden open"),
        ("a || b; c", "open open proven"),
        ("! { a || b; }", "open open"),
        ("a || bash -c 'b || c'", "hidden open open"),
    ],
)
def test_the_last_one_behind_an_or_has_run_if_no_other_ended_well(line: str, statuses: str) -> None:
    assert [step.status for step in shell.steps(line)] == statuses.split()


@pytest.mark.parametrize("status", ["else", "open"])
def test_nothing_is_known_of_what_a_script_runs_that_may_not_have_run(status: shell.Status) -> None:
    found = shell.run_by_a_shell(["bash", "go"], "a | b; c || d", "", status)
    assert {step.status for step in found} == {"open"}


def test_the_last_one_behind_an_or_is_not_known_to_have_run(tmp_path: Path) -> None:
    """So a server that is started like that may not be there, and what it says may be another's."""
    alive = ("running", None, "")
    for command, counts in (("./a.sh", True), ("./b.sh || ./a.sh", False)):
        (tmp_path / "a.sh").write_text("read x\n", encoding="utf-8")
        for data in ({"background": True, "task_id": "t", "exit_code": None}, {"exit_code": 2}):
            cursor = RecipeCursor(
                enabled=True, workspace_root=tmp_path, background_run=lambda _: alive
            )
            _observe(cursor, "tee a.sh")
            _observe(cursor, command, "usage: a.sh FILE\n", **data)
            assert cursor.needs_verification() is not counts, data
            assert cursor.unrun_target() is None


@pytest.mark.parametrize(
    ("runs", "counts"),
    [
        (["./a.sh"], True),
        (["./a.sh | tail -3"], False),
        (["coproc ./a.sh"], False),
        (["find . -name a.sh -exec ./a.sh \\;"], False),
        # It has worked once, and somebody saw it.
        (["./a.sh", "./a.sh | tail -3"], True),
        (["./a.sh | tail -3", "./a.sh"], True),
        (["./a.sh | tail -3", "./a.sh | tail -3"], False),
    ],
)
@pytest.mark.parametrize("ours", [True, False])
def test_a_copy_counts_if_somebody_saw_the_script_end_well(
    cursor: RecipeCursor, tmp_path: Path, ours: bool, runs: list[str], counts: bool
) -> None:
    (tmp_path / "a.sh").write_text("true\n", encoding="utf-8")
    if ours:
        _observe(cursor, "tee a.sh")
    else:
        os.utime(tmp_path / "a.sh", (1, 1))
    for run in runs:
        _observe(cursor, run)
    assert not cursor.needs_verification()
    (tmp_path / "b.sh").write_text("true\n", encoding="utf-8")
    _observe(cursor, "cp a.sh b.sh")
    assert cursor.needs_verification() is not counts
    assert cursor.unrun_target() is None


@pytest.mark.parametrize(("code", "counts"), [(0, True), (1, False)])
def test_each_text_of_an_old_script_has_runs_of_its_own(
    cursor: RecipeCursor, tmp_path: Path, code: int, counts: bool
) -> None:
    """Git put another one there between two of them, and that is the one that is copied."""
    for text, ends in (("true\n", 1 - code), ("echo B\n", code)):
        (tmp_path / "old.sh").write_text(text, encoding="utf-8")
        os.utime(tmp_path / "old.sh", (1, 1))
        _observe(cursor, "./old.sh", exit_code=ends)
    (tmp_path / "b.sh").write_text("echo B\n", encoding="utf-8")
    _observe(cursor, "cp old.sh b.sh")
    assert cursor.needs_verification() is not counts
    assert cursor.unrun_target() is None


@pytest.mark.parametrize("line", ["python3 a.py", "python3.99 a.py || python3 a.py"])
@pytest.mark.parametrize(
    ("stands", "counts"),
    [(("completed", 0), True), (("completed", 1), False), (("killed", 143), True)],
)
def test_a_background_command_ends_with_one_of_its_runs_too(
    tmp_path: Path, line: str, stands: tuple[str, int], counts: bool
) -> None:
    """If the model stopped it, that says nothing against the script, as with a single run."""
    says = "bash: line 1: python3.99: command not found\n" if "99" in line else ""
    cursor = RecipeCursor(
        enabled=True, workspace_root=tmp_path, background_run=lambda _: (*stands, says)
    )
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "tee a.py")
    _observe(cursor, line, background=True, task_id="t", exit_code=None)
    assert cursor.needs_verification() is not counts
    assert cursor.unrun_target() is None


@pytest.mark.parametrize(("code", "settled"), [(0, True), (2, False)])
@pytest.mark.parametrize(
    "line", ["for f in a*.py; do python3 $f; done", "F=a; python3 $F.py", "cd no\npython3 a.py"]
)
def test_the_question_tells_how_a_command_in_the_background_ended_that_may_have_run_it(
    tmp_path: Path, line: str, code: int, settled: bool
) -> None:
    cursor = RecipeCursor(
        enabled=True, workspace_root=tmp_path, background_run=lambda _: ("completed", code, "")
    )
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "tee a.py")
    _observe(cursor, line, background=True, task_id="t", exit_code=None)
    assert cursor.needs_verification() and cursor.unrun_target() is None
    assert f"`{line}`, and it ended with exit code {code}" in cursor.nudge()
    cursor.take_answer("a.py worked: yes, it prints nothing")
    assert cursor.needs_verification() is not settled


@one_way
@pytest.mark.parametrize("bad", ["loud", "quiet"])
@pytest.mark.parametrize("kept", ["cp a.py old.py", "cat a.py > old.py", "mv a.py old.py"])
@pytest.mark.parametrize("when", ["before", "behind"])
def test_a_removed_backup_of_what_failed_holds_no_turn(
    turn: _Turn, bad: str, kept: str, when: str
) -> None:
    """The script in its old place answers for the text: it was mended, and it has run."""
    mended = [turn.write("a.py", turn.good("b")), turn.sh("python a.py")]
    removed = [turn.sh("rm old.py")]
    reason, ran = turn.play(
        turn.write("a.py", getattr(turn, bad)()),
        turn.sh("python a.py"),
        turn.sh(kept),
        *(removed + mended if when == "before" else mended + removed),
    )
    assert (reason, ran, turn.asked) == ("completed", "ab", [])


@pytest.mark.parametrize("kept", ["mv a.py old.py", "cp a.py old.py; rm a.py"])
def test_but_nobody_gets_rid_of_a_failure_by_removing_the_script(turn: _Turn, kept: str) -> None:
    reason, ran = turn.play(
        turn.write("a.py", turn.loud()),
        turn.sh("python a.py"),
        turn.sh(kept),
        turn.sh("rm old.py"),
    )
    assert (reason, ran) == ("recipe_stalled", "a")


#: What came of the script is gone again when the command has ended, or it is where nobody looks.
_AWAY = [
    "mv a.py b.py && rm b.py",
    "mv a.py b.py; mv b.py c.py; rm c.py",
    "mv a.py b.py && mv b.py c.txt",
    "cp a.py b.py && rm a.py b.py",
    "mkdir out && mv a.py out && mv out new",
]


@one_way
@pytest.mark.parametrize("line", ["rm a.py", *_AWAY, "mv a.py b.py; python b.py | cat; rm b.py"])
@pytest.mark.parametrize("bad", ["loud", "quiet"])
def test_nor_by_a_command_that_moves_and_removes_it(turn: _Turn, bad: str, line: str) -> None:
    reason, _ = turn.play(
        turn.write("a.py", getattr(turn, bad)()), turn.sh("python a.py"), turn.sh(line)
    )
    assert (reason, len(turn.asked)) == ("recipe_stalled", 1)


@pytest.mark.parametrize(
    "line",
    [
        *(f"python a.py; {line}" for line in _AWAY),
        "mkdir out && mv a.py out; python out/a.py; rm -r out",  # `out` was a folder
    ],
)
def test_nor_by_the_command_that_ran_it(turn: _Turn, line: str) -> None:
    reason, ran = turn.play(turn.write("a.py", turn.loud()), turn.sh(line))
    assert (reason, ran, len(turn.asked)) == ("recipe_stalled", "a", 1)


@one_way
@pytest.mark.parametrize("line", _AWAY)
@pytest.mark.parametrize("ran", ["a", ""])
def test_a_script_that_never_failed_may_go(turn: _Turn, ran: str, line: str) -> None:
    calls = [turn.write("a.py", turn.good()), turn.sh("python a.py"), turn.sh(line)]
    assert turn.play(*(calls if ran else calls[::2])) == ("completed", ran)
    assert turn.asked == []


@pytest.mark.parametrize("bad", ["loud", "quiet"])
def test_nor_by_a_move_to_a_folder_that_nobody_knows(turn: _Turn, bad: str) -> None:
    (turn.root / "sub").mkdir()
    reason, ran = turn.play(
        turn.write("a.py", getattr(turn, bad)()),
        turn.sh("python a.py"),
        turn.sh("X=sub; cd $X; mv ../a.py b.py"),
    )
    assert (reason, ran, len(turn.asked)) == ("recipe_stalled", "a", 1)


@pytest.mark.parametrize("line", ["mv a.py b.py; python a.py", "mv a.py b.py; python a.py; true"])
def test_a_script_that_was_never_run_but_by_its_old_name_gets_its_run(
    turn: _Turn, line: str
) -> None:
    """Nothing stands there any more, so nothing ran."""
    reason, ran = turn.play(turn.write("a.py", turn.good()), turn.sh(line))
    assert (reason, ran, turn.asked) == ("completed", "a", [])


def test_nor_by_another_script_whose_text_nobody_has_seen_either(turn: _Turn) -> None:
    """The first is written where only the shell knows. The second one is gone again."""
    turn.old("one.py", f"print({turn.good('b')!r})\n")
    turn.old("two.py", f"print({turn.loud()!r})\n")
    (turn.root / "sub").mkdir()
    reason, ran = turn.play(
        turn.sh("D=sub; cd $D; python ../one.py > b.py; python b.py"),
        turn.sh("mkdir t; python two.py > t/a.py; python t/a.py; rm -r t"),
    )
    assert (reason, ran) == ("recipe_stalled", "ba")


@one_way
@pytest.mark.parametrize("awaited", [True, False])
@pytest.mark.parametrize(
    "line", ["cp a.py b.py", "mv a.py b.py", "install a.py b.py", "cp a.py out/"]
)
def test_a_copy_that_was_never_made_holds_no_turn(turn: _Turn, line: str, awaited: bool) -> None:
    """The run in front of it fails."""
    reason, ran = turn.play(
        turn.write("a.py", turn.loud()),
        turn.sh(f"mkdir -p out; python a.py && {line}", run_in_background=not awaited),
        *([] if awaited else [turn.sh("sleep .6")]),
        turn.write("a.py", turn.good("b")),
        turn.sh("python a.py"),
    )
    assert (reason, ran, turn.asked) == ("completed", "ab", [])


@one_way
@pytest.mark.parametrize("awaited", [True, False])
@pytest.mark.parametrize(
    "front",
    ["test -d nosuch && cd nosuch", "cd nosuch || cd sub", "if [ -d nosuch ]; then cd nosuch; fi"],
)
def test_a_script_that_a_command_wrote_nowhere_holds_no_turn(
    turn: _Turn, front: str, awaited: bool
) -> None:
    """Nobody can tell which of these folders it was. The file is in none of them."""
    (turn.root / "sub").mkdir()
    line = f"{front}; cp missing.py b.py; true"
    reason, _ = turn.play(
        turn.sh(line, run_in_background=not awaited),
        *([] if awaited else [turn.sh("sleep .6")]),
    )
    assert (reason, turn.asked) == ("completed", [])


def test_a_missing_script_is_not_the_one_that_was_there_before(turn: _Turn) -> None:
    """It was not moved there: what is there now was there before the command."""
    turn.old("old.py", turn.good("d"))
    reason, ran = turn.play(turn.sh("mv old.py d.py"), turn.sh("python a.py && mv a.py d.py"))
    assert (reason, ran, turn.asked) == ("completed", "d", [])


_IN_DOUBT = "F=a; python3 $F.py"


def test_a_server_that_the_model_stopped_is_no_failure(tmp_path: Path) -> None:
    cursor = RecipeCursor(
        enabled=True, workspace_root=tmp_path, background_run=lambda _: ("killed", 143, "")
    )
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "tee a.py")
    _observe(cursor, _IN_DOUBT, background=True, task_id="t", exit_code=None)
    assert cursor.needs_verification()
    _observe(cursor, _IN_DOUBT)
    assert cursor.needs_verification() and "worked: yes" in cursor.nudge()
    cursor.take_answer("a.py worked: yes, it prints nothing")
    assert not cursor.needs_verification()


@pytest.mark.parametrize(
    ("commands", "told"),
    [
        (["nosuch9 a.py &"], None),
        (["nosuch9 a.py &", "nosuch9 a.py &", "nosuch9 a.py &"], None),
        (["nosuch9 a.py &", _IN_DOUBT], _IN_DOUBT),
        (["nosuch9 a.py &", f"{_IN_DOUBT} &", "nosuch9 a.py &"], _IN_DOUBT),
        ([_IN_DOUBT, "nosuch9 a.py &", "nosuch9 a.py &"], _IN_DOUBT),
        (["python3 a.py | nosuch9 a.py &"], "python3 a.py | nosuch9 a.py"),
    ],
)
def test_what_never_started_in_the_background_is_no_run_and_hides_none(
    tmp_path: Path, commands: list[str], told: str | None
) -> None:
    says = "bash: line 1: nosuch9: command not found\n"
    ends = [("completed", 127 if "nosuch9" in line else 0, says) for line in commands]
    cursor = RecipeCursor(
        enabled=True, workspace_root=tmp_path, background_run=lambda task: ends[int(task)]
    )
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "tee a.py")
    for i, line in enumerate(commands):
        behind = line.endswith(" &")
        more: dict[str, Any] = {"background": True, "task_id": str(i), "exit_code": None}
        _observe(cursor, line.removesuffix(" &"), **(more if behind else {}))
    assert cursor.needs_verification()
    assert (cursor.unrun_target() is None) is (told is not None)
    if told is not None:
        assert f"`{told}`, and it ended with exit code " in cursor.nudge()


def test_the_question_names_the_last_command_and_not_the_one_that_ended_last(
    tmp_path: Path,
) -> None:
    cursor = RecipeCursor(
        enabled=True, workspace_root=tmp_path, background_run=lambda _: ("completed", 2, "")
    )
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "tee a.py")
    _observe(cursor, "sleep 1; python3 a.py", background=True, task_id="t", exit_code=None)
    _observe(cursor, _IN_DOUBT)
    assert cursor.needs_verification() and cursor.unrun_target() is None
    message = cursor.nudge()
    assert f"`{_IN_DOUBT}`, and it ended with exit code 0" in message
    assert "worked: yes" not in message  # the other run of it failed


@pytest.mark.parametrize("line", ["nosuch9 a.sh; true", "ls a.sh | xargs bash"])
def test_a_failure_stays_when_the_script_is_removed_behind_a_run_that_shows_nothing(
    cursor: RecipeCursor, tmp_path: Path, line: str
) -> None:
    (tmp_path / "a.sh").write_text("true\n", encoding="utf-8")
    _observe(cursor, "tee a.sh")
    _observe(cursor, "bash a.sh", exit_code=2)
    _observe(cursor, line)
    (tmp_path / "a.sh").unlink()
    _observe(cursor, "rm a.sh")
    assert cursor.needs_verification() and cursor.unrun_target() is None


@pytest.mark.parametrize(
    ("command", "counts"),
    [
        ("./b.sh", True),
        ("./b.sh || exit 3", True),
        ("./a.sh && ./b.sh", True),
        ("{ ./a.sh & }; ./b.sh", False),
        ("true || { ./a.sh & }; ./b.sh", False),
        ("(./a.sh | cat); ./b.sh", False),
    ],
)
def test_a_usage_text_speaks_for_the_script_whose_exit_status_it_explains(
    cursor: RecipeCursor, tmp_path: Path, command: str, counts: bool
) -> None:
    """A script that wants arguments and says so has run as it should. Another one of the line may
    have failed, or never have run."""
    for name in [name for name in ("a.sh", "b.sh") if name in command]:
        (tmp_path / name).write_text("true\n", encoding="utf-8")
        _observe(cursor, f"tee {name}")
    _observe(cursor, command, "usage: b.sh FILE\n", exit_code=2)
    assert cursor.needs_verification() is not counts
    assert cursor.unrun_target() is None


_ERROR = 'Traceback (most recent call last):\n  File "{}", line 2, in <module>\nOSError: no\n'


@pytest.mark.parametrize("command", ["cp old.py a.py", "mv old.py a.py", "sed -i s/@/x/ old.py"])
def test_an_old_script_that_git_wrote_anew_has_run(
    cursor: RecipeCursor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """``git stash pop`` gives back what the user had changed, with a new date. Where the command
    may have written it itself, nobody knows which text ran."""
    text = "x = 1\n"
    old = tmp_path / "old.py"
    old.write_text(text, encoding="utf-8")
    later = SimpleNamespace(time=lambda: time.time() + 10)
    for known in (False, True):
        if known:
            monkeypatch.setattr(recipe, "time", later)
            _observe(cursor, "git stash pop")
        _observe(cursor, "python3 old.py")
        if "a.py" in command:
            (tmp_path / "a.py").write_text(text, encoding="utf-8")
        _observe(cursor, command)
        assert cursor.needs_verification() is not known
        cursor.stand_down()


@pytest.mark.parametrize(
    ("command", "names", "failed"),
    [
        ("./a.sh | tail -3; python3 b.py | cat", "b.py", False),
        ("./a.sh | tail -3; python3 b.py | cat", "<stdin>", False),
        ("./a.sh | tail -3; python3 b.py | cat", "/work/a.sh", True),
        ("./a.sh | tail -3; python3 b.py | cat", "ba.sh", False),
        ("./a.sh | tail -3; rm b.py; ls | cat", "<stdin>", True),  # who else can end like that?
        ("python3 b.py; ./a.sh | tail -3", "<stdin>", False),  # if this one printed nothing
        ("rm b.py; ./a.sh | tail -3", "<stdin>", True),
        ("! ./a.sh", "a.sh", True),
    ],
)
def test_the_error_at_the_end_is_that_of_the_script_that_it_names(
    cursor: RecipeCursor, tmp_path: Path, command: str, names: str, failed: bool
) -> None:
    """If that is another one, nothing is known of this one, and the model may tell of it."""
    (tmp_path / "a.sh").write_text("true\n", encoding="utf-8")
    _observe(cursor, "tee a.sh")
    _observe(cursor, command, _ERROR.format(names))
    assert cursor.needs_verification() and cursor.unrun_target() is None
    cursor.nudge()
    cursor.take_answer("a.sh worked: yes, it printed what it should")
    assert cursor.needs_verification() is failed


@pytest.mark.parametrize(
    ("command", "output", "failed"),
    [
        ("cd sub\n./a.sh | tail -3", "bash: line 1: cd: sub: No such file or directory\n", False),
        ("cd My Files; ./a.sh || true", "bash: line 1: cd: too many arguments\n", False),
        ("cd sub; ./a.sh || true", "./a.sh: line 3: cd: sub: No such file or directory\n", True),
    ],
)
def test_what_the_shell_says_of_a_command_in_front_is_no_error_of_the_script(
    cursor: RecipeCursor, tmp_path: Path, command: str, output: str, failed: bool
) -> None:
    (tmp_path / "a.sh").write_text("true\n", encoding="utf-8")
    _observe(cursor, "tee a.sh")
    _observe(cursor, command, output)
    assert cursor.needs_verification() and cursor.unrun_target() is None
    cursor.nudge()
    cursor.take_answer("a.sh worked: yes, it prints nothing")
    assert cursor.needs_verification() is failed


@pytest.mark.parametrize(
    ("output", "counts"),
    [
        ("bash: line 1: cd: no: No such file or directory\n", True),
        ("sh: 1: cd: can't cd to no\n", True),
        ("cd : Cannot find path 'C:\\w\\no' because it does not exist.\n", True),
        ("Set-Location: Cannot find path '/w/no' because it does not exist.\n", True),
        ("", False),
        ("bash: line 1: cd: nor: No such file or directory\n", False),
        ("cat: no: No such file or directory\n", False),
        ("no: 3\n", False),
    ],
)
def test_the_run_behind_a_cd_counts_if_the_shell_says_that_it_went_nowhere(
    cursor: RecipeCursor, tmp_path: Path, output: str, counts: bool
) -> None:
    (tmp_path / "a.sh").write_text("true\n", encoding="utf-8")
    _observe(cursor, "tee a.sh")
    _observe(cursor, "cd no; ./a.sh", output)
    assert cursor.needs_verification() is not counts


@pytest.mark.parametrize(
    ("command", "output", "counts"),
    [
        ("coproc ./a.sh", "fine\n", True),  # as before ADR-0460
        ("script -qc ./a.sh log.txt", "fine\n", True),
        ("coproc ./a.sh", "cat: x: No such file or directory\n", False),
        ("script -qc ./a.sh log.txt", "cat: x: No such file or directory\n", False),
        ("{ coproc ./a.sh; }", "fine\n", False),
        ("coproc { ./a.sh; }", "fine\n", False),
        ("(script -qc ./a.sh log.txt)", "fine\n", False),
        ("bash -c 'script -qc ./a.sh log.txt'", "fine\n", False),
        ("(find . -name a.sh -exec ./a.sh \\;)", "fine\n", False),
        ("coproc ./a.sh; echo exit=$?", "exit=0\n", False),
        ('powershell -Command "./a.sh; echo exit=$?"', "exit=0\n", False),
        ("./b || coproc ./a.sh", "fine\n", False),
        ("(nohup ./a.sh)", "fine\n", True),
    ],
)
def test_a_zero_that_is_there_anyhow_is_a_lost_status(
    cursor: RecipeCursor, tmp_path: Path, command: str, output: str, counts: bool
) -> None:
    (tmp_path / "a.sh").write_text("true\n", encoding="utf-8")
    _observe(cursor, "tee a.sh")
    _observe(cursor, command, output)
    assert cursor.needs_verification() is not counts
    assert cursor.unrun_target() is None


# ── in the background ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("text", "ends"), [("good", "completed"), ("quiet", "recipe_stalled")])
def test_what_the_background_wrote_and_ran_counts_when_it_has_ended(
    turn: _Turn, text: str, ends: str
) -> None:
    both = turn.here("a.py", getattr(turn, text)()) + "python a.py"
    assert turn.play(turn.sh(both, run_in_background=True)) == (ends, "a")


@pytest.mark.parametrize(
    "command",
    [
        "sed -i 's/@@/else/' a.py",
        "false && {}",  # it would have written another text
        "false && {}false && {}",
        "ruff format -q a.py || true",
    ],
)
def test_what_the_background_left_as_it_was_costs_no_second_run(turn: _Turn, command: str) -> None:
    command = command.replace("{}", turn.here("a.py", turn.good("b")))
    calls = turn.write("a.py", turn.good()), turn.sh("python a.py")
    assert turn.play(*calls, turn.sh(command, run_in_background=True)) == ("completed", "a")


def test_what_the_background_wrote_and_ran_may_be_written_again_as_it_was(turn: _Turn) -> None:
    both = turn.sh(turn.here("a.py", turn.good()) + "python a.py", run_in_background=True)
    assert turn.play(both, turn.write("a.py", turn.good())) == ("completed", "a")


@pytest.mark.parametrize("command", ["cp a.py b.py", "mv a.py b.py", "cat a.py > b.py"])
@pytest.mark.parametrize(("text", "ends"), [("good", "completed"), ("quiet", "recipe_stalled")])
def test_what_ran_in_the_background_ran_for_its_copy_too(
    turn: _Turn, text: str, ends: str, command: str
) -> None:
    run = turn.sh("python a.py", run_in_background=True)
    calls = turn.write("a.py", getattr(turn, text)()), run, turn.sh(command)
    assert turn.play(*calls) == (ends, "a")
    assert all("b.py may have run, but" in question for question in turn.asked)


def test_what_the_background_changed_is_run_again(turn: _Turn) -> None:
    edit = turn.sh("echo '# more' >> a.py", run_in_background=True)
    calls = turn.write("a.py", turn.good()), turn.sh("python a.py"), edit
    assert turn.play(*calls) == ("completed", "aa")


def test_a_write_that_the_shell_never_reached_does_not_hide_the_run_before_it(turn: _Turn) -> None:
    line = "set -e; python a.py; python gone.py; "
    line = turn.here("a.py", turn.good()) + line + turn.here("a.py", turn.good("b"))
    assert turn.play(turn.sh(line, run_in_background=True)) == ("recipe_stalled", "a")


# ── the cursor by itself ─────────────────────────────────────────────────────────


def _observe(cursor: RecipeCursor, command: str, output: str = "", **data: Any) -> None:
    code = data.setdefault("exit_code", 0)
    call = ToolCall(id="x", name="Bash", arguments={"command": command})
    result = ToolResultBlock(tool_use_id="x", output=output, is_error=bool(code), data=data)
    cursor.observe([call], [result])


#: A Python text that runs a script by its path without a word for the interpreter,
LOADS_IT = """import importlib.util as u
spec = u.spec_from_file_location('a', 'a.py')
spec.loader.exec_module(u.module_from_spec(spec))
"""
#: and one that starts a program.
STARTS = "import subprocess, sys\nsubprocess.run([{}])\n"


@pytest.fixture
def cursor(tmp_path: Path) -> RecipeCursor:
    return RecipeCursor(enabled=True, workspace_root=tmp_path)


@pytest.mark.parametrize(
    ("command", "may_have"),
    [
        ("cat a.py; Get-Content ./a.py; python3 -m black a.py; uv run mypy a.py", False),
        ("git add a.py && ls -l ./a.py && vim a.py", False),
        ("uv run env X=1 ruff check a.py; ls a.py | xargs env X=1 wc -l a.py", False),
        ("ls a.py | xargs; awk '/system/' a.py", False),
        ("python3 -mpy_compile a.py; python3 -Bm black a.py", False),
        ("python3 -mpdb a.py", True),
        ("nobodyknows a.py", True),
        ("bash other.sh a.py", True),
        ("cat a.py | python3", True),
        ("ls a.py | xargs env python3 -u", True),
        ("echo ./a.py | xargs nice", True),
        ("xargs -I x sh -c x <<< ./a.py", True),
        ("find . -name a.py -exec {} \\;", True),
        ("find . -name a.py -exec ./each {} \\;", True),
        ("for f in ./a.py; do $f; done", True),
        ("cat <<E | bash\nfor f in ./a.py; do $f; done\nE", True),
        ('run=(python3 a.py); "${run[@]}"', True),
        ("awk 'BEGIN { system(\"python3 a.py\") }'", True),
        ("cat > go <<'E'\ns=./a.py\npython3 $s\nE\nfor f in g?; do sh $f; done", True),
        # A text for another program than a shell: what it starts, and what it only names.
        ("python3 -c \"import runpy; runpy.run_path('a.py')\"", True),
        (f"python3 - <<E\n{LOADS_IT}E", True),
        (f"cat > b.py <<E\n{LOADS_IT}E\npython3 b.py", True),
        ("python3 /dev/stdin x <<E\nimport a\nE", True),
        ("python3 - a.py <<E\n" + STARTS.format("sys.executable, sys.argv[1]") + "E", True),
        ("python3 - b.py <<E\n" + STARTS.format("sys.executable, sys.argv[1]") + "E", False),
        ("python3 - <<E\n" + STARTS.format("'ls', '-l'") + "print('a.py')\nE", False),
        ("go() { python3 a.py; }\ncat > a.py <<'E'\nx = 2\nE\ngo", True),
        # What a text that starts programs is given may be what it starts.
        (
            "f=a.py; python3 - a.py <<E\n" + STARTS.format("sys.executable, *sys.argv[1:]") + "E",
            True,
        ),
        ("python3 - ?.py <<E\n" + STARTS.format("sys.executable, *sys.argv[1:]") + "E", True),
        ("f=a.py; python3 - $f <<E\n" + STARTS.format("sys.executable, sys.argv[1]") + "E", True),
        ("python3 - ?.sh <<E\n" + STARTS.format("sys.executable, *sys.argv[1:]") + "E", False),
        ("python3 - ?.py <<E\n" + STARTS.format("'ls', *sys.argv[1:]") + "E", False),
        (
            "cat <<E | python3 - ?.py\n" + STARTS.format("sys.executable, *sys.argv[1:]") + "E",
            True,
        ),
        ("cat <<E | python3 - ?.py\n" + STARTS.format("'ls', *sys.argv[1:]") + "E", False),
        (f"python3 -c '{STARTS.format('sys.executable, *sys.argv[1:]')}' ?.py", True),
        ("python3 starts.py --all ?.py", True),
        ("./starts.py ?.py", True),
        ("python3 starts.py a*", True),
        ("x=$(ls a.py); python3 starts.py $x", True),
        ("python3 lists.py ?.py", False),
        ("perl -e 'system(\"python3 a.py\")'", True),
        ("perl -e 'print \"a.py\"'", False),
        ("php -r 'echo \"a.py\";'", False),
        ("perl -i -pe 's/x/y/' a.py", False),
        ("node -e \"console.log(require('fs').readFileSync('a.py'))\"", False),
    ],
)
def test_a_program_that_only_names_a_script_leaves_no_doubt(
    cursor: RecipeCursor, tmp_path: Path, command: str, may_have: bool
) -> None:
    for name, starts in (("starts", "sys.executable"), ("lists", "'ls'")):
        driver = STARTS.format(f"{starts}, *sys.argv[1:]")
        (tmp_path / f"{name}.py").write_text(f"#!/usr/bin/env python3\n{driver}", encoding="utf-8")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "cat > a.py <<'E'\nx = 1\nE")
    _observe(cursor, command)
    assert cursor.already_ran("a.py") is may_have


@pytest.mark.parametrize(
    ("command", "may_have"),
    [
        # The command says what the variable holds,
        ("for i in 1 2; do python3 s$i.py; done", "12"),
        ("for i in \"1\" '2'\ndo python3 -u ./s${i}.py | tail -1\ndone", "12"),
        ("for f in s1 s2; do $f.py; done", "12"),
        ("n=1; python3 s$n.py", "1"),
        ("x=1.py && python3 s$x; echo $x", "1"),
        ("p=s; for i in 2 3; do python3 $p$i.py; done", "23"),
        ("for i in 1 2; do ./run $i --fast; python3 s$i.py --at=$((i+1)); done", "12"),
        ("for i in 1 2; do python3 other.py s$i.py; done", "12"),
        ("bash <<'E'\nfor i in 1 2; do python3 s$i.py; done\nE", "12"),
        ("for i in 4 5 6 7 8 9; do python3 s$i.py; done", ""),
        ("cat > go <<'E'\nfor i in 1 4; do ./s$i.py; done\nE\n" + "bash go; " * 30, "1"),
        ("for i in " + " ".join(map(str, range(1, 51))) + "; do python3 s$i.py; done", "123"),
        # or nobody can tell: then it may be each that the rest of the name fits.
        ("for i in " + " ".join(map(str, range(4, 60))) + "; do python3 s$i.py; done", "123"),
        ("for a in 4 5 6 7 8 9 0 4; do for b in 4 5 6 7 8 9 0 4; do ./s$a$b.py; done; done", "123"),
        ("for i in 1 \\\n 2; do python3 s$i.py; done", "123"),
        ("i=1; python3 s$i.py; ((i++)); python3 s$i.py", "123"),
        ("i=1; python3 s$i.py; i+=1; python3 s$i.py", "123"),
        ("i=1; python3 s$i.py; let i++; python3 s$i.py", "123"),
        ("i=1; python3 s$i.py; let 'i = 2'; python3 s$i.py", "123"),
        ("i=1; python3 s$i.py; (( i = 2 )); python3 s$i.py", "123"),
        ("i=1; python3 s$i.py; : $((++i)); python3 s$i.py", "123"),
        ("i=1; python3 s$i.py; : $((i++)); python3 s$i.py", "123"),
        ("i=3; python3 s$i.py; : $((i--)); python3 s$i.py", "123"),
        ("i=1; python3 s$i.py; : $((i += 2)); python3 s$i.py", "123"),
        ("i=1; while read i; do python3 s$i.py; done < list", "123"),
        ("i=1; i=$(cat n); python3 s$i.py", "123"),
        ("i=`cat n`; python3 s$i.py; i=1; python3 s$i.py", "123"),
        ("for i in {1,3} 4; do python3 s$i.py; done", "123"),
        ("for t in 1:a 2:b; do python3 s${t%:*}.py; done", "123"),
        ("python3 s$(cat n).py; python3 t$(cat n).py", "123"),
        ("python3 s`cat n`.py", "123"),
        ("x=s$(cat n).py; $x", "123"),
        ("for i in 4 5 6 7 8 9; do" + " python3 t$i.py;" * 400 + " python3 s$i.py; done", "123"),
        ("cat list | xargs -I{} sh -c 'python3 s{}.py'", "123"),
        ("xargs -n1 -I % sh -c './s%.py' < list", "123"),
        ("python3 $x", "123"),
        ("$x.py", "123"),
        ("ls s1.py s3.py; $x", "13"),
        ("ls s?.py; $x", "123"),
        # Nobody looks at so many names one by one.
        ("ls | xargs wc -l s1.py" + " x%d" * 300 % (*range(300),), "1"),
        ("xargs python3 < list; ls s2.py", "2"),
        ("python3 t$x.py; bash s$x.sh; ./t$x.py", ""),
        ("for i in 1 2; do cat s$i.py; python3 -m py_compile s$i.py; ruff check s$i.py; done", ""),
        ("for i in 1 2; do echo s$i.py; done; ls s$i.py | xargs wc -l", ""),
        # The harness runs a test itself: it is made to be run again.
        ("for i in 1 2; do pytest -q s$i.py; done", ""),
        # So it is with what a program puts together.
        ("python3 -c '" + _starts_each('f"s{n}.py"') + "'", "123"),
        ("python3 -c '" + _starts_each('"s%d.py" % n') + "'", "123"),
        ("python3 -c '" + _starts_each('"s%.1d.py" % n') + "'", "123"),
        ("python3 -c '" + _starts_each('"s{}.py".format(n)') + "'", "123"),
        ("python3 -c '" + _starts_each('str(n) + ".py"') + "'", "123"),
        ("python3 -c '" + _starts_each('f"t{n}.py"') + "'", ""),
        ("python3 -c '" + _starts_each('"-V"') + '  print(f"s{n}.py")\'', ""),
        ("cat > b.py <<'E'\n" + _starts_each('f"s{n}.py"') + "E\npython3 b.py", "123"),
        ("cat > b.py <<'E'\n" + _starts_each('f"t{n}.py"') + "E\npython3 b.py", ""),
        ("node -e 'require(\"child_process\").execSync(`python3 s${n}.py`)'", "123"),
        ("ruby -e '(1..2).each { |n| system(\"python3 s#{n}.py\") }'", "123"),
        ("cat > b.pl <<'E'\nfor $n (1..2) { system(\"./s$n.py\"); }\nE\nperl b.pl", "123"),
        ("cat > b.js <<'E'\nrequire('child_process').exec(`./s${n}.py`)\nE\nnode b.js", "123"),
    ],
)
def test_a_command_may_have_run_what_it_puts_together(
    cursor: RecipeCursor, tmp_path: Path, command: str, may_have: str
) -> None:
    for n in "123":
        (tmp_path / f"s{n}.py").write_text(f"x = {n}\n", encoding="utf-8")
        _observe(cursor, f"cat > s{n}.py <<'E'\nx = {n}\nE")
    _observe(cursor, command)
    assert "".join(n for n in "123" if cursor.already_ran(f"s{n}.py")) == may_have
    assert cursor.needs_verification()


@pytest.mark.parametrize("driver", ["starts.py", "./starts.py", "starts.sh"])
def test_a_driver_that_starts_what_it_is_given_has_run_itself(
    cursor: RecipeCursor, tmp_path: Path, driver: str
) -> None:
    """So the question is about the script that it was given, and a suite there proves nothing."""
    first = "#!/usr/bin/env python3\n" if driver.endswith(".py") else "#!/bin/bash\n"
    text = (
        STARTS.format("sys.executable, *sys.argv[1:]") if ".py" in driver else 'python3 $x "$@"\n'
    )
    (tmp_path / driver).write_text(first + text, encoding="utf-8")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    command = (
        driver
        if driver.startswith("./")
        else f"{'python3' if '.py' in driver else 'bash'} {driver}"
    )
    _observe(cursor, f"tee a.py {driver}")
    _observe(cursor, f"{command} ?.py")
    assert cursor.needs_verification()
    assert cursor.nudge().startswith("a.py may have run")
    _observe(cursor, f"{command} pytest", "3 passed in 0.10s")
    assert cursor.needs_verification()


@pytest.mark.parametrize(
    ("command", "ran"),
    [
        # What stands behind the program is its argument.
        ("python3 - a.py < b.py", None),
        ("cat b.py | python3 - a.py", None),
        ("python3 - a.py <<E\nprint(1)\nE", None),
        ("python3 -uc 'print(1)' a.py", None),
        ("python3 -uc'print(1)' a.py", None),
        ("node -p 'process.argv[1]' a.js", None),
        ("node -e 'console.log(1)' a.js", None),
        ("ruby -pi -e 'gsub(/x/, %q(y))' a.rb", None),
        ("bash -s a.sh <<E\nls\nE", None),
        ("perl -i -pe 's/x/y/' ./a.py", None),
        ("php b.php ./a.sh", None),
        ("bash -s <<E\necho 'import a' > b.py\nls ./a.py\nE", None),
        ("go() { echo $1; }; go ./a.sh", None),
        # The script is the program.
        ("python3 - x < a.py", "a.py"),
        ("cat a.py | python3 -u - x", "a.py"),
        ("bash -es -- x < a.sh", "a.sh"),
        ("ruby -rdate a.rb", "a.rb"),
        ("node --enable-source-maps a.js", "a.js"),
        # The program loads it.
        ("python3 - <<E\nfrom a import f\nE", "a.py"),
        ("echo 'import a' | python3", "a.py"),
        ("python3 -c 'import importlib as i; i.import_module(\"a\")'", "a.py"),
        ("node -e 'const a = require(\"./a\")'", "a.js"),
        ("node --input-type=module - <<E\nimport a from './a.js'\nE", "a.js"),
        ("node -r ./a.js -e 1", "a.js"),
        ("tsx --eval 'import \"./a\"'", "a.ts"),
        ("ruby -e 'load \"./a.rb\"'", "a.rb"),
        ("ruby -ne 'BEGIN { require \"./a\" }' x", "a.rb"),
        ("python3 -c '__import__(\"a\")'", "a.py"),
    ],
)
def test_a_script_that_a_given_program_gets_has_not_run(
    cursor: RecipeCursor, tmp_path: Path, command: str, ran: str | None
) -> None:
    """It counted, for its name stands where a script's does. The harness does not run it either:
    it asks, as wherever the gate before ADR-0455 took it for run."""
    name = ran or re.findall(r"a\.\w+", command)[-1]
    (tmp_path / name).write_text("1\n", encoding="utf-8")
    _observe(cursor, f"cat > {name} <<'E'\n1\nE")
    _observe(cursor, command)
    assert cursor.needs_verification() is (ran is None)
    assert cursor.unrun_target() is None


@pytest.mark.parametrize(
    "script",
    [
        "pytest -q || true",
        "pytest -q\necho done",
        "pytest -q | tail -5",
        "if pytest -q; then echo fine; fi",
        "bash all.sh || true",
        "for x in 1 2; do pytest -q; done",
        "set -e\npytest -q other || true\npytest -q",
    ],
)
def test_a_suite_in_a_script_counts_as_in_the_command(
    cursor: RecipeCursor, tmp_path: Path, script: str
) -> None:
    """One summary does not speak for several runs (ADR-0460)."""
    (tmp_path / "ci.sh").write_text(script, encoding="utf-8")
    (tmp_path / "all.sh").write_text("pytest -q\n", encoding="utf-8")
    seen = []
    for at, says in enumerate(("1 failed, 2 passed in 0.10s", "3 passed in 0.10s")):
        (tmp_path / "a.py").write_text(f"x = {at}\n", encoding="utf-8")
        _observe(cursor, f"cat > a.py <<'E'\nx = {at}\nE")
        _observe(cursor, "bash ci.sh", says)
        seen.append(cursor.verified)
    assert seen == [False, script.count("pytest") + script.count("for") < 2]


@pytest.mark.parametrize("others", [[], ["tests/test_c.py"]])
def test_a_suite_that_a_script_narrows_is_the_whole_if_there_is_no_other(
    tmp_path: Path, others: list[str]
) -> None:
    census = ["tests/test_b.py", *others]
    cursor = RecipeCursor(enabled=True, workspace_root=tmp_path, test_file_census=lambda: census)
    (tmp_path / "ci.sh").write_text("pytest -q tests/test_b.py\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "cat > a.py <<'E'\nx = 1\nE")
    _observe(cursor, "bash ci.sh", "3 passed in 0.10s")
    assert (cursor.verified, cursor.suite_scoped_only) == (True, others != [])


def test_a_suite_that_a_script_shows_in_part_does_not_count(
    cursor: RecipeCursor, tmp_path: Path
) -> None:
    (tmp_path / "ci.sh").write_text("pytest -q | grep -o '[0-9]* passed'\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "cat > a.py <<'E'\nx = 1\nE")
    _observe(cursor, "bash ci.sh", "2 passed")
    assert not cursor.verified


@pytest.mark.parametrize("command", ["uv run viztracer a.py", "uv run python -m viztracer a.py"])
def test_a_runner_runs_a_script_through_a_program_that_nobody_knows(
    cursor: RecipeCursor, tmp_path: Path, command: str
) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "cat > a.py <<'E'\nx = 1\nE")
    assert cursor.needs_verification()
    _observe(cursor, command)
    assert not cursor.needs_verification()


def test_gnus_time_tells_that_a_script_failed(cursor: RecipeCursor, tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    times = "0.01user 0.00system 0:00.01elapsed 100%CPU (0avgtext+0avgdata 9216maxresident)k\n"
    times += "0inputs+0outputs (0major+1000minor)pagefaults 0swaps\n"
    failed = "hi\nCommand exited with non-zero status 2\n"
    for output, fails in ((failed + times, True), ("hi\n" + times, False)):
        _observe(cursor, "cat > a.py <<'E'\nx = 1\nE\n/usr/bin/time ./a.py | cat", output)
        assert cursor.needs_verification() is fails


@pytest.mark.parametrize(
    ("command", "code"), [("black a.py", 0), ("pre-commit run -a", 1), ("git commit -a -m x", 1)]
)
def test_a_formatter_leaves_what_a_script_does(
    cursor: RecipeCursor, tmp_path: Path, command: str, code: int
) -> None:
    script = tmp_path / "a.py"
    script.write_text("x=1\n", encoding="utf-8")
    _observe(cursor, "cat > a.py <<'E'\nx=1\nE\npython3 a.py")
    assert not cursor.needs_verification()
    script.write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, command, exit_code=code)
    assert not cursor.needs_verification()
    script.write_text("x = 2\n", encoding="utf-8")
    _observe(cursor, "black a.py && python3 gen.py")
    assert cursor.unrun_target() == str(script)


@pytest.mark.parametrize(
    ("command", "ends", "ran"),
    [
        ("echo >> {}", "completed", "a"),
        ("sed -i 's/$/ /' {}", "recipe_stalled", "a"),
        ("cp {0} b{0}; sed -i 's/$/ /' b{0}", "recipe_stalled", "a"),
        pytest.param("sed -i 's/$/\\r/' {}", "recipe_stalled", "a", marks=posix),
    ],
)
def test_a_blank_or_a_line_end_can_make_another_text(
    turn: _Turn, command: str, ends: str, ran: str
) -> None:
    """Behind a ``\\`` it breaks the script, and a run of the text before says nothing of that."""
    text = f"for x in \\\n  a\ndo\n  printf $x >> '{turn.log.as_posix()}'\ndone\n"
    calls = turn.write("a.sh", text), turn.sh("bash a.sh"), turn.sh(command.format("a.sh"))
    assert turn.play(*calls) == (ends, ran)


def test_line_ends_are_windows_own_there(
    cursor: RecipeCursor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``core.autocrlf`` is on there as a rule: ``git stash pop`` brings a text back with others."""
    script = tmp_path / "a.py"
    script.write_bytes(b"x = 1\ny = 2\n")
    _observe(cursor, "cat > a.py <<'E'\nx = 1\ny = 2\nE\npython3 a.py")
    script.write_bytes(b"x = 1\r\ny = 2\r\n\r\n")
    with monkeypatch.context() as there:
        there.setattr(recipe.os, "name", "nt")
        _observe(cursor, "git add a.py")
        due = cursor.needs_verification()
    assert not due


@pytest.mark.parametrize("behind", [False, True], ids=["alone", "with a command behind it"])
def test_a_write_tools_word_counts_if_nothing_ran_behind_it(
    cursor: RecipeCursor, behind: bool
) -> None:
    calls = [
        ToolCall(id="w", name="Write", arguments={"content": "x = 1\n"}),
        ToolCall(id="b", name="Bash", arguments={"command": "make clean"}),
    ]
    results = [
        ToolResultBlock(tool_use_id="w", data={"path": "a.py"}),
        ToolResultBlock(tool_use_id="b", data={"exit_code": 0}),
    ]
    cursor.observe(calls[: 1 + behind], results[: 1 + behind])
    assert cursor.needs_verification() is not behind  # the file is not there


def test_a_path_that_only_the_models_shell_knows_arms_nothing(cursor: RecipeCursor) -> None:
    _observe(cursor, "cat > \"$S/a.py\" <<'E'\nx = 1\nE")
    assert not cursor.needs_verification()  # ADR-0246


def test_a_file_that_a_foreign_script_writes_arms_nothing_new(
    cursor: RecipeCursor, tmp_path: Path
) -> None:
    (tmp_path / "setup.sh").write_text("cp a.txt made.py\n", encoding="utf-8")
    os.utime(tmp_path / "setup.sh", (0, 0))
    (tmp_path / "made.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "bash setup.sh")
    assert not cursor.needs_verification()


@pytest.mark.parametrize(
    "command",
    [
        "./tool a.py; nosuchrunner a.py",  # this one may have
        "nosuchrunner a.py; ./tool a.py",
        "./tool a.py; /nosuch/python3 a.py",
        "cp a.py b; ./b; nosuchrunner",
        "nosuchrunner a.py | ./tool",  # the exit code may be the other's
        "ls a.py | xargs nosuchrunner",
        "python3 a*.py; nosuchrunner a.py",
        "for f in *.py; do python3 $f; done; nosuchrunner ./a.py",
        ". ./activate; nosuchrunner a.py",  # it may be there for the command
        "hash -p ./tool nosuchrunner && nosuchrunner a.py",
    ],
)
@pytest.mark.parametrize("background", [False, True])
def test_what_may_have_run_is_not_run_again_for_a_program_that_is_not_there(
    tmp_path: Path, background: bool, command: str
) -> None:
    says = "".join(
        f"bash: line 1: {program}: No such file or directory\n"
        for program in ("nosuchrunner", "/nosuch/python3")
    )
    cursor = RecipeCursor(
        enabled=True, workspace_root=tmp_path, background_run=lambda _: ("completed", 127, says)
    )
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "cat > a.py <<'E'\nx = 1\nE")
    assert cursor.unrun_target() is not None
    if background:
        _observe(cursor, command, background=True, task_id="t", exit_code=None)
    else:
        _observe(cursor, command, says, exit_code=127)
    assert cursor.needs_verification()
    assert cursor.unrun_target() is None


def test_what_ran_before_the_script_was_there_ran_another(
    cursor: RecipeCursor, tmp_path: Path
) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    line = "python3 a*.py; cat > a.py <<'E'\nx = 1\nE\npython3.99 a.py"
    _observe(cursor, line, "bash: line 4: python3.99: command not found\n", exit_code=127)
    assert cursor.unrun_target() is not None  # and nothing has run this one


@pytest.mark.parametrize("over", [False, True])
def test_a_write_in_the_background_is_looked_at_when_it_is_over(tmp_path: Path, over: bool) -> None:
    stands = [("running", None, "")]
    cursor = RecipeCursor(
        enabled=True, workspace_root=tmp_path, background_run=lambda _: stands[-1]
    )
    (tmp_path / "a.py").write_text("x = ", encoding="utf-8")  # it is still at it
    line = "cat > a.py <<'E'\nx = 1\nE\nsleep 1; python3 a.py"
    _observe(cursor, line, background=True, task_id="t", exit_code=None)
    assert not cursor.needs_verification()
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    if over:
        stands.append(("completed", 0, ""))
    for command in ("ls", "cat > a.py <<'E'\nx = 1\nE"):  # the same text once more
        _observe(cursor, command)
        assert not cursor.needs_verification()
        assert cursor.already_ran("a.py")


def test_and_first_where_its_words_lead_to(tmp_path: Path) -> None:
    """The turn may have written another script of that name since."""
    stands = [("running", None, "")]
    cursor = RecipeCursor(
        enabled=True, workspace_root=tmp_path, background_run=lambda _: stands[-1]
    )
    first, later = tmp_path / "sub" / "a.py", tmp_path / "a.py"
    first.parent.mkdir()
    line = "cd sub && echo 'x = 1' >> a.py; sleep 1"
    _observe(cursor, line, background=True, task_id="t", exit_code=None)
    first.write_text("x = 1\n", encoding="utf-8")
    later.write_text("x = 2\n", encoding="utf-8")
    os.utime(first, (time.time() - 1, time.time() - 1))
    _observe(cursor, "cat > a.py <<'E'\nx = 2\nE\npython3 a.py")
    stands.append(("completed", 0, ""))
    _observe(cursor, "ls")
    assert cursor.needs_verification()
    assert cursor.unrun_target() == str(first)


@pytest.mark.parametrize("command", ["cp a.py b.py", "mv a.py b.py", "cat a.py > b.py"])
@pytest.mark.parametrize(("run", "counts"), [("python3 a.py", True), ("python3 a.py | cat", False)])
def test_a_copy_of_a_server_holds_nothing_back_as_long_as_that_runs(
    tmp_path: Path, run: str, counts: bool, command: str
) -> None:
    stands: list[tuple[str, int | None, str]] = [("running", None, "")]
    cursor = RecipeCursor(
        enabled=True, workspace_root=tmp_path, background_run=lambda _: stands[-1]
    )
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "cat > a.py <<'E'\nx = 1\nE")
    _observe(cursor, run, background=True, task_id="t", exit_code=None)
    assert not cursor.needs_verification()
    (tmp_path / "a.py").replace(tmp_path / "b.py")
    if not command.startswith("mv"):
        (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, command)
    for _ in range(2):  # it is looked at anew each time
        assert cursor.needs_verification() is not counts
    (tmp_path / "c.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "cp b.py c.py")
    assert cursor.needs_verification() is not counts
    stands.append(("completed", 1, ""))
    assert cursor.needs_verification()
    assert cursor.unrun_target() is None


@pytest.mark.parametrize("works", [True, False])
def test_a_text_from_before_the_turn_says_nothing_of_what_the_turn_wrote(
    turn: _Turn, works: bool
) -> None:
    """A fix on a branch of its own is done, though the old text is there again, which failed. A
    change that failed is not, though nothing is left of it."""
    fails, runs = turn.quiet, turn.good
    turn.old("a.py", (fails if works else runs)("o"))
    turn.commit()
    calls = [
        turn.sh("python a.py"),
        turn.sh("git checkout -q -b fix"),
        turn.write("a.py", (runs if works else fails)("n")),
        turn.sh("python a.py"),
        turn.sh("git commit -q -a -m x"),
        turn.sh("git checkout -q main"),
    ]
    assert turn.play(*calls) == ("completed" if works else "recipe_stalled", "on")


@pytest.mark.parametrize(
    ("commands", "reason", "ran"),
    [
        (["git stash", "git stash pop", "python a.py", "git stash"], "completed", "a"),
        (
            ["python a.py", "git stash", "git stash pop", "git show HEAD:a.py > a.py"],
            "recipe_stalled",
            "ao",
        ),
    ],
)
def test_nothing_is_known_of_a_text_for_its_time_in_the_place_of_the_turns(
    turn: _Turn, commands: list[str], reason: str, ran: str
) -> None:
    """Not that the turn's own had not run by then, nor that it had if the turn then writes this."""
    turn.old("a.py", turn.quiet("o"))
    turn.commit()
    calls = turn.write("a.py", turn.good()), *map(turn.sh, commands)
    assert turn.play(*calls) == (reason, ran)


def test_a_text_that_comes_back_twice_has_its_newest_run(turn: _Turn) -> None:
    """It failed before it was away the first time, and has worked since."""
    turn.old("a.py", turn.good("o"))
    turn.commit()
    new = turn.good("n") + "import os, sys\nsys.exit(not os.path.exists('ok'))\n"
    run, away, back = "python a.py", "git stash -q", "git stash pop -q"
    lines = [run, away, back, "touch ok", run, away, back]
    assert turn.play(turn.write("a.py", new), *map(turn.sh, lines)) == ("completed", "nn")


def test_a_server_runs_on_while_git_holds_its_text_away(tmp_path: Path) -> None:
    stands: list[tuple[str, int | None, str]] = [("running", None, "")]
    cursor = RecipeCursor(
        enabled=True, workspace_root=tmp_path, background_run=lambda _: stands[-1]
    )
    for command, text in (
        ("cat > a.py <<'E'\nx = 1\nE", "x = 1\n"),
        ("python3 a.py", "x = 1\n"),
        ("git stash", "x = 0\n"),
        ("git stash pop", "x = 1\n"),
    ):
        (tmp_path / "a.py").write_text(text, encoding="utf-8")
        if "python3" in command:
            _observe(cursor, command, background=True, task_id="t", exit_code=None)
        else:
            _observe(cursor, command)
    assert not cursor.needs_verification()
    assert cursor.already_ran("a.py")
    stands.append(("completed", 1, ""))
    assert cursor.needs_verification()
    assert cursor.unrun_target() is None


@pytest.mark.parametrize("demand", [None, "42"])
def test_a_text_that_git_brings_has_to_show_a_demanded_output(
    tmp_path: Path, demand: str | None
) -> None:
    """Whoever wrote it. Without such a demand the turn answers for its own texts only."""
    cursor = RecipeCursor(enabled=True, workspace_root=tmp_path, acceptance=demand)
    (tmp_path / "a.py").write_text("print(42)\n", encoding="utf-8")
    _observe(cursor, "cat > a.py <<'E'\nprint(42)\nE")
    _observe(cursor, "python3 a.py", "42\n")
    assert not cursor.needs_verification()
    (tmp_path / "a.py").write_text("print(4)\n", encoding="utf-8")
    _observe(cursor, "git checkout a.py")
    assert cursor.needs_verification() is (demand is not None)


def test_an_older_suite_that_ends_later_takes_nothing_back(tmp_path: Path) -> None:
    stands: list[tuple[str, int | None, str]] = [("running", None, "")]
    cursor = RecipeCursor(
        enabled=True, workspace_root=tmp_path, background_run=lambda _: stands[-1]
    )
    for name, data in (
        ("a.py", {"background": True, "task_id": "t", "exit_code": None}),
        ("b.py", {}),
    ):
        (tmp_path / name).write_text("x = 1\n", encoding="utf-8")
        _observe(cursor, f"cat > {name} <<'E'\nx = 1\nE")
        _observe(cursor, "pytest -q", "1 passed in 0.01s", **data)
    stands.append(("completed", 0, "1 passed in 9.00s"))
    assert not cursor.needs_verification()


def test_a_command_that_no_system_can_start_does_not_end_the_turn(turn: _Turn) -> None:
    calls = turn.write("a.py", turn.good()), turn.sh("cd \0; touch a.py")
    assert turn.play(*calls) == ("completed", "a")


def test_no_line_breaks_the_gate(tmp_path: Path) -> None:
    """Whatever stands in a command and in what it printed, the turn goes on."""
    words = ["python3 a.py", "./go.sh", "pytest -q", "echo failed", 'echo "exit=$?"', "cd sub"]
    words += ["cat > a.py <<'E'\nx = 1\nE\n", "mv a.py sub/", "{", "}", "(", ")", "'", "$("]
    joints = [" && ", " || ", "; ", "\n", " | ", " & ", " "]
    prints = ["", "failed", "exit=0", "exit=2", "1 passed in 0.01s", "Traceback (most recent call"]
    chance = random.Random(7)
    (tmp_path / "go.sh").write_text("python3 a.py || echo failed\n", encoding="utf-8")
    for _ in range(500):
        cursor = RecipeCursor(enabled=True, workspace_root=tmp_path)
        (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
        _observe(cursor, "cat > a.py <<'E'\nx = 1\nE")
        line = "".join(
            chance.choice(words) + chance.choice(joints) for _ in range(chance.randint(1, 6))
        )
        output = "\n".join(chance.choice(prints) for _ in range(3))
        _observe(cursor, line + chance.choice(words), output, exit_code=chance.choice([0, 0, 2]))
        if cursor.needs_verification():
            assert cursor.nudge()


def test_a_background_command_is_only_asked_for_when_a_file_differs(tmp_path: Path) -> None:
    asked: list[str] = []

    def stands(task_id: str) -> tuple[str, int | None, str]:
        asked.append(task_id)
        return "running", None, ""

    cursor = RecipeCursor(enabled=True, workspace_root=tmp_path, background_run=stands)
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    _observe(cursor, "cat > a.py <<'E'\nx = 1\nE\npython3 a.py")
    _observe(cursor, "npm run dev", background=True, task_id="t", exit_code=None)
    _observe(cursor, "ls")
    assert asked == []
    (tmp_path / "a.py").write_text("x = 2\n", encoding="utf-8")
    _observe(cursor, "ls")
    assert asked == ["t"]


#: An edit that leaves a script as good as it was, and one that breaks it.
EDITS = {"@EDIT": "'s/x$/y/'", "@BREAK": "'s/^# x$/raise SystemExit(2)/'"}


@one_way
@pytest.mark.parametrize(
    ("ends", "ran", "commands"),
    [
        ("completed", "ao", ["python a.py", "cp other/a.py b.py"]),
        ("completed", "ao", ["python a.py", "cd other && cp a.py b.py"]),
        ("completed", "a", ["python a.py", "cd lib && cp ../a.py b.py"]),
        ("completed", "ao", ["python a.py", "cp x.py b.py"]),
        ("completed", "aa", ["python a.py", "sed -i @EDIT a.py && cp a.py b.py"]),
        ("completed", "aaa", ["python a.py", "python a.py && sed -i @EDIT a.py && cp a.py b.py"]),
        ("completed", "aa", ["python a.py", "cp a.py b.py && sed -i @EDIT b.py"]),
        ("completed", "a", ["python a.py", "@W b.py", "mv a.py b.py || true"]),
        ("completed", "ab", ["python a.py", "@W b.py", 'cd "$HOME" && cp a.py b.py']),
        ("completed", "aa", ["python a.py", "cp a.py b.py && perl -pi -e @EDIT b.py"]),
        ("completed", "aa", ["python a.py", "cp a.py b.py", "perl -pi -e @EDIT b.py"]),
        (
            "completed",
            "aa",
            ["python a.py", "cp a.py b.py", "perl -pi -e @EDIT ./b.py; false || true"],
        ),
        ("completed", "aa", ["python a.py", "cp a.py b.py", "perl -pi -e @EDIT *.py"]),
        ("completed", "aa", ["python a.py", "cp a.py b.py", "perl -pi -e @EDIT {b,c}.py"]),
        ("completed", "aa", ["python a.py", "cp a.py b.py", "f=b.py; perl -pi -e @EDIT $f"]),
        (
            "completed",
            "aa",
            ["python a.py", "cp a.py b.py", "for f in *.py; do sed -i @EDIT $f; done"],
        ),
        ("completed", "aa", ["python a.py", "cp a.py b.py", "sed -i @EDIT b.py c.txt"]),
        ("completed", "ao", ["python a.py", "cp a.py b.py", "cp other/b.py ."]),
        ("completed", "a", ["python a.py", "cp a.py b.py", "ls b.py | xargs cp"]),
        ("completed", "a", ["python a.py", "cp a.py b.py", "git checkout b.py"]),
        ("completed", "ao", ["python a.py", "cp a.py b.py", "python fix.py b.py"]),
        ("completed", "aa", ["python a.py", "perl -pi -e @EDIT a.py", "cp a.py b.py"]),
        ("completed", "aa", ["python a.py", "perl -pi -e @EDIT a.py && cp a.py b.py"]),
        (
            "completed",
            "aa",
            ["python a.py", "cp a.py b.py && mv b.py c.py && perl -pi -e @EDIT c.py"],
        ),
        ("completed", "a", ["python a.py", "cp -n a.py b.py"]),
        ("completed", "a", ["python a.py", "cp -u a.py b.py"]),
        ("completed", "a", ["python a.py", "cp -i a.py b.py"]),
        ("completed", "a", ["python a.py", "mv --no-clobber a.py b.py"]),
        ("completed", "a", ["python a.py", "cp a.py b.py || true"]),
        ("completed", "aa", ["python a.py", "cp a.py old/a.py && perl -pi -e @EDIT old/a.py"]),
        ("completed", "aa", ["python a.py", "touch a.py && perl -pi -e @EDIT a.py"]),
        ("completed", "aa", ["python a.py", "perl -pi -e @EDIT a.py && cp a.py old/a.py"]),
        ("completed", "aa", ["python a.py", "perl -pi -e @EDIT a.py", "touch a.py"]),
        (
            "completed",
            "aa",
            ["python a.py", "cp a.py b.py", "ls b.py nosuch", "perl -pi -e @EDIT b.py; false"],
        ),
        (
            "completed",
            "ao",
            ["python a.py", "cp a.py b.py", "ls b.py nosuch", "cp c.py b.py && false"],
        ),
        (
            "completed",
            "aa",
            ["python a.py", "cp a.py b.py", "ls b.py nosuch", "echo '# more' >> b.py && false"],
        ),
        (
            "completed",
            "a",
            [
                "python a.py",
                "cp a.py b.py",
                "ls -l b.py | wc -l; cat ./b.py 2>/dev/null; wc -l *.py",
            ],
        ),
        (
            "completed",
            "a",
            ["python a.py", "cp a.py b.py", "cat > README.md <<'E'\nRun b.py now.\nE"],
        ),
        (
            "completed",
            "a",
            ["python a.py", "cp a.py b.py", "cat b.py 2>/dev/null; ls b.py 2>/dev/null"],
        ),
        ("completed", "aa", ["python a.py", "cp a.py b.py", "python -c 'import b'"]),
        (
            "completed",
            "a",
            ["python a.py", "cp a.py b.py", "git add b.py && git commit -m 'Add b.py'"],
        ),
        ("completed", "a", ["python a.py", "cp a.py b.py", "rm b.py"]),
        (
            "completed",
            "a",
            ["python a.py", "cp a.py b.py", "find . -name b.py; ls b.py | xargs cat"],
        ),
        ("completed", "ao", ["python a.py", "cp a.py b.py", "chmod +x b.py && python fix.py"]),
        (
            "completed",
            "aa",
            ["python a.py", "cp a.py b.py", "perl -pi -e @EDIT b.py", "python b.py"],
        ),
        (
            "completed",
            "aa",
            ["python a.py", "cp a.py b.py", "perl -pi -e @EDIT b.py && python b.py"],
        ),
        (
            "completed",
            "aa",
            ["python a.py", "perl -pi -e @EDIT a.py", "python a.py", "cp a.py b.py"],
        ),
        ("completed", "ab", ["python a.py", "@W a.py", "python a.py", "cp a.py b.py"]),
        ("completed", "a", ["python a.py", "rm -f b.py; cp a.py b.py"]),
        ("completed", "a", ["python a.py", "cp -pv a.py b.py"]),
        ("completed", "a", ["python a.py", "cp --preserve=all a.py b.py"]),
        ("completed", "a", ["python a.py", "mv -f a.py b.py"]),
        ("completed", "aa", ["python a.py", "perl -pi -e @EDIT a.py"]),
        (
            "completed",
            "aaa",
            ["python a.py", "cp a.py b.py", "python b.py", "perl -pi -e @EDIT b.py"],
        ),
        (
            "completed",
            "ab",
            ["python a.py", "cp a.py b.py", "@W b.py", "python b.py", "perl -pi -e @EDIT b.py"],
        ),
        ("completed", "aa", ["python a.py", "python a.py | tail -3", "mv a.py b.py"]),
        ("completed", "aa", ["python a.py | tail -3", "python a.py", "mv a.py b.py"]),
        ("completed", "a", ["python a.py | tail -3"]),
        ("completed", "aa", ["python a.py | tail -3", "cp a.py b.py", "python b.py"]),
        ("completed", "ab", ["python a.py | tail -3", "@W a.py", "python a.py", "mv a.py b.py"]),
        ("completed", "ao", ["python a.py", "cp a.py b.py && cp c.py ./b.py"]),
        ("completed", "ab", ["@W lib/a.py", "python a.py", "cp a.py b.py"]),
        ("completed", "ba", ["@W lib/b.py", "python lib/b.py", "python a.py", "cp a.py b.py"]),
        ("completed", "boa", ["@W lib/c.py", "python lib/c.py", "cp c.py b.py"]),
        (
            "completed",
            "ooa",
            ["(cd lib && cp ../x.py d.py)", "python lib/d.py", "cp lib/d.py b.py"],
        ),
        ("completed", "a", ["python a.py", "cp a.py b.py && cp a.py old/b.py"]),
        ("completed", "a", ["python a.py", "touch c.py"]),
        ("completed", "boa", ["@W lib/c.py", "python lib/c.py", "(cd lib && ls) && cp c.py b.py"]),
        ("completed", "boa", ["@W lib/c.py", "python lib/c.py", "cp c.py b.py && cd lib"]),
        ("completed", "boa", ["@W lib/c.py", "python lib/c.py", "cd lib | cat && cp c.py b.py"]),
        ("completed", "ba", ["@W lib/c.py", "python lib/c.py", "cd lib || true && cp c.py b.py"]),
        ("completed", "a", ["python a.py", 'cd "$X" && cp a.py old/a.py']),
        ("completed", "a", ["mv a.py old/a.py"]),
        ("completed", "a", ["mv a.py old/a.py", "mv old/a.py old/b.py"]),
        ("completed", "a", ["python a.py", "cd @HERE && cp a.py b.py"]),
        ("completed", "a", ["python a.py", 'cd "$X" && touch a.py']),
        ("completed", "a", ["python a.py", "cd lib && cp ../a.py b.py", "cd lib && mv b.py c.py"]),
        (
            "completed",
            "ab",
            ["python a.py", "@W b.py", "python b.py | tail -1", "cp a.py b.py", "mv b.py c.py"],
        ),
        ("completed", "a", ["mv a.py old/a.py || true"]),
        ("completed", "a", ["cp a.py b.py"]),
        ("completed", "a", ["mv a.py b.py || true"]),
        ("completed", "a", ["mv a.py b.py"]),
        ("completed", "a", ["mv a.py b.py", "python b.py"]),
        ("completed", "ao", ["python a.py", "mv a.py b.py && cp c.py a.py"]),
        ("completed", "boa", ["@W c.py", "python c.py", "cp other/c.py b.py"]),
        ("recipe_stalled", "aa", ["python a.py", "sed -i @BREAK a.py && cp a.py b.py"]),
        (
            "recipe_stalled",
            "aaa",
            ["python a.py", "python a.py && sed -i @BREAK a.py && cp a.py b.py"],
        ),
        ("recipe_stalled", "aa", ["python a.py", "cp a.py b.py && sed -i @BREAK b.py"]),
        ("recipe_stalled", "aa", ["python a.py", "cp a.py b.py && perl -pi -e @BREAK b.py"]),
        ("recipe_stalled", "aa", ["python a.py", "cp a.py b.py", "perl -pi -e @BREAK b.py"]),
        (
            "recipe_stalled",
            "aa",
            ["python a.py", "cp a.py b.py", "perl -pi -e @BREAK ./b.py; false || true"],
        ),
        ("recipe_stalled", "aa", ["python a.py", "cp a.py b.py", "perl -pi -e @BREAK *.py"]),
        ("recipe_stalled", "aa", ["python a.py", "cp a.py b.py", "perl -pi -e @BREAK {b,c}.py"]),
        ("recipe_stalled", "aa", ["python a.py", "cp a.py b.py", "f=b.py; perl -pi -e @BREAK $f"]),
        (
            "recipe_stalled",
            "aa",
            ["python a.py", "cp a.py b.py", "for f in *.py; do sed -i @BREAK $f; done"],
        ),
        (
            "recipe_stalled",
            "a",
            ["python a.py", "cp a.py b.py", "ls b.py | xargs perl -pi -e @EDIT"],
        ),
        (
            "recipe_stalled",
            "a",
            ["python a.py", "cp a.py b.py", "ls b.py | xargs perl -pi -e @BREAK"],
        ),
        (
            "recipe_stalled",
            "a",
            ["python a.py", "cp a.py b.py", "echo b.py > list; xargs perl -pi -e @EDIT < list"],
        ),
        (
            "recipe_stalled",
            "a",
            ["python a.py", "cp a.py b.py", "echo b.py > list; xargs perl -pi -e @BREAK < list"],
        ),
        ("recipe_stalled", "aa", ["python a.py", "cp a.py b.py", "sed -i @BREAK b.py c.txt"]),
        (
            "recipe_stalled",
            "aa",
            ["python a.py", "cp a.py b.py", "python b.py | tail -1; perl -pi -e @EDIT b.py"],
        ),
        (
            "recipe_stalled",
            "aa",
            ["python a.py", "cp a.py b.py", "python b.py | tail -1; perl -pi -e @BREAK b.py"],
        ),
        ("recipe_stalled", "aa", ["python a.py", "perl -pi -e @BREAK a.py", "cp a.py b.py"]),
        (
            "recipe_stalled",
            "aa",
            ["python a.py", "perl -pi -e @EDIT a.py", "python a.py || true", "cp a.py b.py"],
        ),
        (
            "recipe_stalled",
            "aa",
            ["python a.py", "perl -pi -e @BREAK a.py", "python a.py || true", "cp a.py b.py"],
        ),
        (
            "recipe_stalled",
            "aa",
            [
                "python a.py",
                'python -c \'import a; open("a.py", "a").write("# more")\'',
                "cp a.py b.py",
            ],
        ),
        (
            "recipe_stalled",
            "aa",
            [
                "python a.py",
                'python -c \'import a; open("a.py", "a").write("raise SystemExit(2)")\'',
                "cp a.py b.py",
            ],
        ),
        ("recipe_stalled", "aa", ["python a.py", "perl -pi -e @BREAK a.py && cp a.py b.py"]),
        (
            "recipe_stalled",
            "aa",
            ["python a.py", "cp a.py b.py && mv b.py c.py && perl -pi -e @BREAK c.py"],
        ),
        (
            "recipe_stalled",
            "aa",
            ["python a.py", "cp a.py old/a.py && perl -pi -e @BREAK old/a.py"],
        ),
        ("recipe_stalled", "aa", ["python a.py", "touch a.py && perl -pi -e @BREAK a.py"]),
        ("recipe_stalled", "aa", ["python a.py", "perl -pi -e @BREAK a.py && cp a.py old/a.py"]),
        ("recipe_stalled", "aa", ["python a.py", "perl -pi -e @BREAK a.py", "touch a.py"]),
        (
            "recipe_stalled",
            "aa",
            ["python a.py", "cp a.py b.py", "ls b.py nosuch", "perl -pi -e @BREAK b.py; false"],
        ),
        (
            "recipe_stalled",
            "aa",
            [
                "python a.py",
                "cp a.py b.py",
                "ls b.py nosuch",
                "echo 'raise SystemExit(2)' >> b.py && false",
            ],
        ),
        (
            "recipe_stalled",
            "aa",
            ["python a.py", "cp a.py b.py", "perl -pi -e @BREAK b.py", "python b.py"],
        ),
        (
            "recipe_stalled",
            "aa",
            ["python a.py", "cp a.py b.py", "perl -pi -e @BREAK b.py && python b.py"],
        ),
        (
            "recipe_stalled",
            "aa",
            ["python a.py", "perl -pi -e @BREAK a.py", "python a.py", "cp a.py b.py"],
        ),
        ("recipe_stalled", "aa", ["python a.py", "perl -pi -e @BREAK a.py"]),
        (
            "recipe_stalled",
            "aaa",
            ["python a.py", "cp a.py b.py", "python b.py", "perl -pi -e @BREAK b.py"],
        ),
    ],
)
def test_a_copy_keeps_its_run_as_long_as_it_keeps_its_text(
    turn: _Turn, ends: str, ran: str, commands: list[str]
) -> None:
    """The commands of ADR-0455's third amendment, which went by their words and asked about most of
    these copies. ``@W`` writes a script with the tool, and those from before the turn leave an o.
    """
    for path in ("other/a.py", "other/b.py", "other/c.py", "x.py", "c.py", "fix.py"):
        turn.old(path, turn.good("o"))
    for path, text in {"c.txt": "x\n", "lib/n.txt": "", "old/n.txt": ""}.items():
        turn.old(path, text)
    if any("git " in command for command in commands):
        turn.commit()
    edits = {**EDITS, "@HERE": f"'{turn.root.as_posix()}'"}
    calls = [turn.write("a.py", turn.good() + "# x\n")]
    for command in commands:
        for word, edit in edits.items():
            command = command.replace(word, edit)
        written = command.removeprefix("@W ")
        new = written != command
        calls.append(turn.write(written, turn.good("b")) if new else turn.sh(command))
    assert turn.play(*calls) == (ends, ran)
