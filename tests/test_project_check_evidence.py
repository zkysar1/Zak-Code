"""What proves that the project's own check passes (ADR-0458).

A turn that changed code may not end ``completed`` until ``verify_command`` has passed. It passed
only if the whole command ran, by itself, to its end, and no code changed after it. Real shell and
real files, scripted provider, both turn paths.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from zakcode import background
from zakcode.agent.loop import AgentLoop
from zakcode.agent.verify import VerificationGate, _behind_the_check, code_snapshot
from zakcode.background import BackgroundTask, BackgroundTasks
from zakcode.config import PermissionTier, Settings
from zakcode.events import AgentDone, AgentEvent, AgentToolCall
from zakcode.hooks import (
    HookEvent,
    HookManager,
    HookPayload,
    HookResult,
    TurnEndPayload,
    TurnEndResult,
)
from zakcode.messages import Message, ToolResultBlock
from zakcode.permissions import PermissionMode, PermissionPolicy
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.session.say_inbox import say_path
from zakcode.session.store import Session
from zakcode.tasks import Task
from zakcode.tools import (
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    default_registry,
)
from zakcode.tools.builtins import bash as bash_tool
from zakcode.tools.builtins.task_output import TaskOutputTool

BOTH = pytest.mark.parametrize("streaming", [False, True], ids=["buffered", "streamed"])

CHECK = "sh check.sh"
#: Fails while a file under ``src`` holds the word "bad". It reads them first, leaves a mark, and
#: then takes its time. With an argument it looks at nothing.
CHECK_SH = """\
bad=$(grep -rl bad src)
echo ran >> .checks
sleep {seconds}
if [ $# -gt 0 ]; then echo "1 passed"; exit 0; fi
if [ -n "$bad" ]; then echo "1 failed: $bad"; exit 1; fi
echo "all passed"
"""
#: C, which the gate for written scripts leaves alone: what is counted is the project check's.
GOOD, FINE, BAD = "int a;\n", "int a = 2;\n", "int bad;\n"


class _Provider(Provider):
    """Plays its moves, then only says that it is done. Keeps the last thing said to it.

    ``meanwhile`` is what somebody else does while the model thinks about its last move.
    """

    def __init__(
        self, *moves: list[ToolCall], meanwhile: Callable[[], object] = lambda: None
    ) -> None:
        self._script = [*(LLMResult(tool_calls=m) for m in moves), LLMResult(text="done")]
        self._meanwhile = meanwhile
        self.calls = 0
        self.told: list[str] = []

    async def acomplete(self, messages: list[Message], **_: Any) -> LLMResult:
        self.told.append(messages[-1].text)
        self.calls += 1
        if self.calls == len(self._script) - 1:
            self._meanwhile()
        move = self._script[min(self.calls, len(self._script)) - 1]
        for call in move.tool_calls:
            if call.name == "TaskOutput":  # for what the last call started
                (started,) = (b for b in messages[-1].blocks if isinstance(b, ToolResultBlock))
                call.arguments = {"task_id": (started.data or {})["task_id"], "timeout": 60_000}
        return move

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(supports_tools=True, context_window=8192)


def _write(content: str, path: str = "src/a.c") -> ToolCall:
    return ToolCall(id="w", name="Write", arguments={"file_path": path, "content": content})


def _bash(command: str, **more: Any) -> ToolCall:
    return ToolCall(id=command, name="Bash", arguments={"command": command, **more})


def _call(command: str) -> ToolCall:
    """The same with one id for every call, as some providers have it."""
    return ToolCall(id="call", name="Bash", arguments={"command": command})


_LOOK = ToolCall(id="call", name="Read", arguments={"file_path": "src/a.c"})
_WAIT = ToolCall(id="t", name="TaskOutput", arguments={})
#: Writes bad code as soon as the wait for it runs. A fixed pause can be over before that on a busy
#: machine, and what changes between two calls is not the turn's (ADR-0458).
_WRITES_IN_THE_WAIT = (
    "for i in $(seq 600); do [ -e .wait ] && break; sleep 0.05; done; echo 'int bad;' > src/a.c"
)


def _project(root: Path, *, seconds: float = 0, check: str = CHECK_SH) -> None:
    (root / "src").mkdir()
    (root / "src" / "a.c").write_text(GOOD, encoding="utf-8", newline="\n")
    (root / "src" / "b.c").write_text("int b;\n", encoding="utf-8", newline="\n")
    (root / "check.sh").write_text(check.format(seconds=seconds), encoding="utf-8", newline="\n")


def _turn(
    root: Path,
    streaming: bool,
    provider: _Provider,
    registry: ToolRegistry | None = None,
    events: list[AgentEvent] | None = None,
    session: Session | None = None,
    **more: Any,
) -> str:
    """Why a turn over the project in ``root`` ended. ``events`` takes what it streamed."""

    async def turn() -> str:
        loop = AgentLoop(
            provider,
            registry or default_registry(),
            session or Session(cwd=str(root), model="test"),
            workspace_root=root,
            settings=Settings(verify_command=CHECK),
            max_iterations=20,
            **more,
        )
        try:
            if not streaming:
                return (await loop.arun_turn("do the work")).stop_reason
            seen = [event async for event in loop.astream_turn("do the work")]
            if events is not None:
                events.extend(seen)
            return next(e.stop_reason for e in seen if isinstance(e, AgentDone))
        finally:
            await loop.background_tasks.kill_all()

    return asyncio.run(turn())


def _checks(root: Path) -> int:
    marks = root / ".checks"
    return marks.read_text(encoding="utf-8").count("ran") if marks.exists() else 0


# ── a change after the check ─────────────────────────────────────────────────


@BOTH
@pytest.mark.parametrize(
    "moves",
    [
        [[_write(FINE)], [_bash(CHECK)], [_write(BAD)]],
        [[_bash(CHECK)], [_write(BAD)]],
        [[_bash(CHECK), _write(BAD)]],
    ],
    ids=["checked, then edited", "a first look, then an edit", "both in one reply"],
)
def test_an_edit_after_the_check_is_checked_again(
    tmp_path: Path, moves: list[list[ToolCall]], streaming: bool
) -> None:
    _project(tmp_path)
    provider = _Provider(*moves)

    assert _turn(tmp_path, streaming, provider) == "verification_failed"
    assert "1 failed: src/a.c" in provider.told[-1]


@BOTH
@pytest.mark.parametrize(
    "command",
    [
        "echo 'int bad;' > src/a.c",
        "echo 'bad();' > src/a.c",
        "sed -i 's/int a/int bad/' src/a.c",
        f"\"{Path(sys.executable).as_posix()}\" -c \"open('src/a.c', 'a').write('int bad;')\"",
        "echo 'int bad;' > src/new.c",
        "echo 'int bad;' > src/a.c; ls src",
    ],
    ids=["redirect", "same size", "sed", "a program", "a new file", "then something else"],
)
def test_code_that_a_shell_command_changed_is_checked(
    tmp_path: Path, command: str, streaming: bool
) -> None:
    _project(tmp_path)
    before = _Provider([_bash(CHECK)], [_bash(command)])
    assert _turn(tmp_path, streaming, before) == "verification_failed"
    assert _turn(tmp_path, streaming, _Provider([_bash("ls src")])) == "completed", "a new turn"


@BOTH
def test_removed_code_is_checked(tmp_path: Path, streaming: bool) -> None:
    _project(tmp_path, check="test -f src/b.c\n")
    assert _turn(tmp_path, streaming, _Provider([_bash("rm src/b.c")])) == "verification_failed"


@BOTH
@pytest.mark.parametrize(
    "moves",
    [
        [[_bash(CHECK), _bash("sed -i 's/int a/int bad/' src/a.c")]],
        [[_bash(f"{CHECK} && sed -i 's/int a/int bad/' src/a.c")]],
        [[_bash(_WRITES_IN_THE_WAIT, run_in_background=True)], [_WAIT]],
    ],
    ids=["in one reply", "in one command", "in the background"],
)
def test_code_that_changes_behind_the_check_is_checked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moves: list[list[ToolCall]], streaming: bool
) -> None:
    wait = TaskOutputTool.execute

    async def execute(self: TaskOutputTool, args: dict, ctx: ToolContext) -> ToolResult:
        (tmp_path / ".wait").touch()
        return await wait(self, args, ctx)

    monkeypatch.setattr(TaskOutputTool, "execute", execute)
    _project(tmp_path)
    provider = _Provider([_write(FINE)], [_bash(CHECK)], *moves)
    assert _turn(tmp_path, streaming, provider) == "verification_failed"


class _Codegen(Tool):
    """A tool the gate does not know, such as an MCP server's."""

    spec = ToolSpec(
        name="codegen",
        description="Writes code.",
        parameters={"type": "object", "properties": {}},
        required_permission=PermissionTier.DANGER_FULL_ACCESS,
    )

    async def execute(self, args: dict, ctx: ToolContext) -> ToolResult:
        (Path(ctx.workspace_root) / "src" / "new.c").write_text(BAD, encoding="utf-8")
        return ToolResult.ok("written")


@BOTH
def test_code_that_any_other_tool_wrote_is_checked(tmp_path: Path, streaming: bool) -> None:
    _project(tmp_path)
    registry = default_registry()
    registry.register(_Codegen())
    provider = _Provider([ToolCall(id="c", name="codegen", arguments={})])
    assert _turn(tmp_path, streaming, provider, registry) == "verification_failed"


@BOTH
def test_code_that_a_hook_changed_behind_a_command_is_checked(
    tmp_path: Path, streaming: bool
) -> None:
    async def generate(_: HookPayload) -> HookResult:
        (tmp_path / "src" / "new.c").write_text(BAD, encoding="utf-8")
        return HookResult()

    _project(tmp_path)
    hooks = HookManager()
    hooks.register(HookEvent.POST_TOOL_USE, generate)
    provider = _Provider([_bash("ls src")])
    assert _turn(tmp_path, streaming, provider, hook_manager=hooks) == "verification_failed"


@BOTH
@pytest.mark.parametrize("moves", [[], [[_write(FINE)], [_bash(CHECK)]]], ids=["looked", "checked"])
def test_what_somebody_else_saves_meanwhile_is_not_the_turns(
    tmp_path: Path, moves: list[list[ToolCall]], streaming: bool
) -> None:
    """The user edits the same project while the model thinks about its next command."""
    _project(tmp_path)
    provider = _Provider(
        *moves,
        [_bash("ls src")],
        meanwhile=lambda: (tmp_path / "src" / "b.c").write_text(BAD, encoding="utf-8"),
    )
    assert _turn(tmp_path, streaming, provider) == "completed"
    assert _checks(tmp_path) == len(moves) // 2


@BOTH
@pytest.mark.parametrize(
    "command",
    ["ls src", "cat src/a.c", "echo done > notes.txt", "mkdir -p out && echo '{}' > out/r.json"],
)
def test_a_turn_that_changed_no_code_runs_no_check(
    tmp_path: Path, command: str, streaming: bool
) -> None:
    _project(tmp_path)
    provider = _Provider([_bash(command)])
    assert _turn(tmp_path, streaming, provider) == "completed"
    assert (_checks(tmp_path), provider.calls) == (0, 2)


@BOTH
@pytest.mark.parametrize(
    "moves",
    [
        [[_bash(CHECK)], [_bash("ls src")], [_bash("echo ok > notes.txt")]],
        [[_bash(CHECK), _bash("ls src")]],
        [[_bash(f"cd . && {CHECK} && ls src")]],
        [[_bash(f"sed -i 's/int a/int c/' src/a.c && {CHECK}")]],
        [[_bash("sed -i 's/int a/int c/' src/a.c"), _bash(CHECK)]],
        [[_bash(CHECK, run_in_background=True)], [_WAIT]],
        [[_bash(f"{CHECK} && ls src", run_in_background=True)], [_WAIT]],
        [[_call("sed -i 's/int a/int c/' src/a.c")], [_call(CHECK)], [_LOOK]],
    ],
    ids=[
        "then looks",
        "in one reply",
        "in one command",
        "edits first",
        "sed first",
        "background",
        "background, then looks",
        "every call by one id",
    ],
)
def test_a_checked_change_is_not_checked_again(
    tmp_path: Path, moves: list[list[ToolCall]], streaming: bool
) -> None:
    _project(tmp_path)
    provider = _Provider([_write(FINE)], *moves)
    assert _turn(tmp_path, streaming, provider) == "completed"
    assert (_checks(tmp_path), provider.calls) == (1, len(moves) + 2)


@BOTH
@pytest.mark.parametrize(
    "moves",
    [[[_bash("ls src")]], [[_bash(CHECK, run_in_background=True)], [_WAIT]]],
    ids=["by the harness", "in the background"],
)
def test_a_check_that_changes_code_itself_is_not_run_in_circles(
    tmp_path: Path, moves: list[list[ToolCall]], streaming: bool
) -> None:
    """``ruff check --fix`` and the like."""
    _project(tmp_path, check="echo '// fixed' >> src/b.c\n" + CHECK_SH)
    provider = _Provider([_write(FINE)], *moves)
    assert _turn(tmp_path, streaming, provider) == "completed"
    assert _checks(tmp_path) == 1


@BOTH
def test_a_check_that_ends_while_its_status_is_read_is_not_run_again(
    tmp_path: Path, streaming: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its exit code comes right after the look for it. Then its process is gone."""

    def ends(task: BackgroundTask) -> bool:
        code = Path(task.exit_file)
        for _ in range(1000):
            if code.exists() and code.read_text(encoding="utf-8").strip():
                return False
            time.sleep(0.01)
        return True

    monkeypatch.setattr(background, "task_is_live", ends)
    _project(tmp_path)
    provider = _Provider([_write(FINE)], [_bash(CHECK, run_in_background=True)], [_WAIT])
    assert _turn(tmp_path, streaming, provider) == "completed"
    assert (_checks(tmp_path), provider.calls) == (1, 4)


@BOTH
def test_code_the_harness_changed_by_running_a_script_is_checked(
    tmp_path: Path, streaming: bool
) -> None:
    """The script gate runs a script nobody ran. What that changes is checked too."""
    _project(tmp_path)
    provider = _Provider(
        [_write("open('src/a.c', 'a').write('int bad;')\n", "edit.py")], [_bash(CHECK)]
    )
    assert _turn(tmp_path, streaming, provider) == "verification_failed"


# ── a run that says nothing about the check ──────────────────────────────────


@BOTH
@pytest.mark.parametrize(
    "command",
    [
        f"{CHECK} || true",
        f"{CHECK}\necho finished",
        f"{CHECK} ; echo finished",
        f"{CHECK} &",
        f"{CHECK} only_this_one",
        f"echo {CHECK}",
    ],
    ids=["or true", "next line", "semicolon", "ampersand", "narrower", "only printed"],
)
def test_a_run_that_hides_the_result_does_not_pass(
    tmp_path: Path, command: str, streaming: bool
) -> None:
    _project(tmp_path)
    provider = _Provider([_write(BAD)], [_bash(command)])
    assert _turn(tmp_path, streaming, provider) == "verification_failed"


@pytest.mark.parametrize(
    "ran",
    [
        "pytest -q",
        "  pytest -q\n",
        "pytest -q;",
        '"pytest" -q',
        "& pytest -q",  # how PowerShell is told to start a program
        "cd . && pytest -q",
        "sleep 5 && pytest -q",
        "cd app && ls; cd ..; pytest -q",
        "cd . || exit 1; pytest -q",
        "(cd app && ls) && pytest -q",
        "(make a || make b) && pytest -q",
        "x=$(ls || true); pytest -q",
        "# don't stop at the first\npytest -q  # all of them",
        "set -e\nexport A=1\npytest -q",
        "trap 'rm -f x' EXIT; pytest -q",
        "A=1 B='x y' pytest -q",
        "env A=1 pytest -q",
        "time pytest -q",
        "timeout 600 pytest -q",
        "uv run pytest -q",
        "uv run --extra dev --group=ci --frozen pytest -q",
        "poetry run pytest -q",
        "python -m pytest -q",
        "/usr/bin/python3.12 -m pytest -q",
        "pytest -q > log.txt 2>&1",
        "pytest -q &> log.txt && tail log.txt",
        "pytest -q 2>&1 && echo 'all; good'\n",
        "pytest -q && git diff | head -5",
        "pytest -q <<< 'x'",
        "(pytest -q)",
        "echo go | pytest -q",
        "pytest \\\n  -q",
        "pytest -q -vv -rA -x --tb=short",
        "pytest -q -s -l -q --quiet --verbose --no-header --color=no --maxfail=1 --durations=5",
        *(f"{front} pytest -q" for front in ("nohup", "nice", "command", "exec", "sudo")),
        *(f"{front} pytest -q" for front in ("npx", "bunx", "bundle exec", "py -m")),
        *(f"{front} run pytest -q" for front in ("pdm", "hatch", "pipenv", "rye")),
        "uv run --with rich --python=3.12 --all-extras --locked --no-sync --quiet pytest -q",
        "cat > src/a.py <<'E'\nimport sys\nsys.exit(main())\nE\npytest -q",
        "cat > src/a.c <<'E'\n// don't\nE\npytest -q",
        "cat > src/a.sh <<-E\n\tcd app\n\tE\npytest -q",
        "cat > a <<E 3<<'F G'\nexit\nE\ncd app\nF G\npytest -q",
        "cat > a <<E\ncd app\nE\ncd . 2> log.txt\npytest -q",
        "python -c 'import sys; sys.exit()'; pytest -q",
        "pytest -q &&\n\n  echo ok",
        "ls ||\n# or else\nls app; pytest -q",
        "cd app && cd .. && pytest -q",
        "cd app; ls; cd .. || exit 1; pytest -q",
        "cd app && ls & pytest -q",
        'cd "$PWD" && cd ${PWD}; pytest -q',
        "if [ -d app ]; then (cd app && ls); fi\npytest -q",
        *(
            f"{block}; cd app; cd ..; pytest -q"
            for block in (
                "for a in app; do ls; done",
                "if ls; then ls; fi",
                "case x in x) ls;; esac",
                "{ ls; }",
            )
        ),
        "ls & cd app\nls\ncd ..\npytest -q",
        "(cd app; cd ..; pytest -q)",
        "pytest -q >> log.txt",
        "pytest -q 2>| log.txt",
        'echo it\\\'s "a \\" b"; pytest -q',
        "echo $((1<<4)) $(( (2 << 1) * 3 ))\npytest -q",
    ],
)
def test_a_run_that_speaks_for_the_check(tmp_path: Path, ran: str) -> None:
    (tmp_path / "app").mkdir()
    assert _behind_the_check(ran, "pytest -q", tmp_path) is not None


@pytest.mark.parametrize(
    "ran",
    [
        "pytest -q || true",
        "pytest -q || echo failed",
        "pytest -q; echo $?",
        "pytest -q\necho $?",
        "pytest -q > log.txt 2>&1; tail log.txt",
        "pytest -q | tail -3",
        "pytest -q |& tail -3",
        "pytest -q && ls | tail; true",
        "pytest -q && ls || true",
        "(pytest -q && ls) | tail",
        "pytest -q &",
        "pytest -q & wait",
        "(pytest -q) || true",
        "true || pytest -q",
        "true || (ls; pytest -q)",
        "cd app || pytest -q",
        "exit; pytest -q",
        "cd app || exit 0\npytest -q",
        "exec ls; pytest -q",
        "trap 'rm -f x; exit;' EXIT; pytest -q",
        "cd app && pytest -q",
        "cd app; pytest -q",
        "(cd app && pytest -q)",
        "cd && pytest -q",
        "cd $APP && pytest -q",
        "pushd app; pytest -q",
        "Set-Location app; pytest -q",
        "uv run --directory app pytest -q",
        "if pytest -q; then echo ok; fi",
        "! pytest -q",
        "pytest -q tests/test_a.py",
        "pytest -q -k one",
        "pytest -q --collect-only",
        "pytest -q --help",
        "echo pytest -q",
        "echo 'pytest -q'",
        "echo ';' pytest -q",
        "echo $(date) pytest -q",
        "echo $(pytest -q)",
        "diff <(pytest -q) log.txt",
        "case x in *) pytest -q ;; esac",
        "pip install pytest -q",
        "uv pip install pytest -q",
        "which pytest -q",
        "cat > run.sh <<'EOF'\npytest -q\nEOF",
        "pytest -q <<'EOF'\nx\nEOF",
        "pytest 'unfinished",
        "cat > src/a.c <<'E'\nint a;\npytest -q",
        "cat > a <<E\nTHE\npytest -q",
        "cat > a <<E\n\tE\npytest -q",
        "true ||\npytest -q",
        "ls |\npytest -q || true",
        "cd nowhere; cd ..; pytest -q",
        "cd app; ls && cd ..; pytest -q",
        "cd app; cd .. | cat; pytest -q",
        "cd app; ls | cd .. && pytest -q",
        "cd app; cd .. & pytest -q",
        "cd app; (cd ..; ls) & pytest -q",
        "A=1 cd app; pytest -q",
        "! cd app; pytest -q",
        "cd app; ! cd ..; pytest -q",
        "{ cd app; }; pytest -q",
        "go() { cd app; }; go; pytest -q",
        "function go { cd app; }; go; pytest -q",
        "if [ -d app ]; then cd app; fi; pytest -q",
        "cd app; if false; then\ncd ..\nfi; pytest -q",
        "cd app; while false; do\ncd ..\ndone; pytest -q",
        "cd app; until true; do\ncd ..\ndone; pytest -q",
        "cd app; for a in $NONE; do\ncd ..\ndone; pytest -q",
        "cd app; select a in; do\ncd ..\ndone; pytest -q",
        "cd app; case x in\ny)\ncd ..\nesac; pytest -q",
        "cd app; false && {\ncd ..\n}; pytest -q",
        *(
            f"cd app; {front} if ls; then ls; fi\ncd ..\n{end}; pytest -q"
            for front, end in (
                ("if false; then", "fi"),
                ("if false; then ls; elif", "fi"),
                ("if true; then ls; else", "fi"),
                ("while false; do", "done"),
                ("if false; then !", "fi"),
                ("if false; then time", "fi"),
            )
        ),
        "command cd app; pytest -q",
        "true || ls |\npytest -q",
        "true || ls |&\npytest -q",
        "eval 'cd app'; pytest -q",
        *(f"{cd}; pytest -q" for cd in ("popd", "chdir app", "sl app", "Push-Location app")),
        "Pop-Location; pytest -q",
        *(
            f"cd {to} && cd .. && pytest -q"
            for to in ("-", "~", "'$X'", "a*", "a?", "[a]pp", "{app,b}", "`x`")
        ),
        "cd . app; pytest -q",
    ],
)
def test_a_run_that_does_not_speak_for_the_check(tmp_path: Path, ran: str) -> None:
    (tmp_path / "app").mkdir()
    assert _behind_the_check(ran, "pytest -q", tmp_path) is None


def test_another_programs_options_are_not_taken_for_harmless() -> None:
    """``tsc -v`` prints a version and checks nothing."""
    assert _behind_the_check("npx tsc", "tsc") is not None
    assert _behind_the_check("npx tsc -v", "tsc") is None


def test_a_check_in_the_workspace_by_its_full_path(tmp_path: Path) -> None:
    (tmp_path / "app").mkdir()
    ran = f'cd "{tmp_path.as_posix()}" && pytest -q'
    assert _behind_the_check(ran, "pytest -q", tmp_path) is not None
    assert _behind_the_check(ran, "pytest -q", tmp_path / "app") is None


def _link(link: Path, to: Path) -> None:
    try:
        link.symlink_to(to, target_is_directory=True)
    except OSError:
        pytest.skip("this user may make no links")


def test_a_check_in_the_workspace_by_a_link_to_it(tmp_path: Path) -> None:
    root, link = tmp_path / "app", tmp_path / "link"
    root.mkdir()
    _link(link, root)
    for here, there in ((root, link), (link, root)):
        ran = f'cd "{there.as_posix()}" && pytest -q'
        assert _behind_the_check(ran, "pytest -q", here) is not None


@pytest.mark.parametrize(
    ("known_as", "speaks"),
    [("link", False), ("real/app", True), ("real", True), ("", True), ("nowhere", True)],
)
def test_a_way_out_of_the_workspace_and_back_goes_by_the_name_the_shell_knows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, known_as: str, speaks: bool
) -> None:
    """Behind the link, ``../app`` is another folder."""
    root, link = tmp_path / "real" / "app", tmp_path / "link"
    (root / "src").mkdir(parents=True)
    _link(link, root)
    monkeypatch.chdir(root)
    monkeypatch.setenv("PWD", str(tmp_path / known_as) if known_as else "")
    for here in (root, link):
        out = _behind_the_check("cd ../app && pytest -q", "pytest -q", here)
        assert (out is not None) is speaks
        assert _behind_the_check("cd src/.. && pytest -q", "pytest -q", here) is not None
        assert _behind_the_check("cd .. && pytest -q", "pytest -q", here) is None


@BOTH
def test_a_check_beside_a_link_to_the_workspace_is_none_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, streaming: bool
) -> None:
    root, beside, link = tmp_path / "real" / "app", tmp_path / "app", tmp_path / "link"
    for folder in (root, beside):
        folder.mkdir(parents=True)
        _project(folder)
    _link(link, root)
    monkeypatch.setenv("PWD", str(link))
    provider = _Provider([_write(BAD)], [_bash(f"cd ../app && {CHECK}")])
    assert _turn(root, streaming, provider) == "verification_failed"
    assert os.name == "nt" or _checks(beside) == 1  # Git Bash does not take that name


@pytest.mark.parametrize("verify", ["a && b", "a; b", "a | tee log", "a || b", "echo 'x"])
def test_the_configured_command_itself_always_speaks_for_itself(verify: str) -> None:
    """Whatever the operator wrote, its own exit status is the verdict they asked for."""
    assert _behind_the_check(verify, verify) == []
    assert _behind_the_check(f"& {verify}", verify) == []


# ── a run that has not ended ─────────────────────────────────────────────────


GOOD_OR_BAD = pytest.mark.parametrize(
    ("content", "end"),
    [(FINE, "completed"), (BAD, "verification_failed")],
    ids=["good", "bad"],
)


@BOTH
@GOOD_OR_BAD
def test_a_check_that_outlasts_the_shell_tools_time_limit_is_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str, end: str, streaming: bool
) -> None:
    """The shell tool moves it to the background, still running. That is no pass."""
    monkeypatch.setattr(bash_tool, "_DEFAULT_TIMEOUT", 0.1)
    _project(tmp_path, seconds=0.4)
    provider, session = _Provider([_write(content)]), Session(cwd=str(tmp_path), model="test")
    assert _turn(tmp_path, streaming, provider, session=session) == end
    if end == "completed":
        # One check, one wait for it, and one more reply once its result is in.
        assert (_checks(tmp_path), provider.calls) == (1, 3)
        assert "exit code: 0" in provider.told[-1]
    assert BackgroundTasks(session).take_notifications() is None, "the model knows how it ended"


@BOTH
@GOOD_OR_BAD
def test_a_check_in_the_background_is_waited_for_and_not_started_twice(
    tmp_path: Path, content: str, end: str, streaming: bool
) -> None:
    _project(tmp_path, seconds=0.2)
    provider = _Provider([_write(content)], [_bash(CHECK, run_in_background=True)])
    assert _turn(tmp_path, streaming, provider) == end
    if end == "completed":
        assert _checks(tmp_path) == 1


@BOTH
@pytest.mark.parametrize(
    ("command", "until", "last"),
    [
        (CHECK, ".checks", _write(BAD)),
        (f"{CHECK} && echo 'int bad;' > src/new.c", "src/new.c", _bash("ls src")),
        (f"{CHECK} && echo 'int bad;' > src/new.c", "src/new.c", _WAIT),
    ],
    ids=["by the model", "by its own command", "by its own command, waited for"],
)
def test_a_background_check_does_not_speak_for_a_later_edit(
    tmp_path: Path, command: str, until: str, last: ToolCall, streaming: bool
) -> None:
    def it_got_that_far() -> None:
        deadline = time.monotonic() + 60
        while not (tmp_path / until).exists() and time.monotonic() < deadline:
            time.sleep(0.01)

    _project(tmp_path, seconds=0.2)
    provider = _Provider(
        [_write(FINE)],
        [_bash(command, run_in_background=True)],
        [last],
        meanwhile=it_got_that_far,
    )
    assert _turn(tmp_path, streaming, provider) == "verification_failed"


#: Like CHECK_SH. While it first runs, somebody sends these messages, each once the last is taken.
CHECK_WITH_MESSAGES = """\
bad=$(grep -rl bad src)
[ -e .checks ] || for i in {messages}; do
  echo "message $i" > .say.new
  mv .say.new .say
  while [ -e .say ]; do sleep 0.05; done
done
echo ran >> .checks
if [ -n "$bad" ]; then echo "1 failed: $bad"; exit 1; fi
echo "all passed"
"""


@BOTH
@GOOD_OR_BAD
@pytest.mark.parametrize("messages", [1, 5])
@pytest.mark.parametrize("plan", [False, True], ids=["no plan", "amid a step"])
def test_messages_that_arrive_during_the_check_do_not_fail_the_turn(
    tmp_path: Path, content: str, end: str, messages: int, plan: bool, streaming: bool
) -> None:
    """Each ends the wait for the check (ADR-0433). None may use up an attempt."""
    numbers = " ".join(str(i + 1) for i in range(messages))
    _project(tmp_path, check=CHECK_WITH_MESSAGES.replace("{messages}", numbers))
    provider = _Provider([_write(content)], [_bash(CHECK, run_in_background=True)])
    session = Session(cwd=str(tmp_path), model="test")
    if plan:
        step = Task(title="the work", status="in_progress")
        session.task_network.replace_from_author([step])
    ended = _turn(tmp_path, streaming, provider, session=session, consume_say_inbox=True)
    assert ended == end
    said = [m.text for m in session.messages if m.role != "assistant" or m.text]
    for i in range(messages):
        assert sum(f"message {i + 1}" in text for text in said) == 1
    if end == "completed":
        assert _checks(tmp_path) == 1
    if plan:  # told at once, though a step is open: the model has ended its reply
        cut = next(i for i, text in enumerate(said) if "the wait ended early" in text)
        assert "done" not in said[cut : next(i for i, t in enumerate(said) if "message 1" in t)]


@BOTH
def test_a_message_that_nobody_can_read_does_not_keep_the_turn_going(
    tmp_path: Path, streaming: bool
) -> None:
    """It ends every wait and never reaches the model. The attempts bound that, as before."""
    _project(tmp_path, seconds=30)
    say_path(tmp_path).mkdir()
    provider = _Provider([_write(FINE)], [_bash(CHECK, run_in_background=True)])
    ended = _turn(tmp_path, streaming, provider, consume_say_inbox=True)
    assert (ended, provider.calls) == ("verification_failed", 6)


def test_a_message_gives_back_only_the_attempt_whose_wait_it_ended() -> None:
    gate = VerificationGate(command=CHECK, attempt_cap=3)
    gate.consume_attempt()
    gate.note_message_taken()
    assert gate.attempts == 1  # the check itself had failed
    gate.consume_attempt()
    gate.cut_short = True
    gate.note_message_taken()
    gate.note_message_taken()
    assert gate.attempts == 1


def test_the_stream_shows_the_check_and_each_wait_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every attempt waits once, and the attempts are bounded as they were."""
    monkeypatch.setattr(bash_tool, "_DEFAULT_TIMEOUT", 0.1)
    monkeypatch.setattr("zakcode.agent.loop.CHECK_WAIT_MS", 50)
    _project(tmp_path, seconds=60)
    events: list[AgentEvent] = []
    provider, session = _Provider([_write(FINE)]), Session(cwd=str(tmp_path), model="test")
    assert _turn(tmp_path, True, provider, None, events, session) == "verification_failed"
    assert [(e.id, e.name) for e in events if isinstance(e, AgentToolCall)][1:] == [
        ("verify_run_0", "Bash"),
        ("verify_run_0_wait", "TaskOutput"),
        ("verify_run_1", "TaskOutput"),
        ("verify_run_2", "TaskOutput"),
    ]
    assert BackgroundTasks(session).take_notifications(), "its end is still to be told"


@BOTH
@pytest.mark.parametrize("left_out", ["unregistered", "not exposed", "denied"])
def test_an_agent_that_cannot_wait_checks_for_itself(
    tmp_path: Path, left_out: str, streaming: bool
) -> None:
    """A sub-agent with a short list of tools. Its own background check is never seen to end."""
    _project(tmp_path)
    registry, denied = default_registry(), set()
    if left_out == "unregistered":
        registry = registry.subset(["Write", "Bash"])
    elif left_out == "not exposed":
        registry.set_exposure_filter(deny=["TaskOutput"])
    else:
        denied = {"TaskOutput"}
    policy = PermissionPolicy(PermissionMode.AUTONOMOUS, extra_denied_tools=denied)
    provider = _Provider([_write(FINE)], [_bash(CHECK, run_in_background=True)])
    assert _turn(tmp_path, streaming, provider, registry, permission_policy=policy) == "completed"
    assert provider.told[-1].startswith("[harness] I ran the project checks to verify:\nall passed")


# ── the gate itself ──────────────────────────────────────────────────────────


def _observed(gate: VerificationGate, *calls: tuple[ToolCall, dict[str, Any], bool]) -> None:
    gate.observe(
        [c for c, _, _ in calls],
        [
            ToolResultBlock(tool_use_id=c.id, output="out", is_error=error, data=data)
            for c, data, error in calls
        ],
    )


def _ran(
    command: str, *, error: bool = False, **data: Any
) -> tuple[ToolCall, dict[str, Any], bool]:
    return ToolCall(id=command, name="bash", arguments={"command": command}), data, error


def _wrote(*, error: bool = False) -> tuple[ToolCall, dict[str, Any], bool]:
    return ToolCall(id="w", name="write_file", arguments={"path": "a.py"}), {}, error


def _waited(task_id: str, status: str, code: int | None) -> tuple[ToolCall, dict[str, Any], bool]:
    call = ToolCall(id="t", name="TaskOutput", arguments={"task_id": task_id})
    return call, {"task_id": task_id, "status": status, "exit_code": code}, bool(code)


def test_the_newest_run_decides() -> None:
    gate = VerificationGate(command="check")
    _observed(gate, _wrote(error=True))
    assert not gate.needs_verification(), "nothing was written"
    _observed(gate, _wrote(), _ran("check"))
    assert not gate.needs_verification()
    _observed(gate, _ran("check", background=True, task_id="t1"))
    assert not gate.needs_verification(), "the last run that ended has passed"
    _observed(gate, _waited("t1", "completed", 1))
    assert gate.needs_verification()
    _observed(gate, _ran("check"))
    assert not gate.needs_verification()
    _observed(gate, _ran("check", error=True, exit_code=1))
    assert gate.needs_verification()


def test_the_model_is_shown_the_failure_of_this_code_only() -> None:
    gate = VerificationGate(command="check")
    _observed(gate, _wrote(), _ran("check", error=True, exit_code=1))
    assert "The last run failed with:\nout" in gate.nudge()
    _observed(gate, _ran("check"), _wrote())
    assert "The last run failed" not in gate.nudge()


def test_a_pass_gives_the_next_change_its_own_attempts() -> None:
    """The cap bounds failures in a row, not the edits of a long turn."""
    gate = VerificationGate(command="check", attempt_cap=1)
    for _ in range(3):
        _observed(gate, _wrote())
        assert gate.needs_verification() and gate.can_attempt()
        gate.consume_attempt()
        assert not gate.can_attempt()
        _observed(gate, _ran("check"))
        assert not gate.needs_verification()


@pytest.mark.parametrize(
    ("status", "code", "passed", "running"),
    [
        ("completed", 0, True, None),
        ("completed", 1, False, None),
        ("killed", None, False, None),
        ("lost", None, False, None),
        ("running", None, False, "t1"),
    ],
)
def test_a_background_check_counts_once_it_has_ended_well(
    status: str, code: int | None, passed: bool, running: str | None
) -> None:
    gate = VerificationGate(command="check")
    _observed(gate, _wrote(), _ran("check", background=True, task_id="t1"))
    assert gate.running == "t1" and gate.needs_verification()
    _observed(gate, _waited("other", "completed", 0))
    assert gate.running == "t1", "another task's end says nothing"
    _observed(gate, _waited("t1", status, code))
    assert (gate.passed, gate.running) == (passed, running)


def test_a_tree_too_large_to_read_leaves_the_gate_to_the_edit_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("zakcode.agent.verify._CENSUS_ENTRY_CAP", 2)
    gate, shell = VerificationGate(command="check", root=tmp_path), _ran("make")

    def it_writes(*names: str) -> bool:
        before = gate.read_code()
        for name in names:
            (tmp_path / name).write_text("x", encoding="utf-8")
        gate.note_changes(shell[0], before)
        _observed(gate, shell)
        return gate.needs_verification()

    assert code_snapshot(None) is None and not it_writes()
    assert it_writes("a.py", "b.py", "c.py"), "it has grown too large meanwhile"
    _observed(gate, _ran("check"))
    assert code_snapshot(tmp_path) is None and not it_writes("d.py")
    _observed(gate, _wrote())
    assert gate.needs_verification()


@pytest.mark.parametrize(
    ("command", "move"), [(None, _bash("ls")), (None, _write(FINE)), (CHECK, _LOOK)]
)
def test_the_code_is_read_only_where_it_can_matter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str | None, move: ToolCall
) -> None:
    monkeypatch.setattr("zakcode.agent.verify.code_snapshot", lambda _: pytest.fail("read it"))
    _project(tmp_path)
    loop = AgentLoop(
        _Provider([move]),
        default_registry(),
        Session(cwd=str(tmp_path), model="test"),
        workspace_root=tmp_path,
        settings=Settings(verify_command=command),
    )
    assert asyncio.run(loop.arun_turn("do the work")).stop_reason == "completed"


def test_what_counts_as_code(tmp_path: Path) -> None:
    ends = """bash bat c cc cfg cjs cpp cs css cxx dart ex exs fs go gradle h hpp hs ini java jl js
        jsx kt kts lua m mjs mm php pl proto ps1 py pyi pyx r rb rs scala scss sh sql svelte swift
        toml ts tsx vb vue zig"""
    code = ["web/b.TSX", "Makefile", "package.json", "Dockerfile", "CMakeLists.txt"]
    code += [f"a.{end}" for end in ends.split()]
    other = ["notes.md", "log.txt", "out.json", ".venv/a.py", "node_modules/b.js", "build/c.py"]
    for name in code + other:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("x", encoding="utf-8")
    before = code_snapshot(tmp_path)
    assert before is not None and before == code_snapshot(tmp_path)
    assert {Path(path) for path, _, _ in before} == {tmp_path / name for name in code}
    (tmp_path / "a.py").write_text("xy", encoding="utf-8")
    assert before != code_snapshot(tmp_path)


class _EditsAgain(_Provider):
    """Edits the code anew each time the turn goes on after a reply that said done."""

    async def acomplete(self, messages: list[Message], **_: Any) -> LLMResult:
        self.calls += 1
        if "one more" in messages[-1].text or self.calls == 1:
            return LLMResult(tool_calls=[_write(f"int a = {self.calls};\n")])
        return LLMResult(text="done")


@BOTH
def test_a_long_turn_is_not_failed_for_its_many_checked_edits(
    tmp_path: Path, streaming: bool
) -> None:
    """A turn-end hook sends the turn back four times. Each edit passes its check."""
    _project(tmp_path)
    asked = 0

    async def again(_: TurnEndPayload) -> TurnEndResult | None:
        nonlocal asked
        asked += 1
        return TurnEndResult(vetoed=True, continuation_prompt="one more") if asked < 5 else None

    hooks = HookManager()
    hooks.register_turn_end(again)
    more = {"hook_manager": hooks, "turn_end_vetoable": True}
    assert _turn(tmp_path, streaming, _EditsAgain(), **more) == "completed"
    assert (asked, _checks(tmp_path)) == (5, 5)
