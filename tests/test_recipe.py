"""Tests for the Recipe Cursor (Slice 2): a verify-before-finish gate.

Pure-state tests for :class:`RecipeCursor`, plus loop-integration tests proving that the
always-on gate will not let a create-and-run turn end until the written runnable file has
been run successfully — and that it ends gracefully as ``recipe_stalled`` when it cannot.
The gate self-arms from the observed write and the harness runs the file itself whenever
that run would not prompt; there is no feature flag (one way of doing things). When the
harness run WOULD prompt, the gate falls back to nudging the model instead.

Its parts, roughly in order: the pure cursor; a green test-suite run that satisfies the gate;
the gate in the loop; the completion review; comparing the output with the request; the run the
harness makes itself (which shell, the streaming path, the permission policy); usage refusals;
how Python files are run; a turn-end hook after the gate gave up; and a run the model already
made, which the harness does not repeat.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from zakcode.agent.budget import IterationBudget
from zakcode.agent.loop import AgentLoop
from zakcode.agent.recipe import RecipeCursor, extract_acceptance, resolve_run_command
from zakcode.events import AgentDone, AgentStatus, AgentToolCall, AgentToolResult
from zakcode.hooks import TurnEndPayload, TurnEndResult
from zakcode.messages import Message, ToolResultBlock
from zakcode.permissions import PermissionMode, PermissionPolicy
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.session.store import Session
from zakcode.tools import default_registry


def _c(call_id: str, name: str, **args: object) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=dict(args))


def _r(
    tool_use_id: str, *, path: str | None = None, is_error: bool = False, output: str = "ok"
) -> ToolResultBlock:
    data = {"path": path} if path else None
    return ToolResultBlock(tool_use_id=tool_use_id, output=output, is_error=is_error, data=data)


# ── pure cursor logic ─────────────────────────────────────────────────────────


def test_cursor_disabled_never_gates() -> None:
    c = RecipeCursor(enabled=False)
    c.observe([_c("w", "write_file", path="a.py")], [_r("w", path="a.py")])
    assert c.needs_verification() is False


def test_cursor_gates_after_python_write() -> None:
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="a.py")], [_r("w", path="a.py")])
    assert c.needs_verification() is True


def test_cursor_ignores_non_python_write() -> None:
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="notes.txt")], [_r("w", path="notes.txt")])
    assert c.needs_verification() is False


def test_cursor_gates_after_js_and_shell_write() -> None:
    # Generalized beyond Python: a .js / .sh write arms the gate the same way (Bet 1).
    for fname in ("app.js", "build.sh", "task.rb", "deploy.ps1"):
        c = RecipeCursor(enabled=True)
        c.observe([_c("w", "write_file", path=fname)], [_r("w", path=fname)])
        assert c.needs_verification() is True, fname


def test_cursor_verified_by_run_referencing_file() -> None:
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="fizz.py")], [_r("w", path="fizz.py")])
    c.observe([_c("r", "bash", command="py fizz.py")], [_r("r")])
    assert c.needs_verification() is False


def test_cursor_verified_by_node_run() -> None:
    # A .js file is satisfied by `node app.js`, mirroring the Python path.
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="app.js")], [_r("w", path="app.js")])
    c.observe([_c("r", "bash", command="node app.js")], [_r("r")])
    assert c.needs_verification() is False


def test_cursor_verified_by_typescript_runners() -> None:
    # A .ts file run via tsx / ts-node (the runners resolve_run_command may emit when deno/bun
    # are absent) must be credited as executed — else a clean run falsely stalls.
    for cmd in ("tsx app.ts", "ts-node app.ts", "deno run app.ts", "bun app.ts"):
        c = RecipeCursor(enabled=True)
        c.observe([_c("w", "write_file", path="app.ts")], [_r("w", path="app.ts")])
        c.observe([_c("r", "bash", command=cmd)], [_r("r")])
        assert c.needs_verification() is False, cmd


def test_interpreter_set_covers_every_resolvable_runner() -> None:
    # Invariant guard: every head-position executable resolve_run_command can emit must be
    # recognized by _executed_targets (i.e. live in _INTERPRETERS). 'deno' is the documented
    # exception — it runs via the `deno run` subcommand, so 'deno' is the head and the file is
    # a body token. Catches a future extension whose runner is added to only one of the sets.
    from zakcode.agent import recipe as _recipe

    for ext, runners in _recipe._INTERPRETER_BY_EXT.items():
        for exe in runners:
            if exe == "deno":
                continue
            assert exe in _recipe._INTERPRETERS, f"{exe} (for {ext}) missing from _INTERPRETERS"


def test_cursor_verified_by_windows_exe_interpreter() -> None:
    # `C:\...\python.exe x.py` — the sys.executable form weak models emit on Windows — must
    # count as a real run exactly like bare `python x.py` (the .exe suffix is normalized off).
    for head in (r"C:\Py\python.exe", "python.exe", "node.cmd", "py.exe"):
        target = "a.js" if "node" in head else "a.py"
        c = RecipeCursor(enabled=True)
        c.observe([_c("w", "write_file", path=target)], [_r("w", path=target)])
        c.observe([_c("r", "bash", command=f'{head} "{target}"')], [_r("r")])
        assert c.needs_verification() is False, head


def test_cursor_run_not_referencing_file_does_not_verify() -> None:
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="fizz.py")], [_r("w", path="fizz.py")])
    c.observe([_c("r", "bash", command="echo hello")], [_r("r")])
    assert c.needs_verification() is True


def test_cursor_failed_run_does_not_verify() -> None:
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="fizz.py")], [_r("w", path="fizz.py")])
    c.observe([_c("r", "bash", command="py fizz.py")], [_r("r", is_error=True)])
    assert c.needs_verification() is True


def test_cursor_nudge_cap() -> None:
    c = RecipeCursor(enabled=True, attempt_cap=2)
    assert c.can_nudge()
    c.nudge()
    assert c.can_nudge()
    c.nudge()
    assert c.can_nudge() is False


def test_cursor_nudge_cap_scales_with_files_written() -> None:
    # SOAK-9 (ADR-0135): the cap must scale with the number of runnable files written. A
    # library+callers ripple refactor writes 4 runnable files; the harness verifies by walking
    # pending_target in reverse write order, so a fixed cap of 3 spends its whole budget on the
    # last three (report/invoice/cart) and never reaches the first-written module (discount.py),
    # stalling a COMPLETE, correct turn as recipe_stalled. Four files => at least four attempts.
    c = RecipeCursor(enabled=True, attempt_cap=3)
    for f in ("discount.py", "cart.py", "invoice.py", "report.py"):
        c.observe([_c(f, "write_file", path=f)], [_r(f, path=f)])
    c.nudge()
    c.nudge()
    c.nudge()
    assert c.can_nudge() is True  # fixed cap 3 would refuse the 4th; the scaled cap allows it
    c.nudge()
    assert c.can_nudge() is False  # but it does not grow without bound — 4 files, 4 attempts


def test_cursor_nudge_cap_floored_at_default() -> None:
    # The floor is preserved: writing <= attempt_cap runnable files keeps the original budget,
    # so the common 1-3 file case is unchanged (max(3, 2) == 3).
    c = RecipeCursor(enabled=True, attempt_cap=3)
    for f in ("a.py", "b.py"):
        c.observe([_c(f, "write_file", path=f)], [_r(f, path=f)])
    c.nudge()
    c.nudge()
    c.nudge()
    assert c.can_nudge() is False


def test_cursor_stand_down_releases_the_spent_targets() -> None:
    # ADR-0244: a turn-end hook took on a turn the gate gave up on. The files the gate spent its
    # attempts on stop holding the turn's end, a runnable written later arms the gate again with
    # a fresh budget, and written_paths still reports every runnable the turn wrote.
    c = RecipeCursor(enabled=True, attempt_cap=1)
    for call_id in ("w1", "w2"):  # one file written twice is released once
        c.observe([_c(call_id, "write_file", path="fetch.sh")], [_r(call_id, path="fetch.sh")])
    c.nudge()
    assert c.needs_verification() is True and c.can_nudge() is False
    assert c.stand_down() == ["fetch.sh"]
    assert c.needs_verification() is False
    c.observe([_c("w3", "write_file", path="parse.py")], [_r("w3", path="parse.py")])
    assert c.needs_verification() is True and c.can_nudge() is True  # a fresh budget
    assert c.stand_down() == ["parse.py"]  # a second stand-down releases only what is new
    # A file written after both is the only one holding the end: running it verifies the turn.
    c.observe([_c("w4", "write_file", path="emit.py")], [_r("w4", path="emit.py")])
    c.observe([_c("r", "bash", command="py emit.py")], [_r("r")])
    assert c.needs_verification() is False
    assert c.written_paths == ["fetch.sh", "parse.py", "emit.py"]


def test_cursor_non_executing_commands_do_not_verify() -> None:
    # A command that merely NAMES the file (never runs it) must not satisfy the gate.
    for cmd in ("echo prog.py", "cat prog.py", "ls -l prog.py", "rm prog.py", "git add prog.py"):
        c = RecipeCursor(enabled=True)
        c.observe([_c("w", "write_file", path="prog.py")], [_r("w", path="prog.py")])
        c.observe([_c("r", "bash", command=cmd)], [_r("r")])
        assert c.needs_verification() is True, cmd


def test_cursor_substring_filename_does_not_false_verify() -> None:
    # Running a DIFFERENT, longer file must not satisfy a shorter target's basename.
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="a.py")], [_r("w", path="a.py")])
    c.observe([_c("r", "bash", command="py aa.py")], [_r("r")])
    assert c.needs_verification() is True


def test_cursor_interpreter_with_flags_and_quoted_path_verifies() -> None:
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="src/app.py")], [_r("w", path="src/app.py")])
    c.observe([_c("r", "bash", command='python -u "src/app.py"')], [_r("r")])
    assert c.needs_verification() is False


def test_cursor_run_in_later_segment_verifies() -> None:
    # `cd build && py app.py` — the interpreter is in the second segment.
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="app.py")], [_r("w", path="app.py")])
    c.observe([_c("r", "bash", command="cd build && py app.py")], [_r("r")])
    assert c.needs_verification() is False


def test_cursor_named_in_one_segment_run_in_another_is_not_confused() -> None:
    # `python a.py && echo b.py` runs a.py but only NAMES b.py; b.py must stay unverified.
    c = RecipeCursor(enabled=True)
    c.observe([_c("w1", "write_file", path="a.py")], [_r("w1", path="a.py")])
    c.observe([_c("w2", "write_file", path="b.py")], [_r("w2", path="b.py")])
    c.observe([_c("r", "bash", command="python a.py && echo b.py")], [_r("r")])
    assert c.needs_verification() is True  # b.py was only echoed
    assert c.pending_target() == "b.py"


def test_cursor_multi_file_requires_running_each() -> None:
    c = RecipeCursor(enabled=True)
    c.observe([_c("w1", "write_file", path="a.py")], [_r("w1", path="a.py")])
    c.observe([_c("w2", "write_file", path="b.py")], [_r("w2", path="b.py")])
    c.observe([_c("r1", "bash", command="py a.py")], [_r("r1")])
    assert c.needs_verification() is True  # b.py not run yet
    assert c.pending_target() == "b.py"
    c.observe([_c("r2", "bash", command="py b.py")], [_r("r2")])
    assert c.needs_verification() is False


def test_cursor_rewrite_unverifies_a_file() -> None:
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="a.py")], [_r("w", path="a.py")])
    c.observe([_c("r", "bash", command="py a.py")], [_r("r")])
    assert c.needs_verification() is False
    # Editing the file again means it must be re-verified.
    c.observe([_c("w2", "edit_file", path="a.py")], [_r("w2", path="a.py")])
    assert c.needs_verification() is True


# ── green test-runner run satisfies the gate (item 3: recipe_stalled over-fire) ──


def test_cursor_verified_by_pytest_module_run() -> None:
    # The canonical over-fire case: a module + its pytest file are written, and the model
    # verifies with `python -m pytest test_x.py`. pytest IMPORTS the module (never names it as
    # a run token), so the per-target check alone would falsely stall — the green suite satisfies
    # the gate. (This is the bench 01-wordfreq / 03-lru shape.)
    c = RecipeCursor(enabled=True)
    c.observe([_c("w1", "write_file", path="wordfreq.py")], [_r("w1", path="wordfreq.py")])
    c.observe(
        [_c("w2", "write_file", path="test_wordfreq.py")], [_r("w2", path="test_wordfreq.py")]
    )
    assert c.needs_verification() is True
    c.observe([_c("r", "bash", command="python -m pytest test_wordfreq.py")], [_r("r")])
    assert c.needs_verification() is False


def test_cursor_verified_by_bare_pytest() -> None:
    # Bare `pytest -q` (no file arg) discovers and runs the suite; a green run satisfies the gate.
    c = RecipeCursor(enabled=True)
    c.observe([_c("w1", "write_file", path="lru.py")], [_r("w1", path="lru.py")])
    c.observe([_c("w2", "write_file", path="test_lru.py")], [_r("w2", path="test_lru.py")])
    c.observe([_c("r", "bash", command="pytest -q")], [_r("r")])
    assert c.needs_verification() is False


def test_cursor_multifile_library_verified_by_pytest() -> None:
    # 04-todo-cli shape: two library modules imported by the test file. Neither store.py nor
    # cli.py is ever executed directly, yet a green `pytest test_todo.py` verifies them both —
    # the per-target gate could never be satisfied for an imported-only library otherwise.
    c = RecipeCursor(enabled=True)
    for f in ("store.py", "cli.py", "test_todo.py"):
        c.observe([_c(f, "write_file", path=f)], [_r(f, path=f)])
    assert c.needs_verification() is True
    c.observe([_c("r", "bash", command="python -m pytest test_todo.py")], [_r("r")])
    assert c.needs_verification() is False


def test_cursor_failed_pytest_does_not_verify() -> None:
    # A failing suite (non-zero exit -> is_error) verifies nothing; the gate still holds.
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="a.py")], [_r("w", path="a.py")])
    c.observe([_c("w2", "write_file", path="test_a.py")], [_r("w2", path="test_a.py")])
    c.observe([_c("r", "bash", command="pytest")], [_r("r", is_error=True)])
    assert c.needs_verification() is True


def test_cursor_pytest_does_not_bypass_acceptance() -> None:
    # With a stated expected-output literal, a green suite is NOT enough (it does not demonstrate
    # the program prints the literal) — a direct run that prints it is still required.
    c = RecipeCursor(enabled=True, acceptance="pong")
    c.observe([_c("w", "write_file", path="p.py")], [_r("w", path="p.py")])
    c.observe([_c("r", "bash", command="pytest")], [_r("r", output="1 passed")])
    assert c.needs_verification() is True
    c.observe([_c("r2", "bash", command="py p.py")], [_r("r2", output="pong\n[exit code: 0]")])
    assert c.needs_verification() is False


def test_cursor_rewrite_after_pytest_re_requires_verification() -> None:
    # A green suite satisfies the gate; editing a module afterward invalidates it (the new code
    # was not exercised) — the turn must run its tests again before finishing.
    c = RecipeCursor(enabled=True)
    c.observe([_c("w1", "write_file", path="a.py")], [_r("w1", path="a.py")])
    c.observe([_c("w2", "write_file", path="test_a.py")], [_r("w2", path="test_a.py")])
    c.observe([_c("r", "bash", command="pytest")], [_r("r")])
    assert c.needs_verification() is False
    c.observe([_c("w3", "edit_file", path="a.py")], [_r("w3", path="a.py")])
    assert c.needs_verification() is True


def test_runs_test_suite_recognizes_runners() -> None:
    from zakcode.agent import recipe as _recipe

    runs = [
        "pytest",
        "pytest -q test_x.py",
        "py.test",
        "python -m pytest",
        "py -m unittest",
        "python -m unittest discover",
        "cd sub && pytest",
        "jest",
        "vitest run",
        "npm test",
        "pnpm test",
        "yarn test",
        "deno test",
        "bun test",
        "go test ./...",
        "cargo test",
        "node --test",
        "rspec",
    ]
    for cmd in runs:
        assert _recipe._runs_test_suite(cmd) is True, cmd
    not_runs = [
        "py app.py",
        "node app.js",
        "echo test",
        "cat test_x.py",
        "python build.py",
        "git add test_x.py",
        "python -m http.server",
        "go build ./...",
    ]
    for cmd in not_runs:
        assert _recipe._runs_test_suite(cmd) is False, cmd


def test_runs_test_suite_recognizes_env_manager_wrappers() -> None:
    # ADR-0136: a green suite run through the project's env manager must be credited as a suite.
    # zakcode's own CI runs `uv run pytest`; without unwrapping, the gate false-stalls a correct
    # turn on any dependency-bearing project (the per-file fallback runs a bare interpreter that
    # lacks the project's deps). Every _RUNNERS member uses the `<tool> run <cmd>` shape.
    from zakcode.agent import recipe as _recipe

    wrapped_suites = [
        "uv run pytest",
        "uv run pytest tests/test_recipe.py",
        "uv run python -m pytest",
        "poetry run pytest",
        "pdm run pytest -q",
        "hatch run pytest",
        "rye run pytest",
        "pipenv run pytest",
        "cd sub && uv run pytest",
    ]
    for cmd in wrapped_suites:
        assert _recipe._runs_test_suite(cmd) is True, cmd
    # Not over-broad: a wrapped NON-test command, or a runner without `run`, is still not a suite.
    not_suites = [
        "uv run app.py",
        "uv run python app.py",
        "uv pip install pytest",
        "uv sync",
        "poetry install",
    ]
    for cmd in not_suites:
        assert _recipe._runs_test_suite(cmd) is False, cmd


def test_runs_test_suite_sees_past_the_wrappers_own_flags() -> None:
    # ADR-0136 amendment (2026-09-11): the original unwrap required the command at the token
    # right after `run`, so ANY flag hid it -- including `--no-sync`, which is the form this
    # project's own CI and every hand-run in its docs actually use. Measured False before this.
    from zakcode.agent import recipe as _recipe

    flagged_suites = [
        "uv run --no-sync pytest",
        "uv run --no-sync pytest -q",
        "uv run --frozen pytest",
        "uv run --extra=server pytest",  # joined form: the flag is one token
        "uv run --no-sync python -m pytest",
        "poetry run --no-plugins pytest",
        "cd sub && uv run --no-sync pytest",
    ]
    for cmd in flagged_suites:
        assert _recipe._runs_test_suite(cmd) is True, cmd
    # Still not over-broad. The separated `--opt value` form leaves its VALUE at the head and is
    # deliberately NOT recognized: promoting past a non-option token would let any wrapped
    # command's arguments claim to be a suite. Documented limitation, not an oversight.
    still_not_suites = [
        "uv run --no-sync ruff check .",
        "uv run --no-sync poe check",  # a task runner wrapping the suite is a different case
        "uv run --extra server pytest",  # separated value: head is `server`
        "uv run --no-sync",
        "uv run --no-sync app.py",
    ]
    for cmd in still_not_suites:
        assert _recipe._runs_test_suite(cmd) is False, cmd


def test_a_piped_suite_run_does_not_hand_the_gate_the_pipes_exit_code() -> None:
    """ADR-0139: `pytest | tail` reports TAIL's status, so a RED suite arrives as a success.

    Measured across six probe runs on a live 35B model: nearly every pytest invocation it wrote
    was piped (`uv run pytest 2>&1 | tail -10`). Before this fix, a suite with failures set
    _suite_verified and satisfied the verify-before-finish gate -- the gate was being cleared by
    the very evidence that should have blocked it.
    """
    from zakcode.agent import recipe as _recipe

    # The exit status belongs to the runner only when no pipe throws it away.
    assert _recipe._suite_exit_belongs_to_the_runner("uv run pytest") is True
    assert _recipe._suite_exit_belongs_to_the_runner("cd sub && uv run pytest -q") is True
    assert _recipe._suite_exit_belongs_to_the_runner("uv run pytest 2>&1 | tail -10") is False
    assert _recipe._suite_exit_belongs_to_the_runner("uv run pytest | head -5") is False
    # `||` is not a pipe, but no test has run where `make setup` succeeds (ADR-0460).
    assert _recipe._suite_exit_belongs_to_the_runner("make setup || uv run pytest") is False
    # A pipeline ENDING in the runner keeps its own status.
    assert _recipe._suite_exit_belongs_to_the_runner("echo hi | uv run pytest") is True

    # When the status is not the runner's, the verdict is read from the TEXT.
    assert _recipe._piped_suite_output_is_green("3651 passed, 9 skipped in 48s") is True
    assert _recipe._piped_suite_output_is_green("1 failed, 3647 passed in 47s") is False
    assert _recipe._piped_suite_output_is_green("6 errors in 1.11s") is False
    assert _recipe._piped_suite_output_is_green("Interrupted: 6 errors during collection") is False
    failed_line = "FAILED tests/test_x.py::test_y - assert 1 == 2"
    assert _recipe._piped_suite_output_is_green(failed_line) is False
    assert _recipe._piped_suite_output_is_green("no tests ran in 0.01s") is False
    # A summary cut off by `| head` carries no verdict at all, so it credits nothing.
    assert _recipe._piped_suite_output_is_green("collecting ... 42 items") is False
    # A runner that prints a ZERO failure count on a clean run is not red (the counted forms
    # require a non-zero count, or `TOTAL: N passed, 0 failed, 0 errors` would read as failure).
    assert _recipe._piped_suite_output_is_green("TOTAL: 900 passed, 0 failed, 0 errors") is True


def test_the_cursor_refuses_a_red_piped_suite_and_still_credits_a_green_one() -> None:
    """The end-to-end path: the same RED output credits nothing piped, and the gate stays armed."""
    from zakcode.messages import ToolResultBlock
    from zakcode.providers.base import ToolCall

    def run(command: str, output: str, is_error: bool) -> RecipeCursor:
        cursor = RecipeCursor(enabled=True)
        cursor.observe(
            [ToolCall(id="w", name="write_file", arguments={"path": "m.py"})],
            [
                ToolResultBlock(
                    tool_use_id="w", output="written", is_error=False, data={"path": "/x/m.py"}
                )
            ],
        )
        cursor.observe(
            [ToolCall(id="r", name="bash", arguments={"command": command})],
            [ToolResultBlock(tool_use_id="r", output=output, is_error=is_error)],
        )
        return cursor

    red = "=== 1 failed, 3647 passed in 47s ==="
    green = "3651 passed, 9 skipped in 48s"
    # The defect: shell exit is tail's (0), so is_error is False even though the suite is RED.
    piped_red = run("uv run pytest 2>&1 | tail -10", red, False)
    assert piped_red.verified is False
    assert piped_red.needs_verification() is True
    # Unpiped, the runner's own nonzero status already told the truth.
    assert run("uv run pytest", red, True).verified is False
    # A green suite must keep its credit whether piped or not -- ADR-0136 exists because a
    # false stall on a correct turn is expensive.
    assert run("uv run pytest 2>&1 | tail -1", green, False).verified is True
    assert run("uv run pytest", green, False).verified is True


def test_a_shell_write_is_a_write_so_the_gate_still_arms() -> None:
    """ADR-0140: keyed on the write TOOLS alone, the gate never armed for a shell write.

    A model that writes a runnable file with `cat > solver.py << 'PYEOF'` or edits one with
    `sed -i` escaped the verify-before-finish obligation ENTIRELY -- not by defeating the check
    but by never engaging it, which is strictly worse than a check that reads the wrong thing.
    Measured on a live 35B model that does exactly this: shell was 63% of its tool use and it
    appended a whole test file by heredoc.
    """
    from zakcode.agent import recipe as _recipe

    def runnable_writes(command: str) -> list[str]:
        return [t for t in _recipe._shell_write_targets(command) if _recipe._is_runnable_target(t)]

    # Every heredoc form carries a redirect, which is why the redirect is the load-bearing case.
    assert runnable_writes("cat > /w/solver.py << 'PYEOF'") == ["/w/solver.py"]
    assert runnable_writes("cat >> /w/tests/test_x.py << TESTEOF") == ["/w/tests/test_x.py"]
    assert runnable_writes("echo hi >/w/gen.py") == ["/w/gen.py"]  # no space after `>`
    assert runnable_writes("sed -i '199s/a/b/' /w/tests/test_x.py") == ["/w/tests/test_x.py"]
    assert runnable_writes("cp /tmp/a.py /w/b.py") == ["/w/b.py"]
    assert runnable_writes("mv /tmp/a.py /w/b.py") == ["/w/b.py"]
    assert runnable_writes("touch /w/new.py") == ["/w/new.py"]
    assert runnable_writes("tee /w/out.py") == ["/w/out.py"]

    # A READ is not a write: `sed -n` prints, it does not edit in place.
    assert runnable_writes("sed -n 1,5p /w/tests/test_x.py") == []
    assert runnable_writes("cat /w/solver.py") == []
    # A write whose target is not runnable arms nothing -- this is what keeps the fix from
    # firing on every log redirect a suite run makes.
    assert runnable_writes("uv run pytest > /w/out.log") == []
    assert runnable_writes("echo note >> /w/notes.md") == []
    # Not detected, and deliberately so: a write hidden inside an interpreter string. The gate
    # then behaves exactly as it did before, which is the safe direction.
    assert runnable_writes("python -c \"open('/w/x.py','w').write('1')\"") == []


def test_the_cursor_arms_on_a_shell_write_and_a_suite_run_still_clears_it() -> None:
    from zakcode.messages import ToolResultBlock
    from zakcode.providers.base import ToolCall

    def run(*commands: str) -> RecipeCursor:
        cursor = RecipeCursor(enabled=True)
        for i, command in enumerate(commands):
            cursor.observe(
                [ToolCall(id=str(i), name="bash", arguments={"command": command})],
                [ToolResultBlock(tool_use_id=str(i), output="3651 passed in 48s", is_error=False)],
            )
        return cursor

    # The hole: a heredoc write left the gate disarmed, so the turn could end unverified.
    armed = run("cat > /w/solver.py << 'PYEOF'")
    assert armed.wrote_runnable is True
    assert armed.needs_verification() is True
    assert armed.written_paths == ["/w/solver.py"]

    # Writes are handled BEFORE the run credit, so write-then-run in one turn arms and clears.
    assert run("cat > /w/solver.py << 'PYEOF'", "uv run pytest").needs_verification() is False
    assert run("sed -i '1s/a/b/' /w/t_x.py", "uv run pytest").needs_verification() is False

    # Read-only shell work must not arm the gate -- that would stall every turn that greps.
    quiet = run("cat /w/solver.py", "ls /w", "uv run pytest > /w/out.log")
    assert quiet.wrote_runnable is False
    assert quiet.needs_verification() is False


def test_a_shell_write_through_a_variable_path_arms_nothing() -> None:
    """ADR-0246: the harness re-runs a pending target in a FRESH shell. So a path the model's
    shell reached through a variable is one the harness cannot reach.

    Measured on a zc Qwen Body, 2026-09-24: `S=<scratch>` then `cat > "$S/fake-aws-exec-fail.sh"`
    armed the gate with the raw token. At turn end the harness ran it with `S` unset, and the
    model got "[harness] I ran the file to verify it: bash: /fake-aws-exec-fail.sh: No such file
    or directory" -- a failure it never caused, in the harness's trusted voice. The model spent
    12 minutes proving that, and the turn then ended recipe_stalled.
    """
    from zakcode.messages import ToolResultBlock
    from zakcode.providers.base import ToolCall

    def run(command: str) -> RecipeCursor:
        cursor = RecipeCursor(enabled=True)
        cursor.observe(
            [ToolCall(id="0", name="bash", arguments={"command": command})],
            [ToolResultBlock(tool_use_id="0", output="", is_error=False)],
        )
        return cursor

    measured = "S=/w/scratch\ncat > \"$S/fake-aws-exec-fail.sh\" <<'EOF'\nexit 254\nEOF"
    for command in (
        measured,
        "cat > ${OUT}/gen.py << 'PYEOF'",  # the braced form
        'cp /tmp/a.py "$(pwd)/b.py"',  # a command substitution
        "echo x > `pwd`/c.sh",  # and its backtick spelling
    ):
        cursor = run(command)
        assert cursor.wrote_runnable is False, command
        assert cursor.needs_verification() is False, command
        assert cursor.pending_target() is None, command

    # The same write through a literal path still arms: only the unreachable form is dropped.
    literal = run("cat > /w/scratch/fake-aws-exec-fail.sh <<'EOF'\nexit 254\nEOF")
    assert literal.pending_target() == "/w/scratch/fake-aws-exec-fail.sh"


# ── loop integration ──────────────────────────────────────────────────────────


class _ScriptedProvider(Provider):
    """Returns canned LLMResults in order; the last repeats once exhausted."""

    def __init__(self, script: Sequence[LLMResult]) -> None:
        self._script = list(script)
        self.calls = 0

    async def acomplete(
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        idx = min(self.calls, len(self._script) - 1)
        self.calls += 1
        return self._script[idx]

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(supports_tools=True, context_window=8192)


def _loop(provider: _ScriptedProvider, tmp_path: Path, **kw: Any) -> AgentLoop:
    # No permission_policy by default → the harness verification run is never suppressed
    # (the gate is always on; see the module docstring). Tests that need the harness
    # SUPPRESSED pass an acceptEdits/ask policy so a shell run would prompt.
    return AgentLoop(
        provider,
        default_registry(),
        Session(cwd=str(tmp_path), model="test"),
        workspace_root=tmp_path,
        max_iterations=10,
        **kw,
    )


def test_recipe_gate_completes_when_model_runs_the_file(tmp_path: Path) -> None:
    # The model runs the file ITSELF before finishing, so the gate is satisfied by the
    # model's own run and no harness run is needed.
    run_cmd = resolve_run_command("prog.py")
    if run_cmd is None:
        pytest.skip("no python interpreter available")
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="prog.py", content="print('hi')\n")])
    run = LLMResult(tool_calls=[_c("r1", "bash", command=run_cmd)])
    done = LLMResult(text="All done!")
    provider = _ScriptedProvider([write, run, done])
    result = asyncio.run(_loop(provider, tmp_path).arun_turn("make prog.py"))
    assert result.stop_reason == "completed"
    assert provider.calls == 3  # write, run, done — gate satisfied by the model's own run


def test_recipe_gate_completes_when_model_runs_pytest(tmp_path: Path) -> None:
    # item 3 regression: a create-with-tests turn whose verification is a GREEN pytest run must
    # finish `completed`, not stall as `recipe_stalled` — even though the module under test is
    # imported by the suite and never executed directly. (Reproduces the bench over-fire where
    # 01-wordfreq / 04-todo-cli passed the held-out oracle but reported recipe_stalled.)
    if importlib.util.find_spec("pytest") is None:
        pytest.skip("pytest not importable")
    pyrun = f'"{sys.executable}" -m pytest -q'
    write_mod = LLMResult(
        tool_calls=[
            _c("w1", "write_file", path="mymod.py", content="def add(a, b):\n    return a + b\n")
        ]
    )
    write_test = LLMResult(
        tool_calls=[
            _c(
                "w2",
                "write_file",
                path="test_mymod.py",
                content="from mymod import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n",
            )
        ]
    )
    run = LLMResult(tool_calls=[_c("r1", "bash", command=pyrun)])
    done = LLMResult(text="All done!")
    provider = _ScriptedProvider([write_mod, write_test, run, done])
    result = asyncio.run(_loop(provider, tmp_path).arun_turn("build mymod.py and its tests"))
    assert result.stop_reason == "completed"  # the green suite satisfied the gate
    assert result.degraded is False  # ...and the turn is not flagged a struggle


# ── completion-review gate: a code-changing turn re-verifies before finishing ──


_REVIEW_PHRASE = "An independent reviewer flagged"  # the independent-critic send-back nudge


def test_completion_review_critic_disapproval_sends_back_once(tmp_path: Path) -> None:
    # With completion_review_attempts=1, a code-changing turn is reviewed by the INDEPENDENT
    # critic; when it WITHHOLDS approval the turn is sent back ONCE, carrying the critic's specific
    # flagged gaps (bounded so it converges). The critic shares the scripted provider here (no
    # zakpick), so its verdict is the scripted result right after the completion attempt.
    run_cmd = resolve_run_command("prog.py")
    if run_cmd is None:
        pytest.skip("no python interpreter available")
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="prog.py", content="print('hi')\n")])
    run = LLMResult(tool_calls=[_c("r1", "bash", command=run_cmd)])
    done = LLMResult(text="All done!")
    verdict = LLMResult(text='{"approved": false, "issues": "the --count flag was not added"}')
    provider = _ScriptedProvider([write, run, done, verdict, done])
    loop = _loop(provider, tmp_path, completion_review_attempts=1)
    result = asyncio.run(loop.arun_turn("make prog.py with a --count flag"))
    assert result.stop_reason == "completed"
    transcript = "\n".join(m.text or "" for m in loop.session.messages)
    assert transcript.count(_REVIEW_PHRASE) == 1  # the critic sent it back exactly once (bounded)
    assert "--count flag was not added" in transcript  # carrying the critic's SPECIFIC issue
    # ADR-0431: the flag is on the trace, labelled with the completion-review gate.
    (review,) = result.trace.of_kind("review")
    assert review.detail == "flagged"
    assert review.data == {
        "gate": "completion_review",
        "approved": False,
        "source": "model",
        "issues_chars": len("the --count flag was not added"),
    }


def test_completion_review_critic_approval_finishes_immediately(tmp_path: Path) -> None:
    # When the critic APPROVES, the turn finishes immediately — an already-correct turn pays one
    # cheap side-call, not a wasted self-review re-entry.
    run_cmd = resolve_run_command("prog.py")
    if run_cmd is None:
        pytest.skip("no python interpreter available")
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="prog.py", content="print('hi')\n")])
    run = LLMResult(tool_calls=[_c("r1", "bash", command=run_cmd)])
    done = LLMResult(text="All done!")
    verdict = LLMResult(text='{"approved": true, "issues": ""}')
    provider = _ScriptedProvider([write, run, done, verdict])
    loop = _loop(provider, tmp_path, completion_review_attempts=1)
    result = asyncio.run(loop.arun_turn("make prog.py"))
    assert result.stop_reason == "completed"
    transcript = "\n".join(m.text or "" for m in loop.session.messages)
    assert _REVIEW_PHRASE not in transcript  # approved → no send-back nudge
    (review,) = result.trace.of_kind("review")  # ADR-0431: an approval is on the trace too
    assert review.detail == "approved"
    assert review.data == {
        "gate": "completion_review",
        "approved": True,
        "source": "model",
        "issues_chars": 0,
    }


def test_completion_review_critic_fails_open(tmp_path: Path) -> None:
    # A critic that cannot return a valid verdict (here: prose, not JSON) FAILS OPEN — it must
    # never trap a turn that is genuinely finished.
    run_cmd = resolve_run_command("prog.py")
    if run_cmd is None:
        pytest.skip("no python interpreter available")
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="prog.py", content="print('hi')\n")])
    run = LLMResult(tool_calls=[_c("r1", "bash", command=run_cmd)])
    done = LLMResult(text="All done!")
    junk = LLMResult(text="looks good to me, ship it!")  # not a JSON verdict
    provider = _ScriptedProvider([write, run, done, junk])
    loop = _loop(provider, tmp_path, completion_review_attempts=1)
    result = asyncio.run(loop.arun_turn("make prog.py"))
    assert result.stop_reason == "completed"  # fail-open → finished, not trapped
    transcript = "\n".join(m.text or "" for m in loop.session.messages)
    assert _REVIEW_PHRASE not in transcript
    # ADR-0431: the approval is the judge failing open, and the trace says so.
    (review,) = result.trace.of_kind("review")
    assert review.detail == "approved" and review.data["gate"] == "completion_review"
    assert review.data["source"] == "error"


def test_completion_review_off_by_default(tmp_path: Path) -> None:
    # Default (attempts=0): no review nudge — byte-identical to before this feature.
    run_cmd = resolve_run_command("prog.py")
    if run_cmd is None:
        pytest.skip("no python interpreter available")
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="prog.py", content="print('hi')\n")])
    run = LLMResult(tool_calls=[_c("r1", "bash", command=run_cmd)])
    done = LLMResult(text="All done!")
    provider = _ScriptedProvider([write, run, done])
    loop = _loop(provider, tmp_path)  # completion_review_attempts defaults to 0
    result = asyncio.run(loop.arun_turn("make prog.py"))
    assert result.stop_reason == "completed"
    assert provider.calls == 3  # write, run, done — no review round
    transcript = "\n".join(m.text or "" for m in loop.session.messages)
    assert _REVIEW_PHRASE not in transcript


def test_completion_review_inert_when_no_code_changed(tmp_path: Path) -> None:
    # A turn that changed NO code (no runnable write) is never sent back, even when enabled —
    # the gate is about verifying produced code, not gating a plain answer.
    provider = _ScriptedProvider([LLMResult(text="2 + 2 = 4")])
    loop = _loop(provider, tmp_path, completion_review_attempts=2)
    result = asyncio.run(loop.arun_turn("what is 2+2?"))
    assert result.stop_reason == "completed"
    assert provider.calls == 1
    transcript = "\n".join(m.text or "" for m in loop.session.messages)
    assert _REVIEW_PHRASE not in transcript


# ── Slice 2b-C: deterministic acceptance COMPARE ──────────────────────────────


def test_extract_acceptance_positive() -> None:
    assert extract_acceptance("write a script that prints `Hello, World!`") == "Hello, World!"
    assert extract_acceptance('it should output "pong"') == "pong"
    assert extract_acceptance("the program prints 'ok'") == "ok"


def test_extract_acceptance_none_cases() -> None:
    assert extract_acceptance("write a fibonacci function") is None  # no verb+literal
    assert extract_acceptance("print `a` and also print `b`") is None  # >1 distinct
    assert extract_acceptance("it prints `src/main.py`") is None  # path-like
    assert extract_acceptance("it prints `output.txt`") is None  # code/file extension
    assert extract_acceptance("print ``") is None  # empty literal


def test_extract_acceptance_is_verbatim_and_case_sensitive() -> None:
    assert extract_acceptance("prints `Hello`") == "Hello"  # not lowercased


def test_extract_acceptance_rejects_output_filenames_generically() -> None:
    # Generic name.ext rejection (not a hardcoded list): .csv/.xml/.log/.ini/.dat all go.
    for fn in ("result.csv", "data.xml", "report.log", "config.ini", "out.dat"):
        assert extract_acceptance(f"it prints `{fn}`") is None, fn


def test_extract_acceptance_keeps_numeric_literals() -> None:
    # A numeric literal is NOT a filename (its "extension" is digits) and is kept.
    assert extract_acceptance("it prints `3.14`") == "3.14"
    assert extract_acceptance("it prints `v1.2`") == "v1.2"


def test_extract_acceptance_does_not_cross_a_clause_or_take_a_name() -> None:
    """A cue verb's reach stops at clause punctuation, and a naming lead is not an output.

    Bench task 06's prompt reads "outputs YAML, registered under the name `yaml`": the
    40-char gap after "outputs" crossed the comma and extracted `yaml`, a registry NAME.
    With that literal set, the model's green pytest was never credited (a suite run cannot
    demonstrate a stdout string), the harness verified the library module itself on every
    run, and the import-form verify -- whose output is empty -- stalled the turn at the cap
    (measured 2026-09-13, ADR-0166, 3 of 3 runs).
    """
    assert (
        extract_acceptance(
            "Add a renderer that outputs YAML, registered under the name `yaml`, "
            "in `plugins/yaml_out.py`."
        )
        is None
    )
    assert extract_acceptance("outputs the renderer named `yaml`") is None
    assert extract_acceptance("prints the plugin called `yaml`") is None
    assert extract_acceptance("It should print `ready`. Register it under the name `x`.") == (
        "ready"
    )
    assert extract_acceptance("prints `ok` when done") == "ok"  # no clause break, still taken


def test_extract_acceptance_rejects_cli_flags() -> None:
    # A CLI option flag reads like an expected literal in "Print the top 10 ... `--top N` flag",
    # but it is a usage token, not stdout — reject it (else the recipe gate would demand the
    # program print `--top N`, which it never will → a FALSE recipe_stalled, the exact bench
    # 01-wordfreq over-fire). (item 3)
    assert extract_acceptance("Print the top 10 by default. Support a `--top N` flag.") is None
    assert extract_acceptance("it prints `-v`") is None
    assert extract_acceptance("prints `--help`") is None
    # ...but a genuine negative-number output is NOT a flag (dash then digit) and is kept.
    assert extract_acceptance("it prints `-5`") == "-5"
    assert extract_acceptance("it prints `-3.14`") == "-3.14"


def test_cursor_acceptance_requires_output_match() -> None:
    c = RecipeCursor(enabled=True, acceptance="Hello, World!")
    c.observe([_c("w", "write_file", path="hi.py")], [_r("w", path="hi.py")])
    # ran the file but printed the wrong thing -> not verified
    c.observe([_c("r", "bash", command="py hi.py")], [_r("r", output="Goodbye\n[exit code: 0]")])
    assert c.needs_verification() is True
    # ran the file and printed the expected string -> verified
    c.observe(
        [_c("r2", "bash", command="py hi.py")],
        [_r("r2", output="Hello, World!\n[exit code: 0]")],
    )
    assert c.needs_verification() is False


def test_cursor_no_acceptance_exit0_suffices() -> None:
    c = RecipeCursor(enabled=True, acceptance=None)
    c.observe([_c("w", "write_file", path="hi.py")], [_r("w", path="hi.py")])
    c.observe([_c("r", "bash", command="py hi.py")], [_r("r", output="anything at all")])
    assert c.needs_verification() is False


def test_nudge_cites_acceptance() -> None:
    c = RecipeCursor(enabled=True, acceptance="pong")
    assert "pong" in c.nudge()


def test_nudge_is_language_correct_not_hardcoded_python() -> None:
    # review2 #1: the gate now arms on .js/.sh/.rb/.ps1 too — the nudge must cite the RIGHT
    # interpreter for the pending target, never the Python `py` launcher for a non-.py file.
    expect = {"app.js": "node", "build.sh": "bash", "task.rb": "ruby", "deploy.ps1": "pwsh"}
    for fname, interp in expect.items():
        c = RecipeCursor(enabled=True)
        c.observe([_c("w", "write_file", path=fname)], [_r("w", path=fname)])
        msg = c.nudge()
        assert fname in msg, fname
        # The hint cites this file's interpreter (when on PATH) and never the Python launcher.
        assert "`py " not in msg and "py <file>" not in msg, msg
        if shutil.which(interp):
            assert interp in msg, (fname, msg)


def test_nudge_for_python_still_cites_python() -> None:
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="prog.py")], [_r("w", path="prog.py")])
    msg = c.nudge()
    assert "prog.py" in msg
    # resolve_run_command always resolves for .py (sys.executable fallback), so a concrete
    # python run command is cited.
    assert "prog.py" in (resolve_run_command("prog.py") or "")


def test_recipe_acceptance_stalls_on_wrong_output(tmp_path: Path) -> None:
    if resolve_run_command("p.py") is None:
        pytest.skip("no python interpreter available")
    # The harness runs the file (exit 0) but its output lacks "pong": acceptance fails, so
    # the gate is not satisfied and the turn stalls after the cap.
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="p.py", content="print('nope')\n")])
    done = LLMResult(text="done")
    provider = _ScriptedProvider([write, done])
    loop = _loop(provider, tmp_path, attempt_cap=1)
    result = asyncio.run(loop.arun_turn("create p.py that prints `pong`"))
    assert result.stop_reason == "recipe_stalled"  # ran, but output lacked "pong"


def test_recipe_acceptance_completes_on_right_output(tmp_path: Path) -> None:
    if resolve_run_command("p.py") is None:
        pytest.skip("no python interpreter available")
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="p.py", content="print('pong')\n")])
    done = LLMResult(text="done")
    provider = _ScriptedProvider([write, done])
    loop = _loop(provider, tmp_path)
    result = asyncio.run(loop.arun_turn("create p.py that prints `pong`"))
    assert result.stop_reason == "completed"  # harness ran it; output contained "pong"


# ── Slice 2b-A: harness-issued verification run ───────────────────────────────


def _bash_spec() -> Any:
    return default_registry().get("bash").spec


def test_auto_allows_only_without_a_prompt() -> None:
    assert PermissionPolicy(PermissionMode.ALLOW).auto_allows(_bash_spec(), {"command": "py x.py"})
    assert not PermissionPolicy(PermissionMode.ASK).auto_allows(
        _bash_spec(), {"command": "py x.py"}
    )
    granted = PermissionPolicy(PermissionMode.ASK)
    granted._session_allow.add("bash")  # a prior "allow for session" grant
    assert granted.auto_allows(_bash_spec(), {"command": "py x.py"})


def test_auto_allows_never_for_dangerous_even_granted() -> None:
    p = PermissionPolicy(PermissionMode.ALLOW)
    p._session_allow.add("bash")
    assert p.auto_allows(_bash_spec(), {"command": "rm -rf /"}) is False


def test_resolve_run_command() -> None:
    cmd = resolve_run_command("/tmp/x.py")
    assert cmd is not None  # a python interpreter exists in the test env
    assert "/tmp/x.py" in cmd


def test_resolve_run_command_picks_interpreter_by_extension() -> None:
    # The interpreter is chosen from the extension; an unknown extension resolves to None.
    # A .py always resolves to SOME python (a PATH `py`/`python*`, or the sys.executable
    # fallback whose basename is python.exe) — so just assert "py" appears, not a prefix.
    py = resolve_run_command("x.py")
    assert py is not None and "py" in py.lower()
    assert resolve_run_command("notes.txt") is None  # not a runnable extension


def test_cursor_pending_target_and_consume() -> None:
    c = RecipeCursor(enabled=True)
    assert c.pending_target() is None
    c.observe([_c("w", "write_file", path="a.py")], [_r("w", path="a.py")])
    assert c.pending_target() == "a.py"
    c.consume_attempt()
    assert c.nudges == 1
    c.observe([_c("r", "bash", command="py a.py")], [_r("r")])
    assert c.pending_target() is None  # verified -> nothing pending


def test_harness_run_verifies_without_the_model(tmp_path: Path) -> None:
    if resolve_run_command("x.py") is None:
        pytest.skip("no python interpreter available")
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="p.py", content="print('pong')\n")])
    done = LLMResult(text="done")  # the model NEVER runs it
    provider = _ScriptedProvider([write, done])
    loop = _loop(provider, tmp_path)
    result = asyncio.run(loop.arun_turn("make p.py"))
    assert result.stop_reason == "completed"  # the HARNESS ran it
    transcript = "\n".join(m.text or "" for m in loop.session.messages)
    assert "[harness]" in transcript


def test_harness_never_runs_a_file_the_model_reached_through_a_variable(tmp_path: Path) -> None:
    # ADR-0246, end to end: the model writes a stub through `$S`, as a zc Body does in every
    # call, and finishes. Before the fix the harness re-ran "$S/stub.sh" in its own shell, where
    # S is unset, and injected the resulting exit 127 as "[harness] I ran the file to verify it".
    if resolve_run_command("x.sh") is None:
        pytest.skip("no shell interpreter available")
    scratch = (tmp_path / "scratch").as_posix()
    write = LLMResult(
        tool_calls=[
            _c(
                "w1",
                "bash",
                command=f'S="{scratch}" && mkdir -p "$S" && printf "exit 254\\n" > "$S/stub.sh"',
            )
        ]
    )
    done = LLMResult(text="done")
    loop = _loop(_ScriptedProvider([write, done]), tmp_path)
    result = asyncio.run(loop.arun_turn("write a failing stub transport"))
    assert (tmp_path / "scratch" / "stub.sh").is_file()  # the write itself really happened
    assert result.stop_reason == "completed"
    transcript = "\n".join(m.text or "" for m in loop.session.messages)
    assert "[harness] I ran" not in transcript


# ── issue #33: the harness-issued run is shell-aware (bash, else powershell) ───


def test_harness_shell_call_prefers_bash_verbatim(tmp_path: Path) -> None:
    # No policy -> the harness gate is unsuppressed: bash is the first registered shell and
    # its command is passed through verbatim (its cmd.exe / POSIX-sh quoting matches the run cmd).
    loop = _loop(_ScriptedProvider([LLMResult(text="noop")]), tmp_path)
    call = loop._harness_shell_call('py "x.py"', "verify_run_0")
    assert call is not None
    assert call.name == "Bash"
    assert call.arguments["command"] == 'py "x.py"'  # no `&` prefix on the bash form
    assert call.id == "verify_run_0"


def test_harness_shell_call_falls_back_to_powershell_with_call_operator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A powershell-preferred host: the operator granted `powershell` but not `bash`, so the
    # synthetic bash would prompt. The harness falls back to powershell, and the command is
    # prefixed with the call operator `&` so a *quoted* exe path executes (issue #33). The host
    # has PowerShell: elsewhere the tool is not registered (ADR-0453).
    factory = importlib.import_module("zakcode.tools.builtins.default_registry")
    monkeypatch.setattr(factory, "_find_powershell", lambda: "/usr/bin/pwsh")
    policy = PermissionPolicy(PermissionMode.ASK)
    policy._session_allow.add("powershell")  # granted powershell, NOT bash
    loop = _loop(_ScriptedProvider([LLMResult(text="noop")]), tmp_path, permission_policy=policy)
    call = loop._harness_shell_call('"C:\\py\\python.exe" "x.py"', "recipe_run_0")
    assert call is not None
    assert call.name == "powershell"
    assert call.arguments["command"] == '& "C:\\py\\python.exe" "x.py"'


def test_harness_shell_call_returns_none_when_no_shell_auto_allows(tmp_path: Path) -> None:
    # ASK mode, neither shell granted: every synthetic run would prompt, so the harness declines
    # (None) and the caller falls back to nudging the model — the pre-#33 powershell-host behavior.
    loop = _loop(
        _ScriptedProvider([LLMResult(text="noop")]),
        tmp_path,
        permission_policy=PermissionPolicy(PermissionMode.ASK),
    )
    assert loop._harness_shell_call("py x.py", "verify_run_0") is None


def test_harness_run_is_bounded_on_a_broken_file(tmp_path: Path) -> None:
    if resolve_run_command("x.py") is None:
        pytest.skip("no python interpreter available")
    # 1/0 compiles (passes the firewall) but errors at runtime -> the harness run never
    # verifies; it must still stall gracefully after the cap, not loop forever.
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="p.py", content="1 / 0\n")])
    done = LLMResult(text="done")
    provider = _ScriptedProvider([write, done])
    loop = _loop(provider, tmp_path, attempt_cap=2)
    result = asyncio.run(loop.arun_turn("make p.py"))
    assert result.stop_reason == "recipe_stalled"


# ── audit #9: the streaming gate path (astream_turn — the REPL's real path) ────


def _drain_stream(loop: AgentLoop, user_text: str) -> list[Any]:
    async def run() -> list[Any]:
        return [ev async for ev in loop.astream_turn(user_text)]

    return asyncio.run(run())


def test_recipe_streaming_gate_completes(tmp_path: Path) -> None:
    run_cmd = resolve_run_command("prog.py")
    if run_cmd is None:
        pytest.skip("no python interpreter available")
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="prog.py", content="print('hi')\n")])
    done = LLMResult(text="All done!")
    run = LLMResult(tool_calls=[_c("r1", "bash", command=run_cmd)])
    provider = _ScriptedProvider([write, done, run, done])
    events = _drain_stream(_loop(provider, tmp_path), "make prog.py")
    done_ev = next(e for e in events if isinstance(e, AgentDone))
    assert done_ev.stop_reason == "completed"


def test_recipe_streaming_gate_stalls_and_emits_status(tmp_path: Path) -> None:
    # acceptEdits arms the gate (write auto-allows) but suppresses the harness run (a shell
    # run would prompt), forcing the model-nudge path; the model never runs it -> stall with
    # the streaming-only "could not verify" status.
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="p.py", content="print('x')\n")])
    done = LLMResult(text="done")  # never runs the file
    provider = _ScriptedProvider([write, done])
    loop = _loop(
        provider,
        tmp_path,
        attempt_cap=1,
        permission_policy=PermissionPolicy(PermissionMode.ACCEPT_EDITS),
    )
    events = _drain_stream(loop, "make p.py")
    done_ev = next(e for e in events if isinstance(e, AgentDone))
    assert done_ev.stop_reason == "recipe_stalled"
    statuses = [e.message for e in events if isinstance(e, AgentStatus)]
    assert any("could not verify" in m for m in statuses)  # the streaming-only stall status


def test_recipe_streaming_harness_run_emits_status(tmp_path: Path) -> None:
    if resolve_run_command("x.py") is None:
        pytest.skip("no python interpreter available")
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="p.py", content="print('pong')\n")])
    done = LLMResult(text="done")  # the model never runs it; the harness does
    provider = _ScriptedProvider([write, done])
    loop = _loop(provider, tmp_path)
    events = _drain_stream(loop, "make p.py")
    done_ev = next(e for e in events if isinstance(e, AgentDone))
    assert done_ev.stop_reason == "completed"
    statuses = [e.message for e in events if isinstance(e, AgentStatus)]
    assert any("ran the file to verify" in m for m in statuses)
    # audit2 #9: the harness-issued bash run is surfaced on the live stream like any tool.
    harness_calls = [e for e in events if isinstance(e, AgentToolCall) and e.name == "Bash"]
    assert harness_calls and "p.py" in harness_calls[0].arguments["command"]
    assert any(isinstance(e, AgentToolResult) for e in events)


def test_completion_review_streaming_notes_the_flag_on_the_trace(tmp_path: Path) -> None:
    # ADR-0431, streaming twin of the completion review: the flag goes back as a nudge and is
    # noted once on the turn's trace with the completion-review gate.
    run_cmd = resolve_run_command("prog.py")
    if run_cmd is None:
        pytest.skip("no python interpreter available")
    gap = "the --count flag was not added"
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="prog.py", content="print('hi')\n")])
    run = LLMResult(tool_calls=[_c("r1", "bash", command=run_cmd)])
    done = LLMResult(text="All done!")
    verdict = LLMResult(text='{"approved": false, "issues": "' + gap + '"}')
    provider = _ScriptedProvider([write, run, done, verdict, done])
    loop = _loop(provider, tmp_path, completion_review_attempts=1)
    events = _drain_stream(loop, "make prog.py with a --count flag")
    done_ev = next(e for e in events if isinstance(e, AgentDone))
    assert done_ev.stop_reason == "completed"
    transcript = "\n".join(m.text or "" for m in loop.session.messages)
    assert transcript.count(_REVIEW_PHRASE) == 1
    (review,) = done_ev.trace.of_kind("review")
    assert review.detail == "flagged"
    assert review.data == {
        "gate": "completion_review",
        "approved": False,
        "source": "model",
        "issues_chars": len(gap),
    }


def test_recipe_nudge_over_empty_completion_refunds_budget(tmp_path: Path) -> None:
    # audit2 #14: a recipe nudge over an EMPTY completion did no work, so it must refund the
    # shared-budget unit (matching the non-recipe empty-completion path) — else a stalling
    # recipe turn drains a shared delegation pool faster than budget.py promises. acceptEdits
    # arms the gate (write auto-allows) while suppressing the harness run (a shell run would
    # prompt), which forces the model-nudge path this test exercises.
    budget = IterationBudget(10)
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="p.py", content="print('x')\n")])
    empty = LLMResult(text="")  # empty completion: no text, no tool calls
    provider = _ScriptedProvider([write, empty, empty])
    loop = _loop(
        provider,
        tmp_path,
        attempt_cap=1,
        budget=budget,
        permission_policy=PermissionPolicy(PermissionMode.ACCEPT_EDITS),
    )
    result = asyncio.run(loop.arun_turn("make p.py"))
    assert result.stop_reason == "recipe_stalled"
    # write (1) consumed; the empty nudge iteration was refunded; the stall iteration (1)
    # consumed and terminal → 2 retained of 10. Without the refund it would be 7 remaining.
    assert budget.remaining == 8


# ── audit #10: harness-run under a REAL permission policy (never an uninitiated prompt) ──


def test_harness_run_suppressed_when_run_would_prompt(tmp_path: Path) -> None:
    if resolve_run_command("x.py") is None:
        pytest.skip("no python interpreter available")
    # acceptEdits auto-allows the WRITE (so the gate arms) but a shell run would still
    # prompt: the harness run MUST be suppressed (fall back to a nudge) and the turn
    # stalls -- it must never auto-run shell behind an uninitiated prompt.
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="p.py", content="print('pong')\n")])
    done = LLMResult(text="done")
    provider = _ScriptedProvider([write, done])
    loop = _loop(
        provider,
        tmp_path,
        attempt_cap=1,
        permission_policy=PermissionPolicy(PermissionMode.ACCEPT_EDITS),
    )
    result = asyncio.run(loop.arun_turn("make p.py"))
    assert result.stop_reason == "recipe_stalled"
    transcript = "\n".join(m.text or "" for m in loop.session.messages)
    # The run was never issued (it would have prompted). Match the harness-RUN message
    # specifically — since ADR-0021 every injected nudge also carries the [harness]
    # provenance tag, so the bare tag no longer discriminates run-happened from nudged.
    assert "[harness] I ran" not in transcript
    assert "run it now" in transcript  # the fallback nudge is what the model got instead


def test_harness_run_fires_under_allow_policy(tmp_path: Path) -> None:
    if resolve_run_command("x.py") is None:
        pytest.skip("no python interpreter available")
    # ALLOW mode would not prompt, so the harness run is permitted and verifies the file.
    write = LLMResult(tool_calls=[_c("w1", "write_file", path="p.py", content="print('pong')\n")])
    done = LLMResult(text="done")
    provider = _ScriptedProvider([write, done])
    loop = _loop(
        provider,
        tmp_path,
        permission_policy=PermissionPolicy(PermissionMode.ALLOW),
    )
    result = asyncio.run(loop.arun_turn("make p.py"))
    assert result.stop_reason == "completed"
    transcript = "\n".join(m.text or "" for m in loop.session.messages)
    assert "[harness]" in transcript  # the harness auto-ran it


# ── usage-refusal verification (2026-08-25) ───────────────────────────────────


def test_usage_refusal_verifies_an_args_required_script() -> None:
    """A no-args run that exits nonzero with a leading Usage: synopsis verifies the
    script — it parsed, ran, and correctly demanded arguments the harness cannot invent."""
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="fetch.sh")], [_r("w", path="fetch.sh")])
    assert c.needs_verification() is True
    c.observe(
        [_c("r", "bash", command="bash fetch.sh")],
        [_r("r", is_error=True, output="Usage: fetch.sh <file_id>")],
    )
    assert c.needs_verification() is False


def test_generic_failure_still_verifies_nothing() -> None:
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="fetch.sh")], [_r("w", path="fetch.sh")])
    c.observe(
        [_c("r", "bash", command="bash fetch.sh")],
        [_r("r", is_error=True, output="Traceback (most recent call last):\n  boom")],
    )
    assert c.needs_verification() is True


def test_buried_usage_word_does_not_verify() -> None:
    """Only a LEADING usage/synopsis line counts — 'usage' deep in a real failure never does."""
    c = RecipeCursor(enabled=True)
    c.observe([_c("w", "write_file", path="fetch.sh")], [_r("w", path="fetch.sh")])
    c.observe(
        [_c("r", "bash", command="bash fetch.sh")],
        [_r("r", is_error=True, output="error: bad flag\nsee usage below\nUsage: fetch.sh")],
    )
    assert c.needs_verification() is True


def test_usage_refusal_does_not_satisfy_an_acceptance_literal() -> None:
    """An explicit expected-output literal still demands a real green run."""
    c = RecipeCursor(enabled=True, acceptance="FETCHED")
    c.observe([_c("w", "write_file", path="fetch.sh")], [_r("w", path="fetch.sh")])
    c.observe(
        [_c("r", "bash", command="bash fetch.sh")],
        [_r("r", is_error=True, output="Usage: fetch.sh <file_id>")],
    )
    assert c.needs_verification() is True


# ── ADR-0114: verification credit that matches how Python actually runs ────────


def test_extract_acceptance_rejects_format_templates() -> None:
    """'as "word count" lines' describes the SHAPE of every output line, not one exact stdout
    string. Extracting it demands the program print the literal `word count`, which no run
    can, and the gate stalls a fully green turn (measured 2026-09-05 on a local model).
    """
    request = (
        "create wordstats/cli.py with a main() that reads a file and prints the five most "
        'common words as "word count" lines; then run python3 -m pytest -q tests'
    )
    assert extract_acceptance(request) is None
    assert extract_acceptance('print each result as "name: score" lines') is None
    assert extract_acceptance('output rows in the form "id,total"') is None
    assert extract_acceptance("prints records like `key=value`") is None
    assert extract_acceptance('displays them e.g. "3 apples"') is None
    # ...while a stated exact output still extracts, including one followed by ordinary prose.
    assert extract_acceptance('it should print "pong"') == "pong"
    assert extract_acceptance('prints "done" then exits') == "done"
    assert extract_acceptance("write a script that prints `Hello, World!`") == "Hello, World!"


def test_executed_targets_credit_module_path_runs() -> None:
    from zakcode.agent.recipe import _executed_targets

    targets = {"cli.py", "core.py"}
    executed = _executed_targets('cd "/w" && python3 -m wordstats.cli sample.txt --json', targets)
    assert executed == {"cli.py"}
    assert _executed_targets("py -m wordstats", {"wordstats.py"}) == {"wordstats.py"}
    assert (
        _executed_targets("python -m pytest -q tests", targets) == set()
    )  # a runner, not a target
    assert _executed_targets("echo -m wordstats.cli", targets) == set()  # not an interpreter head


def test_cursor_verified_by_module_path_run() -> None:
    c = RecipeCursor(enabled=True)
    path = "/w/wordstats/cli.py"
    c.observe([_c("w", "write_file", path=path)], [_r("w", path=path)])
    c.observe(
        [_c("r", "bash", command='cd "/w" && python3 -m wordstats.cli sample.txt --json')],
        [_r("r", output='{"hello": 3}\n[exit code: 0]')],
    )
    assert c.needs_verification() is False


def test_plumbing_files_do_not_arm_the_gate() -> None:
    """__init__.py runs only by import and conftest.py only under pytest: a write of either arms
    nothing, so the harness never 'verifies' one by running it (exit 0, having done nothing).
    """
    for path in ("/w/wordstats/__init__.py", "/w/conftest.py"):
        c = RecipeCursor(enabled=True)
        c.observe([_c("w", "write_file", path=path)], [_r("w", path=path)])
        assert c.needs_verification() is False, path
    # ...and they do not linger as unverifiable targets beside a real module.
    c = RecipeCursor(enabled=True)
    c.observe(
        [
            _c("w1", "write_file", path="/w/pkg/__init__.py"),
            _c("w2", "write_file", path="/w/pkg/core.py"),
        ],
        [_r("w1", path="/w/pkg/__init__.py"), _r("w2", path="/w/pkg/core.py")],
    )
    c.observe([_c("r", "bash", command='cd "/w" && python3 -m pkg.core')], [_r("r")])
    assert c.needs_verification() is False


def test_resolve_run_command_uses_module_form_inside_a_package(tmp_path: Path) -> None:
    pkg = tmp_path / "wordstats"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    target = pkg / "cli.py"
    target.write_text('from wordstats import core\n\nif __name__ == "__main__":\n    core.main()\n')
    cmd = resolve_run_command(str(target))
    assert cmd is not None
    assert f'cd "{tmp_path}"' in cmd and cmd.rstrip().endswith("-m wordstats.cli")
    assert str(target) not in cmd  # never `py "pkg/cli.py"`: that run cannot import its package
    # Nested packages resolve the whole dotted path from the first non-package ancestor.
    sub = pkg / "inner"
    sub.mkdir()
    (sub / "__init__.py").write_text("")
    (sub / "job.py").write_text('if __name__ == "__main__":\n    pass\n')
    nested = resolve_run_command(str(sub / "job.py"))
    assert nested is not None and nested.endswith("-m wordstats.inner.job")
    # A plain script outside any package keeps the direct form.
    script = tmp_path / "tool.py"
    script.write_text("print('ok')\n")
    plain = resolve_run_command(str(script))
    assert plain is not None and str(script) in plain and "-m" not in plain


def test_resolve_run_command_imports_a_library_module_instead_of_running_it(tmp_path: Path) -> None:
    """A module inside a package with no __main__ block executes nothing on purpose. Running it
    with -m after the package __init__ imported it makes runpy warn at exit 0 -- a warning the
    harness manufactured and a small model then "fixes" for 15-45 calls (ADR-0166). Import it.
    """
    pkg = tmp_path / "plugins"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from plugins import yaml_out  # registration import\n")
    lib = pkg / "yaml_out.py"
    lib.write_text("def render(rows):\n    return str(rows)\n")
    cmd = resolve_run_command(str(lib))
    assert cmd is not None
    assert cmd.rstrip().endswith('-c "import plugins.yaml_out"'), cmd
    assert "-m" not in cmd and str(lib) not in cmd
    # A quoted or commented mention of __main__ is not a guard; the real block is.
    lib.write_text('NAME = "__main__"  # just a string\n')
    assert '-c "import plugins.yaml_out"' in (resolve_run_command(str(lib)) or "")
    lib.write_text(
        "def render(rows):\n    return rows\n\n\n"
        'if __name__ == "__main__":\n    print(render([]))\n'
    )
    assert (resolve_run_command(str(lib)) or "").rstrip().endswith("-m plugins.yaml_out")


def test_executed_targets_credit_import_snippets() -> None:
    from zakcode.agent.recipe import _executed_targets

    targets = {"yaml_out.py", "core.py"}
    ran = _executed_targets('cd "/w"; /usr/bin/python3 -c "import plugins.yaml_out"', targets)
    assert ran == {"yaml_out.py"}
    assert _executed_targets('python -c "from pkg.core import main; main()"', targets) == {
        "core.py"
    }
    assert (
        _executed_targets('echo -c "import plugins.yaml_out"', targets) == set()
    )  # not an interpreter
    assert _executed_targets('python -c "print(1)"', targets) == set()


def test_cursor_verified_by_the_harness_import_run() -> None:
    c = RecipeCursor(enabled=True)
    path = "/w/plugins/yaml_out.py"
    c.observe([_c("w", "write_file", path=path)], [_r("w", path=path)])
    assert c.needs_verification() is True
    c.observe(
        [_c("r", "bash", command='cd "/w"; /usr/bin/python3 -c "import plugins.yaml_out"')],
        [_r("r", output="[exit code: 0]")],
    )
    assert c.needs_verification() is False


def test_resolve_run_command_routes_test_modules_to_the_runner(tmp_path: Path) -> None:
    if not (shutil.which("pytest") or importlib.util.find_spec("pytest")):
        pytest.skip("no pytest available to route to")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    target = tests_dir / "test_core.py"
    target.write_text("def test_x():\n    assert True\n")
    cmd = resolve_run_command(str(target))
    assert cmd is not None
    assert f'cd "{tmp_path}"' in cmd  # the parent of tests/, where the package under test lives
    assert "pytest -q" in cmd and str(target) in cmd
    # The runner form is credited both ways the gate can be satisfied.
    from zakcode.agent.recipe import _executed_targets, _runs_test_suite

    assert _runs_test_suite(cmd) is True
    assert _executed_targets(cmd, {"test_core.py"}) == {"test_core.py"}


# ── ADR-0244: a turn-end hook may continue a turn the recipe gate gave up on ───────


class _RefuseFirstEnd:
    """TURN_END hook: refuses the first end it is asked about and allows every later one."""

    def __init__(self) -> None:
        self.reasons: list[str] = []

    def __call__(self, payload: TurnEndPayload) -> TurnEndResult | None:
        self.reasons.append(payload.stop_reason)
        if len(self.reasons) > 1:
            return None
        return TurnEndResult(vetoed=True, continuation_prompt="Carry on with the task.")


def _stalling_loop(provider: _ScriptedProvider, tmp_path: Path, hook: _RefuseFirstEnd) -> AgentLoop:
    # acceptEdits lets the write through and makes a shell run prompt, so the harness cannot run
    # the file itself; attempt_cap=1 spends one nudge on the model and then gives up.
    loop = _loop(
        provider,
        tmp_path,
        attempt_cap=1,
        permission_policy=PermissionPolicy(PermissionMode.ACCEPT_EDITS),
        turn_end_vetoable=True,
    )
    loop.hook_manager.register_turn_end(hook)
    return loop


def _recipe_events(loop: AgentLoop) -> list[str]:
    return [
        str(e.data.get("kind"))
        for e in loop._trace.of_kind("intervention")
        if str(e.data.get("kind")).startswith("recipe_")
    ]


def _write_py(call_id: str, name: str) -> LLMResult:
    return LLMResult(tool_calls=[_c(call_id, "write_file", path=name, content="print('x')\n")])


def _veto_script() -> list[LLMResult]:
    # The model writes p.py and never runs it. After the hook's re-entry it reads the file and
    # finishes, so the turn holds one text-only completion at the end, not a run of them: the
    # cascade cap (ADR-0058) would otherwise mark the turn degraded by itself, and the
    # degraded assertions below would not be measuring the stand-down.
    done = LLMResult(text="done")
    read = LLMResult(tool_calls=[_c("r1", "read_file", path="p.py")])
    return [_write_py("w1", "p.py"), done, done, read, done]


def test_a_turn_end_hook_can_continue_a_stalled_recipe_turn(tmp_path: Path) -> None:
    hook = _RefuseFirstEnd()
    loop = _stalling_loop(_ScriptedProvider(_veto_script()), tmp_path, hook)
    result = asyncio.run(loop.arun_turn("make p.py"))
    # The give-up reached the hook, and its refusal released p.py, so the last "done" ended the
    # turn instead of stalling on the same file a second time.
    assert hook.reasons == ["recipe_stalled", "completed"]
    assert result.stop_reason == "completed"
    assert result.degraded is True  # p.py never ran green, and the result says so
    assert _recipe_events(loop) == ["recipe_gate", "recipe_stood_down"]
    stood_down = [
        e.data for e in loop._trace.of_kind("intervention") if e.data["kind"] == "recipe_stood_down"
    ]
    assert [Path(p).name for p in stood_down[0]["paths"]] == ["p.py"]
    transcript = "\n".join(m.text or "" for m in loop.session.messages)
    assert "Carry on with the task." in transcript  # the hook's continuation re-entered


def test_a_runnable_written_after_the_veto_arms_the_gate_again(tmp_path: Path) -> None:
    hook = _RefuseFirstEnd()
    done = LLMResult(text="done")
    script = [_write_py("w1", "p.py"), done, done, _write_py("w2", "q.py"), done]
    loop = _stalling_loop(_ScriptedProvider(script), tmp_path, hook)
    result = asyncio.run(loop.arun_turn("make p.py and q.py"))
    # q.py got an attempt budget of its own (one nudge), stayed unrun, and stalled the turn; the
    # hook let that second give-up stand.
    assert hook.reasons == ["recipe_stalled", "recipe_stalled"]
    assert result.stop_reason == "recipe_stalled"
    assert _recipe_events(loop) == [
        "recipe_gate",
        "recipe_stood_down",
        "recipe_gate",
        "recipe_stalled",
    ]
    nudges = [m.text for m in loop.session.messages if "not run it successfully" in (m.text or "")]
    assert len(nudges) == 2 and "q.py" in nudges[-1]  # the new file, not the released one


def test_the_streaming_twin_continues_a_stalled_recipe_turn(tmp_path: Path) -> None:
    hook = _RefuseFirstEnd()
    loop = _stalling_loop(_ScriptedProvider(_veto_script()), tmp_path, hook)
    events = _drain_stream(loop, "make p.py")
    done_ev = next(e for e in events if isinstance(e, AgentDone))
    assert hook.reasons == ["recipe_stalled", "completed"]
    assert done_ev.stop_reason == "completed" and done_ev.degraded
    statuses = [e.message for e in events if isinstance(e, AgentStatus)]
    assert "turn_end hook vetoed stop; continuing" in statuses
    assert not any("could not verify" in m for m in statuses)  # that line is for a real end
    assert _recipe_events(loop) == ["recipe_gate", "recipe_stood_down"]


# ── a run the model already made is not repeated by the harness ───────────────


def _observe(
    cursor: RecipeCursor, command: str, *, is_error: bool = False, output: str = "ok", **data: Any
) -> None:
    result = _r("x", is_error=is_error, output=output)
    result.data = {"exit_code": int(is_error)} | data
    cursor.observe([_c("x", "bash", command=command)], [result])


@pytest.mark.parametrize(
    "command",
    [
        "cat > edit.py <<'PY'\nprint('hi')\nPY\npython3 edit.py",
        # The body holds an odd quote and a redirect of its own: both are data, not shell.
        "mkdir -p out\ncat > edit.py <<PY\n# don't > stop.txt\nPY\npython3 edit.py\n",
        "cat > edit.py <<-'PY'\n\tprint('hi')\n\tPY\npython3 edit.py",
        "touch edit.py; python3 edit.py",
        "touch edit.py\n# don't skip this\npython3 \\\n  edit.py",
    ],
)
def test_a_run_on_the_last_line_of_the_writing_command_verifies(command: str) -> None:
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, command)
    assert cursor.wrote_runnable is True
    assert cursor.needs_verification() is False


@pytest.mark.parametrize(
    "command",
    [
        # The run is text inside the here-document, so nothing ran.
        "cat > edit.py <<'PY'\nprint('hi')\nPY\ncat > notes.md <<'MD'\npython3 edit.py\nMD",
        "touch edit.py\ncat > notes.md <<'MD'\npython3 edit.py",
        "touch edit.py\necho 'first\npython3 edit.py'",
        # The status is the last command's, so a failed run would look the same.
        "touch edit.py\npython3 edit.py\necho done",
    ],
)
def test_a_command_that_does_not_prove_the_run_does_not_verify(command: str) -> None:
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, command)
    assert cursor.wrote_runnable is True
    assert cursor.needs_verification() is True


@pytest.mark.parametrize(
    "command",
    ["python3 edit.py\necho done", "cd . &\npython3 edit.py\necho done"],
)
def test_a_run_on_the_first_line_is_held_to_the_same_rule(command: str) -> None:
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, "touch edit.py")
    _observe(cursor, command)
    assert cursor.needs_verification() is True
    assert cursor.already_ran("edit.py") is True


@pytest.mark.parametrize(
    "command",
    ['& "C:\\py\\python.exe" "edit.py"', 'python3 edit.py "a & b"', "python3 edit.py 2>&1"],
)
def test_an_ampersand_that_starts_no_background_run_keeps_the_proof(command: str) -> None:
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, "touch edit.py")
    _observe(cursor, command)
    assert cursor.needs_verification() is False


@pytest.mark.parametrize(
    "command",
    [
        "python3 edit.py &",
        "python3 edit.py > log.txt 2>&1 &\nsleep 1; cat log.txt",
        "python3 edit.py > log.txt 2>&1 & echo started",
        "cd .\npython3 edit.py > log.txt 2>&1 &",
    ],
)
def test_a_run_the_shell_put_in_the_background_holds_no_turn(command: str) -> None:
    # A server, say. Nothing here can tell whether it still runs, so it is no reason to ask.
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, "touch edit.py")
    _observe(cursor, command)
    assert cursor.needs_verification() is False


def test_a_script_that_ran_is_marked_until_it_is_written_again() -> None:
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, "touch edit.py")
    assert cursor.already_ran("edit.py") is False
    _observe(cursor, "python3 edit.py\necho done")
    assert cursor.already_ran("/w/edit.py") is True  # it ran; how it ended is not known
    _observe(cursor, "sed -i s/a/b/ edit.py")
    assert cursor.already_ran("edit.py") is False  # a new text has not run
    _observe(cursor, "python3 edit.py", is_error=True)
    assert cursor.already_ran("edit.py") is True
    cursor.observe([_c("w", "write_file", path="edit.py")], [_r("w", path="edit.py")])
    assert cursor.already_ran("edit.py") is False


def test_the_nudge_does_not_order_a_second_run() -> None:
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, "touch edit.py")
    assert "run it now" in cursor.nudge()
    _observe(cursor, "python3 edit.py\necho done")
    message = cursor.nudge()
    assert "have not run it" not in message
    assert "edit.py may have run" in message
    assert "only if a second run is safe" in message
    assert (resolve_run_command("edit.py") or "edit.py") in message  # the command is still named


def test_the_nudge_does_not_call_a_command_that_only_names_the_script_its_start() -> None:
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, "touch edit.py")
    _observe(cursor, "ruff check edit.py")
    message = cursor.nudge()
    assert "The last command that names it was `ruff check edit.py`" in message
    assert "that starts it" not in message


_APPEND = "with open('log.txt', 'a') as f:\n    f.write('line\\n')\n"


def _python_or_skip() -> str:
    command = resolve_run_command("edit.py")
    if command is None:
        pytest.skip("no python interpreter available")
    return command


def test_a_one_time_edit_the_model_ran_is_not_run_again(tmp_path: Path) -> None:
    run = _python_or_skip()
    write_and_run = f"cat > edit.py <<'PY'\n{_APPEND}PY\n{run}"
    script = [LLMResult(tool_calls=[_c("w1", "bash", command=write_and_run)]), LLMResult(text="ok")]
    loop = _loop(_ScriptedProvider(script), tmp_path)
    result = asyncio.run(loop.arun_turn("add one line to log.txt"))
    assert result.stop_reason == "completed"
    assert (tmp_path / "log.txt").read_text() == "line\n"


@pytest.mark.parametrize("streaming", [False, True])
def test_the_harness_runs_an_unchanged_script_once(tmp_path: Path, streaming: bool) -> None:
    _python_or_skip()
    # It changes a file and then fails, so no run of it ever verifies.
    write = _c("w1", "write_file", path="edit.py", content=_APPEND + "raise SystemExit(2)\n")
    script = [LLMResult(tool_calls=[write]), LLMResult(text="done")]
    loop = _loop(_ScriptedProvider(script), tmp_path)
    if streaming:
        events = _drain_stream(loop, "make edit.py")
        reason = next(e for e in events if isinstance(e, AgentDone)).stop_reason
    else:
        reason = asyncio.run(loop.arun_turn("make edit.py")).stop_reason
    assert reason == "recipe_stalled"
    assert (tmp_path / "log.txt").read_text() == "line\n"
    nudges = [m for m in loop.session.messages if "edit.py may have run" in (m.text or "")]
    assert len(nudges) == 1  # then the model is asked, once


@pytest.mark.parametrize("streaming", [False, True])
def test_the_harness_runs_an_older_script_that_never_ran(tmp_path: Path, streaming: bool) -> None:
    run = _python_or_skip()
    # b.py, the newer one, ran without proof. That must not leave a.py unrun.
    writes = [
        _c(name, "write_file", path=f"{name}.py", content=_APPEND.replace("log.txt", f"{name}.txt"))
        for name in ("a", "b")
    ]
    run_b = run.replace("edit.py", "b.py")
    script = [
        LLMResult(tool_calls=writes),
        LLMResult(tool_calls=[_c("r1", "bash", command=f"{run_b}\necho done")]),
        LLMResult(text="done"),
    ]
    loop = _loop(_ScriptedProvider(script), tmp_path)
    if streaming:
        _drain_stream(loop, "make both")
    else:
        asyncio.run(loop.arun_turn("make both"))
    assert (tmp_path / "a.txt").read_text() == "line\n"
    assert (tmp_path / "b.txt").read_text() == "line\n"


_HERE_DOCUMENTS = [
    "bash <<'E'\n{run}\nE",
    "sh -s <<-E\n\t{run}\n\tE",
    "cat <<'E' | bash\n{run}\nE",
    "cat <<'E' | tee c.txt | bash\n{run}\nE",
    "bash /dev/stdin <<'E'\n{run}\nE",
]


@pytest.mark.parametrize("command", _HERE_DOCUMENTS)
@pytest.mark.parametrize("streaming", [False, True])
def test_a_script_that_a_here_document_ran_is_not_run_again(
    tmp_path: Path, streaming: bool, command: str
) -> None:
    run = _python_or_skip()
    write = _c("w1", "write_file", path="edit.py", content=_APPEND)
    ran = _c("r1", "bash", command=command.format(run=run))
    reason, said = _play(tmp_path, streaming, write, ran)
    assert (tmp_path / "log.txt").read_text() == "line\n"
    assert reason == "completed"  # its exit status is the command's (ADR-0460)
    assert said == []


@pytest.mark.parametrize("command", _HERE_DOCUMENTS)
@pytest.mark.parametrize("streaming", [False, True])
def test_a_script_whose_end_a_here_document_hides_is_asked_about(
    tmp_path: Path, streaming: bool, command: str
) -> None:
    run = _python_or_skip()
    write = _c("w1", "write_file", path="edit.py", content=_APPEND)
    ran = _c("r1", "bash", command=command.format(run=f"{run}\necho done"))
    reason, said = _play(tmp_path, streaming, write, ran)
    assert (tmp_path / "log.txt").read_text() == "line\n"
    assert reason == "recipe_stalled"
    assert not any("I ran the file" in text for text in said)
    # Asked once, as one that may have run. "Run it now" alone would have the model run it twice.
    assert len(said) == 1
    assert "edit.py may have run" in said[0]
    assert "only if a second run is safe" in said[0]
    assert "have not run it" not in said[0]


@pytest.mark.parametrize("streaming", [False, True])
def test_a_script_rewritten_after_its_run_gets_a_run_from_the_harness(
    tmp_path: Path, streaming: bool
) -> None:
    """What the model ran was the old text, by the rule before ADR-0455 too."""
    run = _python_or_skip()
    write = _c("w1", "write_file", path="edit.py", content=_APPEND)
    ran = _c("r1", "bash", command=run)
    rewrite = _c("w2", "write_file", path="edit.py", content=_APPEND.replace("line", "new"))
    reason, _ = _play(tmp_path, streaming, write, ran, rewrite)
    assert reason == "completed"
    assert (tmp_path / "log.txt").read_text() == "line\nnew\n"


def test_the_harness_runs_no_script_that_it_did_not_run_before_adr_0455() -> None:
    """It runs the newest script that the older rule did not count, and none behind it."""
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, "touch a.py")
    _observe(cursor, "touch b.py")
    assert cursor.unrun_target() == "b.py"
    _observe(cursor, "true\npython3 b.py\necho done")  # that rule saw no run here
    assert cursor.already_ran("b.py")
    assert cursor.unrun_target() is None  # b.py had its turn, and a.py had none before b.py
    assert "b.py may have run" in cursor.nudge()
    assert "run it now" in cursor.nudge()  # so the model is asked for a.py
    assert cursor.unrun_target() is None


@pytest.mark.parametrize("command", ["uv run pytest", "npm test"])
def test_a_suite_in_the_background_leaves_the_harness_no_run(command: str) -> None:
    cursor = _in_background(command, [("completed", 1, "1 failed")])
    assert cursor.needs_verification() is True  # it is red
    assert cursor.unrun_target() is None  # but it may have run the script
    _observe(cursor, "echo > edit.py")
    assert cursor.unrun_target() == "edit.py"  # a new text has not run


def _play(tmp_path: Path, streaming: bool, *calls: Any) -> tuple[str | None, list[str]]:
    """One turn of these calls: how it ended, and what the harness said in it."""
    script = [*(LLMResult(tool_calls=[call]) for call in calls), LLMResult(text="done")]
    loop = _loop(_ScriptedProvider(script), tmp_path)
    if streaming:
        events = _drain_stream(loop, "make edit.py")
        reason = next(e for e in events if isinstance(e, AgentDone)).stop_reason
    else:
        reason = asyncio.run(loop.arun_turn("make edit.py")).stop_reason
    said = [m.text or "" for m in loop.session.messages if "[harness]" in (m.text or "")]
    return reason, said


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("first", ["python3 sub/edit.py", "/nosuch/python3 edit.py"])
def test_an_attempt_that_provably_never_started_leaves_the_harness_its_run(
    tmp_path: Path, first: str, streaming: bool
) -> None:
    if shutil.which("python3") is None or os.name == "nt":
        pytest.skip("needs python3 and a POSIX shell")
    write = _c("w1", "write_file", path="edit.py", content=_APPEND)
    reason, _ = _play(tmp_path, streaming, write, _c("r1", "bash", command=first))
    assert reason == "completed"
    assert (tmp_path / "log.txt").read_text() == "line\n"


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("first", "stands"),
    [
        ("cd nosuch && python3 edit.py", "ended with exit code 1"),
        ("cd / && python3 edit.py", "ended with exit code 2"),
        ("/nosuch/python3 edit.py | tail -3", "ended with exit code 0"),
        ("/nosuch/python3 edit.py || true", "ended with exit code 0"),
        ("/nosuch/python3 edit.py\necho done", "ended with exit code 0"),
    ],
)
def test_an_attempt_that_may_have_run_is_the_models_to_repeat(
    tmp_path: Path, first: str, stands: str, streaming: bool
) -> None:
    if shutil.which("python3") is None or os.name == "nt":
        pytest.skip("needs python3 and a POSIX shell")
    write = _c("w1", "write_file", path="edit.py", content=_APPEND)
    reason, said = _play(tmp_path, streaming, write, _c("r1", "bash", command=first))
    assert reason == "recipe_stalled"
    assert not (tmp_path / "log.txt").exists()
    assert len(said) == 1  # asked once, and shown the command and how it ended
    assert first.split("\n")[0] in said[0]
    assert stands in said[0]


_SH = "/usr/bin/bash: line 1: "


@pytest.mark.parametrize(
    ("command", "output", "code", "found", "proven"),
    [
        ("py edit.py", _SH + "py: command not found", 127, False, True),
        ("touch x\npy edit.py", _SH + "py: command not found", 127, False, True),
        ("py edit.py", "/bin/sh: 1: py: not found", 127, False, True),
        ("/no/py edit.py", _SH + "/no/py: No such file or directory", 127, False, True),
        # Each of these leaves a doubt.
        ("py edit.py", _SH + "py: command not found", 127, True, False),  # py is there
        ("py edit.py", _SH + "py: command not found", 1, False, False),
        ("py edit.py", _SH + "node: command not found", 127, False, False),
        ("bin/py edit.py", _SH + "bin/py: No such file or directory", 127, False, False),
        ("py edit.py | nosuch", _SH + "py: command not found", 127, False, False),
        ("py edit.py || nosuch", _SH + "py: command not found", 127, False, False),
        ("py edit.py & nosuch", _SH + "py: command not found", 127, False, False),
        ("py edit.py\nnosuch", _SH + "py: command not found", 127, False, False),
        ("py edit.py; bash edit.py", _SH + "py: command not found", 127, False, False),
        ("X=1 py edit.py", _SH + "py: command not found", 127, False, False),
        ("cd / && py edit.py", "/usr/bin/python3: can't open file '//edit.py'", 2, False, False),
        ("py -m pkg.edit", "/usr/bin/python3: No module named pkg.edit", 1, False, False),
        ('& "py" "edit.py"', "py: The term 'py' is not recognized as a name", 1, False, False),
    ],
)
@pytest.mark.parametrize("background", [False, True])
def test_only_a_program_that_is_not_there_proves_that_nothing_started(
    command: str,
    output: str,
    code: int,
    found: bool,
    proven: bool,
    background: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "zakcode.agent.recipe.shutil.which", lambda name: name if found or name == "bash" else None
    )
    if background:
        cursor = _in_background(command, [("completed", code, output)])
    else:
        cursor = RecipeCursor(enabled=True)
        _observe(cursor, "touch edit.py")
        _observe(cursor, command, is_error=True, output=output, exit_code=code)
    assert cursor.needs_verification() is True
    assert cursor.already_ran("edit.py") is not proven
    assert cursor.unrun_target() == ("edit.py" if proven else None)


def test_a_pipe_hides_a_start_only_when_something_was_not_found() -> None:
    for command in ("python3 edit.py | tail -3", "python3 edit.py || true"):
        for output, asked in (("fine", False), (_SH + "python3: command not found", True)):
            cursor = RecipeCursor(enabled=True)
            _observe(cursor, "touch edit.py")
            _observe(cursor, command, output=output)
            assert cursor.needs_verification() is asked
            assert cursor.unrun_target() is None


@pytest.mark.parametrize(
    "command",
    [
        "MODE=x python3 edit.py",
        "timeout 60 python3 edit.py",
        "env MODE=x timeout 60 ./edit.py",
        "nohup python3 edit.py > out.log 2>&1 &",
    ],
)
def test_a_run_behind_a_prefix_counts_like_one_without(command: str) -> None:
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, "touch edit.py")
    _observe(cursor, command)
    assert cursor.needs_verification() is False


@pytest.mark.parametrize(
    "command",
    [
        "timeout -k 5 60 python3 edit.py",
        "bash -c 'python3 edit.py'",
        "test -f edit.py && python3 edit.py",
        "for i in 1; do python3 edit.py; done",
        "echo $(python3 edit.py)",
        "echo `python3 edit.py`",
        "cat edit.py | bash",
        "unknown-tool --file=./edit.py",
    ],
)
def test_a_command_that_may_run_the_script_takes_the_harness_its_run(command: str) -> None:
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, "touch edit.py")
    _observe(cursor, command)
    assert cursor.unrun_target() is None


@pytest.mark.parametrize(
    "command",
    [
        "cat edit.py",
        "chmod +x edit.py && ls -l edit.py",
        "grep line edit.py | head -3",
        "echo 'python3 edit.py'",
        "python3 other.py",
        "python3 old-edit.py; ./edit.py.bak",
    ],
)
def test_a_command_that_only_names_the_script_leaves_the_harness_its_run(command: str) -> None:
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, "touch edit.py")
    _observe(cursor, command)
    assert cursor.unrun_target() == "edit.py"


@pytest.mark.parametrize(
    ("command", "output"),
    [
        # The second attempt did start.
        ("py edit.py || python3 edit.py", _SH + "py: command not found\nTraceback"),
        ("python3 sub/edit.py; python3 edit.py", "python3: can't open file 'sub/edit.py': [Errno"),
        # The script itself reports a missing file or command.
        ("python3 edit.py", "FileNotFoundError: [Errno 2] No such file or directory: 'edit.py'"),
        ("python3 edit.py", "/bin/sh: 1: nopy: not found"),
        ("cd sub && python3 edit.py", "edit.py: line 2: cd: nosuch: No such file or directory"),
        ("cd sub && python3 edit.py", "bash: line 1: cd: nosuch: No such file or directory"),
        ("python3 edit.py", "/usr/bin/python3: No module named edit"),
        ("python3 edit.py && cd build", _SH + "cd: build: No such file or directory"),
    ],
)
def test_a_failure_of_the_script_itself_is_a_run(command: str, output: str) -> None:
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, "touch edit.py")
    _observe(cursor, command, is_error=True, output=output)
    assert cursor.already_ran("edit.py") is True


#: What a script that starts another program can print, word for word what the shell or the
#: interpreter says of a script it could not start.
_CHILD_LINES = [
    "bash: line 1: python3: command not found",
    "/usr/bin/python3: can't open file '/w/tools/edit.py': [Errno 2] No such file or directory",
    "bash: line 1: cd: app: No such file or directory",
]


@pytest.mark.parametrize("output", _CHILD_LINES)
@pytest.mark.parametrize("background", [False, True])
def test_a_command_that_succeeded_did_run_its_script(output: str, background: bool) -> None:
    command = "cd app && python3 edit.py"
    if background:
        cursor = _in_background(command, [("completed", 0, output)])
    else:
        cursor = RecipeCursor(enabled=True)
        _observe(cursor, "touch edit.py")
        _observe(cursor, command, output=output)
    assert cursor.needs_verification() is False
    assert cursor.already_ran("edit.py") is True


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "command",
    [
        "python3 edit.py",  # it fails and passes on its child's exit code, 127
        "python3 edit.py | tail -3",
        "python3 edit.py || true",
        "python3 edit.py\necho done",
        "cd . && python3 edit.py",
        "timeout 60 python3 edit.py",
        "python3 edit.py && cd .nosuch",
        "python3 edit.py && cd .nosuch && ls || true",
    ],
)
@pytest.mark.parametrize(
    "child",
    [
        "['/bin/bash', '-c', 'PATH=/nonexistent; python3 -V']",
        "['/bin/bash', '-c', 'cd .nosuch']",
        "[sys.executable, 'tools/edit.py']",
        "[sys.executable, '-m', 'pkg.edit']",
        "[sys.executable, '-V']",  # and one whose child is fine
    ],
)
def test_a_child_with_the_shells_words_never_gets_the_script_run_twice(
    tmp_path: Path, command: str, child: str, streaming: bool
) -> None:
    if shutil.which("python3") is None or os.name == "nt":
        pytest.skip("needs python3 and a POSIX shell")
    log = tmp_path / "log.txt"
    source = "import sys\nfrom subprocess import run\n"
    source += f"open({str(log)!r}, 'a').write('line\\n')\nsys.exit(run({child}).returncode)\n"
    write = _c("w1", "write_file", path="edit.py", content=source)
    reason, said = _play(tmp_path, streaming, write, _c("r1", "bash", command=command))
    assert log.read_text() == "line\n"
    if reason != "completed":
        assert len(said) == 1
        assert "edit.py may have run" in said[0]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("path", "tail", "command"),
    [
        # The script's own children complain in the shell's and the interpreter's words.
        ("app/edit.py", "run(['bash', '-c', 'cd app'])", "cd app && python3 edit.py"),
        ("edit.py", "run(['bash', '-c', 'PATH=/nonexistent python3 -V'])", "python3 edit.py"),
        ("edit.py", "run([sys.executable, 'tools/edit.py'])", "python3 edit.py"),
        ("edit.py", "run([sys.executable, '-m', 'edit'], cwd='/')", "python3 edit.py"),
    ],
)
def test_a_script_that_ran_is_not_taken_for_one_that_never_started(
    tmp_path: Path, path: str, tail: str, command: str, streaming: bool
) -> None:
    if shutil.which("python3") is None or os.name == "nt":
        pytest.skip("needs python3 and a POSIX shell")
    log = tmp_path / "log.txt"
    source = "import sys\nfrom subprocess import run\n"
    source += f"open({str(log)!r}, 'a').write('line\\n')\n{tail}\n"
    script = [
        LLMResult(tool_calls=[_c("w1", "write_file", path=path, content=source)]),
        LLMResult(tool_calls=[_c("r1", "bash", command=command)]),
        LLMResult(text="done"),
    ]
    loop = _loop(_ScriptedProvider(script), tmp_path)
    if streaming:
        events = _drain_stream(loop, "make it")
        reason = next(e for e in events if isinstance(e, AgentDone)).stop_reason
    else:
        reason = asyncio.run(loop.arun_turn("make it")).stop_reason
    assert reason == "completed"
    assert log.read_text() == "line\n"


def test_a_timed_out_run_is_a_run_and_a_refused_call_is_not() -> None:
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, "touch edit.py")
    call = _c("x", "bash", command="python3 edit.py")
    cursor.observe([call], [_r("x", is_error=True, output="denied")])
    assert cursor.already_ran("edit.py") is False
    broke_off = _r("x", is_error=True, output="Failed to run command: broken pipe")
    broke_off.data = {"command": "python3 edit.py"}
    cursor.observe([call], [broke_off])
    assert cursor.already_ran("edit.py") is True
    _observe(cursor, "echo > edit.py")
    timed_out = _r("x", is_error=True, output="Command timed out after 120s")
    timed_out.data = {"command": "python3 edit.py", "timed_out": True}
    cursor.observe([call], [timed_out])
    assert cursor.already_ran("edit.py") is True


def test_a_script_that_ran_is_asked_about_once_until_it_runs_again() -> None:
    cursor = RecipeCursor(enabled=True)
    _observe(cursor, "touch edit.py")
    _observe(cursor, "python3 edit.py\necho done")
    assert cursor.can_nudge() is True
    cursor.nudge()
    assert cursor.can_nudge() is False
    _observe(cursor, "python3 edit.py\necho done")
    assert cursor.can_nudge() is True
    cursor.nudge()
    _observe(cursor, "echo > edit.py")
    assert cursor.can_nudge() is True  # a new text has a question of its own
    _observe(cursor, "touch other.py")
    assert cursor.can_nudge() is True
    assert "other.py" in cursor.nudge()


_TASK = "012345678"


def _in_background(command: str, seen: list[Any], **kw: Any) -> RecipeCursor:
    """A cursor whose turn wrote edit.py and sent ``command`` to the background. ``seen`` holds
    what the task table says of it: (status, exit code, output), or None for a task it lacks."""
    cursor = RecipeCursor(enabled=True, background_run=lambda task_id: seen[-1], **kw)
    _observe(cursor, "touch edit.py")
    _observe(cursor, command, background=True, task_id=_TASK, exit_code=None)
    return cursor


@pytest.mark.parametrize("command", ["python3 edit.py", "uv run pytest"])
@pytest.mark.parametrize(
    ("seen", "holds"),
    [
        (("running", None, ""), False),
        (("completed", 0, ""), False),
        (("completed", 2, ""), True),
        # Stopped by the model, or gone without a trace: neither says that the script failed.
        (("killed", 143, ""), False),
        (("killed", None, ""), False),
        (("lost", None, ""), False),
        (None, False),
    ],
)
def test_a_background_run_is_judged_when_the_turn_wants_to_end(
    command: str, seen: Any, holds: bool
) -> None:
    cursor = _in_background(command, [seen])
    assert cursor.needs_verification() is holds
    assert cursor.needs_verification() is holds  # asking twice changes nothing


def test_a_run_that_was_alive_is_judged_again_once_it_ended() -> None:
    seen: list[Any] = [("running", None, "")]
    cursor = _in_background("python3 edit.py", seen)
    assert cursor.needs_verification() is False
    seen.append(("completed", 2, "Traceback"))
    assert cursor.needs_verification() is True
    assert cursor.unrun_target() is None  # it ran: the harness does not run it again
    message = cursor.nudge()
    assert "edit.py may have run" in message
    assert "`python3 edit.py`, and it ended with exit code 2" in message
    assert cursor.can_nudge() is False


def test_a_live_run_holds_no_other_script_back() -> None:
    cursor = _in_background("python3 edit.py", [("running", None, "")])
    _observe(cursor, "touch other.py")
    assert cursor.needs_verification() is True
    assert cursor.unrun_target() == "other.py"
    assert "other.py" in cursor.nudge()


def test_a_background_run_says_nothing_of_a_script_written_after_it_started() -> None:
    for seen in (("running", None, ""), ("completed", 0, "")):
        for command in ("python3 edit.py", "uv run pytest"):
            cursor = _in_background(command, [seen])
            _observe(cursor, "sed -i s/a/b/ edit.py")
            assert cursor.needs_verification() is True


def test_a_background_attempt_that_never_started_does_not_hide_an_earlier_run() -> None:
    output = "/usr/bin/bash: line 1: /nosuch/python3: No such file or directory"
    cursor = RecipeCursor(enabled=True, background_run=lambda _: ("completed", 127, output))
    _observe(cursor, "touch edit.py")
    _observe(cursor, "python3 edit.py", is_error=True, output="Traceback")
    command = "/nosuch/python3 edit.py"
    _observe(cursor, command, background=True, task_id=_TASK, exit_code=None)
    assert cursor.needs_verification() is True
    assert cursor.unrun_target() is None


def test_a_background_run_must_print_a_demanded_output() -> None:
    seen: list[Any] = [("running", None, "starting")]
    cursor = _in_background("python3 edit.py", seen, acceptance="ready")
    assert cursor.needs_verification() is True
    seen.append(("running", None, "starting\nready"))
    assert cursor.needs_verification() is False


_SERVER = "import time\nopen('up.txt', 'a').write('up\\n')\ntime.sleep(60)\n"


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("source", "call", "reason"),
    [
        # A server left running, and one that was moved to the background at its timeout.
        (_SERVER, {"run_in_background": True}, "completed"),
        (_SERVER, {"timeout": 1}, "completed"),
        ("open('up.txt', 'a').write('up\\n')\n", {"run_in_background": True}, "completed"),
        (
            "open('up.txt', 'a').write('up\\n')\nraise SystemExit(2)\n",
            {"run_in_background": True},
            "recipe_stalled",
        ),
    ],
)
def test_a_turn_with_a_background_run_ends_as_the_run_stands(
    tmp_path: Path, source: str, call: dict[str, Any], reason: str, streaming: bool
) -> None:
    run = _python_or_skip()
    wait = "until [ -s up.txt ]; do sleep 0.05; done; sleep 0.5"
    script = [
        LLMResult(tool_calls=[_c("w1", "write_file", path="edit.py", content=source)]),
        LLMResult(tool_calls=[_c("r1", "bash", command=run, **call)]),
        LLMResult(tool_calls=[_c("r2", "bash", command=wait)]),
        LLMResult(text="done"),
    ]
    loop = _loop(_ScriptedProvider(script), tmp_path)
    try:
        if streaming:
            events = _drain_stream(loop, "make edit.py")
            ended = next(e for e in events if isinstance(e, AgentDone)).stop_reason
        else:
            ended = asyncio.run(loop.arun_turn("make edit.py")).stop_reason
        assert ended == reason
        assert (tmp_path / "up.txt").read_text() == "up\n"  # nobody ran it a second time
        asked = [m for m in loop.session.messages if "edit.py may have run" in (m.text or "")]
        assert len(asked) == (0 if reason == "completed" else 1)
    finally:
        asyncio.run(loop.background_tasks.kill_all())


def test_the_model_can_verify_a_script_that_needs_arguments(tmp_path: Path) -> None:
    run = _python_or_skip()
    source = "import sys\nsys.exit(0 if sys.argv[1:] else 'a name is required')\n"
    script = [
        LLMResult(tool_calls=[_c("w1", "write_file", path="edit.py", content=source)]),
        LLMResult(text="done"),  # the harness runs it without arguments: refused
        LLMResult(text="done"),  # so the model is asked
        LLMResult(tool_calls=[_c("r1", "bash", command=f"{run} name")]),
        LLMResult(text="done"),
    ]
    loop = _loop(_ScriptedProvider(script), tmp_path)
    result = asyncio.run(loop.arun_turn("make edit.py"))
    assert result.stop_reason == "completed"
    ran = [m for m in loop.session.messages if "[harness] I ran" in (m.text or "")]
    assert len(ran) == 1


def _asked(command: str, **kw: Any) -> RecipeCursor:
    """A cursor that wrote edit.py, saw this command and has asked the model about it."""
    cursor = RecipeCursor(enabled=True, acceptance=kw.pop("acceptance", None))
    _observe(cursor, "touch edit.py")
    _observe(cursor, command, **kw)
    assert cursor.needs_verification() is True
    cursor.nudge()
    return cursor


@pytest.mark.parametrize(
    ("reply", "settled"),
    [
        ("edit.py worked: yes, log.txt has the line", True),
        ("I looked.\n\n- **`edit.py` worked:** yes, `log.txt` has the line", True),
        ("`./sub/edit.py` worked. Yes: it printed 3", True),
        ("edit.py worked：yes，输出了 3", True),
        ("```\nprint(3)\n```\nedit.py worked: yes, it printed 3", True),
        ("> a quotation\n\nedit.py worked: yes, it printed 3", True),
        # It says that the script did not work, or leaves it open.
        ("edit.py worked: no, it raised KeyError: 'name'", False),
        ("edit.py worked: not verified", False),
        ("edit.py worked: it did not", False),
        ("edit.py worked: nein", False),
        ("edit.py worked: ?", False),
        ("edit.py worked: yesterday it did", False),
        ("edit.py did not work: yes, it printed an error", False),
        # It says yes, and then opens by naming an error.
        ("edit.py worked: yes, it raised KeyError", False),
        ("edit.py worked: yes, but it ended with an error", False),
        ("edit.py worked: yes, Traceback (most recent call last)", False),
        ("edit.py worked: yes, exit code 1", False),
        ("edit.py worked: yes. It crashed after the first row", False),
        ("edit.py worked: yes, the script ran but failed with exit status 2", False),
        # It says yes, and names no error where its words open.
        ("edit.py worked: yes, no error", True),
        ("edit.py worked: yes, it printed 3 and handles a KeyError", True),
        ("edit.py worked: yes, exit code 0", True),
        ("edit.py worked: yes, errors.log is empty", True),
        ("edit.py worked: yes, 0 failed", True),
        ("edit.py worked: yes, it raised no errors", True),
        ("edit.py worked: yes, it raised the price to 10", True),
        ("edit.py worked: yes, it exited successfully", True),
        # Quoted, from a file or a page say, or the question's own words.
        ("log.txt says:\n```\nedit.py worked: yes, 3\n```\nI did not check.", False),
        ("~~~text\nedit.py worked: yes, 3", False),
        ("````\n```\nedit.py worked: yes, 3\n````", False),
        ("```\n~~~\nedit.py worked: yes, 3\n```", False),
        ("The page says:\n\n    edit.py worked: yes, 3", False),
        ("The page says:\n\n\tedit.py worked: yes, 3", False),
        ("The page says\n> edit.py worked: yes, 3", False),
        ("The page says\n> this:\nedit.py worked: yes, 3", False),
        ("The note reads 'edit.py worked: yes, 3'", False),
        ("<!--\nedit.py worked: yes, 3\n-->\nI did not check.", False),
        ("<think>\nedit.py worked: yes, 3\n</think>\nIt failed.", False),
        ("You ask for\n`edit.py worked: yes, ` and then what shows it.", False),
        # A reply that does not answer, says no more than that, or speaks of another script.
        ("Everything is done.", False),
        ("The script worked: yes, it printed 3", False),
        ("edit.py worked: it printed 3", False),
        ("edit.py worked: yes", False),
        ("edit.py worked", False),
        ("I cannot say whether edit.py worked: yes, it printed", False),
        ("old-edit.py worked: yes, it printed 3", False),
        ("", False),
    ],
)
def test_an_answer_settles_a_script_only_in_the_form_the_question_names(
    reply: str, settled: bool
) -> None:
    cursor = _asked("python3 edit.py; echo done", exit_code=0)
    cursor.take_answer(reply)
    assert cursor.needs_verification() is not settled


def test_an_answer_does_not_settle_what_failed_or_must_print_or_was_not_asked() -> None:
    answer = "edit.py worked: yes, it printed 3"
    failed = _asked("python3 edit.py", is_error=True, exit_code=2)
    must_print = _asked("python3 edit.py; echo done", exit_code=0, acceptance="42")
    unasked = RecipeCursor(enabled=True)
    _observe(unasked, "touch edit.py")
    _observe(unasked, "python3 edit.py; echo done", exit_code=0)
    rewritten = _asked("python3 edit.py; echo done", exit_code=0)
    _observe(rewritten, "echo > edit.py")
    for cursor in (failed, must_print, unasked, rewritten):
        cursor.take_answer(answer)
        assert cursor.needs_verification() is True


@pytest.mark.parametrize(
    ("then", "settled"),
    [
        # These end well and may not have run the script, so its failure stands.
        ("mypy edit.py", False),
        ("python3 -m mypy edit.py; echo done", False),
        ("find . -name edit.py", False),
        ("python3 -c \"import ast; ast.parse(open('edit.py').read())\"", False),
        ("for i in 1; do ./edit.py; done", False),
        ("python3 edit.py; echo done", False),
        # Each of these only LOOKS at the script (a compiler, a type checker, a syntax check),
        # runs a snippet that ignores its name, or stands behind `true ||`, where nothing runs:
        # the script has not run, so its failure stands.
        ("python3 -m py_compile edit.py", False),
        ("bash -n edit.py", False),
        ("python3 -m mypy edit.py", False),
        ("true || ./edit.py", False),
        ("python3 -m compileall edit.py", False),
        ("python3 -c 'print(1)' edit.py", False),
        # Other spellings of the same: the module or the snippet glued to its flag, and behind
        # other flags; `n` among other letters, and `-o noexec`.
        ("python3 -mpy_compile edit.py", False),
        ("python3 -Bmpy_compile edit.py", False),
        ("python3 -W ignore -m py_compile edit.py", False),
        ("python3 -c'print(1)' edit.py", False),
        ("bash -nx edit.py", False),
        ("bash -xn edit.py", False),
        ("bash -o noexec edit.py", False),
        ("true ||\n./edit.py", False),
        # The first proves it; the second writes it anew before a run that may be one.
        ("python3 edit.py", True),
        ("echo > edit.py\nfor i in 1; do ./edit.py; done", True),
        # A `-c` or `-m` behind the script's name is the script's own argument, and a `-m`
        # module that runs the file (coverage, cProfile, trace, pdb) runs it. So does what
        # follows `|| exit 1`, `|| echo` or `false ||`.
        ("cd . || exit 1; python3 edit.py", True),
        ("[ -f edit.py ] || echo missing; python3 edit.py", True),
        ("false || ./edit.py", True),
        ("sudo -n true || ./edit.py", True),
        ("true || ./edit.py && python3 edit.py", True),
        ("python3 edit.py -c config.yaml", True),
        ("python3 edit.py -m fast", True),
        ("python3 -m coverage run edit.py", True),
        ("python3 -m cProfile edit.py", True),
        ("python3 -m trace -t edit.py", True),
        ("python3 -m pdb -c c edit.py", True),
    ],
)
@pytest.mark.parametrize("background", [False, True])
def test_a_failure_stands_until_a_run_proves_the_script_or_it_is_written_anew(
    then: str, settled: bool, background: bool
) -> None:
    if background:
        cursor = _in_background("python3 edit.py", [("completed", 2, "")])
        assert cursor.needs_verification() is True
    else:
        cursor = _asked("python3 edit.py", is_error=True, exit_code=2)
    _observe(cursor, then, exit_code=0)
    if cursor.needs_verification():
        cursor.nudge()
    cursor.take_answer("edit.py worked: yes, it printed 3")
    assert cursor.needs_verification() is not settled


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "then",
    [
        "{python} -m py_compile edit.py",
        "bash -n edit.py",
        "{python} -m mypy edit.py",
        "true || ./edit.py",
        "{python} -m compileall edit.py",
        "{python} -c 'print(1)' edit.py",
    ],
)
def test_a_turn_does_not_end_completed_on_a_look_at_a_script_that_failed(
    tmp_path: Path, then: str, streaming: bool
) -> None:
    """The script fails. The command after it ends well and runs nothing of it."""
    if os.name == "nt":
        pytest.skip("needs a POSIX shell")
    python = f'"{sys.executable}"'
    script = [
        LLMResult(tool_calls=[_c("w1", "write_file", path="edit.py", content="assert 0\n")]),
        LLMResult(tool_calls=[_c("r1", "bash", command=f"{python} edit.py")]),
        LLMResult(tool_calls=[_c("r2", "bash", command=then.format(python=python))]),
        LLMResult(text="done"),
    ]
    loop = _loop(_ScriptedProvider(script), tmp_path)
    if streaming:
        events = _drain_stream(loop, "make edit.py")
        ended = next(e for e in events if isinstance(e, AgentDone)).stop_reason
    else:
        ended = asyncio.run(loop.arun_turn("make edit.py")).stop_reason
    blocks = [b for m in loop.session.messages for b in m.blocks]
    failed = [b.is_error for b in blocks if isinstance(b, ToolResultBlock)]
    assert failed[:3] == [False, True, False]  # written, the run failed, the look ended well
    assert ended == "recipe_stalled"


@pytest.mark.parametrize(("code", "settled"), [(0, True), (None, False)])
def test_an_answer_needs_an_ending_that_is_known(code: int | None, settled: bool) -> None:
    cursor = _asked("python3 edit.py; echo done", exit_code=code)
    cursor.take_answer("edit.py worked: yes, it printed 3")
    assert cursor.needs_verification() is not settled


def test_an_answer_settles_a_script_that_only_the_older_rule_saw_run() -> None:
    cursor = _asked("python3 gen.py <<'E'\npython3 edit.py\nE", exit_code=0)
    cursor.take_answer("edit.py worked: yes, it printed 3")
    assert cursor.needs_verification() is False


def test_the_question_names_the_answer_only_where_it_can_count() -> None:
    form = "`edit.py worked: yes, `"
    for code, named in ((0, True), (2, False)):
        cursor = RecipeCursor(enabled=True)
        _observe(cursor, "touch edit.py")
        _observe(cursor, "python3 edit.py; echo done", is_error=code != 0, exit_code=code)
        assert (form in cursor.nudge()) is named


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ("I did not run it again.\nedit.py worked: yes, log.txt has one line", "completed"),
        ("edit.py worked: no, it raised an error", "recipe_stalled"),
        ("edit.py worked: yes, it raised KeyError", "recipe_stalled"),
        ("done", "recipe_stalled"),
    ],
)
def test_a_turn_whose_question_was_answered_ends_completed(
    tmp_path: Path, answer: str, reason: str, streaming: bool
) -> None:
    if shutil.which("python3") is None or os.name == "nt":
        pytest.skip("needs python3 and a POSIX shell")
    script = [
        LLMResult(tool_calls=[_c("w1", "write_file", path="edit.py", content=_APPEND)]),
        LLMResult(tool_calls=[_c("r1", "bash", command="python3 edit.py; echo done")]),
        LLMResult(text="done"),
        LLMResult(text=answer),
    ]
    provider = _ScriptedProvider(script)
    loop = _loop(provider, tmp_path)
    if streaming:
        events = _drain_stream(loop, "make edit.py")
        ended = next(e for e in events if isinstance(e, AgentDone)).stop_reason
    else:
        ended = asyncio.run(loop.arun_turn("make edit.py")).stop_reason
    assert ended == reason
    assert provider.calls == 4  # asked once
    assert (tmp_path / "log.txt").read_text() == "line\n"


@pytest.mark.parametrize("streaming", [False, True])
def test_only_the_models_own_reply_can_answer(tmp_path: Path, streaming: bool) -> None:
    """Only the reply that wants to end the turn is read: not the person's message, a command, its
    output, a file, or words beside a tool call."""
    if shutil.which("python3") is None or os.name == "nt":
        pytest.skip("needs python3 and a POSIX shell")
    line = "edit.py worked: yes, 3"
    (tmp_path / "page.txt").write_text(f"{line}\n")
    script = [
        LLMResult(tool_calls=[_c("w1", "write_file", path="edit.py", content=_APPEND)]),
        LLMResult(tool_calls=[_c("r1", "bash", command=f"python3 edit.py; echo '{line}'")]),
        LLMResult(text="done"),
        LLMResult(tool_calls=[_c("r2", "bash", command="cat page.txt")], text=line),
        LLMResult(tool_calls=[_c("r3", "read_file", path="page.txt")], thinking=line),
        LLMResult(text="done"),
    ]
    loop = _loop(_ScriptedProvider(script), tmp_path)
    if streaming:
        events = _drain_stream(loop, f"make edit.py\n{line}")
        ended = next(e for e in events if isinstance(e, AgentDone)).stop_reason
    else:
        ended = asyncio.run(loop.arun_turn(f"make edit.py\n{line}")).stop_reason
    results = [getattr(b, "output", "") for m in loop.session.messages for b in m.blocks]
    assert sum(line in output for output in results) == 3  # it was there to be read
    assert ended == "recipe_stalled"
