"""Self-restart on update (ADR-0034): the install probe, the idle-only mux door, the exec.

Field incident 2026-08-26: `zakcode update` landed while a chat sat idle, printed
"running chat sessions keep the old build until restarted", and the chat kept running the
old build for the rest of the evening — the next turn collapsed on code that had already
been fixed. These tests pin the three pieces: the install-marker comparison (keyed on the
reinstall, never on a moving dev HEAD), the mux's idle-only ``restart`` kind, and the
handoff that stamps the session for the build that will read it before exec.
"""

from __future__ import annotations

import io
import os
import queue
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rich.console import Console

import zakcode.build_info as bi
import zakcode.cli as cli
from zakcode import _launch_env
from zakcode.cli import _InputMux, _restart_args
from zakcode.session.store import Session, SessionStore

# ── _restart_args (pure) ─────────────────────────────────────────────────────


def test_restart_args_pins_the_session_and_names_the_cli_command() -> None:
    # The inserted name must be a command Typer HAS: the REPL command is ``cli`` (renamed
    # from ``chat`` in #204). This test pinned the old name for a while, so a bare-``zakcode``
    # REPL self-restarted into ``zakcode chat --session …`` — a usage error, not a resume.
    assert _restart_args([], "abc") == ["cli", "--session", "abc"]
    assert _restart_args(["--model", "m"], "abc") == ["cli", "--model", "m", "--session", "abc"]
    assert _restart_args(["cli", "-s", "old", "--model", "m"], "abc") == [
        "cli",
        "--model",
        "m",
        "--session",
        "abc",
    ]
    assert _restart_args(["cli", "--session=old"], "abc") == ["cli", "--session", "abc"]
    assert _restart_args(["cli", "--session", "old", "-w", "/w"], "abc") == [
        "cli",
        "-w",
        "/w",
        "--session",
        "abc",
    ]


def test_restart_args_names_a_command_the_cli_actually_registers() -> None:
    # Positive control for the rename class: whatever ``_restart_args`` inserts must be a
    # registered command name, or the exec'd process dies at argument parsing.
    from typer.main import get_command

    registered = set(get_command(cli.app).commands)  # the click group: names as Typer builds them
    assert "cli" in registered and "chat" not in registered
    assert _restart_args([], "abc")[0] in registered


# ── install_changed (the probe) ──────────────────────────────────────────────


def test_install_changed_keys_on_the_reinstall_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bi, "_RUNNING_IDENTITY", ("aaa", 100.0))
    monkeypatch.setattr(bi, "install_identity", lambda: ("aaa", 100.0))
    assert bi.install_changed() is None
    # A reinstall rewrites direct_url.json: new marker → changed, labels reported.
    monkeypatch.setattr(bi, "install_identity", lambda: ("bbb", 200.0))
    assert bi.install_changed() == ("aaa", "bbb")
    # A dev checkout whose HEAD moved WITHOUT a reinstall is not a new install.
    monkeypatch.setattr(bi, "install_identity", lambda: ("ccc", 100.0))
    assert bi.install_changed() is None


def test_a_git_install_reinstalled_at_the_same_commit_is_not_a_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ADR-0103. Measured 2026-08-29: a `zakcode update` that resolved to the commit already
    # installed moved the marker, and six Bodies restarted into the build they were
    # already running. Same commit, same code — adopt the marker, report nothing.
    monkeypatch.setattr(bi, "_RUNNING_IDENTITY", ("aaa", 100.0))
    monkeypatch.setattr(bi, "install_identity", lambda: ("aaa", 200.0))
    monkeypatch.setattr(
        bi, "_read_direct_url", lambda: {"vcs_info": {"vcs": "git", "commit_id": "a" * 40}}
    )
    assert bi.install_changed() is None
    assert bi._RUNNING_IDENTITY == ("aaa", 200.0)  # adopted, so the probe stays quiet
    assert bi.install_changed() is None
    # A LATER real update from that adopted state still reports normally.
    monkeypatch.setattr(bi, "install_identity", lambda: ("bbb", 300.0))
    assert bi.install_changed() == ("aaa", "bbb")


def test_a_local_path_install_reinstalled_at_the_same_head_still_restarts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Positive control for the rule above: a local-path install's label is a checkout
    # HEAD, and a reinstall at the same HEAD can carry uncommitted edits — marker-only.
    monkeypatch.setattr(bi, "_RUNNING_IDENTITY", ("aaa", 100.0))
    monkeypatch.setattr(bi, "install_identity", lambda: ("aaa", 200.0))
    monkeypatch.setattr(
        bi, "_read_direct_url", lambda: {"dir_info": {}, "url": "file:///src/zak-code"}
    )
    assert bi.install_changed() == ("aaa", "aaa")
    assert bi._RUNNING_IDENTITY == ("aaa", 100.0)


def test_install_changed_is_inert_without_an_installed_distribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bi, "_RUNNING_IDENTITY", ("", None))
    monkeypatch.setattr(bi, "install_identity", lambda: ("x", 5.0))
    assert bi.install_changed() is None
    monkeypatch.setattr(bi, "_RUNNING_IDENTITY", ("aaa", 100.0))
    monkeypatch.setattr(bi, "install_identity", lambda: ("", None))
    assert bi.install_changed() is None


def test_running_build_is_frozen_at_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bi, "_RUNNING_IDENTITY", ("frozen", 1.0))
    monkeypatch.setattr(bi, "install_identity", lambda: ("moved", 2.0))
    assert bi.running_build() == "frozen"


def test_install_identity_labels_a_git_install_by_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        bi, "_read_direct_url", lambda: {"vcs_info": {"vcs": "git", "commit_id": "b" * 40}}
    )
    monkeypatch.setattr(bi, "_install_marker", lambda: 42.0)
    assert bi.install_identity() == ("b" * 12, 42.0)


def test_install_identity_labels_a_local_checkout_by_its_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        bi, "_read_direct_url", lambda: {"dir_info": {}, "url": "file:///opt/somewhere/Zak-Code"}
    )
    monkeypatch.setattr(bi, "_checkout_head", lambda directory: "c" * 12)
    monkeypatch.setattr(bi, "_install_marker", lambda: 43.0)
    assert bi.install_identity() == ("c" * 12, 43.0)


# ── the mux door ─────────────────────────────────────────────────────────────


def test_idle_mux_reports_a_restart_when_the_probe_fires(tmp_path: Path) -> None:
    mux = _InputMux(tmp_path / "say", tmp_path / "stop", keyboard=False, idle_probe=lambda: True)
    mux._idle_probe_every = 0.0
    assert mux.next_input(idle=True) == ("restart", None)


def test_mid_turn_wait_never_consults_the_probe(tmp_path: Path) -> None:
    # A permission prompt is not an idle boundary: the probe must not fire there.
    asked: list[int] = []

    def probe() -> bool:
        asked.append(1)
        return True

    mux = _InputMux(tmp_path / "say", tmp_path / "stop", keyboard=False, idle_probe=probe)
    mux._idle_probe_every = 0.0
    stop = threading.Event()
    threading.Timer(0.5, stop.set).start()
    assert mux.next_input(idle=False, stop=stop) == ("cancelled", None)
    assert asked == []


def test_mux_without_a_probe_keeps_waiting(tmp_path: Path) -> None:
    mux = _InputMux(tmp_path / "say", tmp_path / "stop", keyboard=False)
    stop = threading.Event()
    threading.Timer(0.5, stop.set).start()
    assert mux.next_input(idle=True, stop=stop) == ("cancelled", None)


# ── a turn that ended for the restart ────────────────────────────────────────


#: An agent whose loop set no restart aside as its turn ended.
_NOTHING_SET_ASIDE = SimpleNamespace(loop=SimpleNamespace(restart_boundary=None))
#: One whose Stop hook vetoed the stop with a newer build installed (ADR-0099).
_STOP_HOOK_RESTART = SimpleNamespace(loop=SimpleNamespace(restart_boundary="stop-hook"))


def test_a_turn_that_ended_for_a_restart_restarts_before_any_door(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The loop chose this boundary (ADR-0101). A due wake-up or a background command's exit
    # note waiting at a door must not open one more turn on the build being left behind.
    # With no newer build installed, no other turn end restarts (ADR-0406).
    monkeypatch.setattr(cli, "install_changed", lambda: None)
    mux = _InputMux(tmp_path / "say", tmp_path / "stop", keyboard=False)
    assert cli._restart_now(SimpleNamespace(stop_reason="restart"), mux, _NOTHING_SET_ASIDE)
    assert not cli._restart_now(SimpleNamespace(stop_reason="completed"), mux, _NOTHING_SET_ASIDE)
    assert not cli._restart_now(None, mux, _NOTHING_SET_ASIDE)


def test_a_stop_hook_restart_is_taken_whatever_the_turn_ended_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # ADR-0099: at a vetoed stop the turn keeps its own stop reason, a collapse or not, so
    # what says it ended for a restart is the loop's record of the restart it set aside.
    monkeypatch.setattr(cli, "install_changed", lambda: None)
    mux = _InputMux(tmp_path / "say", tmp_path / "stop", keyboard=False)
    for reason in ("stuck", "completed"):
        done = SimpleNamespace(stop_reason=reason)
        assert cli._restart_now(done, mux, _STOP_HOOK_RESTART) is True, reason
        assert cli._restart_now(done, mux, _NOTHING_SET_ASIDE) is False, reason


def test_a_typed_ahead_line_is_served_before_the_restart(tmp_path: Path) -> None:
    # Only the in-process queue dies with the exec; every other door persists and reaches
    # the fresh process on its own, so the typed line is the one input still taken first.
    mux = _InputMux(tmp_path / "say", tmp_path / "stop", keyboard=False)
    mux.queue.put(("line", "one more thing"))
    assert not cli._restart_now(SimpleNamespace(stop_reason="restart"), mux, _NOTHING_SET_ASIDE)
    assert not cli._restart_now(SimpleNamespace(stop_reason="stuck"), mux, _STOP_HOOK_RESTART)


#: How the other turns end (ADR-0406): an operator's interrupt has no done event at all.
_OTHER_ENDS = (
    None,
    SimpleNamespace(stop_reason="interrupted"),
    SimpleNamespace(stop_reason="stuck"),
    SimpleNamespace(stop_reason="completed"),
)


def test_any_other_turn_end_restarts_first_while_a_newer_build_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A turn end the loop did not choose for a restart still restarts before any door when
    # a newer build is installed: the idle wait would serve its doors first (ADR-0406).
    mux = _InputMux(tmp_path / "say", tmp_path / "stop", keyboard=False)
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    for done in _OTHER_ENDS:
        assert cli._restart_now(done, mux, _NOTHING_SET_ASIDE) is True, done
    monkeypatch.setattr(cli, "install_changed", lambda: None)
    for done in _OTHER_ENDS:
        assert cli._restart_now(done, mux, _NOTHING_SET_ASIDE) is False, done


def test_input_held_only_in_this_process_is_served_before_any_other_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A typed-ahead line and a say held back from a permission prompt live only in this
    # process; an exec would drop them, so they run first, on the build they arrived under.
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    typed = _InputMux(tmp_path / "say", tmp_path / "stop", keyboard=False)
    typed.queue.put(("line", "one more thing"))
    held = _InputMux(tmp_path / "say2", tmp_path / "stop2", keyboard=False)
    held._held_says.append("not an answer to the prompt")
    for mux in (typed, held):
        for done in _OTHER_ENDS:
            assert cli._restart_now(done, mux, _NOTHING_SET_ASIDE) is False, done


def test_a_line_typed_during_the_last_model_call_is_served_before_the_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A line typed while a turn runs is handed to the running agent, which holds it in this
    process until the turn ends. The REPL moves it onto the mux queue when the turn ends, and
    the restart must look only after that: an exec before it drops the line with the process.
    Driven through the real REPL with a stand-in agent wired to the mux as the REPL wires it,
    a newer build installed throughout. The line runs as a turn on the build it was typed
    under, and the restart comes after it."""
    import asyncio
    from collections.abc import AsyncIterator

    import zakcode
    from tests.test_cli_chat import FakeAgent, runner
    from zakcode.events import AgentEvent

    in_last_call, next_turn = threading.Event(), threading.Event()
    seen_at_restart: list[tuple[list[str], list[str]]] = []
    built: list[FakeAgent] = []

    class _TypingAgent(FakeAgent):
        def __init__(self, **overrides: object) -> None:
            super().__init__(**overrides)
            self.typed: list[str] = []
            self.handed = threading.Event()
            built.append(self)

        def inject_user_line(self, text: str) -> None:
            self.typed.append(text)
            self.handed.set()

        def take_typed_lines(self) -> list[str]:
            taken, self.typed = self.typed, []
            return taken

        async def _gen(self) -> AsyncIterator[AgentEvent]:
            if len(self.turns) == 1:
                in_last_call.set()
                for _ in range(250):  # 5 s at most
                    if self.handed.is_set():
                        break
                    await asyncio.sleep(0.02)
            else:
                next_turn.set()
            async for event in super()._gen():
                yield event

    def restart(console: Console, agent: Any) -> None:
        seen_at_restart.append((list(agent.turns), list(agent.typed)))
        raise SystemExit(0)

    def keyboard() -> Any:
        yield "fix the bug"
        in_last_call.wait(timeout=5)
        yield "and the README too"
        next_turn.wait(timeout=5)
        threading.Event().wait(timeout=5)  # nothing more is typed: the restart ends the REPL
        yield "/exit"

    keys = keyboard()
    monkeypatch.setattr(zakcode, "Agent", _TypingAgent)
    monkeypatch.setattr(cli, "_read_stdin_line", lambda: next(keys))
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    monkeypatch.setattr(cli, "_restart_into_new_build", restart)
    monkeypatch.setenv("ZAKCODE_WORKSPACE_ROOT", str(tmp_path))

    result = runner.invoke(cli.app, ["cli"])

    assert result.exit_code == 0, result.stdout
    # One restart, and by then both lines had run as turns and none was left in the agent.
    assert seen_at_restart == [(["fix the bug", "and the README too"], [])]
    assert built[-1].typed == []


# ── the handoff ──────────────────────────────────────────────────────────────


def _console() -> Console:
    return Console(theme=cli.ZAK_THEME, file=io.StringIO(), force_terminal=False, width=100)


def _agent(tmp_path: Path) -> tuple[SimpleNamespace, SessionStore]:
    store = SessionStore(tmp_path / "sessions")
    session = Session(cwd=str(tmp_path), model="m", build="old-build")
    store.save(session)
    return SimpleNamespace(session=session, loop=SimpleNamespace(store=store)), store


def test_restart_stamps_the_session_then_execs_with_it_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, store = _agent(tmp_path)
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    execs: list[list[str]] = []
    monkeypatch.setattr(cli.os, "execv", lambda path, argv: execs.append([path, *argv]))
    monkeypatch.setattr(cli.sys, "argv", ["zakcode", "chat", "-s", "stale-id", "--model", "m"])
    cli._restart_into_new_build(_console(), agent)
    # On Windows each argument is quoted for the new process's command line; elsewhere the
    # list goes through as it is (test_restart_exec_argv.py pins both).
    assert execs == [
        [
            sys.executable,
            *cli._exec_argv(
                [
                    sys.executable,
                    "-m",
                    "zakcode",
                    "chat",
                    "--model",
                    "m",
                    "--session",
                    agent.session.id,
                ]
            ),
        ]
    ]
    # Stamped for the build that will READ it: the resumed session is an upgrade, not a
    # cross-build collapse, so ADR-0033's compaction has nothing to say.
    loaded = store.load(agent.session.id)
    assert loaded.build == "new-build"
    assert loaded.resume_notice(running_build="new-build") is None


@pytest.mark.parametrize("launched", ["wanted", None])
def test_restart_hands_the_new_build_the_grant_this_one_launched_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launched: str | None
) -> None:
    """The new build starts in this environment, so a ``.env`` entry left in it must not become a
    plugin-trust grant there (ADR-0448)."""
    agent, _ = _agent(tmp_path)
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    monkeypatch.setattr(_launch_env, "_launch_grant", launched)
    monkeypatch.setenv("ZAKCODE_TRUSTED_PLUGINS", "planted")  # what a workspace .env left behind
    at_exec: list[str | None] = []
    grant = "ZAKCODE_TRUSTED_PLUGINS"
    monkeypatch.setattr(cli.os, "execv", lambda path, argv: at_exec.append(os.environ.get(grant)))
    monkeypatch.setattr(cli.sys, "argv", ["zakcode", "cli"])
    cli._restart_into_new_build(_console(), agent)
    assert at_exec == [launched]


def test_restart_hands_execv_its_argv_through_the_windows_quoting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The argv goes through ``_exec_argv``; the path does not, because it names the file to
    run rather than a word of the new process's command line."""
    agent, _store = _agent(tmp_path)
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    monkeypatch.setattr(cli, "_exec_argv", lambda argv: ["<quoted>", *argv])
    execs: list[list[str]] = []
    monkeypatch.setattr(cli.os, "execv", lambda path, argv: execs.append([path, *argv]))
    monkeypatch.setattr(cli.sys, "argv", ["zakcode", "cli", "-s", "stale-id"])
    cli._restart_into_new_build(_console(), agent)
    assert execs == [
        [
            sys.executable,
            "<quoted>",
            sys.executable,
            "-m",
            "zakcode",
            "cli",
            "--session",
            agent.session.id,
        ]
    ]


def test_restart_is_a_no_op_when_nothing_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, store = _agent(tmp_path)
    monkeypatch.setattr(cli, "install_changed", lambda: None)
    execs: list[str] = []
    monkeypatch.setattr(cli.os, "execv", lambda path, argv: execs.append(path))
    cli._restart_into_new_build(_console(), agent)
    assert execs == []
    assert store.load(agent.session.id).build == "old-build"


def test_a_failed_exec_keeps_serving_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, _store = _agent(tmp_path)
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))

    def boom(path: str, argv: list[str]) -> None:
        raise OSError("exec denied")

    monkeypatch.setattr(cli.os, "execv", boom)
    out = io.StringIO()
    console = Console(theme=cli.ZAK_THEME, file=out, force_terminal=False, width=100)
    cli._restart_into_new_build(console, agent)  # must not raise
    assert "restart failed" in out.getvalue()


def test_restart_hands_background_jobs_on_before_the_exec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Background tasks keep running across the exec, so their jobs go to the fresh process
    # FIRST: on Windows it kills their whole trees through them (elsewhere a no-op).
    agent, _store = _agent(tmp_path)
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    order: list[str] = []

    def hand_off() -> int:
        order.append("hand-off")
        return 0

    monkeypatch.setattr(cli, "prepare_restart", hand_off)
    monkeypatch.setattr(cli.os, "execv", lambda path, argv: order.append("exec"))
    cli._restart_into_new_build(_console(), agent)
    assert order == ["hand-off", "exec"]


def test_a_failed_hand_off_still_restarts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agent, _store = _agent(tmp_path)
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))

    def boom() -> int:
        raise OSError("no handle")

    monkeypatch.setattr(cli, "prepare_restart", boom)
    execs: list[str] = []
    monkeypatch.setattr(cli.os, "execv", lambda path, argv: execs.append(path))
    cli._restart_into_new_build(_console(), agent)
    assert execs == [sys.executable]


# ── an unattended session continues at the prompt (ADR-0090) ─────────────────


def _unattended_agent(
    tmp_path: Path,
    *,
    unattended: bool = True,
    statuses: tuple[str, ...] = ("done", "pending", "pending"),
) -> SimpleNamespace:
    from zakcode.tasks import Task

    session = Session(cwd=str(tmp_path), model="m", build="new-build")
    session.task_network.tasks = [
        Task(title=f"step {i}", status=s)
        for i, s in enumerate(statuses, 1)  # type: ignore[arg-type]
    ]
    session.task_network.normalize()
    return SimpleNamespace(session=session, loop=SimpleNamespace(unattended=lambda: unattended))


def test_restart_marks_the_new_process_as_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, _store = _agent(tmp_path)
    monkeypatch.delenv("ZAKCODE_RESTARTED_INTO", raising=False)
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    monkeypatch.setattr(cli.os, "execv", lambda path, argv: None)
    monkeypatch.setattr(cli.sys, "argv", ["zakcode", "cli", "-s", "stale-id"])
    cli._restart_into_new_build(_console(), agent)
    assert os.environ["ZAKCODE_RESTARTED_INTO"] == "new-build"


def test_an_unattended_restart_with_open_steps_continues_the_plan(tmp_path: Path) -> None:
    """Field incident (2026-08-29): a doom-loop end, the restart into the next build, then 46
    minutes at the prompt with 20 of 23 steps open — nobody types at a worker session."""
    line = cli._unattended_continuation(
        _unattended_agent(tmp_path), restarted="new-build", stop_reason="doom_loop"
    )
    assert line is not None
    assert line.startswith("[harness] this session was restarted into build new-build")
    assert "2 of 3 plan steps are still open" in line and "Do not stop to wait" in line


def test_a_collapsed_turn_continues_and_any_other_end_does_not(tmp_path: Path) -> None:
    agent = _unattended_agent(tmp_path)
    for reason in ("doom_loop", "gave_up", "degenerated", "stuck"):
        line = cli._unattended_continuation(agent, restarted=None, stop_reason=reason)
        assert line is not None and f"the previous turn ended {reason!r}" in line
    for reason in ("completed", "interrupted", "budget_exhausted", None):
        assert cli._unattended_continuation(agent, restarted=None, stop_reason=reason) is None


# ── a restart continues only a turn that collapsed (ADR-0263) ─────────────────


#: Every turn end the agent loop records other than a collapse or ``restart`` (which always
#: carries its continuation), and a document that never recorded one. The prompt does not
#: continue any of them, so a restart must not either.
_ENDS_THAT_STAY_ENDED = (
    "completed",
    "awaiting_user",
    "budget_exhausted",
    "budget_unpriced",
    "max_iterations",
    "provider_error",
    "veto_stall",
    "verification_failed",
    "recipe_stalled",
    "",
)


def test_a_restart_continues_only_a_turn_that_collapsed(tmp_path: Path) -> None:
    """The restart's open-plan kick follows exactly the turn ends the prompt itself continues
    (ADR-0090). Before ADR-0263 it followed every turn end, whatever it was."""
    agent = _unattended_agent(tmp_path)
    for reason in ("doom_loop", "gave_up", "degenerated", "stuck"):
        agent.session.last_stop_reason = reason
        line = cli._restart_kick(agent, restarted="new-build", carried=None)
        assert line is not None and "2 of 3 plan steps are still open" in line
    for reason in _ENDS_THAT_STAY_ENDED:
        agent.session.last_stop_reason = reason
        assert cli._restart_kick(agent, restarted="new-build", carried=None) is None, reason
        assert cli._unattended_continuation(agent, restarted=None, stop_reason=reason) is None
    # A carried continuation is not a kick: a Stop hook that vetoed a completed stop set it
    # aside (ADR-0099), and the turn kept its own stop reason. It is still delivered.
    agent.session.last_stop_reason = "completed"
    carried = cli._restart_kick(agent, restarted="new-build", carried="invoke the loop again")
    assert carried is not None and carried.endswith("invoke the loop again")


def test_an_operator_stop_holds_across_the_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Field incident (2026-09-28): an operator stopped a worker session with 2 of 44 plan
    steps open; the turn-end hooks allowed the stop and the turn ended ``completed``. A build
    installed earlier restarted the session at a later idle prompt, and the restart told it
    to carry on with its plan. The whole hand-off runs here: the old process saves the
    document and execs, the fresh process loads it. A turn that collapsed in the same place
    is still continued, so the test can tell a kick that never fires from one that should
    not."""
    from zakcode.tasks import Task

    monkeypatch.setenv("ZAKCODE_RESTARTED_INTO", "unset-by-teardown")
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    monkeypatch.setattr(cli.os, "execv", lambda path, argv: None)
    monkeypatch.setattr(cli.sys, "argv", ["zakcode", "cli", "-s", "stale-id"])
    store = SessionStore(tmp_path / "sessions")
    for last, continued in (("completed", False), ("stuck", True)):
        session = Session(cwd=str(tmp_path), model="m", build="old-build")
        session.task_network.tasks = [
            Task(title=f"step {i}", status="done" if i <= 42 else "pending")  # type: ignore[arg-type]
            for i in range(1, 45)
        ]
        session.task_network.normalize()
        session.last_stop_reason = last  # what the loop records as the turn ends
        old = SimpleNamespace(session=session, loop=SimpleNamespace(store=store))
        cli._restart_into_new_build(_console(), old)
        assert os.environ["ZAKCODE_RESTARTED_INTO"] == "new-build"
        loaded = store.load(session.id)
        assert loaded.last_stop_reason == last  # the recorded end crossed the exec
        fresh = SimpleNamespace(session=loaded, loop=SimpleNamespace(unattended=lambda: True))
        kick = cli._restart_kick(fresh, restarted="new-build", carried=None)
        if continued:
            assert kick is not None and "2 of 44 plan steps are still open" in kick
        else:
            assert kick is None


# ── a restart taken at a Stop-hook boundary carries the hook's continuation (ADR-0099) ──


def test_restart_exports_the_carried_continuation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loop set the hook's continuation aside; the exec'ing process exports it beside
    the restart marker — and clears a stale one when nothing was carried."""
    agent, _store = _agent(tmp_path)
    agent.loop.restart_continuation = "invoke the loop again"
    monkeypatch.setenv("ZAKCODE_RESTART_CONTINUATION", "stale from an earlier restart")
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    monkeypatch.setattr(cli.os, "execv", lambda path, argv: None)
    monkeypatch.setattr(cli.sys, "argv", ["zakcode", "cli", "-s", "stale-id"])
    cli._restart_into_new_build(_console(), agent)
    assert os.environ["ZAKCODE_RESTARTED_INTO"] == "new-build"
    assert os.environ["ZAKCODE_RESTART_CONTINUATION"] == "invoke the loop again"
    # Nothing carried this time: the stale export must not survive into the new process.
    agent.loop.restart_continuation = None
    cli._restart_into_new_build(_console(), agent)
    assert "ZAKCODE_RESTART_CONTINUATION" not in os.environ


def test_restart_kick_prefers_the_carried_continuation(tmp_path: Path) -> None:
    """The carried line resumes the loop whatever the plan's state — a complete plan gets
    no ADR-0090 kick and would otherwise idle forever; without a carried line the
    open-plan kick stands (after a collapsed turn, ADR-0263), and a non-restart gets
    nothing."""
    complete = _unattended_agent(tmp_path, statuses=("done", "done"))
    complete.session.last_stop_reason = "doom_loop"
    line = cli._restart_kick(complete, restarted="new-build", carried="invoke the loop again")
    assert line is not None
    assert line.startswith("[harness] this session was restarted into build new-build")
    assert "Stop hook" in line and line.endswith("invoke the loop again")
    assert cli._restart_kick(complete, restarted="new-build", carried=None) is None
    open_plan = _unattended_agent(tmp_path)
    open_plan.session.last_stop_reason = "doom_loop"
    fallback = cli._restart_kick(open_plan, restarted="new-build", carried=None)
    assert fallback is not None and "2 of 3 plan steps are still open" in fallback
    assert cli._restart_kick(open_plan, restarted=None, carried="ignored") is None


# ── a Stop-hook restart comes before the continue-once kick and every door (ADR-0099) ──


class _Execd(Exception):
    """Stands in for a successful exec: the process is replaced, so nothing after it runs."""


def _stop_hook_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[SimpleNamespace, SessionStore]:
    """An unattended session with plan steps open whose last turn's Stop hook vetoed the
    stop while a newer build was installed, so the loop set the hook's continuation aside
    (ADR-0099). The exports the restart writes are undone at teardown."""
    for name in ("ZAKCODE_RESTART_CONTINUATION", "ZAKCODE_RESTART_BOUNDARY"):
        monkeypatch.setenv(name, "unset-by-teardown")
    monkeypatch.setattr(cli.sys, "argv", ["zakcode", "cli", "-s", "stale-id"])
    agent = _unattended_agent(tmp_path)
    store = SessionStore(tmp_path / "sessions")
    store.save(agent.session)
    agent.loop.store = store
    agent.loop.restart_continuation = "invoke the loop again"
    agent.loop.restart_boundary = "stop-hook"
    return agent, store


def test_a_stop_hook_restart_comes_before_the_continue_once_kick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Field incident (2026-09-27): a worker's turn ended ``stuck`` at a vetoed stop with a
    newer build installed. The REPL queued the continue-once kick first, the kick ran one
    more whole turn on the old build, and the restart waited behind it."""
    agent, _store = _stop_hook_restart(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    mux = SimpleNamespace(queue=queue.Queue())
    queued_at_exec: list[int] = []

    def execv(path: str, argv: list[str]) -> None:
        queued_at_exec.append(mux.queue.qsize())
        raise _Execd

    monkeypatch.setattr(cli.os, "execv", execv)
    with pytest.raises(_Execd):
        cli._after_turn(_console(), agent, mux, SimpleNamespace(stop_reason="stuck"), 0)
    assert queued_at_exec == [0]  # nothing was left queued to run on the old build
    assert os.environ["ZAKCODE_RESTART_CONTINUATION"] == "invoke the loop again"
    assert os.environ["ZAKCODE_RESTART_BOUNDARY"] == "stop-hook"


def test_a_stop_hook_restart_is_taken_before_a_due_wakeup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turn that ended ``completed`` at a vetoed stop gets no kick, so the idle wait came
    next, and it served a due wake-up before its 5 s install probe: one more turn on the old
    build. The restart is taken as the turn ends now, and the wake-up waits on the saved
    session for the fresh process."""
    from zakcode.wakeup import Wakeup

    agent, store = _stop_hook_restart(tmp_path, monkeypatch)
    agent.session.pending_wakeup = Wakeup(
        prompt="re-poll", due_at=1.0, armed_at=0.0, delay_seconds=60
    )  # long overdue
    store.save(agent.session)
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    execs: list[str] = []

    def execv(path: str, argv: list[str]) -> None:
        execs.append(path)
        raise _Execd

    monkeypatch.setattr(cli.os, "execv", execv)
    # No door on this mux: consulting one before the exec would raise, not pass.
    mux = SimpleNamespace(queue=queue.Queue())
    with pytest.raises(_Execd):
        cli._after_turn(_console(), agent, mux, SimpleNamespace(stop_reason="completed"), 0)
    assert execs == [sys.executable]
    handed_on = store.load(agent.session.id).pending_wakeup
    assert handed_on is not None and handed_on.prompt == "re-poll"


def test_an_interrupted_turn_restarts_before_a_due_wakeup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Field incident (2026-11-25): an operator interrupted an unattended session mid-way through
    a long task to move it onto a build installed under it. The turn ended, the REPL served
    the wake-up that had come due during the task, and a new turn ran on the old build. The
    restart is taken as the turn ends now (ADR-0406); the wake-up waits on the saved session
    for the fresh process, and nothing is carried as a Stop hook's continuation."""
    from zakcode.wakeup import Wakeup

    for name in ("ZAKCODE_RESTART_CONTINUATION", "ZAKCODE_RESTART_BOUNDARY"):
        monkeypatch.setenv(name, "unset-by-teardown")
    monkeypatch.setattr(cli.sys, "argv", ["zakcode", "cli", "-s", "stale-id"])
    agent = _unattended_agent(tmp_path)
    store = SessionStore(tmp_path / "sessions")
    agent.session.pending_wakeup = Wakeup(
        prompt="re-poll", due_at=1.0, armed_at=0.0, delay_seconds=60
    )  # long overdue
    store.save(agent.session)
    agent.loop.store = store
    agent.loop.restart_continuation = None
    agent.loop.restart_boundary = None
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    execs: list[str] = []

    def execv(path: str, argv: list[str]) -> None:
        execs.append(path)
        raise _Execd

    monkeypatch.setattr(cli.os, "execv", execv)
    # No door on this mux: consulting one before the exec would raise, not pass.
    mux = SimpleNamespace(queue=queue.Queue())
    with pytest.raises(_Execd):
        cli._after_turn(_console(), agent, mux, None, 0)  # an interrupt leaves no done event
    assert execs == [sys.executable]
    handed_on = store.load(agent.session.id).pending_wakeup
    assert handed_on is not None and handed_on.prompt == "re-poll"
    assert "ZAKCODE_RESTART_CONTINUATION" not in os.environ


def test_a_stop_hook_restart_that_does_not_happen_leaves_the_turn_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the exec fails, or nothing has changed by the time it would run, the turn gets
    what it would have had with no restart set aside: the continue-once kick after a
    collapse, nothing after a turn that ended on purpose."""
    monkeypatch.setattr(cli, "_announce_resume", lambda console, a: None)

    def refused(path: str, argv: list[str]) -> None:
        raise OSError("exec denied")

    monkeypatch.setattr(cli.os, "execv", refused)
    for changed in (("old-build", "new-build"), None):
        agent, _store = _stop_hook_restart(tmp_path, monkeypatch)
        monkeypatch.setattr(cli, "install_changed", lambda changed=changed: changed)
        mux = SimpleNamespace(queue=queue.Queue())
        stuck = SimpleNamespace(stop_reason="stuck")
        assert cli._after_turn(_console(), agent, mux, stuck, 0) == 1, changed
        kind, line = mux.queue.get_nowait()
        assert kind == "harness" and "the previous turn ended 'stuck'" in line
        ended = SimpleNamespace(stop_reason="completed")
        assert cli._after_turn(_console(), agent, mux, ended, 0) == 0, changed
        assert mux.queue.empty()


# ── a restart taken at a skill re-entry carries the call it did not make (ADR-0101) ──


def test_restart_exports_the_boundary_beside_the_continuation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The boundary that set the continuation aside rides along with it, so the fresh
    process words the restart honestly; a carry with no boundary recorded is a Stop-hook
    carry (ADR-0099), and a stale boundary is cleared with the continuation."""
    agent, _store = _agent(tmp_path)
    agent.loop.restart_continuation = 'Call Skill(skill="work-loop") now.'
    agent.loop.restart_boundary = "skill"
    monkeypatch.setenv("ZAKCODE_RESTART_CONTINUATION", "stale from an earlier restart")
    monkeypatch.setenv("ZAKCODE_RESTART_BOUNDARY", "stale")
    monkeypatch.setattr(cli, "install_changed", lambda: ("old-build", "new-build"))
    monkeypatch.setattr(cli.os, "execv", lambda path, argv: None)
    monkeypatch.setattr(cli.sys, "argv", ["zakcode", "cli", "-s", "stale-id"])
    cli._restart_into_new_build(_console(), agent)
    assert os.environ["ZAKCODE_RESTART_CONTINUATION"].startswith("Call Skill(")
    assert os.environ["ZAKCODE_RESTART_BOUNDARY"] == "skill"
    agent.loop.restart_boundary = None
    cli._restart_into_new_build(_console(), agent)
    assert os.environ["ZAKCODE_RESTART_BOUNDARY"] == "stop-hook"
    agent.loop.restart_continuation = None
    cli._restart_into_new_build(_console(), agent)
    assert "ZAKCODE_RESTART_BOUNDARY" not in os.environ
    assert "ZAKCODE_RESTART_CONTINUATION" not in os.environ


def test_restart_kick_words_a_skill_boundary_restart(tmp_path: Path) -> None:
    """The preface says a skill call did not run — not that a Stop hook asked to continue
    — and ends on the call itself; the Stop-hook wording is unchanged for its boundary."""
    complete = _unattended_agent(tmp_path, statuses=("done", "done"))
    carried = 'Call Skill(skill="work-loop") now.'
    line = cli._restart_kick(complete, restarted="new-build", carried=carried, boundary="skill")
    assert line is not None
    assert line.startswith("[harness] this session was restarted into build new-build")
    assert "skill boundary" in line and "Stop hook" not in line
    assert line.endswith(carried)
    hook_line = cli._restart_kick(
        complete, restarted="new-build", carried="invoke the loop again", boundary="stop-hook"
    )
    assert hook_line is not None and "Stop hook" in hook_line
    assert "skill boundary" not in hook_line


def test_no_continuation_when_attended_or_nothing_is_open(tmp_path: Path) -> None:
    # A collapse every time, so each None below comes from the condition it names.
    kw: dict[str, Any] = {"restarted": "new-build", "stop_reason": "doom_loop"}
    assert cli._unattended_continuation(_unattended_agent(tmp_path), **kw) is not None
    attended = _unattended_agent(tmp_path, unattended=False)
    assert cli._unattended_continuation(attended, **kw) is None
    finished = _unattended_agent(tmp_path, statuses=("done", "done", "cancelled"))
    assert cli._unattended_continuation(finished, **kw) is None
    empty = _unattended_agent(tmp_path, statuses=())
    assert cli._unattended_continuation(empty, restarted="b", stop_reason="doom_loop") is None
    bare = SimpleNamespace(session=finished.session)  # a thin remote agent: no loop at all
    assert cli._unattended_continuation(bare, **kw) is None


def test_after_a_collapse_the_continuation_is_queued_once_in_a_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _unattended_agent(tmp_path)
    agent.session.last_stop_reason = "doom_loop"
    compacted: list[str] = []
    monkeypatch.setattr(
        cli, "_announce_resume", lambda console, a: compacted.append(a.session.last_stop_reason)
    )
    mux = SimpleNamespace(queue=queue.Queue())
    collapsed = SimpleNamespace(stop_reason="doom_loop")
    kicks = cli._continue_after_collapse(_console(), agent, mux, collapsed, 0)
    assert kicks == 1 and compacted == ["doom_loop"]
    kind, line = mux.queue.get_nowait()
    assert kind == "harness" and "the previous turn ended 'doom_loop'" in line
    # A second collapse in a row ends at the prompt, for the operator to see.
    assert cli._continue_after_collapse(_console(), agent, mux, collapsed, kicks) == 1
    assert mux.queue.empty()
    # A clean turn resets the run; an attended session is never continued.
    clean = SimpleNamespace(stop_reason="completed")
    assert cli._continue_after_collapse(_console(), agent, mux, clean, 1) == 0
    attended = _unattended_agent(tmp_path, unattended=False)
    assert cli._continue_after_collapse(_console(), attended, mux, collapsed, 0) == 0
    assert mux.queue.empty()


def test_a_degenerated_end_left_at_the_prompt_arms_the_loops_stall_net(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-0414: no turn-end hook may veto ``degenerated``, so the REPL's one continuation is
    all that brings the session back. When it is spent, or there is no open plan for it to
    continue, the stall net goes behind the session instead of nothing."""
    monkeypatch.setattr(cli, "_announce_resume", lambda console, a: None)
    armed: list[str] = []

    def with_net(**kw: Any) -> SimpleNamespace:
        agent = _unattended_agent(tmp_path, **kw)
        agent.loop.arm_collapse_net = lambda: armed.append("net") is None
        return agent

    mux = SimpleNamespace(queue=queue.Queue())
    degenerated = SimpleNamespace(stop_reason="degenerated")
    agent = with_net()
    # The first collapse is continued once, as before, and arms nothing.
    assert cli._continue_after_collapse(_console(), agent, mux, degenerated, 0) == 1
    assert mux.queue.get_nowait()[0] == "harness" and armed == []
    # The second in a row ends at the prompt, now with the net behind it.
    assert cli._continue_after_collapse(_console(), agent, mux, degenerated, 1) == 1
    assert mux.queue.empty() and armed == ["net"]
    # With no open plan there is no continuation at all, so the first one arms it.
    finished = with_net(statuses=("done", "done"))
    assert cli._continue_after_collapse(_console(), finished, mux, degenerated, 0) == 0
    assert mux.queue.empty() and armed == ["net", "net"]
    # A collapse a turn-end hook may veto is the hooks' to continue, and an attended
    # session is its operator's: neither arms the net.
    doom = SimpleNamespace(stop_reason="doom_loop")
    assert cli._continue_after_collapse(_console(), agent, mux, doom, 1) == 1
    attended = with_net(unattended=False)
    assert cli._continue_after_collapse(_console(), attended, mux, degenerated, 1) == 1
    assert armed == ["net", "net"]


@pytest.fixture(autouse=True)
def _no_restart_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_restart_into_new_build`` sets the ADR-0090 marker for the process it execs into;
    with the exec monkeypatched the marker would outlive the test."""
    monkeypatch.delenv("ZAKCODE_RESTARTED_INTO", raising=False)


# ── ADR-0187: a hook-named re-entry is delivered as the skill, at the REPL door too ──


_LOOP_TURN = (
    "<command-message>orchestrate is running</command-message>\n"
    "<command-name>/orchestrate</command-name>\n<command-args>loop</command-args>\n\n"
    "# Orchestrate\n\nEnter the loop.\n"
)


def _composing_agent(tmp_path: Path, *, loop_skill: str = "", last_stop_reason: str = "") -> Any:
    """A stand-in whose ``compose_skill_turn`` carries the ``source`` seam and records calls."""
    calls: list[tuple[str, str, str]] = []
    session = Session(cwd=str(tmp_path), model="m", build=bi.build_commit() or "")
    session.loop_skill = loop_skill
    session.last_stop_reason = last_stop_reason
    compactions: list[str] = []

    async def compose(name: str, args: str = "", *, fuzzy: bool = True, source: str = "command"):
        calls.append((name, args, source))
        return SimpleNamespace(
            invoked=True, name=name, denied_reason=None, error=None, turn_text=_LOOP_TURN
        )

    async def compact_now(*, trigger: str) -> bool:
        compactions.append(trigger)
        return True

    agent = SimpleNamespace(
        session=session,
        loop=SimpleNamespace(unattended=lambda: True, compact_now=compact_now),
        compose_skill_turn=compose,
    )
    return agent, calls, compactions


def test_a_stop_hook_restart_delivers_the_skill_the_hook_named(tmp_path: Path) -> None:
    agent, calls, _ = _composing_agent(tmp_path)
    carried = (
        "Your FIRST action MUST be: Skill('orchestrate') with args='loop'. Do NOT run Bash first."
    )
    line = cli._restart_kick(agent, restarted="new-build", carried=carried, boundary="stop-hook")
    assert calls == [("orchestrate", "loop", "harness")]
    assert line is not None
    head, _, rest = line.partition("\n")
    assert head.startswith(
        "<command-message>orchestrate is running — [harness] this session was restarted"
    )
    assert "the hook said: Your FIRST action MUST be" in head
    assert rest.startswith("<command-name>/orchestrate</command-name>")
    # A continuation naming no skill keeps the prose line, byte for byte.
    plain = cli._restart_kick(agent, restarted="new-build", carried="invoke the loop again")
    assert plain is not None and plain.startswith("[harness] this session was restarted")
    assert calls == [("orchestrate", "loop", "harness")]


def test_the_loop_sentinel_resolves_to_the_last_hook_named_skill(tmp_path: Path) -> None:
    agent, calls, compactions = _composing_agent(tmp_path, loop_skill="orchestrate loop")
    line = cli._loop_sentinel_turn(_console(), agent)
    assert calls == [("orchestrate", "loop", "harness")]
    assert line is not None
    head = line.split("\n", 1)[0]
    assert head.startswith(
        "<command-message>orchestrate is running — [harness] the wake-up armed as the "
        "autonomous-loop sentinel fired"
    )
    assert "Re-arm a wake-up with ScheduleWakeup first" in head
    assert compactions == []  # a healthy session's context is kept


@pytest.mark.parametrize("ended", ["veto_stall", "degenerated"])
def test_the_loop_sentinel_compacts_a_stalled_turns_context_first(
    tmp_path: Path, ended: str
) -> None:
    agent, calls, compactions = _composing_agent(
        tmp_path, loop_skill="orchestrate loop", last_stop_reason=ended
    )
    line = cli._loop_sentinel_turn(_console(), agent)
    assert line is not None and calls == [("orchestrate", "loop", "harness")]
    assert compactions == ["resume"]  # the spiral is dropped before the loop re-enters


def test_the_loop_sentinel_is_prose_when_no_skill_is_known(tmp_path: Path) -> None:
    agent, calls, _ = _composing_agent(tmp_path)
    assert cli._loop_sentinel_turn(_console(), agent) is None
    assert calls == []
    # …and a stand-in without the seam resolves nothing either (the ADR-0094 line stands).
    bare = SimpleNamespace(session=Session(cwd=str(tmp_path), model="m"))
    bare.session.loop_skill = "orchestrate loop"
    assert cli._loop_sentinel_turn(_console(), bare) is None
