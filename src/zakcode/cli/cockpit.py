"""``zakcode cockpit`` — a supervised two-pane tmux workstation for a long-running agent.

Top pane: a session header (generic lines from zakcode, deployment lines from an
optional ``.zakcode/banner`` hook in the workspace), then ``zakcode cli``, then an
Enter-to-relaunch loop so a finished or crashed chat never leaves a dead pane.

Bottom pane: the *say box* — a persistent input that appends every message to a
JSONL ledger (operator provenance) and delivers it through the workspace **say
inbox** (``<workspace>/.say`` — ``zakcode.session.say_inbox``): the SAME single-slot
contract the server's ``POST /say`` writes and the webapp consumes. Every chat
listens to its workspace's say inbox (messages arrive exactly like typed lines,
slash commands included), except while ``zakcode webapp`` serves the workspace:
then the inbox is the web app's, the box feeds the web app's chat, and the box
and the chat pane both say so (ADR-0320, ADR-0346). Inside the cockpit that
inbox is the ONLY door:
the chat pane runs with ``ZAKCODE_INPUT_FRAME=off`` and does not read its own
keyboard at all (``_InputMux(keyboard=False)``), so the say box — and the file
contract behind it, which is what lets outside programs inject into a session —
is canonically the one place input comes from. tmux is only the window manager
here — it is never the message transport.

Everything here is session-scoped tmux configuration — the operator's global
``.tmux.conf`` is never touched.
"""

from __future__ import annotations

import contextlib
import getpass
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from zakcode import __version__
from zakcode._launch_env import pin_grant_in_environment
from zakcode.build_info import version_line
from zakcode.cli._layout import kv_table, notice_error, notice_info, panel
from zakcode.cli._theme import ZAK_THEME
from zakcode.cli.saybox import INTERRUPT_SENTINEL, MIN_ROWS, SayBoxEditor
from zakcode.session.say_inbox import (
    busy_elsewhere,
    busy_path,
    interrupt_path,
    request_interrupt,
    say_path,
    served_path,
    write_say,
)

console = Console(theme=ZAK_THEME, highlight=False)

#: Say-box pane height in rows at rest; the editor grows the pane with the text up to
#: ``saybox.MAX_ROWS`` and shrinks it back after each send (ADR-0119).
_SAY_BOX_HEIGHT = MIN_ROWS
#: Scrollback for the chat pane — a long-running agent's day fits comfortably.
_HISTORY_LIMIT = 50000
#: Detached-create size; tmux resizes to the client on attach.
_CREATE_SIZE = ("220", "50")
#: Module-level singleton so a call never appears in an argument default (B008).
_DOT = Path(".")
#: Re-exported for callers that pinned the old name.
_INTERRUPT_SENTINEL = INTERRUPT_SENTINEL


def _default_history() -> Path:
    return Path.home() / ".zakcode" / "say-history"


def _own_pane() -> str | None:
    """This process's tmux pane id, when it runs inside one (``$TMUX_PANE``)."""
    return os.environ.get("TMUX_PANE") or None


def _resize_own_pane(rows: int) -> None:
    """Grow/shrink the say-box pane with its text; a no-op outside tmux."""
    pane = _own_pane()
    if pane is None:
        return
    with contextlib.suppress(Exception):
        subprocess.run(
            [_tmux_bin(), "resize-pane", "-t", pane, "-y", str(rows)],
            check=False,
            capture_output=True,
        )


def _clear_own_scrollback() -> None:
    """Drop the say-box pane's scrollback so a wheel-up never shows stale screens."""
    pane = _own_pane()
    if pane is None:
        return
    with contextlib.suppress(Exception):
        subprocess.run([_tmux_bin(), "clear-history", "-t", pane], check=False, capture_output=True)


def _make_editor(inbox: Path, interrupt_fp: Path) -> SayBoxEditor | None:
    """The say box's editor, or ``None`` when the plain ``input()`` reader must serve.

    prompt_toolkit needs a tty; on import failure (a ``--no-deps`` install) or a
    non-tty stdin the box degrades to ``input()`` — no Esc, no tokens, no history —
    rather than crashing the pane.
    """
    try:
        if not sys.stdin.isatty():
            return None
        return SayBoxEditor(
            inbox,
            interrupt_fp,
            history_path=_default_history(),
            resize=_resize_own_pane,
            columns=lambda: shutil.get_terminal_size().columns,
        )
    except Exception:  # noqa: BLE001 — never crash the pane over the editor
        return None


def _say_box_prompt(
    inbox: Path,
    interrupt_fp: Path,
    default: str = "",
    editor: SayBoxEditor | None = None,
) -> tuple[str, str]:
    """Read one say-box message. Returns ``(kind, text)``.

    With an ``editor`` (the cockpit's persistent :class:`SayBoxEditor`): Esc means
    RECALL if there is something to recall, otherwise STOP — a message still sitting
    unconsumed in the say inbox is pulled back into the edit buffer, and with nothing
    to recall a stop signal is written for the running agent (``kind ==
    "interrupt-sent"``; ``text`` is the preserved half-typed input). Without one —
    no tty, or prompt_toolkit missing — the plain ``input()`` reader serves: no Esc
    handling, everything else identical.
    """
    if editor is None:
        editor = _make_editor(inbox, interrupt_fp)
    if editor is None:
        return ("line", input("▸ "))
    return editor.prompt(default)


def _tmux_bin() -> str:
    """Path to tmux, or a clean refusal — the cockpit is a tmux feature by design."""
    exe = shutil.which("tmux")
    if exe is None:
        notice_error(console, "tmux not found", "the cockpit needs tmux (Linux/macOS/WSL)")
        raise typer.Exit(code=1)
    return exe


def _tmux(*args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run([_tmux_bin(), *args], check=check)


def _tmux_ids(*args: str) -> list[str]:
    """Run a tmux command that prints ids (``-P -F``) and return them in the order printed.

    The cockpit targets its window and panes by these ids, never by number: a person's tmux.conf
    can number windows and panes from 1 (``base-index``, ``pane-base-index``), and then
    ``session:0`` or ``session:0.1`` names nothing (ADR-0357).
    """
    done = subprocess.run([_tmux_bin(), *args], check=True, stdout=subprocess.PIPE)
    return done.stdout.decode().split()


def _has_session(name: str) -> bool:
    return (
        subprocess.run(
            [_tmux_bin(), "has-session", "-t", name],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


def _self_invocation() -> list[str]:
    """How a tmux pane re-invokes this very install of zakcode."""
    exe = shutil.which("zakcode")
    if exe is not None:
        return [exe]
    return [sys.executable, "-m", "zakcode"]


def _default_ledger() -> Path:
    return Path.home() / ".zakcode" / "say-ledger.jsonl"


def _append_ledger(ledger: Path, text: str, *, via: str, operator: str | None) -> None:
    """One JSONL row per human line: who said what, when, through which door."""
    ledger.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S"),
        "via": via,
        "operator": operator or f"{getpass.getuser()}@{socket.gethostname()}",
        "text": text,
    }
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def _destination(root: Path) -> str | None:
    """Where a say written now lands, for the sender's receipt (ADR-0346): a web app serving the
    workspace takes every say for its chat (ADR-0320), and a turn running in another process owns
    the inbox (ADR-0060). ``None`` when the next chat to read the inbox takes it."""
    if busy_elsewhere(served_path(root)):
        return "the web app's chat"
    if busy_elsewhere(busy_path(root)):
        return "the running turn"
    return None


def _stopping(root: Path) -> str:
    """Whose turn a stop written now halts (ADR-0346): a served workspace's is the web app's."""
    if busy_elsewhere(served_path(root)):
        return "the web app's turn halts"
    return "the agent halts its current turn"


def _restore_sigint() -> None:
    """preexec for the chat child: undo the parent's SIG_IGN so Ctrl-C reaches chat.

    Python only installs its KeyboardInterrupt handler when SIGINT is NOT inherited
    as ignored, so without this the child could never be interrupted at all.
    """
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def _banner_hook(workspace: Path) -> Path | None:
    """The workspace's deployment banner: ``.zakcode/banner``, if executable."""
    hook = workspace / ".zakcode" / "banner"
    if hook.is_file() and os.access(hook, os.X_OK):
        return hook
    return None


def _print_cockpit_banner(workspace: Path) -> None:
    """The generic header every cockpit gets; the hook adds deployment lines after."""
    rows = [
        ("Workspace", str(workspace)),
        ("Build", version_line(__version__)),
    ]
    try:
        from zakcode.cli import _age_str
        from zakcode.session.store import SessionStore

        recent = SessionStore().list_recent()
        if recent:
            sid, mtime = recent[0]
            age = _age_str(time.time() - mtime)
            rows.append(("Last session", f"{sid}  ({age}) — /resume {sid[:8]}"))
    except Exception:  # noqa: BLE001 — the banner must never block the chat
        pass
    rows.append(("Input", "type in the box below · wheel scrolls (q snaps back)"))
    rows.append(("Box keys", "Enter send · Ctrl+J newline · Ctrl+U clear · ↑↓ history · Esc stop"))
    console.print(panel(console, "zakcode cockpit", kv_table(rows), border_style="banner.border"))


def _cockpit_session_name(workspace: Path) -> str:
    """The one tmux session name for a workspace's cockpit — derived, never chosen.

    Per-workspace (name + a short path hash) so two workspaces never share a
    cockpit, and two cockpits never race one workspace's single-slot say inbox.
    """
    import hashlib

    slug = "".join(c if c.isalnum() or c == "-" else "-" for c in workspace.name) or "workspace"
    digest = hashlib.sha1(str(workspace).encode("utf-8")).hexdigest()[:6]
    return f"zakcode-{slug}-{digest}"


def launch_cockpit(
    workspace: Path,
    *,
    session: str | None = None,
    ledger: Path | None = None,
    attach: bool = True,
) -> None:
    """Create (if needed) and join the workspace's cockpit — the chat interface.

    This is what ``zakcode cli`` elevates itself into whenever the environment
    supports it (tty + tmux), so the operator never launches or configures the
    cockpit by hand. Re-running joins the same session; from inside another tmux
    session the client is switched rather than nested.
    """
    # The panes inherit this process's environment: give them the plugin-trust grant the user
    # launched with, not an entry a .env file left in os.environ (ADR-0448).
    pin_grant_in_environment()
    tmux = _tmux_bin()
    workspace = workspace.resolve()
    if session is None:
        session = _cockpit_session_name(workspace)
    if not _has_session(session):
        # The stale-say boundary is HERE, not at chat start: delete any .say that
        # predates the cockpit (dead-session leftover, or one shipped inside a
        # cloned repo) BEFORE any pane exists that the operator could type into.
        # From this moment on, everything in the inbox is live operator input —
        # a message typed while the agent is still booting is DELIVERED once it
        # listens, never discarded (2026-08-25 field report: the first message
        # typed during boot was eaten and Enter looked dead).
        with contextlib.suppress(OSError):
            say_path(workspace).unlink()
        ledger_path = ledger if ledger is not None else _default_ledger()
        zakcode = _self_invocation()
        say_cmd = shlex.join(
            [
                *zakcode,
                "cockpit-say-box",
                "--workspace",
                str(workspace),
                "--ledger",
                str(ledger_path),
            ]
        )
        main_cmd = shlex.join([*zakcode, "cockpit-main", "--workspace", str(workspace)])
        # Closing the chat pane closes the WHOLE cockpit. When the chat ends, cockpit-main
        # offers to relaunch it; ctrl-c or EOF there (or a crash of its own) ends it, and the
        # pane command then tears the tmux session down, so a dead chat never strands a
        # headless say box (operator report 2026-08-25 — ctrl-c closed zakcode but the
        # cockpit session lived on). tmux runs the string via sh -c, so the trailing
        # kill-session fires on any exit path.
        main_cmd = f"{main_cmd}; tmux kill-session -t {shlex.quote(session)}"
        # The say box is created FIRST so the session-scoped history-limit is already
        # set when the chat pane (split -b, placed above it) is created — tmux
        # applies history-limit at pane creation, never retroactively. Every command
        # after that targets the window and panes by the ids tmux prints for them.
        window, box = _tmux_ids(
            "new-session",
            "-d",
            "-P",
            "-F",
            "#{window_id} #{pane_id}",
            "-s",
            session,
            "-c",
            str(workspace),
            "-x",
            _CREATE_SIZE[0],
            "-y",
            _CREATE_SIZE[1],
            say_cmd,
        )
        _tmux("set-option", "-t", session, "history-limit", str(_HISTORY_LIMIT))
        _tmux("set-option", "-t", session, "mouse", "on")
        _tmux("set-option", "-w", "-t", window, "pane-border-status", "top")
        _tmux("set-option", "-w", "-t", window, "pane-border-format", " #{pane_title} ")
        # Focus-follows-color: the focused pane's border + title glow orange, the
        # rest recede to gray — so "where will my keys land" is answerable at a
        # glance. Set per-window (not left to host tmux.conf) so every box looks
        # the same (2026-08-25 operator report: one pod had it via a hand conf,
        # another did not).
        _tmux("set-option", "-w", "-t", window, "pane-border-style", "fg=colour240")
        _tmux("set-option", "-w", "-t", window, "pane-active-border-style", "fg=colour214")
        (screen,) = _tmux_ids(
            "split-window",
            "-b",
            "-v",
            "-P",
            "-F",
            "#{pane_id}",
            "-t",
            box,
            "-c",
            str(workspace),
            main_cmd,
        )
        _tmux("resize-pane", "-t", box, "-y", str(_SAY_BOX_HEIGHT))
        screen_title = (
            f"{workspace.name.upper()} — screen · type in the box below"
            " · wheel scrolls (q snaps back)"
        )
        _tmux("select-pane", "-t", screen, "-T", screen_title)
        _tmux(
            "select-pane",
            "-t",
            box,
            "-T",
            "YOUR MESSAGE — Enter sends · Ctrl+J newline · Esc stops the agent / recalls a "
            "pending message",
        )
        # Focus lands on the MESSAGE BOX — the one place to type. Focusing the
        # screen pane sent the operator's first keystrokes into the booting chat
        # (2026-08-25 field report: "was not able to type anything at first").
        _tmux("select-pane", "-t", box)
        notice_info(console, f"cockpit session '{session}' created")
    if attach and os.environ.get("TMUX"):
        # Already inside a tmux client: nesting an attach is refused by tmux, so
        # move THIS client to the cockpit session instead.
        subprocess.run([tmux, "switch-client", "-t", session], check=False)
    elif attach and sys.stdin.isatty():
        subprocess.run([tmux, "attach-session", "-t", session], check=False)
    elif not attach:
        notice_info(
            console,
            f"cockpit session '{session}' running — attach with: tmux attach -t {session}",
        )


def cockpit(
    session: Annotated[
        str | None,
        typer.Option("--session", "-s", help="tmux session name (default: derived per workspace)."),
    ] = None,
    workspace: Annotated[
        Path, typer.Option("--workspace", "-w", help="Directory the agent works in.")
    ] = _DOT,
    ledger: Annotated[
        Path | None,
        typer.Option("--ledger", help="Say-box ledger JSONL (default ~/.zakcode/say-ledger.jsonl)"),
    ] = None,
    attach: Annotated[
        bool, typer.Option("--attach/--no-attach", help="Attach after creating.")
    ] = True,
) -> None:
    """(internal) Open or re-join a workspace's cockpit directly.

    Operators never need this: ``zakcode`` / ``zakcode cli`` elevates itself into
    the cockpit automatically wherever a tty and tmux exist. Kept (hidden) for
    provisioning scripts and headless creation (``--no-attach``).
    """
    launch_cockpit(workspace, session=session, ledger=ledger, attach=attach)


def cockpit_main(
    workspace: Annotated[
        Path, typer.Option("--workspace", help="Directory the agent works in.")
    ] = _DOT,
) -> None:
    """(internal) Top-pane loop: banner, chat, Enter-to-relaunch."""
    workspace = workspace.resolve()
    # The say box below is the single input: hide chat's own input frame. Chat
    # listens to the workspace say inbox (the shared POST /say contract), so the
    # box's messages arrive as real input — no keystroke injection. While a web
    # app serves the workspace they are its own, and chat says so (ADR-0346).
    # ZAKCODE_COCKPIT_PANE marks the child as already-inside-the-cockpit, which is
    # what stops `zakcode cli`'s self-elevation from recursing.
    pin_grant_in_environment()  # the chat child gets this pane's launch grant (ADR-0448)
    env = {**os.environ, "ZAKCODE_INPUT_FRAME": "off", "ZAKCODE_COCKPIT_PANE": "1"}
    while True:
        console.clear()
        _print_cockpit_banner(workspace)
        hook = _banner_hook(workspace)
        if hook is not None:
            subprocess.run([str(hook)], cwd=workspace, check=False)
        # Ctrl-C in this pane must reach ONLY chat (which handles it: interrupt a
        # running reply, double-press to exit). Without this, the same SIGINT also
        # raises KeyboardInterrupt here, the relaunch loop dies, and the pane
        # command's kill-session closes the whole cockpit over one interrupted reply.
        prev = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            subprocess.run(
                [*_self_invocation(), "cli"],
                cwd=workspace,
                env=env,
                check=False,
                preexec_fn=_restore_sigint if os.name == "posix" else None,
            )
        finally:
            signal.signal(signal.SIGINT, prev)
        console.print(
            "── chat exited · press Enter to relaunch · Ctrl-C to close this pane ──",
            style="notice.dim",
        )
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            break


def cockpit_say_box(
    workspace: Annotated[
        Path, typer.Option("--workspace", help="Workspace whose say inbox to feed.")
    ] = _DOT,
    ledger: Annotated[Path | None, typer.Option("--ledger", help="Ledger JSONL path.")] = None,
    operator: Annotated[
        str | None, typer.Option("--operator", help="Provenance label (default user@host).")
    ] = None,
) -> None:
    """(internal) Bottom-pane loop: read a message, ledger it, drop it in the say inbox.

    One :class:`SayBoxEditor` serves the whole loop (ADR-0119): a large paste
    collapses into a token that expands on send, the box keeps a history across
    messages and sessions, the pane grows with the text, and the status of the last
    send lives in the editor's toolbar. Bracketed paste is enabled on the fallback
    reader too, so a multi-line paste arrives as ONE message either way. Single-slot
    semantics: while the agent is mid-turn with a message already waiting, a new one
    is refused with a clear notice (identical to POST /say's 429) instead of
    silently stacking.
    """
    from zakcode.cli import _prepare_interactive_terminal

    _prepare_interactive_terminal()
    root = workspace.resolve()
    inbox = say_path(root)
    interrupt_fp = interrupt_path(root)
    ledger_path = ledger if ledger is not None else _default_ledger()
    editor = _make_editor(inbox, interrupt_fp)
    last = ""
    carry = ""  # half-typed text preserved across an Esc-stop
    while True:
        console.clear()
        _clear_own_scrollback()
        if editor is not None:
            editor.status = last
        elif last:
            console.print(last, style="notice.dim")
        try:
            kind, line = _say_box_prompt(inbox, interrupt_fp, default=carry, editor=editor)
        except EOFError:
            time.sleep(1)
            continue
        except KeyboardInterrupt:
            raise typer.Exit(code=0) from None
        carry = ""
        stamp = time.strftime("%H:%M")
        if kind == "interrupt-sent":
            last = f"⏹ stop signal sent — {_stopping(root)} {stamp}"
            carry = line
            continue
        if not line.strip():
            continue
        if not write_say(inbox, line):
            last = f"⏳ agent is busy — previous message still pending; esc recalls it {stamp}"
            carry = line
            continue
        _append_ledger(ledger_path, line, via="cockpit-say-box", operator=operator)
        lines = line.count("\n") + 1
        where = _destination(root)
        routed = f" → {where}" if where else ""
        last = f"✓ sent{routed} ({lines} lines) {stamp}" if lines > 1 else f"✓ sent{routed} {stamp}"


def say(
    text: Annotated[str, typer.Argument(help="The message to deliver to the agent.")],
    workspace: Annotated[
        Path, typer.Option("--workspace", "-w", help="Workspace whose say inbox to write.")
    ] = _DOT,
    url: Annotated[
        str | None,
        typer.Option(
            "--url", help="POST to a zakcode webapp daemon's /say instead of the local inbox."
        ),
    ] = None,
    ledger: Annotated[Path | None, typer.Option("--ledger", help="Ledger JSONL path.")] = None,
    operator: Annotated[
        str | None, typer.Option("--operator", help="Provenance label (default user@host).")
    ] = None,
) -> None:
    """Send one ledgered message to a running agent through the say inbox.

    ONE contract everywhere: locally this writes ``<workspace>/.say``; with ``--url``
    it POSTs the daemon's ``/say`` (bearer token from ``ZAKCODE_AUTH_TOKEN`` if set),
    which writes the same file on the daemon's side. Whatever consumes the inbox —
    an interactive chat in say-inbox mode (the cockpit's pane), or the serve
    driver — receives it as its next message. Single slot: a message already
    pending refuses this one; send again when the agent has picked it up.
    """
    if url:
        import httpx

        token = os.environ.get("ZAKCODE_AUTH_TOKEN")
        headers = {"Authorization": f"Bearer {token}"} if token else None
        try:
            resp = httpx.post(
                f"{url.rstrip('/')}/say", json={"text": text}, headers=headers, timeout=10.0
            )
        except httpx.HTTPError as exc:
            notice_error(console, "daemon unreachable", str(exc))
            raise typer.Exit(code=1) from None
        if resp.status_code == 429:
            notice_error(
                console, "a message is already pending", "wait for the agent to pick it up"
            )
            raise typer.Exit(code=1)
        if resp.status_code != 200:
            notice_error(console, f"daemon refused ({resp.status_code})", resp.text[:200])
            raise typer.Exit(code=1)
        where = None
    else:
        root = workspace.resolve()
        if not write_say(say_path(root), text):
            notice_error(
                console, "a message is already pending", "wait for the agent to pick it up"
            )
            raise typer.Exit(code=1)
        where = _destination(root)
    ledger_path = ledger if ledger is not None else _default_ledger()
    _append_ledger(ledger_path, text, via="zakcode-say", operator=operator)
    notice_info(console, f"sent to {where}" if where else "sent")


def interrupt(
    workspace: Annotated[
        Path, typer.Option("--workspace", "-w", help="Workspace whose agent to stop.")
    ] = _DOT,
) -> None:
    """Stop the workspace's running agent turn (the file-based twin of Ctrl-C).

    Writes ``<workspace>/.interrupt``; the running chat consumes it within a
    moment and halts its current turn exactly as a keyboard Ctrl-C would —
    the transcript keeps everything up to the stop, and the prompt returns.
    Idempotent; an idle agent clears the signal without acting on it.
    """
    root = workspace.resolve()
    request_interrupt(interrupt_path(root))
    notice_info(console, f"stop signal sent — {_stopping(root)} within a moment")


def register_cockpit_commands(app: typer.Typer) -> None:
    # `cockpit` is plumbing, not a user choice: chat elevates itself into it.
    app.command(hidden=True)(cockpit)
    app.command()(say)
    app.command()(interrupt)
    app.command(name="cockpit-main", hidden=True)(cockpit_main)
    app.command(name="cockpit-say-box", hidden=True)(cockpit_say_box)
