"""The say inbox — ONE contract for handing a running agent its next user message.

A "say" is a single pending user message stored at ``<workspace>/.say``. Every
producer and every consumer in the system speaks this file, so "send a message to
the agent" means exactly one thing regardless of transport or interface:

- ``POST /say`` on ``zakcode webapp`` writes it (the web/watch surface's talk seam).
- ``zakcode say`` and the cockpit's say box write it (terminal surfaces).
- The server's say consumer (:mod:`zakcode.server.app`) takes it as the next turn's message.
- ``zakcode cli`` consumes it between interactive turns (cockpit/say-inbox mode).
- A turn already running takes it at its next iteration boundary (``AgentLoop``, ADR-0051).
- A line typed at a session's OWN REPL while its turn runs does NOT pass through this
  file (ADR-0078): it is handed to that session's agent in-process. The file is the door
  for producers OUTSIDE the process — several sessions can share one workspace, and the
  slot cannot tell which of them a keystroke was meant for.

Semantics (shared by all of the above):

- **Single slot.** One message may be pending. Writing while one is pending is
  refused — the sender waits for the agent to finish its current thought. This is
  the queue discipline, not a failure.
- **Atomic write.** Temp-file + ``os.replace`` so a concurrent reader never sees a
  half-written message.
- **Exactly-once delivery.** Reading consumes (read then delete). A consumer whose
  turn then fails may re-queue via :func:`requeue_say` (newer message wins).
- **Fail-open reads.** Any OS error while reading yields "no say pending".

Two consumers may share a workspace (a runner whose whole night is one turn, and a
cockpit chat pane between its turns): **the turn in flight owns the inbox** — see the
busy marker below (ADR-0060). Between turns, whoever polls first wins — except on a
workspace ``zakcode webapp`` serves, whose slot is the served app's at every moment:
see the served marker below (ADR-0320).
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any

from zakcode.session.atomic_write import write_text_atomic

#: The inbox filename under the workspace root.
SAY_FILENAME = ".say"


def say_path(workspace_root: str | os.PathLike[str]) -> Path:
    """The say-inbox file for a workspace."""
    return Path(workspace_root) / SAY_FILENAME


def write_say(path: Path, text: str) -> bool:
    """Queue ``text`` as the pending say. Returns False (unwritten) while one is pending.

    Atomic temp-write + replace; creates the parent directory if missing.
    """
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return True


def read_say(path: Path) -> str | None:
    """Consume the pending say, if any: read then DELETE (exactly-once). Fail-open."""
    text = peek_say(path)
    if text is not None:
        with contextlib.suppress(OSError):
            path.unlink()
    return text or None


def peek_say(path: Path) -> str | None:
    """The text of the pending say, which stays in the slot. None if there is none, "" if it is
    blank.

    Any file is read, whatever wrote it: one that raised here would never leave the slot, and
    nobody could send another message. A Windows shell's ``>`` can write UTF-16, which its first
    two bytes tell.
    """
    try:
        raw = path.read_bytes()
    except OSError:  # includes FileNotFoundError — no say pending
        return None
    wide = raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    text = raw.decode("utf-16" if wide else "utf-8-sig", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def requeue_say(path: Path, text: str) -> None:
    """Best-effort re-queue of a consumed say after a failed turn.

    Skipped when a newer say already occupies the slot (the newer message wins).
    """
    with contextlib.suppress(OSError):
        write_say(path, text)


def say_pending(path: Path) -> bool:
    """True while a message sits in the inbox unconsumed."""
    return path.exists()


# ── the nudge slot: .nudge, the viewer-suggestion sibling of .say ────────────────────
# Where a say is a MESSAGE ("here is your next input"), a nudge is a viewer SUGGESTION
# ("explore this if it fits"). Same one-contract discipline and the same single-slot
# queue: ``POST /nudge`` writes it, the server folds it into the next turn's preamble at
# turn start, and — since the mid-turn delivery change — the main loop's iteration
# boundary also consumes it mid-turn, so a suggestion left while a run is under way no
# longer starves (and no longer blocks the next one: consuming empties the slot, so a
# second POST /nudge is accepted). The frame it is delivered under lives in the loop
# (member's words); this module owns only the slot's read-then-delete contract.

#: The nudge-slot filename under the workspace root.
NUDGE_FILENAME = ".nudge"


def nudge_path(workspace_root: str | os.PathLike[str]) -> Path:
    """The nudge-slot file for a workspace."""
    return Path(workspace_root) / NUDGE_FILENAME


def read_nudge(path: Path) -> str | None:
    """Consume a queued viewer nudge, if any: read then DELETE (exactly-once). Fail-open.

    The same discipline as :func:`read_say`; a lost nudge must never block a turn.
    """
    try:
        text = path.read_text(encoding="utf-8-sig").strip()  # -sig: a byte-order mark is no text
    except (OSError, ValueError):  # no file, or not one we can read as UTF-8
        return None
    with contextlib.suppress(OSError):
        path.unlink()
    return text or None


def write_nudge(path: Path, text: str) -> bool:
    """Queue ``text`` as the pending viewer nudge. Returns False (unwritten) while one is.

    The writer side of ``POST /nudge``, so the slot's one definition lives here. The
    publish goes through :func:`~zakcode.session.atomic_write.write_text_atomic`, whose
    temp name is unique per call (ADR-0318): a pid-based temp is shared by every thread
    of the server, and two overlapping writers would rename the same temp file, so the
    second found nothing to rename. Creates the parent directory if missing.
    """
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, text + "\n")
    return True


def nudge_pending(path: Path) -> bool:
    """True while the slot holds a nudge :func:`read_nudge` would deliver (a peek, not a take).

    An idle server starts a turn on this answer, so a path that merely exists is not enough:
    a directory, a blank file or one that is not UTF-8 delivers nothing, and two of those are
    never removed, which would start a turn on every beat.
    """
    try:
        return bool(path.read_text(encoding="utf-8-sig").strip())
    except (OSError, ValueError):
        return False


# ── the interrupt file: .say's sibling control signal ──────────────────────────────
# Where a say is a MESSAGE ("here is your next input"), an interrupt is a CONTROL
# signal ("stop the turn you are running"). Same one-contract discipline: any surface
# (Esc in the cockpit say box, `zakcode interrupt`, the server's `POST /interrupt`) writes
# the file; the running chat consumes it mid-turn and stops through the exact same
# path as a keyboard Ctrl-C. Unlike the say slot it is idempotent — writing twice is
# still one stop — and a stale file is cleared (not obeyed) by an idle or starting
# chat, so a leftover signal can never kill a future turn.

#: The interrupt filename under the workspace root.
INTERRUPT_FILENAME = ".interrupt"


def interrupt_path(workspace_root: str | os.PathLike[str]) -> Path:
    """The interrupt-signal file for a workspace."""
    return Path(workspace_root) / INTERRUPT_FILENAME


def request_interrupt(path: Path) -> None:
    """Ask the workspace's running agent to stop its current turn. Idempotent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text("stop\n", encoding="utf-8")
    os.replace(tmp, path)


def take_interrupt(path: Path) -> bool:
    """Consume a pending interrupt request, if any. Fail-open (False on any error)."""
    try:
        path.unlink()
    except OSError:  # includes FileNotFoundError — nothing pending
        return False
    return True


# ── the busy marker: the turn in flight owns the inbox (ADR-0060) ────────────────────
# Two consumers can legitimately share one workspace — a runner whose whole night is
# one turn, and a cockpit chat pane polling the inbox every 0.3 s between ITS turns —
# and the single slot then goes to whoever reads first, which is always the idle one.
# Measured 2026-08-28 (a self-hosted pod): every operator say of a morning reached the
# cockpit pane, none the runner they were steering; one of them was a control command
# that flipped the runner's shared mode file from under it. The marker settles it: a
# main-loop turn claims ``<workspace>/.busy`` for its length and refreshes it while it
# runs; idle consumers stand back while a FRESH marker names another process. The
# holder's own mid-turn poll (ADR-0051) is unaffected, so a say written while the runner
# works lands in the runner at its next iteration boundary. Staleness, not pid
# liveness, is the liveness test: a pid probe is not portable (``os.kill(pid, 0)``
# TERMINATES the target on Windows), and a crashed holder's marker simply ages out.

#: The busy-marker filename under the workspace root. Cross-repo: the env-server's
#: ``SidecarProxyVerticle`` reads this file, and ``.say``, straight from the workspace. Its
#: ``BUSY_MARKER`` and ``BUSY_STALE_MS`` repeat the name and the stale window below.
BUSY_FILENAME = ".busy"
#: A marker older than this names nobody: its holder crashed or hung without releasing.
BUSY_STALE_SECONDS = 120.0
#: How often a holder touches its marker while a turn runs (well inside the stale window).
BUSY_REFRESH_SECONDS = 30.0


def busy_path(workspace_root: str | os.PathLike[str]) -> Path:
    """The busy-marker file for a workspace."""
    return Path(workspace_root) / BUSY_FILENAME


def _read_busy(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def _busy_is_fresh(path: Path) -> bool:
    try:
        return time.time() - path.stat().st_mtime < BUSY_STALE_SECONDS
    except OSError:
        return False


def _busy_is_ours(path: Path) -> bool:
    marker = _read_busy(path)
    return marker is not None and marker.get("pid") == os.getpid()


def busy_elsewhere(path: Path) -> bool:
    """True while a fresh marker names a process other than this one. Fail-open (False)."""
    if not _busy_is_fresh(path):
        return False
    marker = _read_busy(path)
    return marker is not None and marker.get("pid") != os.getpid()


def busy_session_elsewhere(path: Path) -> str | None:
    """The chat whose turn another process's fresh marker names, else None (ADR-0358).
    Fail-open, as :func:`busy_elsewhere` is."""
    if not busy_elsewhere(path):
        return None
    marker = _read_busy(path)
    session = marker.get("session") if marker is not None else None
    return session if isinstance(session, str) else None


def claim_busy(
    path: Path, session_id: str, *, take_over: bool = False, url: str | None = None
) -> bool:
    """Mark this process mid-turn on the workspace.

    False (unclaimed) while another process's fresh marker stands — that turn owns the
    inbox and this one runs without a claim. Never raises: the marker is a routing hint,
    not a gate on the turn. ``take_over`` claims over a fresh foreign marker too: the
    served marker's rule, since a server that starts IS the workspace's server (ADR-0320).
    ``url`` is the served marker's too: where a process on this machine reaches that server
    (ADR-0352).
    """
    if not take_over and busy_elsewhere(path):
        return False
    marker: dict[str, Any] = {"pid": os.getpid(), "session": session_id, "since": time.time()}
    if url is not None:
        marker["url"] = url
    payload = json.dumps(marker)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(payload + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        return False
    return True


def refresh_busy(path: Path) -> None:
    """Keep our marker fresh across a long model call. No-op unless the marker is ours."""
    if _busy_is_ours(path):
        with contextlib.suppress(OSError):
            os.utime(path, None)


def release_busy(path: Path) -> None:
    """Drop our marker at turn end. No-op unless the marker is ours."""
    if _busy_is_ours(path):
        with contextlib.suppress(OSError):
            path.unlink()


#: Which lease of this process claimed each marker last.
_CLAIMED_BY: dict[Path, BusyLease] = {}


class BusyLease:
    """Holds the busy marker for exactly one turn: claim, refresh on a timer, release.

    ``acquire`` claims the marker (or records that another process holds it) and starts
    the refresh task only when held; ``release`` cancels the task and drops the marker,
    unless a later lease of this process has it: a stream that nobody closed lets go of
    its lease when Python collects it, and the next turn may run by then.
    Both are idempotent and never raise.
    """

    def __init__(
        self, path: Path, session_id: str, *, take_over: bool = False, url: str | None = None
    ) -> None:
        self.path = path
        self.session_id = session_id
        self.take_over = take_over
        self.url = url
        self.held = False
        self._task: asyncio.Task[None] | None = None

    async def acquire(self) -> None:
        self.held = claim_busy(self.path, self.session_id, take_over=self.take_over, url=self.url)
        if self.held:
            _CLAIMED_BY[self.path] = self
            self._task = asyncio.create_task(self._keep_fresh())

    async def _keep_fresh(self) -> None:
        while True:
            await asyncio.sleep(BUSY_REFRESH_SECONDS)
            refresh_busy(self.path)

    async def release(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if self.held:
            if _CLAIMED_BY.get(self.path) is self:
                del _CLAIMED_BY[self.path]
                release_busy(self.path)
            self.held = False


# ── the served marker: a served workspace's say slot and interrupt file are the server's ──
# ``zakcode webapp`` runs every turn on the conversation its page has open (ADR-0319), and
# the page names that conversation on every say it sends. The slot cannot carry the name:
# a terminal REPL on the same workspace polls it every 0.3 s between its own turns, against
# the server's 0.5 s beat, and took the page's say ten times in ten (measured 2026-10-16),
# running it in the REPL's own conversation while the page waited on a chat that never
# heard it. The same idle poll clears the interrupt file as a stale signal, and once in
# eight trials it cleared the page's Stop before the served turn read it. So the server
# marks the workspace while its say consumer runs (ADR-0320): ``<workspace>/.served``,
# claimed when the consumer starts, kept fresh by the busy marker's lease and removed when
# the consumer stops. While a fresh one names another process, a REPL reads no say and
# clears, reports or obeys no stop, idle, prompting or mid-turn. Same staleness rule as
# ``.busy``: a server that died stops naming anyone two minutes later. A server that
# starts takes the marker over (``take_over``), so a predecessor that crashed cannot leave
# it unmarked. The marker also names where the server listens (``url``), so a cockpit pane
# on the workspace can show the chat it serves (ADR-0352).

#: The served-marker filename under the workspace root.
#: Cross-repo: the framework's loop driver takes ``url`` from a fresh marker and posts its checks to
#: the server's ``/complete``.
SERVED_FILENAME = ".served"


def served_path(workspace_root: str | os.PathLike[str]) -> Path:
    """The served-marker file for a workspace. :func:`busy_elsewhere` reads it as it reads
    the busy marker: True while a fresh one names a process other than this one."""
    return Path(workspace_root) / SERVED_FILENAME


def served_url(workspace_root: str | os.PathLike[str]) -> str | None:
    """Where the web app serving this workspace from another process listens (ADR-0352).

    The address its fresh served marker names, or None: no fresh marker, one this process
    holds, or one written by a server too old to name its address.
    """
    path = served_path(workspace_root)
    if not busy_elsewhere(path):
        return None
    marker = _read_busy(path)
    url = marker.get("url") if marker is not None else None
    return url if isinstance(url, str) and url.startswith(("http://", "https://")) else None
