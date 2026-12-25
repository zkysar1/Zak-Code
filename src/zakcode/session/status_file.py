"""A live process status file: one JSON file per running session that an outside
observer (a monitor script, a person over ssh) can read to learn what the process
is doing right now, since when, and whether it is making progress.  The file is
``<zakcode home>/status/<session id>.json``; ``zakcode status`` reads them.

Privacy is a hard rule: no model text, thinking text, prompts, user input, tool
arguments, tool output, or file contents ever appear in this file.  Only enums,
numbers, timestamps, the tool name, the model name, and paths.

The writer is fully fire-and-forget: every public function swallows every error and
debug-logs it.  A status write must NEVER raise into the agent loop or slow a turn.

Liveness is judged by staleness alone — never by pid probes, which are unsafe on
Windows (``os.kill(pid, 0)`` terminates the target).  A daemon thread refreshes
``updated_at`` every 30 seconds while the process lives; an observer treats a file
not updated for 120 seconds as stale (the process is gone or wedged).

Cross-repo: the framework's ``core/scripts/abandoned_sessions.py`` reads ``session``, ``state`` and
``updated_at`` to tell whether a session is gone, and its ``worker-rotate.sh`` reads these files to
tell whether a turn is running. Change the directory, those names or the time format together.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ParamSpec

from zakcode.config import zakcode_home

logger = logging.getLogger(__name__)

_P = ParamSpec("_P")


def _never_raises(method: Callable[_P, None]) -> Callable[_P, None]:
    """Make a writer transition swallow every error, logging it at debug.

    The transitions run inside the agent loop: per streamed token, and from a turn's
    ``except`` clauses, where an error would REPLACE the exception the turn is
    actually leaving by. The file is an observer's convenience; it must never cost
    the loop anything.
    """

    @functools.wraps(method)
    def guarded(*args: _P.args, **kwargs: _P.kwargs) -> None:
        try:
            method(*args, **kwargs)
        except Exception:  # noqa: BLE001 — the writer must never raise
            name = getattr(method, "__name__", "transition")
            logger.debug("status: %s failed", name, exc_info=True)

    return guarded


# ── constants ────────────────────────────────────────────────────────────────

#: Status file schema version.
SCHEMA_VERSION = 1

#: How often the daemon thread rewrites ``updated_at`` (seconds).
REFRESH_INTERVAL_SECONDS = 30.0

#: A file not updated within this window is considered stale by readers.
STALE_THRESHOLD_SECONDS = 120.0

#: Minimum interval between throttled progress writes during streaming (seconds).
STREAM_PROGRESS_INTERVAL_SECONDS = 5.0

#: Status files older than this are pruned on startup (seconds).
PRUNE_AGE_SECONDS = 7 * 24 * 60 * 60  # 7 days

#: Valid process states.
STATES = frozenset({"idle", "working", "model_call", "tool", "restarting", "exited"})


def _now_iso() -> str:
    """UTC ISO-8601 timestamp (no microseconds — human-readable)."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def status_dir() -> Path:
    """The directory holding per-session status files."""
    return zakcode_home() / "status"


def _wakeup_field(due_at_epoch: float | None) -> dict[str, str] | None:
    """The ``wakeup`` field for a wake-up due at ``due_at_epoch``, or ``None`` for none.

    A value that is not a valid time also reads as ``None``: the writer never raises.
    """
    if due_at_epoch is None:
        return None
    try:
        dt = datetime.fromtimestamp(due_at_epoch, tz=UTC)
    except (OverflowError, OSError, TypeError, ValueError):
        return None
    return {"due_at": dt.strftime("%Y-%m-%dT%H:%M:%SZ")}


def _carried_last_turn(path: Path) -> dict[str, str] | None:
    """The ``last_turn`` a previous process for the same session left at ``path``.

    A build restart resumes the session in a fresh process, which writes a new file at the
    same path. Only a file with no turn open (``turn`` null) is trusted: there ``last_turn``
    is how the last turn really ended, ``interrupted`` and ``error`` included, with its real
    end time. That holds at an idle prompt, after a restart or exit between turns, and in a
    side call made at the prompt. The ``turn`` field is the test, not the state, because a
    side call at the prompt reads ``model_call`` and a restart keeps an open turn. A file
    with a turn still open (the process died, or restarted, in one) says nothing about how
    that turn ended, so nothing is carried. The session record is no substitute: its stop
    reason moves only when a turn ends normally, so after an interrupted turn it still names
    an older one. ``None`` when there is nothing to carry. Never raises.
    """
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(old, dict) or old.get("turn") is not None:
            return None
        last = old.get("last_turn")
        if not isinstance(last, dict):
            return None
        reason, ended = last.get("stop_reason"), last.get("ended_at")
        if not (isinstance(reason, str) and reason and isinstance(ended, str)):
            return None
        return {"ended_at": ended, "stop_reason": reason}
    except Exception:  # noqa: BLE001 — a missing or unreadable file carries nothing
        return None


#: Where the session's plan stands (ADR-0277): the id of the step to work on, ``None`` when no
#: step is open, and when the plan last moved as an ISO-8601 time, ``""`` when not known. The id
#: is the plan's own structural number (``"2.1"``), never a title the model wrote.
PlanPosition = tuple[str | None, str]
#: Reads the plan's position at the moment of a transition; ``None`` when there is no plan.
PlanSource = Callable[[], PlanPosition | None]


def _status_stamp(iso: str) -> str | None:
    """``iso``, any ISO-8601 time such as the plan's ``+00:00`` stamps, in this file's
    ``YYYY-MM-DDTHH:MM:SSZ`` form; ``None`` for an empty or unreadable value. A time with no
    offset is taken as UTC, which is how the plan stamps its history."""
    if not iso:
        return None
    try:
        dt = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ── atomic write helper ─────────────────────────────────────────────────────


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    """Write ``data`` as JSON to ``path`` atomically: temp file + os.replace.

    On Windows ``os.replace`` can fail while a reader has the file open (the
    target cannot be replaced while another handle holds it); retry once after
    a brief sleep, then skip the write.  Never raises.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    except OSError as exc:
        logger.debug("status: failed to write temp file %s: %s", tmp, exc)
        return
    for attempt in range(2):
        try:
            os.replace(tmp, path)
            return
        except OSError:
            if attempt == 0:
                time.sleep(0.05)
    # Both attempts failed — clean up the temp file.
    with contextlib.suppress(OSError):
        tmp.unlink()
    logger.debug("status: os.replace failed for %s (skipped)", path)


# ── startup prune ────────────────────────────────────────────────────────────


def _prune_stale_files(directory: Path) -> None:
    """Best-effort deletion of status files not updated for 7 days."""
    try:
        if not directory.is_dir():
            return
        now = time.time()
        for entry in directory.iterdir():
            if entry.suffix != ".json":
                continue
            try:
                if now - entry.stat().st_mtime > PRUNE_AGE_SECONDS:
                    entry.unlink()
            except OSError:
                pass
    except OSError:
        pass


# ── the writer ───────────────────────────────────────────────────────────────


class StatusFileWriter:
    """Maintains a single ``<status_dir>/<session_id>.json`` for this process.

    Construction alone writes nothing.  Call :meth:`start` once the session is
    known; after that, call the transition methods as the process state changes.
    The writer swallows every error and is fully re-entrant from any thread.

    Session binding: :meth:`start` records the owning ``session_id``; every
    transition method takes a ``session_id`` argument and is a no-op when it
    differs from the owning session.  This prevents a nested sub-agent loop
    (which creates its own ``Session``) from clobbering the top-level status.
    :meth:`rebind` moves the binding when the REPL swaps its own session
    (``/clear``, ``/resume``).  The one exception is a sub-agent registered through
    :meth:`sub_agent`: its model calls are counted into the ``delegation`` field, and
    nothing else it does reaches the file.

    The daemon refresher thread (matching the BusyLease pattern in
    ``say_inbox.py``) keeps ``updated_at`` fresh so an observer can judge
    liveness by staleness alone — no pid probes.
    """

    def __init__(self) -> None:
        self._path: Path | None = None
        self._lock = threading.Lock()
        # Serializes file writes. The loop and the refresher thread both write, through one
        # temp file name, so two overlapping writes could otherwise rename a half-written
        # temp file into place, or land the older of two snapshots last.
        self._write_lock = threading.Lock()
        self._data: dict[str, Any] = {}
        self._refresher: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._last_progress_write: float = 0.0
        self._started = False
        self._session_id: str | None = None
        self._running_tools: int = 0
        self._side_calls: int = 0
        self._plan_source: PlanSource | None = None
        # The sub-agents running now (:meth:`sub_agent`), each by its session id with the number
        # of its model calls out. A sub-agent that leaves with a call open takes that call with
        # it, so the file's ``in_flight`` never keeps one nothing is waiting on.
        self._sub_agents: dict[str, int] = {}

    # ── lifecycle ────────────────────────────────────────────────────────

    def start(
        self,
        *,
        session_id: str,
        workspace: str,
        model: str,
        build: str | None,
        wakeup_due_at: float | None = None,
    ) -> None:
        """Begin writing the status file.  Called once per process lifetime.

        Prunes old status files, writes the initial ``idle`` state, starts the
        daemon refresher thread, and registers an atexit handler that writes
        ``exited``.  If ``wakeup_due_at`` is provided (epoch seconds), the
        initial state includes the pending wake-up.  If any of that fails the
        writer stays unstarted, so every later call is a no-op.

        A process that resumes a session (a build restart does) finds the file
        the previous process left for it, and the initial ``last_turn`` is
        carried from there (``_carried_last_turn``), so a stopped session still
        says how its last turn ended.  ``since`` stays this process's start.
        """
        if self._started:
            return
        try:
            self._started = True
            self._session_id = session_id
            sdir = status_dir()
            _prune_stale_files(sdir)
            self._path = sdir / f"{session_id}.json"
            now_iso = _now_iso()
            self._data = {
                "v": SCHEMA_VERSION,
                "pid": os.getpid(),
                "build": build or "",
                "session": session_id,
                "workspace": workspace,
                "model": model,
                "state": "idle",
                "since": now_iso,
                "updated_at": now_iso,
                "turn": None,
                "call": None,
                "tool": None,
                "delegation": None,
                "plan": None,
                "wakeup": _wakeup_field(wakeup_due_at),
                "last_turn": _carried_last_turn(self._path),
            }
            self._write()

            # Daemon refresher: rewrite updated_at every REFRESH_INTERVAL_SECONDS.
            self._stop_event.clear()
            self._refresher = threading.Thread(
                target=self._refresh_loop, daemon=True, name="status-refresher"
            )
            self._refresher.start()
            atexit.register(self._on_exit)
        except Exception:  # noqa: BLE001 — the writer must never raise
            logger.debug("status: start failed; no status file for this process", exc_info=True)
            self._started = False
            self._path = None

    def _refresh_loop(self) -> None:
        """Daemon thread: touch ``updated_at`` periodically so an observer can
        detect liveness by staleness alone."""
        while not self._stop_event.wait(REFRESH_INTERVAL_SECONDS):
            with self._lock:
                if self._data.get("state") == "exited":
                    break
                self._data["updated_at"] = _now_iso()
            self._write()

    def _on_exit(self) -> None:
        """atexit handler: write the ``exited`` state."""
        self.set_exited()

    # ── internal write ───────────────────────────────────────────────────

    def _write(self) -> None:
        """Persist the current data dict.  Never raises."""
        if self._path is None:
            return
        try:
            with self._write_lock:
                _atomic_write(self._path, self._data)
        except Exception:  # noqa: BLE001 — the writer must never raise
            logger.debug("status: write failed for %s", self._path, exc_info=True)

    def _owns(self, session_id: str) -> bool:
        """True when ``session_id`` matches the bound session."""
        return self._started and session_id == self._session_id

    def _plan_field(self) -> dict[str, str | None] | None:
        """The ``plan`` object, read now through the source the turn handed over: ``active``,
        the step to work on, and ``moved_at``, when the plan last moved (ADR-0277). ``None``
        with no plan, before any turn has handed a source over, or when the source fails.

        Called only from transitions, which the loop makes on its own thread, so the plan is
        never read while the loop is changing it. The refresher thread does not call it.
        """
        if self._plan_source is None:
            return None
        try:
            position = self._plan_source()
        except Exception:  # noqa: BLE001 — the writer must never raise
            logger.debug("status: reading the plan failed", exc_info=True)
            return None
        if position is None:
            return None
        active, moved_at = position
        return {"active": active, "moved_at": _status_stamp(moved_at)}

    # ── state transitions ────────────────────────────────────────────────

    @_never_raises
    def set_idle(self, session_id: str, *, stop_reason: str | None = None) -> None:
        """Transition to ``idle``.  If ``stop_reason`` is given, fill ``last_turn``."""
        with self._lock:
            if not self._owns(session_id):
                return
            now_iso = _now_iso()
            self._data["state"] = "idle"
            self._data["since"] = now_iso
            self._data["updated_at"] = now_iso
            self._data["call"] = None
            self._data["tool"] = None
            self._running_tools = 0
            if stop_reason is not None:
                self._data["last_turn"] = {"ended_at": now_iso, "stop_reason": stop_reason}
            self._data["turn"] = None
            self._data["plan"] = self._plan_field()  # the conclusion can close a step
        self._write()

    @_never_raises
    def set_turn_start(self, session_id: str, *, plan: PlanSource | None = None) -> None:
        """A new turn is starting — state goes to ``working``.

        ``plan`` reads where the session's plan stands (ADR-0277). The writer keeps it and
        reads the plan again at each transition after which it can have moved: here, at a
        model call's start (the tools before it may have moved it), at a tool's end, and when
        the turn ends. A turn start without one keeps the source already held.
        """
        with self._lock:
            if not self._owns(session_id):
                return
            now_iso = _now_iso()
            self._data["state"] = "working"
            self._data["since"] = now_iso
            self._data["updated_at"] = now_iso
            self._data["turn"] = {
                "started_at": now_iso,
                "model_calls": 0,
                "tool_calls": 0,
            }
            self._data["call"] = None
            self._data["tool"] = None
            self._running_tools = 0
            if plan is not None:
                self._plan_source = plan
            self._data["plan"] = self._plan_field()
        self._write()

    @_never_raises
    def leave_turn(self, session_id: str, reason: str) -> None:
        """The turn unwound by an exception — record ``reason`` and go ``idle``.

        ``reason`` is ``"interrupted"`` or ``"error"``. Called when an exception unwinds
        ``arun_turn`` / ``astream_turn``, so the file never stays in ``working`` /
        ``tool`` / ``model_call`` after the turn is gone. A no-op when no turn is open:
        a turn that already ended keeps the stop reason it ended with.
        """
        with self._lock:
            if not self._owns(session_id) or self._data.get("turn") is None:
                return
            now_iso = _now_iso()
            self._data["state"] = "idle"
            self._data["since"] = now_iso
            self._data["updated_at"] = now_iso
            self._data["call"] = None
            self._data["tool"] = None
            self._running_tools = 0
            self._data["last_turn"] = {"ended_at": now_iso, "stop_reason": reason}
            self._data["turn"] = None
            self._data["plan"] = self._plan_field()
        self._write()

    @_never_raises
    def set_model_call_start(self, session_id: str, *, model: str = "") -> None:
        """The loop is entering a model call (waiting for the provider).

        If ``model`` is provided, the top-level ``model`` field is updated too
        (tracks provider failover without a separate call).
        """
        if self._sub_agent_call(session_id, started=True):
            return
        with self._lock:
            if not self._owns(session_id):
                return
            now_iso = _now_iso()
            self._data["state"] = "model_call"
            self._data["since"] = now_iso
            self._data["updated_at"] = now_iso
            self._data["call"] = {
                "started_at": now_iso,
                "first_output_at": None,
                "phase": "waiting",
                "model": model or self._data.get("model", ""),
                "thinking_chars": 0,
                "text_chars": 0,
                "tool_call_chars": 0,
            }
            self._data["tool"] = None
            if model:
                self._data["model"] = model
            if self._data.get("turn") is not None:
                self._data["turn"]["model_calls"] = self._data["turn"].get("model_calls", 0) + 1
            self._data["plan"] = self._plan_field()
        self._write()

    @_never_raises
    def on_thinking_delta(self, session_id: str, text: str) -> None:
        """A thinking delta arrived during a model call."""
        with self._lock:
            if not self._owns(session_id) or self._data.get("call") is None:
                return
            call = self._data["call"]
            was_first = call["first_output_at"] is None
            if was_first:
                call["first_output_at"] = _now_iso()
            prev_phase = call["phase"]
            call["phase"] = "thinking"
            call["thinking_chars"] = call.get("thinking_chars", 0) + len(text)
        # Write immediately on first output or phase change; throttle counter-only.
        if was_first or prev_phase != "thinking":
            self._write()
        else:
            self._throttled_write()

    @_never_raises
    def on_text_delta(self, session_id: str, text: str) -> None:
        """A text delta arrived during a model call."""
        with self._lock:
            if not self._owns(session_id) or self._data.get("call") is None:
                return
            call = self._data["call"]
            was_first = call["first_output_at"] is None
            if was_first:
                call["first_output_at"] = _now_iso()
            prev_phase = call["phase"]
            call["phase"] = "text"
            call["text_chars"] = call.get("text_chars", 0) + len(text)
        if was_first or prev_phase != "text":
            self._write()
        else:
            self._throttled_write()

    @_never_raises
    def on_tool_call_delta(self, session_id: str, text: str) -> None:
        """A tool-call argument delta arrived during a model call."""
        with self._lock:
            if not self._owns(session_id) or self._data.get("call") is None:
                return
            call = self._data["call"]
            was_first = call["first_output_at"] is None
            if was_first:
                call["first_output_at"] = _now_iso()
            prev_phase = call["phase"]
            call["phase"] = "tool_call"
            call["tool_call_chars"] = call.get("tool_call_chars", 0) + len(text)
        if was_first or prev_phase != "tool_call":
            self._write()
        else:
            self._throttled_write()

    @_never_raises
    def set_model_call_end(self, session_id: str) -> None:
        """The model call finished — state goes to ``working`` (turn still open)."""
        if self._sub_agent_call(session_id, started=False):
            return
        with self._lock:
            if not self._owns(session_id):
                return
            now_iso = _now_iso()
            self._data["state"] = "working"
            self._data["since"] = now_iso
            self._data["updated_at"] = now_iso
            self._data["call"] = None
        self._write()

    @contextlib.contextmanager
    def side_call(self, session_id: str, kind: str, *, model: str = "") -> Iterator[None]:
        """Show a side call as a ``model_call`` whose ``call.kind`` names it, for the span of
        the ``with`` block.

        A side call is a model call outside the conversation: the compaction summary, the
        completion critic, the plan critique, the quality gate, the difficulty classifier, a
        deliberation. ``kind`` is the name its usage is recorded under (``Usage.side_call``) and
        ``model`` the model it goes to. Unmarked, the file kept its last state through the call:
        measured on a worker session, an 11-minute compaction read as ``working`` with its call
        and tool counts, which an outside monitor rendered as a turn between steps.

        The turn's ``model_calls`` counts the conversation's own calls and is left alone, and so
        is the top-level ``model``, which names the conversation's model. On the way out the
        state is worked out again from what is still open, because a side call does not always
        start from ``working``: the plan critique runs inside the plan tool and a deliberation
        inside the deep-think tool, and ``/compact`` compacts at the prompt. Side calls can
        overlap, since a deliberation asks for its samples at once, so the file leaves the side
        call only when the last one still out has ended. Bound to the owning session like every
        transition, so a nested run's side calls never touch the file, except that a registered
        sub-agent's (:meth:`sub_agent`) are counted into ``delegation`` as model calls.
        """
        self._side_call_start(session_id, kind, model)
        try:
            yield
        finally:
            self._side_call_end(session_id)

    @_never_raises
    def _side_call_start(self, session_id: str, kind: str, model: str) -> None:
        if self._sub_agent_call(session_id, started=True):
            return
        with self._lock:
            if not self._owns(session_id):
                return
            self._side_calls += 1
            now_iso = _now_iso()
            self._data["state"] = "model_call"
            self._data["since"] = now_iso
            self._data["updated_at"] = now_iso
            # The same keys as a conversation call's, plus ``kind``. A running tool is kept: the
            # side call may be part of it, and the tool is what the state goes back to.
            self._data["call"] = {
                "started_at": now_iso,
                "first_output_at": None,
                "phase": "waiting",
                "model": model or self._data.get("model", ""),
                "kind": kind,
                "thinking_chars": 0,
                "text_chars": 0,
                "tool_call_chars": 0,
            }
        self._write()

    @_never_raises
    def _side_call_end(self, session_id: str) -> None:
        if self._sub_agent_call(session_id, started=False):
            return
        with self._lock:
            if not self._owns(session_id):
                return
            self._side_calls = max(0, self._side_calls - 1)
            if self._side_calls:
                return  # another side call is still out, and the file stays on it
            now_iso = _now_iso()
            if self._running_tools > 0:
                self._data["state"] = "tool"
            elif self._data.get("turn") is not None:
                self._data["state"] = "working"
            else:
                self._data["state"] = "idle"
            self._data["since"] = now_iso
            self._data["updated_at"] = now_iso
            self._data["call"] = None
        self._write()

    @contextlib.contextmanager
    def sub_agent(self, session_id: str) -> Iterator[None]:
        """Show a delegated sub-agent's model calls in the file, for the span of the ``with``
        block (ADR-0444).

        A sub-agent runs on a session of its own, so each of its transitions is a no-op here
        (bound to the owning session), and a delegation that ran for hours left the file at
        ``tool`` with nothing in it that moved: a slow delegation and a hung one read the same
        to an outside observer. While the block runs, ``session_id`` is registered and its model
        calls, side calls included, are counted into the ``delegation`` field: the sub-agents
        running, the calls started, the calls out now, and when the latest call started and
        ended. Nothing else a sub-agent does reaches the file, and the top-level session's own
        fields stay as they were. The sub-agents of one delegation run side by side, so the
        field is the total over those running, and it reads ``None`` again when the last one
        ends, and when the process exits or the session is swapped (:meth:`rebind`). A no-op
        before :meth:`start`.
        """
        self._sub_agent_start(session_id)
        try:
            yield
        finally:
            self._sub_agent_end(session_id)

    @_never_raises
    def _sub_agent_start(self, session_id: str) -> None:
        with self._lock:
            if not self._started or session_id in self._sub_agents:
                return
            now_iso = _now_iso()
            if not self._sub_agents:  # the first sub-agent of a delegation opens the field
                self._data["delegation"] = {
                    "started_at": now_iso,
                    "running": 0,
                    "model_calls": 0,
                    "in_flight": 0,
                    "last_call_started_at": None,
                    "last_call_ended_at": None,
                }
            self._sub_agents[session_id] = 0
            self._data["delegation"]["running"] = len(self._sub_agents)
            self._data["updated_at"] = now_iso
        self._write()

    @_never_raises
    def _sub_agent_end(self, session_id: str) -> None:
        with self._lock:
            if self._sub_agents.pop(session_id, None) is None:
                return
            if self._sub_agents:
                field = self._data["delegation"]
                field["running"] = len(self._sub_agents)
                field["in_flight"] = sum(self._sub_agents.values())
            else:
                self._data["delegation"] = None
            self._data["updated_at"] = _now_iso()
        self._write()

    def _sub_agent_call(self, session_id: str, *, started: bool) -> bool:
        """Count one model call of a registered sub-agent into ``delegation``, and say whether
        ``session_id`` is one: the caller does nothing more for it, and handles any other
        session as before."""
        with self._lock:
            if session_id not in self._sub_agents:
                return False
            field = self._data["delegation"]
            now_iso = _now_iso()
            if started:
                self._sub_agents[session_id] += 1
                field["model_calls"] += 1
                field["last_call_started_at"] = now_iso
            else:
                self._sub_agents[session_id] = max(0, self._sub_agents[session_id] - 1)
                field["last_call_ended_at"] = now_iso
            field["in_flight"] = sum(self._sub_agents.values())
            self._data["updated_at"] = now_iso
        self._write()
        return True

    @_never_raises
    def set_tool_start(self, session_id: str, name: str) -> None:
        """A tool is starting execution.  Concurrent tools are counted."""
        with self._lock:
            if not self._owns(session_id):
                return
            now_iso = _now_iso()
            self._running_tools += 1
            self._data["state"] = "tool"
            self._data["since"] = now_iso
            self._data["updated_at"] = now_iso
            self._data["tool"] = {
                "name": name,
                "started_at": now_iso,
                "running": self._running_tools,
            }
            self._data["call"] = None
            if self._data.get("turn") is not None:
                self._data["turn"]["tool_calls"] = self._data["turn"].get("tool_calls", 0) + 1
        self._write()

    @_never_raises
    def set_tool_end(self, session_id: str) -> None:
        """A tool finished execution.  When no tools remain, go to ``working``."""
        with self._lock:
            if not self._owns(session_id):
                return
            now_iso = _now_iso()
            self._running_tools = max(0, self._running_tools - 1)
            if self._running_tools == 0:
                self._data["state"] = "working"
                self._data["tool"] = None
            else:
                if self._data.get("tool") is not None:
                    self._data["tool"]["running"] = self._running_tools
            self._data["since"] = now_iso
            self._data["updated_at"] = now_iso
            self._data["plan"] = self._plan_field()  # the plan tool moves it
        self._write()

    @_never_raises
    def set_wakeup(self, session_id: str | None, due_at_epoch: float | None) -> None:
        """Update the pending wake-up: ``due_at_epoch`` as ISO-8601, or clear it.

        Bound to the owning session like every transition: a nested run's wake-up slot
        must not write the top-level session's wake-up.
        """
        with self._lock:
            if session_id is None or not self._owns(session_id):
                return
            self._data["wakeup"] = _wakeup_field(due_at_epoch)
            self._data["updated_at"] = _now_iso()
        self._write()

    @_never_raises
    def rebind(self, session_id: str, *, wakeup_due_at: float | None = None) -> None:
        """Follow the top-level session to ``session_id`` after ``/clear`` or ``/resume``.

        Every transition is bound to the owning session, so without this each one after the
        swap was a no-op while the refresher kept ``updated_at`` fresh: the file read live
        and stuck in its last state for the rest of the process. The file moves to
        ``<session_id>.json`` so its name still names the session it describes, and it starts
        ``idle``, where the REPL is between turns, with the new session's armed wake-up and
        any ``last_turn`` an earlier process left for it. Only the REPL's session swap calls
        this; a nested run never does, so its updates stay no-ops. A no-op before
        :meth:`start` and for the session already bound.
        """
        with self._lock:
            if not self._started or self._path is None or session_id == self._session_id:
                return
            old_path = self._path
            new_path = old_path.with_name(f"{session_id}.json")
            now_iso = _now_iso()
            self._session_id = session_id
            self._running_tools = 0
            self._side_calls = 0
            self._sub_agents.clear()
            self._plan_source = None
            self._data.update(
                {
                    "session": session_id,
                    "state": "idle",
                    "since": now_iso,
                    "updated_at": now_iso,
                    "turn": None,
                    "call": None,
                    "tool": None,
                    "plan": None,
                    "delegation": None,
                    "wakeup": _wakeup_field(wakeup_due_at),
                    "last_turn": _carried_last_turn(new_path),
                }
            )
            # The swap and the old file's removal happen under the write lock, so a
            # refresher write already under way lands before the unlink, never after it.
            with self._write_lock:
                self._path = new_path
                _atomic_write(new_path, self._data)
                with contextlib.suppress(OSError):
                    old_path.unlink()

    @_never_raises
    def set_restarting(self) -> None:
        """The process is about to ``os.execv`` into a new build."""
        with self._lock:
            if not self._started:
                return
            now_iso = _now_iso()
            self._data["state"] = "restarting"
            self._data["since"] = now_iso
            self._data["updated_at"] = now_iso
        self._write()

    @_never_raises
    def set_exited(self) -> None:
        """Normal interpreter exit — write the final state."""
        self._stop_event.set()
        with self._lock:
            if not self._started:
                return
            now_iso = _now_iso()
            self._data["state"] = "exited"
            self._data["since"] = now_iso
            self._data["updated_at"] = now_iso
            self._data["call"] = None
            self._data["tool"] = None
            self._data["turn"] = None
            self._data["delegation"] = None
            self._running_tools = 0
            self._sub_agents.clear()
        self._write()

    # ── throttled write for streaming progress ───────────────────────────

    def _throttled_write(self) -> None:
        """Write at most once every STREAM_PROGRESS_INTERVAL_SECONDS during streaming."""
        now = time.monotonic()
        if now - self._last_progress_write < STREAM_PROGRESS_INTERVAL_SECONDS:
            return
        self._last_progress_write = now
        self._write()


# ── module-level singleton ───────────────────────────────────────────────────
# The writer is a process singleton: one process, one status file, for the top-level
# session the REPL is on (``rebind`` follows it across /clear and /resume).

_writer = StatusFileWriter()


def get_writer() -> StatusFileWriter:
    """Return the process-global status file writer."""
    return _writer


# ── reader helper (for ``zakcode status``) ───────────────────────────────────


def read_status_files() -> list[dict[str, Any]]:
    """Read all status files from the status directory.  Never raises."""
    sdir = status_dir()
    results: list[dict[str, Any]] = []
    try:
        if not sdir.is_dir():
            return results
        for entry in sorted(sdir.iterdir()):
            if entry.suffix != ".json":
                continue
            try:
                raw = entry.read_text(encoding="utf-8")
                data = json.loads(raw)
                if isinstance(data, dict):
                    results.append(data)
            except (OSError, json.JSONDecodeError):
                pass
    except OSError:
        pass
    return results
