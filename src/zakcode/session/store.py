"""Durable session state and on-disk persistence.

A :class:`Session` captures the full conversation history, accumulated token
usage, and the metadata needed to resume work across CLI invocations. The
:class:`SessionStore` persists sessions as one versioned JSON document per
session id, writing atomically so a crash mid-save never corrupts an existing
session file.

Robustness policy (corruption + version drift)
----------------------------------------------
* :meth:`SessionStore.load` of an unknown id raises :class:`SessionNotFound`.
* :meth:`SessionStore.load` of a file that is not valid JSON, or whose JSON does
  not match the session schema, raises :class:`SessionCorruptError`. A failed
  load NEVER deletes or rewrites the file -- the bytes on disk are left exactly
  as they were found so an operator can inspect or recover them.
* Schema version drift is keyed off :data:`CURRENT_SCHEMA_VERSION`:
    - A document whose ``version`` is **less than or equal to** the current
      version loads if it is structurally valid. The schema is append-only, so
      older documents are forward-compatible (missing fields take defaults).
    - A document whose ``version`` is **greater than** the current version (a
      newer/unknown writer) is rejected with :class:`SessionVersionError`,
      because this build cannot safely interpret a schema it does not yet know.
      The file is left untouched.
* :meth:`SessionStore.save` is atomic: the document is rendered fully in memory,
  written to a uniquely-named temp file in the same directory, then
  ``os.replace``-d over the target. If anything fails before the replace, the
  temp file is removed and any pre-existing session file is preserved.
* :meth:`SessionStore.list` returns only the ids of plain ``*.json`` files and
  silently skips in-progress temp files, directories, and unrelated entries.

Cross-repo: the env-server's ``MindSessionFiles`` reads a served workspace's session files
straight from disk to bill the Mind: ``created_at``, ``model``, and of each ``usages`` entry
``model``, ``prompt_tokens``, ``completion_tokens``, ``cache_read_tokens`` and ``cost_usd``. It
counts on ``usages`` being append-only, one entry per model call. The framework's
``core/scripts/assistant-turn-freshness.py`` reads each message's ``role`` and ``created_at`` to
see when the model last answered.
"""

from __future__ import annotations

import builtins
import contextlib
import json
import logging
import ntpath
import os
import shutil
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from zakcode.artifacts import ArtifactRef
from zakcode.background import BackgroundTask
from zakcode.config import zakcode_home
from zakcode.file_questions import exists
from zakcode.messages import Message, ToolResultBlock
from zakcode.session.atomic_write import read_text_retrying, replace_retrying
from zakcode.tasks import TaskNetwork
from zakcode.usage import Usage
from zakcode.wakeup import Wakeup

logger = logging.getLogger(__name__)

#: Highest on-disk schema version this build can write and fully understand.
CURRENT_SCHEMA_VERSION = 1

#: Stop reasons after which a transcript must not be continued verbatim on resume
#: (ADR-0033): the last turn gave up, degenerated, doom-looped, or was sent back by Stop
#: hooks again and again with no progress, and the messages that produced that end are
#: exactly what would be re-fed to the model.
RESUME_COMPACT_STOP_REASONS = frozenset({"gave_up", "degenerated", "doom_loop", "veto_stall"})

#: Suffix marking an in-progress temp file written during an atomic save.
_TMP_SUFFIX = ".tmp"

#: How many turn ends a session keeps (ADR-0361): more than a page draws, and a bound on a
#: document that a long unattended run rewrites at every save.
TURN_ENDS_KEPT = 200

#: How much of a turn's error a turn end keeps. The page draws its first line.
_TURN_END_ERROR_CHARS = 2000


def _new_id() -> str:
    """Return a fresh random session id (uuid4 hex)."""
    return uuid.uuid4().hex


def _is_safe_session_id(session_id: object) -> bool:
    """Whether ``session_id`` is a safe single filename component (cannot escape base_dir).

    Ids the store mints are uuid4 hex; this also accepts other simple tokens but REJECTS
    anything that could traverse out of the sessions directory — path separators, ``..``,
    a ``:`` (Windows drive / NTFS stream), an absolute or UNC path (checked POSIX- AND
    Windows-style on every OS), a NUL byte, or an empty/blank value. ``session_id`` reaches
    here straight from an HTTP request body (``ChatRequest.session_id``), so this is a
    network-facing trust boundary, not a mere sanity check. (audit3 #1)
    """
    if not isinstance(session_id, str) or not session_id.strip():
        return False
    if session_id in (".", ".."):
        return False
    if any(ch in session_id for ch in ("/", "\\", ":", "\x00")):
        return False
    return not (os.path.isabs(session_id) or ntpath.isabs(session_id))


def _now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


class SessionError(Exception):
    """Base class for all session-store load/persist errors."""


class SessionNotFound(SessionError):
    """Raised when a session id has no corresponding file on disk."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        super().__init__(f"No session found with id {session_id!r}")


class SessionCorruptError(SessionError):
    """Raised when a session file exists but cannot be parsed or validated.

    Loading is non-destructive: the underlying file is left exactly as found.
    """

    def __init__(self, session_id: str, reason: str) -> None:
        self.session_id = session_id
        self.reason = reason
        super().__init__(f"Session {session_id!r} is corrupt: {reason}")


class SessionVersionError(SessionError):
    """Raised when a session document is newer than this build understands."""

    def __init__(self, session_id: str, found: int, supported: int) -> None:
        self.session_id = session_id
        self.found = found
        self.supported = supported
        super().__init__(
            f"Session {session_id!r} has schema version {found}, but this build "
            f"supports at most {supported}; upgrade Zak Code to read it"
        )


class TurnEnd(BaseModel):
    """How a turn that did not simply finish ended (ADR-0361).

    The web page draws a turn's end as a row of its own ("provider error — …", "stopped early —
    max iterations", "interrupted"). The row came only from the watch bus, which is in memory, so a
    page reopened after the server restarted drew the turn's words and not how it ended. ``after``
    is how many of the session's messages came before the end: the row goes back in its place by
    count, since two stamps in one tick of Windows' clock compare equal (ADR-0327).
    """

    after: int
    at: str = Field(default_factory=_now_iso)
    stop_reason: str
    error: str = ""
    degraded: bool = False
    open_steps: int = 0


class OpenBatch(BaseModel):
    """What is known about a batch of tool calls whose results are not in the history yet.

    A batch's results enter the history together, once every call has one. Until then they are
    here, in the order of the calls, so a turn that is cut off mid-batch does not lose the ones it
    had (ADR-0456).
    """

    results: list[ToolResultBlock] = Field(default_factory=list)
    #: Whether the call after these reached its tool. Never saved: only the process that runs the
    #: batch knows, so a batch read back from disk says that it may have.
    running: bool = Field(default=True, exclude=True)


class Session(BaseModel):
    """A persistable conversation session.

    Holds the ordered message history plus per-call usage records. The
    ``version`` field tags the on-disk schema so future migrations can detect
    older documents.
    """

    version: int = CURRENT_SCHEMA_VERSION
    id: str = Field(default_factory=_new_id)
    cwd: str
    model: str
    messages: list[Message] = Field(default_factory=list)
    #: User-uploaded files associated with this session. Stored outside the message transcript
    #: so binary intake does not pollute the model history; the web client includes the
    #: workspace path in the user's next prompt when the operator wants the agent to inspect it.
    uploaded_artifacts: list[ArtifactRef] = Field(default_factory=list)
    created_at: str = Field(default_factory=_now_iso)
    usages: list[Usage] = Field(default_factory=list)
    #: The envelope id of the last perception delivered into this session. Every usage
    #: recorded after it carries it (``add_usage``), so spend joins to that perception.
    last_envelope: str = ""
    #: Operator permission grants persisted across restarts (audit P0-2d / D12 / Q5).
    #: Record shape: {kind, tool, args_scope, mode_at_grant, timestamp} — see
    #: ``PermissionPolicy.export_grants``. Schema v1 stays append-only: an OLDER build
    #: simply drops this field on load, which only ever fails SAFE (the operator is
    #: re-asked; a grant is never invented).
    permission_grants: list[dict[str, str]] = Field(default_factory=list)
    #: The live hierarchical task network — the agent's near-term plan (see
    #: :mod:`zakcode.tasks`). Persisted so a multi-step plan spans turns and survives
    #: ``/resume``. Schema v1 stays append-only: an OLDER build drops this field on load
    #: (the plan is simply re-derivable from the conversation), so it only ever fails SAFE.
    task_network: TaskNetwork = Field(default_factory=TaskNetwork)
    #: Staleness tracking for the live plan (issue #32 — the "haunting plan" guard). When an
    #: UNFINISHED plan sits byte-identical across ``_MAX_PLAN_IDLE_TURNS`` consecutive turn-starts
    #: (the model neither advanced nor edited it), the loop drops it as abandoned so it cannot
    #: re-inject + re-nudge + degrade every turn forever. ``plan_signature`` is the last turn-start
    #: ``(id, status, title)`` snapshot; ``plan_idle_turns`` counts consecutive idle turn-starts.
    #: Both reset whenever the plan changes, completes, or is cleared. Schema v1 stays append-only:
    #: an OLDER build drops these and only loses the count (fails SAFE — the plan is simply kept,
    #: the pre-#32 behavior).
    plan_signature: str = ""
    plan_idle_turns: int = 0
    #: ADR-0193: the models whose prompt cache this session MEASURED reusing a whole tail-less
    #: prompt and nothing sent with the per-call tail — while the session runs on one of them
    #: the tail rides every other call — and, per model, the probes that showed no such reuse
    #: (at the limit the model is left alone for good). Persisted because a served mind builds
    #: a loop per turn and must not pay the measurement again each turn. Schema v1 stays
    #: append-only: an older build drops both fields and simply keeps the every-call tail.
    tail_sparse_models: list[str] = Field(default_factory=list)
    tail_probe_misses: dict[str, int] = Field(default_factory=dict)
    #: ADR-0233: what this session is for, its first user message's text, pinned the first
    #: time the system prompt is built after one exists. The guide fold is keyed on it
    #: (ADR-0173). Read from the history instead, it changed at the first compaction, which
    #: summarizes that message away. The system prompt then moved about 51,600 characters in,
    #: and everything after that point was prefilled again. Schema v1 stays append-only: an
    #: older build drops the field and reads the first user message still in the history
    #: (fails SAFE: the pre-ADR-0233 behavior, where a compaction can move the fold).
    task: str = ""
    #: ADR-0260: the text each workspace input put into this session's system prompt (the
    #: identity, the rules, the output style, the skills catalog, the project guides and the
    #: workspace survey), pinned the first time the prompt was built after ``task`` existed.
    #: A restart into a new build, a resume, or a served turn builds the prompt from this
    #: instead of reading the workspace again: any change on disk in between otherwise moved
    #: the prompt, and an engine that caches by exact prefix re-processed the whole
    #: conversation. A compaction clears it, so the prompt catches up with the workspace when
    #: the conversation is being re-processed anyway. Schema v1 stays append-only: an OLDER
    #: build drops the field and reads the workspace at every start (fails SAFE: the
    #: pre-ADR-0260 behavior).
    prompt_inputs: dict[str, str] = Field(default_factory=dict)
    #: ADR-0260: what each pinned input was read from, item by item (a rule, a guide file, a
    #: skill → its text), as this session last knew it. A new loop compares the workspace with
    #: it and tells the model once what changed, since the pinned prompt keeps the old text.
    #: Schema v1 stays append-only: an OLDER build drops the field, and this build then records
    #: the workspace as it finds it and announces nothing (fails SAFE: nothing is invented).
    prompt_input_items: dict[str, dict[str, str]] = Field(default_factory=dict)
    #: Skill paging (ADR-0067 / ADR-0086): per lower-cased skill name, the pages of that skill
    #: the model has HELD — page 1 at the load, later pages as the plan reached them. A section
    #: is finished only once its page was held, so the record must outlive a restart (ADR-0034
    #: execs a new process) and a compaction (the page headers leave the transcript with the
    #: messages they rode in). Schema v1 stays append-only: an OLDER build drops the field and
    #: the loop falls back to the headers still in the transcript plus the sections the plan
    #: has taken up (fails SAFE — nothing already closed is reopened after the fact).
    skill_pages_delivered: dict[str, list[int]] = Field(default_factory=dict)
    #: Skill paging (ADR-0091): per lower-cased skill name, the pages whose section the plan
    #: CLOSED — done after its page was held, or cancelled. A rewrite that drops a closed
    #: section does not reopen the question: the section is neither put back nor delivered
    #: (measured 2026-08-29: /start's cancelled IDLE branches came back pending and arrived
    #: one page per turn while the worker was three skills further on). Schema v1 stays
    #: append-only: an OLDER build drops the field and only forgets the closures (fails
    #: SAFE — at worst a dropped section comes back, the ADR-0075 behavior).
    skill_pages_settled: dict[str, list[int]] = Field(default_factory=dict)
    #: ADR-0386: per rule name, ``[asks, latest]`` — how many times this session asked
    #: ``read_rule`` for the rule (pointers included) and the session-wide number of its latest
    #: ask. A compaction removes every rule text the window fetched, and the loop carries the
    #: most-asked ones across it, so the count must outlive the compaction it orders and the
    #: ADR-0034 restart. Schema v1 stays append-only: an OLDER build drops the field and carries
    #: nothing (fails SAFE — the pre-ADR-0386 behavior, a re-fetch after the compaction).
    rule_reads: dict[str, list[int]] = Field(default_factory=dict)
    #: Resume safety (ADR-0033): the build (``build_info.build_commit()``) that last SAVED this
    #: document, and how its last turn ended (the ``stop_reason``). A resume reads both: a
    #: transcript written by another build — or one whose last turn collapsed (gave_up /
    #: degenerated / doom_loop) — is compacted before it continues, so neither the stale
    #: build's behavior nor the failure carries over verbatim. Schema v1 stays append-only:
    #: an OLDER build drops both on load and only loses the notice; an unstamped document
    #: reads as "an older build" and is compacted (fails SAFE).
    build: str = ""
    last_stop_reason: str = ""
    #: The provider's last REPORTED prompt size and the transcript length it was measured
    #: at (ADR-0077). The pre-call compaction check estimates tokens locally, and id-dense
    #: tool output tokenizes denser than the estimate (~1.6x where it is chars/4), so a 131k
    #: window read as "fine" until the provider rejected it. Anchoring the estimate on this measured
    #: figure — plus only the messages appended since — makes the check track the real
    #: occupancy (system prompt and tools included). Persisted so a RESUME is covered
    #: too: the turn that dies of its context is usually the first after one. Reset on
    #: every compaction (the prefix it measured is gone). Schema v1 stays append-only:
    #: an OLDER build drops both on load and falls back to the bare estimate (fails
    #: SAFE — the pre-ADR-0077 behavior).
    prompt_anchor_tokens: int = 0
    prompt_anchor_index: int = 0
    #: How many of ``messages`` the transcript file already holds (ADR-0206). That file
    #: (``transcripts/<id>.jsonl``, beside this store) is an append-only record: each message
    #: is written once, and this count is what lets the next write start where the last one
    #: stopped — in this process or in the one that resumes the session. A compaction moves
    #: it to the end of the new, shorter list, because the kept tail is already in the file.
    #: Schema v1 stays append-only: an OLDER build drops the field and rewrites the file from
    #: the live history, as every build before ADR-0206 did, so a downgrade loses the record
    #: and nothing else; this build then reads 0 and appends the live history once. At worst
    #: one window is in the file twice. Nothing the model is sent depends on this number.
    transcript_cursor: int = 0
    #: The one scheduled wake-up (ADR-0094): what the session is told at its next idle
    #: prompt on or after ``due_at``. Armed by the ``schedule_wakeup`` tool (replace-slot),
    #: consumed when it fires. Persisted so it survives the ADR-0034 restart into a new
    #: build — a worker parked with an hourly re-poll must still be re-polled by the process
    #: that resumes it. Schema v1 stays append-only: an OLDER build drops the field and the
    #: wake-up is simply lost (fails SAFE — the pre-ADR-0094 behavior, no wake-up at all).
    pending_wakeup: Wakeup | None = None
    #: The skill a turn-end hook last asked the loop to re-enter with, as ``"<name> <args>"``
    #: (ADR-0187). The autonomous-loop sentinel wake-up
    #: resolves to it when it fires, composed by the harness, instead of a prose line asking
    #: the model to remember which skill runs the loop. Persisted: the net is for the process
    #: that resumes this session as much as for this one. Schema v1 stays append-only: an
    #: OLDER build drops it and the sentinel fires as prose (fails SAFE — ADR-0094's line).
    loop_skill: str = ""
    #: Whether the turn now running was opened by a FIRED autonomous-loop sentinel (ADR-0216).
    #: Set when the slot is consumed, cleared when that turn ends. It exists because a sentinel
    #: turn is otherwise indistinguishable from a typed one once the line is in the transcript,
    #: and only a sentinel turn is judged by the repeat guard. Persisted with everything else
    #: here; a restart mid-turn loses the turn too, so the flag has nothing to be wrong about.
    #: Schema v1 stays append-only: an OLDER build drops it and no turn is ever judged (fails
    #: SAFE — the pre-ADR-0216 behavior, where a barren sentinel pair repeats unnoticed).
    sentinel_turn_open: bool = False
    #: How the last sentinel-opened turn ENDED, as :func:`zakcode.wakeup.turn_fingerprint`
    #: (ADR-0216) — the one piece of state in this session that is meant to outlive a turn.
    #: The next sentinel turn is compared against it, and an exact match cancels the sentinel
    #: that turn re-armed instead of letting the pair run again. Persisted deliberately: the
    #: ADR-0034 restart into a new build is precisely when a loop is being kept alive, and a
    #: guard that forgot at every restart would never reach its second sighting.
    #: Schema v1 stays append-only: an OLDER build drops it and the next sighting compares
    #: against nothing, so the guard costs one more repeat (fails SAFE — never a false cancel).
    last_sentinel_outcome: str = ""
    #: Consecutive sentinel firings the PROVIDER failed (ADR-0250): a sentinel turn that ended
    #: ``provider_error`` (or a ``veto_stall`` whose vetoed endings were), or a sentinel the REPL
    #: door held because the provider did not answer its probe. Sizes the next hold's delay
    #: (600 s doubled per failure, clamped at 3600 s); reset to 0 by any sentinel turn that
    #: actually ran. Persisted so the backoff survives the ADR-0034 restart mid-outage. Schema v1
    #: stays append-only: an OLDER build drops it and the next hold starts at 600 s again (fails
    #: SAFE — a shorter wait, never a lost net).
    sentinel_provider_repeats: int = 0
    #: When each stall net behind a ``degenerated`` turn end was armed (ADR-0414), as epoch
    #: seconds, oldest first; the ones out of the window are dropped at the next arm. No more
    #: than ``MAX_COLLAPSE_NETS`` are armed in any ``COLLAPSE_NET_WINDOW_SECONDS``. Times, not a
    #: count, so nothing has to reset it: an entry ages out on its own. Persisted so the bound
    #: holds across the ADR-0034 restart into a new build. Schema v1 stays append-only: an OLDER
    #: build drops the field, and it arms no such net to count.
    collapse_nets_at: list[float] = Field(default_factory=list)
    #: The background commands this session started (ADR-0191): id, command, output and exit
    #: files, pid, and whether the exit was reported. Status is never stored — it is derived
    #: from the files and the pid when read — so a record cannot call a dead task alive.
    #: Persisted so the process that resumes this session (the ADR-0034 restart) still
    #: reports a task the previous one started. Schema v1 stays append-only: an OLDER build
    #: drops the field and only forgets the table — the processes run on and their output
    #: files remain (fails SAFE — nothing is killed, nothing is invented).
    background_tasks: list[BackgroundTask] = Field(default_factory=list)
    #: The name a person gave this conversation in the web page's chat list (ADR-0358), on one
    #: line. Empty until then, and the list titles it by its first ask. Schema v1 stays
    #: append-only: an OLDER build drops the field, and the chat goes back to its first ask as
    #: its title (fails SAFE: the pre-ADR-0358 title, nothing else is lost).
    title: str = ""
    #: How each turn that did not simply finish ended, oldest first: the last
    #: :data:`TURN_ENDS_KEPT` (ADR-0361). Schema v1 stays append-only: an OLDER build drops the
    #: field, and a reopened page draws those turns without their end, as it did before (fails
    #: SAFE: only the rows are lost).
    turn_ends: list[TurnEnd] = Field(default_factory=list)
    #: The tool calls of the last message, while the history holds no results for them (ADR-0456).
    #: ``None`` when the last message made none. Schema v1 stays append-only: an OLDER build drops
    #: the field, and a turn cut off mid-batch then reads as it did before (fails SAFE: every one
    #: of its calls is "whether it ran is unknown").
    open_batch: OpenBatch | None = None

    def add_message(self, msg: Message) -> None:
        """Append ``msg`` to the conversation history.

        A message with tool calls opens a batch, and whatever follows it closes that batch.
        """
        self.messages.append(msg)
        self.open_batch = OpenBatch(running=False) if msg.tool_uses else None

    def keep_turn_end(
        self, stop_reason: str, *, error: str = "", degraded: bool = False, open_steps: int = 0
    ) -> None:
        """Keep how the turn that just ended ended, after the messages it left (ADR-0361).

        A plain "done" is not kept: every turn has one, and the saved conversation reads the same
        without it. Every other end is, whatever its color on the page.
        """
        if stop_reason == "completed" and not degraded and not open_steps:
            return
        end = TurnEnd(
            after=len(self.messages),
            stop_reason=stop_reason,
            error=error[:_TURN_END_ERROR_CHARS],
            degraded=degraded,
            open_steps=open_steps,
        )
        self.turn_ends = [*self.turn_ends, end][-TURN_ENDS_KEPT:]

    def shift_turn_ends(
        self, before: int, *, summarized: bool, head: int = 1, dropped: Sequence[int] = ()
    ) -> None:
        """Put each turn end back in its place after ``messages`` was compacted from ``before``.

        A compaction that summarizes puts one summary in place of the old region and keeps the
        tail; one that only elides keeps every message where it was. An end that falls at or
        before the summary belongs to a turn now told only in it, and goes (ADR-0361). ``head``
        is how many harness messages lead the kept tail: the summary, and the rules carried
        after it when there are any (ADR-0386). ``dropped`` is where, among the ``before``, the
        messages the compaction dropped stood (ADR-0423): an end first moves back by those that
        came before it, then with the messages left.
        """
        shift = len(self.messages) - (before - len(dropped))
        floor = head + 1 if summarized else 0  # 0 is before the summary, 1 just after it
        self.turn_ends = [
            end.model_copy(update={"after": after})
            for end in self.turn_ends
            if (after := end.after - sum(i < end.after for i in dropped) + shift) >= floor
        ]

    def resume_notice(self, *, running_build: str | None) -> str | None:
        """Why this transcript must be compacted before it continues, or ``None`` (ADR-0033).

        Pure — the caller (the CLI's ``-s <id>`` and in-REPL ``/resume``) prints the text and
        runs the compaction. An unstamped document reads as "an older build": every
        pre-ADR-0033 transcript is one, and the 2026-08-26 field collapse was exactly a stale
        transcript resumed on a process that had not been restarted after ``zakcode update``.
        """
        running = running_build or ""
        if self.build != running:
            saved = f"build {self.build}" if self.build else "an older build (unstamped)"
            current = f"build {running}" if running else "an unstamped build"
            return (
                f"this transcript was last saved by {saved}; this process runs {current} — "
                "compacting the old context so stale behavior does not carry over"
            )
        if self.last_stop_reason in RESUME_COMPACT_STOP_REASONS:
            return (
                f"the previous turn ended {self.last_stop_reason!r} — compacting the old "
                "context so the failure does not carry over"
            )
        return None

    def add_usage(self, usage: Usage, model: str = "", side_call: str = "") -> None:
        """Record a single LLM-call ``usage`` entry, tagged with the ``model`` that produced it.

        ``model`` enables the per-model ``/cost`` breakdown (under zakpick a session spans several
        models). Empty (the default) preserves the legacy untagged behavior exactly.
        ``side_call`` names a call outside the main conversation (``"summarizer"``, ADR-0241;
        the judges, classifiers and ``deep_think``, ADR-0243; ``"complete"``, ADR-0481).
        """
        update = {
            key: value
            for key, value in (
                ("model", model),
                ("side_call", side_call),
                ("envelope", self.last_envelope),
            )
            if value
        }
        self.usages.append(usage.model_copy(update=update) if update else usage)

    def cumulative_usage(self) -> Usage:
        """Return the sum of all recorded usage entries."""
        total = Usage()
        for usage in self.usages:
            total = total + usage
        return total

    def usage_by_model(self) -> dict[str, Usage]:
        """Per-model usage totals, for the ``/cost`` attribution breakdown.

        Groups the recorded entries by their ``model`` tag (insertion order preserved, so the
        first model a session used lists first). Untagged entries (legacy records, or calls made
        before model tagging) group under the empty-string key.
        """
        by_model: dict[str, Usage] = {}
        for usage in self.usages:
            current = by_model.get(usage.model)
            by_model[usage.model] = (current + usage) if current is not None else usage
        return by_model


class SessionStore:
    """Reads and writes :class:`Session` documents on disk.

    Each session is stored as ``<base_dir>/<id>.json``. ``base_dir`` defaults to
    ``<zakcode_home>/sessions`` -- ``~/.zakcode/sessions`` unless ``ZAKCODE_HOME`` re-roots
    it (the terminal client's store; a served workspace uses :meth:`for_workspace`) -- and is
    created on construction. Session ids are validated as
    safe single filename components (:func:`_is_safe_session_id`) on save/load/trash, so a
    request-supplied id can never traverse out of ``base_dir`` — load/trash treat an unsafe
    id as not-found, and save rejects it.
    """

    #: Where a SERVED workspace keeps its conversations (ADR-0032): the user store's layout
    #: re-rooted at the workspace, beside the project-level ``.zakcode/settings.json``.
    WORKSPACE_SUBDIR = Path(".zakcode") / "sessions"
    #: Where a deleted conversation goes (ADR-0358): a ``trash`` directory beside this store's
    #: own and its ``transcripts``, so a deletion is undone by moving the files back.
    TRASH_DIRNAME = "trash"

    def __init__(self, base_dir: str | os.PathLike[str] | None = None) -> None:
        if base_dir is None:
            # The per-user config home honours ``ZAKCODE_HOME`` (tests / portable installs).
            # A bare ``Path.home()`` here bypassed it, so every pytest run wrote real session
            # files -- and, beside them, full transcripts -- into the developer's ~/.zakcode
            # (ADR-0159).
            base_dir = zakcode_home() / "sessions"
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_workspace(cls, workspace_root: str | os.PathLike[str]) -> SessionStore:
        """The store of a SERVED mind: ``<workspace>/.zakcode/sessions`` (ADR-0032).

        A served workspace is one mind's home — identity, rules, skills, the say inbox and
        the current-session marker already live there — so its conversations live there
        too, and survive the host that happens to be serving it. The directory carries a
        self-ignoring ``.gitignore`` (written once, never overwritten) so a workspace that
        is also a git checkout does not commit its transcripts.
        """
        store = cls(Path(workspace_root).resolve() / cls.WORKSPACE_SUBDIR)
        ignore = store.base_dir / ".gitignore"
        if not ignore.exists():
            with contextlib.suppress(OSError):
                ignore.write_text("*\n", encoding="utf-8")
        return store

    def _path_for(self, session_id: str) -> Path:
        """Return the JSON file path for ``session_id``."""
        return self.base_dir / f"{session_id}.json"

    def save(self, session: Session, *, keep_time: bool = False) -> Path:
        """Persist ``session`` atomically and return its file path.

        The document is rendered fully in memory first, written to a uniquely
        named temporary file in the same directory, and then ``os.replace``\\ d
        onto the final path so readers never observe a partial write. If
        rendering or writing fails partway, the temp file is cleaned up and any
        previously stored session file is left intact -- no partial/garbage file
        survives a failed save.

        On Windows the rename is refused while a reader holds the file open (a
        page loading the conversation), so it is retried (``replace_retrying``,
        ADR-0326). A served turn starts from the file, so a save that gave up
        lost its turn.

        ``keep_time`` gives the file back the modification time it had, for a change that is
        not a new message (a name, ADR-0358): the chat list is ordered and dated by that time.
        """
        if not _is_safe_session_id(session.id):
            raise ValueError(f"unsafe session id {session.id!r} (would escape the store dir)")
        path = self._path_for(session.id)
        before: os.stat_result | None = None
        if keep_time:
            with contextlib.suppress(OSError):
                before = path.stat()
        # Render before touching the filesystem: if serialization raises, the
        # existing on-disk file (if any) is never disturbed.
        payload = session.model_dump_json()

        # A unique temp name keeps concurrent-ish saves of the same id from
        # clobbering each other's temp file mid-write, and avoids leaving a
        # predictable artifact behind on failure.
        tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}{_TMP_SUFFIX}")
        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            replace_retrying(tmp_path, path)
        except BaseException:
            # Best-effort cleanup of the partial temp file; never touch the real
            # file. Swallow cleanup errors so the original failure propagates.
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise
        if before is not None:
            with contextlib.suppress(OSError):  # the save stands; the chat only moves up the list
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        return path

    def exists(self, session_id: str) -> bool:
        """Whether the store holds a conversation under ``session_id``, readable or not."""
        return _is_safe_session_id(session_id) and self._path_for(session_id).is_file()

    def load(self, session_id: str) -> Session:
        """Load and return the session stored under ``session_id``.

        On Windows the file refuses to open in the moment another thread saves the session, so
        the read is retried (``read_text_retrying``, ADR-0326).

        Raises:
            SessionNotFound: no file exists for ``session_id``.
            SessionVersionError: the document declares a newer schema version
                than this build supports (the file is left untouched).
            SessionCorruptError: the file is not valid UTF-8 JSON, is not a JSON
                object, or fails schema validation (the file is left untouched).
        """
        # An id that isn't a safe single component cannot name a real session and must not
        # be allowed to traverse out of base_dir — treat it as not-found. (audit3 #1)
        if not _is_safe_session_id(session_id):
            raise SessionNotFound(session_id)
        path = self._path_for(session_id)
        try:
            payload = read_text_retrying(path)
        except FileNotFoundError as exc:
            raise SessionNotFound(session_id) from exc
        except UnicodeDecodeError as exc:
            raise SessionCorruptError(session_id, f"invalid UTF-8 ({exc})") from exc

        # Parse JSON ourselves first so we can inspect the declared version
        # before handing the document to the model validator, and so non-JSON or
        # non-object content yields a precise, non-crashing error.
        try:
            raw = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise SessionCorruptError(session_id, f"invalid JSON ({exc})") from exc

        if not isinstance(raw, dict):
            raise SessionCorruptError(
                session_id, f"expected a JSON object, found {type(raw).__name__}"
            )

        version = raw.get("version", CURRENT_SCHEMA_VERSION)
        # bool is a subclass of int; reject it explicitly so `true`/`false`
        # versions are flagged as corrupt rather than coerced to 1/0.
        if isinstance(version, bool) or not isinstance(version, int):
            raise SessionCorruptError(session_id, f"non-integer schema version {version!r}")
        if version > CURRENT_SCHEMA_VERSION:
            raise SessionVersionError(session_id, version, CURRENT_SCHEMA_VERSION)

        try:
            return Session.model_validate(raw)
        except ValidationError as exc:
            raise SessionCorruptError(session_id, f"schema mismatch ({exc})") from exc

    def list(self) -> list[str]:
        """Return the ids of all persisted sessions, sorted.

        Only plain ``*.json`` files are considered. In-progress ``*.tmp`` save
        artifacts, directories, and any other entries are skipped so junk in the
        directory never crashes the listing.
        """
        ids: list[str] = []
        for p in self.base_dir.glob("*.json"):
            if p.name.endswith(_TMP_SUFFIX) or not p.is_file():
                continue
            ids.append(p.stem)
        return sorted(ids)

    # NB: annotated via ``builtins.list`` — in class scope the sibling ``list``
    # method above shadows the builtin, and mypy rejects a method as a type.
    def list_recent(self) -> builtins.list[tuple[str, float]]:
        """Return ``(id, mtime)`` for every persisted session, newest first.

        The mtime ordering is what an interactive ``/resume`` picker wants —
        :meth:`list` keeps its stable id-sorted contract for programmatic
        callers. Same junk-tolerance as :meth:`list`; an entry whose stat fails
        mid-listing is skipped rather than crashing the picker.
        """
        rows: list[tuple[str, float]] = []
        for p in self.base_dir.glob("*.json"):
            if p.name.endswith(_TMP_SUFFIX) or not p.is_file():
                continue
            try:
                rows.append((p.stem, p.stat().st_mtime))
            except OSError:
                continue
        rows.sort(key=lambda r: r[1], reverse=True)
        return rows

    def resume(self, session_id: str) -> Session:
        """Load a previously saved session so work can continue."""
        return self.load(session_id)

    def transcript_path(self, session_id: str) -> Path:
        """Where the agent loop keeps ``session_id``'s append-only transcript (ADR-0061): in a
        ``transcripts`` directory beside this store's own. ``AgentLoop._transcript_file`` writes
        it there, and a test holds the two to the same path."""
        return self.base_dir.parent / "transcripts" / f"{session_id}.jsonl"

    def trash(self, session_id: str, *, also: Mapping[str, Path] | None = None) -> Path | None:
        """Move the conversation ``session_id`` out of the store and into the trash (ADR-0358),
        and return the folder it went to; ``None`` when the store holds no such conversation.

        The folder is ``<store parent>/trash/<id>/`` (``<id>-2`` and on when that is taken). The
        session document goes first: once it has moved, the conversation is in no list and cannot
        be loaded. If it cannot be moved, nothing has moved and the error is raised. Its
        transcript goes next, then each of ``also`` that exists (a name in the folder, and a path
        the conversation owns: its uploads). One of those that cannot be moved stays where it was
        and is logged, and the conversation is deleted all the same. ``deleted.json`` in the
        folder records where each thing came from, so a deletion is undone by moving them back.
        Never raises for a missing session, so a double delete is harmless.
        """
        if not self.exists(session_id):
            return None  # an unsafe id names no session here either — nothing to move
        document = self._path_for(session_id)
        root = self.base_dir.parent / self.TRASH_DIRNAME
        root.mkdir(parents=True, exist_ok=True)
        ignore = root / ".gitignore"
        if not ignore.exists():  # never overwritten, as the store's own
            with contextlib.suppress(OSError):
                ignore.write_text("*\n", encoding="utf-8")
        with contextlib.suppress(OSError):  # POSIX perms, as the transcripts': whole conversations
            os.chmod(root, 0o700)
        folder = root / session_id
        taken = 1
        while True:
            try:
                folder.mkdir()
                break
            except FileExistsError:
                taken += 1
                folder = root / f"{session_id}-{taken}"
        try:
            replace_retrying(document, folder / document.name)
        except OSError:
            with contextlib.suppress(OSError):
                folder.rmdir()
            raise
        moved = {document.name: str(document)}
        left: dict[str, str] = {}
        transcript = self.transcript_path(session_id)
        for name, source in {transcript.name: transcript, **(also or {})}.items():
            if not exists(source):
                continue
            try:
                shutil.move(source, folder / name)
            except OSError as exc:
                logger.warning(
                    "deleted chat %s: %s stays where it was: %s", session_id, source, exc
                )
                left[name] = str(source)
            else:
                moved[name] = str(source)
        record = {"id": session_id, "deleted_at": _now_iso(), "moved": moved, "left": left}
        with contextlib.suppress(OSError):
            (folder / "deleted.json").write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8"
            )
        return folder
