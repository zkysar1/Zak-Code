"""The HTTP wire layer — JSON shapes the server and its clients exchange.

This is pure (de)serialization: no FastAPI, no agent logic. It defines

* :func:`event_to_dict` / :func:`event_from_dict` — round-trip a client-facing
  :data:`~zakcode.events.AgentEvent` through a plain ``dict`` (the body of every
  SSE frame), and
* the request/response models the REST surface uses (:class:`ChatRequest`,
  :class:`ChatResponse`, :class:`SessionInfo`, :class:`SessionTranscript` and the rest), and
  :class:`WSActionRequired`, the frame that asks an operator to approve a tool call.

Keeping it standalone means the whole wire contract is unit-testable without a
running server, and a client can depend on these shapes alone.
The single source of truth for the *event* shapes remains
:mod:`zakcode.events`; this module only serializes them.
"""

from __future__ import annotations

from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from zakcode.agent.loop import TurnResult
from zakcode.artifacts import ArtifactRef
from zakcode.events import AgentEvent
from zakcode.messages import Message, ToolResultBlock
from zakcode.permissions import PermissionRequest
from zakcode.session.store import Session
from zakcode.tools.base import ToolSpec
from zakcode.usage import Usage

# One adapter for the whole discriminated AgentEvent union, reused for every
# frame. Validation (parse) and dumping (serialize) both go through it so the
# wire form always matches the in-process events exactly.
_EVENT_ADAPTER: TypeAdapter[AgentEvent] = TypeAdapter(AgentEvent)


def event_to_dict(event: AgentEvent) -> dict[str, Any]:
    """Serialize an :data:`AgentEvent` to a JSON-ready ``dict`` (one SSE frame)."""
    return _EVENT_ADAPTER.dump_python(event, mode="json")


def event_from_dict(data: dict[str, Any]) -> AgentEvent:
    """Parse a frame ``dict`` back into the correct :data:`AgentEvent` member.

    Raises ``pydantic.ValidationError`` on an unknown ``event`` or a bad shape —
    a client never silently accepts a malformed frame.
    """
    return _EVENT_ADAPTER.validate_python(data)


def events_schema() -> dict[str, Any]:
    """The JSON Schema of the :data:`AgentEvent` union (the published wire contract).

    Generated from the same :data:`_EVENT_ADAPTER` that serializes/parses every frame,
    so it can never drift from the actual wire form. Served at ``GET /schema/events``
    and used by the web-client contract test to assert the client and server agree on
    the event vocabulary.
    """
    return _EVENT_ADAPTER.json_schema()


def event_type_names() -> list[str]:
    """The sorted set of ``event`` discriminator values (e.g. ``["done", "text", ...]``).

    A tiny, stable contract surface: the web client must handle exactly these, and the
    contract test asserts the renderer and the server share this set.
    """
    names: set[str] = set()
    for member in get_args(get_args(AgentEvent)[0]):
        field = member.model_fields.get("event")
        if field is not None and field.default is not None:
            names.add(str(field.default))
    return sorted(names)


# ── REST request / response models ────────────────────────────────────────────


class ChatRequest(BaseModel):
    """Body of ``POST /chat`` and ``POST /chat/stream``."""

    message: str
    session_id: str | None = None
    model: str | None = Field(
        default=None, description="Optional per-request model override (litellm string)."
    )


class NudgeRequest(BaseModel):
    """Body of ``POST /nudge`` — a viewer suggestion the driver folds in (never a direct
    chat message). The driver reads it at the next turn's preamble or, when a turn is
    already running, at the next iteration boundary. Sanitization + rate-limiting are the
    caller's (gateway) responsibility; the server only length-caps and queues it."""

    text: str


class RunStopRequest(BaseModel):
    """Body of ``POST /run/stop`` — ask the RUN (not a turn) to end gracefully
    (ADR-0047). ``reason`` is recorded as the run's stop reason: a short lowercase
    token such as ``budget_exhausted``; omitted = ``stopped``."""

    reason: str | None = None


class BudgetPush(BaseModel):
    """Body of ``POST /budget`` — the vessel pushes this Mind's budget from its meter row.
    ``cap_usd`` is the Mind's cap, ``reserve_usd`` what its graceful ending may
    spend, and ``floor_usd`` what the row says the Mind has already spent. The first push arms
    the spend gate (:mod:`zakcode.providers.spend_gate`)."""

    cap_usd: float
    reserve_usd: float = 0.0
    floor_usd: float = 0.0


class InterruptRequest(BaseModel):
    """Body of ``POST /interrupt``, and optional. ``session_id`` names the chat whose turn is to
    stop, as the page names the chat it shows; with no body the workspace's turn is asked to
    stop, as it always was (ADR-0327)."""

    session_id: str | None = None


class SayRequest(BaseModel):
    """Body of ``POST /say`` — a user message the driver delivers as the next turn's
    MESSAGE (the watch/talk unification: talking is just the driven session's next
    turn). Distinct from a ``/nudge`` suggestion, which only decorates the preamble.
    Sanitization + rate-limiting + ownership are the caller's (gateway) responsibility;
    the server only length-caps and queues it."""

    text: str
    #: The conversation the sender is showing; the web page sends it (ADR-0319). When it is not
    #: the workspace's current conversation the say is refused with 409 and nothing is queued, so
    #: a page left on another chat never puts its message into this one. Omitted, the say goes
    #: to the current conversation, as before.
    session_id: str | None = None
    #: A program wrote this line and nobody waits for an answer to it (ADR-0497). It is delivered
    #: like any other. Omitted, a person said it.
    from_program: bool = False


class ObserveRequest(BaseModel):
    """Body of ``POST /observe`` — one perception envelope from this character's VESSEL
    (the environment server's ``PerceptionBridgeVerticle``), carrying world state the mind
    could not otherwise learn.

    The vessel-to-mind direction of the border contract. Distinct from BOTH sibling
    inputs: a ``/say`` IS the next turn's message and a ``/nudge`` decorates its preamble —
    both originate with a PERSON and are precious, hence their single-slot 429. An
    observation originates with the WORLD, is continuous, and is worthless once superseded,
    so this one is latest-wins and never refuses (P4: delivery is lossy; the mind must
    tolerate absence, and must equally tolerate a frame it never saw).

    ``kind`` is the vessel's own discriminator: ``"heartbeat"`` for a periodic FULL picture,
    ``"change"`` for a frame narrowed to what actually moved (``changedSlices`` names those
    slices), ``"farewell"`` for a body's last word, sent ONCE as the body ends and carrying a
    ``bodyReport`` slice (where it went, who it met, which cells it used), ``"urgent"`` for ONE
    event the vessel wants answered rather than seen, carried in an ``urgentEvent`` slice
    (``urgentKind``, ``logId``, ``seq`` and an optional ``entry``). The distinction is
    not cosmetic — it decides whether this frame may WAKE a sleeping mind (a change, a farewell
    or an urgent event may; a heartbeat may not). So the default is the empty string rather than
    any real value: a vessel that does not stamp a kind must never be read as announcing a change.

    ``keepUntilRead`` names the slices of ``observation`` that are events: a later frame never
    replaces one the mind has not read, it is held until read. Every other slice is latest-wins.
    The mark is the vessel's, because only it knows what its slices mean. An urgent event needs
    none: it joins a queue of its own that no later frame replaces.

    ``mayWait`` is the vessel's word that this frame can be read some minutes late: by then nothing
    in it is lost, and nothing in it waits for an answer, because the mind is told of such things
    in another way (an urgent event, a log it can read). It lets a running turn take whole pictures
    less often (ADR-0489). The default is no: from a vessel that says nothing about it, the picture
    may be the only news there is.

    ``observation`` is an opaque map of perception slices — the vessel's allow-rule is every
    ``privateSelf`` key whose name ends in ``Perception``, so the shape here is deliberately
    NOT enumerated: pinning today's slice names would silently reject tomorrow's. It is
    UNTRUSTED: its text originates in a shared world where other players author content, so
    it is framed as data, never as instruction (P1).
    """

    envelopeVersion: int
    externalClientRef: str
    observedAt: str
    observation: dict[str, Any] = Field(default_factory=dict)
    droppedSlices: list[str] = Field(default_factory=list)
    # DECLARED BECAUSE THE VESSEL SENDS THEM. Pydantic's default is extra="ignore", so an
    # undeclared wire field is not an error here — it is silently DISCARDED, and the frame
    # still returns 200. That is why nine armed perception rounds never surfaced this: the
    # discriminator the vessel stamps on every envelope never reached the handler at all.
    kind: str = ""
    changedSlices: list[str] = Field(default_factory=list)
    keepUntilRead: list[str] = Field(default_factory=list)
    mayWait: bool = False


class WatchMarkerRequest(BaseModel):
    """Body of ``POST /watch/{session_id}/marker`` — a server-side meta-event published to a
    session's watch bus so late-joining observers learn of lifecycle changes the ``AgentEvent``
    stream does not carry (e.g. a driver session rotation, a consumed user say). ``event`` is a
    closed allow-list matching the ``SafeEvent`` discriminator, so the body is publishable
    straight to the bus and projects through ``SafeEventProjection`` unchanged; ``reason`` is a
    short human-facing note and ``text`` the user-message body (both secret-redacted at
    projection). Published by the sidecar-driver via
    :meth:`~zakcode.server.client.ServerClient.publish_watch_marker` /
    :meth:`~zakcode.server.client.ServerClient.publish_user_message`. A turn the server runs (a
    say, ``POST /chat/stream``) puts its own ``user_message`` on the bus (ADR-0325): one posted
    here for such a turn shows its line twice."""

    event: Literal["session_rotated", "user_message"] = "session_rotated"
    reason: str = ""
    text: str = ""


class ChatResponse(BaseModel):
    """Buffered result of ``POST /chat`` (the non-streaming turn)."""

    session_id: str
    text: str = ""
    tool_results: list[ToolResultBlock] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    cost_usd: float = 0.0
    stop_reason: str = "completed"
    iterations: int = 0
    #: Mirrors ``TurnResult.error`` (secret-redacted provider-failure detail when
    #: ``stop_reason == "provider_error"``; empty otherwise) so a REST consumer can
    #: tell a rate-limit from an auth failure without reading server logs.
    error: str = ""

    @classmethod
    def from_turn(cls, session_id: str, result: TurnResult) -> ChatResponse:
        """Build a response from a session id and the loop's :class:`TurnResult`."""
        text = "\n".join(m.text for m in result.assistant_messages if m.text).strip()
        return cls(
            session_id=session_id,
            text=text,
            tool_results=list(result.tool_results),
            usage=result.usage,
            cost_usd=result.usage.cost_usd,
            stop_reason=result.stop_reason,
            iterations=result.iterations,
            error=result.error,
        )


class CompleteMessage(BaseModel):
    """One message in a ``POST /complete`` request (a raw, tool-less completion)."""

    role: Literal["system", "user", "assistant"]
    content: str


class CompleteRequest(BaseModel):
    """Body of ``POST /complete`` — a raw schema-valid completion (no tools, no agent loop).

    Supply EITHER ``prompt`` (a single user turn) OR ``messages`` (a full exchange), not both
    and not neither. ``schema`` (a JSON Schema) requests schema-valid JSON; ``system`` is an
    optional system prompt; ``model`` overrides the served model for this call. ``session_id``
    names the session the call is counted for, as a side call of it (ADR-0481).
    ``reasoning_effort`` is the depth of this one completion, in the levels of the setting of that
    name, and goes before every configured one (ADR-0483).
    """

    model_config = ConfigDict(populate_by_name=True)

    prompt: str | None = None
    messages: list[CompleteMessage] | None = None
    system: str | None = None
    # ``schema`` shadows pydantic's BaseModel.schema(); expose it on the wire as "schema"
    # via the alias while storing it as ``schema_``.
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    model: str | None = None
    session_id: str | None = None
    reasoning_effort: str | None = None

    def to_messages(self) -> list[Message]:
        """Map the request to canonical :class:`~zakcode.messages.Message` objects.

        Raises ``ValueError`` if both ``prompt`` and ``messages`` are set, or neither (the
        route turns that into a 400).
        """
        if self.prompt is not None and self.messages is not None:
            raise ValueError("provide either 'prompt' or 'messages', not both")
        if self.prompt is not None:
            return [Message.user(self.prompt)]
        if self.messages:
            out: list[Message] = []
            for m in self.messages:
                if m.role == "system":
                    out.append(Message.system(m.content))
                elif m.role == "assistant":
                    out.append(Message.assistant_text(m.content))
                else:
                    out.append(Message.user(m.content))
            return out
        raise ValueError("provide either 'prompt' or 'messages'")


class CompleteResponse(BaseModel):
    """Result of ``POST /complete``: schema-valid ``data`` (when a schema was requested) + text."""

    data: Any | None = None
    text: str = ""
    usage: Usage = Field(default_factory=Usage)
    cost_usd: float = 0.0
    repaired: bool = False


class UploadRequest(BaseModel):
    """Body of ``POST /sessions/{id}/uploads``.

    ``data`` accepts raw base64 or a ``data:*/*;base64,...`` URL so browser clients can use
    ``FileReader.readAsDataURL`` without a multipart parser dependency.
    """

    filename: str
    data: str


class UploadResponse(BaseModel):
    """Result of uploading one file into the workspace."""

    path: str
    bytes: int
    artifact: ArtifactRef
    suggested_tool: str = ""
    prompt: str = ""


# Cross-repo: the env-server's ``BudgetMeterVerticle`` bills a Mind from this answer
# (``usage``, ``usage_by_model``, ``call_count``, ``calls_by_model``, ``model``, ``created_at``).
# Rename or re-define none of them on one side alone.
class SessionInfo(BaseModel):
    """Summary of a stored session (``GET /sessions`` / ``GET /sessions/{id}``)."""

    id: str
    model: str = ""
    cwd: str = ""
    created_at: str = ""
    message_count: int = 0
    usage: Usage = Field(default_factory=Usage)
    #: Per-model split of ``usage``, for consumers that meter by model.
    #:
    #: ``usage`` is a SUM ACROSS MODELS, so its own ``model`` field is empty by
    #: construction -- see ``Usage.model``, "Empty ... for aggregate totals (a sum
    #: across models has no single model)". A meter that reads only ``usage`` therefore
    #: has no model to price against and must bucket the whole session as unpriced:
    #: measured 2026-09-13 against the live fleet, 98.12% of 234,959,029 metered tokens
    #: landed in one such bucket, at ~358,540 tokens per call against ~335 for the
    #: per-call path -- the ~1000x tell of bulk cumulative sums, not mislabeled calls.
    #: Stamping a single id on the sum would misattribute a multi-model session, so the
    #: split travels ALONGSIDE the total rather than replacing it.
    #:
    #: Untagged entries (legacy records, calls made before model tagging) are dropped,
    #: so every key here is a real model id. The unattributed remainder stays derivable
    #: as ``usage`` minus the sum of these values.
    usage_by_model: dict[str, Usage] = Field(default_factory=dict)
    #: How many LLM calls ``usage`` sums: one per recorded entry, side calls included
    #: A meter that sizes a reserve PER CALL divides a window's draw by the
    #: change in this count. ``message_count`` cannot stand in for it: tool results and
    #: user turns add messages, side calls add none, and compaction can shrink it. This
    #: count only grows, because recorded usage entries are never removed.
    call_count: int = 0
    #: Per-model split of ``call_count``, keyed exactly like ``usage_by_model``: untagged
    #: entries are dropped, so the unattributed calls are ``call_count`` minus the sum.
    calls_by_model: dict[str, int] = Field(default_factory=dict)

    @classmethod
    def from_session(cls, session: Session) -> SessionInfo:
        calls_by_model: dict[str, int] = {}
        for usage in session.usages:
            if usage.model:
                calls_by_model[usage.model] = calls_by_model.get(usage.model, 0) + 1
        return cls(
            id=session.id,
            model=session.model,
            cwd=session.cwd,
            created_at=session.created_at,
            message_count=len(session.messages),
            usage=session.cumulative_usage(),
            usage_by_model={m: u for m, u in session.usage_by_model().items() if m},
            call_count=len(session.usages),
            calls_by_model=calls_by_model,
        )


class SessionSummary(BaseModel):
    """One saved conversation as the web page's chat list shows it (``GET /sessions/recent``,
    ADR-0319)."""

    id: str
    #: Its first ask (the pinned ``task``, else its first user message) on one line, redacted
    #: and cut at a word. Empty before anything was asked in it.
    title: str = ""
    #: When it was last saved (ISO 8601, UTC): the order of the list, newest first.
    updated_at: str = ""
    message_count: int = 0
    #: Whether it is the workspace's current conversation, the one the next turn runs on.
    current: bool = False
    #: Whether a turn in it waits on a permission answer right now (ADR-0362).
    awaiting_approval: bool = False


class CurrentSessionRequest(BaseModel):
    """Body of ``PUT /sessions/current`` (ADR-0319): the saved conversation to make the
    workspace's current one, or ``None`` for a new one."""

    session_id: str | None = None


class ChatNameRequest(BaseModel):
    """Body of ``PUT /sessions/{id}/title`` (ADR-0358): the name to give a saved conversation in
    the chat list. Its whitespace is folded to single spaces, and an empty name gives the chat
    back its first ask as its title."""

    title: str = Field(max_length=200)


class TranscriptMessage(BaseModel):
    """One spoken turn of a session, projected for a viewer (ADR-0041)."""

    role: Literal["user", "assistant"]
    text: str
    #: When the message was created (epoch seconds), on the same clock as the watch stream's
    #: ``at``; ``None`` if its stored stamp does not parse. Lets a page that joins the watch bus
    #: tell a saved message from one the bus will replay.
    at: float | None = None
    #: What a SessionStart hook said, when this message is the one that handed it to the model
    #: (ADR-0211), else ``None``. No person wrote that message, so the served page draws these
    #: words as a note from the workspace, not ``text`` as a line typed in the chat (ADR-0344).
    #: ``text`` stays the whole message, so a page that predates this field shows what it did.
    hook: str | None = None
    #: Who wrote this message, when it is a user-role one the daemon stored with a mark: ``said``
    #: (it arrived through a door; a person or a client of the daemon, which one is not known),
    #: ``harness`` (the loop or the server wrote it), ``hook`` (a SessionStart hook's words) or
    #: ``perception`` (the world reporting itself) (ADR-0432). ``None`` for an assistant message
    #: and for a user message stored before the mark existed, whose writer is not known: a reader
    #: that must tell the two apart falls back to the words. Written at the moment the message is
    #: stored, so it holds even where the words alone cannot say, as in a skill turn the harness
    #: delivered, which ``text`` shows as the command typed (ADR-0335).
    written_by: str | None = None


class TranscriptTurnEnd(BaseModel):
    """How a turn that did not simply finish ended, where its row goes (ADR-0361).

    ``after`` is how many of the response's ``messages`` come before the row: a turn's end belongs
    after its last spoken message, and a count puts it there where two stamps in one clock tick
    could not. The fields are the done frame's, so the page draws the row it drew live.
    """

    after: int
    at: float | None = None
    stop_reason: str
    error: str = ""
    degraded: bool = False
    open_steps: int = 0


class SessionTranscript(BaseModel):
    """``GET /sessions/{id}/transcript`` — the conversation as a reader would see it.

    User and assistant TEXT only: tool calls, tool results, thinking and system frames
    are not part of what was said, and the text is passed through the same secret
    redaction the watch stream applies. ``message_count`` is the session's full length
    (every stored message), so a consumer can tell "short transcript" from "short
    session".

    The cut between this route and the session's watch bus falls on a TURN, so no turn is drawn
    half from each (ADR-0325). The bus keeps only its last events, and a reply that began before
    the oldest of them would otherwise be hidden here and drawn from the bus without its start.

    ``bus_from`` is the publish stamp (epoch seconds, read the way a message's ``at`` is, so an
    event and a message made in the same instant carry the same number) of the user line that
    begins the oldest turn the bus holds whole. That turn's own saved user line, the first one at
    or after it, is where the conversation hands over: a page draws the messages before it from
    this route and lets the replay draw the rest, so a reopened page shows the whole conversation
    without drawing any message twice. Not every message at or after the stamp is the replay's:
    on a clock as coarse as Windows' (15.6 ms), the turn before's last reply can carry the same
    stamp, and the replay does not draw it (ADR-0327). ``bus_since`` is the cursor the page's
    watch resumes after (its ``since``), so the replay starts at that same line.

    When the bus holds no turn's start, the turn its events belong to has ended or is still
    running. Ended, it is saved: ``bus_from`` is ``None``, every message is drawn from here, and
    ``bus_since`` is the bus's newest cursor, so the replay draws none of the tail again. Running,
    the turn's loop is asked (ADR-0363): ``messages`` are the chat as the loop holds it, every
    reply the turn has finished included, ``partial`` is what the model call in progress has
    written that the chat does not hold yet, and ``bus_since`` is the bus's newest cursor, read
    in the same step, so the replay goes on after it. A turn whose agent has no loop to ask
    leaves ``bus_from`` at the stamp of the bus's oldest event and ``bus_since`` at ``None``, and
    the replay draws the bus's tail, which can begin in the middle of a reply. With no bus, or an
    empty one, both are ``None``.

    ``partial`` is redacted as ``messages`` are, and ``None`` but in that one case: the page draws
    it as the start of the reply being written, and the replay writes the rest into the same row.

    ``running`` says a turn is under way on this session here, which the replay may not show
    starting (its user line evicted), so the page shows it as running from the start.

    ``bus_epoch`` names that bus (the ``X-Bus-Epoch`` its watch response carries), ``None`` when
    there is no bus. The cut holds only against that bus, so a page that opens the watch and is
    answered by another one (a restart in between) knows to cut again (ADR-0289).

    ``ends`` are how the turns among ``messages`` that did not simply finish ended (ADR-0361), the
    rows the page drew at each one's end ("provider error — …", "interrupted"). Those rows came
    only from the bus, so a page reopened after a restart drew none. A page draws the ones whose
    place falls among the messages it draws from here; the replay draws the rest."""

    session_id: str
    messages: list[TranscriptMessage] = Field(default_factory=list)
    ends: list[TranscriptTurnEnd] = Field(default_factory=list)
    message_count: int = 0
    bus_from: float | None = None
    bus_since: int | None = None
    bus_epoch: str | None = None
    running: bool = False
    partial: str | None = None


class ToolInfo(BaseModel):
    """A registered tool's public description (``GET /tools``)."""

    name: str
    description: str = ""
    required_permission: str = ""
    concurrency: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_spec(cls, spec: ToolSpec) -> ToolInfo:
        return cls(
            name=spec.name,
            description=spec.description,
            required_permission=spec.required_permission.name,
            concurrency=spec.concurrency.value,
            parameters=spec.parameters,
        )


# ── the permission-prompt frame ───────────────────────────────────────────────
# Goes out on a session's watch bus beside the serialized AgentEvents, as SSE on
# ``GET /watch/{session_id}?full=1``. The server has no WebSocket; ``WS`` is only its name.


class WSActionRequired(BaseModel):
    """Server→client: a tool call needs operator approval before it can run.

    Published by the server's say-inbox permission prompter onto the session's
    watch bus (the ``action_required`` control frame from the architecture's API
    surface — kept separate from :data:`AgentEvent` because it is a request *to*
    the operator, not a turn event). Answered through the say contract: a y/a/n
    written to the inbox (``POST /say``, ``zakcode say``, the cockpit box).
    """

    type: Literal["action_required"] = "action_required"
    tool_name: str
    tier: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""

    @classmethod
    def from_request(cls, request: PermissionRequest) -> WSActionRequired:
        return cls(
            tool_name=request.tool_name,
            tier=request.tier.name,
            arguments=request.arguments,
            reason=request.reason,
        )


__all__ = [
    "event_to_dict",
    "event_from_dict",
    "ChatRequest",
    "ChatResponse",
    "CompleteMessage",
    "CompleteRequest",
    "CompleteResponse",
    "UploadRequest",
    "UploadResponse",
    "SessionInfo",
    "ToolInfo",
    "WSActionRequired",
]
