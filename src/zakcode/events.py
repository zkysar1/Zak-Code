"""Client-facing streaming events emitted by the agent loop (M1).

:meth:`AgentLoop.astream_turn` yields a stream of :data:`AgentEvent` so a client
(the CLI, or one reading the server's SSE stream) can render a turn incrementally —
token by token, tool call by tool call — instead of waiting for the whole turn to finish.

This is the **loop/client** contract. It sits one level above the provider-level
:data:`~zakcode.providers.base.ProviderStreamEvent`: the loop consumes the raw
provider token stream, drives tools and the iteration cycle, and re-emits this
higher-level, transport-friendly stream. Every event is a small pydantic model
discriminated on ``event`` so the whole stream round-trips through JSON unchanged:
the server sends each one as an SSE frame (:mod:`zakcode.server.wire`).

Design note: the non-streaming :class:`~zakcode.agent.loop.TurnResult` remains the
return value of :meth:`AgentLoop.arun_turn`; this event stream is the *incremental*
view of the same turn. ``AgentDone`` carries the same terminal summary fields so a
streaming client never needs the buffered result.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from zakcode.agent.trace import TurnTrace
from zakcode.artifacts import ArtifactRef
from zakcode.usage import Usage


class AgentTextDelta(BaseModel):
    """An incremental chunk of assistant-visible text."""

    event: Literal["text"] = "text"
    text: str


class AgentThinkingDelta(BaseModel):
    """An incremental chunk of model reasoning — NEVER assistant-visible text.

    The client-facing twin of
    :class:`~zakcode.providers.base.StreamThinkingDelta`. Kept a distinct event
    from :class:`AgentTextDelta` so a renderer can give reasoning its own region
    (dim, collapsible, or dropped entirely) and so the loop's text accumulator
    cannot pick it up: reasoning is the model's scratchpad, not its answer, and
    concatenating the two would corrupt the transcript.

    Emitted throughout a reasoning model's thinking phase, which can run for
    minutes. Without it a streaming client shows nothing at all for that whole
    window.
    """

    event: Literal["thinking"] = "thinking"
    text: str


class AgentToolCall(BaseModel):
    """The loop is about to execute a (fully-assembled) tool call."""

    event: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class AgentToolResult(BaseModel):
    """A tool finished; its result is being fed back into the conversation."""

    event: Literal["tool_result"] = "tool_result"
    tool_use_id: str
    output: str = ""
    is_error: bool = False
    data: dict[str, Any] | None = None
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    #: The tool this result answers: its call's name (ADR-0220). A client that pairs by
    #: ``tool_use_id`` never needs it; a consumer that sees ONE event at a time does. The
    #: safe watch projection is that consumer: it receipts a result ("Ran · 14 lines")
    #: without holding any state across events. "" from a producer that predates it.
    name: str = ""


class AgentToolProgress(BaseModel):
    """A step of the work a running tool delegated, relayed while that tool runs (ADR-0435).

    The task tool hands its work to sub-agents, and their own tool calls never reached the
    stream: a client saw the delegation's call, then nothing until the summary came back,
    often minutes later, while the only lines on the terminal were the sub-agents' model
    calls. ``tool_use_id`` names the running call the step belongs under; ``agent`` names
    the sub-agent when that call runs several (``task 2``), and is empty when it runs one;
    ``step`` is the sub-agent's own tool call or tool result.

    Advisory, like :class:`AgentStatus`: a client may render it or ignore it, and the turn's
    own result for ``tool_use_id`` still follows as an :class:`AgentToolResult`.
    """

    event: Literal["tool_progress"] = "tool_progress"
    tool_use_id: str
    agent: str = ""
    step: Annotated[AgentToolCall | AgentToolResult, Field(discriminator="event")]


class AgentStatus(BaseModel):
    """A human-facing progress note (e.g. an iteration boundary or a notice).

    Advisory only — clients may render it in a status line or ignore it.
    """

    event: Literal["status"] = "status"
    message: str


class AgentTaskUpdate(BaseModel):
    """The live hierarchical plan changed — a client may render the task list.

    ``plan`` is the human-readable checklist; ``tasks`` is the structured tree (each node:
    ``id, title, status, kind, note, children``) for a rich client that draws its own UI.
    Advisory, like :class:`AgentStatus`: a client may render or ignore it.
    """

    event: Literal["task_update"] = "task_update"
    plan: str = ""
    tasks: list[dict[str, Any]] = Field(default_factory=list)
    finished: int = 0
    total: int = 0
    complete: bool = False
    #: ADR-0110 — the request the plan serves (verbatim, clipped); "" when none was anchored.
    #: Each node in ``tasks`` also carries its ``evidence`` lines and ``outcome``.
    request: str = ""
    #: Deterministic structural quality of the plan in [0, 1] (ADR-0050 —
    #: :meth:`zakcode.tasks.TaskNetwork.quality`); 1.0 for an empty or faultless plan.
    quality: float = 1.0


class AgentUsage(BaseModel):
    """Cumulative token/cost usage for the turn so far."""

    event: Literal["usage"] = "usage"
    usage: Usage = Field(default_factory=Usage)


class AgentDone(BaseModel):
    """Terminal event: the turn finished. Mirrors the buffered ``TurnResult``."""

    event: Literal["done"] = "done"
    stop_reason: str
    iterations: int
    usage: Usage = Field(default_factory=Usage)
    #: Thin "this turn struggled" roll-up (mirrors ``TurnResult.degraded``): True when the
    #: turn engaged failure-recovery (a stuck-ladder step, a reply cut at the output limit) or
    #: ended non-cleanly (the loop's ``_DEGRADED_STOP_REASONS``). False on a clean turn.
    degraded: bool = False
    #: Mirrors ``TurnResult.open_steps`` (ADR-0115): plan steps still owing work when the turn
    #: ended. Non-zero = the model stopped mid-plan; a client says so beside the stop label.
    open_steps: int = 0
    #: Mirrors ``TurnResult.error``: the (already secret-redacted) failure detail when
    #: ``stop_reason == "provider_error"``, so a streaming client consuming only the
    #: terminal event still learns WHY the turn failed; empty on every other stop.
    error: str = ""
    #: Mirror of ``TurnResult.routed_category`` / ``routed_escalated`` (zakpick): the category the
    #: main turn ended on (``None`` when zakpick is off) and whether a struggle signal escalated
    #: it. A client uses these for the "your deep coder wasn't needed" advisory.
    routed_category: str | None = None
    routed_escalated: bool = False
    #: The structured per-turn decision trace (observability), mirroring ``TurnResult.trace``: how
    #: the loop routed and every gate/recovery intervention it fired, ending with the stop. Empty on
    #: a clean turn. See :mod:`zakcode.agent.trace`.
    trace: TurnTrace = Field(default_factory=TurnTrace)


AgentEvent = Annotated[
    AgentTextDelta
    | AgentThinkingDelta
    | AgentToolCall
    | AgentToolResult
    | AgentToolProgress
    | AgentStatus
    | AgentTaskUpdate
    | AgentUsage
    | AgentDone,
    Field(discriminator="event"),
]


__all__ = [
    "AgentTextDelta",
    "AgentThinkingDelta",
    "AgentToolCall",
    "AgentToolResult",
    "AgentToolProgress",
    "AgentStatus",
    "AgentTaskUpdate",
    "AgentUsage",
    "AgentDone",
    "AgentEvent",
]
