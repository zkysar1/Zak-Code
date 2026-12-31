"""The vendor-agnostic provider contract.

This module defines the seam between the agent loop and any LLM backend. The loop depends
only on :class:`Provider` (an ABC) and the canonical request/response value objects here;
it never imports ``litellm`` or any vendor SDK. Concrete providers (see
``litellm_provider.py``) translate the canonical shape to a backend and normalize the
response back. Swapping providers is therefore a configuration change, not a code change.

A completion is either buffered (:meth:`Provider.acomplete`) or streamed
(:meth:`Provider.astream`, a flat sequence of :data:`ProviderStreamEvent`).
"""

from __future__ import annotations

import ast
import json
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from zakcode.messages import Message
from zakcode.usage import Usage

# ── Canonical response value objects ─────────────────────────────────────────


class ToolCall(BaseModel):
    """A normalized tool-call request parsed from a model response.

    ``arguments`` is always a parsed ``dict`` (the provider is responsible for decoding the
    vendor's JSON-string arguments). On a decode failure a provider should fall back to
    ``{"_raw": "<original string>"}`` rather than raising, so the loop never crashes.
    """

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMResult(BaseModel):
    """The normalized result of one model call."""

    text: str = ""
    #: Model-internal reasoning, when the backend surfaces it separately from ``text``
    #: (litellm normalizes Anthropic extended thinking and Groq-hosted reasoning models
    #: to ``message.reasoning_content``). Kept OUT of ``text`` so reasoning never leaks
    #: into the conversation as assistant prose; empty for models that don't reason.
    thinking: str = ""
    #: Raw thinking blocks with provider signatures, for faithful round-trip replay.
    #: Anthropic adaptive-thinking models return blocks carrying an opaque signature,
    #: sent back unmodified so the next turn keeps the model's reasoning.  The text is the
    #: same content as thinking (concatenated); this field preserves the per-block
    #: boundaries and signatures that thinking (a plain string) cannot carry.
    #: A block with a ``note`` is a progress update and no reasoning (ADR-0485): ``note`` is
    #: what the model told its reader beside a tool call, and ``thinking`` leaves it out.
    thinking_blocks: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str | None = None
    #: The model id the BACKEND echoed on this response (ADR-0214), which is not always
    #: the id the request named: an endpoint may publish several ids as aliases onto one
    #: set of weights, and a router answers with its own canonical name. A run tagged only
    #: by what it ASKED for cannot be reconstructed afterwards -- the server's access log
    #: records the name it resolved to, not the one the caller sent, so the echo is the
    #: only place the two are ever seen side by side. ``None`` when the backend echoed no
    #: model at all. Buffered calls only: a STREAMED call has no such fact to carry, because
    #: litellm stamps the requested model onto every chunk it builds (measured 2026-09-22).
    #: A gateway's fallback to another model is warned on both paths, from its own response
    #: headers (ADR-0305).
    served_model: str | None = None
    #: The output cap this call was sent when the provider held it under the one asked for, so
    #: that the room the window left the prompt, not the model's cap or the caller's, bounded
    #: the answer (ADR-0308); ``None`` when the cap went out as asked. A reasoning overflow
    #: under such a cap compacts before its retry (ADR-0310).
    clamped_output_cap: int | None = None
    usage: Usage = Field(default_factory=Usage)
    raw: dict[str, Any] | None = None

    @property
    def has_tool_calls(self) -> bool:
        """Whether the model requested any tool invocations."""
        return bool(self.tool_calls)


class UnknownContextWindow(ValueError):
    """A model whose context window nobody knows (ADR-0066).

    Raised at startup (naming every offender) and at provider construction — never
    swallowed into a stand-in number. The message names the model, what was checked, and
    the value the server declares when its ``/v1/models`` listing has one, so the operator
    pastes it into the model's config entry once. A configuration error, not a provider
    failure: it must not be retried, failed over, or reported as ``provider_error``.
    """


@dataclass(frozen=True)
class WindowResolution:
    """Where a model's context window came from (ADR-0066) — and what the server says.

    ``window`` is the number every window-keyed limit runs on; ``source`` names it:
    ``config`` (the model's own entry), ``registry`` (the checked-in table or litellm's
    metadata), ``sentinel`` (a routing name, no model yet), or ``unknown`` (nobody knows
    — the provider refuses to exist). ``served`` is what the server's ``/models`` listing
    declares when it was consulted and had a figure; it is a CHECK, never the source.
    """

    window: int | None
    source: str
    served: int | None = None

    @property
    def mismatch(self) -> bool:
        """The server declares a different window than the one in force."""
        return self.window is not None and self.served is not None and self.served != self.window

    def describe(self) -> str:
        """``131,072 (config)`` / ``128,000 (registry)`` / ``unknown`` — for info panels."""
        if self.window is None:
            return "unknown" if self.source == "unknown" else f"({self.source})"
        text = f"{self.window:,} ({self.source})"
        if self.served is not None:
            text += f" — server declares {self.served:,}" if self.mismatch else ", server agrees"
        return text


class Capabilities(BaseModel):
    """Static facts about a model, used for routing and context budgeting."""

    supports_tools: bool = True
    #: The model nominally supports tools but fails them in practice (e.g. emits a
    #: format its host rejects). Reliability is capability METADATA, not a hardcoded
    #: sort: the auto-resolver skips tools-unreliable models whenever the session
    #: has tools registered, so the rule survives future model additions. (D21)
    tools_unreliable: bool = False
    #: The provider has REMOVED this model from its live catalog. Kept in the
    #: registry so historical receipts and pinned configs still resolve their
    #: capability facts, but nothing may ROUTE to it. Structured rather than a
    #: comment because a comment cannot be asserted: qwen3-32b was decommissioned
    #: 2026-07-19, the note was written in the registry, its successor's
    #: capabilities were registered — and DEFAULT_CATEGORY_MODELS kept routing two
    #: categories to the dead model for ten days because nothing checked.
    decommissioned: bool = False
    supports_vision: bool = False
    supports_caching: bool = False
    #: The model's context window in tokens. ``None`` means UNKNOWN — a first-class state,
    #: never a stand-in number (ADR-0066). The loop refuses to run on an unknown window, and
    #: the litellm provider refuses to be built on one, because every window-keyed limit
    #: (the seam clamp, the compaction threshold, overflow recovery) inherits it: the old
    #: 8,192 default silently cut every skill body on a 131k pod to 6 KB (2026-08-28).
    context_window: int | None = None
    max_output: int | None = None
    #: Maximum number of ``stop`` sequences the backend accepts in one request (e.g. the
    #: OpenAI Chat Completions API rejects more than 4). ``None`` means unbounded / unknown;
    #: the text tool-calling layer caps its sentinel list to this when set. (audit2 #8)
    max_stop_sequences: int | None = None
    #: The thinking switch reaches the model as written (ADR-0366): through a self-hosted
    #: OpenAI-compatible server on a configured ``api_base`` (ADR-0181), and the server has not
    #: refused it by name. The compaction summarizer turns thinking off only where this holds.
    thinking_switch: bool = False
    #: The route's own request body sets the switch (ADR-0366): a zakpick category's ``thinking``
    #: or the operator's ``extra_body``. The summarizer is then asked as configured, unless the
    #: ``summarizer_thinking`` setting is false.
    thinking_configured: bool = False


# ── Streaming events (yielded by Provider.astream) ───────────────────────────
# These describe the *provider*-level token stream; the agent loop consumes them and
# re-emits its own client-facing AgentEvent stream (see zakcode.events), the one the
# HTTP/SSE server sends. Discriminated on ``event`` so a heterogeneous stream is
# trivially (de)serializable.


class StreamTextDelta(BaseModel):
    """An incremental chunk of assistant text."""

    event: Literal["text_delta"] = "text_delta"
    text: str


class StreamThinkingDelta(BaseModel):
    """An incremental chunk of model *reasoning* ("thinking"), never assistant text.

    A SEPARATE variant from :class:`StreamTextDelta` on purpose, and the separation
    is the invariant — not a stylistic choice. Reasoning must never be concatenated
    into the assistant's answer: it is the model's scratchpad, it is not addressed
    to the user, and on some providers it is explicitly not for display alongside
    output. Giving it its own event type is what lets a client render it in its own
    region (dim, collapsible, discarded) while making the "just treat it as text"
    mistake impossible to make by accident.

    Reasoning models emit these incrementally throughout a thinking phase that can
    last minutes; before this variant existed the mapper dropped every one of them
    and a streaming client saw a silent zero-byte window for the whole phase.
    """

    event: Literal["thinking_delta"] = "thinking_delta"
    text: str
    #: The opaque signature for this thinking block, when the provider surfaces one.
    #: Anthropic adaptive-thinking models bind each block to the conversation that made
    #: it; the block is replayed unmodified on the next turn.  Leaving a block out is
    #: accepted (measured 2026-10-17); replaying one after the conversation changed is
    #: not, which the provider handles with ``drop_block``.  The signature arrives on the
    #: LAST streaming chunk of a thinking block, alone; earlier chunks carry None.
    signature: str | None = None
    #: What the block tells the reader, where it is a progress update (ADR-0485): some Claude
    #: models write their words beside a tool call as a thinking block. The event is then the
    #: whole block, ``text`` is kept for its replay, and the loop shows ``note`` as text.
    note: str = ""


class StreamToolCallDelta(BaseModel):
    """An incremental fragment of a tool call, keyed by ``index``.

    Only the first fragment for a given ``index`` carries ``id``/``name``; later
    fragments carry partial ``arguments_delta`` strings to be concatenated and
    JSON-parsed once the call is complete (the streaming-accumulator's job).
    """

    event: Literal["tool_call_delta"] = "tool_call_delta"
    index: int
    id: str | None = None
    name: str | None = None
    arguments_delta: str = ""


class StreamUsage(BaseModel):
    """Token/cost usage for the streamed turn (typically the final chunk)."""

    event: Literal["usage"] = "usage"
    usage: Usage = Field(default_factory=Usage)


class StreamDone(BaseModel):
    """Terminal event: the model finished this streamed response."""

    event: Literal["done"] = "done"
    finish_reason: str | None = None
    #: As :attr:`LLMResult.clamped_output_cap`, for the streamed call (ADR-0310).
    clamped_output_cap: int | None = None


ProviderStreamEvent = Annotated[
    StreamTextDelta | StreamThinkingDelta | StreamToolCallDelta | StreamUsage | StreamDone,
    Field(discriminator="event"),
]


# ── Error taxonomy ───────────────────────────────────────────────────────────


class ProviderError(Exception):
    """Base class for all normalized provider errors."""


class AuthError(ProviderError):
    """Authentication/authorization failed (bad or missing credentials)."""


class ContextWindowExceeded(ProviderError):
    """The request exceeded the model's context window.

    Signals the loop to compact rather than retry — this is never retried.
    """


class RateLimited(ProviderError):
    """The provider rate-limited the request.

    ``retry_after`` is the server-suggested delay in seconds, when known.
    """

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class TimedOut(RateLimited):
    """The request exceeded a client-side timeout: the whole-call ceiling
    (``ZAKCODE_REQUEST_TIMEOUT``, the default ``bound``) or the streaming per-gap
    stall bound (``ZAKCODE_STREAM_STALL_TIMEOUT``).

    Subclasses :class:`RateLimited` ONLY for its bounded-retry semantics. The
    operator-facing notice must name the timeout, not a rate limit: on an
    uncached local backend a long-context call can genuinely need more than the
    configured timeout, and every retry pays the full prefill again — so the
    remedy is the timeout knob (or a smaller call), and a "rate limited" label
    sends the operator to the wrong one (boot wedges on a self-hosted pod,
    2026-08-25).

    ``bound`` names WHICH knob, and the loop's retry notice prints it. Naming the
    whole-call ceiling for every expiry sent operators to the wrong knob again:
    On a self-hosted pod 2026-09-23, eleven calls aborted with zero chunks
    received, seven
    of them at the 600s stall default, and every notice read
    ``request timed out (ZAKCODE_REQUEST_TIMEOUT)``.

    A first-chunk expiry under a LEARNED bound (ADR-0248: the prompt-scaled wait
    between the stall floor and the whole-call ceiling) carries a descriptive
    ``bound`` instead of a knob name, because no knob set it; its message says
    what the next attempt will wait. So does a 504 that an ingress in front of the
    API answered before the client ceiling expired, ``gateway ingress 504``: the
    server side cut that call, and no knob here would have helped (ADR-0306). Only
    the ingress's web page names the ingress; a 504 the gateway answers itself, as
    JSON, is ``gateway 504`` (ADR-0316).
    """

    def __init__(
        self,
        message: str,
        retry_after: float | None = None,
        *,
        bound: str = "ZAKCODE_REQUEST_TIMEOUT",
    ) -> None:
        super().__init__(message, retry_after=retry_after)
        self.bound = bound


class ProviderUnavailable(RateLimited):
    """The provider could not be reached, or answered with a server error: a refused or
    dropped connection, a 5xx.

    Subclasses :class:`RateLimited` ONLY to ride its retry, under the same wall-clock
    backoff horizon as a 429: an inference pod whose router or engine restarts is back
    within a minute or two, and waiting is the remedy. The notice must say what happened,
    as :class:`TimedOut`'s does. Measured 2026-09-23: a pod's router restarted at 06:27Z
    and all three sessions on it reported "rate limited; retrying" for an outage no quota or
    throttle caused.
    """


class ModelOutputRejected(RateLimited):
    """The provider rejected the model's own output (e.g. a malformed tool call).

    Groq returns HTTP 400 with ``code: "tool_use_failed"`` when the model emits a
    tool call its validator cannot parse. Like a 429, the documented remedy is to
    retry the call — the model usually produces a valid tool call on the next
    attempt — so this subclasses :class:`RateLimited` to ride the loop's bounded
    retry machinery, with ``retry_after=0`` (nothing to wait for).
    """

    #: What the loop's retry notice says happened. A subclass that is not a malformed tool
    #: call names its own cause, so the notice never blames the model for the provider.
    reason = "provider rejected a malformed tool call"

    def __init__(self, message: str) -> None:
        super().__init__(message, retry_after=0.0)


class ContentFiltered(ModelOutputRejected):
    """The provider answered HTTP 200 but withheld the answer: no text, no tool call, and
    ``finish_reason="content_filter"``.

    A filter on the route emptied the response, which is not the model going silent (the
    loop's empty-completion gate nudges a model that goes silent, and a turn that had
    already spoken ended clean on it). Reported 2026-10-13 for a Claude route behind an
    OpenAI-compatible gateway, cause unconfirmed: an occasional empty 200 on long text that a
    sibling model answered. litellm files several refusals under the same finish reason (a
    model's own safety refusal among them), so a real refusal arrives here too and is reported
    as a filter. The loop samples again ONCE, at the configured temperature, and when that is
    withheld too the turn ends ``provider_error`` carrying this text, so the operator sees the
    filter, not an empty answer.

    The call was billed even though it raised, so the exception carries what it cost for the
    loop to record: nothing else would.
    """

    reason = "provider's content filter withheld the answer"

    def __init__(self, message: str, *, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.usage = usage


class RequestFailed(ProviderError):
    """A request failed for a reason not covered by the more specific errors."""


class ToolUseRefused(RequestFailed):
    """The backend refused the function tools the request carried (ADR-0303).

    Raised only for a 4xx that answered a request with ``tools`` in the wording a backend uses
    to say it takes none (:func:`tool_use_unsupported`). The text-protocol wrapper catches it and
    answers the call, and every later one of the session, with the tools in the prompt instead;
    without that wrapper it is the :class:`RequestFailed` it always was.
    """


class QuotaExhausted(ProviderError):
    """The account is out of quota/credit — a PERMANENT refusal, never retried.

    Deliberately NOT a :class:`RateLimited` subclass, and that is the entire fix.
    A quota refusal arrives as HTTP 429 exactly like a transient throttle, so it
    classified as ``RateLimited`` and rode the loop's ~15-minute backoff horizon:
    fifteen minutes of billed compute per turn whose outcome is guaranteed to be
    zero tokens, because the remedy is a billing action outside the fleet's
    control and no retry can reach it.

    Measured 2026-09-14 on a live dev vessel: the first call refused
    at 12:04:25, the loop logged "rate limited; retrying" throughout, and the
    provider's real message surfaced only at 12:19:26 when the budget ran out —
    the turn ended ``stop_reason="provider_error"``, iterations=1, tokens=0,
    transcript 0 B. A run capped or stopped before budget exhaustion never
    reaches the line that carries the truth at all.

    Because this subclasses :class:`ProviderError` directly, neither ``except
    RateLimited`` retry site can catch it, and it reaches the loop's graceful
    ``provider_error`` terminal on the FIRST refusal — which records ``str(exc)``,
    the provider's own text, as the turn error. The fast exit and the operator
    diagnostic are therefore properties of the CLASS, not of a branch someone has
    to remember to keep.
    """


#: Substrings that identify a PERMANENT quota/credit refusal. Lower-cased compare.
#:
#: MEASURED (2026-09-15): litellm maps HTTP 429 to ``RateLimitError`` on
#: the STATUS CODE ALONE — eight 429 branches in ``exception_mapping_utils.py``,
#: not one of which reads the response body's ``code`` — and ``insufficient_quota``
#: appears ZERO times across its 1,812 files. The permanent-vs-transient
#: distinction is ERASED before the exception reaches us, so no widening of the
#: exception TYPE can recover it. The message text is the only carrier left, which
#: is why this list exists at all rather than a richer type lattice.
#:
#: THIS LIST IS A JUDGEMENT CALL, NOT A MEASUREMENT. It is the vendor phrasing
#: known at the time of writing; no sample of a real error body is recorded in this
#: repo. It is deliberately the ONE place to extend when a provider's wording is
#: observed to differ.
#:
#: Never key a marker on a FIELD NAME such as ``api_key`` / ``token`` / ``secret``
#: / ``password`` / ``bearer``: :func:`~zakcode.secrets.redact_secrets` replaces the
#: value following those names, so such a marker would be destroyed before any
#: reader saw it — silently, and with no error. Key on the literal, as below.
QUOTA_EXHAUSTION_MARKERS: tuple[str, ...] = (
    "insufficient_quota",
    "exceeded your current quota",
    "billing_hard_limit_reached",
    "out of credits",
    "credit balance is too low",
)


def quota_exhaustion_marker(text: str | BaseException) -> str | None:
    """Return the marker proving ``text`` is a permanent quota refusal, else None."""
    lowered = str(text).lower()
    for marker in QUOTA_EXHAUSTION_MARKERS:
        if marker in lowered:
            return marker
    return None


#: Substrings that identify a request the model's CONTEXT WINDOW could not hold.
#: Lower-cased compare.
#:
#: WHY THE TEXT. litellm names an overflow (``ContextWindowExceededError``) only when its
#: sniff list for the provider it believes it is calling matches the wording, and the list for
#: an OpenAI-compatible route is short. A gateway in front of Bedrock speaks the OpenAI wire,
#: so litellm sees ``openai`` while the body is in Bedrock's words ("Input is too long for
#: requested model"), and the overflow arrives as a plain ``BadRequestError``. That maps to
#: ``RequestFailed``, the loop's compact-and-retry never runs, and the turn ends
#: ``provider_error`` where one compaction would have saved it.
#:
#: A LiteLLM proxy has already run litellm's own mapping on its side, and the class name
#: (``litellm.ContextWindowExceededError``) is written into the body it returns. litellm's
#: client re-raises that name for its ``litellm_proxy`` route (it searches the text for
#: ``litellm\.\w+Error``, ``extract_and_raise_litellm_exception``) and never for ``openai/``,
#: which is the route a gateway is configured as here. The class name is the first marker for
#: that reason, and the only one that cannot mean anything else.
#:
#: MEASURED (2026-10-14, litellm 1.86.2): an ``openai.BadRequestError`` carrying each of the
#: first four wordings below, run through ``litellm.exception_type`` for provider ``openai``,
#: comes out a plain ``BadRequestError`` every time; ``tests/test_context_overflow_
#: classification.py`` reruns that probe, so a litellm that learns a wording shows as a test
#: that stops being a regression test, not as a silent change.
#:
#: THIS LIST IS A JUDGEMENT CALL, NOT A MEASUREMENT OF A LIVE GATEWAY. Like the quota markers
#: above it is the vendor phrasing known at the time of writing, and the one place to extend
#: when a provider's wording is observed to differ.
#:
#: Every entry names the SIZE OF THE INPUT. A phrase that also reads as a throttle is left out
#: on purpose: Bedrock's token-rate refusal is "Too many tokens, please wait before trying
#: again" (HTTP 429), and a marker on "too many tokens" would compact a transcript to cure a
#: rate limit. :meth:`LiteLLMProvider._map_error` also checks these only after the rate-limit
#: type, so a throttle stays a throttle whatever its text says.
CONTEXT_OVERFLOW_MARKERS: tuple[str, ...] = (
    # A LiteLLM proxy's own classification, carried in the body text.
    "contextwindowexceedederror",
    # Bedrock (Converse and InvokeModel), and Anthropic's validation behind it.
    "input is too long for requested model",
    "prompt is too long",
    "too many input tokens",
    # Anthropic, when the input plus ``max_tokens`` does not fit the window.
    "exceed context limit",
    # OpenAI, Azure and the servers that copy them: the sentence Chat Completions uses, the
    # one the Responses API uses, and the error code for a path that still carries it
    # (litellm's own mapping for an ``openai`` route keeps the message and drops the code).
    "maximum context length",
    "exceeds the context window",
    "context_length_exceeded",
    # llama.cpp: "request (N tokens) exceeds the available context size (M tokens)".
    "exceeds the available context size",
)


def context_overflow_marker(text: str | BaseException) -> str | None:
    """Return the marker proving ``text`` is a context-window overflow, else None."""
    lowered = str(text).lower()
    for marker in CONTEXT_OVERFLOW_MARKERS:
        if marker in lowered:
            return marker
    return None


#: How a provider names a request field it refuses, one pattern per vendor phrasing
#: (case-insensitive; group 1 is the field). The list is a JUDGEMENT CALL like the quota
#: markers above — the phrasings known at the time of writing — and the one place to
#: extend when a vendor's wording is observed to differ. The Vertex form is the measured
#: one (2026-09-17, a served workspace on ``vertex_ai_beta``), and it arrives with the JSON
#: body's quotes backslash-escaped inside a bytes repr, which the ``\\*`` runs absorb.
#:
#: A pattern alone NEVER decides anything: :func:`rejected_request_field` returns a name
#: only when it is one the caller SENT. That gate is what keeps the repair honest — a
#: provider complaining about ``tools`` or ``messages`` is a real defect to surface, not
#: a field to strip and retry.
REJECTED_FIELD_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Google (Vertex AI / Gemini): Invalid JSON payload received. Unknown name "x": …
    re.compile(r"unknown name\s+\\*[\"']([\w.\[\]-]+)\\*[\"']", re.IGNORECASE),
    # OpenAI: Unrecognized request argument supplied: x  (or "arguments … x, y")
    re.compile(r"unrecognized request arguments?\s+supplied:\s*([\w.,\s-]+)", re.IGNORECASE),
    # Anthropic (pydantic-style): x: Extra inputs are not permitted
    re.compile(r"([\w.]+):\s*extra inputs are not permitted", re.IGNORECASE),
    # AWS Bedrock's own request validator (reported 2026-10-13 for Nova and Llama 4, through an
    # OpenAI-compatible gateway): Malformed input request: #: extraneous key [x] is not
    # permitted, please reformat your input and try again. The Claude route on the same host
    # was reported answering in the Anthropic form above.
    re.compile(r"extraneous key\s*\[([^\]]+)\]\s*is not permitted", re.IGNORECASE),
    # FastAPI / pydantic v2 body validation (vLLM and kin): 'loc': ('body', 'x')
    re.compile(r"[\(\[]\s*[\"']body[\"'],\s*[\"']([\w.]+)[\"']", re.IGNORECASE),
    # Generic server phrasings.
    re.compile(r"unexpected keyword argument\s+[\"']([\w.]+)[\"']", re.IGNORECASE),
    re.compile(r"unknown (?:field|parameter|param|argument)s?[:\s]+[\"']?([\w.]+)", re.IGNORECASE),
    re.compile(r"unsupported parameter:?\s*[\"']([\w.]+)[\"']", re.IGNORECASE),
)


def rejected_request_field(text: str | BaseException, sent: Iterable[str]) -> str | None:
    """The field named in a request refusal ``text``, if it is one of the ``sent`` keys.

    ``sent`` lists the request fields the caller is willing to give up (the keys it
    added to the body itself, plus any wire-level aliases of a rendered kwarg). A dotted
    or bracketed path in the message (``extra_body.x``, ``x[0]``) matches on any of its
    segments, so a provider that reports the path still names the key. None when the
    text names nothing, or nothing the caller sent — the refusal is then a defect to
    surface, never a field to strip.
    """
    candidates = {key for key in sent if key}
    if not candidates:
        return None
    message = str(text)
    for pattern in REJECTED_FIELD_PATTERNS:
        for match in pattern.finditer(message):
            for raw in match.group(1).split(","):
                for segment in re.split(r"[.\[\]]", raw.strip()):
                    if segment in candidates:
                        return segment
    return None


#: The most of a provider's own message that :func:`provider_message` returns (ADR-0311). A
#: refusal is one short sentence at the start of the message, 157 characters at the longest
#: measured, so a few hundred hold it with room to spare.
PROVIDER_MESSAGE_MAX_CHARS = 400
#: One wrapper in front of a provider's message, as litellm and a LiteLLM proxy put it there: the
#: class name (``litellm.BadRequestError: ``), the provider tag (``OpenAIException - ``,
#: ``BedrockException - ``) and the openai SDK's status prefix, which litellm keeps when it found
#: no message in the body (``Error code: 400 - ``).
_MESSAGE_WRAPPER = re.compile(
    r"(?:litellm\.)?\w*Error:\s*|\w*Exception\s+-\s+|Error code:\s*\d{3}\s+-\s+"
)
_MESSAGE_LAYERS = 8
#: The largest body :func:`provider_message` parses as a Python literal. The openai SDK prints a
#: body it found no message in as the dict's repr (``Error code: 400 - {'error': '...'}``), and a
#: body that carries a refusal is a few hundred characters.
_LITERAL_BODY_MAX_CHARS = 16_384


def _envelope_message(text: str) -> str | None:
    """The message of the error object that opens ``text``, else None.

    The object is JSON, or the repr the openai SDK prints; its message is the body's
    ``message``, its ``error.message`` or a string ``error``, or a string ``detail``.
    """
    if not text.startswith("{"):
        return None
    body: Any
    try:
        body = json.JSONDecoder().raw_decode(text)[0]
    except ValueError:
        if len(text) > _LITERAL_BODY_MAX_CHARS:
            return None
        try:
            body = ast.literal_eval(text)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            return None
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    nested = error.get("message") if isinstance(error, dict) else error
    for candidate in (body.get("message"), nested, body.get("detail")):
        if isinstance(candidate, str):
            return candidate
    return None


def _innermost_message(text: str | BaseException) -> str:
    """The provider's own message in an error ``text``, whole: see :func:`provider_message`."""
    message = str(text).strip()
    for _ in range(_MESSAGE_LAYERS):
        wrapper = _MESSAGE_WRAPPER.match(message)
        if wrapper is not None:
            message = message[wrapper.end() :].lstrip()
            continue
        inner = _envelope_message(message)
        if inner is None:
            break
        message = inner.strip()
    return message


def provider_message(text: str | BaseException) -> str:
    """The provider's own message in an error ``text``, at most ``PROVIDER_MESSAGE_MAX_CHARS``.

    litellm's text is layered (ADR-0311): its wrapper (``litellm.BadRequestError: OpenAIException
    - ``), then the gateway's answer, which from a LiteLLM proxy is the same wrapper again around
    the vendor's JSON body and the router's trailer (``BedrockException - {"message":"..."}.
    Received Model Group=...``). This peels the wrappers and opens the envelopes down to the
    innermost message. Text with neither is its own message, cut the same way.
    """
    return _innermost_message(text)[:PROVIDER_MESSAGE_MAX_CHARS]


#: The most of a provider's message that a warning quotes (ADR-0316), the ellipsis included.
PROVIDER_QUOTE_MAX_CHARS = 200


def quoted_provider_message(text: str | BaseException) -> str:
    """The provider's own message in an error ``text``, as a warning quotes it (ADR-0316).

    Its whitespace is collapsed, and a message longer than ``PROVIDER_QUOTE_MAX_CHARS`` is cut
    after the last whole word that fits, with an ellipsis; a single word longer than that is cut
    inside it. A warning used to quote litellm's whole text, wrappers and all, cut at the 200th
    character wherever it fell.
    """
    message = " ".join(_innermost_message(text).split())
    if len(message) <= PROVIDER_QUOTE_MAX_CHARS:
        return message
    head = message[: PROVIDER_QUOTE_MAX_CHARS - 1]
    if message[PROVIDER_QUOTE_MAX_CHARS - 1] != " ":
        head = head.rpartition(" ")[0] or head
    return head + "…"


#: What may open a provider's message before the words of a refusal (ADR-0311): a short subject
#: (``This model``, ``Model route-a``), at most four words, none of them carrying a quote mark. A
#: backend that refuses says so at the start of its message; a sentence that a 400 about
#: something else only QUOTES, as a validation error printing the offending input does, sits
#: after a quote mark or after more words than that, and is not read.
_REFUSAL_SUBJECT = r"(?:[^\s'\"‘’“”]+\s+){0,4}?"

#: How a backend refuses the ``stop`` it was sent (ADR-0296). ``stop`` is a top-level argument
#: and neither sentence names it the way the phrasings above name a field, so the two are read
#: apart from them. Both are the MEASURED wordings (2026-10-14, two open models behind an
#: OpenAI-compatible gateway in front of Bedrock): the first from a model that takes no stop
#: at all, the second from one that takes a stop of a bounded length. Like the lists above they
#: are a judgement call and the one place to extend when a vendor words it differently. A
#: pattern alone NEVER decides anything: the caller reads them only for a 4xx that answered a
#: request which carried a ``stop``, and only at the start of the provider's own message
#: (ADR-0311).
_STOP_UNSUPPORTED = re.compile(
    _REFUSAL_SUBJECT + r"(?:doesn['’]?t|does not) support the stop[_ ]?sequences field",
    re.IGNORECASE,
)
_STOP_LENGTH_LIMIT = re.compile(
    _REFUSAL_SUBJECT
    + r"stop sequence\b[^'\"‘’“”]{0,80}?\blonger than the model limit of (\d+) characters?",
    re.IGNORECASE,
)


def stop_field_unsupported(text: str | BaseException) -> bool:
    """Whether the provider's message in ``text`` says the model takes no ``stop`` at all."""
    return _STOP_UNSUPPORTED.match(provider_message(text)) is not None


def stop_length_limit(text: str | BaseException) -> int | None:
    """The length the provider's message in ``text`` limits a stop sequence to, else None.

    The sentence says a sequence is "longer than the model limit of N characters" and asks for
    one "shorter than N characters". The two differ at exactly N, and a sequence of N that is
    refused costs the turn this reading exists to save, so a caller keeps only sequences
    STRICTLY shorter than N, which both readings accept.
    """
    match = _STOP_LENGTH_LIMIT.match(provider_message(text))
    return int(match.group(1)) if match else None


#: How a backend refuses the ``temperature`` and the tools a request carried (ADR-0303). The
#: MEASURED wordings (2026-10-14, a LiteLLM 1.9x gateway in front of Bedrock/Vertex relaying a
#: 400 in Bedrock's words): ``This model doesn't support the temperature field. Remove
#: temperature and try again.`` and ``This model doesn't support tool use.``, which on the
#: streamed path goes on ``in streaming mode.`` As with the stop sentences above, a pattern
#: alone NEVER decides anything: the caller reads them only for a 4xx that answered a request
#: which carried the field, and only at the start of the provider's own message (ADR-0311).
_TEMPERATURE_UNSUPPORTED = re.compile(
    _REFUSAL_SUBJECT + r"(?:doesn['’]?t|does not) support the temperature field", re.IGNORECASE
)
_TOOL_USE_UNSUPPORTED = re.compile(
    _REFUSAL_SUBJECT + r"(?:doesn['’]?t|does not) support tool use", re.IGNORECASE
)


def temperature_field_unsupported(text: str | BaseException) -> bool:
    """Whether the provider's message in ``text`` says the model takes no ``temperature``."""
    return _TEMPERATURE_UNSUPPORTED.match(provider_message(text)) is not None


def tool_use_unsupported(text: str | BaseException) -> bool:
    """Whether the provider's message in ``text`` says the model takes no function tools."""
    return _TOOL_USE_UNSUPPORTED.match(provider_message(text)) is not None


# ── Provider ABC ─────────────────────────────────────────────────────────────


class Provider(ABC):
    """Abstract interface every LLM backend implements.

    Implementations own message/tool translation, response normalization, transport-level
    retry, error-taxonomy mapping, and token/cost accounting. The agent loop holds only
    this type. Rate-limit retry POLICY (whether to wait out a 429, how long, how often)
    deliberately lives one level up, in the agent loop — the harness decides whether
    waiting is worth it, not the transport (a fixed jittered-backoff horizon; see the
    retry-policy constants in ``agent/loop.py``); implementations should surface a
    clean :class:`RateLimited` rather than retrying 429s themselves.
    """

    @abstractmethod
    async def acomplete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Run one non-streaming completion and return a normalized :class:`LLMResult`.

        ``tools`` are OpenAI-shaped JSON-schema tool definitions (the provider translates
        them per-backend). ``response_format`` is an OpenAI-shaped structured-output request
        (``{"type": "json_object"}`` or a ``json_schema`` block — see
        :func:`zakcode.providers.structured.make_response_format`); a backend that cannot honor
        it may ignore it, so callers must still VALIDATE the returned text (the kwarg is a
        request, not a guarantee). Implementations must map backend failures onto the error
        taxonomy above rather than leaking vendor exceptions.
        """
        raise NotImplementedError

    @abstractmethod
    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        """Best-effort token count for the given context.

        Prefer a real tokenizer when available. Rough estimates (e.g. char/4)
        are acceptable for providers without tokenizer access (local servers,
        bridge-based providers).
        """
        raise NotImplementedError

    @abstractmethod
    def capabilities(self) -> Capabilities:
        """Return static capabilities for the configured model."""
        raise NotImplementedError

    def model_id(self) -> str:
        """The litellm model string this provider runs, for per-model cost attribution.

        A concrete provider that knows its model overrides this (the loop tags each call's usage
        with it for the ``/cost`` breakdown). The default returns ``""`` — a provider without a
        single fixed model (or a test stub) simply isn't attributed, which is harmless.
        """
        return ""

    def prompt_cost(self, tokens: int, *, cached: int = 0) -> float | None:
        """What a prompt of ``tokens`` costs in USD, ``cached`` of them read from the backend's
        prompt cache, or ``None`` where the price is not known, which is not the same as free.

        The default knows no price. A provider that does overrides it, so that a caller with two
        ways to ask the same thing can take the cheaper one (ADR-0495).
        """
        return None

    async def astream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ProviderStreamEvent]:
        """Stream a completion as a sequence of :data:`ProviderStreamEvent`.

        The default implementation is **non-streaming**: it awaits
        :meth:`acomplete` and emits the whole result as one text delta (if any),
        one :class:`StreamToolCallDelta` per complete tool call, a usage event,
        and a done event. This makes streaming work for every provider out of the
        box; a concrete provider should override it with true token streaming.
        """
        # Forward structured-output only when set, so this default astream stays a transparent
        # passthrough for a minimal Provider whose acomplete predates response_format.
        if response_format is not None:
            kwargs["response_format"] = response_format
        result = await self.acomplete(messages, system=system, tools=tools, **kwargs)
        if result.thinking:
            # Reasoning keeps its own event type here too, so a consumer of the default
            # wrapper sees the same shape a true streaming provider emits (ADR-0056).
            yield StreamThinkingDelta(text=result.thinking)
        if result.text:
            yield StreamTextDelta(text=result.text)
        for index, call in enumerate(result.tool_calls):
            yield StreamToolCallDelta(
                index=index,
                id=call.id,
                name=call.name,
                arguments_delta=json.dumps(call.arguments),
            )
        yield StreamUsage(usage=result.usage)
        yield StreamDone(
            finish_reason=result.finish_reason, clamped_output_cap=result.clamped_output_cap
        )


__all__ = [
    "ToolCall",
    "LLMResult",
    "Capabilities",
    "StreamTextDelta",
    "StreamThinkingDelta",
    "StreamToolCallDelta",
    "StreamUsage",
    "StreamDone",
    "ProviderStreamEvent",
    "ProviderError",
    "AuthError",
    "ContextWindowExceeded",
    "RateLimited",
    "RequestFailed",
    "ToolUseRefused",
    "Provider",
    "UnknownContextWindow",
    "WindowResolution",
]
