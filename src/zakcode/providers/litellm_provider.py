"""litellm-backed :class:`Provider` implementation.

It translates the provider-neutral :class:`~zakcode.messages.Message` model into the
OpenAI-shaped wire format litellm expects, performs the async completion call, buffered or
streamed, and normalizes the response back into an
:class:`~zakcode.providers.base.LLMResult` or provider stream events. Only this module and
``registry.py`` import litellm (``tests/test_contracts.py`` holds the list).

litellm has no published type stubs, so calls into it are treated as ``Any`` and
their results are validated/narrowed explicitly before use.

Parts of this file, roughly in order:

* set-up of litellm at import: its flags, the keepalive transport, and the watchers that log
  what a request and its stream carry (``_watch_stream_events``, ``_watch_request_bodies``);
* error texts and failed imports (``_page_text``, ``_failed_import``, ``_google_import_behind``);
* rules by model name (``_is_openai_gpt5_fixed_temperature_model``,
  ``_is_gemini_sampling_deprecated_model``, ``_is_anthropic_adaptive_thinking_model``,
  ``_is_openai_gpt56_tools_effort_none_model``);
* context-window discovery (``probe_served_window``, ``resolve_context_window``);
* prompt-cache and tool-pairing helpers (``_supports_cache_control``,
  ``_conversation_breakpoint``, ``_pair_tool_calls``);
* :class:`LiteLLMProvider`: ``_translate_messages``; usage and cost (``_extract_usage``,
  ``_litellm_token_cost``); ``_normalize``; the refusals it learns from (``_wants_effort_none``,
  ``_refuse_rejected_field``, ``_refuse_stop``, ``_refuse_temperature``) and ``_map_error``;
  ``_build_kwargs``, the one place every request is built; ``acomplete``; ``astream`` and its
  per-chunk time bound (``_bounded_chunks``); ``count_tokens`` and ``capabilities``.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import hashlib
import html
import inspect
import json
import logging
import math
import os
import re
import socket
import time
import urllib.request
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from typing import Any

import httpx

from zakcode.config import Settings
from zakcode.messages import (
    Message,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from zakcode.providers import _env
from zakcode.providers.anthropic_pool import NO_MEMBER, AnthropicPoolRing, PoolEmpty, ring_for
from zakcode.providers.base import (
    AuthError,
    Capabilities,
    ContentFiltered,
    ContextWindowExceeded,
    LLMResult,
    ModelOutputRejected,
    Provider,
    ProviderError,
    ProviderStreamEvent,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    RequestFailed,
    StreamDone,
    StreamTextDelta,
    StreamThinkingDelta,
    StreamToolCallDelta,
    StreamUsage,
    TimedOut,
    ToolCall,
    ToolUseRefused,
    UnknownContextWindow,
    WindowResolution,
    context_overflow_marker,
    quota_exhaustion_marker,
    quoted_provider_message,
    rejected_request_field,
    stop_field_unsupported,
    stop_length_limit,
    temperature_field_unsupported,
    tool_use_unsupported,
)
from zakcode.providers.beta_headers import allow_provider_betas
from zakcode.providers.endpoints import (
    LocalOnlyViolation,
    agent_region_is_plain,
    classify_destination,
    is_sentinel,
    model_uses_generic_endpoint,
    provider_prefix,
)
from zakcode.providers.hipaa import (
    HipaaEndpointViolation,
    HipaaModelViolation,
    check_chat_completions_only,
    check_model,
)
from zakcode.providers.labels import ModelRef
from zakcode.providers.model_entries import register_missing_entries
from zakcode.providers.registry import _strip_provider_prefix, get_capabilities
from zakcode.providers.spend_gate import get_gate
from zakcode.providers.thinking import (
    THINKING_SWITCH_KEY,
    reasoning_effort_reaches,
    render_reasoning_effort,
    render_thinking_switch,
    rendered_thinking_wire_names,
    thinking_switch_verbatim,
)
from zakcode.secrets import redact_secrets
from zakcode.usage import Usage

with _env.litellm_import_mode():
    import litellm
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator as AnthropicStreamParser
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

# Drop kwargs unsupported by a given backend (e.g. temperature on some models)
# rather than raising. Set once at import time. ``setattr`` avoids a spurious
# attr-defined error (litellm ships no type stubs for this module global).
setattr(litellm, "drop_params", True)  # noqa: B010
# Don't print litellm's "Give Feedback / Get Help" banner to the console on every
# provider exception — errors reach the operator through the ProviderError taxonomy,
# not via a library writing directly to stdout mid-conversation.
setattr(litellm, "suppress_debug_info", True)  # noqa: B010
# A process that cannot fetch litellm's remote price map loads the one bundled in the installed
# litellm, which can lack a model the deployment is configured with: its calls would read as
# unpriced and the model as one nothing is known about (ADR-0281). Register litellm's own entry
# for each such model. After ``suppress_debug_info``: registering probes an id the map lacks, and
# litellm prints a provider-list banner for that probe unless debug info is suppressed.
register_missing_entries(litellm)
# Reach providers over httpx, not litellm's default aiohttp transport (ADR-0239). litellm
# caches one HTTP client per endpoint and event loop for an hour, then drops it unclosed on
# purpose, since a request may still hold it. When the collector reclaims an aiohttp session
# that way, aiohttp reports "Unclosed client session" through asyncio at ERROR, and a CLI
# prints it in its own output: about once an hour on a long session. An httpx client is
# reclaimed without a word. Nothing here needs aiohttp's throughput: calls go out a few at
# a time, and each one waits seconds to minutes on the model.
setattr(litellm, "disable_aiohttp_transport", True)  # noqa: B010


def _keepalive_socket_options() -> list[tuple[int, int, int]]:
    """SO_KEEPALIVE plus its probe schedule, spelled with the constants this platform has.

    60s idle before the first probe, then up to five probes 30s apart — the schedule litellm
    applies on the aiohttp transport ADR-0239 turned off, so a dead peer is noticed within
    210s. macOS names the idle option ``TCP_KEEPALIVE``; a platform missing a constant keeps
    the kernel's default for that one and still gets SO_KEEPALIVE.
    """
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    for name, value in (("TCP_KEEPIDLE", 60), ("TCP_KEEPALIVE", 60)):
        if hasattr(socket, name):
            options.append((socket.IPPROTO_TCP, getattr(socket, name), value))
            break
    for name, value in (("TCP_KEEPINTVL", 30), ("TCP_KEEPCNT", 5)):
        if hasattr(socket, name):
            options.append((socket.IPPROTO_TCP, getattr(socket, name), value))
    return options


def _proxy_environment_configured() -> bool:
    """Whether the environment names a proxy, read as httpx reads it (HTTP/HTTPS/ALL_PROXY)."""
    proxies = urllib.request.getproxies()
    return any(proxies.get(scheme) for scheme in ("http", "https", "all"))


def _httpx_transport_with_keepalive() -> httpx.AsyncHTTPTransport | None:
    """The transport litellm builds for its httpx clients, with TCP keepalive on every socket.

    Replaces ``AsyncHTTPHandler._create_httpx_transport`` (ADR-0249). A buffered call's only
    bound is ``request_timeout``, and nothing probes an idle ESTABLISHED socket unless the
    kernel is told to: a backend that reboots mid-request otherwise holds the call for the
    whole timeout — three workers, an hour each, for a ten-minute outage, measured
    2026-09-24. litellm exposes no socket-option hook on its httpx path (its keepalive
    factory serves only the aiohttp transport), so the one builder every per-loop client goes
    through carries the options instead. litellm's own ``force_ipv4`` choice is kept. A live
    backend answers probes from the kernel however busy the model is, so a slow prefill or a
    long generation cannot trip it. Pinned by ``tests/test_provider_keepalive.py``.

    The one case it returns ``None`` instead is a process whose environment names a proxy
    (ADR-0280), as litellm's own builder does unless ``force_ipv4`` is set. httpx reads
    HTTP_PROXY, HTTPS_PROXY, ALL_PROXY and NO_PROXY only for a client built without an
    explicit transport, so a transport returned here would send every call direct, and a
    process whose only way out is that proxy would reach nothing. The connections httpx then
    opens, through the proxy or exempted by NO_PROXY, carry its default socket options.
    Pinned by ``tests/test_provider_proxy_env.py``.
    """
    if _proxy_environment_configured():
        return None
    local_address = "0.0.0.0" if getattr(litellm, "force_ipv4", False) else None
    return httpx.AsyncHTTPTransport(
        local_address=local_address, socket_options=_keepalive_socket_options()
    )


setattr(AsyncHTTPHandler, "_create_httpx_transport", staticmethod(_httpx_transport_with_keepalive))  # noqa: B010

logger = logging.getLogger("zakcode.providers")

#: How many ``input_transformations`` entries one log line spells out.
_TRANSFORMATIONS_SHOWN = 8


def _log_input_transformations(event: Any) -> None:
    """Log what the API says it did to this request's thinking blocks, if anything.

    With the ``thinking-binding-controls-2026-08-01`` beta header a response carries
    ``input_transformations``: one entry per thinking block the API dropped, or let through,
    after it failed a binding check, and dropping blocks invalidates the prompt cache from the
    first dropped one on. When streaming, the list is in the ``message_start`` event's
    ``message``. litellm 1.86.2 reads only that event's usage, so it is read here.
    https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/fix-bound-to-a-different-conversation
    """
    if not isinstance(event, dict) or event.get("type") != "message_start":
        return
    message = event.get("message")
    entries = message.get("input_transformations") if isinstance(message, dict) else None
    if not isinstance(entries, list) or not entries:
        return
    shown = [
        " ".join(str(entry.get(key))[:80] for key in ("type", "reason", "path"))
        for entry in entries[:_TRANSFORMATIONS_SHOWN]
        if isinstance(entry, dict)
    ]
    logger.info(
        "input_transformations: the API reported %d thinking block change(s) on this request: %s",
        len(entries),
        "; ".join(shown),
    )


def _watch_stream_events() -> None:
    """Run :func:`_log_input_transformations` on each event litellm's Anthropic stream parses."""
    parse = AnthropicStreamParser.chunk_parser
    if getattr(parse, "_zakcode_watched", False):
        return

    def chunk_parser(self: Any, chunk: dict[str, Any]) -> Any:
        _log_input_transformations(chunk)
        return parse(self, chunk)

    chunk_parser._zakcode_watched = True  # type: ignore[attr-defined]
    setattr(AnthropicStreamParser, "chunk_parser", chunk_parser)  # noqa: B010


_watch_stream_events()


#: The blocks of the last requests (:func:`_request_blocks`), newest last, each with its model.
_recent_requests: deque[tuple[Any, list[tuple[str, str, str, int, bool]]]] = deque(maxlen=8)


def _request_blocks(body: dict[str, Any]) -> list[tuple[str, str, str, int, bool]]:
    """Each block of a Messages API request, in the order its prompt cache reads them.

    The cache covers ``tools``, ``system``, then ``messages``, up to a marked block
    (https://platform.claude.com/docs/en/build-with-claude/prompt-caching). A block is
    ``(where, digest, shape, position, marked)``: its place as sent; a digest of its role and
    content without ``cache_control``, key order kept, since the cache reads that order too; its
    role, type and size; its place as the 20-block lookback counts it, where a run of
    ``tool_use`` or of ``tool_result`` blocks is one place; and whether it carries a marker.
    """
    parts: list[tuple[str, str, Any]] = [
        (f"tools.{i}", "tool", tool) for i, tool in enumerate(body.get("tools") or [])
    ]
    system = body.get("system")
    if isinstance(system, str):
        system = [{"type": "text", "text": system}]
    parts += [(f"system.{i}", "system", block) for i, block in enumerate(system or [])]
    for m, message in enumerate(body["messages"]):
        content = message.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        parts += [
            (f"messages.{m}.content.{c}", str(message.get("role")), block)
            for c, block in enumerate(content or [])
        ]
    blocks: list[tuple[str, str, str, int, bool]] = []
    position, run = 0, ""
    for where, role, block in parts:
        marked = isinstance(block, dict) and "cache_control" in block
        if isinstance(block, dict):
            block = {key: value for key, value in block.items() if key != "cache_control"}
        text = json.dumps([role, block], default=str)
        kind = str(block.get("type") or "") if isinstance(block, dict) else ""
        if kind != run or kind not in ("tool_use", "tool_result"):
            position += 1
        run = kind
        shape = f"{role} {kind}".strip() + f" ({len(text)} chars)"
        blocks.append((where, hashlib.sha256(text.encode()).hexdigest(), shape, position, marked))
    return blocks


def _marked_positions(blocks: list[tuple[str, str, str, int, bool]]) -> str:
    """The positions of the blocks that carry a cache marker, e.g. ``1, 12``, or ``none``."""
    return ", ".join(str(position) for *_, position, marked in blocks if marked) or "none"


def _log_request_prefix(body: Any) -> None:
    """Log how far this request repeats the most similar recent one, block by block.

    One line per request: among the last eight requests of the same model, the one whose start
    this request repeats furthest (the newer of two alike), how many requests back it was, the
    first block that differs, where each puts its cache markers, and whether that request's
    prefix up to its last marker repeats whole; blocks after that marker are not cached, so
    their change costs no read. Places, roles, types and sizes are logged, never content.
    Finding what changed before a dropped thinking block starts with this comparison:
    https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/fix-bound-to-a-different-conversation
    """
    if not isinstance(body, dict) or not body.get("messages"):
        return
    model, blocks = body.get("model"), _request_blocks(body)
    closest: list[tuple[str, str, str, int, bool]] = []
    same = back = 0
    for age, (other_model, other) in enumerate(reversed(_recent_requests), start=1):
        if other_model != model:
            continue
        pairs = zip(other, blocks, strict=False)
        n = next(
            (i for i, (old, new) in enumerate(pairs) if old[:2] != new[:2]),
            min(len(other), len(blocks)),
        )
        if n > same:
            closest, same, back = other, n, age
    _recent_requests.append((model, blocks))
    if not same:
        logger.info(
            "request_prefix: no recent request starts as this one does; now %d blocks, cache "
            "markers at positions %s",
            len(blocks),
            _marked_positions(blocks),
        )
        return
    change = ""
    if same < len(closest):
        now = blocks[same][2] if same < len(blocks) else "nothing"
        change = f"; first difference at {closest[same][0]}: was {closest[same][2]}, now {now}"
    last = max((i for i, block in enumerate(closest) if block[4]), default=None)
    if last is None:
        marked = "no marked prefix"
    else:
        marked = "marked prefix unchanged" if last < same else "marked prefix changed"
    logger.info(
        "request_prefix: %d of the %d blocks of the request %d back unchanged at the start; now "
        "%d blocks, cache markers at positions %s (that request: %s, %s)%s",
        same,
        len(closest),
        back,
        len(blocks),
        _marked_positions(blocks),
        _marked_positions(closest),
        marked,
        change,
    )


def _watch_request_bodies() -> None:
    """Run :func:`_log_request_prefix` on each Messages API body litellm posts."""
    post = AsyncHTTPHandler.post
    if getattr(post, "_zakcode_watched", False):
        return

    @functools.wraps(post)
    async def watched(self: Any, url: str, *args: Any, **kwargs: Any) -> Any:
        if str(url).partition("?")[0].endswith("/v1/messages"):
            try:
                body = kwargs.get("json") or kwargs.get("data", args[0] if args else None)
                _log_request_prefix(json.loads(body) if isinstance(body, str | bytes) else body)
            except Exception:  # noqa: BLE001 -- an observation never fails the call it watches
                logger.warning("request_prefix: this request was not compared", exc_info=True)
        return await post(self, url, *args, **kwargs)

    watched._zakcode_watched = True  # type: ignore[attr-defined]
    setattr(AsyncHTTPHandler, "post", watched)  # noqa: B010


_watch_request_bodies()


#: What litellm has named the method that sends a request again; releases differ.
_RESEND_METHODS = ("single_connection_post_request", "single_connection_request")


def _gate_resends_after_a_cut() -> None:
    """Ask the host's cut before litellm sends a request a second time (ADR-0506).

    On a dropped connection ``AsyncHTTPHandler.post`` sends the request again, below the point
    where the spend gate was asked.
    """
    found = False
    for name in _RESEND_METHODS:
        resend = getattr(AsyncHTTPHandler, name, None)
        if resend is None:
            continue
        found = True
        if not getattr(resend, "_zakcode_gated", False):
            setattr(AsyncHTTPHandler, name, _asking_the_cut(resend))
    if not found:
        logger.warning(
            "a cut run cannot stop litellm re-sending a dropped request: no known method"
        )


def _asking_the_cut(resend: Callable[..., Any]) -> Callable[..., Any]:
    """``resend``, refused once the run is cut."""

    @functools.wraps(resend)
    async def gated(self: Any, *args: Any, **kwargs: Any) -> Any:
        get_gate().refuse_if_cut()
        return await resend(self, *args, **kwargs)

    gated._zakcode_gated = True  # type: ignore[attr-defined]
    return gated


_gate_resends_after_a_cut()


class _DropLoggingWorkerCancellation(logging.Filter):
    """Silence litellm's background LoggingWorker cancellation tracebacks.

    When a turn is interrupted (Esc / Ctrl-C / the .interrupt file) or the process
    exits, litellm's async logging worker gets cancelled mid-flush and logs a
    full TimeoutError/CancelledError traceback at ERROR level into the operator's
    transcript. That is shutdown noise, not a provider failure — real errors reach
    the operator through the ProviderError taxonomy. Only records emitted from the
    worker module are dropped; every other litellm error still prints.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return "logging_worker" not in (record.pathname or "")


logging.getLogger("LiteLLM").addFilter(_DropLoggingWorkerCancellation())


def _expand_headers(headers: dict[str, str] | None) -> dict[str, str]:
    """Expand ``{hostname}`` / ``{pid}`` in header VALUES.

    This is what lets one config line identify an arbitrary number of terminals. A
    self-hosted pod attributes load per caller by API key, but a key is provisioned per
    FAMILY, so every Zak Code process would otherwise report the same identity. Expanding
    per process turns a single shared setting into a distinct id for each one — with no
    registration step, which matters because a registration step before every launch is a
    step nobody actually takes.

    Substitution is deliberately NOT ``str.format``: a header value is arbitrary text, not
    a format string, so a stray ``{`` or an unknown ``{placeholder}`` must pass through
    untouched rather than raising KeyError/ValueError and taking inference down with it.
    Only the two known tokens are replaced.
    """
    if not headers:
        return {}
    tokens = {"{hostname}": socket.gethostname(), "{pid}": str(os.getpid())}
    out: dict[str, str] = {}
    for key, value in headers.items():
        text = str(value)
        for token, replacement in tokens.items():
            if token in text:
                text = text.replace(token, replacement)
        out[str(key)] = text
    return out


# Resolve litellm's exception classes defensively. Older/newer versions may not
# expose every type; access via getattr so a missing attribute degrades to None
# (no isinstance match) instead of an import-time failure. litellm ships no type
# stubs, so these attribute reads are untyped regardless. A non-class value (or
# anything not derived from ``BaseException``) is rejected so it can never blow up
# a later ``isinstance`` check.
def _resolve_exc_type(*names: str) -> type[BaseException] | None:
    """Return the first attribute among ``names`` that is an exception class.

    Tries ``litellm`` first, then ``litellm.exceptions`` if present. Any miss or
    non-exception value is skipped so resolution never raises at import time.
    """
    namespaces: list[Any] = [litellm]
    exceptions_mod = getattr(litellm, "exceptions", None)
    if exceptions_mod is not None:
        namespaces.append(exceptions_mod)
    for ns in namespaces:
        for name in names:
            candidate = getattr(ns, name, None)
            if isinstance(candidate, type) and issubclass(candidate, BaseException):
                return candidate
    return None


_LiteLLMAuthError = _resolve_exc_type("AuthenticationError")
_LiteLLMPermissionError = _resolve_exc_type("PermissionDeniedError")
_LiteLLMContextWindowError = _resolve_exc_type("ContextWindowExceededError")
_LiteLLMRateLimitError = _resolve_exc_type("RateLimitError")

#: An HTML page inside an error message, and the parts of one that are not its words (ADR-0306):
#: the openings of the blocks whose contents are not words, each kind's closing tag, and a tag.
_HTML_PAGE = re.compile(r"<(?:!doctype\s+)?html[\s>]", re.IGNORECASE)
_HTML_HEAD = re.compile(r"<(head)\b", re.IGNORECASE)
_HTML_CODE = re.compile(r"<(script|style)\b", re.IGNORECASE)
_HTML_CLOSE = {
    kind: re.compile(rf"</{kind}\s*>", re.IGNORECASE) for kind in ("head", "script", "style")
}
_HTML_TAG = re.compile(r"<[^>]*>")


def _drop_blocks(page: str, opening: re.Pattern[str]) -> str:
    """``page`` with each block that ``opening`` starts, through the first closing tag of its
    kind, replaced by a space (ADR-0313).

    It returns what ``re.sub(r"<(kind)\\b.*?</\\1\\s*>", " ", page, flags=re.I | re.S)`` returns,
    in linear time. That pattern rescans the rest of the page from every opening with no closing
    tag after it, so a page of unclosed openings took seconds. Such an opening is skipped unread.
    """
    last: dict[str, int] = {}
    kept: list[str] = []
    pos = 0
    for found in opening.finditer(page):
        if found.start() < pos:
            continue
        kind = found.group(1).lower()
        if kind not in last:
            last[kind] = max((m.start() for m in _HTML_CLOSE[kind].finditer(page)), default=-1)
        close = _HTML_CLOSE[kind].search(page, found.end()) if last[kind] >= found.end() else None
        if close is None:
            continue
        kept += [page[pos : found.start()], " "]
        pos = close.end()
    kept.append(page[pos:])
    return "".join(kept)


def _drop_tags(text: str) -> str:
    """``text`` with each tag replaced by a space, as ``_HTML_TAG`` matches one, in linear time
    (ADR-0313). No tag closes after the last ``>``, so the pattern runs only up to it: tried from
    every ``<`` of a run with no ``>`` after it, it rescanned the run each time."""
    end = text.rfind(">") + 1
    return _HTML_TAG.sub(" ", text[:end]) + text[end:]


def _page_text(message: str) -> str:
    """``message`` with the HTML page in it reduced to the page's words (ADR-0306).

    An ingress or proxy in front of an API answers some failures with a web page, and litellm
    puts the page in its exception's message, so its markup reached the turn's error. The body's
    text is kept, or the title's when the body has none. A message with no page is returned as
    it is, so angle brackets in an ordinary message survive. The work is linear in the page's
    length, however the page is broken (ADR-0313): this runs on the event loop.
    """
    found = _HTML_PAGE.search(message)
    if found is None:
        return message
    page = _drop_blocks(message[found.start() :], _HTML_CODE)
    text = " ".join(html.unescape(_drop_tags(_drop_blocks(page, _HTML_HEAD))).split())
    if not text:
        text = " ".join(html.unescape(_drop_tags(page)).split())
    return f"{message[: found.start()].rstrip()} {text}".strip()


def _failed_import(exc: BaseException) -> ImportError | None:
    """The failed import a provider error stands for (ADR-0338): the error itself, or the one it
    was raised over, else ``None``.

    litellm raises its own APIConnectionError while handling an import its call path needed. Only
    the direct cause or context is read, so an import that failed further back in a real outage's
    chain does not make the outage a broken install, and a message that merely names a module
    (a server's own error) is not an import that failed here.
    """
    for candidate in (exc, exc.__cause__, exc.__context__):
        if isinstance(candidate, ImportError):
            return candidate
    return None


def _names_google(failed: ImportError) -> bool:
    """Whether a failed import is Google's auth/SDK stack (ADR-0340): the import itself, or the
    one it was raised over. A Vertex call without the stack raises ``No module named 'google'``,
    and litellm raises its own ``ImportError`` over it, "Google Cloud SDK not found", which names
    no module."""
    return any(_is_google_import(err) for err in (failed, failed.__cause__, failed.__context__))


#: Root modules of the Vertex stack the ``google`` extra brings: ``google`` (auth, the cloud SDK)
#: and ``vertexai`` (the SDK litellm imports for Vertex's partner models: Claude, Mistral, Llama).
_GOOGLE_ROOTS = frozenset({"google", "vertexai"})


def _is_google_import(err: BaseException | None) -> bool:
    """Whether ``err`` is an ImportError for a module rooted at ``google`` or ``vertexai``."""
    return isinstance(err, ImportError) and (err.name or "").split(".")[0] in _GOOGLE_ROOTS


#: How many links back from a provider error a failed Google import is looked for.
_GOOGLE_CHAIN_LINKS = 4


def _google_import_behind(exc: BaseException) -> ImportError | None:
    """The failed Google import a few links behind ``exc``, else ``None``.

    A Vertex partner model without the stack raises litellm's BadRequestError over its own
    VertexAIError over ``No module named 'vertexai'``: two links back, which ``_failed_import``
    does not read. Only an import rooted at ``google`` or ``vertexai`` is taken from that far, so
    an unrelated import that failed further back in a real outage's chain still does not make the
    outage a broken install (ADR-0338).
    """
    seen = {id(exc)}
    frontier = [exc]
    for _ in range(_GOOGLE_CHAIN_LINKS):
        behind: list[BaseException] = []
        for err in frontier:
            for link in (err.__cause__, err.__context__):
                if link is None or id(link) in seen:
                    continue
                seen.add(id(link))
                behind.append(link)
                if isinstance(link, ImportError) and _is_google_import(link):
                    return link
        frontier = behind
    return None


def _is_ollama_model(model: str) -> bool:
    return model.startswith("ollama/") or model.startswith("ollama_chat/")


#: A Gemini model name's generation number: ``gemini-3.5-flash`` -> 3. Anchored at the start of
#: the name (after any provider prefix), so only a numbered Gemini matches.
_GEMINI_GENERATION = re.compile(r"^gemini-(\d+)")


#: An OpenAI gpt model name's generation number: ``gpt-5.6-luna`` -> 5, ``gpt-6-luna`` -> 6.
#: Anchored at the start of the name (after any provider prefix), so only a numbered gpt
#: matches: ``gpt-oss-120b`` has no number and ``gpt-4o`` is 4.
_GPT_GENERATION = re.compile(r"^gpt-(\d+)")


def _is_openai_gpt5_fixed_temperature_model(model: str) -> bool:
    """Whether ``model`` is an OpenAI gpt-5-GENERATION-OR-LATER REASONING model that accepts
    ONLY the default ``temperature`` (1). (The name keeps the generation the rule began with.)

    OpenAI rejects any other value with a hard 400 ("temperature does not support
    0.7 with this model. Only the default (1) value is supported"). litellm cannot
    be relied on to strip it: its model map flags the gpt-5.6 tier with
    ``supports_none_reasoning_effort=True``, which its gpt-5 param-mapper reads as
    "supports flexible temperature", so it FORWARDS the configured value unchanged.
    Measured against both litellm 1.86.2 (deployed) and 1.99.0 (latest) — both
    mis-flag it, so a version bump does not fix this. We normalise at the one
    request-building chokepoint instead (see ``_build_kwargs``).

    The ``gpt-5-chat`` family are ordinary chat models that DO support a flexible
    temperature, so they are excluded. Versioned chat models such as
    ``gpt-5.6-chat`` ARE reasoning models and are NOT excluded — matching litellm's
    own gpt-5 routing predicate.

    ``gpt-6-luna`` answers the same 400 (measured live 2026-10-06: 0.7 -> 400 "Only the
    default (1) value is supported"), and litellm 1.86.2 forwards the value there too. So the
    rule is matched on the GENERATION, ``gpt-5`` and every later one, as the Gemini rule
    below is: a name prefix is tied to the family it was written for and fails the next one
    on its first call. An unmeasured later name that DOES take a temperature loses the
    configured value and runs at the model's own default, which is the cheap way to be wrong;
    the other way is a 400 on every call.
    """
    name = model.split("/")[-1]
    match = _GPT_GENERATION.match(name)
    return match is not None and int(match.group(1)) >= 5 and not name.startswith("gpt-5-chat")


def _is_gemini_sampling_deprecated_model(model: str) -> bool:
    """Whether ``model`` is a Gemini generation for which Google deprecated the sampling
    parameters ``temperature``, ``top_p`` and ``top_k``.

    Google's guidance from Gemini 3 on is to steer sampling through the system instructions
    instead. The parameters still function on Gemini 3 and are already IGNORED on the newest
    3.x models, with an error promised for a later generation — so sending one buys nothing
    today and breaks a call later. litellm warns once per request-mapping when a caller sends
    any of the three to such a model ("DeprecationWarning: ... planned for removal in a future
    release"), which is how this surfaced: a workspace served on ``gemini-3.5-flash`` drew that
    on every structured-output call, because the schema path REQUESTS ``temperature=0`` for
    determinism (``providers/structured.py``, whose docstring already calls that a request and
    not a guarantee).

    Dropping them is not a loss of control. litellm supplies Gemini 3+ with ``temperature=1.0``
    when a request carries none, which is the value Google recommends for these models and the
    one its own transform warns you not to go below.

    Matched on the GENERATION, not one model name: ``gemini-3.5-flash``, ``gemini-3-pro-preview``
    and a future ``gemini-4`` all qualify, while ``gemini-2.5-pro`` and the un-numbered
    ``gemini-pro`` keep their parameters. The provider prefix is stripped first, so
    ``gemini/…``, ``vertex_ai/…`` and a bare name read the same.
    """
    name = model.split("/")[-1]
    match = _GEMINI_GENERATION.match(name)
    return match is not None and int(match.group(1)) >= 3


_CLAUDE_GENERATION = re.compile(r"^claude-[a-z]+-(\d+)(?:[.-]|$)")


def _is_anthropic_adaptive_thinking_model(model: str) -> bool:
    """Whether model is a Claude 5+ adaptive-thinking model that rejects sampling params.

    Claude Sonnet 5.5 (and the Claude 5 adaptive-thinking family) return HTTP 400
    for any non-default temperature, top_p or top_k.  litellm does not
    strip them, so this runtime drops them at the one request-building chokepoint --
    same shape as the gpt-5 temperature rule and the Gemini 3 sampling-deprecation
    rule.  Matched on generation, the number after the family name:
    claude-sonnet-5-5, claude-opus-5-5, claude-haiku-5-5, a bare claude-sonnet-5 and
    later.  The old name order (``claude-3-5-sonnet``) puts a digit where the family
    goes, so it never matches.  A self-hosted server behind an api_base is
    exempted at the call site, not here.
    """
    name = model.split("/")[-1].lower()
    match = _CLAUDE_GENERATION.match(name)
    return match is not None and int(match.group(1)) >= 5


_CLAUDE_VERSION = re.compile(r"^claude-([a-z]+)-(\d+)(?:[.-](\d{1,2})(?!\d))?")
#: The first version of each Claude family that writes progress updates (Anthropic's page
#: ``docs/en/build-with-claude/thinking/progress-updates/reference``, read 2026-12-28).
_FIRST_WITH_UPDATES = {"fable": (5, 0), "mythos": (5, 1), "opus": (5, 5), "sonnet": (5, 5)}


def _writes_progress_updates(model: str) -> bool:
    """Whether ``model`` writes its words beside a tool call as a thinking block (ADR-0485).

    Anthropic calls such a block a progress update. Claude Opus and Sonnet write one for a note
    longer than a sentence or two and keep a shorter remark as text. Any other model, every
    Claude Haiku included, writes all such words as text. Where the request goes is the call
    site's question.
    """
    match = _CLAUDE_VERSION.match(model.split("/")[-1].lower())
    first = _FIRST_WITH_UPDATES.get(match.group(1)) if match else None
    return bool(match and first and (int(match.group(2)), int(match.group(3) or 0)) >= first)


#: What the API writes in place of the work that a cut response left unfinished. It comes as a
#: progress update and is no word of the model's.
_CUT_RESPONSE = "This part of the response was interrupted before it finished."


def _note_in(update: str) -> str:
    """What the progress update ``update`` tells the reader; "" when it tells nothing."""
    note = update.strip()
    return "" if note == _CUT_RESPONSE else note


#: The beta that lets a request set ``thinking.block_binding`` (preserved thinking): without
#: it the field is a 400, "block_binding: Extra inputs are not permitted".
_THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"
#: The beta that lets a request ask for ``thinking.display: "updates"`` (ADR-0485): without it
#: that value is a 400.
_PROGRESS_UPDATES_BETA = "thinking-display-updates-2026-08-18"
# litellm drops, without a word, an ``anthropic-beta`` value its allowlist does not name, and a
# process that cannot fetch the remote allowlist reads the copy bundled in the installed release,
# which predates this beta. The request would then carry ``thinking.block_binding`` and not the
# beta that permits it, and Anthropic would answer 400 "thinking.adaptive.block_binding: Extra
# inputs are not permitted" -- measured on a served deployment whose fetch of the list was
# answered 403, where every session failed over to its fallback model on its first call
# (ADR-0341). Name both betas in whatever list litellm loads, here and on a reload. A litellm
# release with no such module has no list to name them in, and the import is skipped.
try:
    from litellm import anthropic_beta_headers_manager
except ImportError:
    pass
else:
    if not allow_provider_betas(
        anthropic_beta_headers_manager,
        "anthropic",
        [_THINKING_BINDING_BETA, _PROGRESS_UPDATES_BETA],
    ):
        logger.warning(
            "could not name %s and %s in litellm's anthropic beta list: a process that cannot "
            "fetch the list will drop them, and Claude 5 requests will be refused (ADR-0341)",
            _THINKING_BINDING_BETA,
            _PROGRESS_UPDATES_BETA,
        )


def _is_openai_gpt56_tools_effort_none_model(model: str) -> bool:
    """Whether ``model`` is an OpenAI gpt-5.6-tier model that takes function tools on
    ``/v1/chat/completions`` ONLY with ``reasoning_effort="none"``.

    OpenAI rejects every other shape with a hard 400: "Function tools with
    reasoning_effort are not supported for gpt-5.6-terra in /v1/chat/completions. To use
    function tools, use /v1/responses or set reasoning_effort to 'none'." The default
    effort counts as "with" — a request that never mentions reasoning_effort is refused
    too. Measured live against the fleet key 2026-09-17: terra unset -> 400, terra
    ``low`` -> 400, terra ``none`` -> 200 (tool call), luna ``none`` -> 200; and
    gpt-5-mini ``none`` -> 400 ("does not support 'none'"), so this is NOT the whole
    gpt-5 family — the predicate is the 5.6 tier only, and the fallback tier is left
    alone.

    The result in production before this rule: a zakpick mix pinned to terra/luna
    400'd on its FIRST tool call of every served session and failed over to the
    gpt-5-mini fallback for the rest of it — 167 vessel sessions, 100% of them on the
    fallback (serve.log: "model failover: openai/gpt-5.6-terra -> openai/gpt-5-mini"
    on every start since the mix landed). Same shape as the temperature rule above,
    one parameter over. The ``gpt-5.6-chat`` variants are not measured and are
    excluded here; the generic re-issue path (``_wants_effort_none``) covers them if
    they turn out to share the constraint.

    ``gpt-6`` is named beside the 5.6 tier: ``gpt-6-luna`` answers the identical 400 for a
    tool call with no depth (measured live 2026-10-06, ADR-0279). Its chat route stays the
    chat route, because litellm 1.86.2's Responses bridge does not carry the name, so
    ``none`` is the one depth a tool call takes there. Other gpt-6 names are not measured;
    a ``-chat`` variant is excluded for the reason the 5.6 one is. The re-issue path is on
    ``acomplete`` only, so a name outside this predicate costs a STREAMED call its first
    tool call, not just one retry.
    """
    name = model.split("/")[-1]
    return name.startswith(("gpt-5.6", "gpt-6")) and not name.startswith(
        ("gpt-5.6-chat", "gpt-6-chat")
    )


#: Substring of the OpenAI 400 that names the remedy. Matched on the provider's own
#: words so a future model name outside the predicate above is caught on its first
#: refusal, not after a failover.
_EFFORT_NONE_REMEDY = "set reasoning_effort to 'none'"


def _model_uses_generic_endpoint(model: str) -> bool:
    """Whether a configured generic ``api_base`` should be forwarded for ``model``.

    Thin alias for :func:`zakcode.providers.endpoints.model_uses_generic_endpoint`.

    True for the OpenAI-compatible generic path — a bare model name, or an
    ``openai`` / ``openai_like`` / ``hosted_vllm`` prefix (the local llama-server case the
    base is configured for). False for any NAMED provider (``anthropic/``, ``ollama_chat/``,
    …) that litellm routes via its own base URL; forwarding the local base
    to one of those reroutes the call to the local server — the 2026-06-17 bug where
    ``groq/openai/gpt-oss-20b`` got the llama-server base, failed, and failed over to
    ``openai/gpt-4o-mini``.
    """
    return model_uses_generic_endpoint(model)


# ── context-window discovery (ADR-0065) ─────────────────────────────────────────────
#: Where an OpenAI-compatible ``GET /models`` entry may declare its context window, first
#: present wins: vLLM (``max_model_len``), gateways (``context_window`` / ``context_length``
#: / ``max_context_length``), llama.cpp (``meta.n_ctx_train`` / ``meta.n_ctx``), the zds
#: inference server (``zds.ctx_per_engine``). Measured 2026-08-28 on a self-hosted pod: the
#: model was an alias neither the static table nor litellm knew, capabilities fell to the
#: 8,192 default against a 131,072 server, and every window-keyed limit (the seam clamp, the
#: compaction threshold) was wrong by 16× — while the server declared the real figure here.
#: ADR-0066 then made the listing a CHECK against the model's declared window, never a
#: source: the number in force always comes from the config entry or the registry.
_MODELS_WINDOW_PATHS: tuple[tuple[str, ...], ...] = (
    ("max_model_len",),
    ("context_window",),
    ("context_length",),
    ("max_context_length",),
    ("meta", "n_ctx_train"),
    ("meta", "n_ctx"),
    ("zds", "ctx_per_engine"),
)
#: One probe, off the request path; a slow server costs at most this once per provider.
_WINDOW_PROBE_TIMEOUT = 3.0
#: Seconds the REPL door gives a base to answer ``GET /models`` before a due sentinel is held
#: rather than fired (ADR-0250). A live server answers this in milliseconds however busy its
#: model is; a powered-off one never does, and the door should not wait long to learn that.
_REACHABILITY_PROBE_TIMEOUT = 5.0


def _litellm_supports_reasoning(model: str) -> bool:
    """Whether litellm's model map flags ``model`` reasoning-capable — the predicate every
    per-backend ``reasoning_effort`` mapping in litellm sits behind (ADR-0182). False for a
    model the map does not know (a self-hosted alias) and on any lookup error: an unknown
    model gets no depth rather than a guess."""
    try:
        return bool(litellm.supports_reasoning(model=model))
    except Exception:  # noqa: BLE001 — a diagnostic lookup must never break a request
        return False


def _litellm_route(model: str, call_kwargs: Mapping[str, Any], api_base: str | None) -> str | None:
    """The mode litellm's own bridge check gives this call (``"responses"``, ``"chat"``, ...).

    The probe ``hipaa_mode`` hands to :func:`zakcode.providers.hipaa.check_route`. It asks
    litellm instead of re-deriving its rules, because the answer moves with the installed
    version and the base: a ``gpt-5.4`` call carrying function tools and no reasoning depth
    stays on chat under litellm 1.86.2 and is moved onto ``/v1/responses`` under 1.98 at
    OpenAI's own base, and a ``gpt-5.6`` call carrying ``reasoning_effort="none"`` is the
    reverse. The arguments are filtered to those the installed signature accepts. ``None``
    means litellm could not be asked (no such function, an unknown provider); the caller
    treats that as a refusal, never a pass.
    """
    try:
        from litellm.main import responses_api_bridge_check

        bare, provider, _key, _base = litellm.get_llm_provider(model=model, api_base=api_base)
        accepted = inspect.signature(responses_api_bridge_check).parameters
        offered: dict[str, Any] = {
            "web_search_options": call_kwargs.get("web_search_options"),
            "tools": call_kwargs.get("tools"),
            "reasoning_effort": call_kwargs.get("reasoning_effort"),
            "api_base": api_base,
        }
        info, _routed = responses_api_bridge_check(
            model=bare,
            custom_llm_provider=provider,
            **{k: v for k, v in offered.items() if k in accepted},
        )
        return str(info.get("mode"))
    except Exception:  # noqa: BLE001 - failing to ask is "cannot prove", and that refuses
        return None


def _fetch_models(api_base: str, api_key: str | None, timeout: float) -> Any:
    """``GET {api_base}/models`` as parsed JSON. Raises on any failure — callers fail open."""
    request = urllib.request.Request(
        api_base.rstrip("/") + "/models", headers={"Accept": "application/json"}
    )
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 — the configured base
        return json.loads(response.read().decode("utf-8", errors="replace"))


def discover_context_window(models_json: Any, model: str) -> int | None:
    """The context window a ``/models`` listing declares for ``model`` — ``None`` if it
    names no such model or no window field carries a positive integer (ADR-0065)."""
    entries = models_json.get("data") if isinstance(models_json, dict) else models_json
    if not isinstance(entries, list):
        return None
    wanted = {model.strip().lower(), _strip_provider_prefix(model.strip()).lower()}
    for entry in entries:
        if not isinstance(entry, dict) or str(entry.get("id", "")).lower() not in wanted:
            continue
        for path in _MODELS_WINDOW_PATHS:
            value: Any = entry
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                if path == ("zds", "ctx_per_engine"):
                    return value // _zds_slots_per_engine(entry["zds"])
                return value
    return None


def _zds_slots_per_engine(zds: dict[str, Any]) -> int:
    """How many request slots share one zds engine's context — ``ctx_per_engine`` is the
    engine TOTAL (llama.cpp ``-c`` across ``-np``), so a fan-out divides the per-request
    window (a router advertising 131,072 over 3 slots serves ~43,690 per lane)."""
    slots, replicas = zds.get("slots_total"), zds.get("replicas")
    if isinstance(slots, int) and isinstance(replicas, int) and replicas > 0 and slots > replicas:
        return max(1, slots // replicas)
    return 1


def probe_served_window(
    model: str,
    api_base: str | None,
    api_key: str | None,
    *,
    local_only: bool = False,
    local_api_bases: list[str] | tuple[str, ...] = (),
    listing_cache: dict[str, Any] | None = None,
) -> int | None:
    """The window the server at ``api_base`` declares for ``model`` — ``None`` when there
    is no generic endpoint to ask, the listing is unreachable, or it has no figure.

    Only for a generic-endpoint model with an ``api_base``: the case where the server is
    the one party most likely to know. Under ``local_only`` the probe obeys the same
    destination rule the request path enforces — an unlisted base is never contacted.
    ``listing_cache`` (keyed by base) lets a startup sweep ask each server once. Never raises.
    """
    try:
        if not api_base or not _model_uses_generic_endpoint(model):
            return None
        if local_only:
            ok, _reason = classify_destination(model, api_base, list(local_api_bases))
            if not ok:
                return None
        if listing_cache is not None and api_base in listing_cache:
            listing = listing_cache[api_base]
        else:
            listing = _fetch_models(api_base, api_key, _WINDOW_PROBE_TIMEOUT)
            if listing_cache is not None:
                listing_cache[api_base] = listing
        return discover_context_window(listing, model)
    except Exception:  # noqa: BLE001 — a check must never take the process down
        logging.getLogger(__name__).debug(
            "context-window listing at %s unavailable", api_base, exc_info=True
        )
        if listing_cache is not None:
            listing_cache.setdefault(api_base or "", None)
        return None


def resolve_context_window(
    model: str,
    declared: int | None = None,
    *,
    api_base: str | None = None,
    api_key: str | None = None,
    local_only: bool = False,
    local_api_bases: list[str] | tuple[str, ...] = (),
    verify: bool = False,
    listing_cache: dict[str, Any] | None = None,
) -> WindowResolution:
    """Resolve ``model``'s context window (ADR-0066): the model's config entry, else the
    capability registry / litellm metadata, else UNKNOWN — never a default.

    The server's ``/models`` listing is consulted only to CHECK: always when ``verify`` is
    set (the startup sweep reports a mismatch loudly), and when the window is unknown so
    the refusal can name the figure the server declares. The declared/registry number
    stays in force either way — a router's per-engine figure can overstate the
    per-request window, so the operator's number wins over the server's.
    """
    if is_sentinel(model):
        return WindowResolution(None, "sentinel")
    window: int | None
    if declared:
        window, source = int(declared), "config"
    else:
        known = get_capabilities(model).context_window
        window, source = (known, "registry") if known else (None, "unknown")
    served = None
    if verify or window is None:
        served = probe_served_window(
            model,
            api_base,
            api_key,
            local_only=local_only,
            local_api_bases=local_api_bases,
            listing_cache=listing_cache,
        )
    return WindowResolution(window, source, served)


def unknown_window_message(model: str, resolution: WindowResolution, api_base: str | None) -> str:
    """The refusal for a model with no known window: what was checked, and the one line to
    paste — with the server's figure filled in when it declared one."""
    if resolution.served is not None:
        offer = (
            f"The server at {api_base} declares {resolution.served:,} for it — add "
            f'"context_window": {resolution.served} to its ZAKCODE_ZAKPICK_MODELS entry '
            f"(or set ZAKCODE_CONTEXT_WINDOW={resolution.served} for a single default model)."
        )
    else:
        where = (
            f"the server at {api_base} did not declare one in its /v1/models listing"
            if api_base
            else "no server was configured to ask"
        )
        offer = (
            f'{where}; find it on the model card and add "context_window": <tokens> to its '
            "ZAKCODE_ZAKPICK_MODELS entry (or set ZAKCODE_CONTEXT_WINDOW for a single "
            "default model)."
        )
    return (
        f"model {model!r} has no known context window: it is not in the capability registry, "
        f"litellm has no metadata for it, and its config entry declares none. {offer} "
        "Zak Code does not guess — a guessed window once sized every limit for a 131k model "
        "at 8k and silently cut every skill body to 6 KB."
    )


#: The system-prompt stable/dynamic split marker (parity #2 prompt caching). It MUST equal
#: ``zakcode.agent.prompt.DYNAMIC_BOUNDARY`` — kept as a local literal (rather than importing
#: the agent layer into the vendor adapter) and asserted equal by ``test_prompt_cache`` so a
#: drift fails CI rather than silently disabling the cache breakpoint.
_CACHE_BOUNDARY = "--- DYNAMIC_BOUNDARY ---"


def _supports_cache_control(model: str, *, opted_in: bool = False) -> bool:
    """Whether to emit Anthropic ``cache_control`` content blocks for ``model`` (parity #2).

    Gated to Anthropic only: litellm maps ``cache_control`` onto Anthropic's prompt-cache
    beta (adding the beta header itself), whereas OpenAI caches automatically and would
    reject the annotation. Requires the static registry's ``supports_caching`` flag too, so
    a future Anthropic model marked non-caching is respected. Never raises.

    ``opted_in`` is the operator's explicit per-route switch (``prompt_caching``, ADR-0298),
    the one way a route that is not Anthropic by name, a Claude behind an OpenAI-compatible
    gateway as ``openai/Claude4.5``, gets a breakpoint. The name decides nothing there.
    """
    if opted_in:
        return True
    prefix = model.split("/", 1)[0].lower() if "/" in model else ""
    if not (prefix == "anthropic" or model.lower().startswith("claude")):
        return False
    try:
        return get_capabilities(model).supports_caching
    except Exception:  # noqa: BLE001 — a capability probe must never fail a request build
        return False


#: Provider prefixes whose litellm chat config deletes ``cache_control`` from the messages
#: before the request leaves (ADR-0298). MEASURED on litellm 1.86.2, 2026-10-14: ``openai/`` and
#: ``hosted_vllm/`` removed it, ``anthropic/`` kept it. The removal is
#: ``OpenAIGPTConfig.remove_cache_control_flag_from_messages_and_tools`` and it works IN PLACE,
#: on the list and the dicts it is handed. A prefix is listed only once measured: a route that is
#: not here is not assumed to strip, and not assumed to keep.
_CACHE_CONTROL_STRIPPED_PREFIXES = frozenset({"openai", "hosted_vllm"})


def _strips_cache_control(model: str) -> bool:
    """Whether litellm removes a ``cache_control`` marker from the messages sent to ``model``."""
    prefix = model.split("/", 1)[0].lower() if "/" in model else ""
    return prefix in _CACHE_CONTROL_STRIPPED_PREFIXES


def _carries_cache_breakpoint(call_kwargs: dict[str, Any]) -> bool:
    """Whether the request in ``call_kwargs`` carries a ``cache_control`` breakpoint (ADR-0294).

    Read off the messages that were SENT, not off what the model is capable of, so the answer
    stays true to what the backend was asked whatever put the breakpoint there. A reply to a
    request without one has no cached prompt to find in its usage. Messages carried in
    ``extra_body`` (ADR-0298) are the ones on the wire: the client merges that key over
    ``messages``, and the call's own ``messages`` is then a copy litellm has already stripped
    by the time this is read after the call.
    """
    carried = (call_kwargs.get("extra_body") or {}).get("messages")
    for message in carried or call_kwargs.get("messages") or ():
        if not isinstance(message, dict):
            continue
        if "cache_control" in message:
            return True
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(block, dict) and "cache_control" in block for block in content
        ):
            return True
    return False


#: The roles whose message can take the conversation's cache breakpoint by role alone (ADR-0385).
_CONVERSATION_BREAKPOINT_ROLES = frozenset({"assistant", "tool"})


def _history_end(messages: list[Message], wire_messages: list[dict[str, Any]]) -> int | None:
    """Where ``wire_messages`` holds the user message that ends the stored conversation, or
    ``None`` when no message says so (:attr:`~zakcode.messages.Message.ends_history`, ADR-0487).

    Read from the end and only as far as the last answer or tool result. What follows the mark is
    the per-call tail, which is user messages, and a user message is one message on the wire, so
    the two lists are walked in step."""
    wire_index = len(wire_messages)
    for message in reversed(messages):
        wire_index -= 1
        if message.role != "user":
            return None
        if message.ends_history:
            return wire_index
    return None


def _conversation_breakpoint(
    wire_messages: list[dict[str, Any]], history_end: int | None = None
) -> int | None:
    """Which message takes the conversation's cache breakpoint, or ``None`` (ADR-0385).

    The user message at ``history_end``, when the caller said that the stored conversation ends
    there (ADR-0487): it comes again with every later request, so it is cached on the call that
    brings it. Otherwise the last assistant or tool message that has text. Every user message
    after either stays outside the cached prefix, because the loop's per-call tail (ADR-0193) is
    user messages appended after the persisted history and gone from the next request: a
    breakpoint behind the tail would write a prefix no later request can read. This layer cannot
    tell a tail by itself, so a user message nobody marked is never cached. ``None`` on a side
    call, which sends one unmarked user message, so it pays for no write that nothing reads. A
    message with no text (an empty tool result, an assistant message that only calls tools) is
    passed over: the marker needs a block to sit on.
    """
    if history_end is not None and wire_messages[history_end]["content"].strip():
        return history_end
    for index in range(len(wire_messages) - 1, 0, -1):
        message = wire_messages[index]
        if message.get("role") not in _CONVERSATION_BREAKPOINT_ROLES:
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return index
    return None


#: What a request answers a tool call with when the history holds no result for it.
_NO_RESULT_RECORDED = (
    "No result was recorded for this tool call, so whether it ran is unknown. "
    "Check its effects before repeating it."
)


def _pair_tool_calls(messages: list[Message]) -> list[Message]:
    """``messages`` as a request carries them: each assistant message's tool calls are followed
    right away by one result each, and no result stands without its call.

    A strict API refuses a history that breaks this pairing, and refuses it again on every later
    request. A turn that is cancelled, a stream that is closed or a process that is killed while a
    batch runs can leave calls with no result, and a session saved before the 2026-11-26 amendment
    to ADR-0187 can hold the results after a user message, where compaction can part them from
    their call. For a request only: the results of a batch are taken from wherever they sit before
    the model's next response and put in the order of the calls (the first of two results for one
    call is kept), a call with none gets a result saying so, and a result that answers no call of
    the assistant message before it is left out. The stored history is not changed.
    """
    paired: list[Message] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        index += 1
        if message.role == "tool":
            continue  # every result a call is waiting for is taken below
        paired.append(message)
        calls = message.tool_uses if message.role == "assistant" else []
        if not calls:
            continue
        # A list per id, taken in order: a stream that sends no id leaves it empty, so two calls
        # of one batch can share it.
        results: dict[str, list[ToolResultBlock]] = {}
        between: list[Message] = []
        while index < len(messages) and messages[index].role != "assistant":
            later = messages[index]
            index += 1
            if later.role != "tool":
                between.append(later)
                continue
            for block in later.blocks:
                if isinstance(block, ToolResultBlock):
                    results.setdefault(block.tool_use_id, []).append(block)
        paired.append(
            Message.tool_results(
                [
                    results[call.id].pop(0)
                    if results.get(call.id)
                    else ToolResultBlock(
                        tool_use_id=call.id, output=_NO_RESULT_RECORDED, is_error=True
                    )
                    for call in calls
                ]
            )
        )
        paired.extend(between)
    return paired


def _max_stop_sequences(model: str) -> int | None:
    """The backend's max number of ``stop`` sequences, when known.

    The OpenAI (and Azure OpenAI) Chat Completions API rejects a request with more than 4
    stop strings. The text tool-calling layer can emit up to ~6 sentinels, so it must cap
    to this for those backends (see ``Capabilities.max_stop_sequences``). ``None`` = unknown
    / unbounded (e.g. Ollama accepts many). Returns 4 for the ``openai``/``azure`` prefixes
    and for bare OpenAI model names (``gpt*``/``o1``/``o3``/``o4``/``chatgpt*``).
    """
    prefix = model.split("/", 1)[0].lower() if "/" in model else ""
    if prefix in ("openai", "azure"):
        return 4
    if not prefix and model.lower().startswith(("gpt", "o1", "o3", "o4", "chatgpt")):
        return 4
    return None


#: Cap for Ollama's per-request context window (``num_ctx``). Ollama's default ctx is
#: small and silently truncates the prompt *tail* (the latest user step + tool-protocol
#: rules), which looks like the model "ignoring" the task. We lift num_ctx to the model's
#: real window but clamp here so a huge advertised window (e.g. llama3.1's 128k) cannot
#: OOM a local box. ``capabilities().context_window`` is clamped to the same value so the
#: compactor's threshold matches Ollama's real context (no truncate-before-compact).
_OLLAMA_NUM_CTX_CAP = 16_384

#: Default per-completion output-token cap sent on every call (ADR-0018). Bounds the
#: blast radius of a degeneration loop — Gemini 2.5's own cap is ~65k tokens, all billed —
#: while staying far above any legitimate single completion (tool-call batches are small;
#: a long final answer flows through the agent loop's length-continuation path, itself
#: bounded). Fixed on purpose: not a knob. Per-call callers (side-calls with tighter
#: budgets) still override it, and so does the compaction summarizer with a larger one: a
#: reasoning model's thinking is billed against this cap, and at 8,192 it cut summaries off
#: before they ended (ADR-0275). The loop's reasoning-overflow retry asks for twice it, for
#: that one call, where the window has room (ADR-0307). Whoever sets it, the cap a call is
#: sent is held to the room the window leaves the prompt (ADR-0308).
_MAX_COMPLETION_TOKENS = 8_192

#: The share of the window an output cap leaves unclaimed when it is clamped to the room the
#: prompt leaves (ADR-0308): the compaction check's own margin on a token estimate
#: (``zakcode.agent.compact.ESTIMATE_MARGIN_FRACTION``, ADR-0240), held equal by a test since
#: this package cannot import the agent's.
_CLAMP_MARGIN_FRACTION = 0.05

#: The least output the clamp leaves a call (ADR-0308). Below it an answer is a few words, so
#: a prompt that leaves less room is sent this and, where the route refuses it, overflows into
#: the loop's compaction as before.
_MIN_CLAMPED_OUTPUT_TOKENS = 1_024


#: Minimum seconds between request STARTS on one provider instance (traffic
#: smoothing). Google's dynamic-shared-quota guidance pairs exponential backoff with
#: SMOOTHING: second-level burst spikes trigger 429s even when average traffic is
#: fine, and an agent loop bursts exactly that way when tool calls return instantly
#: (vertex_ai/gemini-2.5-flash field incident, 2026-08-26). One second is invisible
#: on real calls (every model call takes longer than this) — it only shaves the
#: burst edge. Fixed, not a knob (no-knobs ruling).
_MIN_REQUEST_INTERVAL_S = 1.0

#: How many times one call may be re-issued after a refusal the provider learned from
#: (ADR-0303): three, the number of distinct refusals measured on one route (stop, temperature,
#: tool use). A refusal of tool use spends none of them, since the text-protocol wrapper answers
#: it with a new call, which leaves one for a field ADR-0181 learns. A refusal that teaches
#: nothing new is reported as it is, so this bounds only a route that keeps finding new things
#: to refuse. Fixed, not a knob.
_MAX_REQUEST_REPAIRS = 3

#: The first chunk of a streaming call waits out the prefill, and a prefill is as long as
#: its prompt (ADR-0248). That chunk's bound is the prompt's estimated size times the
#: slowest prefill this provider has seen, with this much headroom: on a one-slot engine a
#: cold prefill queued ahead of ours doubles the wait, so 2 is the topology, not a tuning.
#: It is also the step the bound grows by when a first gap expires before a rate has been
#: measured (the expiry itself is the measurement). Fixed, not a knob (no-knobs ruling).
_FIRST_CHUNK_MARGIN = 2.0
#: A prefill runs in batches, so a wait shorter than one batch's worth of tokens says
#: nothing about the per-token rate: a fully cached call's first chunk is scheduling plus
#: one decode step, and charging that to its handful of uncached tokens would teach a
#: rate a hundred times slower than the backend's. Every observation is charged at least
#: this many tokens (llama.cpp's default micro-batch; servers batch at this scale or above).
_PREFILL_BATCH_TOKENS = 512

#: A LiteLLM gateway's own account of a fallback (ADR-0305), in the response headers litellm keeps
#: under ``_hidden_params['additional_headers']``, on a buffered response and on a stream before
#: its first chunk: the fallbacks it attempted (``0`` on a normal answer), the model group that
#: answered, and the deployment behind it. Absent on any other backend.
_FALLBACK_ATTEMPTS_HEADER = "llm_provider-x-litellm-attempted-fallbacks"
_FALLBACK_GROUP_HEADER = "llm_provider-x-litellm-model-group"
_FALLBACK_NAME_HEADER = "llm_provider-x-litellm-model-name"


class LiteLLMProvider(Provider):
    """A :class:`Provider` backed by litellm.

    Construct either from a :class:`Settings` instance or from explicit keyword
    arguments. Explicit kwargs win over values read from ``settings``.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: str | None = None,
        temperature: float | None = None,
        api_base: str | None = None,
        api_key: str | None = None,
        num_retries: int | None = None,
        ollama_base_url: str | None = None,
        request_timeout: float | None = None,
        stream_stall_timeout: float | None = None,
        local_only: bool | None = None,
        local_api_bases: list[str] | None = None,
        extra_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        context_window: int | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        #: A bounded sample of the most recent stream's raw deltas (the first and last few,
        #: compacted) with its chunk count and finish reason. The loop reads it when a
        #: completion delivered nothing, so the trace can say what the backend actually sent
        #: — measured 2026-08-28 on a self-hosted pod: 622 tokens generated, no text, no
        #: reasoning, no tool call, and nothing recorded to tell which channel they took.
        self.last_stream_sample: dict[str, Any] | None = None
        #: Served-model names already announced by :meth:`acomplete` (ADR-0214). The echo is
        #: recorded on EVERY buffered result; this set keeps the operator-facing log to one
        #: line per distinct answerer instead of one line per call.
        self._served_seen: set[str] = set()
        #: (asked, answered) pairs already warned of by :meth:`_warn_on_fallback` (ADR-0305), so
        #: a gateway that keeps falling back costs one line per pair, not one per call.
        self._fallbacks_seen: set[tuple[str, str]] = set()
        #: The cap the request :meth:`_build_kwargs` last built was clamped to (ADR-0308), or
        #: None when it went out as asked. Read right after each build, with no await between,
        #: onto that call's result (ADR-0310).
        self._clamped_output_cap: int | None = None
        resolved_model = model
        resolved_temperature = temperature
        resolved_api_base = api_base
        resolved_api_key = api_key
        resolved_ollama_base = ollama_base_url
        resolved_request_timeout = request_timeout
        resolved_stream_stall = stream_stall_timeout
        resolved_local_only = local_only
        resolved_local_api_bases = local_api_bases
        resolved_extra_body = extra_body
        resolved_extra_headers = extra_headers
        resolved_window = context_window
        resolved_reasoning_effort = reasoning_effort

        if settings is not None:
            if resolved_model is None:
                resolved_model = settings.default_model
            if resolved_window is None:
                # Settings.context_window describes the settings' own default_model; a
                # routed model gets its window from its own entry (Agent._build_provider
                # copies settings with default_model AND context_window replaced together).
                resolved_window = getattr(settings, "context_window", None)
            if resolved_temperature is None:
                resolved_temperature = settings.temperature
            # Generic endpoint override (any OpenAI-compatible server). Explicit
            # kwargs win; otherwise take the configured values.
            if resolved_api_base is None:
                resolved_api_base = settings.api_base
            if resolved_api_key is None:
                resolved_api_key = settings.api_key
            if resolved_ollama_base is None:
                resolved_ollama_base = settings.ollama_base_url
            if resolved_request_timeout is None:
                # getattr: an older/faked Settings without the field keeps the default.
                resolved_request_timeout = getattr(settings, "request_timeout", None)
            if resolved_stream_stall is None:
                resolved_stream_stall = getattr(settings, "stream_stall_timeout", None)
            if resolved_local_only is None:
                resolved_local_only = settings.local_only
            if resolved_local_api_bases is None:
                resolved_local_api_bases = list(getattr(settings, "local_api_bases", []) or [])
            if resolved_extra_body is None:
                resolved_extra_body = settings.extra_body
            if resolved_extra_headers is None:
                resolved_extra_headers = getattr(settings, "extra_headers", None)
            if resolved_reasoning_effort is None:
                resolved_reasoning_effort = getattr(settings, "reasoning_effort", None)

        if resolved_model is None:
            raise ValueError("a model must be provided via settings or the model kwarg")

        self.model: str = resolved_model
        # None = send no temperature at all — each backend's own default applies (ADR-0018).
        # There is deliberately no harness-side fallback value here anymore: the old 0.7
        # (and the Settings default of 0.0 before it) second-guessed every model's tuning,
        # and Gemini 2.5+ documents repetition loops below temperature 1.0.
        self.temperature: float | None = resolved_temperature
        #: Whether this provider has already said it is dropping the deprecated Gemini sampling
        #: parameters. Said ONCE per provider, so an operator who configured a temperature that
        #: this model ignores learns why, without a line per call.
        self._said_gemini_sampling_dropped: bool = False
        self.api_base: str | None = resolved_api_base
        self.api_key: str | None = resolved_api_key
        self.num_retries: int = num_retries if num_retries is not None else 0
        self.ollama_base_url: str | None = resolved_ollama_base
        #: Refuse any call that would reach a metered API (see _build_kwargs). Defaults to
        #: False, so a provider built without settings behaves exactly as before.
        self.local_only: bool = bool(resolved_local_only)
        #: api_base values the operator declared local. Empty = trust any base (the
        #: historical default); non-empty makes an unlisted base count as METERED.
        self.local_api_bases: list[str] = list(resolved_local_api_bases or [])
        #: HIPAA mode (Settings.hipaa_mode): refuse any model outside the allowlist (see
        #: _build_kwargs). Read from settings only, so a provider built without settings
        #: behaves exactly as before and no per-call argument can widen the list.
        self.hipaa_mode: bool = bool(getattr(settings, "hipaa_mode", False))
        self.hipaa_allowed_models: list[str] = list(
            getattr(settings, "hipaa_allowed_models", []) or []
        )
        #: This provider's seat in the Anthropic credit pool (ADR-0323), or None. Off unless
        #: Settings.anthropic_pool is set, and only for a model the pool's registry names reached
        #: directly (a gateway holds its own credentials). With a seat, every request carries the
        #: key and workspace of the account the session is on, and a refusal that says the account
        #: is spent moves the session to the next one instead of ending the turn.
        self._ring: AnthropicPoolRing | None = ring_for(
            settings,
            model=self.model,
            via_gateway=self.api_base is not None and _model_uses_generic_endpoint(self.model),
        )
        #: The account the request ``_build_kwargs`` last built was addressed to. Read right after
        #: each build, with no await between, like ``_clamped_output_cap``.
        self._built_member: str | None = None
        #: Settings.send_prompt_cache_key: whether the session-affinity key may ride a
        #: request (see _build_kwargs). Read from settings only, like hipaa_mode, so a
        #: provider built without settings behaves exactly as before.
        self.send_prompt_cache_key: bool = bool(getattr(settings, "send_prompt_cache_key", True))
        #: Settings.prompt_caching (ADR-0298): the operator's word that THIS route takes a
        #: ``cache_control`` breakpoint. Off unless set, and never inferred from the model's
        #: name. Read from settings only, like hipaa_mode, so a provider built without
        #: settings behaves exactly as before. A routed model's own settings copy carries
        #: its own value (Agent._build_provider), so it describes this route and no other.
        self.prompt_caching: bool = bool(getattr(settings, "prompt_caching", False))
        #: Settings.cache_conversation (ADR-0385): whether the conversation takes a cache
        #: breakpoint of its own on a route that is Anthropic by name. Read from settings only,
        #: and on when there are none, like send_prompt_cache_key.
        self.cache_conversation: bool = bool(getattr(settings, "cache_conversation", True))
        #: Extra JSON merged into every request body (see _build_kwargs). Copied so a
        #: later mutation of the Settings dict cannot retroactively change live requests.
        self.extra_body: dict[str, Any] = dict(resolved_extra_body or {})
        #: Request fields this provider has refused BY NAME this session (ADR-0181): body
        #: keys of ours a 4xx named, or the sentinel ``reasoning_effort`` for the rendered
        #: thinking switch (and the rendered depth, which rides the same kwarg).
        #: ``_build_kwargs`` leaves them out of every later request, so a server that
        #: rejects a knob costs ONE re-issued call, not the turn — and never the same 400
        #: twice. Diagnostic: the operator's config is left intact. The name ``stop`` joins it
        #: when a backend said it takes no stop at all (ADR-0296).
        self.rejected_request_fields: list[str] = []
        #: The length, in characters, a backend limited a stop sequence to (ADR-0296), learned
        #: from its own 4xx. ``None`` until one did. ``_build_kwargs`` sends only the sequences
        #: STRICTLY shorter than it. A later refusal can only lower it.
        self.max_stop_chars: int | None = None
        #: Function tools on this model's chat route need ``reasoning_effort="none"``
        #: (the gpt-5.6 tier, see ``_is_openai_gpt56_tools_effort_none_model``). Pre-set
        #: from the model name so the first tool call is already the accepted shape, and
        #: latched at call time when a provider answers with the remedy text — one
        #: re-issued call, never the same 400 twice, never a failover to another model.
        self.tools_require_effort_none: bool = _is_openai_gpt56_tools_effort_none_model(self.model)
        #: Set ONLY when a provider's own 4xx named ``reasoning_effort='none'`` as the
        #: remedy. That is a measured refusal from the server for THIS tier, so it
        #: outranks a configured depth; the predicate-known tier does not, because the
        #: depth is measured to work there (ADR-0200). Never reset: a server that refused
        #: once is not asked again this session.
        self._effort_none_demanded_by_server: bool = False
        #: Reasoning DEPTH (ADR-0182): litellm's ``reasoning_effort`` level, sent only where
        #: litellm flags the model reasoning-capable (providers/thinking.py); kept as
        #: configured even where it will not be sent — diagnostic, like ``extra_body``.
        self.reasoning_effort: str | None = resolved_reasoning_effort
        if self.reasoning_effort is not None and not reasoning_effort_reaches(
            self.model, self.api_base, supports_reasoning=_litellm_supports_reasoning
        ):
            logger.info(
                "reasoning_effort=%r is configured, but %s is not a model litellm flags as "
                "reasoning-capable (or is reached through a generic api_base, where the "
                "server's own body form via extra_body applies): the level is not sent",
                self.reasoning_effort,
                ModelRef(self.model),
            )
        #: Extra HTTP headers, with {hostname}/{pid} already expanded ONCE here rather
        #: than per call — the values are constant for the process, and expanding at
        #: call time would put a formatting operation on the hot path for no gain.
        self.extra_headers: dict[str, str] = _expand_headers(resolved_extra_headers)
        #: The model's context window and where it came from (ADR-0066): the model's config
        #: entry, else the capability registry / litellm metadata — never a stand-in. Fixed
        #: at construction: a model nobody knows the window of refuses to exist as a
        #: provider, with the value the server declares (when it declares one) in the
        #: message so the operator pastes it once. Routing sentinels name no model and
        #: carry no window (``capabilities()`` then reports ``None``).
        self.window: WindowResolution = resolve_context_window(
            self.model,
            resolved_window,
            api_base=self.api_base,
            api_key=self.api_key,
            local_only=self.local_only,
            local_api_bases=self.local_api_bases,
        )
        if self.window.window is None and not is_sentinel(self.model):
            raise UnknownContextWindow(
                unknown_window_message(self.model, self.window, self.api_base)
            )
        #: Traffic smoothing (2026-08-26): monotonic time of the most recent request
        #: START on this instance — see _pace(). Never a knob.
        self._last_request_started = 0.0
        #: Serializes _pace()'s read-compute-sleep-stamp so concurrent callers on this
        #: SHARED instance queue instead of all observing the same stamp. Sub-agents
        #: reuse the parent provider and asyncio.gather runs their calls concurrently,
        #: so this is the common path, not an edge case. Bound to the running loop on
        #: first acquire (3.10+), never at construction.
        self._pace_lock = asyncio.Lock()
        # Per-call wall-clock ceiling: a hung/stuck model call can never block the loop forever.
        # litellm raises Timeout past this, which _map_error turns into a recoverable provider error
        # (the loop's own retry handles it; litellm's num_retries stays 0). Explicit kwarg wins,
        # then Settings.request_timeout (ZAKCODE_REQUEST_TIMEOUT), then the 600s safety net.
        self.request_timeout: float = (
            resolved_request_timeout if resolved_request_timeout is not None else 600.0
        )
        # Streaming's own bound (ADR-0120) — see _bounded_chunks for why request_timeout
        # cannot serve, and Settings.stream_stall_timeout for the prefill measurement.
        self.stream_stall_timeout: float = (
            resolved_stream_stall if resolved_stream_stall is not None else 600.0
        )
        #: The slowest prefill this instance has seen, in seconds per ESTIMATED uncached
        #: prompt token (ADR-0248): 0.0 until a first chunk, or a first gap's expiry, has
        #: taught it. It only ever grows — the first-chunk bound must cover the worst this
        #: backend has shown — and it belongs to the instance because it describes the
        #: backend, which every session and sub-agent on this provider shares.
        self._prefill_seconds_per_token = 0.0

        # litellm reads OLLAMA_API_BASE from the environment for ollama_chat/*.
        if _is_ollama_model(self.model) and self.ollama_base_url:
            os.environ["OLLAMA_API_BASE"] = self.ollama_base_url

    # ------------------------------------------------------------------
    # Translation: zakcode Message -> OpenAI-shaped dicts
    # ------------------------------------------------------------------
    @property
    def _asks_for_updates(self) -> bool:
        """Whether this provider's requests ask for progress updates (ADR-0485), so that a
        thinking block with text is words to the reader and no reasoning. Only on Anthropic's
        own route: a gateway or a self-hosted server may send the reasoning of the same model
        without having been asked for updates, and it must not be shown as an answer."""
        route, _, name = self.model.lower().rpartition("/")
        own = route == "anthropic" or (not route and self.api_base is None)
        return own and _writes_progress_updates(name)

    @staticmethod
    def _translate_messages(messages: list[Message], system: str | None) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = []
        if system:
            wire.append({"role": "system", "content": system})

        for msg in messages:
            if msg.role == "system":
                text = msg.text
                if text:
                    wire.append({"role": "system", "content": text})
                continue

            if msg.role == "tool":
                # Each tool result becomes its own role:"tool" message.
                for block in msg.blocks:
                    if isinstance(block, ToolResultBlock):
                        wire.append(
                            {
                                "role": "tool",
                                "tool_call_id": block.tool_use_id,
                                "content": block.output,
                            }
                        )
                continue

            if msg.role == "user":
                text = "".join(b.text for b in msg.blocks if isinstance(b, TextBlock))
                wire.append({"role": "user", "content": text})
                continue

            # assistant
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            thinking_blocks: list[dict[str, Any]] = []
            for block in msg.blocks:
                if isinstance(block, TextBlock):
                    # A progress update is stored twice, as its signed block and as the text its
                    # reader was shown (ADR-0485), and both go back: the API may drop the block
                    # without an error, and then the text alone tells the model what it said.
                    text_parts.append(block.text)
                elif isinstance(block, ThinkingBlock):
                    # Anthropic adaptive-thinking models take their thinking blocks
                    # back, unmodified, so the next turn keeps the model's reasoning.
                    # litellm reads thinking_blocks off the assistant dict and converts
                    # them to Anthropic's wire format.  Only a SIGNED block is replayed:
                    # Anthropic signs every block it returns, and an unsigned one is
                    # another backend's reasoning text (a pod's reasoning_content),
                    # which was never sent back before and stays that way.  Whether a
                    # replayed block is still valid is the API's call (``drop_block``,
                    # see _build_kwargs).
                    if block.signature:
                        thinking_blocks.append(
                            {
                                "type": "thinking",
                                "thinking": block.text,
                                "signature": block.signature,
                            }
                        )
                elif isinstance(block, ToolUseBlock):
                    tool_calls.append(
                        {
                            "id": block.id,
                            "type": "function",
                            "function": {
                                "name": block.name,
                                "arguments": json.dumps(block.input),
                            },
                        }
                    )
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            content = "".join(text_parts)
            # OpenAI requires content to be present (may be None when only tools).
            assistant_msg["content"] = content if content else None
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            if thinking_blocks:
                assistant_msg["thinking_blocks"] = thinking_blocks
            wire.append(assistant_msg)

        return wire

    # ------------------------------------------------------------------
    # Normalization: litellm response -> LLMResult
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_tool_calls(raw_tool_calls: Any) -> list[ToolCall]:
        calls: list[ToolCall] = []
        if not raw_tool_calls:
            return calls
        for tc in raw_tool_calls:
            tc_id = _get(tc, "id") or ""
            fn = _get(tc, "function")
            name = _get(fn, "name") or ""
            raw_args = _get(fn, "arguments")
            arguments: dict[str, Any]
            if isinstance(raw_args, dict):
                arguments = raw_args
            elif isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                except (json.JSONDecodeError, ValueError):
                    arguments = {"_raw": raw_args}
                else:
                    arguments = parsed if isinstance(parsed, dict) else {"_raw": raw_args}
            elif raw_args is None:
                arguments = {}
            else:
                arguments = {"_raw": str(raw_args)}
            calls.append(ToolCall(id=str(tc_id), name=str(name), arguments=arguments))
        return calls

    @staticmethod
    def _coerce_int(value: Any) -> int:
        """Coerce a usage count to a non-negative int; junk -> 0, never raises."""
        if isinstance(value, bool):  # bool is an int subclass — treat as absent
            return 0
        if isinstance(value, int):
            return max(value, 0)
        if isinstance(value, float):
            return max(int(value), 0)
        if isinstance(value, str):
            try:
                return max(int(float(value)), 0)
            except (TypeError, ValueError):
                return 0
        return 0

    @staticmethod
    def _coerce_cost(value: Any) -> float:
        """Coerce a cost to a finite, non-negative float; junk -> 0.0, never raises.

        NaN and infinity are junk (ADR-0445). Kept, they turn every sum they join non-finite, and a
        saved session writes them as ``null``, which it cannot load again. A 0.0 here sends the
        call to the price-map fallback, and to ``cost_unpriced`` when the model has no price.
        """
        if isinstance(value, bool):
            return 0.0
        cost = 0.0
        if isinstance(value, int | float | str):
            with contextlib.suppress(ValueError, OverflowError):
                cost = float(value)
        return max(cost, 0.0) if math.isfinite(cost) else 0.0

    @classmethod
    def _extract_usage(
        cls, response: Any, *, carried_breakpoint: bool = False, reported_total: int = 0
    ) -> Usage:
        """Read one response's (or stream chunk's) usage.

        ``carried_breakpoint`` says the request carried a ``cache_control`` breakpoint
        (:func:`_carries_cache_breakpoint`); it is what lets a cached prompt that the backend
        reports only in ``total_tokens`` be read out of it (ADR-0294). ``reported_total`` is
        the total the backend itself sent, for an object that no longer carries it: every
        chunk of a stream, which litellm rebuilds (:meth:`_stream_reported_total`, ADR-0298).
        """
        usage_obj = _get(response, "usage")
        prompt = cls._coerce_int(_get(usage_obj, "prompt_tokens"))
        completion = cls._coerce_int(_get(usage_obj, "completion_tokens"))
        total = max(cls._coerce_int(_get(usage_obj, "total_tokens")), reported_total)
        # If the backend omitted a total but gave the parts, derive it.
        if total == 0 and (prompt or completion):
            total = prompt + completion

        # Prompt-cache accounting (parity #2). litellm normalizes Anthropic's
        # ``cache_read_input_tokens`` / ``cache_creation_input_tokens`` onto the usage
        # object; OpenAI's automatic caching reports a read count nested under
        # ``prompt_tokens_details.cached_tokens``. Probe both shapes; absent fields read 0.
        cache_read = cls._coerce_int(_get(usage_obj, "cache_read_input_tokens"))
        if cache_read == 0:
            details = _get(usage_obj, "prompt_tokens_details")
            cache_read = cls._coerce_int(_get(details, "cached_tokens"))
        cache_creation = cls._coerce_int(_get(usage_obj, "cache_creation_input_tokens"))

        # A cached prompt the backend reports only in its total (ADR-0294). A LiteLLM proxy in
        # front of Bedrock answers a request that carried a breakpoint with ``prompt_tokens`` of
        # the UNCACHED part alone (3 on a later turn of a 49,445-token conversation, where the
        # same prompt without a breakpoint reads 49,445) and no cache field; the cached part
        # shows only in ``total_tokens``. Read as it came, the prompt anchor sees 3 tokens and
        # the cost is priced on 3. So the excess of the total over prompt plus completion is
        # counted into the prompt, and recorded apart as cached with its read/write split
        # unknown. Scoped to the one case that can be told apart: the request carried a
        # breakpoint and the reply names no cache token. Without a breakpoint the excess may be
        # something else (some providers' totals include thinking tokens that
        # ``completion_tokens`` leaves out), and a backend that names its cache tokens splits
        # them itself.
        unsplit = 0
        if carried_breakpoint and not (cache_read or cache_creation):
            unsplit = max(0, total - prompt - completion)
            prompt += unsplit

        # Reasoning accounting. A reasoning model bills its thinking at the OUTPUT rate and folds
        # it into ``completion_tokens``, so without this the visible answer and the reasoning behind
        # it are indistinguishable in the record. OpenAI reports it under
        # ``completion_tokens_details`` on the chat route and ``output_tokens_details`` on the
        # Responses route; litellm's bridge does not normalize the second onto the first, so probe
        # both shapes the way the cache read above does. Absent fields read 0.
        details = _get(usage_obj, "completion_tokens_details")
        reasoning = cls._coerce_int(_get(details, "reasoning_tokens"))
        if reasoning == 0:
            details = _get(usage_obj, "output_tokens_details")
            reasoning = cls._coerce_int(_get(details, "reasoning_tokens"))

        cost = 0.0
        unpriced = False
        hidden = _get(response, "_hidden_params")
        if isinstance(hidden, dict):
            cost = cls._coerce_cost(hidden.get("response_cost"))
        model = str(_get(response, "model") or "")

        # A cache write the backend bills and does not name (ADR-0343). On a write-billed tier the
        # provider charges every prompt token that is not a cache read at the cache-WRITE rate, yet
        # the usage carries no creation count, so litellm's own ``response_cost`` and the price-map
        # fallback below both priced those tokens at the plain input rate and ``cost_usd`` ran about
        # a tenth under the invoice. Count the unread prompt as written, for the declared models
        # only, and only where the reply names no creation count of its own.
        derived_write = 0
        if not (cache_creation or unsplit) and cls._bills_uncached_as_write(model):
            derived_write = max(0, prompt - cache_read)
            cache_creation = derived_write

        # A cost litellm worked out for a whole response without the price step its prompt reached
        # is a floor as well (ADR-0496).
        stepped = cost > 0.0 and cls._step_litellm_drops(model, prompt) is not None

        if (cost == 0.0 and (prompt or completion)) or unsplit or derived_write or stepped:
            # Streaming chunks carry NO response_cost: litellm nulls it on the chunk and computes
            # the cost later in an async callback the consumer never sees, so /cost and the
            # budget ceiling would under-report to $0 on the streaming path. Recompute from
            # litellm's own price map by model + tokens. This is now the ONLY cost fallback:
            # the hand-maintained Groq rate table it used to sit behind was removed with that
            # provider, and it had become a mispricing hazard — it matched by STEM,
            # so it priced `openai/gpt-oss-*` at Groq rates.
            #
            # A cached prompt read out of the total (ADR-0294) is priced here too, at the
            # cache-WRITE rate: the split is unknown, the write rate is the dearer of the two,
            # so the figure is never below the truth. A cost litellm gave for the response was
            # priced on the short prompt the usage named, so it is a floor: the dearer of the
            # two stands, and a higher cost from the backend itself is kept.
            priced = cls._litellm_token_cost(
                model, prompt, completion, cache_read, cache_creation + unsplit
            )
            # None = the model has no price anywhere. Keep cost as it is (never guess a rate) and,
            # when there was none, carry the fact that this 0.0 is an absence of knowledge, not
            # an absence of spend.
            if priced is None:
                unpriced = cost == 0.0
            else:
                cost = max(cost, priced)

        return Usage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            cost_usd=cost,
            cache_read_tokens=cache_read,
            cache_creation_tokens=cache_creation,
            cache_unsplit_tokens=unsplit,
            reasoning_tokens=reasoning,
            cost_unpriced=unpriced,
        )

    #: Models whose provider bills every prompt token that is not a cache read as a cache write
    #: while naming no creation count (ADR-0343). Measured per model from the provider's own
    #: billing lines, never inferred from the price map: Anthropic names its creation counts and
    #: bills the rest at the plain input rate, and a write rate in the map says nothing about
    #: whether the provider bills the unread prompt as written. Widen only on a model's own
    #: line-item read.
    _UNCACHED_BILLED_AS_WRITE: frozenset[str] = frozenset({"gpt-6-luna"})

    @classmethod
    def _bills_uncached_as_write(cls, model: str) -> bool:
        """True when ``model`` (any provider prefix, optional ``-YYYY-MM-DD`` snapshot) is declared.

        A longer id that merely starts with a declared one is a different model and is not matched.
        """
        stem = model.rsplit("/", 1)[-1].lower()
        return any(
            stem == declared
            or (
                stem.startswith(declared + "-")
                and re.fullmatch(r"\d{4}-\d{2}-\d{2}", stem[len(declared) + 1 :]) is not None
            )
            for declared in cls._UNCACHED_BILLED_AS_WRITE
        )

    @classmethod
    def _stream_reported_total(cls, stream: Any) -> int:
        """The ``total_tokens`` the backend itself put on a stream's usage chunk (ADR-0298).

        litellm's stream wrapper does not hand on the usage a backend sent. The usage chunk it
        yields is built as prompt plus completion (``calculate_total_usage``, litellm 1.86.2),
        so a total that carries a cached prompt the backend leaves out of ``prompt_tokens`` is
        gone from the chunk the caller receives: measured on a canned stream, a gateway total
        of 49,568 came back as 123, which is why ADR-0294's rule could never fire on a streamed
        turn. The wrapper keeps the raw chunks it read in ``chunks``, and the usage one still
        holds the backend's own total. 0 when there is none, or when the wrapper keeps nothing
        by that name (a litellm that changed it): the caller then reads the total it was
        handed, exactly as before. Never raises.
        """
        try:
            for stored in reversed(stream.chunks):
                total = cls._coerce_int(_get(_get(stored, "usage"), "total_tokens"))
                if total:
                    return total
        except Exception:  # noqa: BLE001 — a stream's accounting must never fail a turn
            return 0
        return 0

    #: A price step in litellm's map. The plain names only: a rate that ends in ``_batches`` or
    #: ``_priority`` is another service's.
    _PRICE_STEP = re.compile(r"input_cost_per_token_above_(\d+)(k?)_tokens")

    @classmethod
    def _step_litellm_drops(cls, model: str, prompt_tokens: int) -> dict[str, float] | None:
        """The rates of the price step a prompt reaches, where litellm's calculation loses it.

        Past a step the whole call is billed at the step's rates, and the price map names them
        (``input_cost_per_token_above_100k_tokens``). ``cost_per_token`` reads the map through
        ``get_model_info``, which hands on a fixed list of them and drops the rest: under litellm
        1.86.2 a ``claude-haiku-5-5`` prompt above 100,000 tokens was priced at a fifth of its
        rate (ADR-0496). ``None`` where the prompt reaches no step, and where litellm kept all of
        the one it reaches and prices the call itself. Never raises.
        """
        with contextlib.suppress(Exception):
            import litellm

            info = litellm.get_model_info(model)
            entry = litellm.model_cost[info["key"]]
            steps = {
                int(found[1]) * (1000 if found[2] else 1): f"_above_{found[1]}{found[2]}_tokens"
                for name in entry
                if (found := cls._PRICE_STEP.fullmatch(name)) and entry[name] is not None
            }
            reached = steps[max(step for step in steps if prompt_tokens > step)]
            names = (
                "input_cost_per_token",
                "output_cost_per_token",
                "cache_read_input_token_cost",
                "cache_creation_input_token_cost",
            )
            if any(info.get(name + reached) != entry.get(name + reached) for name in names):
                return {name: entry.get(name + reached) or entry.get(name) or 0.0 for name in names}
        return None

    @classmethod
    def _litellm_token_cost(
        cls,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cache_read_tokens: int = 0,
        cache_creation_tokens: int = 0,
    ) -> float | None:
        """Cost from litellm's own price map by token counts — the streaming-path fallback when a
        chunk carried no response_cost.

        Returns ``None`` when the cost CANNOT BE DETERMINED — no model string, or the model is
        absent from litellm's price map so ``cost_per_token`` raises — and a real float,
        possibly a genuine ``0.0`` for a free model, when it can. Returning ``0.0`` for both made
        "this call was free" and "I cannot price this call" the same value, and the budget meter
        reads the second as the first, so ``max_cost_usd`` could never trip on a lane whose model
        is unpriced (measured on ``openai/gpt-oss-20b``). The price is deliberately NOT guessed on
        that path: a fabricated rate is a mispricing hazard, not a conservative default — the
        stem-matching Groq table was removed for exactly that reason — and it would then be read
        downstream as measured spend. The caller records the uncertainty instead. Still
        best-effort: never raises, never breaks a turn.

        The discriminator is whether the lookup RAISES, not whether the model appears in
        ``litellm.model_cost``: litellm strips the provider prefix, so ``openai/gpt-5.6-luna`` is
        absent from that mapping and still prices correctly.

        The cached counts are priced at the model's cached rates, exactly as litellm prices a whole
        (non-streamed) response. Measured 2026-09-18 on a streamed gpt-5.6-luna call: 9,231 of
        9,234 prompt tokens were cache reads and this path recorded $0.00185 against $0.00019 at the
        provider's rates — every prompt token at the uncached rate, 9.7x. ``max_cost_usd`` and the
        served usage a vessel's budget meter reads count this figure.

        A count is priced at a cached rate only when the price map HAS that rate. litellm prices it
        at $0 otherwise (measured: 1,687 of its 3,096 priced chat models list no cache-read rate),
        and an unpriced token must cost the input rate, never nothing: the ceiling this feeds is
        better early than blind.

        A prompt past a price step that litellm's calculation loses is priced here, at the step's
        rates (:meth:`_step_litellm_drops`).
        """
        if not model:
            return None
        try:
            import litellm

            prompt_tokens = max(0, prompt_tokens)
            rates: dict[str, Any] = {}
            # No rates to read leaves every prompt token at the input rate.
            with contextlib.suppress(Exception):
                rates = dict(litellm.get_model_info(model))
            read = written = 0
            if rates.get("cache_read_input_token_cost") is not None:
                read = min(max(0, cache_read_tokens), prompt_tokens)
            if rates.get("cache_creation_input_token_cost") is not None:
                written = min(max(0, cache_creation_tokens), prompt_tokens - read)
            if (step := cls._step_litellm_drops(model, prompt_tokens)) is not None:
                return (
                    (prompt_tokens - read - written) * step["input_cost_per_token"]
                    + read * step["cache_read_input_token_cost"]
                    + written * step["cache_creation_input_token_cost"]
                    + max(0, completion_tokens) * step["output_cost_per_token"]
                )
            prompt_cost, completion_cost = litellm.cost_per_token(
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=max(0, completion_tokens),
                cache_read_input_tokens=read,
                cache_creation_input_tokens=written,
            )
            return float(prompt_cost) + float(completion_cost)
        except Exception:  # noqa: BLE001 — cost estimation is best-effort, never breaks a turn
            return None

    @classmethod
    def _normalize(
        cls, response: Any, *, carried_breakpoint: bool = False, updates: bool = False
    ) -> LLMResult:
        choices = _get(response, "choices")
        message = None
        finish_reason: str | None = None
        first = None
        if isinstance(choices, list | tuple) and choices:
            first = choices[0]
        if first is not None:
            message = _get(first, "message")
            fr = _get(first, "finish_reason")
            finish_reason = str(fr) if fr is not None else None

        text = ""
        thinking = ""
        raw_thinking_blocks: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []
        if message is not None:
            content = _get(message, "content")
            if isinstance(content, str):
                text = content
            # litellm normalizes provider-side reasoning (Anthropic extended thinking,
            # Groq-hosted reasoning models) onto ``message.reasoning_content``. Capture
            # it separately so it never pollutes the assistant text. (audit P0-1d)
            reasoning = _get(message, "reasoning_content")
            if isinstance(reasoning, str):
                thinking = reasoning
            # Preserve raw thinking blocks with signatures for round-trip replay.
            # Anthropic adaptive-thinking models return blocks carrying an opaque
            # ``signature`` that must go back unmodified on the next turn.
            tb = _get(message, "thinking_blocks")
            if isinstance(tb, list):
                for block in tb:
                    if isinstance(block, dict):
                        raw_thinking_blocks.append(block)
                    elif hasattr(block, "__getitem__"):
                        raw_thinking_blocks.append(dict(block))
            if updates:  # every thinking block with text is words to the reader (ADR-0485)
                thinking = ""
                raw_thinking_blocks = [
                    {**block, "note": _note_in(block.get("thinking") or "")}
                    for block in raw_thinking_blocks
                ]
            tool_calls = cls._parse_tool_calls(_get(message, "tool_calls"))

        served = _get(response, "model")

        raw: dict[str, Any] | None = None
        dump = getattr(response, "model_dump", None)
        if callable(dump):
            try:
                dumped = dump()
            except Exception:
                dumped = None
            if isinstance(dumped, dict):
                raw = dumped

        return LLMResult(
            text=text,
            thinking=thinking,
            thinking_blocks=raw_thinking_blocks,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            # What answered, as the backend named it (ADR-0214) -- read off the RESPONSE and
            # never echoed back from ``self.model``, since the whole point of the field is
            # the case where those two differ. Typed defensively: an absent, empty or
            # non-string echo reads ``None``, because a provenance field that guesses is
            # worse than one that admits it does not know.
            served_model=served if isinstance(served, str) and served else None,
            usage=cls._extract_usage(response, carried_breakpoint=carried_breakpoint),
            raw=raw,
        )

    # ------------------------------------------------------------------
    # Error mapping
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_retry_after(exc: Exception) -> float | None:
        """Pull a server-suggested retry delay (seconds) off an exception.

        Checks the common ``retry_after`` attribute first, then a numeric
        ``Retry-After`` header — on ``litellm_response_headers`` BEFORE the
        attached ``response`` (openai/httpx shape). Anything non-numeric is
        ignored so this never raises.

        The order is load-bearing (ADR-0100). litellm re-raises a provider's 429
        as its own ``RateLimitError`` carrying a SYNTHETIC ``response`` whose
        headers are EMPTY; the upstream headers ride on
        ``litellm_response_headers`` instead. Measured 2026-08-29 against a fake
        OpenAI-compatible server answering ``429 Retry-After: 2``: ``response.headers
        == {}`` and ``litellm_response_headers == {'retry-after': '2', ...}``, for
        both the buffered and the streaming call. Reading only ``response`` meant
        every 429 from the fleet's own pod — which asks for a 2 s retry — fell to
        the capped exponential backoff and polled every 30-60 s, which is how the
        coordinating session lost a 900 s race for a slot to seven workers (the pod's
        journal showed exactly that cadence).
        """
        candidate = getattr(exc, "retry_after", None)
        if isinstance(candidate, bool):  # bool is an int subclass — reject it
            candidate = None
        if isinstance(candidate, int | float):
            return float(candidate)

        response = getattr(exc, "response", None)
        for headers in (
            getattr(exc, "litellm_response_headers", None),
            getattr(exc, "headers", None),
            getattr(response, "headers", None),
        ):
            if headers is None:
                continue
            try:
                raw = headers.get("retry-after")
            except Exception:
                raw = None
            if raw is None:
                continue
            try:
                return float(raw)
            except (TypeError, ValueError):
                return None
        return None

    @classmethod
    def _is_a(cls, exc: Exception, resolved: type[BaseException] | None, *names: str) -> bool:
        """True if ``exc`` matches a resolved class or any fallback class name.

        Class-name matching (over the exception and its MRO) keeps the mapping
        working even when litellm did not expose the type for ``isinstance``.
        """
        if resolved is not None and isinstance(exc, resolved):
            return True
        wanted = set(names)
        return any(base.__name__ in wanted for base in type(exc).__mro__)

    @staticmethod
    def _is_server_error(exc: Exception) -> bool:
        """True when the vendor exception carries an HTTP 5xx ``status_code``.

        litellm's ``APIStatusError`` family exposes the upstream status; a 5xx is the
        server's fault and transient by definition, whatever class name it arrived under.
        """
        code = getattr(exc, "status_code", None)
        return isinstance(code, int) and not isinstance(code, bool) and 500 <= code < 600

    @classmethod
    def _is_request_rejection(cls, exc: Exception) -> bool:
        """True for a 4xx that rejects the request's SHAPE (litellm's BadRequestError /
        UnprocessableEntityError, or a 400/422 status) — the only class a field refusal
        can arrive as. A 5xx or a 429 that happens to quote a field name is not one."""
        if cls._is_a(exc, None, "BadRequestError", "UnprocessableEntityError"):
            return True
        code = getattr(exc, "status_code", None)
        return isinstance(code, int) and not isinstance(code, bool) and code in (400, 422)

    def _wants_effort_none(self, exc: Exception, call_kwargs: dict[str, Any]) -> bool:
        """Latch ``tools_require_effort_none`` from the provider's own remedy text.

        True when ``exc`` is a request rejection whose message says to set
        reasoning_effort to 'none', the call carried tools, and the call did not already
        send 'none' — the caller then re-issues once with the accepted shape. This is the
        model-name-independent half of the gpt-5.6 rule: a tier the predicate does not
        know yet still costs one re-issued call, not a failover to the fallback model.
        """
        if not self._is_request_rejection(exc):
            return False
        if not call_kwargs.get("tools") or call_kwargs.get("reasoning_effort") == "none":
            return False
        message = redact_secrets(str(exc))[0]
        if _EFFORT_NONE_REMEDY not in message:
            return False
        self.tools_require_effort_none = True
        self._effort_none_demanded_by_server = True
        logger.warning(
            "%s takes function tools only with reasoning_effort='none' on this route (%s) "
            "— sending 'none' with tools for the rest of this session and re-issuing "
            "the call",
            ModelRef(self.model),
            quoted_provider_message(message),
        )
        return True

    def _refuse_rejected_field(self, exc: Exception, call_kwargs: dict[str, Any]) -> bool:
        """Record a request field the provider refused BY NAME (ADR-0181).

        True when ``exc`` is a request rejection that names a field WE added — a key of
        the ``extra_body`` this call sent, or the wire spelling of the rendered thinking
        switch — in which case the field joins ``rejected_request_fields`` (so no later
        request of this session carries it) and the caller re-issues the call.
        False for every other failure, which maps through the taxonomy as before. The
        "one we sent" gate is what keeps this honest: a provider refusing ``tools`` or
        ``messages`` is a defect to surface, never a field to strip.
        """
        if not self._is_request_rejection(exc):
            return False
        body = call_kwargs.get("extra_body") or {}
        wire = rendered_thinking_wire_names(call_kwargs)
        message = redact_secrets(str(exc))[0]
        name = rejected_request_field(message, [*body, *wire])
        if name is None:
            return False
        field = "reasoning_effort" if name in wire else name
        if field not in self.rejected_request_fields:
            self.rejected_request_fields.append(field)
        logger.warning(
            "%s refused the request field %r (%s) — dropping it for the rest of this "
            "session and re-issuing the call without it",
            ModelRef(self.model),
            field,
            quoted_provider_message(message),
        )
        return True

    def _refuse_stop(self, exc: Exception, call_kwargs: dict[str, Any]) -> bool:
        """Learn that the backend will not take the ``stop`` this call sent (ADR-0296).

        True when ``exc`` is a request rejection of a call that CARRIED a ``stop`` and says, in
        one of the two measured wordings, either that the model takes no stop at all (``stop``
        joins ``rejected_request_fields``) or that a stop sequence may not reach some length
        that one it carried reaches (``max_stop_chars``, which only ever goes down).
        ``_build_kwargs`` then leaves the refused part out of every later request, and the
        caller re-issues the call. False for every other failure, which maps through the
        taxonomy as before. The "we sent one" gate is what keeps this honest, as in ADR-0181: a
        sentence about a stop that answers a request with none is a defect to surface, never
        something to repair, and so is a limit that nothing the request carried reaches, which
        a re-issue would only send again (ADR-0303).
        """
        if not call_kwargs.get("stop") or not self._is_request_rejection(exc):
            return False
        message = redact_secrets(str(exc))[0]
        limit = stop_length_limit(message)
        if limit is not None:
            stop = call_kwargs["stop"]
            if all(len(s) < limit for s in ([stop] if isinstance(stop, str) else stop)):
                return False
            known = self.max_stop_chars
            self.max_stop_chars = limit if known is None else min(known, limit)
            refused = f"stop sequences of {limit} characters or more"
        elif stop_field_unsupported(message):
            if "stop" not in self.rejected_request_fields:
                self.rejected_request_fields.append("stop")
            refused = "the stop field"
        else:
            return False
        logger.warning(
            "%s refused %s (%s) — leaving it out for the rest of this session and re-issuing "
            "the call without it",
            ModelRef(self.model),
            refused,
            quoted_provider_message(message),
        )
        return True

    def _refuse_temperature(self, exc: Exception, call_kwargs: dict[str, Any]) -> bool:
        """Learn that the backend will not take the ``temperature`` this call sent (ADR-0303).

        True when ``exc`` is a request rejection of a call that CARRIED a ``temperature``, a
        0.0 included, and says in the measured wording that the model takes none:
        ``temperature`` joins ``rejected_request_fields``, ``_build_kwargs`` leaves it out of
        every later request, and the caller re-issues the call. The backend's own default then
        applies, as it does when no temperature is configured. Same gate as ``_refuse_stop``: a
        sentence about a temperature that answers a request with none is a defect to surface.
        """
        if call_kwargs.get("temperature") is None or not self._is_request_rejection(exc):
            return False
        message = redact_secrets(str(exc))[0]
        if not temperature_field_unsupported(message):
            return False
        if "temperature" not in self.rejected_request_fields:
            self.rejected_request_fields.append("temperature")
        logger.warning(
            "%s refused the temperature field (%s) — leaving it out for the rest of this "
            "session and re-issuing the call without it",
            ModelRef(self.model),
            quoted_provider_message(message),
        )
        return True

    def _refuses_tool_use(self, exc: Exception, call_kwargs: dict[str, Any]) -> bool:
        """Whether ``exc`` refuses the function tools this call sent (ADR-0303).

        A request rejection of a call that CARRIED ``tools``, in the measured wording. Not a
        field to strip, since the call needs its tools: the caller raises
        :class:`ToolUseRefused`, which the text-protocol wrapper answers by carrying the tools
        in the prompt instead. Nothing is learned here; the wrapper keeps what it learned.
        """
        if not call_kwargs.get("tools") or not self._is_request_rejection(exc):
            return False
        return tool_use_unsupported(redact_secrets(str(exc))[0])

    @classmethod
    def _map_error(cls, exc: Exception) -> ProviderError:
        # Prefer isinstance against resolved classes; fall back to class-name
        # matching (across the MRO) so the mapping still works if imports were
        # unavailable. Auth is checked before the generic catch-all; rate-limit
        # carries through any server-suggested retry delay. An unknown exception
        # always degrades to RequestFailed — a raw vendor exception never leaks.
        #
        # A WRAPPER is classified by what it wraps. litellm's ``MidStreamFallbackError``
        # (a stream that died after its first chunk) carries the real failure as
        # ``original_exception`` and subclasses ServiceUnavailableError, so the wrapper alone
        # would map every mid-stream death to a generic transient — a wrapped 429 lost its
        # Retry-After, a wrapped auth failure became a retry. Measured 2026-08-28 (a
        # vertex_ai runner, 97 iterations): ``MidStreamFallbackError: RateLimitError:
        # RESOURCE_EXHAUSTED`` ended the turn. Unwrap to the innermost cause first.
        for _ in range(4):
            inner = getattr(exc, "original_exception", None)
            if not isinstance(inner, Exception) or inner is exc:
                break
            exc = inner
        retry_after = cls._extract_retry_after(exc)
        # Scrub credential-shaped text (e.g. a gateway api_base with embedded creds, or a
        # backend echoing a token) from the vendor message BEFORE it propagates to any
        # display / log / HTTP error body / traceback. (audit3 #8 / GUARDRAILS §6)
        # An ingress's web page in the message keeps its words and loses its markup (ADR-0306).
        # The words are redacted again once decoded: an assignment written with entities
        # (``&quot;api_key&quot;: ...``) is only an assignment after the unescape (ADR-0312).
        message = redact_secrets(_page_text(redact_secrets(str(exc))[0]))[0]

        failed_import = _failed_import(exc)
        if failed_import is None or not _names_google(failed_import):
            failed_import = _google_import_behind(exc) or failed_import
        if failed_import is not None and _names_google(failed_import):
            # Vertex AI reached without the google auth/SDK stack installed. The dependency
            # is OPTIONAL by design (the `google` extra pulls ~30 google-cloud packages
            # non-Vertex users never need), so the failure must name the remedy — a raw
            # "No module named 'google'" from deep inside litellm names nothing. Checked
            # before the taxonomy matches: litellm lets the ImportError propagate, or raises
            # its own connection error over it (ADR-0338). The remedy is the update's: zakcode
            # is not on PyPI, so an install command naming `zakcode[google]` alone finds
            # nothing, and the update reinstalls from wherever this install came (ADR-0340).
            return RequestFailed(
                "Vertex AI needs Google's auth/SDK libraries, which come with zakcode's optional "
                "google extra, and this install lacks them. Add the extra with: zakcode update "
                "--extra google (or install zakcode with the [google] extra the way it was "
                "installed), then retry."
            )
        if failed_import is not None:
            # ADR-0338: an import failed in this process, so the call never reached the
            # provider. litellm raises its own APIConnectionError over the failed import, and
            # mapped by that class it was "provider unavailable", retried for fifteen minutes.
            what = " ".join(redact_secrets(str(failed_import))[0].split())
            return RequestFailed(
                f"the model call stopped before it reached the provider: an import failed in "
                f"this process ({what}). The Python environment zakcode runs in lacks that "
                "package, or has a version this litellm cannot use: install or upgrade it there, "
                "then retry."
            )
        if quota_exhaustion_marker(message) is not None:
            # A PERMANENT quota/credit refusal — checked BEFORE every type branch
            # below, and deliberately in ONE place rather than inside the 429 arm.
            #
            # WHY BEFORE THE TYPE DISPATCH. litellm maps HTTP 429 on the status code
            # alone (measured: eight 429 branches, none reads the body's ``code``),
            # so a permanent "no credits" refusal and a transient throttle arrive as
            # the SAME RateLimitError. The type cannot carry the distinction, so no
            # ordering of type checks can recover it — only the provider's text can.
            #
            # WHY ONE CHECK RATHER THAN ONE PER BRANCH. The defect is a wrong VALUE
            # reaching the loop (a retryable object for a non-retryable condition),
            # and TWO returns below emit a bare RateLimited: the 429 arm and the
            # transient-5xx arm. A fix scoped to the measured route would leave the
            # other live and silent. Checking once, where ``message`` is first known,
            # covers every return below by construction.
            #
            # WHY ``message`` AND NOT ``str(exc)``. ``message`` is the post-redaction
            # text that actually propagates to the operator. Classifying on the same
            # string the reader will see keeps the verdict and its evidence
            # identical — matching raw text could assert "permanent" about a message
            # that no longer contains the proof.
            return QuotaExhausted(message)
        if cls._is_a(exc, _LiteLLMAuthError, "AuthenticationError") or cls._is_a(
            exc, _LiteLLMPermissionError, "PermissionDeniedError"
        ):
            return AuthError(message)
        if cls._is_a(exc, _LiteLLMContextWindowError, "ContextWindowExceededError"):
            return ContextWindowExceeded(message)
        if cls._is_a(exc, _LiteLLMRateLimitError, "RateLimitError"):
            return RateLimited(message, retry_after=retry_after)
        if context_overflow_marker(message) is not None:
            # An overflow litellm did not name (ADR-0293). Its sniff list is short and keyed
            # on the provider it believes it is calling, so llama.cpp's phrasing ("request
            # (N tokens) exceeds the available context size (M tokens)", probed 2026-08-28:
            # recognized False, eight such 400s on a self-hosted pod, each a failed turn
            # instead of a compact) and a gateway's Bedrock wording both arrive as a generic
            # BadRequestError, and the loop's compact-and-retry recovery never fires.
            #
            # WHERE IT SITS. After the rate-limit type, so a throttle stays a throttle
            # whatever its text says; before the transient-5xx arm below, because a gateway
            # can report a provider's 400 as a 500, and waiting out an overflow never helps.
            # It reads ``message``, the redacted text the operator will see, as the quota
            # check above does, so the verdict and its evidence are the same string.
            return ContextWindowExceeded(message)
        if "tool_use_failed" in str(exc):
            # Groq rejects a malformed model-emitted tool call with HTTP 400 and
            # ``code: "tool_use_failed"``. Matched on the payload text because it
            # reaches us in two shapes: litellm's BadRequestError carrying the body,
            # or a raw ValueError ("invalid literal for int(): 'tool_use_failed'")
            # from litellm's own error mapping choking on the string code. Either
            # way the remedy is a retry, not a dead turn — and the operator should
            # see the real cause, not a parser crash.
            return ModelOutputRejected(
                "the model produced a malformed tool call and the provider "
                "rejected it (tool_use_failed)"
            )
        if cls._is_a(exc, None, "Timeout", "APITimeoutError"):
            # The client timeout expired. Retried like a rate limit, but reported
            # truthfully — see TimedOut's docstring for why the distinction matters.
            if getattr(exc, "status_code", None) == 504:
                # Unless the SERVER side cut the call (ADR-0306): litellm raises its Timeout
                # for an ingress's 504 and keeps the status (measured on 1.86.2; a client
                # timeout carries 408), so the notice names the server side, not the client
                # ceiling, which had not expired. A 504 under another class stays an outage.
                # litellm raises the same for the gateway's own JSON 504, so only the
                # ingress's web page names the ingress (ADR-0316).
                bound = "gateway ingress 504" if _HTML_PAGE.search(str(exc)) else "gateway 504"
                return TimedOut(message, retry_after=retry_after, bound=bound)
            return TimedOut(message, retry_after=retry_after)
        if cls._is_a(
            exc,
            None,
            "APIConnectionError",
            "ServiceUnavailableError",
            "InternalServerError",
            "BadGatewayError",
        ) or cls._is_server_error(exc):
            # Transient infrastructure errors (dropped connection, 503/500/502 — and any other
            # 5xx status litellm surfaces under a class of its own): the remedy is a bounded
            # backoff-retry, not a dead turn. Surfaced as ProviderUnavailable, a RateLimited
            # subclass, so the loop's existing retry path handles it (no retry_after ->
            # default backoff) and its notice says the provider was unavailable, not that it
            # rate-limited us.
            #
            # ``BadGatewayError`` is listed by NAME because it does not subclass
            # ServiceUnavailableError (litellm 1.86: BadGatewayError -> APIStatusError), so the
            # MRO match never saw it. Measured 2026-08-28 on a served workspace: the
            # inference pod's engine restarted, litellm raised ``BadGatewayError: 502
            # upstream_unavailable``, and the turn ended as ``provider_error`` — the one stop a
            # Stop hook cannot veto — while the pod was healthy again within the minute. The
            # status-code rule is the catch-all for the same shape under a future name.
            return ProviderUnavailable(message, retry_after=retry_after)
        return RequestFailed(message)

    def _pool_failover(self, exc: Exception, used: str | None, moves: int) -> bool:
        """Tell the credit pool what a failed call was; True when the call should go out again.

        True only when the pool moved the session to another account (a credit refusal, or a
        refused key): the rebuilt request names that account. Every other failure is the pool's
        to count, a 429 toward its cooldown for example, and the taxonomy below still reports it,
        so a 429's ``retry-after`` and a 5xx's backoff reach the loop as they always did. When the
        pool has no account left to move to the turn ends on :class:`QuotaExhausted`, whose text
        names each account and why it cannot serve (never a key).
        """
        if self._ring is None or used is None:
            return False
        decision = self._ring.on_error(exc, used=used, retry_after=self._extract_retry_after(exc))
        if decision is None or not decision.moved:
            return False
        if decision.member == NO_MEMBER or moves >= self._ring.hop_limit:
            raise QuotaExhausted(self._ring.unavailable()) from exc
        return True

    # ------------------------------------------------------------------
    # Provider interface
    # ------------------------------------------------------------------
    def _is_openai_own_api(self) -> bool:
        """Whether requests go to OpenAI's own API: an ``openai/`` or bare ``gpt-`` model with
        NO ``api_base``. With a base configured the same names mean the server behind it."""
        return self.api_base is None and self.model.startswith(("openai/", "gpt-"))

    def _build_kwargs(
        self,
        wire_messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        response_format: dict[str, Any] | None = None,
        prompt_cache_key: str | None = None,
        history_end: int | None = None,
        **kw: Any,
    ) -> dict[str, Any]:
        """Assemble the kwargs handed to ``litellm.acompletion``.

        Factored out of :meth:`acomplete` so the request shape (model, endpoint,
        tool wiring) is unit-testable without a network call. ``history_end`` is where the
        stored conversation ends in ``wire_messages`` (:func:`_history_end`).
        """
        # ── local_only: the APPLICATION gate (fail CLOSED) ────────────────────────────
        # Every completion path in the engine funnels through here, so this is the one
        # chokepoint that cannot be bypassed by a route nobody enumerated — runtime
        # failover, auto-resolution, a zakpick category, a sub-agent, a skill. The
        # startup check in Agent._assert_local_only is the ANTICIPATION gate: it is
        # louder and earlier, but it can only inspect the config it knows to look at.
        # Paired deliberately: anticipation gates warn early, application gates
        # are the guarantee. Overspending is irreversible, so the guarantee lives here.
        if self.local_only:
            ok, reason = classify_destination(self.model, self.api_base, self.local_api_bases)
            if not ok:
                raise LocalOnlyViolation(
                    f"local_only is set, but this call would reach a metered API: {reason}. "
                    f"Point the model at your self-hosted endpoint (ZAKCODE_API_BASE) or an "
                    f"ollama_chat/* model, or unset ZAKCODE_LOCAL_ONLY to allow paid calls."
                )
        # ── hipaa_mode: the APPLICATION gate (fail CLOSED) ───────────────────────────
        # Same chokepoint and the same pairing as local_only above: the startup sweep in
        # Agent._assert_hipaa_models names every offender at once, and this is the
        # guarantee that fires on a route nobody enumerated. A refusal, never a swap: an
        # allowed model is not substituted, because choosing one for the operator is a
        # decision about what may see patient data.
        if self.hipaa_mode:
            ok, reason = check_model(self.model, self.hipaa_allowed_models)
            if not ok:
                raise HipaaModelViolation(
                    f"hipaa_mode is set, but this call would use a model that is not "
                    f"allowed: {reason}. List only models the vendor has confirmed as "
                    f"covered in ZAKCODE_HIPAA_ALLOWED_MODELS, or unset ZAKCODE_HIPAA_MODE "
                    f"for a home that handles no patient data."
                )
        if not agent_region_is_plain(self.model):
            raise RequestFailed(f"the region in the model name {self.model!r} is not a region")
        # Prompt caching (parity #2): stamp cache_control on the stable system prefix for
        # caching-capable Anthropic models, and on the conversation behind it (ADR-0385).
        # Mutates wire_messages in place; a no-op for every other backend and for a system
        # prompt with no DYNAMIC_BOUNDARY.
        self._apply_prompt_cache(wire_messages, history_end)
        call_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": wire_messages,
            "drop_params": True,
            "num_retries": self.num_retries,
            "stream": False,
            "timeout": self.request_timeout,
            # Per-completion output cap (ADR-0018). Without one, a model that degenerates
            # into a repetition loop streams to ITS OWN cap — 65k tokens on Gemini 2.5,
            # billed (field incident 2026-08-26). 8k bounds any single completion to
            # seconds of garbage at worst; a legitimate long answer continues through the
            # loop's bounded length-continuation path. Callers may override per call
            # (call_kwargs.update(kw) below wins); litellm maps the name per backend and
            # drop_params drops it where unsupported. OpenAI's own API is sent
            # ``max_completion_tokens`` instead, further down (ADR-0279).
            "max_tokens": _MAX_COMPLETION_TOKENS,
        }
        if self.temperature is not None:
            # Omitted entirely when unset — the backend's own default temperature applies.
            call_kwargs["temperature"] = self.temperature
        if tools:
            call_kwargs["tools"] = tools
            # No ``tool_choice`` (ADR-0295). "auto" is what a backend does when it gets tools
            # and no choice: OpenAI documents it as the default with tools, Anthropic and
            # Gemini default to it, and llama.cpp's server reads an absent field as "auto"
            # (server-common.cpp, read in the pod's build 2026-10-14). Sending it added no
            # behaviour and handed a gateway a field to refuse by name: a LiteLLM proxy in
            # front of Bedrock answered the same request 400 UnsupportedParamsError for
            # {'tool_choice': 'auto'} and answered it without the field. A caller that wants
            # a choice passes ``tool_choice=`` per call; ``call_kwargs.update(kw)`` below wins.
        # Server-specific request-body knobs (llama.cpp thinking control, etc). litellm
        # forwards extra_body into the JSON body on the OpenAI-compatible path and keeps it
        # through drop_params, so an unknown-to-litellm key still reaches the server. NOT
        # every server ignores a key it does not understand — Vertex AI refuses the whole
        # payload (400 INVALID_ARGUMENT, measured 2026-09-17 on a served workspace) — so two
        # things happen here (ADR-0181). The thinking switch, which has ONE internal
        # spelling, is RENDERED for the destination: kept verbatim for a self-hosted
        # OpenAI-compatible server (the measured case), litellm's first-class
        # ``reasoning_effort`` for a Gemini model, dropped everywhere else (see
        # providers/thinking.py). And any field a provider has already refused BY NAME
        # this session (``rejected_request_fields``, recorded by the call paths below) is
        # left out. Sent only when non-empty, so the default request shape is
        # byte-identical to before.
        # A per-call ``extra_body`` (the loop's reasoning-overflow retry, ADR-0056: the
        # thinking switch for ONE request) merges OVER the instance's, so a category's knob
        # and a one-shot override compose instead of the override clobbering the rest.
        per_call_body = kw.pop("extra_body", None)
        merged_body: dict[str, Any] = {**self.extra_body, **(per_call_body or {})}
        # The configured reasoning DEPTH (ADR-0182) is read against the body BEFORE the
        # switch is rendered: "off" there (a category's thinking=false, the overflow retry's
        # per-call switch) wins over a depth, and a destination litellm does not flag
        # reasoning-capable — or a generic api_base — gets nothing rather than a 400.
        # A depth given with this one call (ADR-0483) stands in for the configured one, so it
        # meets the same rules, the refused-field filter below included. Left in ``kw`` it would
        # pass them all, and come back on the call re-issued after a refusal.
        effort_kwargs = render_reasoning_effort(
            self.model,
            self.api_base,
            kw.pop("reasoning_effort", None) or self.reasoning_effort,
            merged_body,
            supports_reasoning=_litellm_supports_reasoning,
        )
        merged_body, thinking_kwargs = render_thinking_switch(
            self.model, self.api_base, merged_body
        )
        # Provider-side retention (ADR-0199). OpenAI's Responses API STORES a response unless
        # the request says ``store: false`` (measured 2026-09-19: no field -> echoed
        # ``store: true`` and retrievable by id; ``false`` -> a 404), and litellm moves a
        # gpt-5.4+ chat call onto that API whenever tools ride with a reasoning effort, which
        # is every tool call of the 5.6 tier since the forced-none rule. Nobody chose that
        # retention, so the default here is not to be stored. It rides ``extra_body`` because
        # that is the one door that reaches the wire: a top-level ``store=False`` is dropped
        # by litellm's bridge (measured, same day). Sent on BOTH routes of OpenAI's own API,
        # where it is a documented field, so a routing change inside litellm cannot switch
        # retention back on. ``setdefault``: an operator who configures ``store`` keeps their
        # word. Added BEFORE the refused-field filter, so a server that refuses it by name
        # loses it for the session like any other field we sent (ADR-0181). OpenAI's own API
        # is an ``openai/`` or bare ``gpt-`` model with NO ``api_base``: with a base configured
        # the same names mean the server behind it (the pod, a llama-server), which is somebody
        # else's API. ``azure/`` takes the same bridge but was never measured: nothing assumed.
        if self._is_openai_own_api():
            merged_body.setdefault("store", False)
        refused = set(self.rejected_request_fields)
        merged_body = {k: v for k, v in merged_body.items() if k not in refused}
        native = {**effort_kwargs, **thinking_kwargs}
        if refused.isdisjoint(rendered_thinking_wire_names(native)):
            call_kwargs.update(native)
        if merged_body:
            call_kwargs["extra_body"] = merged_body
        # Session-affinity routing key (OpenAI-standard `prompt_cache_key`). Rides
        # extra_body, never top-level: drop_params silently discards unknown
        # top-level kwargs, and extra_body is the passthrough litellm keeps.
        # Scoped to OpenAI-compatible destinations — the zds pod pins the
        # conversation to the engine holding its KV prefix, and OpenAI itself
        # uses the same field for the same cache-routing purpose. Other clouds
        # (anthropic/...) reject unknown body params, so the key is omitted there.
        # The key is added AFTER the refused-field filter above, so it reads the filter's
        # two inputs itself: the operator's switch, and the fields this provider has been
        # refused by name. Without the second, the call re-issued after a refusal carried
        # the key straight back, and a destination that refuses it could never be used
        # (ADR-0285).
        if (
            prompt_cache_key
            and self.send_prompt_cache_key
            and "prompt_cache_key" not in refused
            and (
                _model_uses_generic_endpoint(self.model)
                or self.model.startswith(("openai/", "gpt-"))
            )
        ):
            eb = dict(call_kwargs.get("extra_body") or {})
            eb["prompt_cache_key"] = prompt_cache_key
            call_kwargs["extra_body"] = eb
        # The prompt-caching switch (ADR-0298). litellm deletes ``cache_control`` from the
        # messages it is given on an OpenAI-compatible route (measured on 1.86.2 for
        # ``openai/`` and ``hosted_vllm/``), IN PLACE, so the breakpoint stamped above would
        # reach the gateway as nothing. The marked messages therefore ride ``extra_body`` too:
        # the OpenAI client merges that key over ``messages`` when it builds the body, and
        # litellm never touches ``extra_body``. litellm is handed a COPY to strip, not the list
        # this provider keeps: a call re-issued after a refusal is rebuilt from
        # ``wire_messages``, which would otherwise come back with no marker left. Only when
        # this request carries a breakpoint, and not on a route that refused the key BY NAME
        # this session (ADR-0181), which is then served the plain, uncached request.
        if (
            self.prompt_caching
            and _strips_cache_control(self.model)
            and "messages" not in refused
            and _carries_cache_breakpoint(call_kwargs)
        ):
            eb = dict(call_kwargs.get("extra_body") or {})
            eb["messages"] = wire_messages
            call_kwargs["extra_body"] = eb
            call_kwargs["messages"] = copy.deepcopy(wire_messages)
        if self.extra_headers:
            call_kwargs["extra_headers"] = dict(self.extra_headers)
        # Forward the configured generic api_base ONLY for OpenAI-compatible models — never to
        # a named cloud provider (anthropic/…), which carries its own base URL. (2026-06-17:
        # an unscoped api_base rerouted every groq/ call to the local llama-server, breaking it
        # and forcing a failover to the openai/gpt-4o-mini fallback.)
        if self.api_base is not None and _model_uses_generic_endpoint(self.model):
            call_kwargs["api_base"] = self.api_base
            # A bare name goes out with its vendor, which litellm would otherwise look up in its
            # lists (ADR-0476). The address speaks the OpenAI wire whatever the model behind it is
            # called, but a name that litellm lists as Anthropic's goes there in Anthropic's.
            if not provider_prefix(self.model):
                vendor = "anthropic" if self.model in litellm.anthropic_models else "openai"
                call_kwargs["model"] = f"{vendor}/{self.model}"
            # Only forward api_key ALONGSIDE a custom endpoint — the local/generic-server
            # case the placeholder key exists for. For a bare cloud model (no api_base),
            # omit it so litellm reads the REAL key from the standard env var (OPENAI_API_KEY,
            # ...); a stale ZAKCODE_API_KEY must not shadow it and break the config-only
            # cloud switch with a spurious AuthError. (audit3 #6)
            if self.api_key is not None:
                call_kwargs["api_key"] = self.api_key
        if _is_ollama_model(self.model):
            # Lift Ollama's tiny default context window to the model's real one (clamped),
            # so the prompt tail is not silently truncated. Gated on the Ollama prefix —
            # for other backends litellm may wrap an unknown num_ctx into extra_body
            # rather than drop it. setdefault so an explicit caller override wins.
            window = self.window.window or 0
            if window:
                call_kwargs.setdefault("num_ctx", min(window, _OLLAMA_NUM_CTX_CAP))
        # Structured-output request. litellm maps response_format per-backend (incl. Ollama's
        # native ``format``); ``drop_params=True`` means an unsupported backend silently drops
        # it — so correctness is the caller VALIDATING the result, not this kwarg. setdefault so
        # an explicit per-call ``kw`` still wins.
        if response_format is not None:
            call_kwargs.setdefault("response_format", response_format)
        # Allow per-call overrides (e.g. max_tokens) without re-listing them.
        call_kwargs.update(kw)
        # A stop list this backend has refused (ADR-0296), whoever put it there: the text
        # protocol's sentinels arrive through ``kw`` like a caller's own. ``_refuse_stop``
        # learns it from the backend's own 4xx and every later request of the session leaves
        # it out, so finding out costs one re-issued call, not the turn. A backend that takes
        # no stop gets none. One that limits their length gets the sequences STRICTLY shorter
        # than the limit, and no key at all when none is left (an empty list is a stop field
        # too). Nothing learned, nothing touched: the default request is byte-identical.
        stop = call_kwargs.get("stop")
        if stop and "stop" in self.rejected_request_fields:
            call_kwargs.pop("stop")
        elif stop and self.max_stop_chars is not None:
            limit = self.max_stop_chars
            fits = [s for s in ([stop] if isinstance(stop, str) else stop) if len(s) < limit]
            if fits:
                call_kwargs["stop"] = fits
            else:
                call_kwargs.pop("stop")
        # A temperature this backend has refused (ADR-0303), whoever set it: the configured one
        # and the 0.0 a side call passes through ``kw`` are left out alike.
        if "temperature" in self.rejected_request_fields:
            call_kwargs.pop("temperature", None)
        # OpenAI gpt-5 reasoning models accept ONLY temperature=1; any other value is a
        # 400. Normalise AFTER the update above so this covers BOTH the main loop's
        # configured temperature AND the structured path's per-call temperature=0
        # (structured.py forces 0 for schema determinism, which these models reject).
        # Drop a non-default value so the backend applies its own default (1) rather than
        # 400-ing. Skipped when the call reaches a LOCAL server (the same api_base
        # condition the endpoint-forward above uses) — a gpt-5-named self-hosted model has
        # no such constraint. litellm's own drop cannot be trusted here; see
        # _is_openai_gpt5_fixed_temperature_model.
        if _is_openai_gpt5_fixed_temperature_model(self.model) and not (
            self.api_base is not None and _model_uses_generic_endpoint(self.model)
        ):
            temperature = call_kwargs.get("temperature")
            if temperature is not None and temperature != 1:
                call_kwargs.pop("temperature", None)
        # Gemini 3+ : send no sampling parameters at all. Google deprecated temperature,
        # top_p and top_k for these models (steer sampling from the system instructions
        # instead); litellm forwards whatever it is given and logs a DeprecationWarning per
        # request-mapping, so every structured-output call -- which requests temperature=0 for
        # schema determinism -- printed that line into the operator's transcript. Dropped here,
        # at the same chokepoint and for the same reason as the gpt-5 rule above: a backend's
        # own parameter map cannot be relied on to strip what it still supports. litellm then
        # supplies these models with temperature=1.0, the value Google recommends. Skipped when
        # the call reaches a LOCAL OpenAI-compatible server, which has no such constraint.
        if _is_gemini_sampling_deprecated_model(self.model) and not (
            self.api_base is not None and _model_uses_generic_endpoint(self.model)
        ):
            dropped = [name for name in ("temperature", "top_p", "top_k") if name in call_kwargs]
            for name in dropped:
                call_kwargs.pop(name, None)
            if dropped and not self._said_gemini_sampling_dropped:
                self._said_gemini_sampling_dropped = True
                logger.info(
                    "%s: %s not sent -- deprecated for this Gemini generation; sampling is "
                    "steered from the system instructions and the model applies its own default",
                    ModelRef(self.model),
                    ", ".join(dropped),
                )
        # Claude 5+ adaptive-thinking models: send no sampling parameters. These
        # models reject non-default temperature, top_p and top_k with a 400 (same
        # constraint as the Gemini 3 rule above, same shape as the gpt-5 rule).
        # Skipped when the call reaches a LOCAL OpenAI-compatible server.
        if _is_anthropic_adaptive_thinking_model(self.model) and not (
            self.api_base is not None and _model_uses_generic_endpoint(self.model)
        ):
            dropped = [name for name in ("temperature", "top_p", "top_k") if name in call_kwargs]
            for name in dropped:
                call_kwargs.pop(name, None)
            # Preserved thinking. A thinking block is bound to the conversation that made it:
            # replayed after ANY change to the system prompt, the tools or an earlier message,
            # it is a 400 ("The block is bound to a different conversation") on organizations
            # created on or after 2026-08-31, which enforce the check by default. Measured
            # 2026-10-17 on claude-sonnet-5-5: 7 of the credit pool's 9 accounts enforce it,
            # and the same replay under an edited system prompt returned 200 on the other two.
            # This runtime edits history by design (compaction keeps the recent turns and
            # summarizes the rest; the system prompt has a per-turn dynamic section), so every
            # request opts into ``drop_block``: the API drops a stale block, and every block
            # after it, instead of refusing the call (measured: 200, the drop reported in
            # ``input_transformations``; nothing dropped when the history was intact). The field
            # needs the beta header, so the header rides along. ``display: summarized`` returns
            # the reasoning text; the default is a signature-only block with no text, so the
            # thinking deltas would carry nothing to show. litellm keeps an explicit
            # ``thinking`` beside ``reasoning_effort`` and still maps the effort to
            # ``output_config`` (measured, same day; ADR-0321). A model that writes its words
            # beside a tool call as thinking blocks is asked for ``updates`` instead, under a
            # beta of its own: with ``summarized`` nothing tells those words from reasoning, and
            # the reader never got them (ADR-0485).
            updates = self._asks_for_updates
            call_kwargs["thinking"] = {
                "type": "adaptive",
                "display": "updates" if updates else "summarized",
                "block_binding": {"prefix_mismatch_behavior": "drop_block"},
            }
            headers = dict(call_kwargs.get("extra_headers") or {})
            betas = [b.strip() for b in headers.get("anthropic-beta", "").split(",") if b.strip()]
            for beta in (_THINKING_BINDING_BETA, *((_PROGRESS_UPDATES_BETA,) if updates else ())):
                if beta not in betas:
                    betas.append(beta)
            headers["anthropic-beta"] = ",".join(betas)
            call_kwargs["extra_headers"] = headers
        # Function tools with the model's DEFAULT depth is a 400 on the gpt-5.6 tier's
        # chat route; what the request needs is an EXPLICIT reasoning_effort, and the
        # value is free (ADR-0200). Any explicit level takes the call off that route:
        # litellm's responses_api_bridge_check moves a gpt-5.4+ chat call carrying tools
        # and a non-None effort onto /v1/responses, and the string "none" counts — which
        # is why 'none' has worked since ADR-0188, and why a configured depth works the
        # same way. Measured on this exact route, two pre-registered batches
        # (bench/results/effort-decision-points-preregistration.log): 160 of 160 product
        # calls reached /v1/responses carrying their own effort, 0 errors, and a
        # configured low beat none on both decision cells. So the rule here is only
        # "never send a tool call with NO depth"; it no longer overrides a depth the
        # operator configured. Same LOCAL-server exemption as the temperature rule: a
        # gpt-5.6-named self-hosted model has no such route.
        if (
            self.tools_require_effort_none
            and tools
            and not (self.api_base is not None and _model_uses_generic_endpoint(self.model))
        ):
            configured = call_kwargs.get("reasoning_effort")
            # A server that NAMED 'none' as the remedy keeps it. There the refusal is
            # measured for that tier and a depth would 400 on every call; here the
            # predicate is ours, and the depth is measured to work.
            if self._effort_none_demanded_by_server and configured not in (None, "none"):
                logger.info(
                    "%s: this provider answered a tool call by asking for "
                    "reasoning_effort='none', so the configured %r is not sent",
                    ModelRef(self.model),
                    configured,
                )
            if self._effort_none_demanded_by_server or configured is None:
                call_kwargs["reasoning_effort"] = "none"
        # The output cap fits the window (ADR-0308). A route that adds the requested output to
        # the prompt refuses the sum when it passes the window, "you requested 8192 output
        # tokens and your prompt contains at least 24577 input tokens" on a 32,768-token route
        # (reported 2026-10-14), and the compaction threshold leaves the prompt only the answer
        # room of ``_answer_room`` below the window, 4,096 for an unmapped alias. So any cap,
        # the default or a caller's, is held to the window less the prompt's token count, tool
        # schemas included, less the compaction check's margin, and never pushed under the
        # floor. A caller's own smaller cap is untouched. The count is the tokenizer's, as
        # ``count_tokens`` makes it: the four-characters-a-token estimate ran 44% low on
        # id-dense tool output (measured 2026-10-15), which would leave the refused cap as it
        # was. Before the rename below, so OpenAI's ``max_completion_tokens`` carries the
        # clamped value. A cap held under the one asked for is recorded for the call's result:
        # a reasoning model can fill it and end on it with nothing visible, and no refusal will
        # come to compact the prompt that took the room, so the loop does (ADR-0310).
        self._clamped_output_cap = None
        cap = call_kwargs.get("max_tokens")
        cap_window = self.capabilities().context_window
        if isinstance(cap, int) and cap_window:
            prompt = self._wire_token_count(wire_messages, tools)
            room = cap_window - int(cap_window * _CLAMP_MARGIN_FRACTION) - prompt
            if cap > room:
                call_kwargs["max_tokens"] = max(room, min(cap, _MIN_CLAMPED_OUTPUT_TOKENS))
                if call_kwargs["max_tokens"] < cap:
                    self._clamped_output_cap = call_kwargs["max_tokens"]
        # OpenAI's own API is where litellm's knowledge of a model NAME is the weak link. Its
        # param mapper recognises the names of the families it has shipped support for (gpt-5*,
        # the o-series) and treats any other OpenAI name as a plain chat model, and gpt-6-luna on
        # litellm 1.86.2 (the uv.lock pin) is such a name. Two of OUR parameters die there
        # (ADR-0279, measured 2026-10-05 and 06):
        # * ``max_tokens`` is forwarded as it is, and the model answers 400 "Unsupported
        #   parameter: 'max_tokens' is not supported with this model. Use
        #   'max_completion_tokens' instead". That is OpenAI's spelling of the cap and
        #   ``max_tokens`` is the deprecated one, so the provider says it itself.
        # * ``reasoning_effort`` is DROPPED (drop_params), so a depth we chose, or the ``none``
        #   a tool call needs, never reaches the wire, and the model refuses the tool call with
        #   the 400 that asks for it. ``allowed_openai_params`` is litellm's own opt-in to
        #   forward a named parameter as it is where the mapper would drop it, and it changes
        #   nothing where the mapper already handles the name (measured: the gpt-5.6-luna request
        #   is byte-identical with and without it, on the chat route and on the Responses bridge).
        # The destination decides, not a model-name prefix, so the next family needs no change
        # here. Same destination test as ``store`` above (``_is_openai_own_api``): behind a
        # configured base (the pod, a llama-server, Groq's OpenAI-compatible endpoint) the
        # request keeps the shape it has always had, because what each backend does with the
        # new spelling was never measured. Last, so it sees the per-call ``kw`` and every rule
        # above: a caller's ``max_tokens`` (the compaction summary's room) is renamed too, and
        # a caller's own ``max_completion_tokens`` wins.
        if self._is_openai_own_api():
            cap = call_kwargs.pop("max_tokens", None)
            if cap is not None and call_kwargs.get("max_completion_tokens") is None:
                call_kwargs["max_completion_tokens"] = cap
            if "reasoning_effort" in call_kwargs:
                allowed = list(call_kwargs.get("allowed_openai_params") or [])
                if "reasoning_effort" not in allowed:
                    allowed.append("reasoning_effort")
                call_kwargs["allowed_openai_params"] = allowed
        # ── hipaa_mode: the ENDPOINT gate (fail CLOSED) ──────────────────────────────
        # Last on purpose: it judges the request that will actually be sent, after every
        # rule above ran, the reasoning depth that decides whether litellm moves a call onto
        # /v1/responses included. The model gate near the top names WHO may be called; this
        # one names WHICH door. A refusal, never a downgrade: dropping the offending field
        # or forcing a different depth would be a decision about what the vendor may keep,
        # and that stays the operator's.
        if self.hipaa_mode:
            ok, reason = check_chat_completions_only(
                call_kwargs["model"],
                call_kwargs,
                route_mode=_litellm_route,
                api_base=self.api_base,
            )
            if not ok:
                raise HipaaEndpointViolation(
                    f"hipaa_mode is set, but this call would not stay on Chat Completions "
                    f"with nothing kept or run on the vendor's side: {reason}. Use a model "
                    f"that serves your tools on Chat Completions, or unset "
                    f"ZAKCODE_HIPAA_MODE for a home that handles no patient data."
                )
        # The pool's account goes on last, so nothing above can put another key or workspace on
        # a request the pool addressed. Rebuilt after every refusal that moved the session, so the
        # re-issued request already names the account it moved to.
        if self._ring is not None:
            try:
                self._built_member = self._ring.apply(call_kwargs)
            except PoolEmpty as empty:
                raise QuotaExhausted(str(empty)) from empty
        return call_kwargs

    def _apply_prompt_cache(
        self, wire_messages: list[dict[str, Any]], history_end: int | None = None
    ) -> None:
        """Stamp the request's cache breakpoints: the stable system block, then the conversation.

        When the model supports cache_control (Anthropic) or the route opted in (ADR-0298), and
        the system content is a plain string carrying :data:`_CACHE_BOUNDARY`, split it there:
        the STABLE prefix (identity, tool guidance — constant for the session) becomes a
        ``cache_control: ephemeral`` text block, and the DYNAMIC tail (git status, recalled
        memory — changes per turn) a plain block, so the cache breakpoint is stable across
        turns. A no-op (leaves the plain string) for any other backend or a system prompt with
        no boundary. Mutates in place.

        The conversation (ADR-0385). On a route that is Anthropic by name, a request whose
        system block carries the breakpoint takes one more, on the message
        :func:`_conversation_breakpoint` names: each call then reads the conversation the call
        before it wrote, and writes only what was added since. It is stamped on every build of
        the same messages and lands on the same message each time. The name is the whole rule:
        a bare ``claude`` name behind an API base takes it where it already took the first, and
        opting in changes nothing on a by-name route. A route that carries its marker ONLY
        because it opted in (ADR-0298) is left as it was: no gateway was measured with a second
        marker, and one that refused it by name would be served the plain request, losing the
        first.
        """
        if not _supports_cache_control(self.model, opted_in=self.prompt_caching):
            return
        if not wire_messages or wire_messages[0].get("role") != "system":
            return
        content = wire_messages[0].get("content")
        if isinstance(content, str) and _CACHE_BOUNDARY in content:
            cut = content.find(_CACHE_BOUNDARY) + len(_CACHE_BOUNDARY)
            stable, dynamic = content[:cut], content[cut:]
            blocks: list[dict[str, Any]] = [
                {"type": "text", "text": stable, "cache_control": {"type": "ephemeral"}}
            ]
            if dynamic.strip():
                blocks.append({"type": "text", "text": dynamic})
            wire_messages[0] = {**wire_messages[0], "content": blocks}
        if not (self.cache_conversation and _supports_cache_control(self.model)):
            return
        if not _carries_cache_breakpoint({"messages": wire_messages[:1]}):
            return
        index = _conversation_breakpoint(wire_messages, history_end)
        if index is not None:
            wire_messages[index] = {**wire_messages[index], "cache_control": {"type": "ephemeral"}}

    async def _pace(self) -> None:
        """Sleep just enough to keep request STARTS >= ``_MIN_REQUEST_INTERVAL_S`` apart.

        Per-instance traffic smoothing for dynamic shared quota: paces only the burst
        edge (instant tool round-trips re-calling the model sub-second); a request
        following a normal-length call never waits.

        The whole read-compute-sleep-stamp runs under ``_pace_lock``. Without it,
        concurrent callers on a shared instance all read the SAME stamp, compute the
        same wait, and wake together — pacing degrades into one shared phase delay and
        the burst fires simultaneously anyway. Holding the lock across the sleep makes
        each caller compute its wait against the previous caller's ACTUAL start.

        The lock is released before the caller issues its request, so only request
        STARTS serialize; the requests themselves still overlap.
        """
        async with self._pace_lock:
            wait = self._last_request_started + _MIN_REQUEST_INTERVAL_S - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_request_started = time.monotonic()

    def _warn_on_fallback(self, response: Any) -> None:
        """Warn once per (asked, answered) pair when the gateway answered with another model.

        The gateway's own headers say so (ADR-0305), on a buffered response and on a stream
        before its first chunk, so both paths read them here. The name a response carries is not
        the test: it differs from the request in ordinary calls (ADR-0214). A backend that sends
        none of these headers is left as it was.
        """
        hidden = _get(response, "_hidden_params")
        headers = hidden.get("additional_headers") if isinstance(hidden, dict) else None
        if not isinstance(headers, dict):
            return
        try:
            attempts = int(str(headers.get(_FALLBACK_ATTEMPTS_HEADER, "0")))
        except ValueError:
            return
        if attempts <= 0:
            return
        group = headers.get(_FALLBACK_GROUP_HEADER)
        name = headers.get(_FALLBACK_NAME_HEADER)
        answered = str(group or name or "a model it did not name")
        # The group asked for, the model string less its provider prefix, answered after all:
        # nothing answered instead (ADR-0316).
        if answered == self.model.split("/", 1)[-1]:
            return
        if (self.model, answered) in self._fallbacks_seen:
            return
        self._fallbacks_seen.add((self.model, answered))
        logger.warning(
            "%s: the gateway answered with %s%s instead, after %d attempted fallback(s)",
            ModelRef(self.model),
            answered,
            f" ({name})" if group and name else "",
            attempts,
        )

    async def acomplete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        prompt_cache_key: str | None = None,
        **kw: Any,
    ) -> LLMResult:
        paired = _pair_tool_calls(messages)
        wire_messages = self._translate_messages(paired, system)
        history_end = _history_end(paired, wire_messages)
        call_kwargs = self._build_kwargs(
            wire_messages,
            tools,
            response_format=response_format,
            prompt_cache_key=prompt_cache_key,
            history_end=history_end,
            **kw,
        )
        clamped = self._clamped_output_cap
        used = self._built_member  # the pool account this request is addressed to, if any
        moves = 0  # times the pool has moved this call to another account

        await self._pace()
        start = time.perf_counter()
        repairs = 0
        while True:
            # The spend gate: a Mind that has spent its cap sends nothing. Every dispatch asks,
            # a re-issue included, and outside the try so the refusal is not re-mapped. A refusal
            # against a cap only the ledger holds is held for the vessel's first push, and the
            # wait yields to the loop.
            await get_gate().admit_async()
            try:
                response = await litellm.acompletion(**call_kwargs)
                break
            except Exception as exc:  # noqa: BLE001 - mapped to taxonomy below
                if self._pool_failover(exc, used, moves):
                    # The session is on another account now: the SAME logical call, re-issued
                    # with that account's key and workspace.
                    moves += 1
                    call_kwargs = self._build_kwargs(
                        wire_messages,
                        tools,
                        response_format=response_format,
                        prompt_cache_key=prompt_cache_key,
                        history_end=history_end,
                        **kw,
                    )
                    clamped = self._clamped_output_cap
                    used = self._built_member
                    continue
                if self._refuses_tool_use(exc, call_kwargs):
                    raise ToolUseRefused(str(self._map_error(exc))) from exc
                if repairs >= _MAX_REQUEST_REPAIRS or not (
                    self._wants_effort_none(exc, call_kwargs)
                    or self._refuse_rejected_field(exc, call_kwargs)
                    or self._refuse_stop(exc, call_kwargs)
                    or self._refuse_temperature(exc, call_kwargs)
                ):
                    raise self._map_error(exc) from exc
                # The provider named a field of ours it will not take (ADR-0181), or named
                # the one value it WILL take for the tools+reasoning pairing, or said it takes
                # no stop (or only a short one, ADR-0296) or no temperature (ADR-0303): the
                # flag / ``rejected_request_fields`` / ``max_stop_chars`` is updated, so the
                # rebuilt request has the accepted shape — the SAME logical call, re-issued.
                # A route can refuse several of these one at a time, so a call is re-issued
                # once per refusal it learns from, up to ``_MAX_REQUEST_REPAIRS``; a refusal
                # it cannot learn from, or one past the bound, is reported as is.
                repairs += 1
                call_kwargs = self._build_kwargs(
                    wire_messages,
                    tools,
                    response_format=response_format,
                    prompt_cache_key=prompt_cache_key,
                    history_end=history_end,
                    **kw,
                )
                clamped = self._clamped_output_cap
                used = self._built_member

        result = self._normalize(
            response,
            carried_breakpoint=_carries_cache_breakpoint(call_kwargs),
            updates=self._asks_for_updates,
        )
        result.clamped_output_cap = clamped  # ADR-0310: what the request that answered carried
        # The spend gate: the answered call counts against this Mind's cap, before the filter check
        # below for the same reason as the pool's: a withheld answer was still billed.
        get_gate().charge(result.usage)
        if self._ring is not None and used is not None:
            # Before the filter check below: a call the provider withheld the answer of was billed.
            self._ring.on_success(result.usage, self.model, used=used)
        # Announce the answerer on the FIRST sighting of each distinct name (ADR-0214),
        # rather than on a mismatch with ``self.model``. A mismatch rule would have to
        # decide when two spellings are "the same model" -- ``openai/x`` against ``x`` is
        # the ordinary shape of a correct call -- and every such rule is somewhere a
        # substitution can hide. First-sighting needs no such judgement and still says the
        # one thing worth saying: the answerer CHANGED. A steady process spends one line;
        # one whose backend swapped underneath it spends two, and the second is the finding.
        if result.served_model is not None and result.served_model not in self._served_seen:
            self._served_seen.add(result.served_model)
            logger.info("%s: served by %s", ModelRef(self.model), result.served_model)
        self._warn_on_fallback(response)
        # Operator-facing call accounting (audit P1-5). Message contents are never
        # logged — model, latency, token counts, and litellm-computed cost only.
        logger.debug(
            "%s: %.2fs, %d+%d tokens, $%.6f",
            ModelRef(self.model),
            time.perf_counter() - start,
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
            result.usage.cost_usd,
        )
        self._raise_if_filtered(
            result.finish_reason,
            delivered=bool(
                result.text
                or result.tool_calls
                or any(block.get("note") for block in result.thinking_blocks)
            ),
            usage=result.usage,
        )
        return result

    def _raise_if_filtered(
        self, finish_reason: str | None, *, delivered: bool, usage: Usage | None
    ) -> None:
        """Raise :class:`ContentFiltered` for a response a content filter emptied.

        ``finish_reason="content_filter"`` with no text and no tool call is a 200 whose answer
        the route withheld. Left as it came, the loop read it as the model going silent: it
        nudged a model that had said nothing and reported "went silent", and a turn that had
        already spoken ended ``completed`` on it (measured, scripted provider). Raised here
        the loop samples it again once and then ends the turn ``provider_error`` with this
        text. A filtered response that still delivered something is left alone: that is a
        cut-off answer, which the caller can see for itself. The response was billed, so the
        exception carries its ``usage`` for the loop to record.
        """
        if finish_reason == "content_filter" and not delivered:
            raise ContentFiltered(
                f"{self.model} answered with no content and finish_reason=content_filter: a "
                "content filter or safety refusal on the route withheld the response. If it "
                "keeps happening, shorten or reword the request, or use another model or route.",
                usage=usage,
            )

    # ------------------------------------------------------------------
    # Streaming: litellm chunk stream -> ProviderStreamEvent stream
    # ------------------------------------------------------------------
    @classmethod
    def _parse_chunk(
        cls, chunk: Any, *, carried_breakpoint: bool = False, reported_total: int = 0
    ) -> tuple[list[ProviderStreamEvent], str | None]:
        """Translate one raw litellm stream chunk into provider events.

        Returns ``(events, finish_reason)`` where ``events`` is the (possibly
        empty) list of :data:`ProviderStreamEvent` to yield for this chunk and
        ``finish_reason`` is the choice's finish reason if present on this chunk
        (``None`` otherwise). Every field is read via :func:`_get` so the chunk
        may be a pydantic-like object or a plain dict. Nothing here raises: a
        malformed chunk simply yields no events.

        Ordering within a chunk is text -> thinking -> tool-call fragments -> usage,
        mirroring how a single OpenAI-shaped delta is laid out. ``StreamDone`` is
        emitted by the caller after the loop, never here.
        """
        events: list[ProviderStreamEvent] = []
        finish_reason: str | None = None

        choices = _get(chunk, "choices")
        first = None
        if isinstance(choices, list | tuple) and choices:
            first = choices[0]

        if first is not None:
            delta = _get(first, "delta")

            content = _get(delta, "content")
            if isinstance(content, str) and content:
                events.append(StreamTextDelta(text=content))
            # Reasoning ("thinking") rides its OWN event, never ``content``. The
            # invariant the previous comment here protected is unchanged — reasoning
            # must never surface as assistant text — but it is now enforced by the
            # TYPE rather than by dropping the data: StreamThinkingDelta is a distinct
            # variant the loop re-emits as AgentThinkingDelta and never folds into
            # ``text_parts``. Dropping these was what made a reasoning model look
            # frozen: the pod streams reasoning_content incrementally (78 deltas,
            # median gap 0.127s) and every one used to vanish, so
            # a streaming client saw zero bytes for the whole thinking phase.
            # Emitted after ``content`` only because a single delta carries one or the
            # other in practice, never both; the buffered path still captures the same
            # text on ``LLMResult.thinking``.
            #
            # ONE channel per chunk. Anthropic adaptive-thinking models stream thinking
            # blocks that carry an opaque ``signature``, and litellm 1.86.2 sends every
            # such fragment TWICE: on ``reasoning_content`` and again on
            # ``thinking_blocks`` (measured 2026-10-17 on claude-sonnet-5-5: 41 of 42
            # chunks carried the same text on both; the signature came alone on the last
            # chunk). Reading both doubled every thinking delta. ``thinking_blocks`` is
            # the richer channel, the only one with the signature, so a chunk that has it
            # is read from it alone; ``reasoning_content`` serves every other model (ADR-0321).
            tb = _get(delta, "thinking_blocks")
            if isinstance(tb, list) and tb:
                for block in tb:
                    if not isinstance(block, dict) and hasattr(block, "__getitem__"):
                        block = dict(block)
                    if not isinstance(block, dict):
                        continue
                    text_frag = block.get("thinking") or ""
                    sig = block.get("signature") or None
                    if text_frag or sig:
                        events.append(StreamThinkingDelta(text=text_frag, signature=sig))
            else:
                reasoning = _get(delta, "reasoning_content")
                if isinstance(reasoning, str) and reasoning:
                    events.append(StreamThinkingDelta(text=reasoning))

            raw_tool_calls = _get(delta, "tool_calls")
            if raw_tool_calls:
                for tc in raw_tool_calls:
                    index = _get(tc, "index")
                    index = index if isinstance(index, int) and not isinstance(index, bool) else 0
                    tc_id = _get(tc, "id")
                    fn = _get(tc, "function")
                    name = _get(fn, "name")
                    raw_args = _get(fn, "arguments")
                    # Fragments pass through verbatim; the loop reassembles them.
                    args_delta = raw_args if isinstance(raw_args, str) else ""
                    events.append(
                        StreamToolCallDelta(
                            index=index,
                            id=tc_id if isinstance(tc_id, str) else None,
                            name=name if isinstance(name, str) else None,
                            arguments_delta=args_delta,
                        )
                    )

            fr = _get(first, "finish_reason")
            if fr is not None:
                finish_reason = str(fr)

        # Usage typically rides the final chunk (stream_options include_usage).
        if _get(chunk, "usage") is not None:
            events.append(
                StreamUsage(
                    usage=cls._extract_usage(
                        chunk, carried_breakpoint=carried_breakpoint, reported_total=reported_total
                    )
                )
            )

        return events, finish_reason

    def _first_chunk_bound(self, prompt_estimate: int) -> float:
        """Seconds the FIRST chunk of a streaming call may take (ADR-0248).

        The floor is the per-gap stall bound, so nothing changes until this backend has
        shown it needs more. Above it the wait grows with the prompt, at the slowest
        prefill rate measured here and with headroom for one call queued ahead. The
        ceiling is ``request_timeout``: the operator's own answer to how long ANY model
        call may go without producing anything, the limit the buffered path has always
        run under. A floor above the ceiling is the floor — an operator who set them that
        way gets ADR-0120's bound unchanged.
        """
        learned = prompt_estimate * self._prefill_seconds_per_token * _FIRST_CHUNK_MARGIN
        return max(self.stream_stall_timeout, min(learned, self.request_timeout))

    def _note_prefill(
        self, prompt_estimate: int, seconds: float, uncached_fraction: float = 1.0
    ) -> None:
        """Record that a prompt of ``prompt_estimate`` tokens, ``uncached_fraction`` of
        them not served from the backend's cache, kept its first chunk waiting
        ``seconds`` — or, for an expiry, at least that long.

        The estimate is the same rough count the bound is later sized with, so the
        estimator's bias cancels; only the cache share, which the backend reports in
        real tokens, needs to be a ratio. The rate only ever rises.
        """
        tokens = max(prompt_estimate * uncached_fraction, float(_PREFILL_BATCH_TOKENS))
        self._prefill_seconds_per_token = max(self._prefill_seconds_per_token, seconds / tokens)

    @staticmethod
    def _uncached_fraction(usage: Usage | None) -> float:
        """The share of the prompt the backend had to compute, per its usage; 1.0 when it
        did not say, so an unreported cache can make this backend look faster, never slower."""
        if usage is None or usage.prompt_tokens <= 0:
            return 1.0
        share = (usage.prompt_tokens - usage.cache_read_tokens) / usage.prompt_tokens
        return min(1.0, max(0.0, share))

    def _first_chunk_expiry(self, prompt_estimate: int, bound: float) -> TimedOut:
        """The :class:`TimedOut` for a first chunk that never came within ``bound``.

        Names the limit that set the bound — the stall floor, the learned rate, or the
        whole-call ceiling — because that is the only word the loop's retry notice
        prints, then records the expiry as a prefill observation so the retry's bound
        grows, and says what the next attempt will wait. An expiry AT the ceiling is
        the one case a knob is the remedy, and the message says which.
        """
        floor, ceiling = self.stream_stall_timeout, self.request_timeout
        if bound <= floor:  # nothing learned yet, or the floor outranks what was learned
            label = "ZAKCODE_STREAM_STALL_TIMEOUT"
            source = f"the ZAKCODE_STREAM_STALL_TIMEOUT floor ({floor:g}s)"
        elif bound >= ceiling:
            label = "ZAKCODE_REQUEST_TIMEOUT"
            source = f"the ZAKCODE_REQUEST_TIMEOUT ceiling ({ceiling:g}s)"
        else:
            label = f"first-chunk bound {bound:g}s, learned from this backend"
            source = (
                f"{_FIRST_CHUNK_MARGIN:g}x that prompt at the slowest prefill seen here "
                f"({1.0 / self._prefill_seconds_per_token:.0f} tok/s)"
            )
        self._note_prefill(prompt_estimate, bound)
        next_bound = self._first_chunk_bound(prompt_estimate)
        outlook = (
            f"The next attempt waits up to {next_bound:g}s."
            if next_bound > bound
            else "That is the ZAKCODE_REQUEST_TIMEOUT ceiling; raise it if this backend's "
            "prefill for a prompt this size legitimately takes longer."
        )
        return TimedOut(
            f"streaming call sent no data within {bound:g}s (its headers arrived, the first "
            f"chunk never did) for an estimated {prompt_estimate}-token prompt; the bound "
            f"was {source}. {outlook}",
            bound=label,
        )

    async def _bounded_chunks(
        self, resp: Any, *, prompt_estimate: int, started: float
    ) -> AsyncGenerator[Any, None]:
        """Yield the stream's chunks, bounding the WAIT for each one (ADR-0120, #176).

        litellm's scalar ``timeout`` does not bound a streaming READ. Measured on a
        self-hosted pod 2026-09-10: response HEADERS arrive in 0.12-2.0s at every prompt
        size, while the first DATA chunk waits out the whole prefill (0.29s at a 5k-token
        prompt, 25.5s at 22k, 126.1s at 60k). A socket-level read timeout is satisfied by
        the headers and never fires again, so a backend that sent headers and then nothing
        held one call for 45 minutes with the request fully sent and zero bytes back.
        The bound therefore sits on the ITERATOR, where the wait actually happens.

        PER-GAP, not per-call: a healthy generation is a long run of millisecond gaps, so
        only the first gap — the one that covers prefill — ever approaches the bound, and
        a long answer is never punished for its length. The expiry is reported as
        :class:`TimedOut`, which rides the loop's bounded retry and then ends the turn
        loudly; the message says whether anything ever arrived, because zero chunks is a
        wedged prefill while a stall after N chunks is a mid-stream death.

        The FIRST gap is sized to the prompt (ADR-0248). One fixed bound cannot serve a
        5k-token prompt and a 112k-token one on a backend that prefills at 70-90 tok/s:
        measured on a GPU pod 2026-09-23/24, a full-context cold prefill takes 20-25
        minutes, and under the 600s default every such call was cut off with zero chunks
        and retried against its half-built cache. So the first wait is
        :meth:`_first_chunk_bound` — the stall floor, grown with the prompt at the slowest
        prefill this backend has shown, under the ``request_timeout`` ceiling — and every
        later gap keeps the per-gap bound. Each call teaches the rate: the wait to its
        first chunk over the uncached share of its prompt, or, for an expiry, the bound it
        outlasted.
        """
        iterator = resp.__aiter__()
        seen = 0
        ended = False  # the stream ran to its end, so the response has nothing left to send
        first_wait: float | None = None  # request start → first chunk, once it arrives
        usage: Usage | None = None  # the final chunk's usage, for the cache-read share
        first_bound = self._first_chunk_bound(prompt_estimate)
        try:
            while True:
                bound = first_bound if seen == 0 else self.stream_stall_timeout
                try:
                    # asyncio.timeout, not asyncio.wait_for: on Python 3.11 wait_for hands back a
                    # chunk that is ready when its task is cancelled and DROPS the cancellation,
                    # and in a fast stream the next chunk nearly always is. A Stop pressed in the
                    # middle of an answer was lost that way, and the answer ran on to its end.
                    async with asyncio.timeout(bound):
                        chunk = await iterator.__anext__()
                except StopAsyncIteration:
                    ended = True
                    return
                except TimeoutError as exc:
                    if seen == 0:
                        raise self._first_chunk_expiry(prompt_estimate, bound) from exc
                    raise TimedOut(
                        f"streaming call exceeded ZAKCODE_STREAM_STALL_TIMEOUT "
                        f"({self.stream_stall_timeout:g}s): the stream stalled after {seen} "
                        f"chunk(s).",
                        bound="ZAKCODE_STREAM_STALL_TIMEOUT",
                    ) from exc
                if seen == 0:
                    first_wait = time.monotonic() - started
                if _get(chunk, "usage") is not None:
                    usage = self._extract_usage(chunk)
                seen += 1
                yield chunk
        finally:
            # Left before its end (a stall above, an error, or a reader that stopped reading):
            # close the response. Open, it goes on taking the server's output to its cap and
            # holds the card, while the caller has already moved on. Release the socket; never
            # mask what ended the stream.
            if not ended:
                with contextlib.suppress(Exception):
                    await resp.aclose()
            # A first chunk that arrived is a measurement however the stream ended; the
            # cache share is known only if the usage chunk came, else the whole prompt is
            # charged, which can only make the backend look faster, never slower.
            if first_wait is not None:
                self._note_prefill(prompt_estimate, first_wait, self._uncached_fraction(usage))

    async def astream(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        prompt_cache_key: str | None = None,
        **kw: Any,
    ) -> AsyncIterator[ProviderStreamEvent]:
        """Stream a completion as true per-token :data:`ProviderStreamEvent`s.

        Overrides the base (acomplete-wrapping) default with real streaming:
        requests ``stream=True`` with ``include_usage`` so the final chunk carries
        token/cost usage, then translates each chunk via :meth:`_parse_chunk`.
        Tool-call argument fragments are passed through verbatim, keyed by index,
        for the loop's streaming accumulator to reassemble. A :class:`StreamDone`
        is always emitted last, even on an empty stream. Any litellm exception —
        whether raised by the setup call or during async iteration — is mapped
        through the error taxonomy; a raw vendor exception never escapes.

        Where the request asks for progress updates (ADR-0485), a thinking block is ONE event,
        sent when the block ends, with what it tells the reader in ``note``.
        """
        updates = self._asks_for_updates
        paired = _pair_tool_calls(messages)
        wire_messages = self._translate_messages(paired, system)
        history_end = _history_end(paired, wire_messages)
        # The first chunk waits out the prefill, so its bound is sized to the prompt
        # (ADR-0248). The rough count is the same one the rate was learned against.
        prompt_estimate = max(self._rough_token_estimate(wire_messages), 1)
        clamped: int | None = None  # the clamp of the request last built (ADR-0310)
        used: str | None = None  # the pool account the request last built is addressed to
        moves = 0  # times the pool has moved this call to another account

        def build() -> dict[str, Any]:
            nonlocal clamped, used
            call_kwargs = self._build_kwargs(
                wire_messages,
                tools,
                response_format=response_format,
                prompt_cache_key=prompt_cache_key,
                history_end=history_end,
                **kw,
            )
            clamped = self._clamped_output_cap
            used = self._built_member
            call_kwargs["stream"] = True
            call_kwargs["stream_options"] = {"include_usage": True}
            return call_kwargs

        call_kwargs = build()
        finish_reason: str | None = None
        head: list[Any] = []
        tail: deque[Any] = deque(maxlen=_STREAM_SAMPLE_EDGE)
        chunks = 0
        delivered = False  # any text or tool-call fragment reached the caller
        streamed_usage: Usage | None = None  # summed as the loop sums it, for a filtered end
        completed = False  # the chunk loop ran to its end, so the booking after it runs
        repairs = 0  # re-issues this call has spent, at most _MAX_REQUEST_REPAIRS (ADR-0303)
        update = ""  # the thinking block being read, where such a block is a progress update
        chunk_stream: AsyncGenerator[Any, None] | None = None  # the response being read
        await self._pace()
        try:
            while True:
                # As in acomplete, every dispatch asks the spend gate first.
                await get_gate().admit_async()
                try:
                    started = time.monotonic()  # the first-chunk wait counts from here
                    # Of the request about to be sent, so a repaired re-issue is read as sent.
                    carried = _carries_cache_breakpoint(call_kwargs)
                    resp = await litellm.acompletion(**call_kwargs)
                    # A gateway's fallback headers are on the stream before its first chunk.
                    self._warn_on_fallback(resp)
                    chunk_stream = self._bounded_chunks(
                        resp, prompt_estimate=prompt_estimate, started=started
                    )
                    async for chunk in chunk_stream:
                        chunks += 1
                        # No served-model capture here, deliberately (ADR-0214). A chunk's
                        # ``model`` is NOT the server's: litellm's stream wrapper stamps every
                        # chunk it constructs with the REQUESTED model. Measured against the
                        # fleet's pod 2026-09-22 -- the raw SSE carried the weights file on all
                        # 11 chunks and litellm handed back the requested id on all 11 -- so
                        # reading it here would record the request as if it were the answer,
                        # which is the exact defect ADR-0214 exists to prevent. The buffered
                        # path keeps the server's own name; this one has no channel for it,
                        # save a gateway's fallback headers, read above (ADR-0305).
                        delta = _stream_delta(chunk)
                        if delta is not None:
                            (head if len(head) < _STREAM_SAMPLE_EDGE else tail).append(delta)
                        # litellm rebuilt this usage chunk without the backend's own total, which
                        # is where a cached prompt shows up (ADR-0298): read it back from the
                        # raw chunks the wrapper kept, only when it can matter.
                        reported = 0
                        if carried and _get(chunk, "usage") is not None:
                            reported = self._stream_reported_total(resp)
                        events, fr = self._parse_chunk(
                            chunk, carried_breakpoint=carried, reported_total=reported
                        )
                        if fr is not None:
                            finish_reason = fr
                        for event in events:
                            if updates and isinstance(event, StreamThinkingDelta):
                                update += event.text
                                if event.signature is None:
                                    continue  # the block goes on
                                event = event.model_copy(
                                    update={"text": update, "note": _note_in(update)}
                                )
                                update = ""
                                delivered = delivered or bool(event.note)
                            if isinstance(event, StreamTextDelta | StreamToolCallDelta):
                                delivered = True
                            elif isinstance(event, StreamUsage):
                                streamed_usage = (
                                    event.usage
                                    if streamed_usage is None
                                    else streamed_usage + event.usage
                                )
                            yield event
                    if update:  # cut before its signature: the words still reach the reader
                        yield StreamThinkingDelta(text=update, note=_note_in(update))
                    completed = True
                    break
                except ProviderError:
                    raise
                except Exception as exc:  # noqa: BLE001 - mapped to taxonomy below
                    # A field refusal arrives at request time, before any chunk — so
                    # nothing has been yielded and the rebuilt request can be re-issued in
                    # place (ADR-0181, the stop list, ADR-0296, and the temperature,
                    # ADR-0303), once per refusal learned. A refusal of the tools is the
                    # wrapper's to answer. Anything after the first chunk is a real failure.
                    #
                    # A credit refusal or a refused key arrives at request time too, before
                    # inference, so nothing has been yielded: the pool moves the session and
                    # the call is re-issued on the next account. After a first chunk there is
                    # nothing to move, and the failure is reported as it is.
                    if chunks == 0 and self._pool_failover(exc, used, moves):
                        moves += 1
                        call_kwargs = build()
                        continue
                    if chunks == 0 and self._refuses_tool_use(exc, call_kwargs):
                        raise ToolUseRefused(str(self._map_error(exc))) from exc
                    if (
                        chunks == 0
                        and repairs < _MAX_REQUEST_REPAIRS
                        and (
                            self._refuse_rejected_field(exc, call_kwargs)
                            or self._refuse_stop(exc, call_kwargs)
                            or self._refuse_temperature(exc, call_kwargs)
                        )
                    ):
                        repairs += 1
                        call_kwargs = build()
                        continue
                    raise self._map_error(exc) from exc
        finally:
            # Kept whatever ended the stream — an empty completion is diagnosed from this.
            self.last_stream_sample = {
                "chunks": chunks,
                "finish_reason": finish_reason,
                "deltas": [_compact_delta(d) for d in (*head, *tail)],
            }
            # A stream that has sent a first chunk is counted however it ended, whether its reader
            # stopped early or the connection broke. Neither reaches the counting below, and the
            # account may have been billed for it. The spend gate counts it at the usage it had
            # reported, else as an unpriced call (ADR-0445). The pool books it the same way, at
            # that usage or unpriced, which holds a card-billed account for the month. Both are
            # counted before the close below, so neither depends on how that close behaves: one
            # that waited and let a cancel out would drop whatever came after it.
            try:
                if not completed and chunks > 0:
                    get_gate().charge(streamed_usage)
                    if self._ring is not None and used is not None:
                        self._ring.on_success(
                            streamed_usage if streamed_usage is not None else Usage(),
                            self.model,
                            used=used,
                        )
            finally:
                # A caller that stops reading early closes THIS generator, and an ``async for``
                # does not close the generator it was suspended in, so the response would stay
                # open: close that reader here, and it releases the response at once. Measured
                # 2026-11-08 against a local server: without this, a reader that left after 50
                # events, by aclose() or by dropping the stream, never closed the connection,
                # and the server went on sending. A no-op for a stream that already ended.
                if chunk_stream is not None:
                    with contextlib.suppress(Exception):
                        await chunk_stream.aclose()

        # The spend gate: the stream counts against this Mind's cap. A stream that reported no usage
        # is counted as unpriced, never guessed.
        get_gate().charge(streamed_usage)
        if self._ring is not None and used is not None and streamed_usage is not None:
            # Before the filter check: a stream the provider withheld the answer of was billed.
            self._ring.on_success(streamed_usage, self.model, used=used)
        self._raise_if_filtered(finish_reason, delivered=delivered, usage=streamed_usage)
        yield StreamDone(finish_reason=finish_reason, clamped_output_cap=clamped)

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return self._wire_token_count(self._translate_messages(messages, system))

    def _wire_token_count(
        self, wire_messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> int:
        """litellm's token count of a request, its tool schemas included when given; the rough
        estimate when the counter fails or answers with anything but a count. Shared by
        :meth:`count_tokens` and the output-cap clamp of :meth:`_build_kwargs` (ADR-0308)."""
        rough = self._rough_token_estimate(wire_messages)
        counted: dict[str, Any] = {"model": self.model, "messages": wire_messages}
        if tools:
            rough += len(json.dumps(tools)) // 4
            counted["tools"] = tools
        try:
            count = litellm.token_counter(**counted)
        except Exception:
            return rough
        # bool is an int subclass; reject it (and any non-numeric) explicitly.
        if isinstance(count, bool):
            return rough
        if isinstance(count, int):
            return count if count >= 0 else rough
        try:
            coerced = int(count)
        except (TypeError, ValueError):
            return rough
        return coerced if coerced >= 0 else rough

    @staticmethod
    def _rough_token_estimate(wire_messages: list[dict[str, Any]]) -> int:
        # ~4 chars per token, plus a small per-message overhead.
        chars = 0
        for m in wire_messages:
            content = m.get("content")
            if isinstance(content, str):
                chars += len(content)
            for tc in m.get("tool_calls", []) or []:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                args = fn.get("arguments", "")
                if isinstance(args, str):
                    chars += len(args)
        return chars // 4 + 4 * len(wire_messages)

    def model_id(self) -> str:
        return self.model

    def prompt_cost(self, tokens: int, *, cached: int = 0) -> float | None:
        """By the price map, as :meth:`_extract_usage` prices a call: what is not read from the
        cache is a cache write where the model bills it as one (ADR-0343)."""
        written = tokens - cached if self._bills_uncached_as_write(self.model) else 0
        return self._litellm_token_cost(self.model, tokens, 0, cached, written)

    def unreachable(self, timeout: float = _REACHABILITY_PROBE_TIMEOUT) -> str | None:
        """Why a call would not reach the configured ``api_base`` right now, or ``None``
        (ADR-0250) — the REPL door asks before it fires a due autonomous-loop sentinel.

        One ``GET /models`` against the base, the listing every OpenAI-compatible server
        answers and the same request :func:`probe_served_window` makes, with a short timeout.
        ``None`` when it answers — and ``None`` when there is nothing to ask: no ``api_base``,
        a model that does not use the generic endpoint (its host may have no such listing), or
        a base the request path would refuse under ``local_only`` (never contacted, by the same
        destination rule). A reachable server whose model then fails is the loop's own concern;
        this only tells a powered-off backend from one that is there. Never raises.
        """
        if not self.api_base or not _model_uses_generic_endpoint(self.model):
            return None
        if self.local_only:
            ok, _reason = classify_destination(self.model, self.api_base, self.local_api_bases)
            if not ok:
                return None
        try:
            _fetch_models(self.api_base, self.api_key, timeout)
        except Exception as exc:  # noqa: BLE001 — a probe must never take the process down
            return f"{self.api_base} did not answer GET /models ({type(exc).__name__})"
        return None

    def capabilities(self) -> Capabilities:
        caps = get_capabilities(self.model)
        # The window is the one resolved at construction (ADR-0066): the model's config
        # entry over the registry, never the server's listing (that is a check, run by the
        # Agent's startup assertion) and never a stand-in.
        if self.window.window is not None:
            caps = caps.model_copy(update={"context_window": self.window.window})
        # Best-effort gate: if litellm is confident the model lacks function calling,
        # reflect that. Confidence needs a MAPPED model: ``supports_function_calling``
        # answers False for a model the registry has never heard of, and that "unknown"
        # used to read as "no" — measured 2026-08-28: every self-hosted pod
        # model (``openai/zds-…``, unmapped) was demoted to the text tool protocol, ~7k
        # tokens of injected protocol per request plus stop sentinels, while the same
        # endpoint answered native tool calls. An unmapped model keeps the default (native;
        # the text wrapper still salvages a ``<tool_call>`` block a quirky model writes).
        # Never hard-fail on the probe.
        try:
            litellm.get_model_info(self.model)  # raises for a model the registry lacks
            supports = litellm.supports_function_calling(model=self.model)
        except Exception:
            supports = None
        if supports is False:
            caps = caps.model_copy(update={"supports_tools": False})
        # Keep the reported window in lockstep with the num_ctx we actually request for
        # Ollama (see _OLLAMA_NUM_CTX_CAP / _build_kwargs) so the compactor's threshold
        # matches Ollama's real context and never truncates before compaction fires.
        if (
            _is_ollama_model(self.model)
            and caps.context_window is not None
            and caps.context_window > _OLLAMA_NUM_CTX_CAP
        ):
            caps = caps.model_copy(update={"context_window": _OLLAMA_NUM_CTX_CAP})
        # Declare the backend's stop-sequence cap so the text layer trims its sentinel list
        # (OpenAI/Azure reject >4); leaves unknown backends unbounded. (audit2 #8)
        limit = _max_stop_sequences(self.model)
        if limit is not None and caps.max_stop_sequences is None:
            caps = caps.model_copy(update={"max_stop_sequences": limit})
        # A route the operator opted in (ADR-0298) takes the breakpoint whatever the registry
        # knows of its name: the switch is the only source for an alias it has never heard of.
        if self.prompt_caching and not caps.supports_caching:
            caps = caps.model_copy(update={"supports_caching": True})
        # ADR-0366: a route the thinking switch reaches as written says so (ADR-0181), and says
        # whether its own body already carries the switch (a category's ``thinking``, the
        # operator's ``extra_body``), which is the operator's word. A server that refused the
        # switch by name has said it takes none.
        if (
            thinking_switch_verbatim(self.model, self.api_base)
            and THINKING_SWITCH_KEY not in self.rejected_request_fields
        ):
            caps = caps.model_copy(
                update={
                    "thinking_switch": True,
                    "thinking_configured": THINKING_SWITCH_KEY in self.extra_body,
                }
            )
        return caps


#: Raw deltas kept from each end of a stream for ``LiteLLMProvider.last_stream_sample``.
_STREAM_SAMPLE_EDGE = 3


def _stream_delta(chunk: Any) -> Any | None:
    """The first choice's delta object of a raw stream chunk, or ``None``."""
    choices = _get(chunk, "choices")
    if isinstance(choices, list | tuple) and choices:
        return _get(choices[0], "delta")
    return None


def _compact_delta(delta: Any, limit: int = 300) -> str:
    """A raw delta as a bounded JSON string — every field the backend sent, not just the
    ones the parser reads, so an unread channel shows up instead of vanishing."""
    try:
        if hasattr(delta, "model_dump"):
            dump = delta.model_dump(exclude_none=True)
        elif hasattr(delta, "__dict__"):
            dump = {k: v for k, v in vars(delta).items() if v is not None}
        else:
            dump = delta
        text = json.dumps(dump, default=str, ensure_ascii=False)
    except Exception:  # noqa: BLE001 — a sample is best-effort telemetry
        text = str(delta)
    return text if len(text) <= limit else text[:limit] + "…"


def _get(obj: Any, key: str) -> Any:
    """Read ``key`` from a dict or an attribute off an object.

    litellm returns pydantic-like response objects whose fields are attributes,
    but tests and some code paths pass plain dicts. This handles both.
    """
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)
