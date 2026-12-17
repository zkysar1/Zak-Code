"""ADR-0323: a provider on the Anthropic credit pool sends each request on its session's account.

These tests run the real :class:`LiteLLMProvider` and litellm's real HTTP stack against a loopback
stand-in for the provider's API that answers by the key it is sent, so what is asserted is what
went on the wire, not what a mock was called with: the key, the workspace header, the version
header, and the order of the requests.

What is pinned:

* a session is seated on the lowest-ranked account with a key, and every request carries that
  account's key and workspace;
* a credit refusal (a 400 that says the balance is too low, a 400 that says usage reached a spend
  limit the account's owner set, and a 402 ``billing_error``) moves the session to the next
  account, the call is re-issued there and succeeds, and the session STAYS there on later calls,
  buffered and streamed;
* when every account is spent the turn ends on ``QuotaExhausted`` naming the accounts and why, and
  no key appears in the text;
* a 429 stays on its account and keeps its ``retry-after``; a 5xx stays; a refused key (401 or
  403) marks the account invalid for the process and moves the session;
* two concurrent calls refused by the same account move the session once and both succeed;
* each successful call writes one ledger row whose token split matches the wire's usage, and a
  new session is seated off an account whose month total is at the steer-off line;
* a card-billed account serves only a ``prod`` run, and only under its monthly cap: a call booked
  past the cap keeps its session there, and a new session, in the same process or in a fresh one
  reading the same ledger, is refused before any request;
* a card-billed account is seated only while the month's ledger can be vouched for: not when its
  file cannot be read, when a row of it is not a booking, when a row could not be written or a call
  could not be booked, when a call was booked at zero for want of a price, when this process has
  not read the month's file, nor when no ledger is kept or its directory is the per-user default
  and not one named for sharing, nor when a directory named for sharing does not hold the ledger's
  marker file (it is not there, or its share is not mounted and an empty directory is left in its
  place); the pool makes only the per-user default. Neither a new session nor a move onto the
  account gets past that, a move being decided on the month's file as it is read when the refusal
  comes, and a promo account is held by none of it;
* a session seated on a card-billed account, at its start or by a move, is logged as a warning
  with the month's spend and the cap;
* a streamed call that had sent a first chunk and did not finish, because its reader stopped, the
  connection broke or the provider sent an error part way, is booked unpriced and holds a
  card-billed account, whether it had sent text or only thinking, and one that sent no chunk is
  not booked;
* a booking that fails is logged and holds the month for the process, and never replaces what
  ended the call, whether the call was buffered or a stream that ran to its end or was closed;
* the pool is off unless asked for, and never under ``hipaa_mode``, behind a gateway, or for a
  model the registry does not name.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import litellm
import pytest
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

from zakcode.config import Settings
from zakcode.messages import Message
from zakcode.providers.anthropic_pool import (
    DEFAULT_REGISTRY_PATH,
    LEDGER_MARKER,
    NO_MEMBER,
    AnthropicPoolRing,
    Pool,
    PoolEmpty,
    PoolLedger,
    PoolRuntime,
    RefusalFacts,
    load_registry,
    refusal_facts,
    reset_runtimes,
    ring_for,
)
from zakcode.providers.base import (
    ProviderError,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    StreamTextDelta,
    StreamThinkingDelta,
    StreamUsage,
)
from zakcode.providers.litellm_provider import LiteLLMProvider
from zakcode.providers.spend_gate import SpendGate, get_gate, reset_gate_for_tests
from zakcode.usage import Usage

_SPENT = (
    "Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing "
    "to upgrade or purchase credits."
)
# The 400 the API returns when usage reaches a spend limit the account's owner set: the page
# (https://platform.claude.com/docs/en/api/rate-limits, "Setting your own spend limit") documents
# the opening of the message in an organization form and a workspace form, and says the message
# states when access resumes. The sentence after the opening is the shared vectors' own.
_SPEND_LIMIT = (
    "You have reached your specified API usage limits. You will regain access on 2026-11-01 at "
    "00:00 UTC."
)
_WORKSPACE_SPEND_LIMIT = (
    "You have reached your specified workspace API usage limits. You will regain access on "
    "2026-11-01 at 00:00 UTC."
)
_ERRORS: dict[str, tuple[int, str, str]] = {
    # behaviour -> (status, Anthropic error type, message)
    "spent_400": (400, "invalid_request_error", _SPENT),
    "spent_402": (402, "billing_error", "Your account has a billing problem."),
    "spend_limit_400": (400, "invalid_request_error", _SPEND_LIMIT),
    "workspace_spend_limit_400": (400, "invalid_request_error", _WORKSPACE_SPEND_LIMIT),
    "revoked": (401, "authentication_error", "invalid x-api-key"),
    "forbidden": (403, "permission_error", "Your API key does not have permission to use this."),
    "throttled": (429, "rate_limit_error", "This request would exceed your rate limit."),
    "overloaded": (529, "overloaded_error", "Overloaded"),
}
_MODEL = "claude-haiku-5-5"
#: The instant every pool in these tests reads as now. A test that names a month's file and a pool
#: that reads it would straddle a UTC month end, by the milliseconds between them, were either to
#: read the real clock.
_NOW = datetime(2026, 11, 15, 12, 0, tzinfo=UTC)


@dataclass
class _Anthropic:
    """A loopback stand-in for the provider's API. ``answers`` maps a key to what it is told."""

    answers: dict[str, str]
    #: What each request carried, in arrival order.
    seen: list[dict[str, object]] = field(default_factory=list)
    #: Usage the "ok" answer reports for a key, when it is not the default.
    usage: dict[str, dict[str, int]] = field(default_factory=dict)
    base_url: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def keys_seen(self) -> list[object]:
        return [row["x-api-key"] for row in self.seen]


def _handler(server: _Anthropic) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802 - the http.server hook name
            body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
            key = self.headers.get("x-api-key", "")
            with server._lock:
                server.seen.append(
                    {
                        "x-api-key": key,
                        "anthropic-workspace-id": self.headers.get("anthropic-workspace-id"),
                        "anthropic-version": self.headers.get("anthropic-version"),
                        "stream": bool(body.get("stream")),
                        "path": self.path,
                    }
                )
            behaviour = server.answers.get(key, "revoked")
            if behaviour == "ok":
                self._ok(key, stream=bool(body.get("stream")))
            elif behaviour.startswith("cut:"):
                self._ok(key, stream=True, cut=int(behaviour.removeprefix("cut:")))
            elif behaviour.startswith("think"):
                # A stream that thinks before it answers; "think:N" is cut after its first N events.
                count = behaviour.partition(":")[2]
                self._ok(key, stream=True, cut=int(count) if count else None, thought=True)
            elif behaviour.startswith("fail:"):
                # A provider that gives up part way: its first N events, then an error event.
                self._ok(key, stream=True, fail=int(behaviour.removeprefix("fail:")))
            else:
                self._error(
                    *_ERRORS[behaviour], retry_after="7" if behaviour == "throttled" else None
                )

        def _send(
            self,
            status: int,
            payload: bytes,
            content_type: str,
            extra: dict[str, str],
            declared: int | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(payload) if declared is None else declared))
            for name, value in extra.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(payload)
            if declared is not None:
                self.close_connection = True  # the body is shorter than it said: end it there

        def _error(self, status: int, kind: str, message: str, retry_after: str | None) -> None:
            payload = json.dumps(
                {"type": "error", "error": {"type": kind, "message": message}}
            ).encode()
            extra = {"retry-after": retry_after} if retry_after else {}
            self._send(status, payload, "application/json", extra)

        def _ok(
            self,
            key: str,
            *,
            stream: bool,
            cut: int | None = None,
            thought: bool = False,
            fail: int | None = None,
        ) -> None:
            usage = {
                "input_tokens": 10,
                "output_tokens": 2,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                **server.usage.get(key, {}),
            }
            if not stream:
                message = {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": _MODEL,
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": usage,
                }
                self._send(200, json.dumps(message).encode(), "application/json", {})
                return
            start = {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": _MODEL,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {**usage, "output_tokens": 1},
                },
            }
            text_at = 1 if thought else 0  # the text block follows the thinking block, when any
            thinking: list[tuple[str, Any]] = []
            if thought:
                thinking = [
                    (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": {"type": "thinking", "thinking": ""},
                        },
                    ),
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "thinking_delta", "thinking": "weighing it"},
                        },
                    ),
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {"type": "signature_delta", "signature": "sig"},
                        },
                    ),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                ]
            events = [
                ("message_start", start),
                *thinking,
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": text_at,
                        "content_block": {"type": "text", "text": ""},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": text_at,
                        "delta": {"type": "text_delta", "text": "ok"},
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": text_at}),
                (
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                        "usage": {"output_tokens": usage["output_tokens"]},
                    },
                ),
                ("message_stop", {"type": "message_stop"}),
            ]

            def sse(items: list[tuple[str, Any]]) -> bytes:
                return "".join(
                    f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in items
                ).encode()

            if fail is not None:
                gave_up = {
                    "type": "error",
                    "error": {"type": "overloaded_error", "message": "Overloaded"},
                }
                events = [*events[:fail], ("error", gave_up)]
            payload = sse(events)
            if cut is None:
                self._send(200, payload, "text/event-stream", {})
            else:
                # The first `cut` events, under a length that promises them all.
                self._send(200, sse(events[:cut]), "text/event-stream", {}, declared=len(payload))

        def log_message(self, *args: object) -> None:
            pass

    return Handler


@pytest.fixture
def anthropic() -> Iterator[_Anthropic]:
    stub = _Anthropic(answers={})
    http = ThreadingHTTPServer(("127.0.0.1", 0), _handler(stub))
    stub.base_url = f"http://127.0.0.1:{http.server_address[1]}"
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield stub
    finally:
        http.shutdown()
        http.server_close()


@pytest.fixture(autouse=True)
def _fresh_runtimes(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Each test starts with no pool runtime and leaves no HTTP connection of litellm's behind.

    Each test runs on an event loop of its own, and litellm keeps clients, and the connections
    they pool, from one test to the next: a streamed call goes through one module-level client,
    and a buffered call's client is cached under the ``id`` of its loop. A later request then
    makes the pool close sockets an earlier, closed loop opened, and fails with "Event loop is
    closed" (measured: the first test to run after the pooled connections had idled out). A test
    gets a client of its own for the streamed path and drops what it cached for the buffered one.
    """
    cache = litellm.in_memory_llm_clients_cache
    before = set(cache.cache_dict)
    monkeypatch.setattr(
        litellm,
        "module_level_aclient",
        AsyncHTTPHandler(timeout=litellm.request_timeout, client_alias="pool test aclient"),
    )
    reset_runtimes()
    yield
    reset_runtimes()
    for key in [key for key in cache.cache_dict if key not in before]:
        cache._remove_key(key)


@pytest.fixture(autouse=True)
def _pool_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pool built without a clock of its own reads ``_NOW``, not the real one."""
    defaults = getattr(PoolRuntime.__init__, "__kwdefaults__", None)
    assert defaults is not None and "clock" in defaults
    monkeypatch.setitem(defaults, "clock", lambda: _NOW)


@pytest.fixture(autouse=True)
def _marked_tmp_path(tmp_path: Path) -> None:
    """Most ledger tests name the test's own directory, so it holds the marker an operator puts
    on a share."""
    (tmp_path / LEDGER_MARKER).touch()


@pytest.fixture
def accounts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three accounts hold keys and workspaces; no other slot does."""
    for slot in range(12):
        for kind in ("API_KEY", "WORKSPACE_ID", "ORG_ID"):
            monkeypatch.delenv(f"ANTHROPIC_ACCT_{slot:02d}_{kind}", raising=False)
    for slot in ("02", "03", "04"):
        monkeypatch.setenv(f"ANTHROPIC_ACCT_{slot}_API_KEY", f"key-{slot}")
        monkeypatch.setenv(f"ANTHROPIC_ACCT_{slot}_WORKSPACE_ID", f"wrkspc-{slot}")


def _registry(tmp_path: Path, base_url: str) -> Path:
    registry = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    registry["base_url"] = base_url
    path = tmp_path / "registry.json"
    path.write_text(json.dumps(registry), encoding="utf-8")
    return path


def _made(directory: Path) -> Path:
    """A directory the operator has made and marked, as a named ledger directory must be."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / LEDGER_MARKER).touch()
    return directory


def _provider(
    tmp_path: Path,
    stub: _Anthropic,
    *,
    pool: bool = True,
    ledger: str = "marked",
    **settings: object,
) -> LiteLLMProvider:
    """A provider whose named ledger directory is made and marked, made and not marked
    (``ledger="unmarked"``), or not made (``ledger="absent"``)."""
    values: dict[str, object] = {
        "default_model": f"anthropic/{_MODEL}",
        "anthropic_pool": pool,
        "anthropic_pool_registry": _registry(tmp_path, stub.base_url),
        "anthropic_pool_ledger_dir": tmp_path / "ledger",
    }
    values.update(settings)
    named = values["anthropic_pool_ledger_dir"]
    if isinstance(named, Path) and ledger != "absent":
        named.mkdir(parents=True, exist_ok=True)
        if ledger == "marked":
            _made(named)
    return LiteLLMProvider(Settings(**values), context_window=200_000)  # type: ignore[arg-type]


async def _text(provider: LiteLLMProvider, mode: str) -> str:
    messages = [Message.user("hi")]
    if mode == "buffered":
        return (await provider.acomplete(messages)).text
    parts: list[str] = []
    async for event in provider.astream(messages):
        if isinstance(event, StreamTextDelta):
            parts.append(event.text)
    return "".join(parts)


def _ledger_rows(directory: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(directory.glob("anthropic-pool-ledger-*.jsonl")):
        rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    return rows


MODES = pytest.mark.parametrize("mode", ["buffered", "streamed"])

_GOOD_ROW = json.dumps({"member": "acct-00", "est_usd": 1.0}) + "\n"
#: What a month's ledger may hold that is not a booking, by what is wrong with it.
_NOT_BOOKINGS = {
    "not json": "not json\n",
    "not an object": "[1, 2]\n",
    "a bare number": "7\n",
    "no member": json.dumps({"est_usd": 1.0}) + "\n",
    "no est_usd": json.dumps({"member": "acct-00"}) + "\n",
    "a member that is not a name": json.dumps({"member": 7, "est_usd": 1.0}) + "\n",
    "a spend that is not a number": json.dumps({"member": "acct-00", "est_usd": "lots"}) + "\n",
    "a spend written as a string of digits": json.dumps({"member": "acct-00", "est_usd": "5.0"})
    + "\n",
    "a spend that is true": '{"member": "acct-00", "est_usd": true}\n',
    "a member with no name": json.dumps({"member": "", "est_usd": 3.0}) + "\n",
    "a negative spend": json.dumps({"member": "acct-00", "est_usd": -50.0}) + "\n",
    "a spend that is NaN": '{"member": "acct-00", "est_usd": NaN}\n',
    "a spend that is infinite": '{"member": "acct-00", "est_usd": Infinity}\n',
    "a spend too large to be a number": '{"member": "acct-00", "est_usd": 1' + "0" * 400 + "}\n",
    "a line nested too deep to read": "[" * 100_000 + "\n",
}
_UNREADABLE = ("bytes that are not UTF-8", "a directory in the file's place")
_VOUCH = "card billing and the month's spend cannot be vouched for"
_UNREAD = "the month's ledger file has not been read by this process"
_UNWRITTEN = "a row could not be written to the ledger this month"


def _no_marker(directory: Path) -> str:
    return (
        f"the ledger directory named for sharing, {directory}, holds no "
        "anthropic-pool-ledger.marker (it is not there, its share is not mounted, or it was never "
        "made the ledger: make that file once, on the share)"
    )


_NOT_A_BOOKING = "a row of the month's ledger file is not a booking"
_UNPRICED = (
    "a call on this account was booked at zero because it could not be priced "
    "(for example its model has no price, or its stream ended before its usage came)"
)
_CREDIT_REFUSED = RefusalFacts(
    status=402, error_type="billing_error", message="credit balance is too low"
)
_KEY_REFUSED = RefusalFacts(
    status=401, error_type="authentication_error", message="invalid x-api-key"
)


def _runtime(
    ledger: PoolLedger | None, *slots: str, clock: Callable[[], datetime] | None = None
) -> PoolRuntime:
    """A pool runtime of its own, in which only these slots hold a key."""
    env = {f"ANTHROPIC_ACCT_{slot}_API_KEY": f"key-{slot}" for slot in slots}
    registry = load_registry(DEFAULT_REGISTRY_PATH)
    if clock is None:
        return PoolRuntime(registry, env=env, ledger=ledger)
    return PoolRuntime(registry, env=env, ledger=ledger, clock=clock)


def _prod_keys(monkeypatch: pytest.MonkeyPatch, *slots: str) -> None:
    """Only these slots hold a key, so that a prod run has no other account to be seated on."""
    for slot in range(12):
        monkeypatch.delenv(f"ANTHROPIC_ACCT_{slot:02d}_API_KEY", raising=False)
    for slot in slots:
        monkeypatch.setenv(f"ANTHROPIC_ACCT_{slot}_API_KEY", f"key-{slot}")


def _spoil(directory: Path, shape: str) -> Path:
    """Leave this month's ledger in a shape the pool cannot vouch for; return the file's path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"anthropic-pool-ledger-{_NOW:%Y-%m}.jsonl"
    path.unlink(missing_ok=True)
    if shape == _UNREADABLE[0]:
        path.write_bytes(b"\xff\xfe\n")
    elif shape == _UNREADABLE[1]:
        path.mkdir()
    else:
        path.write_text(_GOOD_ROW + _NOT_BOOKINGS[shape], encoding="utf-8")
    return path


@MODES
async def test_a_request_carries_the_seated_accounts_key_and_workspace(
    tmp_path: Path, anthropic: _Anthropic, accounts: None, mode: str
) -> None:
    anthropic.answers = {"key-02": "ok"}
    provider = _provider(tmp_path, anthropic)
    assert await _text(provider, mode) == "ok"
    assert anthropic.seen == [
        {
            "x-api-key": "key-02",
            "anthropic-workspace-id": "wrkspc-02",
            "anthropic-version": "2023-06-01",
            "stream": mode == "streamed",
            "path": "/v1/messages",
        }
    ]
    assert provider._ring is not None
    assert provider._ring.member == "acct-02"


@MODES
@pytest.mark.parametrize(
    "refusal", ["spent_400", "spent_402", "spend_limit_400", "workspace_spend_limit_400"]
)
async def test_a_credit_refusal_moves_the_session_once_and_it_stays(
    tmp_path: Path, anthropic: _Anthropic, accounts: None, mode: str, refusal: str
) -> None:
    anthropic.answers = {"key-02": refusal, "key-03": "ok", "key-04": "ok"}
    provider = _provider(tmp_path, anthropic)

    assert await _text(provider, mode) == "ok"
    assert anthropic.keys_seen() == ["key-02", "key-03"]
    assert provider._ring is not None
    assert provider._ring.member == "acct-03"

    # The next calls do not go back to the spent account, and do not move again.
    assert await _text(provider, mode) == "ok"
    assert await _text(provider, mode) == "ok"
    assert anthropic.keys_seen() == ["key-02", "key-03", "key-03", "key-03"]
    assert [row["anthropic-workspace-id"] for row in anthropic.seen] == [
        "wrkspc-02",
        "wrkspc-03",
        "wrkspc-03",
        "wrkspc-03",
    ]

    # The pool is shared by the process: a session that starts now skips the spent account.
    later = _provider(tmp_path, anthropic)
    assert await _text(later, mode) == "ok"
    assert anthropic.keys_seen()[-1] == "key-03"
    assert later._ring is not None
    assert later._ring.member == "acct-03"


@MODES
async def test_every_account_spent_ends_the_turn_naming_accounts_and_no_key(
    tmp_path: Path, anthropic: _Anthropic, accounts: None, mode: str
) -> None:
    anthropic.answers = {"key-02": "spent_400", "key-03": "spent_402", "key-04": "spent_400"}
    provider = _provider(tmp_path, anthropic)

    with pytest.raises(QuotaExhausted) as raised:
        await _text(provider, mode)

    # One refused call per account, then it stops: no loop.
    assert anthropic.keys_seen() == ["key-02", "key-03", "key-04"]
    text = str(raised.value)
    for account in ("acct-02", "acct-03", "acct-04"):
        assert account in text
    assert "out of credit until" in text
    for secret in ("key-02", "key-03", "key-04", "wrkspc"):
        assert secret not in text


@MODES
async def test_a_429_stays_on_its_account_and_keeps_its_retry_after(
    tmp_path: Path, anthropic: _Anthropic, accounts: None, mode: str
) -> None:
    anthropic.answers = {"key-02": "throttled", "key-03": "ok"}
    provider = _provider(tmp_path, anthropic)

    with pytest.raises(RateLimited) as raised:
        await _text(provider, mode)

    assert raised.value.retry_after == 7.0
    assert anthropic.keys_seen() == ["key-02"]
    assert provider._ring is not None
    assert provider._ring.member == "acct-02"


@MODES
async def test_a_529_stays_on_its_account(
    tmp_path: Path, anthropic: _Anthropic, accounts: None, mode: str
) -> None:
    anthropic.answers = {"key-02": "overloaded", "key-03": "ok"}
    provider = _provider(tmp_path, anthropic)

    with pytest.raises(ProviderUnavailable):
        await _text(provider, mode)

    assert anthropic.keys_seen() == ["key-02"]
    assert provider._ring is not None
    assert provider._ring.member == "acct-02"


@MODES
@pytest.mark.parametrize("refusal", ["revoked", "forbidden"])
async def test_a_refused_key_marks_the_account_invalid_and_moves_the_session(
    tmp_path: Path,
    anthropic: _Anthropic,
    accounts: None,
    mode: str,
    refusal: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    anthropic.answers = {"key-02": refusal, "key-03": "ok"}
    provider = _provider(tmp_path, anthropic)

    with caplog.at_level("ERROR", logger="zakcode.providers.anthropic_pool"):
        assert await _text(provider, mode) == "ok"

    assert anthropic.keys_seen() == ["key-02", "key-03"]
    alerts = [r.getMessage() for r in caplog.records if "ALERT" in r.getMessage()]
    assert len(alerts) == 1
    assert "acct-02" in alerts[0]
    assert "key-02" not in alerts[0]

    # Invalid until restart, for every session of the process.
    later = _provider(tmp_path, anthropic)
    assert await _text(later, mode) == "ok"
    assert anthropic.keys_seen() == ["key-02", "key-03", "key-03"]


async def test_two_concurrent_calls_refused_by_one_account_move_the_session_once(
    tmp_path: Path, anthropic: _Anthropic, accounts: None
) -> None:
    anthropic.answers = {"key-02": "spent_400", "key-03": "ok", "key-04": "ok"}
    provider = _provider(tmp_path, anthropic)

    first, second = await asyncio.gather(_text(provider, "buffered"), _text(provider, "buffered"))

    assert (first, second) == ("ok", "ok")
    keys = anthropic.keys_seen()
    assert keys.count("key-02") == 2  # each call was addressed to the account it started on
    assert keys.count("key-03") == 2  # and each re-issued on the one the session moved to
    assert "key-04" not in keys  # the second refusal did not move the session a second time
    assert provider._ring is not None
    assert provider._ring.member == "acct-03"


@MODES
async def test_each_call_writes_a_ledger_row_whose_split_matches_the_wire(
    tmp_path: Path, anthropic: _Anthropic, accounts: None, mode: str
) -> None:
    anthropic.answers = {"key-02": "ok"}
    anthropic.usage = {
        "key-02": {
            "input_tokens": 20,
            "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 50,
            "output_tokens": 7,
        }
    }
    provider = _provider(tmp_path, anthropic)
    assert await _text(provider, mode) == "ok"
    assert await _text(provider, mode) == "ok"

    rows = _ledger_rows(tmp_path / "ledger")
    assert len(rows) == 2
    for row in rows:
        assert row["member"] == "acct-02"
        assert row["model"] == _MODEL
        assert row["input_uncached"] == 20
        assert row["cache_read"] == 100
        assert row["cache_write"] == 50
        assert row["output"] == 7
        assert isinstance(row["est_usd"], float)
        assert 0 < row["est_usd"] < 0.01
        assert "unpriced" not in row
    month = _NOW.strftime("%Y-%m")
    assert (tmp_path / "ledger" / f"anthropic-pool-ledger-{month}.jsonl").is_file()


async def test_a_new_session_is_seated_off_an_account_at_the_steer_off_line(
    tmp_path: Path, anthropic: _Anthropic, accounts: None
) -> None:
    """The month's ledger total, written by any process, decides where a NEW session goes."""
    anthropic.answers = {"key-02": "ok", "key-03": "ok"}
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    now = _NOW
    row = {"member": "acct-02", "est_usd": 190.0}  # 95% of the 200 dollars of credit
    (ledger / f"anthropic-pool-ledger-{now:%Y-%m}.jsonl").write_text(
        json.dumps(row) + "\nnot json\n", encoding="utf-8"
    )

    provider = _provider(tmp_path, anthropic)
    assert await _text(provider, "buffered") == "ok"

    assert anthropic.keys_seen() == ["key-03"]


async def test_no_key_at_all_ends_the_turn_before_any_request(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch
) -> None:
    for slot in range(12):
        monkeypatch.delenv(f"ANTHROPIC_ACCT_{slot:02d}_API_KEY", raising=False)
    provider = _provider(tmp_path, anthropic)

    with pytest.raises(QuotaExhausted) as raised:
        await _text(provider, "buffered")

    assert anthropic.seen == []
    assert "no key in the environment (slot 02)" in str(raised.value)


@pytest.mark.parametrize("use", ["dev", "test", "demo"])
async def test_a_run_that_is_not_prod_is_never_seated_on_the_card_account(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch, use: str
) -> None:
    """With the card-billed account's key the only key present, a run of any other use is refused
    before any request, and the refusal names the account's use, not its cap."""
    for slot in range(12):
        monkeypatch.delenv(f"ANTHROPIC_ACCT_{slot:02d}_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_ACCT_00_API_KEY", "key-00")
    anthropic.answers = {"key-00": "ok"}
    provider = _provider(tmp_path, anthropic, anthropic_pool_use=use)

    with pytest.raises(QuotaExhausted) as raised:
        await _text(provider, "buffered")

    assert anthropic.seen == []
    assert f"acct-00 (slot 00): not for use '{use}'" in str(raised.value)


async def test_a_prod_run_finds_no_account_until_the_card_account_has_a_cap(
    tmp_path: Path, anthropic: _Anthropic, accounts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_ACCT_00_API_KEY", "key-00")
    uncapped = json.loads(_registry(tmp_path, anthropic.base_url).read_text(encoding="utf-8"))
    for member in uncapped["members"]:
        if member["id"] == "acct-00":
            member["monthly_cap_usd"] = None
    uncapped_path = tmp_path / "uncapped-registry.json"
    uncapped_path.write_text(json.dumps(uncapped), encoding="utf-8")
    provider = _provider(
        tmp_path, anthropic, anthropic_pool_use="prod", anthropic_pool_registry=uncapped_path
    )

    with pytest.raises(QuotaExhausted) as raised:
        await _text(provider, "buffered")

    assert anthropic.seen == []
    assert "acct-00 (slot 00): card billing with no monthly cap set" in str(raised.value)

    # The shared registry gives the card account a monthly cap, so the same prod run now
    # reaches it (no prod promo member holds a key here).
    reset_runtimes()
    anthropic.answers = {"key-00": "ok"}
    capped = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    assert await _text(capped, "buffered") == "ok"
    assert anthropic.keys_seen() == ["key-00"]


async def test_a_prod_run_is_not_seated_on_the_card_account_at_its_monthly_cap(
    tmp_path: Path, anthropic: _Anthropic, accounts: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The month's spend the cap is checked against is read from the ledger, which any run sharing
    the directory may have written: one dollar under the cap a prod run reaches the card account,
    at the cap the run is refused before any request."""
    monkeypatch.setenv("ANTHROPIC_ACCT_00_API_KEY", "key-00")
    anthropic.answers = {"key-00": "ok"}
    cap = next(
        member["monthly_cap_usd"]
        for member in json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))["members"]
        if member["id"] == "acct-00"
    )
    assert isinstance(cap, (int, float))
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    month = ledger / f"anthropic-pool-ledger-{_NOW:%Y-%m}.jsonl"

    just_under = json.dumps({"member": "acct-00", "est_usd": cap - 1}) + "\n"
    month.write_text(just_under, encoding="utf-8")
    under = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    assert await _text(under, "buffered") == "ok"
    assert anthropic.keys_seen() == ["key-00"]

    reset_runtimes()
    anthropic.seen.clear()
    month.write_text(json.dumps({"member": "acct-00", "est_usd": cap}) + "\n", encoding="utf-8")
    at_cap = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    with pytest.raises(QuotaExhausted) as raised:
        await _text(at_cap, "buffered")

    assert anthropic.seen == []
    assert "acct-00 (slot 00): card billing at its monthly cap" in str(raised.value)


@MODES
async def test_a_call_booked_past_the_cap_keeps_its_session_and_refuses_new_ones(
    tmp_path: Path,
    anthropic: _Anthropic,
    accounts: None,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """The cap binds on what the pool books after a call is answered, not only on a row a test
    wrote: the session that made the call keeps the card account past the cap, and a new session
    is refused before any request, in this process and in a fresh one that knows only what the
    ledger holds."""
    monkeypatch.setenv("ANTHROPIC_ACCT_00_API_KEY", "key-00")
    anthropic.answers = {"key-00": "ok"}
    # Priced far past the cap at any plausible rate; the ledger row below proves it was.
    anthropic.usage = {"key-00": {"output_tokens": 1_000_000_000}}
    cap = next(
        member["monthly_cap_usd"]
        for member in json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))["members"]
        if member["id"] == "acct-00"
    )
    assert isinstance(cap, (int, float))

    seated = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    assert await _text(seated, mode) == "ok"
    rows = _ledger_rows(tmp_path / "ledger")
    assert [row["member"] for row in rows] == ["acct-00"]
    booked = rows[0]["est_usd"]
    assert isinstance(booked, float)
    assert booked >= cap

    # The seat is not checked again, so the session that carried the spend past the cap stays.
    assert await _text(seated, mode) == "ok"
    assert anthropic.keys_seen() == ["key-00", "key-00"]

    # A new session in this process is refused...
    in_process = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    with pytest.raises(QuotaExhausted) as raised:
        await _text(in_process, mode)
    assert "acct-00 (slot 00): card billing at its monthly cap" in str(raised.value)

    # ...and so is one in a fresh process, which knows only what the ledger holds.
    reset_runtimes()
    fresh = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    with pytest.raises(QuotaExhausted) as raised:
        await _text(fresh, mode)
    assert "acct-00 (slot 00): card billing at its monthly cap" in str(raised.value)
    assert anthropic.keys_seen() == ["key-00", "key-00"]


@pytest.mark.parametrize("shape", _NOT_BOOKINGS)
def test_a_row_that_is_not_a_booking_counts_for_nothing_and_the_month_is_not_vouched_for(
    tmp_path: Path, shape: str
) -> None:
    ledger = PoolLedger(tmp_path)
    now = _NOW
    path = _spoil(tmp_path, shape)

    assert ledger.month_totals(now) == {"acct-00": 1.0}
    assert ledger.hold("acct-00", now) == "a row of the month's ledger file is not a booking"

    # The verdict is that of the last read: with only bookings in the file it is vouched for again.
    path.write_text(_GOOD_ROW, encoding="utf-8")
    assert ledger.month_totals(now) == {"acct-00": 1.0}
    assert ledger.hold("acct-00", now) is None


@pytest.mark.parametrize("shape", _UNREADABLE)
def test_a_ledger_file_that_cannot_be_read_counts_for_nothing_and_is_not_vouched_for(
    tmp_path: Path, shape: str
) -> None:
    ledger = PoolLedger(tmp_path)
    now = _NOW
    _spoil(tmp_path, shape)

    assert ledger.month_totals(now) == {}
    assert ledger.hold("acct-00", now) == "the month's ledger file cannot be read"


def test_a_month_with_no_file_yet_and_a_month_of_bookings_are_vouched_for(tmp_path: Path) -> None:
    """A card-only deployment books its first call of a month on a month with no file, so no file
    is not a reason to refuse: nothing has been booked and nothing is missing. A blank line is not
    a row."""
    ledger = PoolLedger(tmp_path)
    now = _NOW
    assert ledger.month_totals(now) == {}
    assert ledger.hold("acct-00", now) is None

    ledger.path_for(now).write_text(_GOOD_ROW + "\n  \n" + _GOOD_ROW, encoding="utf-8")
    assert ledger.month_totals(now) == {"acct-00": 2.0}
    assert ledger.hold("acct-00", now) is None


def test_a_directory_named_for_sharing_that_is_not_there_does_not_vouch_and_is_not_made(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A path that was mistyped, or a share that is not mounted under a directory made inside it,
    leaves no directory. The first booking used to make one, and the ledger in it vouched for a
    month that held none of what the other runs had booked."""
    now = _NOW
    directory = tmp_path / "share" / "ledger"
    ledger = PoolLedger(directory)
    assert ledger.month_totals(now) == {}
    assert ledger.hold("acct-00", now) == _no_marker(directory)

    with caplog.at_level("WARNING", logger="zakcode.providers.anthropic_pool"):
        ledger.append({"member": "acct-06", "est_usd": 1.0}, now)
    assert not (tmp_path / "share").exists()  # the pool made nothing
    assert ledger.hold("acct-00", now) == _UNWRITTEN  # the row it could not write comes first
    assert len([r for r in caplog.records if "was not written" in r.getMessage()]) == 1

    # A process that starts once the operator has made and marked the directory vouches for it.
    fresh = PoolLedger(_made(directory))
    assert fresh.hold("acct-00", now) == _UNREAD
    assert fresh.month_totals(now) == {}
    assert fresh.hold("acct-00", now) is None


def test_an_empty_directory_where_a_share_was_does_not_vouch_and_takes_no_row(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A share that is not mounted leaves an empty directory at its mount point, and an empty
    directory is also what a new ledger looks like: only the marker the share holds tells them
    apart. The row that would have gone to the local disk is a row the share does not have."""
    now = _NOW
    left_behind = tmp_path / "mount point"
    left_behind.mkdir()
    ledger = PoolLedger(left_behind)
    assert ledger.month_totals(now) == {}
    assert ledger.hold("acct-00", now) == _no_marker(left_behind)

    with caplog.at_level("WARNING", logger="zakcode.providers.anthropic_pool"):
        ledger.append({"member": "acct-06", "est_usd": 1.0}, now)
    assert list(left_behind.iterdir()) == []  # nothing was written to the local disk
    assert ledger.hold("acct-00", now) == _UNWRITTEN
    assert len([r for r in caplog.records if "was not written" in r.getMessage()]) == 1

    # The same path with its share mounted holds the marker, and vouches.
    (left_behind / LEDGER_MARKER).touch()
    mounted = PoolLedger(left_behind)
    mounted.month_totals(now)
    assert mounted.hold("acct-00", now) is None


def test_a_directory_marked_after_a_read_found_it_unmarked_vouches_at_the_next_read(
    tmp_path: Path,
) -> None:
    """The verdict is that of the last read, as it is for a file that was bad and is clean again."""
    now = _NOW
    ledger = PoolLedger(tmp_path / "ledger")
    ledger.month_totals(now)
    assert ledger.hold("acct-00", now) == _no_marker(tmp_path / "ledger")

    _made(tmp_path / "ledger")
    ledger.month_totals(now)
    assert ledger.hold("acct-00", now) is None


@pytest.mark.parametrize(
    "kind",
    ["a file in its place", "a name the system refuses", "a marker that is a directory"],
)
def test_a_named_directory_that_cannot_hold_the_marker_file_does_not_vouch(
    tmp_path: Path, kind: str
) -> None:
    """The marker is named first among the causes: a file in the directory's place would otherwise
    read as a month's file that cannot be read."""
    named = tmp_path / "a\0b"
    if kind == "a file in its place":
        named = tmp_path / "in the way"
        named.write_text("a file where the ledger's directory should be", encoding="utf-8")
    elif kind == "a marker that is a directory":
        named = tmp_path / "ledger"
        (named / LEDGER_MARKER).mkdir(parents=True)
    ledger = PoolLedger(named)

    assert ledger.month_totals(_NOW) == {}
    assert ledger.hold("acct-00", _NOW) == _no_marker(named)


def test_the_marker_is_named_before_a_row_that_is_not_a_booking(tmp_path: Path) -> None:
    directory = tmp_path / "ledger"
    directory.mkdir()
    ledger = PoolLedger(directory)
    ledger.path_for(_NOW).write_text(_GOOD_ROW + "not json\n", encoding="utf-8")

    assert ledger.month_totals(_NOW) == {"acct-00": 1.0}
    assert ledger.hold("acct-00", _NOW) == _no_marker(directory)


@pytest.mark.parametrize(
    "share",
    ["goes, with no file", "goes, over a month file left underneath", "comes"],
)
def test_a_share_that_goes_or_comes_while_the_file_is_read_does_not_vouch(
    tmp_path: Path, share: str
) -> None:
    """The directory is looked at before the read and again after it: a share that goes or comes
    in between would otherwise leave a new month, or a file that is not the share's, trusted."""

    class _Moves(PoolLedger):
        def path_for(self, moment: datetime) -> Path:
            marker = self.directory / LEDGER_MARKER
            if share == "comes":
                marker.touch()
            else:
                marker.unlink(missing_ok=True)
            return super().path_for(moment)

    directory = tmp_path / "ledger"
    directory.mkdir()
    if share != "comes":
        (directory / LEDGER_MARKER).touch()
    if share != "goes, with no file":
        PoolLedger(directory).path_for(_NOW).write_text(_GOOD_ROW, encoding="utf-8")
    ledger = _Moves(directory)

    ledger.month_totals(_NOW)
    assert ledger.hold("acct-00", _NOW) == _no_marker(directory)


def test_a_share_that_goes_while_a_row_is_written_loses_the_row(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The marker is there before the write and gone after it: the row landed where the share's
    month does not have it, so it counts as a row that could not be written."""

    class _Goes(PoolLedger):
        def path_for(self, moment: datetime) -> Path:
            (self.directory / LEDGER_MARKER).unlink(missing_ok=True)
            return super().path_for(moment)

    ledger = _Goes(tmp_path)  # the test's own directory, which holds the marker
    with caplog.at_level("WARNING", logger="zakcode.providers.anthropic_pool"):
        ledger.append({"member": "acct-00", "est_usd": 1.0}, _NOW)

    assert ledger.hold("acct-00", _NOW) == _UNWRITTEN
    assert len([r for r in caplog.records if "was not written" in r.getMessage()]) == 1


def test_the_per_user_default_directory_is_the_one_the_pool_makes(tmp_path: Path) -> None:
    ledger = PoolLedger(tmp_path / "home" / "anthropic-pool", shared=False)
    ledger.append({"member": "acct-06", "est_usd": 1.0}, _NOW)

    assert ledger.path_for(_NOW).is_file()
    assert ledger.hold("acct-06", _NOW) == _UNSHARED


def test_a_month_whose_file_this_process_has_not_read_does_not_vouch(tmp_path: Path) -> None:
    """What a process counted itself is a floor: the file may hold what other runs booked."""
    ledger = PoolLedger(tmp_path)
    now = _NOW
    assert ledger.hold("acct-00", now) == _UNREAD

    ledger.month_totals(now)
    assert ledger.hold("acct-00", now) is None
    # The read was of this month's file, not of the next month's.
    assert ledger.hold("acct-00", now + timedelta(days=45)) == _UNREAD


def test_the_reason_a_month_is_not_vouched_for_is_the_first_cause_that_holds(
    tmp_path: Path,
) -> None:
    now = _NOW
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where the ledger's directory should be", encoding="utf-8")
    # Nothing can be read or written here, and an unpriced call is booked on top of that.
    ledger = PoolLedger(blocker / "ledger", shared=False)
    ledger.append({"member": "acct-00", "est_usd": 0.0, "unpriced": True}, now)
    ledger.month_totals(now)
    assert ledger.hold("acct-00", now) == _UNSHARED  # the directory outranks the rest
    ledger.shared = True
    assert ledger.hold("acct-00", now) == _UNWRITTEN  # a lost row outranks a bad file and a price

    # A bad row outranks an unpriced call in the same file.
    other = PoolLedger(_made(tmp_path / "other"))
    other.path_for(now).write_text(
        '{"member": "acct-00", "est_usd": 0.0, "unpriced": true}\nnot json\n', encoding="utf-8"
    )
    other.month_totals(now)
    assert other.hold("acct-00", now) == _NOT_A_BOOKING

    # A call booked unpriced is named before a month that has not been read, which is what the
    # other accounts are held for.
    unread = PoolLedger(_made(tmp_path / "unread"))
    unread.append({"member": "acct-00", "est_usd": 0.0, "unpriced": True}, now)
    assert unread.hold("acct-00", now) == _UNPRICED
    assert unread.hold("acct-06", now) == _UNREAD


def test_a_card_account_at_its_cap_is_refused_for_the_vouching_when_that_fails_too() -> None:
    """The vouching is checked before the cap, as the refusal's text is read by an operator who has
    to put the ledger right and not raise a cap."""
    now = _NOW
    pool = Pool(
        load_registry(DEFAULT_REGISTRY_PATH),
        {"00"},
        {},
        now,
        card_hold=lambda _member, _at: "no ledger",
    )
    pool.add_spend("acct-00", 500.0, now)

    assert f"acct-00 (slot 00): {_VOUCH}: no ledger" in pool.unavailable(
        "prod", now, new_session=True
    )


def test_a_call_booked_at_zero_for_want_of_a_price_holds_that_account_for_the_month(
    tmp_path: Path,
) -> None:
    ledger = PoolLedger(tmp_path)
    now = _NOW
    ledger.month_totals(now)  # a seating reads the month before the call is made and booked
    ledger.append({"member": "acct-00", "est_usd": 0.0, "unpriced": True}, now)

    assert ledger.hold("acct-00", now) == _UNPRICED
    assert ledger.hold("acct-06", now) is None

    # A process that knows only the file reaches the same verdict once it has read the month.
    other = PoolLedger(tmp_path)
    assert other.hold("acct-00", now) == _UNREAD
    assert other.month_totals(now) == {"acct-00": 0.0}
    assert other.hold("acct-00", now) == _UNPRICED
    assert other.hold("acct-06", now) is None

    # The next month starts clean, once it has been read.
    later = now + timedelta(days=45)
    ledger.month_totals(later)
    assert ledger.hold("acct-00", later) is None


def test_a_row_that_could_not_be_written_holds_the_month_whatever_is_written_after(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The row is not tried again, so the file stays short of it: a later write that lands does
    not bring the month back."""
    ledger = PoolLedger(_made(tmp_path / "ledger"))
    now = _NOW
    ledger.path_for(now).mkdir()  # the disk refuses every row of the month

    with caplog.at_level("WARNING", logger="zakcode.providers.anthropic_pool"):
        ledger.append({"member": "acct-06", "est_usd": 1.0}, now)
        ledger.append({"member": "acct-06", "est_usd": 1.0}, now)
    said = [r.getMessage() for r in caplog.records if "was not written" in r.getMessage()]
    assert len(said) == 1
    assert "no new session is seated on a card-billed account this month" in said[0]
    assert ledger.hold("acct-00", now) == "a row could not be written to the ledger this month"

    ledger.path_for(now).rmdir()  # the disk takes rows again
    ledger.append({"member": "acct-06", "est_usd": 1.0}, now)
    assert ledger.path_for(now).is_file()  # this row landed
    assert ledger.hold("acct-00", now) == "a row could not be written to the ledger this month"
    later = now + timedelta(days=45)
    ledger.month_totals(later)
    assert ledger.hold("acct-00", later) is None


@pytest.mark.parametrize(
    ("directory", "row"),
    [
        ("ledger", {"member": "acct-06", "est_usd": 1.0, "session": {1, 2}}),
        ("a\0b", {"member": "acct-06", "est_usd": 1.0}),
    ],
    ids=["a row that cannot be turned into a line", "a directory name the system refuses"],
)
def test_a_row_lost_for_any_reason_holds_the_month(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, directory: str, row: dict[str, Any]
) -> None:
    """A disk that refuses the row is the usual way to lose one, not the only way: the call was
    counted and billed, and a raise out of the write would leave the month short of it and not
    held."""

    class _AsIfMarked(PoolLedger):
        def _unmarked(self) -> str | None:
            return None  # so a name that can hold no marker still reaches the file calls

    ledger = _AsIfMarked(tmp_path / directory)

    with caplog.at_level("WARNING", logger="zakcode.providers.anthropic_pool"):
        ledger.append(row, _NOW)  # does not raise

    assert ledger.hold("acct-00", _NOW) == _UNWRITTEN
    assert len([r for r in caplog.records if "was not written" in r.getMessage()]) == 1


@pytest.mark.parametrize(
    "vouches", [True, False], ids=["a month that vouches", "a month that does not"]
)
def test_a_move_after_a_month_rolled_reads_the_new_months_file(
    tmp_path: Path, vouches: bool
) -> None:
    """A session outlives its month and is moved on the first day of the next, before any seating
    has read that month's file. The card's figure is what other runs have booked there, and not
    what this process counted since midnight."""
    at = {"now": datetime(2026, 11, 30, 23, 0, tzinfo=UTC)}
    runtime = _runtime(PoolLedger(tmp_path), "06", "00", clock=lambda: at["now"])
    ring = AnthropicPoolRing(runtime, "prod")
    assert ring.apply({}) == "acct-06"
    december = tmp_path / "anthropic-pool-ledger-2026-12.jsonl"
    december.write_text(_GOOD_ROW if vouches else _GOOD_ROW + "not json\n", encoding="utf-8")
    at["now"] = datetime(2026, 12, 1, 0, 5, tzinfo=UTC)

    decision = runtime.answer(ring, "acct-06", _CREDIT_REFUSED, None)

    assert decision is not None
    assert decision.member == ("acct-00" if vouches else NO_MEMBER)


@pytest.mark.parametrize(
    "refusal", [_CREDIT_REFUSED, _KEY_REFUSED], ids=["a credit refusal", "a refused key"]
)
@pytest.mark.parametrize(
    ("written_since", "moves"),
    [
        ("", True),
        (json.dumps({"member": "acct-00", "est_usd": 500.0}) + "\n", False),
        ("not json\n", False),
    ],
    ids=[
        "nothing was written since",
        "another run booked the card past its cap",
        "the file went bad",
    ],
)
def test_a_move_goes_by_the_month_as_it_is_when_the_refusal_comes(
    tmp_path: Path, refusal: RefusalFacts, written_since: str, moves: bool
) -> None:
    """A session can be hours old when its account refuses it, and the card's figure and the
    file's verdict at its seating are then stale. A new session at that moment would be seated by
    the file as it is, and so is a move."""
    ledger = PoolLedger(tmp_path)
    runtime = _runtime(ledger, "06", "00")
    ring = AnthropicPoolRing(runtime, "prod")
    assert ring.apply({}) == "acct-06"
    if written_since:
        ledger.path_for(_NOW).write_text(written_since, encoding="utf-8")

    decision = runtime.answer(ring, "acct-06", refusal, None)

    assert decision is not None
    assert decision.member == ("acct-00" if moves else NO_MEMBER)


class _WatchedLedger(PoolLedger):
    """A ledger that notes, as each row is written, whether another thread could take the pool's
    lock."""

    def __init__(self, directory: Path) -> None:
        super().__init__(directory)
        self.runtime: PoolRuntime | None = None
        self.lock_was_free: list[bool] = []

    def append(self, row: Mapping[str, Any], moment: datetime) -> None:
        assert self.runtime is not None
        lock = self.runtime.pool.lock
        free: list[bool] = []

        def probe() -> None:
            got = lock.acquire(blocking=False)
            if got:
                lock.release()
            free.append(got)

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join()
        self.lock_was_free.append(free[0])
        super().append(row, moment)


def test_a_call_is_booked_and_its_row_written_before_another_session_can_be_seated(
    tmp_path: Path,
) -> None:
    """A session seated between a call's booking and its row would be seated on a card account
    that the call, if it was booked unpriced, or the row, if it could not be written, should have
    held."""
    ledger = _WatchedLedger(tmp_path)
    runtime = _runtime(ledger, "00")
    ledger.runtime = runtime
    ring = AnthropicPoolRing(runtime, "prod")
    assert ring.apply({}) == "acct-00"

    unpriced = Usage(prompt_tokens=10, cost_unpriced=True)
    ring.on_success(unpriced, "claude-haiku-5-5", used="acct-00")

    assert ledger.lock_was_free == [False]


def test_a_runtime_that_keeps_no_ledger_never_seats_the_card_account() -> None:
    with pytest.raises(PoolEmpty) as raised:
        AnthropicPoolRing(_runtime(None, "00"), "prod").apply({})
    assert f"acct-00 (slot 00): {_VOUCH}: no ledger is kept" in str(raised.value)

    # A promo account's limit is the provider's, so it does not wait on a ledger.
    call: dict[str, Any] = {}
    assert AnthropicPoolRing(_runtime(None, "06"), "prod").apply(call) == "acct-06"
    assert call["api_key"] == "key-06"


@pytest.mark.parametrize(
    "usage",
    [
        Usage(prompt_tokens=10, cost_unpriced=True),
        Usage(prompt_tokens=10, cost_usd=5.0, cost_unpriced=True),
        Usage(),
        Usage(prompt_tokens=5),
        Usage(completion_tokens=5),
        Usage(total_tokens=5),
    ],
    ids=[
        "a model with no price",
        "a figure the provider says is not a price",
        "an answer that reports no usage",
        "prompt tokens and a cost of zero",
        "completion tokens and a cost of zero",
        "a total of tokens and a cost of zero",
    ],
)
def test_a_call_that_could_not_be_priced_is_booked_at_zero_and_holds_the_card_account(
    tmp_path: Path, usage: Usage
) -> None:
    """A price is a finite number above zero. No call on a pool account is free, so a call that
    came to zero was not priced, whatever token counts it carried."""
    runtime = _runtime(PoolLedger(tmp_path), "00")
    ring = AnthropicPoolRing(runtime, "prod")
    assert ring.apply({}) == "acct-00"

    ring.on_success(usage, "claude-haiku-5-5", used="acct-00")

    [row] = _ledger_rows(tmp_path)
    assert (row["member"], row["est_usd"], row["unpriced"]) == ("acct-00", 0.0, True)
    # The session that made the call keeps its seat, as one that carried a call past the cap does.
    assert ring.apply({}) == "acct-00"
    # A new session is refused, here and in a process that knows only the file.
    for newcomer in (runtime, _runtime(PoolLedger(tmp_path), "00")):
        with pytest.raises(PoolEmpty) as raised:
            AnthropicPoolRing(newcomer, "prod").apply({})
        assert f"acct-00 (slot 00): {_VOUCH}: {_UNPRICED}" in str(raised.value)


@pytest.mark.parametrize(
    "cost",
    [math.nan, math.inf, -1.0, -0.0],
    ids=["NaN", "infinite", "negative", "negative zero"],
)
def test_a_cost_that_is_not_a_number_of_dollars_is_booked_unpriced_and_never_counted(
    tmp_path: Path, cost: float
) -> None:
    """A NaN counted into the month would make the account's figure NaN, which is not at or over
    any cap, and a move onto the card would then ignore what it had spent."""
    runtime = _runtime(PoolLedger(tmp_path), "06", "00")
    ring = AnthropicPoolRing(runtime, "prod")
    assert ring.apply({}) == "acct-06"
    shape = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
    ring.on_success(Usage(**shape, cost_usd=200.0), "claude-haiku-5-5", used="acct-00")  # type: ignore[arg-type]
    ring.on_success(Usage(**shape, cost_usd=cost), "claude-haiku-5-5", used="acct-00")  # type: ignore[arg-type]

    assert runtime.pool.get_member_state("acct-00")["spend_mtd"] == 200.0
    first, second = _ledger_rows(tmp_path)
    assert "unpriced" not in first
    assert (second["est_usd"], second["unpriced"]) == (0.0, True)
    decision = runtime.answer(ring, "acct-06", _CREDIT_REFUSED, None)
    assert decision is not None and decision.member == NO_MEMBER


def test_a_call_that_could_not_be_booked_is_said_so_and_holds_the_month(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The call was made and billed, so a booking that fails does not fail it. What it cost is not
    in the month's figure, so the month is held, as it is for a row that could not be written."""
    ledger = PoolLedger(tmp_path)
    runtime = _runtime(ledger, "06", "00")
    ring = AnthropicPoolRing(runtime, "prod")
    assert ring.apply({}) == "acct-06"

    def fails(*args: object) -> None:
        raise RuntimeError("add_spend failed")

    monkeypatch.setattr(runtime.pool, "add_spend", fails)
    priced = Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12, cost_usd=0.001)
    with caplog.at_level("ERROR", logger="zakcode.providers.anthropic_pool"):
        ring.on_success(priced, "claude-haiku-5-5", used="acct-06")

    said = [r.getMessage() for r in caplog.records if "could not be booked" in r.getMessage()]
    assert len(said) == 1 and "acct-06" in said[0]
    assert _ledger_rows(tmp_path) == []
    # The card is withheld from this process, and a promo account goes on serving.
    with pytest.raises(PoolEmpty) as raised:
        AnthropicPoolRing(_runtime(ledger, "00"), "prod").apply({})
    assert f"acct-00 (slot 00): {_VOUCH}: {_UNWRITTEN}" in str(raised.value)
    assert AnthropicPoolRing(runtime, "prod").apply({}) == "acct-06"


@pytest.mark.parametrize("ending", ["it runs to its end", "its reader stops at the first text"])
async def test_a_stream_whose_booking_fails_ends_as_it_would_have_and_holds_the_month(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """A booking that fails in the stream's cleanup replaces nothing: the reader gets the answer it
    would have, or closes the stream as it meant to, and the month is held."""
    _prod_keys(monkeypatch, "00")
    anthropic.answers = {"key-00": "ok"}
    seated = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    assert seated._ring is not None

    def fails(*args: object) -> None:
        raise RuntimeError("add_spend failed")

    monkeypatch.setattr(seated._ring._runtime.pool, "add_spend", fails)
    if ending == "it runs to its end":
        assert await _text(seated, "streamed") == "ok"
    else:
        await _stop_at_the_first(seated, StreamTextDelta)

    sent = anthropic.keys_seen()
    later = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    with pytest.raises(QuotaExhausted) as raised:
        await _text(later, "buffered")
    assert f"acct-00 (slot 00): {_VOUCH}: {_UNWRITTEN}" in str(raised.value)
    assert anthropic.keys_seen() == sent


def test_a_priced_call_leaves_the_card_account_available_to_new_sessions(tmp_path: Path) -> None:
    runtime = _runtime(PoolLedger(tmp_path), "00")
    ring = AnthropicPoolRing(runtime, "prod")
    assert ring.apply({}) == "acct-00"

    priced = Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12, cost_usd=0.001)
    ring.on_success(priced, "claude-haiku-5-5", used="acct-00")

    [row] = _ledger_rows(tmp_path)
    assert (row["est_usd"], "unpriced" in row) == (0.001, False)
    for newcomer in (runtime, _runtime(PoolLedger(tmp_path), "00")):
        assert AnthropicPoolRing(newcomer, "prod").apply({}) == "acct-00"


@pytest.mark.parametrize(
    "shape", ["not json", "a negative spend", "a spend that is NaN", *_UNREADABLE]
)
async def test_the_card_account_is_withheld_while_the_month_cannot_be_vouched_for(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    """The run that reaches the card account on a ledger of bookings is refused before any request
    on one the pool cannot vouch for, and the refusal says why."""
    _prod_keys(monkeypatch, "00")
    anthropic.answers = {"key-00": "ok"}
    clean = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    assert await _text(clean, "buffered") == "ok"
    assert anthropic.keys_seen() == ["key-00"]

    _spoil(tmp_path / "ledger", shape)
    reset_runtimes()
    spoiled = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    with pytest.raises(QuotaExhausted) as raised:
        await _text(spoiled, "buffered")

    assert anthropic.keys_seen() == ["key-00"]
    assert f"acct-00 (slot 00): {_VOUCH}" in str(raised.value)


@pytest.mark.parametrize("shape", ["not json", *_UNREADABLE])
async def test_a_month_nobody_can_vouch_for_does_not_stop_a_promo_account(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    """A promo account's limit is the provider's, so a ledger that cannot be read, which used to
    fail the seating of every account with an exception, holds no account but the card's."""
    _prod_keys(monkeypatch, "06")
    anthropic.answers = {"key-06": "ok"}
    _spoil(tmp_path / "ledger", shape)
    provider = _provider(tmp_path, anthropic, anthropic_pool_use="prod")

    assert await _text(provider, "buffered") == "ok"
    assert anthropic.keys_seen() == ["key-06"]


async def test_a_session_whose_account_is_spent_moves_onto_the_card_account_when_it_is_vouched_for(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch
) -> None:
    _prod_keys(monkeypatch, "06", "00")
    anthropic.answers = {"key-06": "spent_400", "key-00": "ok"}
    provider = _provider(tmp_path, anthropic, anthropic_pool_use="prod")

    assert await _text(provider, "buffered") == "ok"
    assert anthropic.keys_seen() == ["key-06", "key-00"]


async def test_a_session_whose_account_is_spent_is_not_moved_onto_the_card_account_unvouched(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The move is checked as a seating is: the same refusal that sends the session to the card
    account on a ledger of bookings ends the turn on one the pool cannot vouch for."""
    _prod_keys(monkeypatch, "06", "00")
    anthropic.answers = {"key-06": "spent_400", "key-00": "ok"}
    _spoil(tmp_path / "ledger", "not json")
    provider = _provider(tmp_path, anthropic, anthropic_pool_use="prod")

    with pytest.raises(QuotaExhausted) as raised:
        await _text(provider, "buffered")

    assert anthropic.keys_seen() == ["key-06"]
    assert f"acct-00 (slot 00): {_VOUCH}" in str(raised.value)


async def test_a_month_that_went_bad_since_the_seating_withholds_the_card_from_a_move(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal that moves a live session reads the month's file again, as a seating does: a
    session can be hours old when its account runs out, and the file may have gone bad since."""
    _prod_keys(monkeypatch, "06", "00")
    anthropic.answers = {"key-06": "ok", "key-00": "ok"}
    provider = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    assert await _text(provider, "buffered") == "ok"

    anthropic.answers = {"key-06": "spent_400", "key-00": "ok"}
    _spoil(tmp_path / "ledger", "not json")
    with pytest.raises(QuotaExhausted) as raised:
        await _text(provider, "buffered")

    assert anthropic.keys_seen() == ["key-06", "key-06"]
    assert f"acct-00 (slot 00): {_VOUCH}" in str(raised.value)


async def test_an_answer_that_reports_no_tokens_is_booked_unpriced_and_holds_the_card_account(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call that was answered and billed but reported nothing is not one that cost nothing."""
    _prod_keys(monkeypatch, "00")
    anthropic.answers = {"key-00": "ok"}
    anthropic.usage = {"key-00": {"input_tokens": 0, "output_tokens": 0}}
    seated = _provider(tmp_path, anthropic, anthropic_pool_use="prod")

    assert await _text(seated, "buffered") == "ok"

    [row] = _ledger_rows(tmp_path / "ledger")
    assert (row["member"], row["est_usd"], row["unpriced"]) == ("acct-00", 0.0, True)
    assert await _text(seated, "buffered") == "ok"  # its session keeps the seat
    later = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    with pytest.raises(QuotaExhausted) as raised:
        await _text(later, "buffered")
    assert f"acct-00 (slot 00): {_VOUCH}: {_UNPRICED}" in str(raised.value)
    assert anthropic.keys_seen() == ["key-00", "key-00"]


async def _stop_at_the_first(provider: LiteLLMProvider, kind: type) -> None:
    """Read a streamed call as a caller that has had enough: to its first event of ``kind``, then
    close it."""
    stream: Any = provider.astream([Message.user("hi")])
    async for event in stream:
        if isinstance(event, kind):
            break
    await stream.aclose()


@pytest.mark.parametrize(
    "ending",
    [
        "its reader stops at the first text",
        "the connection breaks",
        "the provider sends an error in the middle of it",
    ],
)
async def test_a_stream_that_began_and_did_not_finish_is_booked_unpriced_and_holds_the_card(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """A stream that had started is booked whatever ended it. No usage came, so it is booked at
    zero and flagged, as a call that could not be priced is: the account may have been billed."""
    _prod_keys(monkeypatch, "00")
    behaviour = {
        "its reader stops at the first text": "ok",
        "the connection breaks": "cut:3",
        "the provider sends an error in the middle of it": "fail:3",
    }[ending]
    anthropic.answers = {"key-00": behaviour}
    seated = _provider(tmp_path, anthropic, anthropic_pool_use="prod")

    if behaviour == "ok":
        await _stop_at_the_first(seated, StreamTextDelta)
    else:
        with pytest.raises(ProviderError):
            await _text(seated, "streamed")

    [row] = _ledger_rows(tmp_path / "ledger")
    assert (row["member"], row["est_usd"], row["unpriced"]) == ("acct-00", 0.0, True)
    sent = anthropic.keys_seen()
    later = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    with pytest.raises(QuotaExhausted) as raised:
        await _text(later, "buffered")
    assert f"acct-00 (slot 00): {_VOUCH}: {_UNPRICED}" in str(raised.value)
    assert anthropic.keys_seen() == sent


@pytest.mark.parametrize(
    "ending", ["its reader stops at the first thought", "the connection breaks"]
)
async def test_a_stream_that_only_thought_before_it_ended_is_booked_unpriced_and_holds_the_card(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """Thinking is billed and can run a long while before the first word of the answer, which is
    often where a turn is stopped. A stream that ended in it, with no text delivered, is booked as
    any other that began and did not finish."""
    _prod_keys(monkeypatch, "00")
    broke = ending == "the connection breaks"
    anthropic.answers = {"key-00": "think:3" if broke else "think"}
    seated = _provider(tmp_path, anthropic, anthropic_pool_use="prod")

    seen: list[type] = []
    stream: Any = seated.astream([Message.user("hi")])
    if broke:
        with pytest.raises(ProviderError):
            async for event in stream:
                seen.append(type(event))
    else:
        async for event in stream:
            seen.append(type(event))
            if isinstance(event, StreamThinkingDelta):
                break
        await stream.aclose()

    assert StreamThinkingDelta in seen
    assert StreamTextDelta not in seen
    [row] = _ledger_rows(tmp_path / "ledger")
    assert (row["member"], row["est_usd"], row["unpriced"]) == ("acct-00", 0.0, True)
    sent = anthropic.keys_seen()
    later = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    with pytest.raises(QuotaExhausted) as raised:
        await _text(later, "buffered")
    assert f"acct-00 (slot 00): {_VOUCH}: {_UNPRICED}" in str(raised.value)
    assert anthropic.keys_seen() == sent


async def test_a_stream_its_reader_left_is_counted_once_by_the_gate_and_once_by_the_pool(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The spend gate counts a cut stream beside the pool's booking, each of them once."""
    _prod_keys(monkeypatch, "00")
    anthropic.answers = {"key-00": "ok"}
    seated = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    reset_gate_for_tests(SpendGate())
    try:
        get_gate().set_budget(cap_usd=10.0, reserve_usd=0.0, floor_usd=0.0)
        await _stop_at_the_first(seated, StreamTextDelta)
        assert get_gate().snapshot()["unpriced_calls"] == 1
    finally:
        reset_gate_for_tests(None)

    [row] = _ledger_rows(tmp_path / "ledger")
    assert (row["member"], row["unpriced"]) == ("acct-00", True)


async def test_a_stream_closed_once_its_usage_came_is_booked_at_that_usage(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a stream had reported when it was closed is what it is booked at, and a booking with a
    price leaves the card account available."""
    _prod_keys(monkeypatch, "00")
    anthropic.answers = {"key-00": "ok"}
    seated = _provider(tmp_path, anthropic, anthropic_pool_use="prod")

    await _stop_at_the_first(seated, StreamUsage)

    [row] = _ledger_rows(tmp_path / "ledger")
    assert row["member"] == "acct-00"
    assert isinstance(row["est_usd"], float)
    assert 0 < row["est_usd"] < 0.01
    assert "unpriced" not in row
    later = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    assert await _text(later, "buffered") == "ok"


async def test_a_stream_that_sent_no_chunk_is_not_booked(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stream that failed before its first chunk leaves the ledger as it was, and the card
    account is still seated for the next session."""
    _prod_keys(monkeypatch, "00")
    anthropic.answers = {"key-00": "cut:0"}
    seated = _provider(tmp_path, anthropic, anthropic_pool_use="prod")

    with pytest.raises(ProviderError):
        await _text(seated, "streamed")

    assert _ledger_rows(tmp_path / "ledger") == []
    anthropic.answers = {"key-00": "ok"}
    later = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    assert await _text(later, "buffered") == "ok"


async def test_a_stream_closed_early_with_the_pool_off_is_closed_quietly(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no pool there is no account to book on, and a reader that stops early is not
    disturbed by it."""
    anthropic.answers = {"key-xx": "ok"}
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key-xx")
    monkeypatch.setenv("ANTHROPIC_API_BASE", anthropic.base_url)
    provider = _provider(tmp_path, anthropic, pool=False)
    assert provider._ring is None

    await _stop_at_the_first(provider, StreamTextDelta)

    assert anthropic.keys_seen() == ["key-xx"]
    assert _ledger_rows(tmp_path / "ledger") == []


async def test_a_session_seated_on_the_card_account_says_so_with_the_months_spend(
    tmp_path: Path,
    anthropic: _Anthropic,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _prod_keys(monkeypatch, "00")
    anthropic.answers = {"key-00": "ok"}
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    month = ledger / f"anthropic-pool-ledger-{_NOW:%Y-%m}.jsonl"
    month.write_text(json.dumps({"member": "acct-00", "est_usd": 12.5}) + "\n", encoding="utf-8")
    provider = _provider(tmp_path, anthropic, anthropic_pool_use="prod")

    with caplog.at_level("WARNING", logger="zakcode.providers.anthropic_pool"):
        assert await _text(provider, "buffered") == "ok"
        assert await _text(provider, "buffered") == "ok"

    # Once for the session's seating, not once per call.
    assert [r.getMessage() for r in caplog.records if "billed to a card" in r.getMessage()] == [
        "anthropic pool: a session was seated on acct-00 (slot 00), which is billed to a card; "
        "its spend this month is 12.50 USD against a cap of 375 USD"
    ]
    assert "key-00" not in caplog.text


async def test_a_move_onto_the_card_account_says_so_and_a_promo_seating_does_not(
    tmp_path: Path,
    anthropic: _Anthropic,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _prod_keys(monkeypatch, "06", "00")
    anthropic.answers = {"key-06": "ok", "key-00": "ok"}
    with caplog.at_level("WARNING", logger="zakcode.providers.anthropic_pool"):
        assert await _text(_provider(tmp_path, anthropic, anthropic_pool_use="prod"), "buffered")
    assert not [r for r in caplog.records if "billed to a card" in r.getMessage()]

    anthropic.answers = {"key-06": "spent_400", "key-00": "ok"}
    reset_runtimes()
    with caplog.at_level("WARNING", logger="zakcode.providers.anthropic_pool"):
        assert await _text(_provider(tmp_path, anthropic, anthropic_pool_use="prod"), "buffered")
    moved = [r.getMessage() for r in caplog.records if "billed to a card" in r.getMessage()]
    assert len(moved) == 1
    assert "seated on acct-00" in moved[0]


_UNSHARED = (
    "the ledger directory is this user's own default, not one named for sharing "
    "(set anthropic_pool_ledger_dir)"
)


def test_a_ledger_in_the_per_user_default_directory_cannot_vouch_for_the_month(
    tmp_path: Path,
) -> None:
    now = _NOW
    unshared, shared, named = (
        PoolLedger(tmp_path, shared=False),
        PoolLedger(tmp_path, shared=True),
        PoolLedger(tmp_path),  # a directory the caller named
    )
    for ledger in (unshared, shared, named):
        ledger.month_totals(now)
    assert unshared.hold("acct-00", now) == _UNSHARED
    assert shared.hold("acct-00", now) is None
    assert named.hold("acct-00", now) is None


async def test_the_card_account_waits_for_a_ledger_directory_that_is_named_for_sharing(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The per-user default directory holds only this user's runs, so a run on a fresh home starts
    the month at zero whatever the other runs on the same keys have spent."""
    monkeypatch.setenv("ZAKCODE_HOME", str(tmp_path / "home"))
    _prod_keys(monkeypatch, "00")
    anthropic.answers = {"key-00": "ok"}
    default = _provider(
        tmp_path, anthropic, anthropic_pool_use="prod", anthropic_pool_ledger_dir=None
    )
    with pytest.raises(QuotaExhausted) as raised:
        await _text(default, "buffered")
    assert anthropic.keys_seen() == []
    assert f"acct-00 (slot 00): {_VOUCH}: {_UNSHARED}" in str(raised.value)

    named = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    assert await _text(named, "buffered") == "ok"
    assert anthropic.keys_seen() == ["key-00"]


@pytest.mark.parametrize("ledger", ["absent", "unmarked"])
async def test_the_card_account_waits_for_the_named_ledger_directory_to_be_marked(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch, ledger: str
) -> None:
    """A run whose share is not mounted, or whose path is mistyped, does not start a ledger of its
    own: the card waits until the directory the run names is there and marked, and the same process
    then seats it."""
    monkeypatch.setenv("ZAKCODE_HOME", str(tmp_path / "home"))
    _prod_keys(monkeypatch, "00")
    anthropic.answers = {"key-00": "ok"}
    waiting = _provider(tmp_path, anthropic, anthropic_pool_use="prod", ledger=ledger)
    with pytest.raises(QuotaExhausted) as raised:
        await _text(waiting, "buffered")
    assert anthropic.keys_seen() == []
    assert f"acct-00 (slot 00): {_VOUCH}: {_no_marker(tmp_path / 'ledger')}" in str(raised.value)
    # The refused run made nothing in the directory it names.
    assert not (tmp_path / "ledger").exists() or list((tmp_path / "ledger").iterdir()) == []

    _made(tmp_path / "ledger")
    there = _provider(tmp_path, anthropic, anthropic_pool_use="prod")
    assert await _text(there, "buffered") == "ok"
    assert anthropic.keys_seen() == ["key-00"]


async def test_a_promo_account_is_seated_and_counted_in_the_per_user_default_directory(
    tmp_path: Path, anthropic: _Anthropic, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZAKCODE_HOME", str(home))
    _prod_keys(monkeypatch, "06")
    anthropic.answers = {"key-06": "ok"}
    provider = _provider(
        tmp_path, anthropic, anthropic_pool_use="prod", anthropic_pool_ledger_dir=None
    )

    assert await _text(provider, "buffered") == "ok"

    assert anthropic.keys_seen() == ["key-06"]
    assert [row["member"] for row in _ledger_rows(home / "anthropic-pool")] == ["acct-06"]


def test_a_process_counts_its_own_spend_and_takes_the_larger_of_that_and_the_ledgers() -> None:
    now = _NOW
    pool = Pool(load_registry(DEFAULT_REGISTRY_PATH), {"00"}, {}, now)

    def spent() -> float:
        return float(pool.get_member_state("acct-00")["spend_mtd"])

    pool.add_spend("acct-00", 3.0, now)
    pool.add_spend("acct-00", 2.0, now)
    assert spent() == 5.0  # what this process counted, with no ledger anywhere
    pool.raise_spend_to({"acct-00": 4.0}, now)
    assert spent() == 5.0  # a smaller ledger total does not lower it
    pool.raise_spend_to({"acct-00": 7.5}, now)
    assert spent() == 7.5  # a larger one raises it
    pool.raise_spend_to({}, now)
    assert spent() == 7.5  # an account the ledger does not name keeps what it had
    pool.add_spend("acct-00", 1.0, now)
    assert spent() == 8.5  # and counting goes on from there


@pytest.mark.parametrize("kept", ["no ledger", "a ledger that cannot be written"])
def test_a_process_steers_new_sessions_off_a_promo_account_by_its_own_count_when_no_row_is_kept(
    tmp_path: Path, kept: str
) -> None:
    ledger = None
    if kept != "no ledger":
        ledger = PoolLedger(_made(tmp_path / "ledger"))
        ledger.path_for(_NOW).mkdir()  # the disk refuses every row of the month
    runtime = _runtime(ledger, "06", "07")
    first = AnthropicPoolRing(runtime, "prod")
    assert first.apply({}) == "acct-06"

    # 95 percent of the account's 200 USD of credit, the line new sessions are steered off at.
    spend = Usage(prompt_tokens=10, completion_tokens=2, total_tokens=12, cost_usd=190.0)
    first.on_success(spend, "claude-haiku-5-5", used="acct-06")
    if ledger is not None:
        assert ledger.hold("acct-00", _NOW) == _UNWRITTEN  # the row was refused

    assert AnthropicPoolRing(runtime, "prod").apply({}) == "acct-07"
    assert first.apply({}) == "acct-06"  # a live session is never moved for the steer-off line


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_ledger_directory_is_no_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, blank: str
) -> None:
    """A bare ``ZAKCODE_ANTHROPIC_POOL_LEDGER_DIR=`` line would otherwise read as the working
    directory, and a directory counts as named for sharing by being named."""
    monkeypatch.setenv("ZAKCODE_ANTHROPIC_POOL_LEDGER_DIR", blank)
    assert Settings(_env_file=None).anthropic_pool_ledger_dir is None

    monkeypatch.setenv("ZAKCODE_ANTHROPIC_POOL_LEDGER_DIR", str(tmp_path))
    assert Settings(_env_file=None).anthropic_pool_ledger_dir == tmp_path


def test_the_pool_is_off_unless_asked_for(tmp_path: Path, anthropic: _Anthropic) -> None:
    provider = _provider(tmp_path, anthropic, pool=False)
    assert provider._ring is None
    kwargs = provider._build_kwargs([{"role": "user", "content": "hi"}], None)
    assert "api_key" not in kwargs
    assert "anthropic-workspace-id" not in (kwargs.get("extra_headers") or {})


def test_the_pool_does_not_apply_where_it_must_not(accounts: None) -> None:
    on = Settings(default_model=f"anthropic/{_MODEL}", anthropic_pool=True)
    env = {"ANTHROPIC_ACCT_02_API_KEY": "key-02"}
    assert ring_for(on, model=f"anthropic/{_MODEL}", via_gateway=False, env=env) is not None
    assert ring_for(on, model=_MODEL, via_gateway=False, env=env) is not None
    # a model the registry does not name
    assert ring_for(on, model="anthropic/claude-opus-5-5", via_gateway=False, env=env) is None
    # a route behind a gateway, which holds its own credentials
    assert ring_for(on, model=f"anthropic/{_MODEL}", via_gateway=True, env=env) is None
    # a home that handles patient data
    hipaa = Settings(default_model=f"anthropic/{_MODEL}", anthropic_pool=True, hipaa_mode=True)
    assert ring_for(hipaa, model=f"anthropic/{_MODEL}", via_gateway=False, env=env) is None
    # no settings at all
    assert ring_for(None, model=f"anthropic/{_MODEL}", via_gateway=False, env=env) is None


def test_refusal_facts_reads_status_type_and_text() -> None:
    class Failure(Exception):
        def __init__(self, text: str, status_code: int | None, body: object = None) -> None:
            super().__init__(text)
            self.status_code = status_code
            self.body = body

    body = '{"type":"error","error":{"type":"billing_error","message":"x"}}'
    plain = refusal_facts(Failure(f"AnthropicException - {body}", 402))
    assert (plain.status, plain.error_type) == (402, "billing_error")

    quoted = refusal_facts(Failure(json.dumps(f"AnthropicException - {body}"), 402))
    assert quoted.error_type == "billing_error"

    from_body = refusal_facts(
        Failure("opaque", 402, body={"type": "error", "error": {"type": "billing_error"}})
    )
    assert from_body.error_type == "billing_error"

    wrapper = Failure("midstream", 503)
    wrapper.original_exception = Failure(f"inner {body}", 402)  # type: ignore[attr-defined]
    assert refusal_facts(wrapper).status == 402

    # litellm has no branch for a 402 or a 403: it raises its generic connection error, status
    # 500, with the body only as text. The error type is one-to-one with the status, so it is
    # read back; a real 5xx keeps its status because its types are different ones.
    forbidden = '{"type":"error","error":{"type":"permission_error","message":"x"}}'
    assert refusal_facts(Failure(f"AnthropicException - {body}", 500)).status == 402
    assert refusal_facts(Failure(f"AnthropicException - {forbidden}", 500)).status == 403
    assert refusal_facts(Failure(f"AnthropicException - {body}", None)).status == 402
    for kind, status in (("api_error", 500), ("overloaded_error", 529)):
        real = f'{{"type":"error","error":{{"type":"{kind}","message":"x"}}}}'
        assert refusal_facts(Failure(f"AnthropicException - {real}", status)).status == status
    # a status litellm did keep is not second-guessed by the text
    assert refusal_facts(Failure(f"AnthropicException - {body}", 429)).status == 429

    assert refusal_facts(Failure("no status", None)).status is None
    assert refusal_facts(ValueError("not an http failure")).status is None
    assert refusal_facts(Failure("bool is not a status", True)).status is None  # type: ignore[arg-type]
