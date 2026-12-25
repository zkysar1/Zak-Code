"""A thin HTTP client for the Zak Code server.

This is the other half of the three-layer bet: a client drives a **remote** engine over the
*same* :data:`~zakcode.events.AgentEvent` stream it would consume in-process. Two parts of the
CLI use it: ``zakcode cli --server``, which runs its turns on another server, and the cockpit's
view of a served chat (:mod:`zakcode.cli.served_mirror`). :meth:`ServerClient.astream_turn` mirrors
:meth:`zakcode.Agent.astream_turn` — an async iterator of ``AgentEvent`` — so the
exact same renderer can display a local or a remote turn. That symmetry is what the
parity test pins down.

The client is transport-injectable: pass an ``httpx.AsyncClient`` (e.g. one backed
by ``httpx.ASGITransport`` for hermetic tests, or one with timeouts of its own).
With none, it lazily creates a real client bound to ``base_url``.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from zakcode.events import AgentEvent
from zakcode.server.wire import event_from_dict

DEFAULT_BASE_URL = "http://127.0.0.1:8000"


class WatchStream:
    """An open ``GET /watch/{id}?full=1`` stream: the bus it reads, and its frames.

    ``epoch`` names the bus (``X-Bus-Epoch``, ADR-0289) and ``oldest`` is the oldest cursor that
    bus still holds (``X-Bus-Oldest``, ADR-0325); either is None from a server too old to send it.
    """

    def __init__(self, response: httpx.Response) -> None:
        self._response = response
        self.epoch: str | None = response.headers.get("X-Bus-Epoch")
        oldest = response.headers.get("X-Bus-Oldest", "")
        self.oldest: int | None = int(oldest) if oldest.isdigit() else None

    async def frames(self) -> AsyncIterator[tuple[int | None, dict[str, Any] | None]]:
        """Each frame as ``(cursor, data)``, in order, until the stream ends.

        ``cursor`` is the frame's SSE ``id``; ``data`` is its JSON object, or None for a frame
        that is not one (the caller decides how to show a bad frame). Keepalive comments are
        skipped.
        """
        cursor: int | None = None
        lines: list[str] = []
        async for line in self._response.aiter_lines():
            if not line:
                if lines:
                    try:
                        data = json.loads("\n".join(lines))
                    except ValueError:
                        data = None
                    yield cursor, data if isinstance(data, dict) else None
                cursor, lines = None, []
            elif line.startswith("id:"):
                value = line[len("id:") :].strip()
                cursor = int(value) if value.isdigit() else None
            elif line.startswith("data:"):
                value = line[len("data:") :]
                lines.append(value[1:] if value.startswith(" ") else value)


class ServerClient:
    """Drive a remote Zak Code server over HTTP + SSE."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        http_client: httpx.AsyncClient | None = None,
        auth_token: str | None = None,
    ) -> None:
        self._base_url = base_url
        self._client = http_client
        # We only own (and therefore close) a client we created ourselves; an
        # injected one is the caller's to manage.
        self._owns_client = http_client is None
        # When the server has ZAKCODE_AUTH_TOKEN set, every request needs a bearer token; without
        # this the remote-driver path 401s against an authenticated server (only the client we
        # create carries it -- an injected client's auth is the caller's to manage).
        self._auth_token = auth_token

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {"Authorization": f"Bearer {self._auth_token}"} if self._auth_token else None
            self._client = httpx.AsyncClient(base_url=self._base_url, timeout=None, headers=headers)
        return self._client

    async def health(self) -> dict[str, Any]:
        """Return the server's ``/health`` payload (raises on a non-2xx)."""
        resp = await self._http().get("/health")
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return data

    async def create_session(self) -> str:
        """Create a server-side session and return its id."""
        resp = await self._http().post("/sessions")
        resp.raise_for_status()
        return str(resp.json()["id"])

    async def publish_watch_marker(self, session_id: str, *, reason: str = "") -> None:
        """Publish a ``session_rotated`` meta-event to ``session_id``'s watch bus.

        For a client that replaced the session (e.g. after the server lost it): watch observers
        reconnect to ``current`` cleanly instead of treating the stream close as an error. The
        server publishes the same event itself when it makes another chat current. Raises on a
        non-2xx like the other calls — the caller decides whether to swallow transport errors.
        """
        resp = await self._http().post(
            f"/watch/{session_id}/marker",
            json={"event": "session_rotated", "reason": reason},
        )
        resp.raise_for_status()

    async def publish_user_message(self, session_id: str, *, text: str) -> None:
        """Publish a ``user_message`` meta-event to ``session_id``'s watch bus.

        Surfaces a user's line to watch observers BEFORE the reply streams, so the shared
        transcript shows the question as well as the answer (the watch/talk unification).
        Raises on a non-2xx like the other calls — the caller decides whether to swallow
        transport errors.
        Not for a turn run through :meth:`astream_turn`: ``POST /chat/stream`` puts that turn's
        line on the bus itself (ADR-0325), and this one would show it twice.
        """
        resp = await self._http().post(
            f"/watch/{session_id}/marker",
            json={"event": "user_message", "text": text},
        )
        resp.raise_for_status()

    async def astream_turn(
        self, message: str, session_id: str | None = None, model: str | None = None
    ) -> AsyncIterator[AgentEvent]:
        """Run one turn on the server, yielding each :data:`AgentEvent` as it arrives.

        Posts to ``/chat/stream`` and parses the Server-Sent-Events body, turning
        every ``data:`` frame back into a typed ``AgentEvent`` via the shared wire
        contract — so a malformed frame raises rather than being silently rendered.
        """
        payload = {"message": message, "session_id": session_id, "model": model}
        async with self._http().stream("POST", "/chat/stream", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("data:"):
                    raw = line[len("data:") :].strip()
                    if raw:
                        yield event_from_dict(json.loads(raw))

    async def transcript(self, session_id: str = "current") -> dict[str, Any]:
        """A session's conversation as a reader sees it (``GET /sessions/{id}/transcript``).

        ``current`` is the workspace's current chat. Raises on a non-2xx like the other calls.
        """
        resp = await self._http().get(f"/sessions/{session_id}/transcript")
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return data

    @contextlib.asynccontextmanager
    async def watch(
        self, session_id: str, *, since: int | None = None, epoch: str | None = None
    ) -> AsyncIterator[WatchStream]:
        """Open a session's full watch stream (``GET /watch/{id}?full=1``), as the page does.

        Its frames are the raw events and the control frames the session's bus carries, each
        with its cursor. ``since`` resumes after a cursor, and ``epoch`` names the bus that
        cursor came from, so a cursor from a bus made since is dropped and the whole replay sent
        (ADR-0289). Raises on a non-2xx like the other calls.
        """
        params = {"full": "1"}
        if since is not None:
            params["since"] = str(since)
        if epoch is not None:
            params["epoch"] = epoch
        async with self._http().stream("GET", f"/watch/{session_id}", params=params) as resp:
            resp.raise_for_status()
            yield WatchStream(resp)

    async def aclose(self) -> None:
        """Close the underlying HTTP client (only if this object created it)."""
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None


__all__ = ["ServerClient", "WatchStream", "DEFAULT_BASE_URL"]
