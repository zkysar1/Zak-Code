"""HTTP API server (FastAPI) exposing the core engine over HTTP and SSE.

Installed via the ``server`` extra (``pip install 'zakcode[server]'``). ``zakcode webapp`` runs
it. The bundled web page, the CLI (``zakcode cli --server``) and any external application drive
it — every surface emits the **same** :data:`~zakcode.events.AgentEvent` stream the CLI consumes
in-process, so a client is a thin renderer, never a fork of agent logic.

* :mod:`zakcode.server.app` — :func:`create_app`, the FastAPI application. Requires the server
  extra.
* :mod:`zakcode.server.wire` — pure JSON shapes (event (de)serialization, request/response
  models, the permission-prompt frame). Importable without the server extra.
* :mod:`zakcode.server.event_bus` — the per-session fan-out behind ``GET /watch/{id}``.
* :mod:`zakcode.server.safe_projection` — what of an event a public watcher may see.
* :mod:`zakcode.server.client` — the HTTP client of this API.
* :mod:`zakcode.server.brand` — a deployment's own name on the web page (``static/``).

``create_app`` is re-exported here lazily so importing :mod:`zakcode.server` does not pull
in FastAPI unless the app is actually requested. See ``docs/ARCHITECTURE.md``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from zakcode.server.app import create_app as create_app

__all__ = ["create_app"]


def __getattr__(name: str) -> Any:
    # Lazy re-export: only import app.py (and thus FastAPI) on first access, so
    # `import zakcode.server` stays cheap and dependency-light.
    if name == "create_app":
        from zakcode.server.app import create_app

        return create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
