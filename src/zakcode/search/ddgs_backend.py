"""DuckDuckGo search backend (the zero-config default: free, no API key).

Wraps the ``ddgs`` library (the maintained successor to ``duckduckgo-search``). ``ddgs`` is
synchronous, so the blocking call runs in a worker thread. The import is local to
:meth:`search` so the package stays importable without the optional ``[web]`` dep.

``ddgs`` is a metasearch library: asked without names, it picks among every service it ships.
A query goes only to the services in :data:`SEARCH_SERVICES`, so every search names them
(ADR-0468).
"""

from __future__ import annotations

import asyncio
import re

from zakcode._http import install_now_fix
from zakcode.search.base import BackendUnavailable, SearchBackend, SearchError, SearchItem

# Both [web] packages at once: search needs ddgs, and the natural next step (web_fetch on a
# result) needs httpx — one install covers the whole capability instead of failing twice.
_INSTALL_FIX = install_now_fix("ddgs", "httpx")

#: ``ddgs`` reports "every engine ran and none of them had anything" by RAISING, not by
#: returning an empty list: ``raise DDGSException(err or "No results found.")`` where ``err``
#: is ``None`` exactly when no engine errored. A real fault carries that error as the message
#: instead, and rate limits and timeouts raise dedicated SUBCLASSES — so the base type paired
#: with this exact sentinel is an unambiguous "searched fine, found nothing". Anything else
#: stays a fault, which is the safe direction: an unrecognised message degrades to today's
#: behaviour rather than swallowing a real failure as an empty result.
_NO_RESULTS_SENTINEL = "No results found."

#: The only services a query is sent to. Only the names the installed ``ddgs`` knows are passed
#: to it: when it knows none of them it falls back to all of its engines (``DDGS._get_engines``).
SEARCH_SERVICES = (
    "duckduckgo",
    "google",
    "startpage",
    "brave",
    "yahoo",
    "mojeek",
    "wikipedia",
)


#: The oldest ``ddgs`` this backend searches with, the one ``pyproject.toml`` requires: older
#: releases can send a search to a service that was not named.
_OLDEST_DDGS = (9, 14, 4)


def _known_services() -> list[str]:
    """The :data:`SEARCH_SERVICES` the installed ``ddgs`` can be limited to."""
    import ddgs

    release = re.match(r"(\d+)\.(\d+)\.(\d+)", ddgs.__version__)
    if release is None or tuple(map(int, release.groups())) < _OLDEST_DDGS:
        return []
    from ddgs.engines import ENGINES

    return [name for name in SEARCH_SERVICES if name in ENGINES.get("text", {})]


class DuckDuckGoBackend(SearchBackend):
    """Free, no-key web search through ``ddgs``, limited to :data:`SEARCH_SERVICES`."""

    name = "ddgs"

    def __init__(self, *, max_results_cap: int = 10) -> None:
        self._cap = max_results_cap

    async def search(self, query: str, *, max_results: int = 5) -> list[SearchItem]:
        try:
            from ddgs import DDGS
            from ddgs.exceptions import DDGSException
        except ImportError as exc:
            raise BackendUnavailable(
                "the 'ddgs' package is not installed", fix=_INSTALL_FIX
            ) from exc

        n = max(1, min(max_results, self._cap))

        def _run() -> list[dict]:
            services = _known_services()
            if not services:
                raise BackendUnavailable(
                    "the installed 'ddgs' cannot be limited to the named search services",
                    fix=install_now_fix("-U", "ddgs"),
                )
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=n, backend=",".join(services)))

        try:
            raw = await asyncio.to_thread(_run)
        except BackendUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - any ddgs/network error becomes a clean SearchError
            # A search that RAN and found nothing is not a failure. Reporting it as one told
            # the model the wrong thing ("may be rate-limiting; retry shortly") about the one
            # case where retrying is exactly wrong, and spent a tool error — which the stuck
            # ladder counts — on a working search (measured on a self-hosted rig, 2026-09-10).
            # Returning the empty list hands it to web_search's own no-results branch, whose
            # advice is the right advice: try different or broader keywords.
            if type(exc) is DDGSException and str(exc) == _NO_RESULTS_SENTINEL:
                return []
            raise SearchError(
                f"DuckDuckGo search failed: {exc}",
                fix="DuckDuckGo may be rate-limiting; retry shortly, or set ZAKCODE_SEARCH_BACKEND",
            ) from exc

        items: list[SearchItem] = []
        for row in raw:
            if not isinstance(row, dict):
                continue
            items.append(
                SearchItem(
                    title=str(row.get("title") or ""),
                    url=str(row.get("href") or row.get("url") or ""),
                    snippet=str(row.get("body") or row.get("snippet") or ""),
                )
            )
        return items
