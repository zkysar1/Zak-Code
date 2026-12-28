"""The web page offers a workspace's first lines on a chat with nothing in it (ADR-0473).

The server hands the page what the workspace's settings declare (``GET /workspace/starters``), and
the page, on a chat with nothing in it, shows it with one button per line in place of its own line
and its suggestions. The route is tested on a real app over tmp workspaces; the page runs its OWN
script, cut from the shipped page, under node, on the DOM the turn-clock tests use, against a
scripted server.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.test_conversation_starters import KIM, LEE, offering
from tests.test_webclient_turn_clock import _INDEX, _NODE, _PRELUDE, _page_script
from zakcode.config import Settings
from zakcode.server.app import create_app
from zakcode.session.store import SessionStore

_DOM = _PRELUDE.split("const __STREAMS = ")[0]

#: The scripted server, then a look at the start screen, then the click a scenario asks for.
_SERVER = r"""
const __SCN = JSON.parse(process.argv[2]);
const __later = setTimeout;
const __posted = [];
const __SESSION = { id: "abcdef0123456789", model: "fake-model" };
function __answer(body, status) {
  return Promise.resolve({ ok: status >= 200 && status < 300, status, json: async () => body,
                           headers: { get: () => null } });
}
globalThis.fetch = async (url, opts) => {
  opts = opts || {};
  const u = new URL(url, "http://page.test");
  if (u.pathname === "/sessions/current") return __answer(__SESSION, 200);
  if (u.pathname === "/sessions/" + __SESSION.id + "/transcript") {
    return __answer({ session_id: __SESSION.id, messages: [], message_count: 0, bus_from: null,
                      bus_since: null, running: false }, 200);
  }
  if (u.pathname === "/workspace/starters") {
    // `null` is a server too old to know the route.
    return __SCN.offer === null ? __answer({ detail: "Not Found" }, 404)
                                : __answer(__SCN.offer, 200);
  }
  if (u.pathname === "/sessions/recent") return __answer([], 200);
  if (u.pathname.startsWith("/watch/")) return new Promise(() => {});  // a live watch: no frames
  if ((opts.method || "GET") === "POST") {
    __posted.push({ path: u.pathname, body: opts.body ? JSON.parse(opts.body) : null });
  }
  return __answer({ queued: true }, 200);
};
function __look() {
  const texts = (id) => document.getElementById(id).children.map((n) => n.textContent);
  return {
    offered: !document.getElementById("starters").hidden,
    title: document.getElementById("starters-title").textContent,
    text: texts("starters-text"),
    buttons: texts("starter-buttons"),
    hints: document.getElementById("starter-buttons").children.map((n) => n.title),
    line: document.getElementById("starter-line").textContent,
  };
}
__later(() => {
  const before = __look();
  if (__SCN.click !== null) {
    document.getElementById("starter-buttons").children[__SCN.click].onclick();
  }
  __later(() => {
    const errors = __created.filter((n) => n.parent !== null && n.classes.has("errcard"))
      .map((n) => n.textContent);
    process.stdout.write(JSON.stringify({ seen: before, posted: __posted, errors }));
    process.exit(0);
  }, 50);
}, 100);
"""


def _page(tmp_path: Path, offer: dict[str, Any] | None, click: int | None = None) -> Any:
    """Run the page on a new chat against a server answering ``offer`` (None: no such route)."""
    assert _NODE is not None
    script = tmp_path / f"page-{time.monotonic_ns()}.js"
    script.write_text(_DOM + _SERVER + _page_script(), encoding="utf-8")
    scenario = {"offer": offer, "click": click}
    proc = subprocess.run(
        [_NODE, str(script), json.dumps(scenario)], capture_output=True, timeout=60, check=False
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    shown = json.loads(proc.stdout.decode("utf-8"))
    assert shown["errors"] == [], shown["errors"]
    return shown


def _client(workspace: Path) -> TestClient:
    settings = Settings(
        default_model="scripted/test", context_window=8192, workspace_root=workspace
    )
    store = SessionStore(base_dir=workspace / ".sessions")
    return TestClient(create_app(settings=settings, store=store))


#: What the route answers for ``OFFER``, and where there is nothing to offer.
_ANSWER = {
    "title": "Pick a reviewer before you ask",
    "text": ["Each reviewer knows this code.", "A question typed first is answered without one."],
    "starters": [KIM, LEE],
}
_NOTHING = {"title": "", "text": [], "starters": []}


# ── the route ────────────────────────────────────────────────────────────────


def test_the_server_hands_out_what_the_workspace_declares(tmp_path: Path) -> None:
    client = _client(offering(tmp_path))
    assert client.get("/workspace/starters").json() == _ANSWER


def test_a_line_declared_after_the_server_started_is_offered_at_the_next_ask(
    tmp_path: Path,
) -> None:
    client = _client(tmp_path)
    assert client.get("/workspace/starters").json() == _NOTHING
    offering(tmp_path, {"starters": [KIM]})
    assert client.get("/workspace/starters").json() == {**_NOTHING, "starters": [KIM]}


# ── the page ─────────────────────────────────────────────────────────────────

needs_node = pytest.mark.skipif(_NODE is None, reason="needs node on PATH (CI runners carry it)")


@needs_node
def test_a_new_chat_offers_each_line_in_place_of_its_suggestions(tmp_path: Path) -> None:
    shown = _page(tmp_path, _ANSWER)
    assert shown["seen"] == {
        "offered": True,
        "title": "Pick a reviewer before you ask",
        "text": _ANSWER["text"],
        "buttons": ["Review as Kim", "Review as Lee"],
        "hints": ["/review-as kim", "/review-as lee"],
        "line": "/review-as kim",
    }
    assert shown["posted"] == []  # an offer, never a send of its own


def test_the_page_hides_its_own_line_and_suggestions_while_the_offer_shows() -> None:
    """The style rule reaches what follows the panel in the page, so the order counts too."""
    page = _INDEX.read_text(encoding="utf-8")
    offer = "#empty .offer:not([hidden])"
    assert f"{offer} ~ .h, {offer} ~ .pills {{ display: none; }}" in page
    panel, line, pills = (page.index(f'<div class="{name}"') for name in ("offer", "h", "pills"))
    assert panel < line < pills


@needs_node
def test_a_button_sends_its_line_as_the_chat_s_first_message(tmp_path: Path) -> None:
    shown = _page(tmp_path, _ANSWER, click=1)
    assert shown["posted"] == [
        {
            "path": "/say",
            "body": {"text": "/review-as lee", "session_id": "abcdef0123456789"},
        }
    ]


@needs_node
@pytest.mark.parametrize("offer", [_NOTHING, None], ids=["nothing-offered", "no-such-route"])
def test_with_nothing_to_offer_the_start_screen_is_as_it_was(
    tmp_path: Path, offer: dict[str, Any] | None
) -> None:
    shown = _page(tmp_path, offer)
    assert shown["seen"] == {
        "offered": False,
        "title": "",
        "text": [],
        "buttons": [],
        "hints": [],
        "line": "",
    }
    assert shown["posted"] == []
