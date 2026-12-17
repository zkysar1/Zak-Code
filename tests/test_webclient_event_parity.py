"""The web chat draws what the terminal draws, event by event (ADR-0436).

The terminal and the web chat consume one event stream. These tests give both the same events
and read what each drew: the terminal through ``StreamRenderer``, the web chat by running the
page's own script under node against a DOM just deep enough for it (the harness of
``test_webclient_turn_clock``), one scripted watch connection per case.

``_CASES`` is the parity table: for each event class, the words both renderers must carry for it.
A class added to the stream without a case fails ``test_every_event_class_has_a_case``; a word the
page leaves out fails ``test_the_page_says_what_the_terminal_says``. The table in docs/UX.md
("Event parity") lists the same rows with each surface's own notes.
"""

from __future__ import annotations

import asyncio
import io
import json
import re
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from tests.test_webclient_turn_clock import _INDEX, _NODE, _PRELUDE, _T0, _page_script
from zakcode.cli import _TIER_LABEL
from zakcode.cli._theme import ZAK_THEME
from zakcode.cli.render import _DISPLAY_NAME, StreamRenderer, _display_name
from zakcode.events import AgentEvent
from zakcode.permissions import PermissionTier
from zakcode.server.wire import event_from_dict, event_type_names

pytestmark = pytest.mark.skipif(_NODE is None, reason="needs node on PATH (CI runners carry it)")

Frame = dict[str, Any]

#: Runs between the harness's prelude and the page's script. It gives the page a clock a test sets
#: (``arrival``: what the page's clock reads while the frames arrive) and, where asked, the two
#: answers the harness's fetch does not give: a transcript of a turn that is running, and a Date on
#: the watch response.
_PRE = """
const __cfg = JSON.parse(process.argv[4] || "{}");
const __realNow = Date.now;
let __clock = typeof __cfg.arrival === "number" ? __cfg.arrival : null;
Date.now = () => (__clock === null ? __realNow() : __clock * 1000);
const __fetch = globalThis.fetch;
globalThis.fetch = async (url, ...rest) => {
  const u = new URL(url, "http://page.test");
  if (__cfg.running && u.pathname.endsWith("/transcript")) {
    const t = { session_id: "abcdef0123456789", messages: [], message_count: 0, bus_from: null };
    return { ok: true, status: 200, json: async () => ({ ...t, running: true }) };
  }
  const resp = await __fetch(url, ...rest);
  if (typeof __cfg.date === "number" && u.pathname.startsWith("/watch/")) {
    const get = resp.headers.get;
    const date = new Date(__cfg.date * 1000).toUTCString();
    resp.headers = { get: (name) => (name.toLowerCase() === "date" ? date : get(name)) };
  }
  return resp;
};
"""

#: Runs after the page's script, once node has nothing left to do: reads the status line at each
#: clock reading in ``probes`` (firing only the page's wait ticker), then prints, on a line of its
#: own, the transcript as a tree and the permission card.
_POST = """
const __dump = (n) => ({
  cls: [...n.classes].join(" "),
  own: n.ownText,
  kids: n.children.map(__dump),
});
process.once("beforeExit", () => {
  const byId = (id) => __byId.get(id);
  // An element the page lacks reads null, so an older page fails on what it says, not by crashing.
  const text = (id) => (byId(id) ? byId(id).textContent : null);
  const reading = () => ({
    label: text("status-text"),
    wait: text("status-wait"),
    shown: byId("stream-status").classes.has("show"),
  });
  const status = reading();  // as the frames left it, before any timer fires
  const ticks = [];
  for (const now of (__cfg.probes || [])) {
    __clock = now;
    for (const fire of __repeating) if (fire.name === "tickWait") fire();
    ticks.push(reading());
  }
  const card = byId("approval");
  process.stdout.write("\\n@@DRAWN@@" + JSON.stringify({
    log: byId("log").children.map(__dump),
    status,
    ticks,
    approval: {
      shown: !card.hidden,
      detail: byId("approval-detail").children.map((c) => c.textContent),
    },
  }) + "\\n");
});
"""


def _drawn(
    frames: list[Frame],
    tmp_path: Path,
    *,
    arrival: float | None = None,
    probes: list[float] | None = None,
    running: bool = False,
    date: float | None = None,
) -> dict[str, Any]:
    """Serve ``frames`` as the page's one watch connection; return what it drew."""
    assert _NODE is not None
    script = tmp_path / "page.js"
    script.write_text(_PRELUDE + _PRE + _page_script() + _POST, encoding="utf-8")
    stamped = [(str(n), {"at": _T0 + n, **frame}) for n, frame in enumerate(frames, start=1)]
    config = {"arrival": arrival, "probes": probes or [], "running": running, "date": date}
    proc = subprocess.run(
        [_NODE, str(script), json.dumps({"null": stamped}), "{}", json.dumps(config)],
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    head, _, tail = proc.stdout.decode("utf-8").partition("@@DRAWN@@")
    # A frame the page cannot draw becomes an error card: none of these streams may have one.
    assert json.loads(head)["errors"] == [], head
    drawn: dict[str, Any] = json.loads(tail)
    return drawn


def _text(node: dict[str, Any]) -> str:
    return str(node["own"]) + "".join(_text(kid) for kid in node["kids"])


def _find(node: dict[str, Any], cls: str) -> list[dict[str, Any]]:
    found = [node] if cls in node["cls"].split() else []
    for kid in node["kids"]:
        found += _find(kid, cls)
    return found


def _rows(drawn: dict[str, Any]) -> list[str]:
    """One string per thing the page put in its transcript: a row's body, or a card's text."""
    return [
        _text(node["kids"][1]) if "row" in node["cls"].split() else _text(node)
        for node in drawn["log"]
    ]


def _terminal(frames: list[Frame]) -> str:
    """What the terminal renderer prints for ``frames`` (the operator's line is not an event)."""
    console = Console(
        file=io.StringIO(), force_terminal=False, width=300, no_color=True, theme=ZAK_THEME
    )
    clock = iter(range(1_000_000))  # every reading of the clock is a second later
    renderer = StreamRenderer(console=console, clock=lambda: float(next(clock)), wall=lambda: _T0)
    events = [event_from_dict(f) for f in frames if f["event"] != "user_message"]

    async def stream() -> AsyncIterator[AgentEvent]:
        for event in events:
            yield event

    asyncio.run(renderer.render(stream()))
    buffer = console.file
    assert isinstance(buffer, io.StringIO)
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def _unicode_glyphs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ZAKCODE_ASCII", raising=False)  # the page draws the unicode glyphs


def _call(call_id: str, name: str, **arguments: Any) -> Frame:
    return {"event": "tool_call", "id": call_id, "name": name, "arguments": arguments}


def _result(call_id: str, name: str, output: str, *, error: bool = False) -> Frame:
    return {
        "event": "tool_result",
        "tool_use_id": call_id,
        "name": name,
        "output": output,
        "is_error": error,
    }


def _step(agent: str, inner: Frame, under: str = "d1") -> Frame:
    return {"event": "tool_progress", "tool_use_id": under, "agent": agent, "step": inner}


_USER: Frame = {"event": "user_message", "text": "go"}
_LINES = "\n".join(f"line {i}" for i in range(1, 135))
_PLAN = (
    "Current plan (1/3 steps done):\n  [x] 1 read - done\n"
    "  [~] 2 fix the parser  <- current\n  [ ] 3 test"
)
_USAGE = {
    "prompt_tokens": 2000,
    "completion_tokens": 1000,
    "total_tokens": 3000,
    "cost_usd": 0.0123,
    "cache_read_tokens": 1500,
}
_NO_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

#: The parity table: the event class, a stream that exercises it, and the words BOTH renderers
#: must carry for it. The terminal is the reference: each word is asserted there first.
_CASES: list[tuple[str, list[Frame], list[str]]] = [
    (
        "text",
        [{"event": "text", "text": "I'll start by reading the file.\n"}],
        ["I'll start by reading the file."],
    ),
    ("thinking", [{"event": "thinking", "text": "Let me look first."}], ["thinking…"]),
    (
        "tool_call",
        [_call("c1", "Read", file_path="src/zakcode/parser.py")],
        ["Read(src/zakcode/parser.py)"],
    ),
    (
        "tool_result",
        [_call("c1", "Read", file_path="a.py"), _result("c1", "Read", _LINES)],
        ["Read 134 lines"],
    ),
    (
        "tool_progress",
        [
            _call("d1", "task", description="audit"),
            _step("task 1", _call("s1", "Read", file_path="a.py")),
            _step("task 1", _result("s1", "Read", "a\nb\nc")),
            _result("d1", "task", "done"),
        ],
        ["task 1 · Read(a.py)", "Read 3 lines"],
    ),
    (
        "status",
        [{"event": "status", "message": "stuck: the same call twice, nudging a rethink"}],
        ["stuck: the same call twice, nudging a rethink"],
    ),
    (
        "task_update",
        [{"event": "task_update", "plan": _PLAN, "request": "Fix the parser", "total": 3}],
        ["Plan · 1/3 steps · current: 2 fix the parser"],
    ),
    (
        "usage",
        [
            {"event": "usage", "usage": _USAGE},
            {"event": "usage", "usage": _USAGE},
            {"event": "done", "stop_reason": "completed", "iterations": 2, "usage": _NO_USAGE},
        ],
        ["6.0k tokens (75% cached)", "$0.0246"],
    ),
    (
        "done",
        [
            {
                "event": "done",
                "stop_reason": "completed",
                "iterations": 5,
                "usage": _USAGE,
                "degraded": True,
                "open_steps": 1,
            }
        ],
        ["done — struggled — 1 plan step(s) left open", "5 iterations", "3.0k tokens", "$0.0123"],
    ),
]


def test_every_event_class_has_a_case() -> None:
    assert sorted(name for name, _, _ in _CASES) == event_type_names()


@pytest.mark.parametrize(("event", "frames", "words"), _CASES, ids=[c[0] for c in _CASES])
def test_the_page_says_what_the_terminal_says(
    event: str, frames: list[Frame], words: list[str], tmp_path: Path
) -> None:
    terminal = _terminal(frames)
    page = "\n".join(_rows(_drawn([_USER, *frames], tmp_path)))
    for word in words:
        assert word in terminal, (event, word, terminal)  # positive control: the terminal says it
        assert word in page, (event, word, page)


# ── the wait line ───────────────────────────────────────────────────────────────────────────────

_WAIT_FRAMES: list[Frame] = [
    {"event": "user_message", "text": "go", "at": _T0},
    {"event": "text", "text": "working on it", "at": _T0 + 2.0},
]


@pytest.mark.parametrize("skew", [0.0, 3600.0, -90.0])
def test_the_status_line_says_how_long_the_turn_has_run_by_the_servers_clock(
    skew: float, tmp_path: Path
) -> None:
    """The page's clock may read anything against the server's (``skew`` seconds ahead here): the
    turn's seconds come off the server's, as its footer's do."""
    drawn = _drawn(
        _WAIT_FRAMES,
        tmp_path,
        arrival=_T0 + 2.0 + skew,
        probes=[_T0 + 12.7 + skew, _T0 + 75.4 + skew],
    )
    first, second = drawn["ticks"]
    assert first == {"label": "writing…", "wait": " (■ to interrupt · 12s)", "shown": True}
    assert second["wait"] == " (■ to interrupt · 75s)"


def test_the_status_line_carries_its_hint_the_moment_its_label_is_set(tmp_path: Path) -> None:
    """The hint is set with the label, not a tick later."""
    drawn = _drawn(_WAIT_FRAMES, tmp_path, arrival=_T0 + 2.0)  # no timer fires
    assert drawn["status"] == {"label": "writing…", "wait": " (■ to interrupt · 2s)", "shown": True}


def test_a_clock_stepped_back_mid_turn_reads_zero_seconds_not_a_negative_one(
    tmp_path: Path,
) -> None:
    drawn = _drawn(_WAIT_FRAMES, tmp_path, arrival=_T0 + 2.0, probes=[_T0 - 30.0])
    assert drawn["ticks"][0]["wait"] == " (■ to interrupt · 0s)"


@pytest.mark.parametrize(
    ("frames", "label"),
    [
        ([_USER], "thinking…"),
        ([_USER, {"event": "text", "text": "hi"}], "writing…"),
        ([_USER, _call("c1", "Bash", command="make")], "using tools…"),
    ],
)
def test_the_wait_line_runs_through_thinking_writing_and_tools(
    frames: list[Frame], label: str, tmp_path: Path
) -> None:
    stamped = [{"at": _T0, **frames[0]}, *({"at": _T0 + 1.0, **frame} for frame in frames[1:])]
    arrival = max(frame["at"] for frame in stamped)  # the newest frame arrives as it is published
    drawn = _drawn(stamped, tmp_path, arrival=arrival, probes=[_T0 + 9.5])
    assert drawn["ticks"][0] == {"label": label, "wait": " (■ to interrupt · 9s)", "shown": True}


def test_a_page_that_joins_a_running_turn_reads_how_long_it_has_run_off_the_servers_date(
    tmp_path: Path,
) -> None:
    # The page joins 40 s into the turn; the newest frame it is handed is 38 s old.
    arrival = _T0 + 40.0
    joined = _drawn(
        _WAIT_FRAMES, tmp_path, arrival=arrival, probes=[arrival + 5.0], date=_T0 + 40.0
    )
    undated = _drawn(_WAIT_FRAMES, tmp_path, arrival=arrival, probes=[arrival + 5.0])
    assert joined["ticks"][0]["wait"] == " (■ to interrupt · 45s)"
    # Positive control: without the Date the stamps alone put the turn's clock at its newest frame,
    # so the figure can only read short of the truth, never long.
    assert undated["ticks"][0]["wait"] == " (■ to interrupt · 7s)"


def test_a_turn_the_page_never_saw_begin_says_how_to_interrupt_it_and_no_seconds(
    tmp_path: Path,
) -> None:
    frames: list[Frame] = [{"event": "text", "text": "mid-turn", "at": _T0 + 5.0}]
    drawn = _drawn(frames, tmp_path, arrival=_T0 + 5.0, probes=[_T0 + 30.0], running=True)
    assert drawn["ticks"][0] == {"label": "writing…", "wait": " (■ to interrupt)", "shown": True}


def test_the_status_line_says_nothing_of_interrupting_while_a_permission_waits(
    tmp_path: Path,
) -> None:
    ask = {
        "type": "action_required",
        "tool_name": "Bash",
        "tier": "WORKSPACE_WRITE",
        "arguments": {"command": "rm x"},
        "reason": "it writes",
    }
    drawn = _drawn([*_WAIT_FRAMES, ask], tmp_path, arrival=_T0 + 3.0, probes=[_T0 + 10.0])
    assert drawn["ticks"][0] == {"label": "waiting on you", "wait": "", "shown": True}


def test_the_status_line_is_gone_when_the_turn_ends(tmp_path: Path) -> None:
    done = {"event": "done", "stop_reason": "completed", "iterations": 1, "usage": _USAGE}
    drawn = _drawn([*_WAIT_FRAMES, done], tmp_path, arrival=_T0 + 3.0, probes=[_T0 + 10.0])
    assert drawn["ticks"][0]["wait"] == ""
    assert drawn["ticks"][0]["shown"] is False


# ── the permission card ──────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("tier", [*(t.name for t in PermissionTier), "SOME_NEW_TIER"])
def test_the_permission_card_says_how_far_the_call_reaches(tier: str, tmp_path: Path) -> None:
    ask = {
        "type": "action_required",
        "tool_name": "Bash",
        "tier": tier,
        "arguments": {"command": "rm x"},
        "reason": "it deletes a file",
    }
    card = _drawn([_USER, ask], tmp_path)["approval"]
    # The terminal's panel names the tier in the words of _TIER_LABEL, or by its own name.
    known = {t.name: label for t, label in _TIER_LABEL.items()}
    expected = known[tier].format(dash="—") if tier in known else tier.lower().replace("_", " ")
    assert card["shown"] is True
    assert card["detail"] == [expected, "$ rm x", "it deletes a file"]


# ── a delegation's steps with no card ─────────────────────────────────────────────────────────────


def test_a_delegations_steps_are_drawn_though_its_card_never_was(tmp_path: Path) -> None:
    """A page that joins after a delegation's call has no card to hold its steps. The terminal draws
    them all the same, and so does the page: a row each, outside any card."""
    gone = "gone"
    frames: list[Frame] = [
        _USER,
        _step("task 2", _call("s1", "Grep", pattern="x"), gone),
        _step("task 2", _result("s1", "Grep", "a\nb\nc"), gone),
        _step("task 2", _result("s9", "Read", "a\nb\nc"), gone),
        _step("task 2", _result("s2", "Read", "exited with code 1", error=True), gone),
        _step("task 3", _call("s3", "Read", file_path="c.py"), gone),
        {"event": "done", "stop_reason": "completed", "iterations": 1, "usage": _USAGE},
    ]
    terminal = _terminal(frames)
    drawn = _drawn(frames, tmp_path)
    steps = [row for row in _rows(drawn) if row.startswith("task")]
    assert steps == [
        "task 2 · Search(x) — Found 3 matches · 1.0s",
        "task 2 · ✓ Read 3 lines",
        "task 2 · ✗ Read · exited with code 1",
        "task 3 · Read(c.py) — interrupted",
    ]
    for word in (
        "task 2 · Search(x)",
        "Found 3 matches",
        "task 2 · ✓ Read 3 lines",
        "task 2 · ✗ Read · exited with code 1",
    ):
        assert word in terminal, (word, terminal)
    assert "task 3 · Read(c.py)" in terminal
    # Each step is a muted status row with the quiet dot in its gutter, as a status line is.
    rows = [node for node in drawn["log"] if "row" in node["cls"].split()]
    step_rows = [node for node in rows if _text(node["kids"][1]).startswith("task")]
    kinds = [("status" in node["cls"].split(), _text(node["kids"][0])) for node in step_rows]
    assert kinds == [(True, "·")] * len(steps)
    # The failed step's line keeps the row's own look and adds the error colour to it.
    [failed] = [
        node["kids"][1]
        for node in step_rows
        if _text(node["kids"][1]) == "task 2 · ✗ Read · exited with code 1"
    ]
    assert sorted(failed["cls"].split()) == ["body", "err"]


def test_a_result_with_no_card_carries_its_mark_as_the_terminal_does(tmp_path: Path) -> None:
    """A page that joins mid-turn can be handed a result whose call it never saw. With no card's dot
    to say how it went, the row carries the mark the terminal prints on every receipt."""
    frames: list[Frame] = [
        _USER,
        _result("gone-1", "Read", "a\nb\nc"),
        _result("gone-2", "Read", "boom", error=True),
    ]
    terminal = _terminal(frames)
    for word in ("✓ Tool · 3 lines", "✗ Tool · boom"):
        assert word in terminal, (word, terminal)
    drawn = _drawn(frames, tmp_path)
    rows = [row for row in _rows(drawn) if row.startswith("tool result")]
    assert rows == ["tool result · ✓ 3 lines", "tool result · ✗ boom"]
    # Each is a muted row with the quiet dot in its gutter.
    log = [node for node in drawn["log"] if "row" in node["cls"].split()]
    muted = [node for node in log if _text(node["kids"][1]).startswith("tool result")]
    kinds = [("consent" in node["cls"].split(), _text(node["kids"][0])) for node in muted]
    assert kinds == [(True, "·")] * len(rows)


@pytest.mark.parametrize(
    ("orphan", "drawn_as"),
    [
        (_step("task 2", _call("s1", "Read", file_path="c.py"), "gone"), "task 2 · Read(c.py)"),
        (_result("gone", "Read", "a\nb\nc"), "tool result ·"),
    ],
    ids=["a delegation's step", "a tool's result"],
)
def test_prose_after_a_row_with_no_card_opens_below_it(
    orphan: Frame, drawn_as: str, tmp_path: Path
) -> None:
    """Every row the page adds to its transcript closes the prose group above it, so the words that
    follow are drawn below the row, in the order the terminal prints them."""
    frames: list[Frame] = [
        _USER,
        {"event": "text", "text": "before the row\n"},
        orphan,
        {"event": "text", "text": "after the row\n"},
    ]
    terminal = _terminal(frames)
    marker = "Tool · 3 lines" if orphan["event"] == "tool_result" else drawn_as
    order = [terminal.index(word) for word in ("before the row", marker, "after the row")]
    assert order == sorted(order)
    rows = _rows(_drawn(frames, tmp_path))
    [before] = [n for n, row in enumerate(rows) if "before the row" in row]
    [between] = [n for n, row in enumerate(rows) if row.startswith(drawn_as)]
    [after] = [n for n, row in enumerate(rows) if "after the row" in row]
    assert before < between < after


# ── a status message of several lines ───────────────────────────────────────────────────────────


def test_a_status_message_keeps_its_line_breaks(tmp_path: Path) -> None:
    """The terminal prints each line of a status message on a line of its own. The page's row holds
    the message whole, and its stylesheet must keep the breaks, or a browser folds them into one."""
    message = "context compacted\nkept the last 6 turns"
    frames: list[Frame] = [_USER, {"event": "status", "message": message}]
    lines = [line.strip() for line in _terminal(frames).splitlines()]
    assert "· context compacted" in lines and "kept the last 6 turns" in lines
    assert message in _rows(_drawn(frames, tmp_path))
    rule = re.search(r"\.row\.status\s*>\s*\.body\s*\{([^}]*)\}", _INDEX.read_text("utf-8"))
    assert rule is not None
    # Of a property declared twice in a rule, the last applies.
    assert re.findall(r"white-space:\s*([\w-]+)", rule.group(1))[-1:] == ["pre-wrap"]


# ── the name a tool is drawn under ───────────────────────────────────────────────────────────────

_UNNAMED_TOOLS = [
    "some_new_tool",
    "mcp__github__create_issue",
    "web3_fetch",
    "a1b",
    "x",
    "UPPER_case",
    "tool-name",
    "tool.name",
    "__",
    "",
    "ünï_cödé",
]


def test_a_tool_with_no_display_name_is_titled_as_the_terminal_titles_it(tmp_path: Path) -> None:
    names = [*_DISPLAY_NAME, *_UNNAMED_TOOLS]
    frames = [_USER, *(_call(f"c{n}", name, path="p") for n, name in enumerate(names))]
    cards = [node for node in _drawn(frames, tmp_path)["log"] if "tool" in node["cls"].split()]
    assert [_find(card, "tname")[0]["own"] for card in cards] == [_display_name(n) for n in names]
