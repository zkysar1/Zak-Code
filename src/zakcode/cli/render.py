"""Streaming TUI renderer for the CLI chat (rendering only).

Consumes a stream of :class:`~zakcode.events.AgentEvent` objects and renders them
with ``rich`` in the Zak look: a two-level marker grammar (``●`` block / ``└``
receipt) on a fixed column grid, a continuous ``│`` rail binding every result body
to its block (red under a failed tool), synthesized receipts that open with the
outcome mark and the verb (durations from an injectable monotonic clock), and a
state-colored turn receipt stamped with the wall clock (ADR-0185)::

    ● Read(src/config.py)
      └ ✓ Read 134 lines · 0.1s

    ● done · 3 iterations · 15.3k tokens · $0.023 · 41.2s · 14:23

No agent logic, no network, no provider imports — feed a fake async generator into
:meth:`StreamRenderer.render` over a ``Console`` backed by ``io.StringIO`` to test
it (pass a fake ``clock`` for exact durations).

Spacing is a small state machine (see ``docs/UX.md``): every block opens with
:meth:`StreamRenderer._gap` (one blank, coalesced) and never prints a trailing
blank; a tool result directly after its own call line skips the gap so the group
stays contiguous; the rendered transcript never contains two consecutive blank
lines. The wait line lives in the REPL layer, never here.

Two subtle pieces:

* *Fence-safe flushing* (:func:`split_on_safe_boundary`): streamed text is released
  only up to the last newline that is **not** inside an open code fence, so a
  half-written fenced block never renders.
* *Segment routing* (:func:`iter_segments`): a fence-safe ``emit`` is split into
  ordered prose / code runs; prose streams line-at-a-time in the margin, while a
  completed fenced block is rendered once via ``rich.Syntax``, never half-drawn.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import AsyncIterator, Callable
from typing import cast

from rich.console import Console
from rich.padding import Padding
from rich.syntax import Syntax
from rich.text import Text

from zakcode.cli._glyphs import _ASCII, _UNICODE, resolve_glyphs
from zakcode.cli._layout import block, rail
from zakcode.events import (
    AgentDone,
    AgentEvent,
    AgentStatus,
    AgentTaskUpdate,
    AgentTextDelta,
    AgentThinkingDelta,
    AgentToolCall,
    AgentToolProgress,
    AgentToolResult,
    AgentUsage,
)
from zakcode.usage import Usage

#: A plan checklist ROW — "[x] 1 design", "[ ] 2.1 implement" — as opposed to any other
#: bracketed line a plan tool's output may carry (a hook's "[plan-completion-verdict] …" tag).
#: Only rows decide whether a finished plan collapses (ADR-0108 / ADR-0110).
_GLYPH_ROW_RE = re.compile(r"^\[[ x~!-]\] \d")


_PLAN_HEADER_RE = re.compile(r"Current plan \((\d+)/(\d+) steps done\)")


def _plan_step_label(row: str) -> str:
    """A checklist row without its glyph or the ``<- current`` marker: what the step IS."""
    return re.sub(r"^\[.\]\s*", "", row).replace("<- current", "").strip()


def _plan_key(lines: list[str]) -> str:
    """The checklist's glyph rows joined — the identity of a drawn plan (ADR-0112), shared by
    an ``update_plan`` result and a ``task_update`` so the same plan is never drawn twice."""
    return "\n".join(ln.strip() for ln in lines if _GLYPH_ROW_RE.match(ln.strip()))


_FENCE = "```"


#: Run/Fetch output above this many lines is truncated head+tail (terminal
#: summaries like ``42 passed`` always survive).
_RUN_CAP = 12
_RUN_HEAD = 6
_RUN_TAIL = 4

#: Max diff lines shown in a result preview (then a dim-italic hidden-count row).
_DIFF_PREVIEW_LINES = 12

#: Max preview rows for Search / Glob results (then ``… +N more``).
_LIST_PREVIEW_LINES = 5

#: Max error-detail rail rows under a failed tool's receipt.
_ERROR_DETAIL_LINES = 8

#: Tool args middle-truncate at this many chars; paths keep their tail instead. A
#: command keeps more (ADR-0185): the flags at its tail are what a reader checks.
_ARG_LIMIT = 96
_COMMAND_LIMIT = 160

#: Map a tool name to the bold display name on the call line; unknown tools
#: title-case their parts (``some_tool`` -> ``SomeTool``).
_DISPLAY_NAME = {
    # Canonical names since ADR-0190 (Claude Code's). Most snake_case rows below are the
    # pre-0190 names, kept so a stored transcript from an older session renders the same;
    # ``powershell``, ``update_plan`` and ``task`` are still what those tools are called.
    "Read": "Read",
    "Write": "Write",
    "Edit": "Edit",
    "LS": "List",
    "Glob": "Glob",
    "Grep": "Search",
    "Bash": "Run",
    "WebFetch": "Fetch",
    "WebSearch": "WebSearch",
    "ScheduleWakeup": "WakeUp",
    "read_file": "Read",
    "write_file": "Write",
    "edit_file": "Edit",
    "list_dir": "List",
    "glob": "Glob",
    "grep": "Search",
    "bash": "Run",
    "powershell": "Run",
    "web_fetch": "Fetch",
    "web_search": "WebSearch",
    "todo_write": "Todo",
    "update_plan": "Todo",
    "task": "Task",
    "schedule_wakeup": "WakeUp",
}

#: Footer label per ``done.stop_reason`` (``{dash}`` resolves per console so the
#: outcome survives ASCII mode); unknown reasons print ``reason.replace("_", " ")``.
_STOP_LABEL = {
    "completed": "done",
    "max_iterations": "stopped early {dash} max iterations",
    "provider_error": "provider error",
    "doom_loop": "stopped {dash} repeating itself",
    "stuck": "stopped {dash} no progress",
    "gave_up": "stopped {dash} gave up (no output)",
    "recipe_stalled": "stopped {dash} recipe stalled",
    "skill_too_large": "stopped {dash} skill too large for this model's window",
    "veto_stall": (
        "stopped {dash} re-entry stalled: the stop hook kept sending the turn back with no progress"
    ),
    "awaiting_user": "waiting for you {dash} answer to continue",
    "restart": "restarting {dash} a newer build is installed; this session resumes there",
}


def split_on_safe_boundary(text: str) -> tuple[str, str]:
    """Split ``text`` into ``(emit, keep)`` at a fence-safe newline boundary.

    ``emit`` is the prefix safe to write to a live console now; ``keep`` is the
    remainder that must stay buffered (an incomplete final line, or text inside an
    open code fence). ``emit + keep == text`` always. A line whose stripped text
    starts with three backticks toggles the "inside a fence" state; while a fence is
    open nothing from the opening fence line onward is emitted.
    """
    if not text:
        return "", ""

    in_fence = False
    safe_end = 0
    pos = 0
    length = len(text)

    while pos < length:
        nl = text.find("\n", pos)
        if nl == -1:
            break

        line = text[pos:nl]
        if line.lstrip().startswith(_FENCE):
            if in_fence:
                in_fence = False
                safe_end = nl + 1
            else:
                in_fence = True
        elif not in_fence:
            safe_end = nl + 1

        pos = nl + 1

    return text[:safe_end], text[safe_end:]


def iter_segments(text: str) -> list[tuple[str, object]]:
    """Split a fence-safe ``text`` into ordered ``('prose', str)`` / ``('code', (lang, body))``.

    While text streams it comes from :func:`split_on_safe_boundary`, so every fence is
    closed and the lines only need *classifying*; the flush before a tool call or at the
    end of a turn can hold an open one, which then runs to the end of ``text``. The
    trailing line terminator is dropped (so ``"a\\nb\\n"`` is two lines, not three)
    while genuine blank lines are preserved.
    """
    if not text:
        return []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()

    segments: list[tuple[str, object]] = []
    prose: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.lstrip().startswith(_FENCE):
            if prose:
                segments.append(("prose", "\n".join(prose)))
                prose = []
            lang = line.lstrip()[len(_FENCE) :].strip()
            body: list[str] = []
            i += 1
            while i < n and not lines[i].lstrip().startswith(_FENCE):
                body.append(lines[i])
                i += 1
            i += 1  # skip the closing fence (or run off the end on an unclosed one)
            segments.append(("code", (lang, "\n".join(body))))
        else:
            prose.append(line)
            i += 1
    if prose:
        segments.append(("prose", "\n".join(prose)))
    return segments


def _env_glyphs() -> dict[str, str]:
    """Console-free glyph fallback for the exported helpers.

    The permission prompter calls :func:`display_call` without a renderer in hand;
    honor the forced-ASCII switch there. The encoding-probed fallback needs a real
    console and arrives via the ``glyphs`` argument instead.
    """
    return dict(_ASCII) if os.environ.get("ZAKCODE_ASCII") else dict(_UNICODE)


def _display_name(name: str) -> str:
    return _DISPLAY_NAME.get(name) or "".join(part.title() for part in name.split("_"))


def display_call(name: str, arguments: object, *, glyphs: dict[str, str] | None = None) -> Text:
    """The call headline: bold display name + dim parens + condensed argument.

    Shared by the renderer's tool-call line and the permission panel so the two can
    never drift. Commands get a dim ``$ `` prefix and middle-truncate at 160 chars;
    other args at 96; paths truncate from the left so the filename survives.
    """
    g = glyphs or _env_glyphs()
    is_command, args = _condense_args(arguments, g)
    out = Text()
    out.append(_display_name(name), style="tool.name")
    out.append("(", style="tool.paren")
    if is_command:
        out.append("$ ", style="tool.paren")
    if args:
        out.append(args, style="tool.args")
    out.append(")", style="tool.paren")
    return out


def _condense_args(arguments: object, g: dict[str, str]) -> tuple[bool, str]:
    """Condense a tool's arguments to one display string (True marks a command)."""
    ellipsis = g["ellipsis"]
    if isinstance(arguments, dict):
        command = arguments.get("command")
        if isinstance(command, str) and command:
            return True, _squeeze_middle(_one_line(command), _COMMAND_LIMIT, ellipsis)
        pattern = arguments.get("pattern")
        if isinstance(pattern, str) and pattern:
            # Search/Glob calls read "pattern in scope" when a scope is given.
            scope = ""
            for key in ("glob", "path"):
                value = arguments.get(key)
                if isinstance(value, str) and value:
                    scope = value
                    break
            text = f"{pattern} in {scope}" if scope else pattern
            return False, _squeeze_middle(_one_line(text), _ARG_LIMIT, ellipsis)
        for key in ("path", "file_path"):
            value = arguments.get(key)
            if isinstance(value, str) and value:
                return False, _squeeze_path(value, _ARG_LIMIT, ellipsis)
        for key in ("query", "url", "name"):
            value = arguments.get(key)
            if isinstance(value, str) and value:
                return False, _squeeze_middle(_one_line(value), _ARG_LIMIT, ellipsis)
        for value in arguments.values():
            if isinstance(value, str) and value:
                return False, _squeeze_middle(_one_line(value), _ARG_LIMIT, ellipsis)
        return False, ""
    return False, _squeeze_middle(_one_line(str(arguments)), _ARG_LIMIT, ellipsis)


class StreamRenderer:
    """Render an :class:`~zakcode.events.AgentEvent` stream to a ``rich`` console.

    Prose streams line-at-a-time with one ``●`` per prose group (continuations keep
    an empty gutter); a fenced code block renders once via ``rich.Syntax`` when it
    closes. A tool call and its result form one contiguous block — the bold
    headline, a ``└`` receipt synthesized per tool (with a duration from the
    injectable ``clock``), and rail-bound preview rows. The turn ends in a
    state-colored ``●`` receipt whose body begins with the outcome word. All glyphs
    resolve to cp1252-safe ASCII fallbacks when the console cannot encode them.
    """

    def __init__(
        self,
        console: Console | None = None,
        clock: Callable[[], float] | None = None,
        wall: Callable[[], float] | None = None,
    ) -> None:
        self.console = console if console is not None else Console()
        self._g = resolve_glyphs(self.console)
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        #: Wall clock (epoch seconds) for the footer's ``HH:MM`` stamp — injectable like
        #: the monotonic clock so tests never read the real time of day.
        self._wall: Callable[[], float] = wall if wall is not None else time.time
        self._text_buffer = ""
        self._usage = Usage()
        #: tool_use_id -> display name (receipts are synthesized per display name).
        self._tool_names: dict[str, str] = {}
        #: tool_use_id -> clock() at the call line (keyed by id — parallel calls exist).
        self._tool_started: dict[str, float] = {}
        #: id of the most recently printed call line — only its own result may bind
        #: contiguously beneath it; any other result detaches and names its tool.
        self._last_call_id: str | None = None
        #: A running delegation's steps (ADR-0435), keyed by the delegation's call id, the
        #: sub-agent's label and the sub-agent's own tool_use_id, since the sub-agents of one
        #: batch can mint the same ids: the call's display name and clock() at its line, and the
        #: sub-agent call printed last, which alone binds its result beneath it (the same rule,
        #: one level in).
        self._sub_names: dict[tuple[str, str, str], str] = {}
        self._sub_started: dict[tuple[str, str, str], float] = {}
        self._last_sub_call: tuple[str, str, str] | None = None
        self._turn_start = 0.0
        #: Whether this turn's footer says how long it took (``render(timed=...)``).
        self._timed = True
        self._assistant_marked = False
        #: has this turn already announced that the model is reasoning? A reasoning
        #: model emits hundreds of thinking deltas; the CLI announces the PHASE once
        #: and then stays quiet, rather than streaming the model's scratchpad into
        #: the transcript (the web client renders it incrementally in its own region).
        self._thinking_marked = False
        #: was the last physical line written blank (gaps coalesce through _gap).
        self._at_blank = False
        #: None | "prose" | "code" | "tool_call" | "tool_progress" | "tool" | "status".
        self._last_block: str | None = None
        #: The most recent turn's terminal event (set by render()); the REPL reads it for
        #: post-turn signals like the zakpick advisory. None before the first turn.
        self.last_done: AgentDone | None = None
        #: Glyph rows of the last plan drawn — from an update_plan result or a task_update —
        #: so a harness plan change is drawn once and a repeat stays silent (ADR-0112).
        self._last_plan_key = ""

    async def render(
        self, events: AsyncIterator[AgentEvent], *, timed: bool = True
    ) -> AgentDone | None:
        """Consume ``events``, render them, and return the final ``AgentDone`` (or None).

        ``timed=False`` leaves the turn's length out of its footer: for a turn whose start this
        renderer never saw, such as one a cockpit pane joins half-way through (ADR-0352). A
        length measured from the middle would read as a short turn.
        """
        done: AgentDone | None = None
        self._timed = timed
        self._turn_start = self._clock()
        self._at_blank = False
        self._last_block = None
        self._assistant_marked = False
        self._thinking_marked = False

        async for event in events:
            if isinstance(event, AgentTextDelta):
                self._on_text_delta(event.text)
            elif isinstance(event, AgentThinkingDelta):
                self._on_thinking_delta()
            elif isinstance(event, AgentToolCall):
                self._on_tool_call(event)
            elif isinstance(event, AgentToolResult):
                self._on_tool_result(event)
            elif isinstance(event, AgentToolProgress):
                self._on_tool_progress(event)
            elif isinstance(event, AgentTaskUpdate):
                self._on_task_update(event)
            elif isinstance(event, AgentStatus):
                self._on_status(event)
            elif isinstance(event, AgentUsage):
                self._on_usage(event)
            elif isinstance(event, AgentDone):
                done = event
                break

        self._flush_remaining_text()
        if done is not None:
            self._print_footer(done)
        # Stash the terminal event so the REPL can read post-turn signals (the zakpick routing
        # fields for the advisory) without threading it back through _drive_stream's bool return.
        # The attribute doc lives at the __init__ declaration.
        self.last_done = done
        return done

    # -- the blank-line state machine -----------------------------------------

    def _gap(self) -> None:
        """Print one separating blank line iff the last line written was not blank."""
        if not self._at_blank:
            self.console.print()
            self._at_blank = True

    def _out(self, renderable: object) -> None:
        """Print a content row (the bottom line is no longer blank)."""
        self.console.print(renderable)
        self._at_blank = False

    # -- per-event handlers ----------------------------------------------------

    def _on_text_delta(self, text: str) -> None:
        self._text_buffer += text
        emit, keep = split_on_safe_boundary(self._text_buffer)
        self._text_buffer = keep
        if emit:
            self._render_stream_text(emit)

    def _render_stream_text(self, text: str) -> None:
        for kind, payload in iter_segments(text):
            if kind == "code":
                lang, body = cast("tuple[str, str]", payload)
                self._print_code(lang, body)
            else:
                self._print_prose(cast("str", payload))

    def _print_prose(self, prose: str) -> None:
        for line in prose.split("\n"):
            if line.strip() == "":
                # model blank lines never print directly; runs collapse to one gap
                self._gap()
                continue
            rendered = _inline_md(line, self._g)
            if rendered is None:
                # A horizontal rule: the transcript draws no rules (docs/UX.md); the
                # section break it means is the gap itself.
                self._gap()
                continue
            if not self._assistant_marked:
                self._gap()
                self._out(
                    block(
                        self.console,
                        rendered,
                        marker=self._g["marker"],
                        marker_style="assistant.marker",
                    )
                )
                self._assistant_marked = True
            else:
                if line.lstrip().startswith("#"):
                    self._gap()  # headings force a blank line above
                self._out(block(self.console, rendered))
            self._last_block = "prose"

    def _print_code(self, lang: str, body: str) -> None:
        # Assistant code blocks are the assistant's voice, not a tool region: no
        # rail — a gap above, a dim language tag at col 4, the body at col 6.
        if not body.strip():
            return
        self._gap()
        if lang:
            self._out(
                block(
                    self.console,
                    Text(lang, style="code.tag"),
                    marker=self._g["dot"],
                    marker_style="code.tag",
                    indent=4,
                )
            )
        syntax = Syntax(
            body,
            lang or "text",
            theme="ansi_dark",
            background_color="default",
            word_wrap=True,
        )
        self._out(Padding(syntax, (0, 0, 0, 6)))
        self._last_block = "code"
        self._assistant_marked = False

    def _on_tool_call(self, event: AgentToolCall) -> None:
        # A pre-tool sentence without a trailing newline is still buffered; flush it
        # so prose always precedes its tool block (the stream's text content block is
        # complete once a tool call is emitted — no future delta can extend it).
        self._flush_remaining_text()
        self._gap()
        self._tool_names[event.id] = _display_name(event.name)
        self._tool_started[event.id] = self._clock()
        self._last_call_id = event.id
        self._out(
            block(
                self.console,
                display_call(event.name, event.arguments, glyphs=self._g),
                marker=self._g["marker_tool"],
                marker_style="tool.marker",
            )
        )
        self._last_block = "tool_call"
        self._assistant_marked = False

    def _on_tool_result(self, event: AgentToolResult) -> None:
        # Group binding: a result stays contiguous only under its OWN call line —
        # an interleaved/out-of-order result detaches and names its tool instead. The steps
        # a delegation drew under its call line keep that binding (ADR-0435).
        attached = (
            self._last_block in ("tool_call", "tool_progress")
            and event.tool_use_id == self._last_call_id
        )
        if not attached:
            self._gap()
        self._last_call_id = None
        name = self._tool_names.pop(event.tool_use_id, "")
        started = self._tool_started.pop(event.tool_use_id, None)
        duration = "" if started is None else _fmt_duration(self._clock() - started)
        output = str(event.output)
        lines = output.splitlines()
        if name == "Todo" and not event.is_error:
            self._last_plan_key = _plan_key(lines)

        summary, rows = self._synthesize_result(name or "Tool", lines, is_error=event.is_error)
        if not attached and event.is_error:
            # A success receipt names its tool in the verb (ADR-0185); a failure's first
            # line does not, so a detached failure still says whose it is.
            head = Text.assemble((self._g["fail"] + " ", "err"), (name or "Tool", "err"))
            head.append(f" {self._g['dot']} ", style="result.summary")
            head.append_text(summary[2:])
            summary = head
        if duration:
            summary.append(f" {self._g['dot']} {duration}", style="result.summary")
        self._out(
            block(
                self.console,
                summary,
                marker=self._g["elbow"],
                marker_style="result.connector",
                indent=4,
            )
        )
        if rows:
            bar_style = "tool.bar.err" if event.is_error else "tool.bar"
            self._out(rail(self.console, rows, bar_style=bar_style))
        self._last_block = "tool"

    def _on_tool_progress(self, event: AgentToolProgress) -> None:
        """Draw one step of a running delegation under its call line (ADR-0435).

        The block grammar one level in: a sub-agent's call is a ``●`` line at col 4 and its
        result a ``└`` receipt at col 6 beneath it, so the call line of a delegation fills
        with what its sub-agents do instead of standing alone until the summary returns. No
        rail rows: the receipt says what happened, and the delegation's own result still
        closes the block. In a batch each line names its sub-agent (``task 2 · Read(…)``).
        """
        step = event.step
        g = self._g
        label = Text(f"{event.agent} {g['dot']} ", style="result.summary") if event.agent else None
        if isinstance(step, AgentToolCall):
            key = (event.tool_use_id, event.agent, step.id)
            self._sub_names[key] = _display_name(step.name)
            self._sub_started[key] = self._clock()
            self._last_sub_call = key
            head = display_call(step.name, step.arguments, glyphs=g)
            if label is not None:
                head = Text.assemble(label, head)
            self._out(
                block(
                    self.console,
                    head,
                    marker=g["marker_tool"],
                    marker_style="result.connector",
                    indent=4,
                )
            )
        else:
            key = (event.tool_use_id, event.agent, step.tool_use_id)
            attached = self._last_block == "tool_progress" and key == self._last_sub_call
            self._last_sub_call = None
            name = self._sub_names.pop(key, "") or _display_name(step.name)
            started = self._sub_started.pop(key, None)
            lines = str(step.output).splitlines()
            summary, _rows = self._synthesize_result(name or "Tool", lines, is_error=step.is_error)
            if not attached and step.is_error:
                # As at the top level: a detached failure still says whose it is.
                head = Text.assemble((g["fail"] + " ", "err"), (name or "Tool", "err"))
                head.append(f" {g['dot']} ", style="result.summary")
                head.append_text(summary[2:])
                summary = head
            if not attached and label is not None:
                summary = Text.assemble(label, summary)
            if started is not None:
                took = _fmt_duration(self._clock() - started)
                summary.append(f" {g['dot']} {took}", style="result.summary")
            self._out(
                block(
                    self.console,
                    summary,
                    marker=g["elbow"],
                    marker_style="result.connector",
                    indent=6,
                )
            )
        self._last_block = "tool_progress"

    def _on_task_update(self, event: AgentTaskUpdate) -> None:
        """Draw a plan the HARNESS changed (ADR-0112).

        The Todo block normally rides an ``update_plan`` tool result. A request anchor, a
        skill skeleton or an investigation splice changes the plan with no tool call, and
        until this branch existed the CLI showed nothing for them — "I have not seen it make
        a plan all session" while the loop was planting one on every deep turn. Deduplicated
        on the checklist's glyph rows, so a ``task_update`` that repeats the plan just drawn
        from an ``update_plan`` result stays silent.
        """
        lines = event.plan.splitlines()
        key = _plan_key(lines)
        if not key or key == self._last_plan_key:
            return
        self._last_plan_key = key
        self._flush_remaining_text()
        self._gap()
        summary, rows = self._synthesize_result("Todo", lines, is_error=False)
        self._out(
            block(
                self.console,
                summary,
                marker=self._g["elbow"],
                marker_style="result.connector",
                indent=4,
            )
        )
        if rows:
            self._out(rail(self.console, rows, bar_style="tool.bar"))
        self._last_block = "tool"

    def _synthesize_result(
        self, name: str, lines: list[str], *, is_error: bool
    ) -> tuple[Text, list[Text]]:
        """The ``└`` receipt summary + the rail rows beneath it, per display name.

        Every receipt opens with its outcome mark and reads as a sentence that names the
        tool (ADR-0185): ``✓ Read 134 lines``, ``✓ Found 3 matches``, ``✓ Ran · 5 lines``,
        ``✗ exited with code 1`` — so the eye never has to travel up to learn what happened.
        """
        summary, rows = self._result_body(name, lines, is_error=is_error)
        if is_error:
            return summary, rows
        marked = Text.assemble((self._g["ok"] + " ", "ok"))
        marked.append_text(summary)
        return marked, rows

    def _result_body(
        self, name: str, lines: list[str], *, is_error: bool
    ) -> tuple[Text, list[Text]]:
        g = self._g
        n = len(lines)

        if is_error:
            # Errors restructure, not just recolor: ✗ first line on the receipt,
            # detail rows at full fg behind a (red) rail. Truncation always marked.
            first = lines[0] if lines else "error"
            summary = Text.assemble((g["fail"] + " ", "err"), (first, "err"))
            rows = [Text(ln, style="err.body") for ln in lines[1 : 1 + _ERROR_DETAIL_LINES]]
            hidden = len(lines) - 1 - _ERROR_DETAIL_LINES
            if hidden > 0:
                rows.append(
                    Text(f"{g['ellipsis']} +{_plural(hidden, 'line')}", style="result.more")
                )
            return summary, rows

        if name in ("Run", "Fetch"):
            label = _plural(n, "line") if n else "no output"
            label = f"Fetched {label}" if name == "Fetch" else f"Ran {g['dot']} {label}"
            if n > _RUN_CAP:
                hidden = n - _RUN_HEAD - _RUN_TAIL
                rows = [Text(ln, style="result.output") for ln in lines[:_RUN_HEAD]]
                rows.append(
                    Text(
                        f"{g['ellipsis']} +{_plural(hidden, 'line')} {g['ellipsis']}",
                        style="result.more",
                    )
                )
                rows += [Text(ln, style="result.output") for ln in lines[-_RUN_TAIL:]]
            else:
                rows = [Text(ln, style="result.output") for ln in lines]
            return Text(label, style="result.summary"), rows

        if name == "Search":
            summary = Text(f"Found {_plural(n, 'match', 'matches')}", style="result.summary")
            rows = [Text(ln, style="result.output") for ln in lines[:_LIST_PREVIEW_LINES]]
            if n > _LIST_PREVIEW_LINES:
                more = n - _LIST_PREVIEW_LINES
                rows.append(Text(f"{g['ellipsis']} +{more} more", style="result.more"))
            return summary, rows

        if name == "Glob":
            summary = Text(f"Found {_plural(n, 'file')}", style="result.summary")
            rows = [Text(ln, style="result.output") for ln in lines[:_LIST_PREVIEW_LINES]]
            if n > _LIST_PREVIEW_LINES:
                more = n - _LIST_PREVIEW_LINES
                rows.append(Text(f"{g['ellipsis']} +{more} more", style="result.more"))
            return summary, rows

        if name == "Edit":
            diff_rows = _diff_preview("\n".join(lines), glyphs=g)
            if diff_rows is not None:
                adds = sum(1 for ln in lines if ln.startswith("+") and not ln.startswith("+++"))
                dels = sum(1 for ln in lines if ln.startswith("-") and not ln.startswith("---"))
                return Text(f"Updated +{adds} -{dels}", style="result.summary"), diff_rows
            return Text(f"Edited {g['dot']} {_plural(n, 'line')}", style="result.summary"), []

        if name == "Write":
            return Text("Written", style="result.summary"), []

        if name == "Todo":
            items = [ln for ln in lines if ln.strip()]
            # A finished plan — every step done or cancelled — collapses to one line so the
            # completed checklist does not linger under the answer (ADR-0108). The real
            # update_plan render is indented and carries a "Current plan (F/T …)" header,
            # so judge the glyph rows only; a partial plan renders every row as before.
            # Glyph rows only: a bracketed provenance tag ("[plan-completion-verdict] …") in
            # this list kept a finished plan from collapsing (measured 2026-09-05, ADR-0110).
            steps = [ln.strip() for ln in lines if _GLYPH_ROW_RE.match(ln.strip())]
            if steps and all(s.startswith(("[x] ", "[-] ")) for s in steps):
                collapsed = f"Plan complete {g['dot']} {_plural(len(steps), 'step')}"
                return Text(collapsed, style="result.summary"), []
            if steps:
                # A PARTIAL plan collapses too (ADR-0124): progress plus the step in hand.
                # Forty rows on every edit buried the work under the checklist; the full
                # plan is one `/todo` away.
                head = _PLAN_HEADER_RE.search("\n".join(lines))
                label = f"Plan {g['dot']} " + (
                    f"{head.group(1)}/{head.group(2)} steps"
                    if head
                    else _plural(len(steps), "step")
                )
                # The step in hand is the one the render marks `<- current`; a checklist
                # without the marker falls back to its first in-progress row.
                current = next((row for row in steps if "<- current" in row), None)
                if current is None:
                    current = next((row for row in steps if row.startswith("[~] ")), None)
                if current is not None:
                    label += f" {g['dot']} current: {_plan_step_label(current)[:80]}"
                return Text(label, style="result.summary"), []
            rows = [self._todo_row(ln) for ln in lines]
            return Text(
                f"Plan {g['dot']} {_plural(len(items), 'item')}", style="result.summary"
            ), rows

        # Read / List: a verb and a count, no preview. Any other tool: its name and a count.
        if name == "Read":
            return Text(f"Read {_plural(n, 'line')}", style="result.summary"), []
        if name == "List":
            return Text(f"Listed {_plural(n, 'entry', 'entries')}", style="result.summary"), []
        return Text(f"{name} {g['dot']} {_plural(n, 'line')}", style="result.summary"), []

    def _todo_row(self, line: str) -> Text:
        # Format-tolerant: only "[x] " / "[ ] " prefixes glyph-map; others pass through.
        if line.startswith("[x] "):
            return Text.assemble(
                (self._g["todo_done"] + " ", "todo.done"), (line[4:], "result.output")
            )
        if line.startswith("[ ] "):
            return Text.assemble(
                (self._g["todo_open"] + " ", "todo.open"), (line[4:], "result.output")
            )
        return Text(line, style="result.output")

    def _on_thinking_delta(self) -> None:
        """Announce the reasoning PHASE once per turn, then stay silent.

        Takes no text on purpose. A reasoning model emits hundreds of thinking
        deltas over a phase that can run for minutes, and piping that scratchpad
        into a terminal transcript would bury the answer it precedes — and blur the
        one line this feature exists to keep sharp, that reasoning is not assistant
        output. What the CLI user actually needs is the difference between "hung"
        and "working", which one marker supplies; the web client, which has its own
        region to put it in, renders the content incrementally.
        """
        if self._thinking_marked:
            return
        self._thinking_marked = True
        self._flush_remaining_text()
        self._gap()
        self._out(
            block(
                self.console,
                Text("thinking…", style="status"),
                marker=self._g["dot"],
                marker_style="status",
            )
        )
        self._last_block = "status"
        self._assistant_marked = False

    def _on_status(self, event: AgentStatus) -> None:
        self._flush_remaining_text()  # buffered prose precedes the notice (see _on_tool_call)
        self._gap()
        self._out(
            block(
                self.console,
                Text(event.message, style="status"),
                marker=self._g["dot"],
                marker_style="status",
            )
        )
        self._last_block = "status"
        self._assistant_marked = False

    def _on_usage(self, event: AgentUsage) -> None:
        self._usage = self._usage + event.usage

    # -- helpers ----------------------------------------------------------------

    def _flush_remaining_text(self) -> None:
        if self._text_buffer:
            self._render_stream_text(self._text_buffer)
            self._text_buffer = ""

    def _print_footer(self, done: AgentDone) -> None:
        usage = done.usage if done.usage.total_tokens else self._usage
        g = self._g
        label, marker_style = self._stop_label(done)
        sep = f" {g['dot']} "
        # Prompt-cache visibility (ADR-0021): when the backend reports cache-read tokens,
        # show what share of the prompt side was served from cache — the at-a-glance
        # signal that a big token number was mostly discounted re-sends, and (when it
        # reads 0% on a caching-capable backend) the diagnostic that caching is NOT
        # hitting. Silent when zero: no annotation, no clutter.
        tokens_item = _humanize_tokens(usage.total_tokens)
        if usage.cache_read_tokens and usage.prompt_tokens:
            share = round(100 * usage.cache_read_tokens / usage.prompt_tokens)
            tokens_item += f" ({share}% cached)"
        elif usage.cache_unsplit_tokens and usage.prompt_tokens:
            # A gateway that reports the cached prompt only in its total (ADR-0294): the tokens
            # were cached, but a read cannot be told from a write, so the share is not a hit rate
            # and the footer says so.
            share = round(100 * usage.cache_unsplit_tokens / usage.prompt_tokens)
            tokens_item += f" ({share}% cached, read/write unknown)"
        items = [
            label,
            f"{done.iterations} iterations",
            tokens_item,
            cost_text(usage, _fmt_cost(usage.cost_usd)),
        ]
        if self._timed:
            items.append(_fmt_duration(self._clock() - self._turn_start))
        # When the turn ended, wall clock (ADR-0185): with the operator's line stamped too,
        # every turn shows its time bracket.
        items.append(time.strftime("%H:%M", time.localtime(self._wall())))
        body = Text(sep.join(items), style="footer")
        self._gap()
        self._out(block(self.console, body, marker=g["marker"], marker_style=marker_style))

    def _stop_label(self, done: AgentDone) -> tuple[str, str]:
        """The footer's leading outcome word(s) + the marker's state style (``stop_label``)."""
        return stop_label(
            done.stop_reason, done.degraded, done.open_steps, done.error, dash=self._g["dash"]
        )


def stop_label(
    reason: str, degraded: bool, open_steps: int, error: str, *, dash: str
) -> tuple[str, str]:
    """A turn footer's leading outcome word(s) + its marker's state style.

    Takes the done frame's fields rather than the frame, so a turn end the session kept is drawn
    in the same words when a saved conversation is drawn again (ADR-0361). A turn that ended with
    plan steps still open says so here (ADR-0115): "done — struggled" alone read as finished to a
    user watching a 14-step plan stop at 9/14.
    """
    label, style = _stop_label_base(reason, degraded, open_steps, error, dash)
    if open_steps:
        label += f" {dash} {open_steps} plan step(s) left open"
    return label, style


def _stop_label_base(
    reason: str, degraded: bool, open_steps: int, error: str, dash: str
) -> tuple[str, str]:
    template = _STOP_LABEL.get(reason)
    label = template.format(dash=dash) if template is not None else reason.replace("_", " ")
    if reason == "completed":
        # A degraded completion (the turn engaged failure recovery — a stuck nudge,
        # a truncation continuation, a plan left unresolved) must not print an
        # indistinguishable clean "done": the flag was computed and then silently
        # dropped here, so a nudged give-up looked identical to a good turn
        # (field incident 2026-08-25).
        #
        # But one blanket word over-reaches the other way (ADR-0122). That incident was a
        # give-up, and give-ups got their OWN terminal the next day (``gave_up``), so the
        # blanket is residue. Every OTHER degraded completion is a rail that fired and then
        # let the turn FINISH — the stuck ladder's step-back, a length continuation, a
        # capped cascade — which is the harness working, not the model failing. Exactly one
        # degraded path leaves real work owing, and it is already the one ``open_steps``
        # reports. So split there: work left open is a struggle, work finished behind a rail
        # is a recovery. Both stay ``warn`` — the operator still sees that something fired.
        if degraded:
            word = "struggled" if open_steps else "recovered"
            return f"done {dash} {word}", "warn"
        return label, "ok"
    if reason in ("provider_error", "skill_too_large"):
        if error:
            label += f" {dash} {error.splitlines()[0]}"
        return label, "err"
    return label, "warn"


#: A horizontal rule on a line of its own: the section break it means is a gap.
_RULE_RE = re.compile(r"^(?:-{3,}|\*{3,}|_{3,})$")
_LINK_RE = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)\)")
#: Inline span delimiters, longest first. A span needs a word boundary on both sides
#: (``snake_case``, ``2*3*4`` and ``a*b*c`` stay literal), no space inside the delimiters
#: (``2 * 3``), a letter or digit in its content (``*/*``, ``**/*.py`` stay literal), no
#: file extension after the closer (``__init__.py``), never its own delimiter inside
#: (``**/*.py and src/**/*.py`` cannot pair across the globs), and ``__`` never wraps a bare
#: identifier (``__str__``) — in a coding transcript those are names, not emphasis
#: (fresh-eyes review of ADR-0185).
_SPAN_TOKENS: tuple[tuple[str, str], ...] = (
    ("***", "bold italic"),
    ("**", "bold"),
    ("__", "bold"),
    ("~~", "md.strike"),
    ("*", "md.italic"),
    ("_", "md.italic"),
)


def _inline_md(line: str, glyphs: dict[str, str]) -> Text | None:
    """Render one prose line with lightweight inline markdown, or ``None`` for a rule.

    Handles list bullets (``- ``/``* `` -> the bullet glyph), ATX headings (``##`` ->
    ``md.h``), block quotes (``> `` -> ``md.quote``), a lone rule (``---`` -> None, the
    caller draws the gap) and the inline spans of :func:`_inline_spans`. Built by hand
    with ``Text.append`` so model text can never inject rich console markup (the
    markup=False safety we rely on).
    """
    stripped = line.lstrip(" ")
    lead = line[: len(line) - len(stripped)]
    out = Text(lead)
    if _RULE_RE.match(stripped.rstrip()):
        return None
    if stripped[:2] in ("- ", "* "):
        out.append(glyphs["bullet"] + " ", style="md.bullet")
        out.append_text(_inline_spans(stripped[2:]))
        return out
    if stripped.startswith("#"):
        body = _inline_spans(stripped.lstrip("#").lstrip())
        body.stylize("md.h")
        out.append_text(body)
        return out
    if stripped.startswith("> "):
        body = _inline_spans(stripped[2:])
        body.stylize("md.quote")
        out.append_text(body)
        return out
    out.append_text(_inline_spans(stripped))
    return out


def _span_at(text: str, i: int) -> tuple[Text, int] | None:
    """The styled span opening at ``text[i]`` and the index after it, else None."""
    ch = text[i]
    if ch == "`":
        end = text.find("`", i + 1)
        return (Text(text[i + 1 : end], style="md.code"), end + 1) if end != -1 else None
    if ch == "[":
        m = _LINK_RE.match(text, i)
        if m is None:
            return None
        label, url = m.group(1), m.group(2)
        span = Text(label, style="md.link")
        if url != label:
            span.append(f" ({url})", style="md.link.url")
        return span, m.end()
    for token, style in _SPAN_TOKENS:
        if not text.startswith(token, i):
            continue
        start = i + len(token)
        end = text.find(token, start)
        after = end + len(token)
        content = text[start:end]
        if (
            end <= start  # unclosed, or nothing between the delimiters
            or text[start].isspace()
            or text[end - 1].isspace()
            or not any(c.isalnum() for c in content)
            or token[0] in content  # ``**/*.py and src/**/*.py``: never pair across a glob
            or (i > 0 and (_word_char(text[i - 1]) or text[i - 1] == token[0]))
            or (after < len(text) and (_word_char(text[after]) or text[after] == token[0]))
            or (after + 1 < len(text) and text[after] == "." and text[after + 1].isalnum())
            or (token == "__" and content.replace("_", "").isalnum())
        ):
            continue  # a shorter token may still open here (``**/*.py`` -> ``*``)
        return Text(content, style=style), after
    return None


def _word_char(c: str) -> bool:
    return c.isalnum() or c == "_"


def _inline_spans(text: str) -> Text:
    """Parse non-nested inline markdown into a styled Text (ADR-0185).

    ``**bold**`` / ``__bold__``, ``*italic*`` / ``_italic_`` (word-bounded, so
    ``snake_case`` and ``2 * 3`` stay literal), ``~~strike~~``, ``[label](url)`` (label
    underlined, the url dim in parens) and ``` `code` ```. Built by hand with
    ``Text.append`` so model text can never inject rich console markup.
    """
    out = Text()
    i, n = 0, len(text)
    while i < n:
        span = _span_at(text, i) if text[i] in "`[*_~" else None
        if span is not None:
            out.append_text(span[0])
            i = span[1]
            continue
        out.append(text[i])
        i += 1
    return out


def _diff_preview(output: str, *, glyphs: dict[str, str] | None = None) -> list[Text] | None:
    """Rail rows for a colored unified-diff preview, or ``None`` if not a diff.

    Gated on a real unified-diff SIGNATURE — an ``@@`` hunk header, or a ``--- ``/``+++ ``
    file-header pair — before colorizing. Without the gate, ordinary tool output whose
    lines merely begin with ``-``/``+`` (markdown bullets, an ``ls -l`` listing, a file
    read) was mis-painted as a red/green diff and truncated; the signature gate prevents
    that false positive. Truncation is always marked (``… +N lines``), never silent.
    """
    lines = output.splitlines()
    has_hunk = any(ln.startswith("@@") for ln in lines)
    has_file_headers = any(ln.startswith("--- ") for ln in lines) and any(
        ln.startswith("+++ ") for ln in lines
    )
    if not (has_hunk or has_file_headers):
        return None
    diff_lines = [ln for ln in lines if ln[:1] in ("+", "-", "@")]
    if len(diff_lines) < 2:
        return None
    g = glyphs or _env_glyphs()
    rows: list[Text] = []
    for ln in lines[:_DIFF_PREVIEW_LINES]:
        if ln.startswith(("@@", "---", "+++")):
            style = "diff.meta"
        elif ln.startswith("+"):
            style = "diff.add"
        elif ln.startswith("-"):
            style = "diff.del"
        else:
            style = "diff.ctx"
        # Style as a SPAN, not the Text's base style: the rail grid left-justifies
        # rows, and base-styled pad spaces would smear the add/del background band
        # past the text — the spec pins bands to text extent only.
        row = Text()
        row.append(ln, style=style)
        rows.append(row)
    if len(lines) > _DIFF_PREVIEW_LINES:
        hidden = len(lines) - _DIFF_PREVIEW_LINES
        rows.append(Text(f"{g['ellipsis']} +{_plural(hidden, 'line')}", style="result.more"))
    return rows


def _one_line(text: str) -> str:
    return text.splitlines()[0] if "\n" in text else text


def _squeeze_middle(text: str, limit: int, ellipsis: str) -> str:
    """Middle-truncate: queries/commands keep their head AND their tail."""
    if len(text) <= limit:
        return text
    head = (limit - 1) // 2
    tail = limit - 1 - head
    return text[:head] + ellipsis + text[-tail:]


def _squeeze_path(path: str, limit: int, ellipsis: str) -> str:
    """Left-truncate with a leading ellipsis so the filename survives."""
    if len(path) <= limit:
        return path
    return ellipsis + path[-(limit - 1) :]


def _plural(n: int, noun: str, plural: str | None = None) -> str:
    return f"{n} {noun if n == 1 else (plural or noun + 's')}"


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{int(seconds // 60)}m {int(seconds % 60)}s"


def _fmt_cost(cost: float) -> str:
    # :.4f with trailing zeros stripped down to a minimum of 2 decimals:
    # 0.0230 -> $0.023, 0.0004 -> $0.0004, 0.0 -> $0.00, 1.5 -> $1.50.
    whole, frac = f"{cost:.4f}".split(".")
    frac = frac.rstrip("0")
    if len(frac) < 2:
        frac = frac.ljust(2, "0")
    return f"${whole}.{frac}"


def cost_text(usage: Usage, figure: str) -> str:
    """What a display shows for ``usage``'s cost, given ``figure``, its ``cost_usd`` formatted.

    With ``cost_unpriced`` set, ``cost_usd`` is the sum of the calls that could be priced, so it
    is not the cost: nothing priced reads ``unpriced``, not a ``$0.00`` that looks free, and some
    priced reads as the floor it is. No rate is guessed for the rest (ADR-0302).
    """
    if not usage.cost_unpriced:
        return figure
    if usage.cost_usd > 0:
        return f"at least {figure}, some calls unpriced"
    return "unpriced"


def _humanize_tokens(n: int) -> str:
    if n < 1000:
        return f"{n} tokens"
    return f"{n / 1000:.1f}k tokens"
