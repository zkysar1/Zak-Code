"""The lifecycle hook runtime.

Hooks let the operator and plugins observe and gate the agent at defined points — most
importantly **before** and **after** each tool call. Two flavours:

* **Shell hooks** — a configured command run as an **argv array** (never through a
  shell, so model-influenced arguments can't be injected). The hook receives a JSON
  payload on **stdin** and signals via its **exit code**: ``0`` = allow, ``2`` =
  block/deny, anything else = warn-and-continue. Its stdout, if valid JSON, may
  carry a ``message`` and (for ``PreToolUse``) rewritten ``arguments``.
* **In-process callbacks** — Python callables (a plugin registers one with
  :meth:`zakcode.plugins.PluginContext.register_hook`).

The defining invariant is **error isolation**: a hook that raises, times out, or
exits weirdly is downgraded to a warning and the turn continues. One bad hook never
breaks the loop (``docs/ARCHITECTURE.md`` / ``docs/GUARDRAILS.md``).

``PreToolUse`` can *block* or *rewrite* a call; ``PostToolUse`` cannot undo one (the tool
already ran) and may add context; ``TurnEnd`` can veto the end of a turn. The text a
``SessionStart``, ``UserPromptSubmit`` or ``PreLLMCall`` hook prints is given to the model.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from zakcode._launch_env import child_environ
from zakcode._subprocess import create_group_subprocess_exec, terminate_process_tree
from zakcode.tool_names import PRE_0190_TOOL_NAMES
from zakcode.wakeup import clamp_delay
from zakcode.workspace_env import settings_env

logger = logging.getLogger("zakcode.hooks")

#: Default per-hook timeout (seconds). A hook exceeding it is killed and treated
#: as a warning, never a block — a hung hook can't wedge the turn.
DEFAULT_HOOK_TIMEOUT = 10.0


def _hook_env(drop: list[str], cwd: str) -> dict[str, str]:
    """Child env for a shell hook: ``os.environ``, then the workspace's settings ``env`` block
    (ADR-0212), minus *drop*, plus ``CLAUDE_PROJECT_DIR`` set to the workspace root
    (forward-slash form for Git Bash). That is Claude Code's hook env var — Claude-Code hooks
    read it and reference scripts through it; Claude Code sets it, so we do too.

    The scrub comes after the block and ``CLAUDE_PROJECT_DIR`` after both, so a settings file
    can neither hand a hook a provider key nor tell it the project lives somewhere else. A
    payload with no ``cwd`` names no workspace, so there is no block to read.
    """
    env = child_environ()
    if cwd:
        env.update(settings_env(cwd))
    for name in drop:
        env.pop(name, None)
    if cwd:
        env["CLAUDE_PROJECT_DIR"] = cwd.replace("\\", "/")
    return env


class HookEvent(StrEnum):
    """Lifecycle points a hook can fire on.

    The tool-use pair (M2) gates each tool call. ``PRE_LLM_CALL`` fires before every
    model completion and is the *context-injection* seam: its hooks return text that
    is folded into the turn as an ephemeral tail message (never persisted, after all
    cached content — so prompt caching is preserved). It is the plug a memory-recall
    layer, a RAG step, or a self-learning framework's retrieval script uses.
    """

    PRE_TOOL_USE = "PreToolUse"
    POST_TOOL_USE = "PostToolUse"
    PRE_LLM_CALL = "PreLLMCall"
    # Session-lifecycle events: a host automation (e.g. a self-learning framework's prime /
    # encode / serialize step) registers here. They cannot block or rewrite anything, and
    # they are observe-only with ONE exception (ADR-0211): what a SESSION_START shell hook
    # prints on exit 0 is handed to the model once, as Claude Code does with it — see
    # HookManager.fire.
    SESSION_START = "SessionStart"
    SESSION_END = "SessionEnd"
    PRE_COMPACT = "PreCompact"
    # Fired (observe-only) when a skill is invoked, carrying the chosen skill name and the
    # triggering query in the LifecyclePayload ``data`` map. The seam a learning layer records
    # (query -> skill) from to learn habitual skill preferences (it does NOT pick skills).
    ON_SKILL_SELECTED = "OnSkillSelected"
    # Fired when the loop is about to end a turn. Unlike lifecycle events (never blocking)
    # and unlike PRE_TOOL_USE (which gates individual tool calls), TURN_END gates the
    # turn's exit. A BLOCK decision vetoes the stop, injects a continuation prompt, and
    # re-enters the iteration loop.
    TURN_END = "TurnEnd"
    # Fired ONCE at the user-message boundary (before the turn's model calls), carrying the
    # raw ``prompt`` text. Its hooks return text to fold into the turn (injection only;
    # exit-2 prompt-blocking is a documented follow-up). Mirrors Claude Code's UserPromptSubmit;
    # the seam a host framework's user-prompt retrieval/inject hook plugs into.
    USER_PROMPT_SUBMIT = "UserPromptSubmit"
    # Zak Code's own event, which Claude Code does not have (ADR-0270): fired by the served
    # run's perception intake (``POST /observe``) once per accepted CHANGE frame, after the
    # frame is staged. Observe-only, like the session events, with one difference: its exit
    # code is read, because it is the only evidence the intake has that the host took the
    # frame (see HookManager.deliver_observation). Declare it in ``.zakcode/settings.json``,
    # the settings file Claude Code never reads.
    OBSERVATION_RECEIVED = "ObservationReceived"


class HookDecision(StrEnum):
    """A single hook's verdict."""

    ALLOW = "allow"
    BLOCK = "block"
    WARN = "warn"


class HookResult(BaseModel):
    """The aggregate outcome of running all hooks for one event.

    ``blocked`` is ``True`` iff some ``PreToolUse`` hook vetoed the call. ``messages``
    collects any human-facing notes (from blocks and warns). ``mutated_arguments``,
    when set, is the tool input after ``PreToolUse`` rewrites — the caller passes it
    to the tool in place of the original.
    """

    decision: HookDecision = HookDecision.ALLOW
    messages: list[str] = Field(default_factory=list)
    mutated_arguments: dict[str, Any] | None = None
    #: Claude Code PostToolUse ``hookSpecificOutput.additionalContext`` — text a hook injects into
    #: the conversation after the tool result. Carried on the ALLOW path; empty otherwise.
    additional_context: str = ""

    @property
    def blocked(self) -> bool:
        return self.decision is HookDecision.BLOCK

    @property
    def message(self) -> str:
        """All collected messages joined into one human-readable string."""
        return "; ".join(m for m in self.messages if m)


class HookPayload(BaseModel):
    """The JSON document handed to a tool-gate hook (on stdin for shell hooks).

    Shell hooks are serialized with ``by_alias=True`` so the wire shape matches the **Claude
    Code hook contract** — ``tool_input`` (not ``arguments``) and a top-level ``session_id`` —
    which host frameworks read (e.g. ``tool_input.command``, ``session_id`` to
    resolve the agent and inject env). The in-process attribute stays ``arguments``.

    The wire goes one step further than the alias (:func:`wire_payload`, ADR-0071): a tool
    with a Claude Code counterpart is NAMED as that counterpart (since ADR-0190 the canonical
    names already are Claude Code's; ``update_plan`` still travels as ``TodoWrite``) and the
    file tools' ``path`` travels as ``file_path``, resolved against the workspace the way the
    tool will resolve it — so a hook written against Claude Code's ``Write`` /
    ``tool_input.file_path`` judges the path Zak Code is about to touch instead of approving
    a shape it does not recognise. In-process hooks keep the Zak names and keys.

    The wire also carries the fields Claude Code hands EVERY hook (ADR-0210):
    ``hook_event_name``, which a script shared between events dispatches on, and
    ``transcript_path``; and on PostToolUse Claude Code's ``tool_response``
    (:func:`claude_code_tool_response`). ``output`` / ``is_error`` stay beside it as Zak
    Code's own keys.
    """

    event: HookEvent
    tool_name: str
    #: The registry's other spellings of ``tool_name`` (ADR-0190): a matcher written as
    #: ``bash`` before the rename still fires on ``Bash``. In-process only — never on the wire.
    tool_aliases: tuple[str, ...] = Field(default=(), exclude=True)
    arguments: dict[str, Any] = Field(default_factory=dict, serialization_alias="tool_input")
    session_id: str = ""
    cwd: str = ""
    #: Path to the Claude-Code-shaped ``.jsonl`` transcript. Claude Code hands it to every
    #: hook, a tool gate included; empty when no transcript is materialized.
    transcript_path: str = ""
    #: Set only on a call a sub-agent makes, as Claude Code sets them (ADR-0367): ``agent_id``
    #: names the sub-agent the hook fires in and ``agent_type`` its type, while ``session_id``
    #: stays the parent session's. Empty on a main-thread call, and then off the wire, so the
    #: main thread's hook input is unchanged.
    agent_id: str = ""
    agent_type: str = ""
    # PostToolUse only: the result the tool produced.
    output: str | None = None
    is_error: bool | None = None
    #: PostToolUse only: the same result in Claude Code's shape, built by the loop with
    #: :func:`claude_code_tool_response`. On the wire only for PostToolUse (Claude Code's
    #: PreToolUse stdin has no such key), which is why :func:`wire_payload` places it.
    tool_response: Any = Field(default=None, exclude=True)


class LLMContextPayload(BaseModel):
    """The JSON document handed to a ``PRE_LLM_CALL`` context hook (stdin for shells).

    Unlike :class:`HookPayload` (a tool-gate event), this carries the turn's
    triggering ``user_text`` and the loop position, so a hook can decide what
    background context to retrieve. A context hook returns *text to inject*, never
    an allow/block decision.
    """

    event: HookEvent = HookEvent.PRE_LLM_CALL
    user_text: str = ""
    cwd: str = ""
    iteration: int = 0
    message_count: int = 0


class UserPromptSubmitPayload(BaseModel):
    """The JSON document handed to a ``USER_PROMPT_SUBMIT`` hook (stdin for shells).

    Mirrors Claude Code's UserPromptSubmit stdin contract: the raw ``prompt`` the user
    submitted, plus ``session_id`` / ``cwd`` / ``hook_event_name``. Distinct from
    :class:`LLMContextPayload` — that carries ``user_text`` and fires before *every* model
    call; this carries ``prompt`` (the field a Claude-Code UserPromptSubmit hook reads from
    stdin) and fires ONCE at the user-message boundary. A hook returns text to inject
    (``additionalContext``); prompt-blocking (exit 2) is a documented follow-up.
    """

    event: HookEvent = HookEvent.USER_PROMPT_SUBMIT
    prompt: str = ""
    session_id: str = ""
    cwd: str = ""
    #: Path to the Claude-Code-shaped ``.jsonl`` transcript (Claude Code hands it to every hook).
    transcript_path: str = ""
    hook_event_name: str = "UserPromptSubmit"


class LifecyclePayload(BaseModel):
    """The JSON document handed to a session-lifecycle hook (stdin for shells).

    Carries enough to locate the session's state — the ``session_id`` and ``cwd`` —
    plus a free-form ``data`` map for event-specific extras. A lifecycle hook runs
    for its side effects; only a ``SessionStart`` shell hook is also heard (ADR-0211).
    """

    event: HookEvent
    session_id: str = ""
    cwd: str = ""
    #: Claude Code's SessionStart ``source`` (``startup`` | ``resume`` | ``compact``) — a fresh
    #: start, a resumed session, or a just-compacted transcript — so a framework can branch
    #: (prime fresh vs reconcile vs restore post-compact state). Empty for other events.
    source: str = ""
    #: Claude Code's PreCompact ``trigger`` (``auto`` | ``manual``), at the top level (not nested in
    #: ``data``) to match the contract. Empty for other events.
    trigger: str = ""
    #: Path to a Claude-Code-shaped ``.jsonl`` projection of the session transcript (CC hooks read
    #: the full history via ``transcript_path``); empty when no transcript is materialized.
    transcript_path: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


class TurnEndPayload(BaseModel):
    """Payload for TURN_END hooks.

    Field names match Claude Code's Stop-hook stdin protocol so a host
    framework's turn-end hook works unmodified: it reads ``session_id`` and
    ``last_assistant_message`` via ``json.load(sys.stdin).get()``.

    Cross-repo: the framework's ``core/scripts/stop-hook.sh`` also reads ``iterations`` and
    ``stop_reason``. Claude Code sends no ``iterations``, so a number there tells the hook that
    Zak Code called it.
    """

    event: HookEvent = HookEvent.TURN_END
    session_id: str = ""
    cwd: str = ""
    #: Path to a Claude-Code-shaped ``.jsonl`` projection of the session transcript (CC Stop hooks
    #: read the full history via ``transcript_path``); empty when no transcript is materialized.
    transcript_path: str = ""
    stop_reason: str = ""
    iterations: int = 0
    max_iterations: int = 0
    degraded: bool = False
    last_assistant_message: str = ""


class TurnEndResult(BaseModel):
    """Aggregate result of running TURN_END hooks.

    ADR-0102: a hook may also arm or cancel the session's wake-up (ADR-0094) — the
    ``wakeup_*`` fields carry that on allow AND on veto; the loop applies them at the seam.
    """

    vetoed: bool = False
    continuation_prompt: str = ""
    wakeup_prompt: str = ""
    wakeup_delay_seconds: int | None = None
    wakeup_cancel: bool = False

    @property
    def touches_wakeup(self) -> bool:
        return self.wakeup_cancel or bool(self.wakeup_prompt)


def _wakeup_from_doc(doc: Any) -> dict[str, Any]:
    """The ADR-0102 wake-up fields of a hook's JSON document, else an empty dict.

    ``{"wakeup": {"prompt": "...", "delay_seconds": N}}`` arms (``delaySeconds``, Claude
    Code's spelling, is read too; the delay is clamped like the tool's);
    ``{"wakeup": {"cancel": true}}`` cancels. Anything else — no key, a non-object, an
    empty prompt — is ignored: a hook's wake-up is a courtesy the loop honours, never a
    shape it fails on.

    Cross-repo: the framework's ``core/scripts/stop-hook.sh`` prints both shapes.
    """
    if not isinstance(doc, dict):
        return {}
    spec = doc.get("wakeup")
    if not isinstance(spec, dict):
        return {}
    if spec.get("cancel") is True:
        return {"wakeup_cancel": True}
    prompt = spec.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return {}
    delay = spec.get("delay_seconds", spec.get("delaySeconds"))
    return {"wakeup_prompt": prompt.strip(), "wakeup_delay_seconds": clamp_delay(delay)}


def _carry_wakeup(carried: dict[str, Any], result: TurnEndResult) -> dict[str, Any]:
    """The wake-up fields to carry across the hook chain: the FIRST hook that says anything
    about the wake-up wins, so a later hook cannot silently replace an earlier one's net."""
    if carried or not result.touches_wakeup:
        return carried
    return {
        "wakeup_prompt": result.wakeup_prompt,
        "wakeup_delay_seconds": result.wakeup_delay_seconds,
        "wakeup_cancel": result.wakeup_cancel,
    }


#: Canonical tool name → the Claude Code spelling(s) of that tool. Since ADR-0190 the canonical
#: names of the counterpart tools ARE Claude Code's (identity rows), so the wire name is the
#: model-visible name; the rows that still differ are the two tools whose SHAPE is Zak Code's
#: own (the plan pair, the batch delegator) and a second spelling Claude Code has used
#: (``MultiEdit`` for Edit, ``Agent`` for Task). A hook ``matcher`` written for Claude Code
#: fires on every spelling listed here (:meth:`HookSpec.matches`, ADR-0267); the first
#: spelling is the wire name (:func:`wire_payload`, ADR-0071).
_CLAUDE_CODE_TOOL_NAMES: dict[str, tuple[str, ...]] = {
    "Skill": ("Skill",),
    "Read": ("Read",),
    "Write": ("Write",),
    "Edit": ("Edit", "MultiEdit"),
    "Bash": ("Bash",),
    "Glob": ("Glob",),
    "Grep": ("Grep",),
    "LS": ("LS",),
    "WebSearch": ("WebSearch",),
    "WebFetch": ("WebFetch",),
    "task": ("Task", "Agent"),
    "update_plan": ("TodoWrite",),
    "plan_recall": ("TodoRead",),
    "ScheduleWakeup": ("ScheduleWakeup",),
    "TaskOutput": ("TaskOutput",),
    "TaskStop": ("TaskStop",),
}

#: Argument keys renamed on the wire so a Claude-Code hook reads the shape it was written
#: for: Zak Code's file tools take ``path``; Claude Code's Read/Write/Edit take ``file_path``.
#: Values are the Zak key → wire key; :func:`_unwire_arguments` applies the inverse to an
#: ``updatedInput`` rewrite coming back. Keys not listed travel unchanged.
_WIRE_ARG_KEYS: dict[str, dict[str, str]] = {
    "Read": {"path": "file_path"},
    "Write": {"path": "file_path"},
    "Edit": {"path": "file_path"},
}

#: The pre-ADR-0190 canonical names → today's (:mod:`zakcode.tool_names`). A payload built by
#: an older in-process caller (or a hook matcher written back then) still reaches the same
#: wire name and the same matcher outcome; the loop itself canonicalizes before it builds one.
_PRE_0190_NAMES: dict[str, str] = PRE_0190_TOOL_NAMES
#: canonical → the pre-0190 spelling(s) of that tool, so a matcher written before the rename
#: (``use_skill``, ``bash``) fires on the canonical tool even when no registry aliases ride
#: along (a payload built outside the loop carries none).
_PRE_0190_SPELLINGS: dict[str, tuple[str, ...]] = {}
for _old, _new in _PRE_0190_NAMES.items():
    _PRE_0190_SPELLINGS[_new] = (*_PRE_0190_SPELLINGS.get(_new, ()), _old)

#: The inverse, for a call the MODEL makes in Claude Code's spelling (``Read(file_path=...)``):
#: the loop rewrites the key to the tool's own before anything reads it (ADR-0190).
CLAUDE_CODE_ARG_KEYS: dict[str, dict[str, str]] = {
    tool: {wire_key: key for key, wire_key in renames.items()}
    for tool, renames in _WIRE_ARG_KEYS.items()
}


#: Claude Code's name for an event Zak Code spells differently. Every other ``HookEvent``
#: value IS Claude Code's name for it (``PreToolUse``, ``SessionStart``, ...), and an event
#: Claude Code does not have keeps its own.
_CLAUDE_CODE_EVENT_NAMES: dict[HookEvent, str] = {HookEvent.TURN_END: "Stop"}


def claude_code_event_name(event: HookEvent) -> str:
    """The ``hook_event_name`` Claude Code puts on this event's stdin (ADR-0210)."""
    return _CLAUDE_CODE_EVENT_NAMES.get(event, event.value)


def claude_code_tool_response(
    tool_name: str, output: str, is_error: bool, *, stdout_chars: int | None = None
) -> Any:
    """What Claude Code's PostToolUse stdin calls ``tool_response``, for one tool result (ADR-0210).

    Claude Code hands a hook the tool's RESULT OBJECT, and a hook written for it reads that:
    a framework's PostToolUse[Bash] reminder looks for a closing script's marker in
    ``tool_response.stdout`` and, by design, says nothing when the field is missing. Zak Code
    sent ``output`` / ``is_error`` only, so that reminder never fired under it, silently.

    * ``Bash`` that SUCCEEDED carries Claude Code's object: ``stdout`` (the command's own
      output, cut at ``stdout_chars`` where the tool says its ``[exit code: N]`` line begins,
      so a hook that parses stdout never meets the footer), ``stderr`` (always empty: Zak Code
      runs a command with the two streams combined, and says so rather than guess a split),
      ``interrupted`` and ``isImage`` (both false: a timeout is an error here, and the shell
      tool returns text).
    * EVERY OTHER result carries the result text as a string. That is the shape Claude Code
      itself uses for a failed call, and a consumer that scans the response for something (a
      URL, a marker) reads it the same either way. Claude Code's per-tool objects for ``Read``,
      ``Write``, ``Edit`` and the rest are NOT reproduced: a partial object would claim fields
      it does not hold.
    """
    if _PRE_0190_NAMES.get(tool_name, tool_name) == "Bash" and not is_error:
        # A count the tool did not give, or one that is no count (negative; ``bool`` is an
        # ``int`` subclass), cuts nothing: the whole text is the honest stdout then. A count
        # past the end cuts nothing either, which is what a slice does by itself.
        cut = len(output)
        if (
            isinstance(stdout_chars, int)
            and not isinstance(stdout_chars, bool)
            and stdout_chars >= 0
        ):
            cut = stdout_chars
        return {
            "stdout": output[:cut],
            "stderr": "",
            "interrupted": False,
            "isImage": False,
        }
    return output


def _named_wire(payload: BaseModel, event: HookEvent) -> bytes:
    """The stdin document of a hook that is not a tool gate, with Claude Code's
    ``hook_event_name`` on it (ADR-0210): a Stop hook reads ``"Stop"`` although the event is
    ``TurnEnd`` here. :func:`wire_payload` does the same for the tool gates."""
    doc = payload.model_dump(mode="json", by_alias=True)
    doc["hook_event_name"] = claude_code_event_name(event)
    return json.dumps(doc).encode("utf-8")


def wire_payload(payload: HookPayload) -> bytes:
    """The stdin document a shell hook receives: the Claude Code hook contract, fully.

    On top of the ``tool_input`` / ``session_id`` aliases, a tool with a Claude Code
    counterpart is named as that counterpart (``write_file`` → ``Write``; the first alias
    when there are several) and the file tools' ``path`` is sent as ``file_path`` — made
    absolute against ``cwd`` (the workspace root) when relative, because that is the path
    the tool will resolve and the path a gate must judge. Measured 2026-08-28 (a host
    framework's agent served by Zak Code): the framework's path-resolution hook DENIES a
    write into a stray literal directory under the project when it sees ``Write`` +
    ``tool_input.file_path``; it received ``write_file`` + ``path`` and approved
    unconditionally, and the cruft directory was created. Hooks must run every time — and
    they must be able to read what they are gating.
    """
    doc = payload.model_dump(mode="json", by_alias=True)
    canonical = _PRE_0190_NAMES.get(payload.tool_name, payload.tool_name)
    doc["tool_name"] = _CLAUDE_CODE_TOOL_NAMES.get(canonical, (canonical,))[0]
    renames = _WIRE_ARG_KEYS.get(canonical)
    if renames:
        wire_input: dict[str, Any] = {}
        for key, value in payload.arguments.items():
            wire_key = renames.get(key, key)
            relative = isinstance(value, str) and value and not os.path.isabs(value)
            if wire_key == "file_path" and relative and payload.cwd:
                value = os.path.normpath(os.path.join(payload.cwd, value))
            wire_input[wire_key] = value
        doc["tool_input"] = wire_input
    doc["hook_event_name"] = claude_code_event_name(payload.event)
    if payload.event is HookEvent.POST_TOOL_USE:
        # A payload built outside the loop carries no response object: the result text is the
        # generic shape, so the key is there for every PostToolUse hook.
        response = payload.tool_response
        doc["tool_response"] = response if response is not None else (payload.output or "")
    # Claude Code sends the two only from inside a sub-agent (ADR-0367).
    for key in ("agent_id", "agent_type"):
        if not doc.get(key):
            doc.pop(key, None)
    return json.dumps(doc).encode("utf-8")


def _unwire_arguments(tool_name: str, mutated: dict[str, Any] | None) -> dict[str, Any] | None:
    """Map a hook's ``updatedInput`` (wire keys) back to the tool's own argument keys."""
    renames = _WIRE_ARG_KEYS.get(_PRE_0190_NAMES.get(tool_name, tool_name))
    if not renames or mutated is None:
        return mutated
    inverse = {wire_key: key for key, wire_key in renames.items()}
    return {inverse.get(key, key): value for key, value in mutated.items()}


#: Claude Code's hook-matcher contract on the tool events, the only events that read their
#: matcher (ADR-0267). Every matcher here was written for it:
#:
#: * ``""`` and ``"*"`` fire on every tool.
#: * A matcher made only of name characters (letters, digits, ``_``, ``-``), spaces and the
#:   separators ``|`` and ``,`` is a list of exact names, so ``"Edit|Write"`` and
#:   ``"Edit, Write"`` fire on Edit and on Write, and ``"Edit"`` fires on no other tool.
#: * Anything else is a regular expression, searched for in each spelling of the tool
#:   (``"Notebook.*"``, ``"mcp__.*"``), like JavaScript's ``RegExp.test``.
#:
#: Matching is case-sensitive on every platform. The contract was a shell glob before, so a
#: list matched no tool at all, silently, and a regex only by accident.
_EVERY_TOOL = ("", "*")
_NAME_LIST = re.compile(r"[A-Za-z0-9_|, -]+")
_NAME_SEPARATOR = re.compile(r"[|,]")


def invalid_matcher(matcher: str) -> str | None:
    """Why ``matcher`` can never fire, or None when it can (ADR-0267).

    Only one matcher is dead on arrival: a pattern that is not a valid regular expression.
    :meth:`HookSpec.matches` treats it as matching nothing, as Claude Code does, and the
    settings loader reports it, so a gate that could never run is named when it loads.
    """
    if matcher in _EVERY_TOOL or _NAME_LIST.fullmatch(matcher):
        return None
    try:
        re.compile(matcher)
    except re.error as exc:
        return f"matcher {matcher!r} is not a valid regular expression ({exc}), so it never fires"
    return None


class HookSpec(BaseModel):
    """A configured shell hook: when to fire, what to run, and how long to wait."""

    event: HookEvent
    command: list[str] = Field(..., description="argv array; run WITHOUT a shell.")
    matcher: str = "*"  # Claude Code's matcher over the tool name (ADR-0267); '*' = every tool
    timeout: float = DEFAULT_HOOK_TIMEOUT
    # Env-var names to scrub from the child environment before spawning.  Populated
    # by the settings_loader for workspace-sourced hooks (TE-R1: provider-key hygiene
    # applies to ALL workspace hooks, not just TURN_END).
    drop_env: list[str] = Field(default_factory=list)

    def matches(self, tool_name: str, aliases: tuple[str, ...] = ()) -> bool:
        # Match the tool's own name, its Claude Code spelling(s), OR any registry alias the
        # caller passes — so a matcher written for Claude Code ("MultiEdit", "TodoWrite") and
        # one written before ADR-0190 ("bash", "use_skill") both fire on the canonical tool.
        canonical = _PRE_0190_NAMES.get(tool_name, tool_name)
        names = (
            tool_name,
            canonical,
            *_CLAUDE_CODE_TOOL_NAMES.get(canonical, ()),
            *_PRE_0190_SPELLINGS.get(canonical, ()),
            *aliases,
        )
        if self.matcher in _EVERY_TOOL:
            return True
        if _NAME_LIST.fullmatch(self.matcher):
            wanted = {part.strip() for part in _NAME_SEPARATOR.split(self.matcher)} - {""}
            return any(name in wanted for name in names)
        try:
            pattern = re.compile(self.matcher)
        except re.error:
            return False  # named at load by invalid_matcher(): this hook can never fire
        return any(pattern.search(name) for name in names)


#: An in-process hook: ``(payload) -> HookResult | None`` (None == allow/no-op).
#: May be sync or async; both are awaited safely by the manager.
InProcessHook = Callable[[HookPayload], "HookResult | None | Awaitable[HookResult | None]"]

#: An in-process context hook: ``(payload) -> str | None`` returning text to inject
#: before a model call (None == nothing to add). May be sync or async.
ContextHook = Callable[[LLMContextPayload], "str | None | Awaitable[str | None]"]

#: An in-process lifecycle hook: ``(payload) -> None`` run for side effects only.
#: May be sync or async; its return value is ignored.
LifecycleHook = Callable[[LifecyclePayload], "None | Awaitable[None]"]

#: An in-process TURN_END hook: ``(payload) -> TurnEndResult | None`` (None == allow/no-op).
#: May be sync or async; both are awaited safely by the manager.
InProcessTurnEndHook = Callable[
    [TurnEndPayload], "TurnEndResult | None | Awaitable[TurnEndResult | None]"
]


class HookManager:
    """Runs the configured hooks for a lifecycle event, isolating every failure."""

    def __init__(
        self,
        shell_hooks: list[HookSpec] | None = None,
        *,
        in_process: dict[HookEvent, list[InProcessHook]] | None = None,
        context: list[ContextHook] | None = None,
    ) -> None:
        self.shell_hooks = list(shell_hooks or [])
        self.in_process: dict[HookEvent, list[InProcessHook]] = dict(in_process or {})
        # PRE_LLM_CALL in-process context hooks (return text, not a decision).
        self.context_hooks: list[ContextHook] = list(context or [])
        # Session-lifecycle in-process hooks, keyed by event (observe-only).
        self.lifecycle_hooks: dict[HookEvent, list[LifecycleHook]] = {}
        # TURN_END in-process hooks: veto-capable, first veto wins and stops the chain.
        self.turn_end_hooks: list[InProcessTurnEndHook] = []
        # Observe-only TURN_END hooks: side effects (e.g. signal logging) that run on EVERY turn
        # end, any stop reason, independent of the veto budget. They cannot veto (return ignored).
        self.turn_end_observers: list[InProcessTurnEndHook] = []

    def register(self, event: HookEvent, hook: InProcessHook) -> None:
        """Add an in-process hook (the plugin surface registers through this)."""
        self.in_process.setdefault(event, []).append(hook)

    def register_context(self, hook: ContextHook) -> None:
        """Add an in-process ``PRE_LLM_CALL`` context hook (returns text to inject)."""
        self.context_hooks.append(hook)

    def has_context_hooks(self) -> bool:
        """Whether any context hook would run (cheap pre-check before a model call)."""
        if self.context_hooks:
            return True
        return any(h.event is HookEvent.PRE_LLM_CALL for h in self.shell_hooks)

    def register_lifecycle(self, event: HookEvent, hook: LifecycleHook) -> None:
        """Add an in-process session-lifecycle hook (observe-only)."""
        self.lifecycle_hooks.setdefault(event, []).append(hook)

    def register_turn_end(self, hook: InProcessTurnEndHook) -> None:
        """Add an in-process ``TURN_END`` hook (veto-capable)."""
        self.turn_end_hooks.append(hook)

    def register_turn_end_observer(self, hook: InProcessTurnEndHook) -> None:
        """Add an OBSERVE-ONLY ``TURN_END`` hook. It runs on every turn end — any stop reason,
        regardless of the veto budget — for its side effects; its return value is ignored."""
        self.turn_end_observers.append(hook)

    def has_turn_end_observers(self) -> bool:
        """Whether any observe-only TURN_END hook is registered (cheap pre-check)."""
        return bool(self.turn_end_observers)

    def has_lifecycle_hooks(self, event: HookEvent) -> bool:
        """Whether any hook would fire for ``event`` (cheap pre-check)."""
        if self.lifecycle_hooks.get(event):
            return True
        return any(h.event is event for h in self.shell_hooks)

    def has_hooks(self, event: HookEvent, tool_name: str) -> bool:
        """Whether any hook would fire for ``event`` on ``tool_name`` (cheap pre-check)."""
        if event is HookEvent.TURN_END and self.turn_end_hooks:
            return True
        if self.in_process.get(event):
            return True
        return any(h.event is event and h.matches(tool_name) for h in self.shell_hooks)

    def has_turn_end_hooks(self) -> bool:
        """Whether any ``TURN_END`` hook is registered (cheap pre-check).

        Matcher-agnostic on purpose: TURN_END is not a per-tool event, so a shell
        spec's ``matcher`` (which defaults to ``"*"``) is ignored here.
        """
        return bool(self.turn_end_hooks) or any(
            spec.event is HookEvent.TURN_END for spec in self.shell_hooks
        )

    async def run(self, payload: HookPayload) -> HookResult:
        """Run every matching hook for ``payload.event`` and aggregate the verdict.

        First ``BLOCK`` wins and stops the chain (only meaningful for ``PreToolUse``).
        ``PreToolUse`` mutations thread forward — each hook sees the prior's rewrite.
        Any hook failure becomes a warning; the turn is never broken.
        """
        decision = HookDecision.ALLOW
        messages: list[str] = []
        arguments = dict(payload.arguments)
        mutated = False
        extras: list[str] = []  # PostToolUse additionalContext, aggregated across hooks

        # In-process hooks first (cheap, trusted), then configured shell hooks.
        for hook in self.in_process.get(payload.event, []):
            current = payload.model_copy(update={"arguments": arguments})
            one = await self._run_in_process(hook, current)
            decision, messages, arguments, mutated = self._fold(
                one, payload.event, decision, messages, arguments, mutated, extras
            )
            if decision is HookDecision.BLOCK:
                return self._result(decision, messages, arguments, mutated, extras)

        # One tool call runs one distinct shell command once. A Claude Code settings.json
        # lists the same hook under separate ``Edit`` and ``MultiEdit`` matcher blocks, and
        # zakcode's one edit tool answers to both spellings (``_CLAUDE_CODE_TOOL_NAMES``), so
        # both specs match one Edit -- and every hook in those blocks ran twice per edit.
        # Measured 2026-09-24 on three served worker sessions: two 15 s timeouts of ONE hook
        # per
        # Edit (32.4 s edits) and two pushes of each edited file. The matcher keeps its alias
        # reach (a settings file written for Claude Code must keep firing); the dispatch
        # dedupes on the argv it would run, first registration winning.
        dispatched: set[tuple[str, ...]] = set()
        for spec in self.shell_hooks:
            if spec.event is not payload.event or not spec.matches(
                payload.tool_name, payload.tool_aliases
            ):
                continue
            argv = tuple(spec.command)
            if argv in dispatched:
                continue
            dispatched.add(argv)
            current = payload.model_copy(update={"arguments": arguments})
            one = await self._run_shell(spec, current)
            decision, messages, arguments, mutated = self._fold(
                one, payload.event, decision, messages, arguments, mutated, extras
            )
            if decision is HookDecision.BLOCK:
                return self._result(decision, messages, arguments, mutated, extras)

        return self._result(decision, messages, arguments, mutated, extras)

    async def gather_context(self, payload: LLMContextPayload) -> list[str]:
        """Run every ``PRE_LLM_CALL`` context hook and collect the text to inject.

        In-process context hooks run first (cheap, trusted), then shell hooks whose
        event is ``PRE_LLM_CALL`` (matcher is ignored — there is no tool name).
        Returns the non-empty, stripped strings in run order. Every failure is
        isolated to a skipped contribution; a context hook can never block or break
        the turn (the worst case is no extra context).
        """
        collected: list[str] = []
        for hook in self.context_hooks:
            text = await self._run_context_in_process(hook, payload)
            if text and text.strip():
                collected.append(text.strip())
        for spec in self.shell_hooks:
            if spec.event is not HookEvent.PRE_LLM_CALL:
                continue
            text = await self._run_context_shell(spec, payload)
            if text and text.strip():
                collected.append(text.strip())
        return collected

    async def fire(self, payload: LifecyclePayload) -> list[str]:
        """Fire a session-lifecycle event; return what its hooks said TO THE MODEL.

        Runs in-process lifecycle hooks for ``payload.event`` first, then shell hooks
        whose event matches (the payload JSON on stdin). Every failure is isolated — a
        lifecycle hook can never block, rewrite or break a turn or session. This is the seam
        a host's prime / encode / serialize automation plugs into.

        For every event but one the hooks run for their side effects alone, their stdout and
        exit code are ignored, and the result is ``[]``. ``SessionStart`` is the one (ADR-0211):
        Claude Code adds a SessionStart hook's stdout to the model's context, and a framework
        written for it relies on that — after a compaction its hook prints what was in flight
        (the goal, the loop state, what to call first), and a harness that drops the text
        leaves the model to rebuild all of it from a summary. The texts come back in run
        order and the CALLER decides where the model reads them.
        """
        for hook in self.lifecycle_hooks.get(payload.event, []):
            await self._run_lifecycle_in_process(hook, payload)
        said: list[str] = []
        for spec in self.shell_hooks:
            if spec.event is not payload.event:
                continue
            if payload.event is HookEvent.SESSION_START:
                text = await self._run_session_start_shell(spec, payload)
                if text:
                    said.append(text)
            else:
                await self._run_lifecycle_shell(spec, payload)
        return said

    async def deliver_observation(self, payload: LifecyclePayload) -> bool | None:
        """Hand an accepted perception frame to the ``ObservationReceived`` shell hooks.

        Returns ``None`` when no such hook is registered, so the caller attempted nothing;
        ``True`` when every hook exited 0; ``False`` when any exited non-zero, timed out or
        could not start (ADR-0270). Every hook runs, whatever an earlier one did.

        The frame is already staged when this runs and no hook can change or refuse it, so
        the exit code is the only thing read: it is the caller's one piece of evidence that
        the host took the frame. What the host then does with it (wake a sleeping loop, or
        nothing at all) is the host's business. Any failure makes the whole delivery a
        failure, because a failed delivery must never read as a clean one. Shell hooks only:
        the intake builds this manager from the settings files and registers nothing else.
        """
        specs = [s for s in self.shell_hooks if s.event is HookEvent.OBSERVATION_RECEIVED]
        if not specs:
            return None
        delivered = True
        for spec in specs:
            code = await self._run_lifecycle_shell(spec, payload)
            if code != 0:
                delivered = False
                if code is not None:  # the runner already logged a hook that never finished
                    logger.warning("observation hook %r exited %s", spec.command, code)
        return delivered

    # ── TURN_END dispatch (veto-capable) ─────────────────────────────────────

    async def run_turn_end(
        self, payload: TurnEndPayload, *, drop_env: list[str] | None = None
    ) -> TurnEndResult:
        """Run TURN_END hooks; first veto wins and stops the chain.

        In-process hooks run first, then shell hooks. Both can veto (block the turn
        end). ``drop_env`` lists env-var names to scrub from shell-hook children
        (provider-key hygiene). A wake-up (ADR-0102) from an earlier, allowing hook
        rides on the result that ends the chain — the first hook to touch the wake-up
        wins.
        """
        carried: dict[str, Any] = {}
        for hook in self.turn_end_hooks:
            result = await self._run_turn_end_in_process(hook, payload)
            if result is None:
                continue
            carried = _carry_wakeup(carried, result)
            if result.vetoed:
                return result.model_copy(update=carried)
        for spec in self.shell_hooks:
            if spec.event is not HookEvent.TURN_END:
                continue
            result = await self._run_turn_end_shell(spec, payload, drop_env=drop_env)
            carried = _carry_wakeup(carried, result)
            if result.vetoed:
                return result.model_copy(update=carried)
        return TurnEndResult(**carried)

    async def run_turn_end_observers(self, payload: TurnEndPayload) -> None:
        """Run every observe-only TURN_END hook for its side effects (return ignored, errors
        fail-open). Unlike :meth:`run_turn_end`, this is NOT gated by the veto budget."""
        for hook in self.turn_end_observers:
            await self._run_turn_end_in_process(hook, payload)

    @staticmethod
    async def _run_turn_end_in_process(
        hook: InProcessTurnEndHook, payload: TurnEndPayload
    ) -> TurnEndResult | None:
        """Run one in-process TURN_END hook; errors fail-open."""
        try:
            outcome = hook(payload)
            if asyncio.iscoroutine(outcome):
                outcome = await outcome
            if outcome is None or isinstance(outcome, TurnEndResult):
                return outcome
            logger.warning("turn_end in-process hook returned %r; ignoring", type(outcome))
            return None
        except Exception as exc:  # noqa: BLE001 — a bad hook never breaks the loop
            logger.warning("turn_end in-process hook raised %s: %s", type(exc).__name__, exc)
            return None

    async def _run_turn_end_shell(
        self,
        spec: HookSpec,
        payload: TurnEndPayload,
        *,
        drop_env: list[str] | None = None,
    ) -> TurnEndResult:
        """Run one TURN_END shell hook.

        Protocol (Claude Code Stop-hook compatible):
        - Exit 0 + stdout JSON ``{"decision":"block","reason":"..."}`` → vetoed
        - Exit 0 + empty stdout (or ``{"decision":"allow"}``) → allow
        - Exit 2 + stdout message → vetoed (native Zak-Code exit-2 protocol)
        - Exit 2 + stderr message → vetoed (Claude Code: on exit 2 the reason IS stderr; ADR-0198)
        - Non-zero (except 2) / timeout / crash / spawn failure → fail-open allow
        """
        if not spec.command:
            return TurnEndResult()
        stdin_bytes = _named_wire(payload, payload.event)

        # Build a scrubbed child env (provider-key hygiene). The per-spec list is the
        # PRIMARY scrub (populated at settings ingestion — TE-R1: hygiene applies to
        # all workspace hooks, like every sibling shell runner); the caller-supplied
        # ``drop_env`` is layered on top, so neither path depends on the other.
        child_env = _hook_env([*spec.drop_env, *(drop_env or [])], payload.cwd)

        try:
            proc = await create_group_subprocess_exec(
                *spec.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=_valid_cwd(payload.cwd),  # run at the workspace root (see _valid_cwd)
                env=child_env,
            )
        except (OSError, ValueError) as exc:
            logger.warning("turn_end hook %r failed to start: %s", spec.command, exc)
            return TurnEndResult()

        try:
            stdout, stderr = await _output_of(proc, stdin_bytes, spec.timeout)
        except (TimeoutError, asyncio.CancelledError) as exc:
            await terminate_process_tree(proc)
            if isinstance(exc, asyncio.CancelledError):
                raise
            logger.warning("turn_end hook %r timed out after %ss", spec.command, spec.timeout)
            return TurnEndResult()
        except Exception as exc:  # noqa: BLE001 — never propagate a hook failure
            logger.warning("turn_end hook %r errored: %s", spec.command, exc)
            return TurnEndResult()

        code = proc.returncode
        text = (stdout or b"").decode("utf-8", errors="replace").strip()

        # Exit-2 protocol: vetoed, with the hook's words as the prompt — stdout (native) or,
        # when stdout is empty, stderr (where a Claude Code hook writes its reason).
        if code == 2:
            return TurnEndResult(
                vetoed=True, continuation_prompt=text or _stderr_reason(stderr) or "Continue."
            )

        if code != 0:
            # Non-zero (non-2) exit: fail-open.
            return TurnEndResult()

        # Exit 0: check stdout for the Claude Code decision JSON (+ the ADR-0102 wake-up).
        if not text:
            return TurnEndResult()
        try:
            doc = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return TurnEndResult()
        wakeup = _wakeup_from_doc(doc)
        if isinstance(doc, dict) and doc.get("decision") == "block":
            reason = doc.get("reason", "Continue.")
            return TurnEndResult(
                vetoed=True,
                continuation_prompt=reason if isinstance(reason, str) else "Continue.",
                **wakeup,
            )
        return TurnEndResult(**wakeup)

    # ── aggregation helpers ───────────────────────────────────────────────────

    @staticmethod
    def _fold(
        one: HookResult | None,
        event: HookEvent,
        decision: HookDecision,
        messages: list[str],
        arguments: dict[str, Any],
        mutated: bool,
        extras: list[str],
    ) -> tuple[HookDecision, list[str], dict[str, Any], bool]:
        if one is None:
            return (decision, messages, arguments, mutated)
        if one.message:
            # A PreToolUse BLOCK leads the joined message. The model reads the FIRST
            # clause as THE reason, and an earlier allowing hook's advisory in front of
            # the veto reads as the veto itself — measured 2026-08-30: "Blocked by
            # hook for 'bash': [stray-root-advisory] A literal 'world/' directory exists
            # …; direct store parse refused: inline Python parsing `journal.jsonl`", four
            # times in three hours, each read as "blocked by the stray directory".
            if one.decision is HookDecision.BLOCK and event is HookEvent.PRE_TOOL_USE:
                messages.insert(0, one.message)
            else:
                messages.append(one.message)
        # PostToolUse additionalContext (hook-injected context) accumulates alongside messages so
        # HookManager.run carries it out — the loop reads result.additional_context (not just the
        # single-hook _parse_stdout) and appends it to the tool output.
        if one.additional_context:
            extras.append(one.additional_context)
        # Only PreToolUse can actually block (the tool hasn't run yet). A BLOCK from
        # any other event (e.g. PostToolUse) can't undo the call, so it is surfaced
        # as a warning instead of being silently dropped. A WARN is also a warning.
        if one.decision is HookDecision.BLOCK:
            if event is HookEvent.PRE_TOOL_USE:
                decision = HookDecision.BLOCK
            elif decision is HookDecision.ALLOW:
                decision = HookDecision.WARN
        elif one.decision is HookDecision.WARN and decision is HookDecision.ALLOW:
            decision = HookDecision.WARN
        # Only PreToolUse mutations are honored.
        if (
            event is HookEvent.PRE_TOOL_USE
            and one.mutated_arguments is not None
            and isinstance(one.mutated_arguments, dict)
        ):
            arguments = dict(one.mutated_arguments)
            mutated = True
        return (decision, messages, arguments, mutated)

    @staticmethod
    def _result(
        decision: HookDecision,
        messages: list[str],
        arguments: dict[str, Any],
        mutated: bool,
        extras: list[str],
    ) -> HookResult:
        return HookResult(
            decision=decision,
            messages=messages,
            mutated_arguments=arguments if mutated else None,
            additional_context="\n".join(extras),
        )

    # ── context runners (PRE_LLM_CALL; each fully error-isolated) ──────────────

    @staticmethod
    async def _run_context_in_process(hook: ContextHook, payload: LLMContextPayload) -> str | None:
        try:
            outcome = hook(payload)
            if asyncio.iscoroutine(outcome):
                outcome = await outcome
            if outcome is None or isinstance(outcome, str):
                return outcome
            logger.warning("context hook returned %r; ignoring", type(outcome))
            return None
        except Exception as exc:  # noqa: BLE001 — a bad context hook never breaks the loop
            logger.warning("context hook raised %s: %s", type(exc).__name__, exc)
            return None

    async def _exec_shell_hook_stdout(self, spec: HookSpec, payload: Any) -> bytes | None:
        """Spawn one shell hook, feed it the payload JSON on stdin, return its stdout bytes.

        Shared subprocess plumbing for the two context-injection seams (``PRE_LLM_CALL`` and
        ``USER_PROMPT_SUBMIT``): own process group so the whole tree is killable, kill on
        timeout AND on turn-cancellation (``CancelledError`` re-raises so a cancelled turn does
        not orphan the hook), and full error isolation. Returns ``None`` on any non-zero exit,
        spawn failure, timeout, or error — so an injection hook can never block the turn. The
        caller owns the stdout *parse* (the two seams use different stdout contracts).
        """
        if not spec.command:
            return None
        stdin_bytes = _named_wire(payload, payload.event)
        child_env = _hook_env(spec.drop_env, payload.cwd)
        try:
            proc = await create_group_subprocess_exec(
                *spec.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=_valid_cwd(payload.cwd),  # run at the workspace root (see _valid_cwd)
                env=child_env,
            )
        except (OSError, ValueError) as exc:
            logger.warning("context hook %r failed to start: %s", spec.command, exc)
            return None

        try:
            stdout, _stderr = await _output_of(proc, stdin_bytes, spec.timeout)
        except (TimeoutError, asyncio.CancelledError) as exc:
            # Kill the whole child tree (not just the parent) on timeout, AND on a turn
            # cancellation — CancelledError is a BaseException that the bare `except Exception`
            # below would NOT catch, so without this a cancelled turn orphans the hook. (audit4 #2)
            await terminate_process_tree(proc)
            if isinstance(exc, asyncio.CancelledError):
                raise
            logger.warning("context hook %r timed out after %ss", spec.command, spec.timeout)
            return None
        except Exception as exc:  # noqa: BLE001 — never propagate a context-hook failure
            logger.warning("context hook %r errored: %s", spec.command, exc)
            return None

        if proc.returncode != 0:
            return None
        return stdout or b""

    async def _run_context_shell(self, spec: HookSpec, payload: LLMContextPayload) -> str | None:
        """Run one ``PRE_LLM_CALL`` shell hook; its stdout is the text to inject.

        Protocol: exit 0 = use stdout (plain text, or JSON ``{"context": "..."}``);
        any non-zero exit, spawn failure, timeout, or weirdness contributes nothing.
        A context hook can never block the turn.
        """
        stdout = await self._exec_shell_hook_stdout(spec, payload)
        if stdout is None:
            return None
        text = stdout.decode("utf-8", errors="replace").strip()
        if not text:
            return None
        # A JSON object may wrap the text under a "context" key; plain text is used as-is.
        try:
            doc = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return text
        if isinstance(doc, dict):
            ctx = doc.get("context")
            return ctx if isinstance(ctx, str) and ctx.strip() else None
        return text

    async def _run_user_prompt_shell(
        self, spec: HookSpec, payload: UserPromptSubmitPayload
    ) -> str | None:
        """Run one ``USER_PROMPT_SUBMIT`` shell hook; return the context it injects.

        Mirrors Claude Code's UserPromptSubmit stdout contract via :meth:`_parse_stdout`:
        exit 0 with ``{"hookSpecificOutput": {"additionalContext": "..."}}`` injects that text;
        plain-text stdout is injected as-is. Injection only — a non-zero exit (incl. Claude
        Code's exit-2 block) contributes nothing here (prompt-blocking is a documented follow-up).
        """
        stdout = await self._exec_shell_hook_stdout(spec, payload)
        if stdout is None:
            return None
        message, _mutated, _deny, additional = self._parse_stdout(stdout)
        text = (additional or message).strip()
        return text or None

    async def _run_session_start_shell(
        self, spec: HookSpec, payload: LifecyclePayload
    ) -> str | None:
        """Run one ``SESSION_START`` shell hook ONCE, for its side effects and for its words.

        Claude Code's SessionStart contract, through the same parser the UserPromptSubmit seam
        uses: on exit 0, ``{"hookSpecificOutput": {"additionalContext": "..."}}`` contributes
        that text and plain stdout contributes itself. A non-zero exit, a timeout or a spawn
        failure contributes nothing — the hook still ran, so whatever it did on disk stands,
        exactly as before this seam had a return channel. The text is bounded
        (:data:`_MAX_SESSION_START_CHARS`): a hook that floods stdout must not be able to
        refill the very context a compaction has just emptied.
        """
        stdout = await self._exec_shell_hook_stdout(spec, payload)
        if stdout is None:
            return None
        message, _mutated, _deny, additional = self._parse_stdout(stdout)
        text = (additional or message).strip()
        if len(text) > _MAX_SESSION_START_CHARS:
            text = text[:_MAX_SESSION_START_CHARS].rstrip() + " … [hook output truncated]"
        return text or None

    def has_user_prompt_hooks(self) -> bool:
        """Whether any ``USER_PROMPT_SUBMIT`` shell hook is registered.

        The loop checks this once at turn start to skip the whole seam (a single boolean) when
        nothing is wired — so the common no-hook path pays nothing.
        """
        return any(spec.event is HookEvent.USER_PROMPT_SUBMIT for spec in self.shell_hooks)

    async def gather_user_prompt_context(self, payload: UserPromptSubmitPayload) -> list[str]:
        """Run every ``USER_PROMPT_SUBMIT`` shell hook and collect the text to inject.

        The turn-entry analogue of :meth:`gather_context`: fires ONCE at the user-message
        boundary (not before every model call). Returns non-empty, stripped strings in run
        order; every failure is isolated (worst case: no extra context). Injection only.
        """
        collected: list[str] = []
        for spec in self.shell_hooks:
            if spec.event is not HookEvent.USER_PROMPT_SUBMIT:
                continue
            text = await self._run_user_prompt_shell(spec, payload)
            if text and text.strip():
                collected.append(text.strip())
        return collected

    # ── lifecycle runners (observe-only; each fully error-isolated) ────────────

    @staticmethod
    async def _run_lifecycle_in_process(hook: LifecycleHook, payload: LifecyclePayload) -> None:
        try:
            outcome = hook(payload)
            if asyncio.iscoroutine(outcome):
                await outcome
        except Exception as exc:  # noqa: BLE001 — a lifecycle hook never breaks a session
            logger.warning("lifecycle hook raised %s: %s", type(exc).__name__, exc)

    async def _run_lifecycle_shell(self, spec: HookSpec, payload: LifecyclePayload) -> int | None:
        """Run one lifecycle shell hook for its side effects; its output is never read.

        Every lifecycle event but ``SESSION_START`` comes through here (that one goes through
        :meth:`_run_session_start_shell`, which also returns what the hook said). Returns the
        hook's exit code, or ``None`` when it did not run to its end (no command, a spawn
        failure, a timeout, an error). Only :meth:`deliver_observation` reads it.
        """
        if not spec.command:
            return None
        stdin_bytes = _named_wire(payload, payload.event)
        child_env = _hook_env(spec.drop_env, payload.cwd)
        try:
            proc = await create_group_subprocess_exec(
                *spec.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=_valid_cwd(payload.cwd),  # run at the workspace root (see _valid_cwd)
                env=child_env,
            )
        except (OSError, ValueError) as exc:
            logger.warning("lifecycle hook %r failed to start: %s", spec.command, exc)
            return None
        try:
            await _output_of(proc, stdin_bytes, spec.timeout)
        except (TimeoutError, asyncio.CancelledError) as exc:
            await terminate_process_tree(proc)  # tree, not parent-only (audit4 #2)
            if isinstance(exc, asyncio.CancelledError):
                raise
            logger.warning("lifecycle hook %r timed out after %ss", spec.command, spec.timeout)
            return None
        except Exception as exc:  # noqa: BLE001 — never propagate a lifecycle-hook failure
            logger.warning("lifecycle hook %r errored: %s", spec.command, exc)
            return None
        return proc.returncode

    # ── runners (each fully error-isolated) ───────────────────────────────────

    @staticmethod
    async def _run_in_process(hook: InProcessHook, payload: HookPayload) -> HookResult | None:
        try:
            outcome = hook(payload)
            if asyncio.iscoroutine(outcome):
                outcome = await outcome
            if outcome is None or isinstance(outcome, HookResult):
                return outcome
            logger.warning("in-process hook returned %r; ignoring", type(outcome))
            return None
        except Exception as exc:  # noqa: BLE001 — a bad hook never breaks the loop
            logger.warning("in-process hook raised %s: %s", type(exc).__name__, exc)
            return HookResult(decision=HookDecision.WARN, messages=[f"hook error: {exc}"])

    async def _run_shell(self, spec: HookSpec, payload: HookPayload) -> HookResult | None:
        """Run one shell hook as an argv array; map its exit code to a decision.

        Protocol: exit 0 = allow, exit 2 = block, anything else = warn. stdout, if
        valid JSON, may provide ``message`` and (PreToolUse) ``arguments``. Spawn
        failure / timeout / weirdness all degrade to a warning.

        A BLOCK's reason is stdout's message or, when there is none, the hook's stderr
        (ADR-0198): Claude Code feeds an exit-2 hook's stderr to the model, so a hook written
        to that contract says WHY there. Dropped, the model read a bare "blocked by hook" —
        measured 2026-09-18, fourteen times running, under a gate whose stderr said the
        instructions were already in context and to follow them. Allow and warn are
        unchanged: their stderr is noise the model never needed.
        """
        if not spec.command:
            return None
        stdin_bytes = wire_payload(payload)
        child_env = _hook_env(spec.drop_env, payload.cwd)
        try:
            proc = await create_group_subprocess_exec(
                *spec.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=_valid_cwd(payload.cwd),  # run at the workspace root (see _valid_cwd)
                env=child_env,
            )
        except (OSError, ValueError) as exc:
            logger.warning("hook %r failed to start: %s", spec.command, exc)
            return HookResult(decision=HookDecision.WARN, messages=[f"hook failed to start: {exc}"])

        try:
            stdout, stderr = await _output_of(proc, stdin_bytes, spec.timeout)
        except (TimeoutError, asyncio.CancelledError) as exc:
            await terminate_process_tree(proc)  # tree, not parent-only (audit4 #2)
            if isinstance(exc, asyncio.CancelledError):
                raise
            logger.warning("hook %r timed out after %ss", spec.command, spec.timeout)
            return HookResult(
                decision=HookDecision.WARN,
                messages=[f"hook timed out after {spec.timeout}s"],
            )
        except Exception as exc:  # noqa: BLE001 — never propagate a hook failure
            logger.warning("hook %r errored: %s", spec.command, exc)
            return HookResult(decision=HookDecision.WARN, messages=[f"hook error: {exc}"])

        code = proc.returncode
        message, mutated_args, deny, additional = self._parse_stdout(stdout)
        mutated_args = _unwire_arguments(payload.tool_name, mutated_args)
        block_reason = message or _stderr_reason(stderr)

        # Claude Code blocks via {"hookSpecificOutput": {"permissionDecision": "deny"}} on
        # exit 0 (not exit 2). Honor it as a BLOCK regardless of exit code.
        if deny:
            return HookResult(
                decision=HookDecision.BLOCK,
                messages=_msgs(block_reason) or ["blocked by hook"],
                mutated_arguments=mutated_args,
            )
        if code == 0:
            return HookResult(
                decision=HookDecision.ALLOW,
                messages=_msgs(message),
                mutated_arguments=mutated_args,
                additional_context=additional,
            )
        if code == 2:
            return HookResult(
                decision=HookDecision.BLOCK,
                messages=_msgs(block_reason) or ["blocked by hook"],
                mutated_arguments=mutated_args,
            )
        return HookResult(
            decision=HookDecision.WARN,
            messages=_msgs(message) or [f"hook exited with code {code}"],
            mutated_arguments=mutated_args,
        )

    @staticmethod
    def _parse_stdout(stdout: bytes) -> tuple[str, dict[str, Any] | None, bool, str]:
        """Best-effort parse of a hook's stdout: ``(message, mutated_arguments, deny, extra)``.

        Understands two stdout shapes:

        - **Zak-native:** ``{"message": str, "arguments": {...}}``.
        - **Claude Code** (what a host framework's Claude-Code hooks emit):
          ``{"hookSpecificOutput": {"updatedInput": {...}, "permissionDecision":
          "allow"|"deny"|"ask", "permissionDecisionReason": str}}``. ``updatedInput`` rewrites
          the tool arguments (e.g. a host framework's hook prepending
          ``export PATH=...; export HOST_SID=...`` to a Bash command); ``permissionDecision ==
          "deny"`` blocks the call — Claude Code blocks via this JSON on **exit 0**, not exit 2 —
          so it is surfaced for the caller to honor.
        """
        text = (stdout or b"").decode("utf-8", errors="replace").strip()
        if not text:
            return ("", None, False, "")
        try:
            doc = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            # Plain text on stdout is just a message.
            return (text, None, False, "")
        if not isinstance(doc, dict):
            return (text, None, False, "")
        message = doc.get("message", "")
        message = message if isinstance(message, str) else ""
        args = doc.get("arguments")
        mutated = args if isinstance(args, dict) else None
        deny = False
        additional = ""
        hso = doc.get("hookSpecificOutput")
        if isinstance(hso, dict):
            updated = hso.get("updatedInput")
            if isinstance(updated, dict):
                mutated = updated
            deny = hso.get("permissionDecision") == "deny"
            reason = hso.get("permissionDecisionReason")
            if not message and isinstance(reason, str):
                message = reason
            # PostToolUse may inject context for the model after the tool result.
            extra = hso.get("additionalContext")
            if isinstance(extra, str):
                additional = extra
        return (message, mutated, deny, additional)


#: The events a sub-agent's own calls fire in the session's hooks (ADR-0367).
SUBAGENT_HOOK_EVENTS = frozenset({HookEvent.PRE_TOOL_USE, HookEvent.POST_TOOL_USE})


class SubAgentHookManager(HookManager):
    """The session's hooks as a sub-agent's loop runs them (ADR-0367), as Claude Code does.

    Claude Code fires the session's ``PreToolUse`` and ``PostToolUse`` hooks for a
    sub-agent's tool calls "the same way they do in the main conversation" (its sub-agents
    guide, "Define hooks for subagents"), with the session's ``session_id`` and two more
    fields, ``agent_id`` and ``agent_type``. Nothing else of the session's runs in the child:
    no ``SessionStart`` (the session already started), no ``TurnEnd`` (Claude Code fires
    ``SubagentStop`` for a sub-agent, never ``Stop``, so a host's stop gate cannot hold a
    child's turn open), no ``UserPromptSubmit`` for the delegated prompt, no ``PreLLMCall``
    context and no ``PreCompact``. So this holds only the parent's tool-event hooks, shell and
    in-process, and stamps each payload with the parent's identity. ``session_id`` empty
    leaves the child's own id on the payload.
    """

    def __init__(
        self, parent: HookManager, *, session_id: str, agent_id: str, agent_type: str
    ) -> None:
        super().__init__(
            [spec for spec in parent.shell_hooks if spec.event in SUBAGENT_HOOK_EVENTS],
            in_process={
                event: list(hooks)
                for event, hooks in parent.in_process.items()
                if event in SUBAGENT_HOOK_EVENTS
            },
        )
        self._identity = {"agent_id": agent_id, "agent_type": agent_type}
        if session_id:
            self._identity["session_id"] = session_id

    async def run(self, payload: HookPayload) -> HookResult:
        """Run the parent's tool hooks for a sub-agent's call, under the parent's identity."""
        return await super().run(payload.model_copy(update=self._identity))


async def _output_of(
    process: asyncio.subprocess.Process, stdin: bytes, timeout: float
) -> tuple[bytes, bytes]:
    """What a hook prints, or ``TimeoutError``.

    Not ``asyncio.wait_for``: on Python 3.11 it loses a stop of the turn that comes as the hook
    ends (ADR-0100)."""
    async with asyncio.timeout(timeout):
        return await process.communicate(stdin)


def _valid_cwd(cwd: str) -> str | None:
    """The directory a hook should run in: the workspace root when it exists, else inherit.

    Hooks run AT the workspace root so a hook's relative command (e.g.
    ``bash scripts/...``) resolves. Guarded with ``isdir`` so a payload
    carrying a bogus/relative cwd never breaks hook spawn — it just inherits the parent cwd.
    """
    return cwd if cwd and os.path.isdir(cwd) else None


def _msgs(message: str) -> list[str]:
    return [message] if message else []


#: How much of ONE SessionStart hook's output reaches the model (ADR-0211). Generous on purpose:
#: measured 2026-09-21, a host framework's post-compaction banner is about 2,500 characters,
#: and its own header says it does not truncate. The bound exists for the hook that misbehaves,
#: not for the one that works.
_MAX_SESSION_START_CHARS = 16 * 1024

#: How much of a blocking hook's stderr reaches the model (ADR-0198). A reason is a sentence
#: or a paragraph; a hook that floods stderr must not flood the context with it.
_MAX_HOOK_STDERR_CHARS = 4000


def _stderr_reason(stderr: bytes | None) -> str:
    """A blocking hook's stderr as the reason the model reads, bounded; ``""`` when empty."""
    text = (stderr or b"").decode("utf-8", errors="replace").strip()
    if len(text) > _MAX_HOOK_STDERR_CHARS:
        text = text[:_MAX_HOOK_STDERR_CHARS].rstrip() + " … [hook stderr truncated]"
    return text


__all__ = [
    "HookEvent",
    "HookDecision",
    "HookResult",
    "HookPayload",
    "wire_payload",
    "claude_code_event_name",
    "claude_code_tool_response",
    "LLMContextPayload",
    "UserPromptSubmitPayload",
    "LifecyclePayload",
    "TurnEndPayload",
    "TurnEndResult",
    "HookSpec",
    "HookManager",
    "SUBAGENT_HOOK_EVENTS",
    "SubAgentHookManager",
    "InProcessHook",
    "InProcessTurnEndHook",
    "ContextHook",
    "LifecycleHook",
    "DEFAULT_HOOK_TIMEOUT",
]
