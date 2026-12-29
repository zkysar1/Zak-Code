"""The ``read_rule`` tool — fetch ONE rule body by name (Vinheim Lever A, chunk 2).

This is the retrieval half of ``lean_rules``. Chunk 1 (commit 5e9e98f) added
:meth:`~zakcode.rules.RuleRegistry.render_index`, which puts every rule's *name + summary +
path* in the cached prefix instead of every rule's full *body*. On a rules-heavy "mind" that
is both far smaller and strictly more complete — the full render is bounded by
``MAX_RULES_TOTAL_CHARS`` and silently drops rules past the budget, while the index lists all
of them. But an index is only worth having if fetching a body is cheap and unambiguous.

A named ``read_rule(name)`` needs no path from the index and, more importantly, makes the
affordance explicit *in the tool schema itself* — an expressive signature guides correct use
without needing examples. It also decouples retrieval from the on-disk layout: the model asks
for a rule by the name it was shown, and the registry resolves it.

Read-only by construction: the tool answers from the already-discovered
:class:`~zakcode.rules.RuleRegistry` and takes no path from the model. Before it answers it
re-reads the file each rule was discovered at, following a symlink there as discovery does, and
keeps that copy when the body changed (ADR-0420). ``READ_ONLY`` tier, never prompts.

The registry arrives on the :class:`ToolContext`; it is ``None`` when rules are disabled, and
the tool degrades to a clean error rather than raising.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable
from typing import Any

from zakcode.config import PermissionTier
from zakcode.rules import reread_rule
from zakcode.tools.base import (
    RULE_POINTER,
    ConcurrencyClass,
    Tool,
    ToolContext,
    ToolResult,
    ToolSpec,
    _match_skill_name,
)

#: Cap on a single returned body, so one pathological rule cannot dominate a turn's context.
#: Nothing earlier bounds it: ``MAX_RULE_FILE_CHARS`` cuts what the PROMPT shows of a rule and
#: what ``save_rule`` accepts, and a rule written by hand can be any size. Truncation is
#: announced in the output rather than silent.
MAX_RULE_BODY_CHARS = 16000

#: The answer to a repeat of a rule whose text is still in the conversation (ADR-0372, ADR-0379),
#: once the window has been sent that text again :data:`_MAX_RESENDS` times (ADR-0450).
#: Numbered, so the model sees how often it has asked for the same text; it names the
#: plan's current step and restates the rule's summary. The text comes back with ``refresh=true``;
#: an ask right after this line gets :data:`JUST_ASKED` (ADR-0387). ADR-0372 gave this line once
#: and then the body, and the body was asked for again within minutes: measured 2026-11-10 on ten
#: worker sessions, one read three rules nine times each in 21 minutes with one plan update and no
#: other tool between them.
ALREADY_READ = (
    "[already read; ask {n}] Rule {name!r} is in your context from an earlier read_rule call, "
    "unchanged; this is ask {n} for it. Apply the text you have{step}. Reading it again changes "
    "nothing; call read_rule with refresh=true only if you need its exact wording.{summary}"
)

#: How far back the ask count is read (ADR-0379); past it, the pointer keeps this number.
_MAX_COUNTED_ASKS = 99

#: How alike (difflib ratio of the lowercased names) a rule name must be to a name that matches no
#: rule to be offered first in the not-found answer (ADR-0380). The skill catalog's suggest line
#: (ADR-0040): rule names are hyphenated phrases that share connective words, so at the tool
#: registry's 0.6 unrelated names already score as neighbours.
_CLOSEST_RULE_RATIO = 0.72

#: The answer to an ask that comes right after that rule's own pointer line, with no other tool
#: result between (ADR-0387). ADR-0381 sent the text again here. Measured 2026-11-17 on two worker
#: sessions: the same rule was asked again at once after 4 of the 7 texts sent again, against 8 of
#: 17 pointers and 1 of 4 exact-repeat refusals, and those 7 texts were 25,877 of the 39,711
#: characters of rule text sent while the model already held it. So this line says where the text
#: is and that the ask changed nothing; it opens like the pointer, so the count goes on.
JUST_ASKED = (
    "[already read; ask {n}] Rule {name!r} was answered by the tool result just before this call, "
    'and its text has not changed: it is in your context, from "# {name}" to '
    '"[end of rule {name!r}]". This ask changed nothing. Apply that text{step} and go on with '
    "your work; refresh=true returns it again only if you need its exact wording."
)

#: The answer to a plain ask for a rule pinned whole in the system prompt (``alwaysApply``,
#: ADR-0105, ADR-0387), past the same :data:`_MAX_RESENDS` copies. Before ADR-0387, the first ask
#: in each window sent the text the prompt already
#: held, and later ones alternated pointer and text: measured 2026-11-17 on one worker session,
#: three pinned rules sent 13,834 such characters, and the rule its host pinned for being read
#: most was asked seven times in three minutes. Opens like the pointer, so the count goes on.
#: It sends the model back to its step and no longer tells it to apply the rule there (ADR-0423):
#: a pinned rule states its own condition, and measured 2026-11-28 on one worker session a pinned
#: rule was asked 84 times in two hours, most asks answered by this line telling the model to
#: apply it to the step it was on.
PINNED = (
    "[already read; ask {n}] Rule {name!r} is pinned: its full text is in your system prompt, "
    'under the heading "## {name}", and it is always in force, so this ask changed nothing. Go '
    "back{step} and carry on; refresh=true returns it here only if you need it as a tool result."
)

#: How the text a ``refresh=true`` ask sends begins when the model already holds it, in the
#: conversation or pinned in the system prompt (ADR-0413). The next refresh looks for this whole
#: string, head and text, so one refresh is answered with the text while it is held, and one after
#: it gets :data:`REFRESHED` until a compaction or an elision takes that copy away.
REFRESH_HEAD = "[sent again on refresh] Rule {name!r}:\n"

#: The answer to a ``refresh=true`` ask while the copy an earlier refresh sent is still in the
#: conversation (ADR-0413). Before, every refresh sent the text again: measured over 72 hours to
#: 2026-11-27 on eleven worker sessions, 138 of the 180 refreshes answered with the text came after
#: an earlier refresh of the same rule with no compaction between, 646,912 characters, and one
#: session asked for one rule 32 times that way. Opens like the pointer, so the count goes on.
REFRESHED = (
    "[already read; ask {n}] Rule {name!r} was sent again on an earlier refresh=true ask, and that "
    'copy is still in your context, unchanged, after "[sent again on refresh] Rule {name!r}". '
    "Another refresh sends nothing new. Apply that text{step} and go on with your work."
)

#: How many times a context window answers a plain ask for a rule the model already holds, pinned
#: in the system prompt or in an earlier result, with the rule's text again before a pointer
#: answers it (ADR-0450). Measured over 24 hours on eleven worker sessions on one local model, the
#: same rule was asked again within three tool calls after 388 of 709 pointers, and after 27 of 437
#: texts.
_MAX_RESENDS = 2

#: How a text sent again on a plain ask begins (ADR-0450). Numbered from 2, the first read being
#: copy 1, so how many copies the window holds is read back from the conversation as the pointer's
#: count is: a compaction or an elision that takes them away starts it over with nothing to reset.
RESENT_HEAD = "[sent again; copy {n}] Rule {name!r}, the same text as your earlier copy:\n"


def _resent_head(name: str, n: int) -> str:
    """How copy ``n`` (2 or more) of rule ``name``'s text begins when a plain ask sends it again."""
    return RESENT_HEAD.format(n=n, name=name)


def _resends_held(ctx: ToolContext, name: str) -> int:
    """How many copies of rule ``name`` that a plain ask sent again are still in the conversation
    (ADR-0450), read back as the pointer's count is (ADR-0379)."""
    in_context = getattr(ctx, "in_context", None)
    n = 0
    while n < _MAX_RESENDS and in_context is not None and in_context(_resent_head(name, n + 2)):
        n += 1
    return n


def _held(ctx: ToolContext, text: str) -> bool:
    """True when the conversation already holds this rule text in an earlier tool result (ADR-0372).

    The text a compaction carried sits in a system message and does not count (ADR-0417)."""
    held = getattr(ctx, "in_tool_results", None) or getattr(ctx, "in_context", None)
    return held is not None and bool(held(text))


#: How the text begins when the rule's file was edited after the session loaded it (ADR-0420).
#: The prompt keeps the copy it was rendered with, so this line is what says which copy is current.
EDITED_HEAD = (
    "[edited since loaded] Rule {name!r} was changed on disk after this session loaded it. This "
    "is its current text, and it replaces every earlier copy, the one in your system prompt "
    "included:\n"
)


def _right_after_its_pointer(ctx: ToolContext, name: str) -> bool:
    """True when the conversation's most recent tool result is a pointer line for rule ``name``:
    the plain one, :data:`JUST_ASKED` or :data:`PINNED`, which all open the same way."""
    last = getattr(ctx, "last_tool_output", None)
    previous = last() if last is not None else None
    head = r"\[already read; ask [0-9]+\] Rule " + re.escape(repr(name)) + " "
    return previous is not None and re.match(head, previous) is not None


def _pointer_head(name: str, n: int) -> str:
    """How ask ``n``'s pointer for rule ``name`` begins: the count reads these back."""
    return f"[already read; ask {n}] Rule {name!r} "


def rule_text(name: str, rule: Any) -> str | None:
    """The text ``read_rule`` returns for ``rule`` under ``name``, or ``None`` for an empty body.

    One function renders it for the tool and for the rules a compaction carries (ADR-0386), so a
    carried text is the very string the pointer's check (ADR-0372) looks for."""
    body = (rule.content or "").strip()
    if not body:
        return None
    if len(body) > MAX_RULE_BODY_CHARS:
        body = body[:MAX_RULE_BODY_CHARS] + f"\n\n[truncated at {MAX_RULE_BODY_CHARS} chars]"
    # The closing line makes the text self-delimiting: a rule whose last lines were deleted on
    # disk is a prefix of the older text, and without it the check below read that as unchanged.
    return f"# {name}\n{body}\n[end of rule {name!r}]"


def _pointer(
    rule: Any,
    name: str,
    ctx: ToolContext,
    in_context: Callable[[str], bool] | None,
    template: str = ALREADY_READ,
) -> str:
    """The answer to a repeat: ask N, where N - 1 of this rule's pointers are still in the
    conversation. A conversation read, as ADR-0372's check is, so a compaction or an elision
    that takes the pointers away starts the count over with nothing to reset. ``template`` is
    the plain pointer, :data:`JUST_ASKED` or :data:`PINNED` (ADR-0387)."""
    n = 1
    while n <= _MAX_COUNTED_ASKS and in_context is not None and in_context(_pointer_head(name, n)):
        n += 1
    network = getattr(ctx, "task_network", None)
    current = network.current() if network is not None else None
    step = f" to your current step, {current.title!r}" if current is not None else ""
    summary = rule.summary()
    return template.format(
        n=n, name=name, step=step, summary=f" Its summary: {summary}" if summary else ""
    )


def pinned_in_prompt(rule: Any, in_prompt: Callable[[str], bool] | None) -> bool:
    """True when ``in_prompt`` finds this rule's whole text in the system prompt: pinned
    (ADR-0105), and its block in the prompt's rules uncut, so neither the per-rule cap nor the
    rules budget took any of it.

    Never for a copy taken after the rule's file was edited (ADR-0420): the prompt was rendered
    before the edit, and a block that only begins the same way, as after an edit that cut the
    rule's last lines, is not its text. The tool and a compaction's carry (ADR-0386) both ask
    this, so a pointer and the carry agree on what the prompt holds."""
    body = (rule.content or "").strip()
    pinned = getattr(rule, "always_apply", False) and not getattr(rule, "edited", False)
    if not pinned or not body or in_prompt is None:
        return False
    return bool(in_prompt(f"## {rule.name}\n{body}"))


def _pinned_in_prompt(ctx: ToolContext, rule: Any) -> bool:
    """:func:`pinned_in_prompt`, asked through the context's view of the system prompt."""
    return pinned_in_prompt(rule, getattr(ctx, "in_prompt", None))


def _find_rule(registry: Any, name: str) -> tuple[str, Any] | None:
    """The rule ``name`` names, with the name it is registered under, or ``None``.

    Case-insensitive second pass: the model is copying a name out of prose, so a capitalisation
    slip should not read as "no such rule" when one plainly exists."""
    rule = registry.get(name)
    if rule is not None:
        return name, rule
    lowered = name.lower()
    for candidate in registry.names():
        if candidate.lower() == lowered:
            rule = registry.get(candidate)
            return (candidate, rule) if rule is not None else None
    return None


def _refreshed(name: str, text: str) -> str:
    """What a ``refresh=true`` ask sends for a text the model already holds (ADR-0413)."""
    return REFRESH_HEAD.format(name=name) + text


def _not_a_rule(name: str, registry: Any, ctx: ToolContext) -> str:
    """The fix text for a name that matches no rule (ADR-0380, ADR-0424).

    A skill of that name is named as one. Otherwise the one or two closest rule names lead, then
    the answer says where the rules are listed and how another document is found. It does not
    list every rule: the system prompt already lists the rules by name, and the names
    asked for were mostly skills and other documents. Measured over 12 hours on eleven worker
    sessions: 32 such answers, each ending "Use one of the available rules:" and every rule name;
    4 of them were followed by 14 to 18 rule texts read in the next 10 minutes."""
    skills = ctx.skill_resolver
    if skills is not None:
        try:
            match = _match_skill_name(name, list(skills.names()))
        except Exception:  # noqa: BLE001 — a hint must never break the tool
            match = None
        if match is not None:
            return f'{name!r} is a skill, not a rule: load it with Skill(skill="{match}").'
    # The closest one or two names lead (ADR-0380): a session asked again and again for a name a
    # few letters off a rule the list held.
    by_lower = {candidate.lower(): candidate for candidate in registry.names()}
    close = difflib.get_close_matches(name.lower(), list(by_lower), n=2, cutoff=_CLOSEST_RULE_RATIO)
    lead = f"Did you mean {' or '.join(repr(by_lower[c]) for c in close)}? " if close else ""
    return (
        f"{lead}Your system prompt lists the rules by name. For another document, "
        f"find a file named {name + '.md'!r} with your file tools and read it."
    )


def _pointer_template(
    ctx: ToolContext, rule: Any, name: str, text: str, refresh: bool
) -> str | None:
    """The pointer that answers this ask, or ``None`` when the rule's text itself is sent.

    ONE decision, read by :meth:`ReadRuleTool.execute` and by :func:`would_point`, so the
    lookup-only bound (ADR-0399) never refuses an ask the tool would have answered with text."""
    in_context = getattr(ctx, "in_context", None)
    if refresh:
        # The way back to the text, once while it is held: a refresh while the copy the last one
        # sent is still in the conversation would send that same string again (ADR-0413).
        if in_context is not None and in_context(_refreshed(name, text)):
            return REFRESHED
        return None
    # A rule the model holds, pinned whole in the system prompt or in an earlier answer, gets its
    # text again, marked, _MAX_RESENDS times a window, and only then a pointer (ADR-0450): the model
    # asked past a pointer more than half the time and past the text one time in sixteen. Past the
    # resends the pinned line says where the text is (ADR-0387), and a repeat of any other rule gets
    # the numbered pointer (ADR-0379), the firmer one right after its own pointer (ADR-0387).
    # The text a compaction carried sits in a system message, not in a tool result, so the first
    # ask after it gets the text and later ones the pointer (ADR-0417).
    pinned = _pinned_in_prompt(ctx, rule)
    if (pinned or _held(ctx, text)) and _resends_held(ctx, name) >= _MAX_RESENDS:
        if pinned:
            return PINNED
        return JUST_ASKED if _right_after_its_pointer(ctx, name) else ALREADY_READ
    return None


def would_point(args: dict[str, Any], ctx: ToolContext) -> bool:
    """True when ``read_rule`` would answer ``args`` with a pointer and send no rule text.

    The decision :meth:`ReadRuleTool.execute` makes, without its one side effect (the ask count a
    compaction reads, ADR-0386), so the loop can ask it of a call it has not run (ADR-0399).
    False for every other answer: a first read, a ``refresh=true`` ask the text goes out for
    (ADR-0413), a name that matches no rule, an empty body, rules disabled."""
    registry = getattr(ctx, "rule_registry", None)
    name = args.get("name")
    if registry is None or not isinstance(name, str) or not name.strip():
        return False
    found = _find_rule(registry, name.strip())
    if found is None:
        return False
    name, rule = found
    if reread_rule(rule) is not None:
        return False  # its file was edited since it was loaded: the new text goes out (ADR-0420)
    text = rule_text(name, rule)
    refresh = args.get("refresh") is True
    return text is not None and _pointer_template(ctx, rule, name, text, refresh) is not None


class ReadRuleTool(Tool):
    """Return one rule's full body by name, from the session's discovered rule registry."""

    spec = ToolSpec(
        name="read_rule",
        description=(
            "Read one project rule's full text by name. Your context lists the available rules "
            "as an index (name + one-line summary); call this the first time a rule's summary "
            "looks relevant, then apply the rule you get back. A rule's text stays in your "
            "context and does not change: read each rule once, and when its summary looks "
            "relevant again, at a new plan step too, apply the text you already have. Use the "
            "name exactly as it appears in that index."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "The rule name to read, exactly as it appears in the rules index."
                    ),
                },
                "refresh": {
                    "type": "boolean",
                    "description": (
                        "true returns the full text again although it is still in your "
                        "context. Only for when you need its exact wording: the text does not "
                        "change between reads."
                    ),
                },
            },
            "required": ["name"],
        },
        required_permission=PermissionTier.READ_ONLY,
        # A registry lookup plus a read of the rule's own file (ADR-0420). Its writes are the ask
        # count and an edited copy kept in the registry, so two asks for one rule in one batch at
        # worst both send its text: safe to fan out alongside other reads when the model wants
        # several rules at once (the common case after scanning the index).
        concurrency=ConcurrencyClass.READ_ONLY_SAFE,
    )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        registry = getattr(ctx, "rule_registry", None)
        if registry is None:
            return ToolResult.error(
                "rules are not enabled in this session, so read_rule is unavailable."
            )
        name = args.get("name")
        if not isinstance(name, str) or not name.strip():
            return ToolResult.error("'name' is required and must be a non-empty string.")
        name = name.strip()

        found = _find_rule(registry, name)
        if found is None:
            return ToolResult.error(
                f"no rule named {name!r}.", fix=_not_a_rule(name, registry, ctx)
            )

        name, rule = found
        edited = reread_rule(rule)
        if edited is not None:
            # The file was edited after the session loaded it (ADR-0420). The prompt, earlier
            # results and a carried copy hold the old text, so the new one is answered against
            # from now on: kept in the registry, which a compaction's carry also reads.
            registry.add(edited, replace=True)
            rule = edited
        text = rule_text(name, rule)
        if text is None:
            return ToolResult.error(
                f"rule {name!r} exists but its body is empty.",
                fix="The rule file may be a stub; proceed without it.",
            )
        # Every ask for a rule that exists is counted, pointers included: a compaction carries
        # the most-asked texts across it (ADR-0386).
        note = getattr(ctx, "note_rule_read", None)
        if note is not None:
            note(name)
        refresh = args.get("refresh") is True
        in_context = getattr(ctx, "in_context", None)
        # A file edited since the last answer sends its text whatever the pointers would say, as
        # would_point already tells the loop (ADR-0420). The prompt or an earlier result can hold
        # this very text, after an edit and a revert, and a pointer to it would say nothing
        # changed while the newest copy the model holds says the edit replaced it.
        template = None
        if edited is None:
            template = _pointer_template(ctx, rule, name, text, refresh)
        if template is not None:
            # Flagged, so the stuck ladder can count a run of asks answered this way (ADR-0399).
            pointer = _pointer(rule, name, ctx, in_context, template)
            return ToolResult.ok(pointer, data={RULE_POINTER: True})
        if refresh and (
            _pinned_in_prompt(ctx, rule) or (in_context is not None and in_context(text))
        ):
            # A text the model holds, sent again on purpose: marked, so the next refresh can tell
            # this copy is still there (ADR-0413).
            text = _refreshed(name, text)
        elif not refresh and edited is None and _held(ctx, text):
            # A plain ask for a text the model holds, under the window's resends: sent again,
            # numbered, so the next ask can count the copies this window holds (ADR-0450).
            text = _resent_head(name, _resends_held(ctx, name) + 2) + text
        if getattr(rule, "edited", False):
            # Newer than the copy in the prompt: said so, every time this text goes out. The line
            # goes before a refresh's own line, so the next refresh still finds that copy.
            return ToolResult.ok(EDITED_HEAD.format(name=name) + text, verbatim=True)
        return ToolResult.ok(text, verbatim=True)  # instructions, never clamped
