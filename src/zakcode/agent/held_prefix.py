"""What a provider still holds of the conversation, read off its own reports (ADR-0495).

A compaction asks the model for a summary of the older part of the conversation. Written out as a
transcript (ADR-0082), that part is a text the provider has never seen, and it is paid for in full.
Asked for as the next message of the conversation itself, it is read from the prompt cache at a
tenth of that price or less. This module says when that holds. It knows no vendor's cache rules: a
call of the loop read these very messages from the cache a moment ago, or none did.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from zakcode.messages import Message

#: How long after a call read them from the cache the same messages are still counted on. Five
#: minutes after its last use is the shortest life the hosted providers document for an entry; the
#: minute in between is for the request to get there.
HELD_SECONDS = 240.0


@dataclass(frozen=True)
class SentCall:
    """One call of the main conversation as it went out, and what the provider reported of it."""

    provider: object
    #: The stored conversation it carried, without the reminders that ride one call only.
    history: list[Message]
    system: str
    tools: list[dict[str, Any]] | None
    started: float
    prompt_tokens: int
    read_tokens: int


@dataclass(frozen=True)
class HeldPrefix:
    """The start of the conversation, as the newest call sent it, that the provider holds."""

    messages: list[Message]
    system: str
    tools: list[dict[str, Any]] | None
    #: A call carried the first ``sent`` of ``messages`` in a prompt of ``prompt_tokens``, and
    #: the call after it read ``read_tokens`` of that prompt from the cache.
    sent: int
    prompt_tokens: int
    read_tokens: int
    #: When that is no longer counted on, on the clock of :func:`time.monotonic`.
    until: float


def held_prefix(
    calls: Sequence[SentCall], provider: object, last: Message, now: float
) -> HeldPrefix | None:
    """The conversation through ``last``, if ``provider`` read it from its cache within
    :data:`HELD_SECONDS`; ``None`` otherwise. ``calls`` are the newest main calls, oldest first.

    A call reads what the calls before it sent. So where a call ended at or before ``last``, the one
    after it says how much of these messages the provider holds. It has to have carried more than
    the one before it: the same request sent again reads itself, with the reminder at its end that
    no other request has. A first try that was refused is not among ``calls``; there the read is
    longer than all that the call before it sent, and that call is not what was read. A cache holds
    a request from its first character on, so all of them must have carried the same system text
    and tools, and the earlier one the same messages: one change ends what is held right there.
    """
    if not calls:
        return None
    newest = calls[-1]
    end = next(
        (i for i in range(len(newest.history) - 1, -1, -1) if newest.history[i] is last), None
    )
    if end is None:
        return None
    messages = newest.history[: end + 1]
    for before, after in zip(reversed(calls[:-1]), reversed(calls[1:]), strict=True):
        if now - after.started > HELD_SECONDS:
            return None
        if len(before.history) > len(messages) or len(after.history) <= len(before.history):
            continue
        if any(
            call.provider is not provider
            or call.system != newest.system
            or call.tools != newest.tools
            for call in (before, after)
        ):
            return None
        if any(a is not b and a != b for a, b in zip(before.history, messages, strict=False)):
            return None
        if after.read_tokens > before.prompt_tokens:
            continue
        return HeldPrefix(
            messages=messages,
            system=newest.system,
            tools=newest.tools,
            sent=len(before.history),
            prompt_tokens=before.prompt_tokens,
            read_tokens=after.read_tokens,
            until=after.started + HELD_SECONDS,
        )
    return None
