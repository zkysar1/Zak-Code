"""The agents one framework keeps in a workspace, offered where its settings declare no starters.

The offer of ADR-0351, kept for a workspace that does not yet say in its own settings what a new
chat offers (``conversationStarters``, :mod:`zakcode.conversation_starters`). That framework keeps
its agents under ``agents/<name>/``. The workspace's rules and skills reach every chat, but an
agent's identity and what it has learned load only when ``/start <name>`` starts it, and the start
ties it to that one chat, so every new chat begins without one and a question typed before that is
answered without the agent.

An agent is a directory under ``agents/`` that holds a ``self.md``. The offer is made only where the
workspace holds the framework's start skill, since that is what the offer runs.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from zakcode.conversation_starters import ConversationStarters, Starter

#: The framework's start skill, relative to the seed root: what every offer runs.
START_SKILL = Path(".claude") / "skills" / "start" / "SKILL.md"

#: A name that can stand in a ``/start`` line as it is: one word, with no markup in it.
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def startable_agents(workspace_root: str | os.PathLike[str]) -> list[str]:
    """The agents a new chat in ``workspace_root`` can start, sorted; ``[]`` for none.

    Read from the disk on every call, so an agent made in one chat is offered in the next. A
    workspace without the start skill has none to offer, and so does one whose ``agents/`` cannot
    be read: the offer is a help, never a reason for a chat to fail.
    """
    root = Path(workspace_root)
    try:
        if not (root / START_SKILL).is_file():
            return []
        return sorted(
            child.name
            for child in (root / "agents").iterdir()
            if _NAME.fullmatch(child.name) and (child / "self.md").is_file()
        )
    except OSError:
        return []


def framework_starters(workspace_root: str | os.PathLike[str]) -> ConversationStarters:
    """The offer to start one of the workspace's agents, each in assistant mode."""
    return ConversationStarters(
        title="Start an agent before you ask anything",
        text=(
            "This workspace has agents that learn. Starting one loads who it is and what it has "
            "learned, and ties it to this chat. A new chat starts with no agent.",
            "A question typed first is answered without the agent: none of its identity, and none "
            "of what it has learned. Assistant mode answers and works when you ask, and does "
            "nothing on its own.",
        ),
        starters=tuple(
            Starter(f"Start {name} in assistant mode", f"/start {name} --mode assistant")
            for name in startable_agents(workspace_root)
        ),
    )
