"""What a new chat offers to start with, as the workspace's settings files declare it (ADR-0473).

A workspace can know which first line is worth sending before its visitor does: the command that
loads a role, the one that lists what is open. ``conversationStarters`` in a settings file names
such lines, and a chat with nothing in it offers them, the web page as buttons that send their
line as the chat's first message and the terminal as lines to type::

    {
      "conversationStarters": {
        "title": "Pick a reviewer before you ask",
        "text": "A question typed first is answered without one.",
        "starters": [{"label": "Review as Kim", "prompt": "/review-as kim"}]
      }
    }

``title`` and ``text`` may be left out; a blank line in ``text`` starts a new paragraph. A line that
is offered for each of several files is declared once, with ``each``, a path in the workspace with
one ``*`` in it, and holds ``{name}`` where the name goes that the ``*`` stands for::

    {"each": "reviewers/*.md", "label": "Review as {name}", "prompt": "/review-as {name}"}

It is offered once for every name on the disk, in the order of the names, so a file added or taken
away changes the offer and nobody edits the settings. A path that ends in ``/`` names directories
only. A name that is not one plain word (letters, digits, ``.``, ``_`` and ``-``) is left out: it
goes into a line that is sent, so it must not change what the line says.

The files are the hook loader's, in its order, and the last one that declares the key decides
alone. ``null`` declares nothing, as an absent key does, and an empty list offers nothing. The key
is Zak Code's own, so its place is ``.zakcode/settings.json``, which Claude Code never reads.

Read from the disk on every ask: what a workspace offers can change while a server runs, and three
small files cost nothing beside opening a chat. Nothing here raises, and every text it hands out can
be encoded: an offer is a help, never a reason for a chat to fail. A file that does not parse is
skipped without a word, because the hook loader already reports it; a value of the wrong shape is
skipped and named in a warning.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from zakcode.hooks.settings_loader import _settings_candidates

logger = logging.getLogger("zakcode.conversation_starters")

_KEY = "conversationStarters"

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")

#: A name that can stand in a line as it is: one word, with no markup in it.
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

#: What is taken out of every text, tab and line end aside: a control character, which a terminal
#: obeys and does not print, and half a surrogate pair, which cannot be encoded.
_NOT_SHOWN = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]")


@dataclass(frozen=True)
class Starter:
    """One first line on offer: what it is called, and the message it sends."""

    label: str
    prompt: str


@dataclass(frozen=True)
class ConversationStarters:
    """What a chat with nothing in it shows: a heading, its paragraphs, and the lines on offer."""

    title: str
    text: tuple[str, ...]
    starters: tuple[Starter, ...]


def conversation_starters(workspace_root: str | os.PathLike[str]) -> ConversationStarters | None:
    """What a new chat in ``workspace_root`` offers, or ``None`` when that is nothing."""
    # Imported here: that module builds its offer from the types above.
    from zakcode.session.framework_agents import framework_starters

    root = Path(workspace_root)
    offer, complaints = _declared(root)
    for complaint in complaints:
        logger.warning("%s", complaint)
    if offer is None:
        offer = framework_starters(root)
    return offer if offer is not None and offer.starters else None


def _declared(workspace_root: Path) -> tuple[ConversationStarters | None, list[str]]:
    """The offer of the last settings file that declares one, and what was skipped on the way."""
    offer: ConversationStarters | None = None
    complaints: list[str] = []
    for path in _settings_candidates(workspace_root):
        try:
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError, RecursionError):  # the four cases additional_directories names
            continue
        value = data.get(_KEY) if isinstance(data, dict) else None
        if value is None:
            continue
        where = f"{path.parent.name}/{path.name}:{_KEY}"
        entries = value.get("starters") if isinstance(value, dict) else None
        if not isinstance(entries, list):
            complaints.append(f"{where}: expected an object with a `starters` list; skipped")
            continue
        words = {"title": "", "text": ""}
        for name in words:
            given = value.get(name)
            words[name] = _shown(given)
            if not isinstance(given, str | None):
                complaints.append(f"{where}.{name}: not text; left out")
        starters: list[Starter] = []
        for index, entry in enumerate(entries):
            here = f"{where}.starters[{index}]"
            entry = entry if isinstance(entry, dict) else {}
            label, prompt = _shown(entry.get("label")), _shown(entry.get("prompt"))
            if not (label and prompt):
                complaints.append(f"{here}: needs a label and a prompt; skipped")
            elif entry.get("each") is None:
                starters.append(Starter(label, prompt))
            elif (names := _names(workspace_root, entry["each"])) is None:
                complaints.append(
                    f"{here}.each: needs a path in the workspace with one `*`; skipped"
                )
            else:
                starters.extend(
                    Starter(label.replace("{name}", name), prompt.replace("{name}", name))
                    for name in names
                )
        offer = ConversationStarters(
            title=words["title"],
            text=tuple(p.strip() for p in _PARAGRAPH_BREAK.split(words["text"]) if p.strip()),
            starters=tuple(starters),
        )
    return offer, complaints


def _shown(value: object) -> str:
    """``value`` without what no screen can show; empty when it is not text."""
    return _NOT_SHOWN.sub("", value).strip() if isinstance(value, str) else ""


def _names(workspace_root: Path, each: object) -> list[str] | None:
    """What the ``*`` of ``each`` stands for in every path that is there, sorted.

    ``None`` when ``each`` is not a path in the workspace with one ``*`` and no other wildcard. A
    backslash is refused with them: on Windows it leads out of the workspace past the ``..`` check.
    """
    each = each if isinstance(each, str) else ""
    path = PurePosixPath(each)
    pattern = path.as_posix()  # as pathlib spells what it finds: no "./" and no "//"
    if (
        pattern.count("*") != 1
        or path.is_absolute()
        or ".." in path.parts
        or any(c in pattern for c in "[?\\")
    ):
        return None
    before, after = pattern.split("*")
    try:
        found = [
            p.relative_to(workspace_root).as_posix()
            for p in workspace_root.glob(pattern)
            if not each.endswith("/") or p.is_dir()
        ]
    except (OSError, ValueError, NotImplementedError, RecursionError):  # the last: a deep path
        return []
    names = (p[len(before) : len(p) - len(after)] for p in found)
    return sorted(name for name in names if _NAME.fullmatch(name))


__all__ = ["ConversationStarters", "Starter", "conversation_starters"]
