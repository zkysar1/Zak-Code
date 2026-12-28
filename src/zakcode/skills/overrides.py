"""Which skills a workspace's settings files show, and to whom (ADR-0475).

Claude Code's ``skillOverrides`` sets how far a skill shows from a settings file instead of from the
skill's own frontmatter: for a skill whose ``SKILL.md`` one does not want to edit, because it is
shared or comes from somewhere else. Each key is a skill's name, each value one of four states::

    {"skillOverrides": {"legacy-context": "name-only", "deploy": "off"}}

=========================  ==============================  =====================
state                      the model                       the operator
=========================  ==============================  =====================
``on``                     is shown name and description   is shown it, runs it
``name-only``              is shown the name               is shown it, runs it
``user-invocable-only``    is refused                      is shown it, runs it
``off``                    is refused                      is refused
=========================  ==============================  =====================

A skill without an entry is ``on``. ``user-invocable-only`` does what ``disable-model-invocation:
true`` in the frontmatter does. An entry matches a skill's name, not its triggers, and one for a
skill that is not there does nothing.

The files are the hook loader's, in its order, and for each skill the last file that has an entry
decides. ``null`` declares nothing, as an absent key does. They are read once, when the skills are
discovered, because the list the model sees stays as it is for a session. Nothing here raises: a
file that does not parse is skipped without a word, because the hook loader already reports it, and
a value of the wrong shape is skipped and named.
"""

from __future__ import annotations

import json
from pathlib import Path

from zakcode.hooks.settings_loader import _settings_candidates

_KEY = "skillOverrides"

ON = "on"
NAME_ONLY = "name-only"
USER_ONLY = "user-invocable-only"
OFF = "off"

STATES = (ON, NAME_ONLY, USER_ONLY, OFF)


def load_skill_overrides(workspace_root: Path) -> tuple[dict[str, str], dict[str, str]]:
    """The state each skill has in the settings files of ``workspace_root``.

    Returns ``(states, errors)``: ``states`` maps a skill's name to one of :data:`STATES`, and
    ``errors`` maps ``<dir>/<file>:skillOverrides``, or ``...:skillOverrides[<name>]`` for one
    entry, to the reason a value was skipped. Never raises.
    """
    states: dict[str, str] = {}
    errors: dict[str, str] = {}
    for path in _settings_candidates(workspace_root):
        try:
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError, RecursionError):  # the four cases additional_directories names
            continue
        entries = data.get(_KEY) if isinstance(data, dict) else None
        if entries is None:
            continue
        where = f"{path.parent.name}/{path.name}:{_KEY}"
        if not isinstance(entries, dict):
            errors[where] = "expected an object of skill names and states; skipped"
            continue
        for name, state in entries.items():
            if state in STATES:
                states[name] = state
            else:
                errors[f"{where}[{name}]"] = f"expected one of {', '.join(STATES)}; skipped"
    return states, errors


__all__ = ["NAME_ONLY", "OFF", "ON", "STATES", "USER_ONLY", "load_skill_overrides"]
