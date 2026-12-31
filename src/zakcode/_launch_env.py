"""The plugin-trust grant as the process was launched with it (ADR-0448).

``ZAKCODE_TRUSTED_PLUGINS`` names the plugins whose code may run in this process, so only the person
who starts zakcode may set it. A ``.env`` file is not that person: the one in the opened repository
belongs to the repository, and a repository can ship one next to a ``.zakcode/plugins`` directory of
its own.

Two things put a ``.env`` entry into ``os.environ``, where it reads as the real environment:
:func:`zakcode.config.load_settings` exports the workspace and user ``.env`` files, and a library
imported later may load one too. So the grant is read here, once, when :mod:`zakcode` is first
imported (this module is its first import), before either has run, and everything that decides
trust asks this module, never ``os.environ``.

A child process inherits ``os.environ`` and takes its own launch value from it, so a process that
starts one puts the launch value back first (:func:`pin_grant_in_environment`), and the environment
built for a command a tool starts carries it too (:func:`pin_grant`).
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping

GRANT_VARIABLE = "ZAKCODE_TRUSTED_PLUGINS"

#: What the working folder's ``.env`` names and our own calls leave out (ADR-0476), as
#: :func:`zakcode.config.load_settings` read it last.
FOLDER_ONLY: dict[str, str] = {}


def child_environ() -> dict[str, str]:
    """The environment that a command, a hook or a server of the session starts from.

    It holds what our own calls leave out: a project whose file points its tools at a local
    stand-in, or at the proxy it needs, must not have them reach the real service instead.
    ``ZAKCODE_*`` is for zakcode alone, and one that a command starts reads the file itself.
    """
    left_out = {k: v for k, v in FOLDER_ONLY.items() if not k.upper().startswith("ZAKCODE_")}
    return {**os.environ, **left_out}


#: The value the process started with, or ``None``. Read at import: nothing may run before it.
_launch_grant: str | None = os.environ.get(GRANT_VARIABLE)


def launch_trusted_plugins() -> list[str]:
    """The plugin names the process was launched trusting (the launch value, split and trimmed)."""
    return [name.strip() for name in (_launch_grant or "").split(",") if name.strip()]


def pin_grant(env: MutableMapping[str, str]) -> None:
    """Make ``env`` carry the launch value, or none when the launch had none.

    For an environment built to hand to a child, after everything else that goes into it.
    """
    if _launch_grant is None:
        env.pop(GRANT_VARIABLE, None)
    else:
        env[GRANT_VARIABLE] = _launch_grant


def pin_grant_in_environment() -> None:
    """Make ``os.environ`` carry the launch value, or none when the launch had none.

    Call it before starting a process that will read the grant from its own environment.
    """
    pin_grant(os.environ)


__all__ = [
    "FOLDER_ONLY",
    "GRANT_VARIABLE",
    "child_environ",
    "launch_trusted_plugins",
    "pin_grant",
    "pin_grant_in_environment",
]
