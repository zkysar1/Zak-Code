"""Is it there? The same answer on every Python version.

Up to Python 3.13 ``Path.is_file()``, ``is_dir()`` and ``exists()`` answer False when nothing is at
the path, and raise when it cannot be looked at, as in a folder this process may not enter. Since
Python 3.14 they answer False to both. These three answer as Python 3.11 to 3.13 did, on every
version: False when nothing is there, the ``OSError`` when it cannot be looked at. They are for code
in which a file that cannot be looked at must not count as a missing one.
"""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

#: The errors that mean that nothing is there.
_NOTHING_THERE = (errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP)
#: The same on Windows: a drive without a medium, a name no file can have, a link to itself.
_NOTHING_THERE_WINDOWS = (21, 123, 1921)


def _look(path: Path) -> os.stat_result | None:
    """What is at ``path``, links followed; None when nothing is. Raises when it cannot tell."""
    try:
        return path.stat()
    except OSError as exc:
        if exc.errno in _NOTHING_THERE or getattr(exc, "winerror", None) in _NOTHING_THERE_WINDOWS:
            return None
        raise
    except ValueError:  # a name no file can have, such as one with a NUL in it
        return None


def exists(path: Path) -> bool:
    """Whether anything is at ``path``."""
    return _look(path) is not None


def is_file(path: Path) -> bool:
    """Whether a regular file is at ``path``."""
    found = _look(path)
    return found is not None and stat.S_ISREG(found.st_mode)


def is_dir(path: Path) -> bool:
    """Whether a directory is at ``path``."""
    found = _look(path)
    return found is not None and stat.S_ISDIR(found.st_mode)
