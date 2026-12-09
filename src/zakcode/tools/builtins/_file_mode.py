"""Carry a file's permission bits across the temp-file rename the save tools use.

A tool that saves a file writes the new bytes to a temp file beside it and renames the temp file
over it, so a reader never sees half a file. The temp file is made owner-only, so without this
step every saved file would come out owner-only: a script would lose its executable bit and a
group-readable file would go private. ``match_target_mode`` gives the temp file the mode its
target has, or, for a file that does not exist yet, the mode a plain ``open()`` would give it. The
exception is a new file whose name reads as a secret (``.env``, ``.env.*``, ``id_*``, ``*.key``,
``*.pem``, or a name holding ``token``, ``secret`` or ``credential``): it stays owner-only.
"""

from __future__ import annotations

import contextlib
import os
import sys
import uuid
from pathlib import Path

# Permission bits only. A write in place by an unprivileged process clears the set-id bits, and a
# replacement is a new file owned by this process, so set-id and sticky bits are not carried.
_PERMISSION_BITS = 0o777

# The mode of a new file whose name reads as a secret: owner read and write, whatever the umask.
_OWNER_ONLY = 0o600

# A name holding one of these words reads as a secret wherever the word sits in it.
_SECRET_WORDS = ("token", "secret", "credential")


def match_target_mode(tmp_name: str, target: Path) -> None:
    """Give the temp file ``tmp_name`` the permission bits ``target`` has, or would get.

    A file that does not exist yet would get what ``open()`` gives it, or owner-only when its name
    reads as a secret. The save tools pass a resolved path, so through a symlink the name that
    counts is the destination's.

    Call it just before ``os.replace(tmp_name, target)``. It is best effort: a filesystem that
    refuses ``chmod`` leaves the temp file as it was made and the save goes on, as it did before
    the mode was carried at all. On Windows it does nothing: a mode there is the read-only
    attribute alone, and a read-only temp file made for a refused rename is one the cleanup cannot
    delete.
    """
    if sys.platform == "win32":
        return
    with contextlib.suppress(OSError):
        os.chmod(tmp_name, _target_mode(target))


def _target_mode(target: Path) -> int:
    try:
        return os.stat(target).st_mode & _PERMISSION_BITS
    except FileNotFoundError:
        if _reads_as_secret(target.name):
            return _OWNER_ONLY
        return _new_file_mode(target.parent)


def _reads_as_secret(name: str) -> bool:
    """Whether a file's own name reads as a secret, so a new file of that name is made owner-only.

    The name is compared in lower case. It reads as a secret when it is ``.env`` or starts with
    ``.env.``, starts with ``id_``, ends with ``.key`` or ``.pem``, or holds a word of
    ``_SECRET_WORDS``. Only the name counts, not the directory it is in. The test is a guess from
    the name and errs toward private: a ``tokenizer.py`` or a ``.env.example`` reads as one too.
    """
    lowered = name.lower()
    return (
        lowered == ".env"
        or lowered.startswith((".env.", "id_"))
        or lowered.endswith((".key", ".pem"))
        or any(word in lowered for word in _SECRET_WORDS)
    )


def _new_file_mode(directory: Path) -> int:
    """The mode a plain ``open(path, "w")`` gives a new file in ``directory``.

    Read off a probe file made the way ``open()`` makes one (create, exclusive, mode 0o666), so
    the umask and any default ACL of the directory apply as the kernel applies them. The umask
    itself can only be read by setting it, and that is process-wide: a thread creating a file
    between the two calls would get no mask at all.
    """
    probe = directory / f".zaktmp-mode-{uuid.uuid4().hex}"
    fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        return os.fstat(fd).st_mode & _PERMISSION_BITS
    finally:
        os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(probe)
