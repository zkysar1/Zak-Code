"""A file that cannot be looked at is told from one that is not there, on every Python version.

Up to Python 3.13 ``Path.is_file()``, ``is_dir()`` and ``exists()`` raise when the look is refused.
Since Python 3.14 they answer False. ``zakcode.file_questions`` answers as the earlier versions did,
and the places below ask it. Two more have their case beside their other ones: the hooks of a
settings file in ``test_settings_hooks_refresh.py`` and the MCP config in ``test_mcp_config.py``.
"""

from __future__ import annotations

import errno
import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from zakcode import _find_repo_root
from zakcode.agent.best_of_attempts import _unchanged_since_snapshot
from zakcode.agent.prompt import _project_chain
from zakcode.config import load_settings
from zakcode.file_questions import exists, is_dir, is_file
from zakcode.identity import load_identity
from zakcode.permissions_settings import load_settings_permissions
from zakcode.plugins.discovery import discover_dir_plugins
from zakcode.providers.spend_gate import SpendGate
from zakcode.rules import discover_rule_dir
from zakcode.session.store import Session, SessionStore
from zakcode.skills import discover_skill_dir
from zakcode.tools.builtins._proc import child_environment
from zakcode.workspace_env import settings_env

QUESTIONS = pytest.mark.parametrize(
    "ask, pathlib_ask",
    [(exists, Path.exists), (is_file, Path.is_file), (is_dir, Path.is_dir)],
    ids=["exists", "is_file", "is_dir"],
)
Ask = Callable[[Path], bool]


def _put(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


# ── the three questions ──────────────────────────────────────────────────────────


@QUESTIONS
def test_what_can_be_looked_at_is_answered_as_pathlib_answers_it(
    ask: Ask, pathlib_ask: Ask, tmp_path: Path
) -> None:
    _put(tmp_path / "file")
    (tmp_path / "folder").mkdir()
    names = ["file", "folder", "nothing", "file/below", "no\0name"]
    if sys.platform != "win32":  # making a link takes a right there that a plain user lacks
        for link in ("file", "folder", "nothing"):
            (tmp_path / f"to-{link}").symlink_to(link)
        (tmp_path / "loop").symlink_to("loop")
        names += ["to-file", "to-folder", "to-nothing", "loop"]
    for name in names:
        assert ask(tmp_path / name) is pathlib_ask(tmp_path / name), name


def _outcome(ask: Ask, path: Path, error: OSError, monkeypatch: pytest.MonkeyPatch) -> object:
    """The answer when the look ends in ``error``, or that error when it is raised."""

    def stat(self: Path, **kwargs: object) -> os.stat_result:
        raise error

    monkeypatch.setattr(Path, "stat", stat)
    try:
        return ask(path)
    except OSError as exc:
        return exc


@QUESTIONS
def test_four_errors_mean_that_nothing_is_there_and_any_other_is_raised(
    ask: Ask, pathlib_ask: Ask, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for code in errno.errorcode:
        error = OSError(code, os.strerror(code))
        nothing = code in (errno.ENOENT, errno.ENOTDIR, errno.EBADF, errno.ELOOP)
        said = _outcome(ask, tmp_path / "x", error, monkeypatch)
        assert said is (False if nothing else error), errno.errorcode[code]
        if sys.version_info < (3, 14):  # where the answers come from
            assert said is _outcome(pathlib_ask, tmp_path / "x", error, monkeypatch)


@QUESTIONS
def test_three_windows_errors_mean_that_nothing_is_there(
    ask: Ask, pathlib_ask: Ask, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for code, nothing in ((21, True), (123, True), (1921, True), (5, False)):
        error = OSError(errno.EINVAL, "refused")
        error.winerror = code  # type: ignore[attr-defined,unused-ignore]
        said = _outcome(ask, tmp_path / "x", error, monkeypatch)
        assert said is (False if nothing else error), code
        if sys.version_info < (3, 14):
            assert said is _outcome(pathlib_ask, tmp_path / "x", error, monkeypatch)


# ── the places that ask them ─────────────────────────────────────────────────────


@pytest.fixture
def close(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path], None]:
    """Close a folder: every look at something in it is refused.

    Patched where pathlib and ``os.path`` both look, so that it holds as root, whom the mode of a
    folder does not stop, and on Windows.
    """

    def _close(folder: Path) -> None:
        inside = os.path.join(os.path.realpath(folder), "")
        real_stat = os.stat

        def stat(path: object, *args: object, **kwargs: object) -> os.stat_result:
            if isinstance(path, (str, Path)) and os.path.realpath(path).startswith(inside):
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return real_stat(path, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(os, "stat", stat)

    return _close


#: The folder to close, and what asks for something in it.
Place = tuple[Path, Callable[[], object]]


def permission_settings(root: Path) -> Place:
    _put(root / ".claude" / "settings.json", "{}")
    return root / ".claude", lambda: load_settings_permissions(root)


def env_block(root: Path) -> Place:
    _put(root / ".claude" / "settings.json", "{}")
    return root / ".claude", lambda: settings_env(root)


def env_file(root: Path) -> Place:
    _put(root / ".env")
    return root, load_settings  # reads the working directory's


def shell_env_file(root: Path) -> Place:
    _put(root / ".zakcode" / "env")
    return root / ".zakcode", lambda: child_environment(str(root))


def ledger(root: Path) -> Place:
    SpendGate(root / "ledger.json").set_budget(1.0, 0.1, 0.0)
    return root, lambda: SpendGate(root / "ledger.json")


def rules_folder(root: Path) -> Place:
    _put(root / "rules" / "one.md", "text")
    return root, lambda: discover_rule_dir(root / "rules")


def rule_file(root: Path) -> Place:
    _put(root / "rules" / "one.md", "text")
    return root / "rules", lambda: discover_rule_dir(root / "rules")


def identity(root: Path) -> Place:
    _put(root / ".zakcode" / "self.md", "text")
    return root / ".zakcode", lambda: load_identity(root)


def skills_folder(root: Path) -> Place:
    (root / "skills" / "one").mkdir(parents=True)
    return root, lambda: discover_skill_dir(root / "skills")


def skill_folder(root: Path) -> Place:
    (root / "skills" / "one").mkdir(parents=True)
    return root / "skills", lambda: discover_skill_dir(root / "skills")


def plugins_folder(root: Path) -> Place:
    (root / "plugins" / "one").mkdir(parents=True)
    return root, lambda: discover_dir_plugins(root / "plugins")


def plugin_folder(root: Path) -> Place:
    (root / "plugins" / "one").mkdir(parents=True)
    return root / "plugins", lambda: discover_dir_plugins(root / "plugins")


def repository(root: Path) -> Place:
    (root / ".git").mkdir()
    return root, lambda: _find_repo_root(root)


def project(root: Path) -> Place:
    (root / ".git").mkdir()
    return root, lambda: _project_chain(root)


def workspace_file(root: Path) -> Place:
    live, copy = _put(root / "live" / "a.py"), _put(root / "copy" / "a.py")
    return live.parent, lambda: _unchanged_since_snapshot([Path("a.py")], live.parent, copy.parent)


def transcript(root: Path) -> Place:
    store = SessionStore(root / "sessions")

    def delete_a_chat() -> object:
        chat = Session(cwd=".", model="m")
        store.save(chat)
        _put(store.transcript_path(chat.id))
        return store.trash(chat.id)

    return root / "transcripts", delete_a_chat


@pytest.mark.parametrize(
    "place",
    [
        permission_settings,
        env_block,
        env_file,
        shell_env_file,
        ledger,
        rules_folder,
        rule_file,
        identity,
        skills_folder,
        skill_folder,
        plugins_folder,
        plugin_folder,
        repository,
        project,
        workspace_file,
        transcript,
    ],
    ids=lambda place: place.__name__,
)
def test_what_cannot_be_looked_at_is_an_error_not_a_missing_file(
    place: Callable[[Path], Place],
    tmp_path: Path,
    close: Callable[[Path], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    folder, ask = place(tmp_path)
    ask()  # while it can be looked at, no error
    close(folder)
    with pytest.raises(PermissionError):
        ask()
