"""A tool that saves a file through a temp file keeps the file's permission bits.

The save tools write the new bytes to a temp file beside the target and rename it over the target.
The temp file is made owner-only, so before the mode was carried across the rename every file these
tools wrote came out owner-only: a script lost its executable bit and a group-readable file went
private. A file that does not exist yet gets the mode a plain ``open()`` gives it, normally 0o666
less the process umask, unless its name reads as a secret: such a file is created owner-only.
"""

from __future__ import annotations

import os
import stat
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from zakcode.tools.base import ToolContext, ToolResult
from zakcode.tools.builtins._file_mode import match_target_mode
from zakcode.tools.builtins.edit import EditFileTool
from zakcode.tools.builtins.images import CreateChartImageTool, SaveImageTool
from zakcode.tools.builtins.office import CreateDocxTool, CreateXlsxTool
from zakcode.tools.builtins.pdf import CreatePdfTool
from zakcode.tools.builtins.write_file import WriteFileTool

posix_modes = pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")

_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)

_Save = Callable[[ToolContext, str], Awaitable[ToolResult]]


async def _edit(ctx: ToolContext, name: str) -> ToolResult:
    args = {"path": name, "old_string": "before", "new_string": "after"}
    return await EditFileTool().execute(args, ctx)


async def _write_file(ctx: ToolContext, name: str) -> ToolResult:
    return await WriteFileTool().execute({"path": name, "content": "after"}, ctx)


async def _save_image(ctx: ToolContext, name: str) -> ToolResult:
    data = f"data:image/png;base64,{_PNG_BASE64}"
    return await SaveImageTool().execute({"path": name, "data": data}, ctx)


async def _create_chart_image(ctx: ToolContext, name: str) -> ToolResult:
    data = [{"label": "a", "value": 1}]
    return await CreateChartImageTool().execute({"path": name, "data": data}, ctx)


async def _create_pdf(ctx: ToolContext, name: str) -> ToolResult:
    return await CreatePdfTool().execute({"path": name, "text": "after"}, ctx)


async def _create_docx(ctx: ToolContext, name: str) -> ToolResult:
    return await CreateDocxTool().execute({"path": name, "title": "after"}, ctx)


async def _create_xlsx(ctx: ToolContext, name: str) -> ToolResult:
    sheets = [{"name": "S", "rows": [["a", 1]]}]
    return await CreateXlsxTool().execute({"path": name, "sheets": sheets}, ctx)


# Every tool that publishes a file by renaming a temp file over it, with a name it accepts. The
# edit tool only changes a file that exists, so the creators leave it out.
_REPLACERS = [
    pytest.param(_edit, "a.txt", id="edit"),
    pytest.param(_write_file, "a.txt", id="write_file"),
    pytest.param(_save_image, "a.png", id="save_image"),
    pytest.param(_create_chart_image, "a.png", id="create_chart_image"),
    pytest.param(_create_pdf, "a.pdf", id="create_pdf"),
    pytest.param(_create_docx, "a.docx", id="create_docx"),
    pytest.param(_create_xlsx, "a.xlsx", id="create_xlsx"),
]
_CREATORS = _REPLACERS[1:]


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@posix_modes
@pytest.mark.parametrize("mode", [0o755, 0o644, 0o640], ids=["0755", "0644", "0640"])
@pytest.mark.parametrize(("save", "name"), _REPLACERS)
async def test_replacing_a_file_keeps_its_mode(
    tmp_path: Path, save: _Save, name: str, mode: int
) -> None:
    target = tmp_path / name
    target.write_bytes(b"before")
    target.chmod(mode)

    result = await save(ToolContext(workspace_root=tmp_path), name)

    assert not result.is_error, result.output
    assert target.read_bytes() != b"before"  # the file really was replaced
    assert _mode(target) == mode


@posix_modes
@pytest.mark.parametrize(
    ("mask", "expected"),
    [(0o022, 0o644), (0o002, 0o664), (0o027, 0o640)],
    ids=["022", "002", "027"],
)
@pytest.mark.parametrize(("save", "name"), _CREATORS)
async def test_a_new_file_gets_the_mode_open_would_give_it(
    tmp_path: Path, save: _Save, name: str, mask: int, expected: int
) -> None:
    previous = os.umask(mask)
    try:
        result = await save(ToolContext(workspace_root=tmp_path), name)
    finally:
        os.umask(previous)

    assert not result.is_error, result.output
    assert _mode(tmp_path / name) == expected == 0o666 & ~mask


# Names a new file is created owner-only for, whatever the umask: an env file, a key or a
# certificate, an SSH key, and a name holding a secret word, in either case.
_SECRET_NAMES = [
    ".env",
    ".env.local",
    ".env.production.local",
    "deploy.key",
    "server.pem",
    "id_rsa",
    "id_ed25519",
    "api_token.txt",
    "client_secret.json",
    "credentials.json",
    "AWS_CREDENTIALS",
    "Server.PEM",
    ".ENV",
]

# Names that only look a little like a secret: a new file of one of them gets what open() gives.
_ORDINARY_NAMES = [
    "notes.txt",
    "README.md",
    "idle.py",
    "monkey.py",
    "keyboard.txt",
    "key.txt",
    "pem.txt",
    ".environment",
    "environment.py",
    "envelope.txt",
    "prod.env",
    "uuid_utils.py",
    "a.env.md",
    "release.keystore",
    "a.pem.md",
]

# Every tool that can create a file, with a secret-reading name it accepts.
_SECRET_CREATORS = [
    pytest.param(_write_file, "token.txt", id="write_file"),
    pytest.param(_save_image, "secret.png", id="save_image"),
    pytest.param(_create_chart_image, "credentials.png", id="create_chart_image"),
    pytest.param(_create_pdf, "api_token.pdf", id="create_pdf"),
    pytest.param(_create_docx, "client_secret.docx", id="create_docx"),
    pytest.param(_create_xlsx, "credentials.xlsx", id="create_xlsx"),
]


@posix_modes
@pytest.mark.parametrize("mask", [0o022, 0o002, 0o000], ids=["022", "002", "000"])
@pytest.mark.parametrize("name", _SECRET_NAMES)
async def test_a_new_file_whose_name_reads_as_a_secret_is_owner_only(
    tmp_path: Path, name: str, mask: int
) -> None:
    previous = os.umask(mask)
    try:
        result = await _write_file(ToolContext(workspace_root=tmp_path), name)
    finally:
        os.umask(previous)

    assert not result.is_error, result.output
    assert _mode(tmp_path / name) == 0o600


@posix_modes
@pytest.mark.parametrize(("save", "name"), _SECRET_CREATORS)
async def test_every_tool_that_creates_a_file_makes_a_secret_named_one_owner_only(
    tmp_path: Path, save: _Save, name: str
) -> None:
    previous = os.umask(0o022)
    try:
        result = await save(ToolContext(workspace_root=tmp_path), name)
    finally:
        os.umask(previous)

    assert not result.is_error, result.output
    assert _mode(tmp_path / name) == 0o600


@posix_modes
@pytest.mark.parametrize("name", _ORDINARY_NAMES)
async def test_a_new_file_with_an_ordinary_name_still_gets_the_mode_open_would_give_it(
    tmp_path: Path, name: str
) -> None:
    previous = os.umask(0o022)
    try:
        result = await _write_file(ToolContext(workspace_root=tmp_path), name)
    finally:
        os.umask(previous)

    assert not result.is_error, result.output
    assert _mode(tmp_path / name) == 0o644


@posix_modes
async def test_only_the_files_own_name_counts_not_its_directory(tmp_path: Path) -> None:
    (tmp_path / "secrets").mkdir()
    previous = os.umask(0o022)
    try:
        result = await _write_file(ToolContext(workspace_root=tmp_path), "secrets/notes.txt")
    finally:
        os.umask(previous)

    assert not result.is_error, result.output
    assert _mode(tmp_path / "secrets" / "notes.txt") == 0o644


@posix_modes
async def test_a_secret_named_new_file_needs_no_probe_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed: list[Path] = []

    def probe(directory: Path) -> int:
        probed.append(directory)
        return 0o644

    monkeypatch.setattr("zakcode.tools.builtins._file_mode._new_file_mode", probe)
    result = await _write_file(ToolContext(workspace_root=tmp_path), ".env")

    assert not result.is_error, result.output
    assert probed == []
    assert _mode(tmp_path / ".env") == 0o600


@posix_modes
@pytest.mark.parametrize(
    ("link", "destination", "expected"),
    [(".env", "settings.txt", 0o644), ("notes.txt", ".env", 0o600)],
    ids=["secret-link", "secret-destination"],
)
async def test_through_a_dangling_link_the_destinations_name_counts(
    tmp_path: Path, link: str, destination: str, expected: int
) -> None:
    """The save tools resolve the link first, so the file they create is the destination."""
    (tmp_path / link).symlink_to(destination)
    previous = os.umask(0o022)
    try:
        result = await _write_file(ToolContext(workspace_root=tmp_path), link)
    finally:
        os.umask(previous)

    assert not result.is_error, result.output
    assert (tmp_path / link).is_symlink()
    assert _mode(tmp_path / destination) == expected


@posix_modes
@pytest.mark.parametrize("mode", [0o644, 0o600, 0o640], ids=["0644", "0600", "0640"])
@pytest.mark.parametrize("name", [".env", "deploy.key", "id_rsa", "api_token.txt"])
@pytest.mark.parametrize("save", [_edit, _write_file], ids=["edit", "write_file"])
async def test_replacing_a_file_whose_name_reads_as_a_secret_keeps_its_mode(
    tmp_path: Path, save: _Save, name: str, mode: int
) -> None:
    """The rule is for creation only: a file that exists keeps the mode it has."""
    target = tmp_path / name
    target.write_bytes(b"before")
    target.chmod(mode)

    result = await save(ToolContext(workspace_root=tmp_path), name)

    assert not result.is_error, result.output
    assert target.read_bytes() != b"before"  # the file really was replaced
    assert _mode(target) == mode


@posix_modes
@pytest.mark.parametrize("mode", [0o4755, 0o2755], ids=["setuid", "setgid"])
async def test_set_id_bits_are_not_carried_onto_the_replacement(tmp_path: Path, mode: int) -> None:
    target = tmp_path / "tool"
    target.write_text("before", encoding="utf-8")
    target.chmod(mode)
    if _mode(target) != mode:
        pytest.skip("this filesystem does not keep set-id bits")

    result = await _edit(ToolContext(workspace_root=tmp_path), "tool")

    assert not result.is_error, result.output
    assert _mode(target) == 0o755


async def test_a_new_file_leaves_no_probe_file_behind(tmp_path: Path) -> None:
    """Guards the probe file's cleanup, not the bug: it passes without the fix."""
    result = await _write_file(ToolContext(workspace_root=tmp_path), "new.txt")

    assert not result.is_error, result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.txt"]


async def test_a_chmod_the_filesystem_refuses_does_not_fail_the_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guards the best-effort step, not the bug: it passes without the fix."""
    target = tmp_path / "a.txt"
    target.write_text("before", encoding="utf-8")

    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "chmod", refuse)
    result = await _edit(ToolContext(workspace_root=tmp_path), "a.txt")

    assert not result.is_error, result.output
    assert target.read_text(encoding="utf-8") == "after"


@pytest.mark.parametrize(("platform", "chmods"), [("win32", 0), ("linux", 1)])
def test_the_mode_is_left_alone_on_windows_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, chmods: int
) -> None:
    """Windows keeps only a read-only attribute, so the step does nothing there."""
    target = tmp_path / "a.txt"
    target.write_text("before", encoding="utf-8")
    temp = tmp_path / "temp"
    temp.write_text("after", encoding="utf-8")
    calls: list[object] = []
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(os, "chmod", lambda *args, **kwargs: calls.append(args))

    match_target_mode(str(temp), target)

    assert len(calls) == chmods
