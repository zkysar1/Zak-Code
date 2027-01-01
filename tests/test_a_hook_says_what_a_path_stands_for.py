"""A workspace's own hook says what a path stands for, and the file tools follow it (ADR-0474).

A workspace can give one of its directories a short name that is no path on the disk, and its
PreToolUse hook turns that name into the directory it stands for. Zak Code knows no such name.
These tests pin what the hook needs from here, through a whole Agent: the rewrite reaches each of
the four tools that look (``Read``, ``Grep``, ``Glob``, ``LS``), also when it leads into a directory
the settings add (ADR-0375); the rewritten path is judged like any other, by the roots, by the
protected-path floor and by the next hook; and a ``Write`` the hook refuses writes nothing and puts
the hook's words before the model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from zakcode import Agent
from zakcode.config import Settings
from zakcode.evals.harness import ScriptedProvider, call_tool, reply
from zakcode.hooks import HookEvent, HookManager, HookSpec

#: Reads ``shelf`` and what is under it as the directory the workspace keeps it in, whichever key
#: the tool names its path by; refuses the tools it is told to refuse there and says where the shelf
#: is; leaves the rest.
_HOOK = """\
import json, os, sys

home, shelf, refuses = {home!r}, {shelf!r}, {refuses!r}
call = json.load(sys.stdin)
given = call["tool_input"]
key = "file_path" if "file_path" in given else "path"
asked = os.path.normpath(os.path.join(home, given.get(key) or "."))
named = os.path.join(home, "shelf")
if asked != named and not asked.startswith(named + os.sep):
    sys.exit(0)
answer = {{"hookEventName": "PreToolUse", "permissionDecision": "allow"}}
if call["tool_name"] in refuses:
    answer["permissionDecision"] = "deny"
    answer["permissionDecisionReason"] = "the shelf is kept at " + shelf
else:
    answer["updatedInput"] = dict(given, **{{key: shelf + asked[len(named):]}})
print(json.dumps({{"hookSpecificOutput": answer}}))
"""

#: A second hook, which refuses every path that is not in the directory the shelf is kept in.
_SECOND_HOOK = """\
import json, sys

given = json.load(sys.stdin)["tool_input"]["file_path"]
if not given.startswith({shelf!r}):
    print("the second hook was given " + given, file=sys.stderr)
    sys.exit(2)
"""

_LOOKS = [
    ("Read", {"path": "shelf/a.md"}, "one"),
    ("Grep", {"pattern": "one", "path": "shelf"}, "a.md:1:one"),
    ("Glob", {"pattern": "*.md", "path": "shelf"}, "a.md"),
    ("LS", {"path": "shelf"}, "a.md"),
]


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    path.mkdir()
    return path


def _shelf(directory: Path) -> Path:
    directory.mkdir(parents=True)
    (directory / "a.md").write_bytes(b"one\n")
    return directory


def _add(ws: Path, directory: Path) -> None:
    """Name ``directory`` in the workspace's settings as one the file tools may reach."""
    (ws / ".claude").mkdir()
    (ws / ".claude" / "settings.json").write_text(
        json.dumps({"permissions": {"additionalDirectories": [str(directory)]}}), encoding="utf-8"
    )


async def _call(
    ws: Path,
    tool: str,
    arguments: dict,
    *,
    shelf: Path | None,
    refuses: tuple[str, ...] = ("Write",),
    second: bool = False,
) -> tuple[bool, str]:
    """``(is_error, output)`` of one tool call in a turn, under the hook when ``shelf`` is given."""
    hooks = None
    if shelf is not None:
        texts = [_HOOK.format(home=str(ws), shelf=str(shelf), refuses=refuses)]
        if second:
            texts.append(_SECOND_HOOK.format(shelf=str(shelf)))
        specs = []
        for number, text in enumerate(texts):
            script = ws.parent / f"hook{number}.py"
            script.write_text(text, encoding="utf-8")
            specs.append(
                HookSpec(
                    event=HookEvent.PRE_TOOL_USE,
                    matcher="Read|Grep|Glob|LS|Write",
                    command=[sys.executable, str(script)],
                )
            )
        hooks = HookManager(specs)
    agent = Agent(
        settings=Settings(
            default_model="scripted/hook-paths",
            context_window=8192,
            workspace_root=ws,
            permission_mode="allow",
        ),
        provider=ScriptedProvider([call_tool(tool, arguments), reply("done")]),
        hook_manager=hooks,
        max_iterations=4,
    )
    result = await agent.arun_turn("go")
    await agent.aclose()
    (block,) = result.tool_results
    return bool(block.is_error), str(block.output)


@pytest.mark.parametrize(("tool", "arguments", "found"), _LOOKS, ids=[t for t, _, _ in _LOOKS])
async def test_a_rewritten_path_opens_inside_the_workspace_and_in_an_added_directory(
    ws: Path, tmp_path: Path, tool: str, arguments: dict, found: str
) -> None:
    inside = _shelf(ws / ".data" / "shelf")
    is_error, output = await _call(ws, tool, arguments, shelf=inside)
    assert not is_error and found in output, output
    added = _shelf(tmp_path / "elsewhere" / "books")
    _add(ws, added)
    is_error, output = await _call(ws, tool, arguments, shelf=added)
    assert not is_error and found in output, output


@pytest.mark.parametrize(("tool", "arguments", "found"), _LOOKS, ids=[t for t, _, _ in _LOOKS])
async def test_without_the_hook_the_name_is_an_ordinary_path(
    ws: Path, tool: str, arguments: dict, found: str
) -> None:
    """The control for the test above, and the contract: no name means anything here by itself."""
    _shelf(ws / ".data" / "shelf")
    is_error, output = await _call(ws, tool, arguments, shelf=None)
    assert is_error, output
    _shelf(ws / "shelf")  # a directory of that name in the workspace is the one that opens
    is_error, output = await _call(ws, tool, arguments, shelf=None)
    assert not is_error and found in output, output


async def test_a_rewrite_out_of_every_root_is_refused(ws: Path, tmp_path: Path) -> None:
    unnamed = _shelf(tmp_path / "elsewhere" / "books")  # and no settings file adds it
    is_error, output = await _call(ws, "Read", {"path": "shelf/a.md"}, shelf=unnamed)
    assert is_error and "outside the workspace root" in output


async def test_a_rewrite_onto_a_protected_path_is_refused(ws: Path) -> None:
    kept = _shelf(ws / ".env")  # what is asked for is no protected path; where it leads is one
    is_error, output = await _call(ws, "Read", {"path": "shelf/a.md"}, shelf=kept)
    assert is_error and "a hook rewrote 'Read' into a read of a protected path" in output


async def test_a_write_the_hook_moves_lands_there_and_never_on_a_protected_path(ws: Path) -> None:
    """``.git/config`` may be read and not written: the moved call has to be judged as a write."""
    arguments = {"path": "shelf/config", "content": "two\n"}
    kept = _shelf(ws / ".data" / "shelf")
    is_error, output = await _call(ws, "Write", arguments, shelf=kept, refuses=())
    assert not is_error, output
    assert (kept / "config").read_bytes() == b"two\n" and not (ws / "shelf").exists()
    guarded = _shelf(ws / ".git")
    is_error, output = await _call(ws, "Write", arguments, shelf=guarded, refuses=())
    assert is_error and "a hook rewrote 'Write' into a write to a protected path" in output
    assert not (guarded / "config").exists()


async def test_a_second_hook_is_given_the_path_the_first_one_named(ws: Path) -> None:
    kept = _shelf(ws / ".data" / "shelf")
    is_error, output = await _call(ws, "Read", {"path": "shelf/a.md"}, shelf=kept, second=True)
    assert not is_error and "one" in output, output
    # the control: the second hook runs, and refuses what the first one left as it was
    is_error, output = await _call(ws, "Read", {"path": "b.md"}, shelf=kept, second=True)
    assert is_error and "the second hook was given" in output


async def test_a_write_the_hook_refuses_writes_nothing_and_says_where(ws: Path) -> None:
    kept = _shelf(ws / ".data" / "shelf")
    arguments = {"path": "shelf/b.md", "content": "two\n"}
    is_error, output = await _call(ws, "Write", arguments, shelf=kept)
    assert is_error and f"the shelf is kept at {kept}" in output
    assert not (ws / "shelf").exists() and not (kept / "b.md").exists()
