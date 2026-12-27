"""The shell's not-found answers name what the model meant (ADR-0378).

Measured 2026-11-10 on ten worker sessions over a week: about 150 commands named a script or
command that does not exist. The cases pinned here are the four shapes that got a wrong lead
or none: a name spelled almost like the real one, a real script by its bare name that the
bounded walk never reached, a skill's name typed into the shell, and a file typed under a
directory that is kept elsewhere.
"""

from __future__ import annotations

from pathlib import Path

from zakcode.tools.base import SkillLoad, ToolContext
from zakcode.tools.builtins.bash import (
    _FIND_MAX_DIRS,
    BashTool,
    _near_siblings,
    _posix_exit_fix,
)


def _scripts(root: Path, *names: str) -> Path:
    scripts = root / "tools" / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    for name in names:
        (scripts / name).write_text("#!/usr/bin/env bash\necho ran\n", encoding="utf-8")
    return scripts


async def test_a_name_spelled_almost_the_same_leads_the_hint(tmp_path) -> None:
    """`bash tools/scripts/retrieval.sh` for `retrieve.sh`: the first-word family used to be the
    whole answer (other scripts, "use one of those"), and the real one was never named."""
    _scripts(tmp_path, "retrieve.sh", "retrieval-gate.sh", "retrieval-pulse.sh", "retrieval_x.py")
    ctx = ToolContext(workspace_root=tmp_path)
    res = await BashTool().execute({"command": "bash tools/scripts/retrieval.sh --category x"}, ctx)
    assert res.is_error
    assert res.fix is not None
    assert "spelled almost the same" in res.fix
    assert res.fix.index("tools/scripts/retrieve.sh") < res.fix.index("retrieval-gate.sh")
    # the family that shares the first word (0.83 and 0.80 alike) stays an aside, not the lead
    lead = res.fix.split("spelled almost the same does:", 1)[1].split("—", 1)[0]
    assert "retrieve.sh" in lead and "retrieval-gate.sh" not in lead


async def test_the_spelling_lead_also_answers_a_command_that_ran(tmp_path) -> None:
    """Not only the preflight: a `cat` of the misspelled path fails at run time and the post-run
    hint carries the same lead."""
    _scripts(tmp_path, "retrieve.sh", "retrieval-gate.sh")
    ctx = ToolContext(workspace_root=tmp_path)
    res = await BashTool().execute({"command": "cat tools/scripts/retrieval.sh"}, ctx)
    assert res.is_error
    assert res.fix is not None and "tools/scripts/retrieve.sh" in res.fix


def test_a_different_word_is_not_a_misspelling(tmp_path) -> None:
    """`api-start.sh` is spelled within 0.88 of `api-status.sh` and does something else; the
    extension alone may differ (the script in another language is the script)."""
    scripts = _scripts(tmp_path, "api-start.sh", "net-ssh.sh", "repo-freshness.py", "state-save.sh")
    assert _near_siblings(scripts, "api-status.sh") == []
    assert _near_siblings(scripts, "state-read.sh") == []
    assert _near_siblings(scripts, "net-sh.sh") == ["net-ssh.sh"]
    assert _near_siblings(scripts, "repo-freshness.sh") == ["repo-freshness.py"]


def test_a_bare_script_name_is_found_past_a_wide_hidden_tree(tmp_path) -> None:
    """A host-framework checkout holds wide trees under dot-dirs that sort before the scripts
    directory: the depth-first walk spent its whole visit budget there and never listed it, so
    a real script run by its bare name (exit 127) got no hint 5 times out of 5."""
    _scripts(tmp_path, "query-goals.sh")
    hidden = tmp_path / ".hidden" / "skills"
    side = int(_FIND_MAX_DIRS**0.5) + 2  # side * side directories two levels below .hidden/skills
    for i in range(side):
        for j in range(side):
            (hidden / f"s{i:03d}" / f"p{j:03d}").mkdir(parents=True)
    fix = _posix_exit_fix(
        "query-goals.sh --id g-1",
        "bash: line 1: query-goals.sh: command not found",
        127,
        tmp_path,
    )
    assert fix is not None and "tools/scripts/query-goals.sh" in fix


class _Skills:
    def names(self) -> list[str]:
        return ["verify-unit", "work-loop"]

    def body(self, name: str) -> str | None:
        return None

    async def load(self, name: str, *, query: str = "", args: str = "") -> SkillLoad:
        raise NotImplementedError  # pragma: no cover — not exercised by this path


async def test_a_skill_name_typed_into_the_shell_is_named_as_a_skill(tmp_path) -> None:
    """A skill's name as a command: one of them 10 times on six sessions in a week, each a bare
    "command not found". The tool registry already answers a skill called as a tool."""
    ctx = ToolContext(workspace_root=tmp_path, skill_resolver=_Skills())
    res = await BashTool().execute({"command": "verify-unit g-1"}, ctx)
    assert res.is_error
    assert res.data is not None and res.data["exit_code"] == 127
    assert res.fix is not None and 'Skill(skill="verify-unit")' in res.fix
    plain = await BashTool().execute({"command": "definitely-not-a-command-zz"}, ctx)
    assert plain.is_error
    assert "Skill(" not in (plain.fix or "")


async def test_a_file_typed_under_a_directory_kept_elsewhere_is_named_by_its_path(
    tmp_path, monkeypatch
) -> None:
    """`bash shared/scripts/net-ssh.sh` where the workspace holds no `shared` and the scripts live
    in an extra workspace root of another name. Measured on such a layout: one session ran a script
    that way 80 times, 5 of them with a lead. The wider search has no part in it: that one stops by
    the clock, and in a big workspace it does so before it comes to another root."""
    monkeypatch.setattr("zakcode.tools.builtins.bash.suggest", lambda *a, **k: ([], []))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    store = tmp_path / "elsewhere" / "store"
    (store / "scripts").mkdir(parents=True)
    (store / "scripts" / "net-ssh.sh").write_text("echo ran\n", encoding="utf-8")
    (store / "notes.txt").write_text("hello\n", encoding="utf-8")
    ctx = ToolContext(workspace_root=workspace, extra_workspace_roots=[store])
    res = await BashTool().execute({"command": "bash shared/scripts/net-ssh.sh 'echo ok'"}, ctx)
    assert res.is_error
    assert res.data is not None and res.data.get("script_path_missing") is True
    script = (store / "scripts" / "net-ssh.sh").as_posix()
    assert res.fix is not None and f"a file named 'net-ssh.sh' does: {script}" in res.fix
    # not only a script run: `cat` runs, fails with "No such file", and is answered the same way
    res = await BashTool().execute({"command": "cat shared/notes.txt"}, ctx)
    assert res.is_error
    notes = (store / "notes.txt").as_posix()
    assert res.fix is not None and f"a file named 'notes.txt' does: {notes}" in res.fix


async def test_a_name_kept_deeper_than_the_first_search_goes_is_said_to_exist(tmp_path) -> None:
    """The search for the exact name ends four levels down, and the wider one after it goes on. Its
    answer said "nothing in the workspace is named X" and gave the path to X in the same line."""
    deep = tmp_path / "a" / "b" / "c" / "d" / "e"
    (deep / "deep-dir").mkdir(parents=True)
    (deep / "deep-note.md").write_text("hello\n", encoding="utf-8")
    ctx = ToolContext(workspace_root=tmp_path)
    res = await BashTool().execute({"command": "cat shared/deep-note.md"}, ctx)
    assert res.is_error
    assert res.fix is not None and "a file named 'deep-note.md' does: a/b/c/d/e/" in res.fix
    res = await BashTool().execute({"command": "ls shared/deep-dir"}, ctx)
    assert res.is_error
    assert res.fix is not None and "a directory named 'deep-dir' does: a/b/c/d/e/" in res.fix


async def test_the_rest_of_a_path_is_looked_up_under_a_directory_of_that_name(tmp_path) -> None:
    """`cat shared/a/b/c/d/e/note.md` where `shared` is kept at `store/shared`. The search by the
    last name ends four levels down, and here it meets another `note.md` before it ends: the file
    asked for is named alone, at any depth, and so is a directory."""
    deep = tmp_path / "store" / "shared" / "a" / "b" / "c" / "d" / "e"
    (deep / "pages").mkdir(parents=True)
    (deep / "note.md").write_text("the one\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "note.md").write_text("another one\n", encoding="utf-8")
    ctx = ToolContext(workspace_root=tmp_path)
    res = await BashTool().execute({"command": "cat shared/a/b/c/d/e/note.md"}, ctx)
    assert res.is_error and res.fix is not None
    assert "use 'store/shared/a/b/c/d/e/note.md' exactly as written" in res.fix
    assert "docs/note.md" not in res.fix
    res = await BashTool().execute({"command": "ls shared/a/b/c/d/e/pages"}, ctx)
    assert res.is_error and res.fix is not None
    assert "a directory named 'pages' does: store/shared/a/b/c/d/e/pages —" in res.fix
    # every directory of that name is asked, and not only as many as a hint lists
    last = tmp_path / "z" / "b" / "c" / "d" / "kept"
    for directory in (last, *(tmp_path / f"app{i}" / "kept" for i in range(4))):
        directory.mkdir(parents=True)
    (last / "note.md").write_text("the last one\n", encoding="utf-8")
    res = await BashTool().execute({"command": "cat kept/note.md"}, ctx)
    assert res.is_error and res.fix is not None
    assert "use 'z/b/c/d/kept/note.md' exactly as written" in res.fix


async def test_a_wrong_name_is_answered_from_the_directory_kept_elsewhere(tmp_path) -> None:
    """The directory is typed without what it is kept under, and the name in it is wrong too. The
    answer was a similar name from anywhere in the workspace, after a search of the whole of it."""
    scripts = tmp_path / "store" / "shared" / "scripts"
    scripts.mkdir(parents=True)
    for name in ("net-ssh.sh", "status-report.sh"):
        (scripts / name).write_text("echo ran\n", encoding="utf-8")
    (tmp_path / "net-sh").mkdir()  # closer to `net-sh.sh` than the script, and not what was meant
    ctx = ToolContext(workspace_root=tmp_path)
    for command, lead in (
        ("bash shared/scripts/net-sh.sh", "the same does: store/shared/scripts/net-ssh.sh —"),
        ("bash shared/scripts/report-status.sh", "do: store/shared/scripts/status-report.sh —"),
        ("cat shared/scripts/status.md", "'store/shared/scripts/status.md' does not exist; that"),
    ):
        res = await BashTool().execute({"command": command}, ctx)
        assert res.is_error and res.fix is not None, command
        assert lead in res.fix, command
        # where the missing directory is stays beside it, for a command that makes the file
        assert "a directory named 'shared' does exist: store/shared —" in res.fix, command
    (tmp_path / "net-sh" / "net-sh.sh").write_text("echo ran\n", encoding="utf-8")
    res = await BashTool().execute({"command": "bash shared/scripts/net-sh.sh"}, ctx)
    # a file of the very name asked for still leads, wherever it is
    assert res.fix is not None and "a file named 'net-sh.sh' does: net-sh/net-sh.sh —" in res.fix


async def test_a_directory_that_has_another_name_is_found_by_the_parts_after_it(tmp_path) -> None:
    """`shared` is no directory but a name that the workspace's own hook reads in the file tools'
    paths, and it stands for `store`. The shell knows no such name, and a directory that is really
    called `shared` holds none of the rest: the hint named that one beside every answer."""
    (tmp_path / "src" / "shared").mkdir(parents=True)
    deep = tmp_path / "store" / "notes" / "a" / "b" / "c" / "d"
    for directory in (deep, tmp_path / "scripts", tmp_path / "store" / "scripts"):
        directory.mkdir(parents=True)
    (deep / "leaf.md").write_text("the one\n", encoding="utf-8")
    for script in ("scripts/record-all.sh", "store/scripts/record-lessons.sh"):
        (tmp_path / script).write_text("echo ran\n", encoding="utf-8")
    ctx = ToolContext(workspace_root=tmp_path)
    for command, lead in (
        ("cat shared/notes/a/b/c/d/leaf.md", "a file named 'leaf.md' does: store/notes/a/b/c/d/"),
        ("cat shared/leaf.md", "a file named 'leaf.md' does: store/notes/a/b/c/d/leaf.md —"),
        ("bash shared/scripts/record-lesons.sh", "same does: store/scripts/record-lessons.sh —"),
        # no name there is like this one, and in two such directories its first word is no lead
        ("bash shared/scripts/record-zebra.sh", "'scripts' does exist: scripts, store/scripts —"),
        ("touch shared/notes/a/b/new/x.md", "store/notes — rebuild the path from there instead"),
        ("touch shared/notes/x.md", "store/notes — rebuild the path from there if it is the one"),
    ):
        res = await BashTool().execute({"command": command}, ctx)
        assert res.is_error and res.fix is not None, command
        assert lead in res.fix, command
        assert "src/shared" not in res.fix, command


async def test_a_workspace_root_answers_to_its_own_name(tmp_path) -> None:
    """`ls store/` for an added directory `~/elsewhere/store`, and `app/notes.md` typed inside
    `app`: the search looks below the roots, and never at the name of a root itself."""
    workspace, store = tmp_path / "app", tmp_path / "elsewhere" / "store"
    workspace.mkdir()
    (store / "pages").mkdir(parents=True)
    (workspace / "src" / "app" / "docs").mkdir(parents=True)
    (workspace / "notes.md").write_text("hello\n", encoding="utf-8")
    ctx = ToolContext(workspace_root=workspace, extra_workspace_roots=[store])
    for command, lead in (
        ("ls store/", f"a directory named 'store' does: {store.as_posix()} —"),
        ("ls store/pages", f"a directory named 'pages' does: {store.as_posix()}/pages —"),
        ("touch store/new/x.md", f"named 'store' does exist: {store.as_posix()} — rebuild"),
        ("ls app", "a directory named 'app' does: ., src/app —"),
        ("ls app/docs", "a directory named 'docs' does: src/app/docs —"),
        ("cat app/notes.md", "a file named 'notes.md' does: notes.md —"),
        ("touch app/new/x.md", "a directory named 'app' does exist: ., src/app — rebuild"),
    ):
        res = await BashTool().execute({"command": command}, ctx)
        assert res.is_error and res.fix is not None, command
        assert lead in res.fix, command


async def test_a_hit_in_another_root_is_named_by_its_whole_path(tmp_path) -> None:
    """A directory found in an extra workspace root, and a name found beside the one typed there,
    were given from that root (`shared/pages`), which leads nowhere from the workspace."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    shared = tmp_path / "elsewhere" / "shared"
    (shared / "pages" / "old").mkdir(parents=True)
    (shared / "net-ssh.sh").write_text("echo ran\n", encoding="utf-8")
    ctx = ToolContext(workspace_root=workspace, extra_workspace_roots=[shared.parent])
    for command, where in (
        ("ls pages", shared / "pages"),
        ("ls pages/old", shared / "pages" / "old"),
        ("cat pages/absent/x.txt", shared / "pages"),
        ("cat shared/net-sh.sh", shared / "net-ssh.sh"),
    ):
        res = await BashTool().execute({"command": command}, ctx)
        assert res.is_error and res.fix is not None, command
        assert f": {where.as_posix()} —" in res.fix, command
