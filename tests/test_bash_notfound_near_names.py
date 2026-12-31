"""The shell's not-found answers name what the model meant (ADR-0378).

Measured 2026-11-10 on ten worker sessions over a week: about 150 commands named a script or
command that does not exist. The cases pinned here are the four shapes that got a wrong lead
or none: a name spelled almost like the real one, a real script by its bare name that the
bounded walk never reached, a skill's name typed into the shell, and a file typed under a
directory that is kept elsewhere.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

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
    # and a directory is looked up like a file
    res = await BashTool().execute({"command": "ls shared/scripts"}, ctx)
    assert res.is_error
    scripts = (store / "scripts").as_posix()
    assert res.fix is not None and f"closest names: {scripts} — pick one" in res.fix


async def test_a_name_kept_deeper_than_the_first_search_goes_is_said_to_exist(tmp_path) -> None:
    """The search for the exact name ends four levels down, and the wider one after it goes on. Its
    answer said "nothing in the workspace is named X" and gave the path to X in the same line."""
    deep = tmp_path / "a" / "b" / "c" / "d" / "e"
    (deep / "deep-dir").mkdir(parents=True)
    (deep / "deep-note.md").write_text("hello\n", encoding="utf-8")
    ctx = ToolContext(workspace_root=tmp_path)
    for command, name in (
        ("cat shared/deep-note.md", "deep-note.md"),
        ("ls shared/deep-dir", "deep-dir"),
    ):
        res = await BashTool().execute({"command": command}, ctx)
        assert res.is_error and res.fix is not None, command
        lead = f"'shared/{name}' does not exist; closest names: a/b/c/d/e/{name} — pick one"
        assert res.fix.startswith(lead), command
    # five others are listed before it, and it is still not said that nothing has the name
    (tmp_path / "x").mkdir()
    for i in range(1, 6):
        (tmp_path / "x" / f"deep-dir-{i}").mkdir()
    res = await BashTool().execute({"command": "ls shared/deep-dir"}, ctx)
    assert res.is_error and res.fix is not None
    assert res.fix.startswith("'shared/deep-dir' does not exist; closest names: x/deep-dir-1, ")
    assert "a/b/c/d/e/deep-dir" not in res.fix


async def test_the_rest_of_a_path_is_looked_up_under_a_directory_of_that_name(tmp_path) -> None:
    """`cat shared/a/b/c/d/e/note.md` where `shared` is kept at `store/shared`. The search by the
    last name ends four levels down, and here it meets only another `note.md`: the file asked for
    comes before that one, at any depth, and a directory is found the same way."""
    deep = tmp_path / "store" / "shared" / "a" / "b" / "c" / "d" / "e"
    (deep / "pages").mkdir(parents=True)
    (deep / "note.md").write_text("the one\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "note.md").write_text("another one\n", encoding="utf-8")
    ctx = ToolContext(workspace_root=tmp_path)
    res = await BashTool().execute({"command": "cat shared/a/b/c/d/e/note.md"}, ctx)
    assert res.is_error and res.fix is not None
    assert "does: store/shared/a/b/c/d/e/note.md, docs/note.md —" in res.fix
    assert "use 'store/shared/a/b/c/d/e/note.md' exactly as written" in res.fix
    assert "first missing part" not in res.fix  # that place is the answer, and needs no other
    res = await BashTool().execute({"command": "ls shared/a/b/c/d/e/pages"}, ctx)
    assert res.is_error and res.fix is not None
    assert "a directory named 'pages' does: store/shared/a/b/c/d/e/pages —" in res.fix
    assert "first missing part" not in res.fix
    # every directory of that name is asked, and not only as many as a hint lists
    last = tmp_path / "z" / "b" / "c" / "d" / "kept"
    for directory in (last, *(tmp_path / f"app{i}" / "kept" for i in range(4))):
        directory.mkdir(parents=True)
    (last / "note.md").write_text("the last one\n", encoding="utf-8")
    res = await BashTool().execute({"command": "cat kept/note.md"}, ctx)
    assert res.is_error and res.fix is not None
    assert "use 'z/b/c/d/kept/note.md' exactly as written" in res.fix
    # and of those directories, the one that has more of the path is given
    (last / "old").mkdir()
    res = await BashTool().execute({"command": "touch kept/old/new/x.md"}, ctx)
    assert res.is_error and res.fix is not None
    assert "a directory named 'kept' does exist: z/b/c/d/kept —" in res.fix


async def test_what_is_at_the_end_of_the_path_leads_the_others_of_that_name(tmp_path) -> None:
    """The last directory and the name are right, and what stands before them is not. That one is
    the likelier one, and no more than that: the others of its name are still listed."""
    for directory in ("etc/config", "vendor/pkg/config", "out/a/report"):
        (tmp_path / directory).mkdir(parents=True)
    for name in (
        "conftest.py",
        "third_party/pkg/tests/conftest.py",
        "settings/app.yaml",
        "vendor/pkg/config/app.yaml",
        "data/report",
        "leaf.md",
        "store/notes/leaf.md",
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x\n", encoding="utf-8")
    ctx = ToolContext(workspace_root=tmp_path)
    for command, lead in (
        ("cat app/tests/conftest.py", "does: third_party/pkg/tests/conftest.py, conftest.py —"),
        ("cat old/config/app.yaml", "does: vendor/pkg/config/app.yaml, settings/app.yaml —"),
        ("ls old/pkg/config", "; closest names: vendor/pkg/config, etc/config —"),
        # a name that stands in the path twice is looked up at both places
        ("cat old/notes/new/notes/leaf.md", "does: store/notes/leaf.md, leaf.md —"),
        # a file of that name still leads, whatever directory has the name too
        ("cat wrong/a/report", "a file named 'report' does: data/report —"),
        ("touch report/new.md", "a directory named 'report' does exist: out/a/report —"),
    ):
        res = await BashTool().execute({"command": command}, ctx)
        assert res.is_error and res.fix is not None, command
        assert lead in res.fix, command


async def test_a_directory_of_the_same_name_is_offered_and_no_more(tmp_path) -> None:
    """`rm -r tmp/old/build` in a workspace with a `web/build`: the name is all that the two have in
    common, and a model that is told to use that path removes the wrong one. It is one of the
    closest names, and hides none of the others. A directory is given as the one meant only where
    the first missing part is found, with all of the rest below it."""
    workspace = tmp_path / "ws"
    for directory in ("web/build", "lib/a/draft", "deep/b/c/d/e/dist", "store/shared/a/pages"):
        (workspace / directory).mkdir(parents=True)
    for name in ("report", "run-job", "log", "pages"):
        (workspace / "out" / name).mkdir(parents=True)
    for name in (
        "store/shared/report.sh",
        "store/shared/run-jobs",
        "deep/b/c/d/e/log",
        "docs/pages",
        "docs/a/pages",
    ):
        (workspace / name).parent.mkdir(parents=True, exist_ok=True)
        (workspace / name).write_text("x\n", encoding="utf-8")
    ctx = ToolContext(workspace_root=workspace)
    for command, closest in (
        ("rm -r tmp/old/build", "web/build"),
        ("rm -r tmp/old/dist", "deep/b/c/d/e/dist"),
        # all of the rest is there, and another directory stands where the first missing part is
        ("rm -r tmp/a/draft", "lib/a/draft"),
        # what is like the name where the path leads comes before a directory that has the name
        ("cat shared/run-job", "store/shared/run-jobs, out/run-job"),
        ("cat shared/report", "out/report, store/shared/report.sh"),
        ("cat shared/log", "out/log, deep/b/c/d/e/log"),
        # a path that starts outside the workspace leads to nothing in it
        ("rm -r ../web/build", "web/build"),
        (f'rm -r "{tmp_path.as_posix()}/web/build"', "web/build"),
        ("cat ../deep/b/c/d/e/log", "out/log, deep/b/c/d/e/log"),
        ("cat ../shared/run-job", "out/run-job, store/shared/run-jobs"),
    ):
        res = await BashTool().execute({"command": command}, ctx)
        assert res.is_error and res.fix is not None, command
        assert f"' does not exist; closest names: {closest} — pick one of those" in res.fix, command
        assert "use that path" not in res.fix, command
    res = await BashTool().execute({"command": "rm -r shared/a/pages"}, ctx)
    assert res.is_error and res.fix is not None
    files = "(a file has that name too: docs/a/pages, docs/pages)"
    assert f"does: store/shared/a/pages, out/pages {files} — use that path instead" in res.fix


async def test_a_directory_that_cannot_be_looked_into_breaks_no_answer(
    tmp_path, monkeypatch
) -> None:
    """With the right to list a directory and not to enter it, its entries have names, and every
    question about one of them is refused. The hint is given on an error, and never raises one."""
    locked = tmp_path / "locked" / "build"
    locked.mkdir(parents=True)
    stat = os.stat

    def refused(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if str(path) == str(locked):
            raise PermissionError(13, "Permission denied", str(path))
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", refused)
    ctx = ToolContext(workspace_root=tmp_path)
    res = await BashTool().execute({"command": "rm -r tmp/old/build"}, ctx)
    assert res.is_error
    assert res.fix is not None and "; closest names: locked/build —" in res.fix


async def test_a_wrong_name_is_answered_from_the_directory_kept_elsewhere(tmp_path) -> None:
    """The directory is typed without what it is kept under, and the name in it is wrong too. What
    is like the name there comes before what is like it anywhere, under the path as typed."""
    scripts = tmp_path / "store" / "shared" / "scripts"
    scripts.mkdir(parents=True)
    for name in ("net-ssh.sh", "status-report.sh"):
        (scripts / name).write_text("echo ran\n", encoding="utf-8")
    for name in ("net-sh", "report-status"):
        (tmp_path / name).mkdir()  # closer to what is typed than the script, and not what was meant
    ctx = ToolContext(workspace_root=tmp_path)
    for name, closest in (
        ("net-sh.sh", "store/shared/scripts/net-ssh.sh, net-sh —"),
        ("report-status.sh", "store/shared/scripts/status-report.sh, report-status —"),
    ):
        res = await BashTool().execute({"command": f"cat shared/scripts/{name}"}, ctx)
        assert res.is_error and res.fix is not None, name
        assert res.fix.startswith(f"'shared/scripts/{name}' does not exist and nothing"), name
        assert f"; closest names: {closest}" in res.fix, name
        assert "a directory named 'shared' does exist: store/shared —" in res.fix, name
    (tmp_path / "net-sh" / "net-sh.sh").write_text("echo ran\n", encoding="utf-8")
    res = await BashTool().execute({"command": "bash shared/scripts/net-sh.sh"}, ctx)
    # a file of the very name asked for still leads, wherever it is
    assert res.fix is not None and "a file named 'net-sh.sh' does: net-sh/net-sh.sh —" in res.fix


async def test_one_directory_name_in_common_is_no_proof(tmp_path) -> None:
    """`bash deploy/scripts/push-release.sh` in a workspace with another `scripts` somewhere, and a
    script of the same words in it. A model that is told "use that exactly as written" runs another
    script. So a similar name is offered as the closest one, and the reader looks for itself."""
    workspace = tmp_path / "ws"
    for name in (
        "test/fixtures/scripts/db-reset.sh",
        "vendor/lib/scripts/release-push.sh",
        "examples/demo/config/setting.yaml",
    ):
        (workspace / name).parent.mkdir(parents=True, exist_ok=True)
        (workspace / name).write_text("echo ran\n", encoding="utf-8")
    ctx = ToolContext(workspace_root=workspace)
    outside = (tmp_path / "elsewhere" / "app" / "scripts").as_posix()
    for command, closest in (
        (f'bash "{outside}/reset-db.sh"', "test/fixtures/scripts/db-reset.sh"),
        ("bash deploy/scripts/push-release.sh", "vendor/lib/scripts/release-push.sh"),
        ("bash deploy/scripts/db-rest.sh", "test/fixtures/scripts/db-reset.sh"),
        ("cat config/settings.yaml", "examples/demo/config/setting.yaml"),
    ):
        res = await BashTool().execute({"command": command}, ctx)
        assert res.is_error and res.fix is not None, command
        assert f"; closest names: {closest} — pick one of those or `ls` the" in res.fix, command
        assert "exactly as written" not in res.fix, command
        # `scripts` alone does not say where the path leads, and the first missing part does
        note = "'config' is the first missing part" in res.fix
        assert note == command.startswith("cat config/"), command
    # and what a path outside the workspace has in common with it is chance
    res = await BashTool().execute({"command": f'cat "{outside}/db-rest.sh"'}, ctx)
    assert res.is_error and res.fix is None


async def test_where_the_missing_directory_is_stays_beside_every_other_lead(tmp_path) -> None:
    """A file of that name, or one like it, can be another file altogether. `touch` makes a new one,
    and where its directory is kept is then the only lead there is."""
    for directory in (".data/shared", "src", "x/groups", "docs"):
        (tmp_path / directory).mkdir(parents=True)
    (tmp_path / "src" / "newrunner.py").write_text("x\n", encoding="utf-8")
    (tmp_path / "docs" / "README.md").write_text("x\n", encoding="utf-8")
    ctx = ToolContext(workspace_root=tmp_path)
    for command, lead, where in (
        ("touch shared/newrun.txt", "closest names: src/newrunner.py —", ".data/shared"),
        ("cat groups/foo/README.md", "a file named 'README.md' does: docs/README.md —", "x/groups"),
        ("ls groups/docs", "closest names: docs —", "x/groups"),
    ):
        res = await BashTool().execute({"command": command}, ctx)
        assert res.is_error and res.fix is not None, command
        assert lead in res.fix, command
        assert f"does exist: {where} — rebuild the path from there" in res.fix, command


async def test_a_long_path_is_searched_for_no_longer_than_a_short_one(
    tmp_path, monkeypatch
) -> None:
    """One walk of a root answers for every part of the path. A walk for each took seconds for a
    long one, while nothing else in the process ran."""
    (tmp_path / "docs" / "old").mkdir(parents=True)
    ctx = ToolContext(workspace_root=tmp_path)
    listed: list[str] = []
    scandir = os.scandir

    def counting(path: Any = ".") -> Any:
        listed.append(str(path))
        return scandir(path)

    monkeypatch.setattr(os, "scandir", counting)
    counts = []
    for length in (3, 60):
        listed.clear()
        path = "/".join(f"part{i}" for i in range(length))
        res = await BashTool().execute({"command": f"cat {path}"}, ctx)
        assert res.is_error
        counts.append(len(listed))
    assert counts[0] == counts[1] > 0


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
    for command, lead, first in (
        ("cat shared/notes/a/b/c/d/leaf.md", "file named 'leaf.md' does: store/notes/a/b/", False),
        ("ls shared/notes/a/b", "closest names: store/notes/a/b —", False),
        ("touch shared/notes/a/b/new/x.md", "named 'notes' does exist: store/notes —", False),
        ("touch /no-such-place/notes/a/x/y", "named 'notes' does exist: store/notes —", False),
        # one part on either side: the first missing one is looked up, beside any other lead
        ("cat shared/leaf.md", "; closest names: store/notes/a/b/c/d/leaf.md —", True),
        ("cat shared/scripts/record-lesons.sh", "names: store/scripts/record-lessons.sh —", True),
        ("touch shared/notes/x.md", "'shared' is the first missing part of that path", True),
    ):
        res = await BashTool().execute({"command": command}, ctx)
        assert res.is_error and res.fix is not None, command
        assert lead in res.fix, command
        assert ("named 'shared' does exist: src/shared —" in res.fix) == first, command
        assert "//" not in res.fix, command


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
        (f'ls "{store.as_posix()}/app/docs"', "a directory named 'docs' does: src/app/docs —"),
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


async def test_a_skill_name_typed_as_a_script_is_named_as_a_skill(tmp_path) -> None:
    """A skill's name run as a script is refused before it runs. The refusal named no skill, and
    could offer a near-named script in its place."""
    _scripts(tmp_path, "verify-units.sh")
    ctx = ToolContext(workspace_root=tmp_path, skill_resolver=_Skills())
    res = await BashTool().execute({"command": "bash tools/scripts/verify-unit.sh"}, ctx)
    assert res.is_error
    assert res.data is not None and res.data.get("script_path_missing") is True
    assert res.fix is not None and 'Skill(skill="verify-unit")' in res.fix
    assert res.fix.index('Skill(skill="verify-unit")') < res.fix.index("verify-units.sh")
    lone = await BashTool().execute({"command": "python3 tools/scripts/work-loop.py"}, ctx)
    assert lone.fix is not None and 'Skill(skill="work-loop")' in lone.fix


async def test_a_skill_script_the_shell_could_not_open_is_named_as_a_skill(tmp_path) -> None:
    """With no interpreter and directory in the command there is nothing to check up front, so
    the shell fails and the hint after the run names the skill."""
    ctx = ToolContext(workspace_root=tmp_path, skill_resolver=_Skills())
    # `sh` is dash on Linux, whose not-found line numbers the line without saying "line"
    for command in (
        "verify-unit.sh",
        "bash verify-unit.sh",
        "./verify-unit.sh",
        "sh -c verify-unit.sh",
    ):
        res = await BashTool().execute({"command": command}, ctx)
        assert res.is_error
        assert res.fix is not None and 'Skill(skill="verify-unit")' in res.fix, command
    unopened = "python3: can't open file '/w/verify-unit.py': [Errno 2] No such file or directory\n"
    res = BashTool()._finish("python3 verify-unit.py", unopened, 2, ctx)
    assert res.fix is not None and 'Skill(skill="verify-unit")' in res.fix


async def test_a_path_is_not_a_skill_just_because_its_name_is(tmp_path) -> None:
    """The skill is named only for a script that is nowhere. A file of that name elsewhere means
    the script was meant, and reading or listing a path is not running it."""
    workspace = tmp_path / "ws"
    _scripts(workspace, "verify-unit.sh")
    shared = tmp_path / "elsewhere" / "shared"
    shared.mkdir(parents=True)
    (shared / "work-loop.sh").write_text("echo ran\n", encoding="utf-8")
    ctx = ToolContext(
        workspace_root=workspace, extra_workspace_roots=[shared], skill_resolver=_Skills()
    )
    moved = await BashTool().execute({"command": "bash scripts/verify-unit.sh"}, ctx)
    assert moved.fix is not None and "tools/scripts/verify-unit.sh" in moved.fix
    assert "Skill(" not in moved.fix
    elsewhere = await BashTool().execute({"command": "bash shared/work-loop.sh"}, ctx)
    assert elsewhere.fix is not None and (shared / "work-loop.sh").as_posix() in elsewhere.fix
    assert "Skill(" not in elsewhere.fix
    for command in ("cat notes/work-loop", "ls work-loop", "cat src/work-loop.py"):
        res = await BashTool().execute({"command": command}, ctx)
        assert res.is_error and "Skill(" not in (res.fix or ""), command
