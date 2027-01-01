"""M-3 integration test: a skill kept in another repository runs through the multi-root sandbox.

``--skill-dir`` can point into a repository that is not the workspace. That repository, the
``.git``-owning ancestor of the directory, is added as a workspace root, and ``--extra-root`` adds
any other directory its skills need (ADR-0474). These tests prove that the file tools reach every
one of those roots and nothing outside them.

Hermetic: temp directories only. The _infer_roots_from_skill_dir helper is exercised directly, so
most of them need no LLM provider.
"""

from __future__ import annotations

import pytest

from zakcode import _find_repo_root, _infer_roots_from_skill_dir
from zakcode.tools.base import ToolContext
from zakcode.tools.builtins._safety import PathEscapeError, resolve_in_workspace_roots
from zakcode.tools.builtins.read_file import ReadFileTool

# --------------------------------------------------------------------------- #
# Helper unit tests
# --------------------------------------------------------------------------- #


def test_find_repo_root_detects_git(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    deep = repo / "a" / "b" / "c"
    deep.mkdir(parents=True)
    assert _find_repo_root(deep) == repo.resolve()


def test_find_repo_root_returns_none_when_absent(tmp_path):
    assert _find_repo_root(tmp_path) is None


# --------------------------------------------------------------------------- #
# _infer_roots_from_skill_dir — full integration
# --------------------------------------------------------------------------- #


@pytest.fixture
def skill_repo(tmp_path):
    """A repository that holds skills, and two directories outside it that they read."""
    repo = tmp_path / "SkillRepo"
    skills = repo / ".claude" / "skills"
    (skills / "load").mkdir(parents=True)
    (repo / ".git").mkdir()
    (skills / "load" / "SKILL.md").write_text("---\nname: load\n---\nPseudocode.", encoding="utf-8")

    notes = tmp_path / "Shared-Notes"
    config = tmp_path / "Shared-Config"
    notes.mkdir()
    config.mkdir()
    (notes / "plan.md").write_text("# The plan", encoding="utf-8")
    (config / "overrides.yaml").write_text("# overrides", encoding="utf-8")
    return repo, notes, config, skills


def test_infer_roots_names_the_repository_that_holds_the_skills(skill_repo):
    repo, _notes, _config, skill_dir = skill_repo
    assert _infer_roots_from_skill_dir(skill_dir) == [repo.resolve()]


def test_infer_roots_is_empty_outside_a_repository(tmp_path):
    loose = tmp_path / "skills"
    loose.mkdir()
    assert _infer_roots_from_skill_dir(loose) == []


# --------------------------------------------------------------------------- #
# End-to-end: sandbox accepts reads across every root
# --------------------------------------------------------------------------- #


async def test_m3_sandbox_accepts_reads_across_all_roots(skill_repo, tmp_path):
    """The workspace, the skills' repository and each directory given by name all open."""
    repo, notes, config, skill_dir = skill_repo
    primary = tmp_path / "Workspace"
    primary.mkdir()
    (primary / "pyproject.toml").write_text("[project]\nname='workspace'\n", encoding="utf-8")
    ctx = ToolContext(
        workspace_root=primary,
        extra_workspace_roots=[*_infer_roots_from_skill_dir(skill_dir), notes, config],
    )
    for path, text in (
        (primary / "pyproject.toml", "workspace"),
        (repo / ".claude" / "skills" / "load" / "SKILL.md", "Pseudocode"),
        (notes / "plan.md", "The plan"),
        (config / "overrides.yaml", "overrides"),
    ):
        res = await ReadFileTool().execute({"path": str(path)}, ctx)
        assert not res.is_error, f"{path} failed: {res.output}"
        assert text in res.output


async def test_m3_sandbox_rejects_outside_all_roots(skill_repo, tmp_path):
    """Even with multi-root, a path outside ALL roots is rejected."""
    _repo, notes, _config, skill_dir = skill_repo
    primary = tmp_path / "Workspace"
    primary.mkdir()
    ctx = ToolContext(
        workspace_root=primary, extra_workspace_roots=_infer_roots_from_skill_dir(skill_dir)
    )
    # beside the skills' repository, and no root names it: having the skills is not having this
    res = await ReadFileTool().execute({"path": str(notes / "plan.md")}, ctx)
    assert res.is_error
    assert "outside" in res.output.lower()


def test_m3_safety_layer_rejects_traversal_from_multi_root(skill_repo):
    """Traversal escape is rejected even with multi-root."""
    repo, notes, config, _ = skill_repo
    with pytest.raises(PathEscapeError):
        resolve_in_workspace_roots("../../../../../../etc/passwd", [repo, notes, config])


# --------------------------------------------------------------------------- #
# The Agent: what --skill-dir and --extra-root add, and nothing by itself
# --------------------------------------------------------------------------- #


def _roots(workspace, **kwargs):
    from zakcode import Agent
    from zakcode.evals.harness import ScriptedProvider, reply

    agent = Agent(
        provider=ScriptedProvider([reply("hi")]),
        default_model="scripted/multi-roots",
        workspace_root=str(workspace),
        **kwargs,
    )
    return agent.loop.extra_workspace_roots


def test_the_agent_adds_the_named_directories_and_the_skills_repository(skill_repo, tmp_path):
    repo, notes, _config, skill_dir = skill_repo
    primary = tmp_path / "Workspace"
    primary.mkdir()
    roots = _roots(primary, extra_workspace_roots=[notes], extra_skill_dirs=[str(skill_dir)])
    assert roots == [notes, repo.resolve()]


def test_a_workspace_that_names_no_other_directory_gets_no_extra_root(tmp_path):
    assert _roots(tmp_path) == []
