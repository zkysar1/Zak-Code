"""A workspace's settings say how far each skill shows (ADR-0475).

Claude Code's ``skillOverrides``: a skill's name and one of four states, for a skill whose
``SKILL.md`` one does not want to edit. The tests hold each state at every seam that lists, matches
or runs a skill, which file decides, and that nothing in a settings file can stop a session.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import zakcode
import zakcode.skills as skills_mod
from tests.conftest import StubProvider
from zakcode.skills import SkillRegistry, discover_skills
from zakcode.skills.overrides import load_skill_overrides

SKILLS = ("tidy", "look-up", "deploy", "archive")


@pytest.fixture(autouse=True)
def _only_the_workspaces_skills(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neither the bundled skills nor the user's own: each test names every skill it has."""
    monkeypatch.setattr(
        skills_mod, "default_skill_dirs", lambda root: [Path(root) / ".claude" / "skills"]
    )


def _workspace(root: Path, overrides: Any = None, *, file: str = ".claude/settings.json") -> Path:
    for name in SKILLS:
        md = root / ".claude" / "skills" / name / "SKILL.md"
        md.parent.mkdir(parents=True)
        md.write_text(
            f'---\nname: {name}\ndescription: What {name} is for\ntriggers: ["/{name}-it"]\n---\n'
            f"# {name}\n\nThe steps of {name}.\n",
            encoding="utf-8",
        )
    if overrides is not None:
        _settings(root, overrides, file)
    return root


def _settings(root: Path, overrides: Any, file: str = ".claude/settings.json") -> None:
    path = root / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"skillOverrides": overrides}), encoding="utf-8")


def _registry(root: Path) -> SkillRegistry:
    return discover_skills(root)[0]


ALL_FOUR = {
    "tidy": "on",
    "look-up": "name-only",
    "deploy": "user-invocable-only",
    "archive": "off",
}


# ── what each state shows ────────────────────────────────────────────────────────────────


def test_a_workspace_that_says_nothing_shows_every_skill_as_before(tmp_path: Path) -> None:
    reg = _registry(_workspace(tmp_path))
    everything = sorted((name, f"What {name} is for") for name in SKILLS)
    assert sorted(reg.catalog()) == sorted(reg.model_catalog()) == everything
    assert reg.user_only_names() == []


def test_the_model_is_listed_the_name_and_the_description_the_name_or_nothing(
    tmp_path: Path,
) -> None:
    reg = _registry(_workspace(tmp_path, ALL_FOUR))
    assert {name for name in SKILLS if reg.get(name).model_invocable} == {"tidy", "look-up"}
    assert dict(reg.model_catalog()) == {"tidy": "What tidy is for", "look-up": ""}
    listing = reg.render_catalog()
    assert '- Skill(skill="tidy") — What tidy is for\n' in listing
    assert '- Skill(skill="look-up")\n' in listing
    assert 'Skill(skill="deploy")' not in listing and "User-only commands (/deploy)" in listing
    assert "archive" not in listing


def test_the_operator_is_listed_every_skill_but_the_one_that_is_off(tmp_path: Path) -> None:
    reg = _registry(_workspace(tmp_path, ALL_FOUR))
    # A name-only skill keeps its description for the operator: the state is about the model's list.
    assert dict(reg.catalog()) == {name: f"What {name} is for" for name in SKILLS[:3]}
    assert sorted(reg.names()) == ["deploy", "look-up", "tidy"] and len(reg) == 3
    assert reg.user_only_catalog() == [("deploy", "What deploy is for")]


def test_a_name_only_skill_leaves_its_room_to_the_others(tmp_path: Path) -> None:
    """What the state is for: one description fewer to carry, and the listing holds the rest."""
    full = _registry(_workspace(tmp_path / "a"))
    trimmed = _registry(_workspace(tmp_path / "b", {"archive": "name-only"}))
    budget = len(trimmed.render_catalog())
    assert "listed by name only" in full.render_catalog(budget_chars=budget)
    fits = trimmed.render_catalog(budget_chars=budget)
    assert "listed by name only" not in fits
    assert all(f"What {name} is for" in fits for name in SKILLS if name != "archive")


def test_with_every_skill_off_there_is_no_listing(tmp_path: Path) -> None:
    assert _registry(_workspace(tmp_path, dict.fromkeys(SKILLS, "off"))).render_catalog() == ""


# ── running one ──────────────────────────────────────────────────────────────────────────


def _agent(root: Path) -> zakcode.Agent:
    return zakcode.Agent(provider=StubProvider([]), workspace_root=root, enable_skills=True)


async def test_the_model_runs_what_it_is_listed_and_is_told_why_not_the_rest(
    tmp_path: Path,
) -> None:
    agent = _agent(_workspace(tmp_path, ALL_FOUR))
    for name in ("tidy", "look-up"):
        load = await agent._load_skill_body(name, source="tool")
        assert load.body is not None and f"The steps of {name}." in load.body
    for source in ("tool", "harness"):
        load = await agent._load_skill_body("deploy", source=source)
        assert load.body is None and "user-only (skillOverrides)" in (load.denied_reason or "")
        for name in ("archive", "/archive-it"):  # its trigger finds it too, and gets the reason
            load = await agent._load_skill_body(name, source=source)
            assert load.body is None and "is turned off in this" in (load.denied_reason or "")


async def test_the_operator_runs_every_skill_but_the_one_that_is_off(tmp_path: Path) -> None:
    agent = _agent(_workspace(tmp_path, ALL_FOUR))
    for name in SKILLS[:3]:
        typed = await agent.compose_skill_turn(name)
        assert f"The steps of {name}." in (typed.turn_text or "")
    typed = await agent.compose_skill_turn("archive")
    assert typed.turn_text is None and "is turned off in this" in (typed.denied_reason or "")
    assert agent.closest_skill_names("archiv") == []  # and it is not suggested for a mistyped name


# ── which file decides ───────────────────────────────────────────────────────────────────


def test_the_last_file_with_an_entry_for_a_skill_decides_for_that_skill(tmp_path: Path) -> None:
    root = _workspace(tmp_path, {"tidy": "off", "look-up": "off", "deploy": "off"})
    _settings(root, {"look-up": "name-only", "deploy": "name-only"}, ".claude/settings.local.json")
    _settings(root, {"deploy": "on"}, ".zakcode/settings.json")
    states, errors = load_skill_overrides(root)
    assert states == {"tidy": "off", "look-up": "name-only", "deploy": "on"} and errors == {}


def test_an_entry_is_matched_by_the_skills_name_alone(tmp_path: Path) -> None:
    root = _workspace(tmp_path, {"tidy-it": "off", "Tidy": "off", "nobody": "off"})
    registry, errors = discover_skills(root)
    assert sorted(registry.names()) == sorted(SKILLS) and errors == {}


# ── what a settings file can hold ────────────────────────────────────────────────────────


@pytest.mark.parametrize("value", [None, {}])
def test_null_and_an_empty_object_declare_nothing(tmp_path: Path, value: Any) -> None:
    root = _workspace(tmp_path)
    _settings(root, value)
    assert load_skill_overrides(root) == ({}, {})


def test_a_value_of_the_wrong_shape_is_skipped_and_named(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = _workspace(tmp_path, {"tidy": "hidden", "look-up": ["off"], "deploy": None})
    _settings(root, ["tidy"], ".claude/settings.local.json")
    _settings(root, {"archive": "off"}, ".zakcode/settings.json")
    registry, errors = discover_skills(root)
    assert sorted(registry.names()) == ["deploy", "look-up", "tidy"]  # the good entry still counts
    said = [r.getMessage() for r in caplog.records if r.name == "zakcode.skills"]
    assert said == [f"{k}: {v}" for k, v in errors.items()]
    assert sorted(errors) == [
        ".claude/settings.json:skillOverrides[deploy]",
        ".claude/settings.json:skillOverrides[look-up]",
        ".claude/settings.json:skillOverrides[tidy]",
        ".claude/settings.local.json:skillOverrides",
    ]
    assert (
        "expected one of on, name-only, user-invocable-only, off"
        in errors[".claude/settings.json:skillOverrides[tidy]"]
    )


@pytest.mark.parametrize(
    "text",
    ["{not json", "[]", "3", "", '"off"', "[" * 100_000],
    ids=["not-json", "list", "number", "empty", "string", "deep-nesting"],
)
def test_a_file_that_cannot_be_taken_changes_nothing(tmp_path: Path, text: str) -> None:
    root = _workspace(tmp_path, {"archive": "off"}, file=".zakcode/settings.json")
    (root / ".claude" / "settings.json").write_text(text, encoding="utf-8")
    assert load_skill_overrides(root) == ({"archive": "off"}, {})
