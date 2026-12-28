"""Tests for the always-on rules surface (zakcode.rules) and its prompt integration.

Finding the rule files and which one wins a name clash, the size caps, ``lean_rules`` (the prompt
holds one line per rule instead of its text), and that sub-agents get the same rules.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from zakcode.agent import DYNAMIC_BOUNDARY, SystemPromptBuilder
from zakcode.config import load_settings
from zakcode.rules import (
    MAX_RULE_FILE_CHARS,
    MAX_RULES_TOTAL_CHARS,
    RuleRegistry,
    discover_rule_dir,
    discover_rules,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ── discovery ────────────────────────────────────────────────────────────────


def test_discover_flat_md_files(tmp_path: Path) -> None:
    _write(tmp_path / "style.md", "Use tabs, not spaces.")
    _write(tmp_path / "naming.md", "snake_case for functions.")
    _write(tmp_path / "notes.txt", "ignored (not .md)")
    rules, errors = discover_rule_dir(tmp_path)
    assert errors == {}
    names = sorted(r.name for r in rules)
    assert names == ["naming", "style"]  # stem is the name; sorted, .txt skipped


def test_frontmatter_name_overrides_stem(tmp_path: Path) -> None:
    _write(
        tmp_path / "f.md",
        "---\nname: http-conventions\ndescription: where HTTP lives\n---\nUse api/ for HTTP.",
    )
    rules, _errors = discover_rule_dir(tmp_path)
    assert rules[0].name == "http-conventions"
    assert rules[0].description == "where HTTP lives"
    assert rules[0].content == "Use api/ for HTTP."  # frontmatter stripped from body


def test_empty_rule_is_recorded_as_error(tmp_path: Path) -> None:
    _write(tmp_path / "blank.md", "   \n  ")
    rules, errors = discover_rule_dir(tmp_path)
    assert rules == []
    assert "blank.md" in errors


def test_missing_dir_yields_empty(tmp_path: Path) -> None:
    rules, errors = discover_rule_dir(tmp_path / "nope")
    assert rules == [] and errors == {}


def test_symlink_escaping_rules_dir_is_skipped(tmp_path: Path) -> None:
    # A planted symlink whose realpath leaves the rules dir must not be read into the
    # always-on prompt (the containment the skills loader and the file tools enforce).
    import os

    rules_dir = tmp_path / "rules"
    rules_dir.mkdir()
    _write(tmp_path / "outside.md", "This text is NOT part of the rules.")
    outside = (tmp_path / "outside.md").resolve()
    link = rules_dir / "planted.md"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create a symlink in this environment")
    rules, errors = discover_rule_dir(rules_dir)
    assert rules == []
    assert "planted.md" in errors
    assert "outside" not in str(rules)


def test_symlink_inside_rules_dir_is_read(tmp_path: Path) -> None:
    # A symlink whose target stays under the rules dir is a normal rule.
    import os

    rules_dir = tmp_path / "rules"
    rules_dir.mkdir()
    _write(rules_dir / "real.md", "Use tabs, not spaces.")
    link = rules_dir / "alias.md"
    try:
        os.symlink((rules_dir / "real.md").resolve(), link)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create a symlink in this environment")
    rules, errors = discover_rule_dir(rules_dir)
    assert errors == {}
    assert sorted(r.name for r in rules) == ["alias", "real"]


def test_discover_rules_project_overrides_by_name(tmp_path: Path) -> None:
    # A project .zakcode/rules rule shadows a same-named .claude/rules rule? No —
    # .claude/rules is discovered AFTER .zakcode/rules, so it wins. Assert order.
    _write(tmp_path / ".zakcode" / "rules" / "x.md", "ZAKCODE version")
    _write(tmp_path / ".claude" / "rules" / "x.md", "CLAUDE version")
    registry, _errors = discover_rules(tmp_path)
    assert registry.get("x") is not None
    assert registry.get("x").content == "CLAUDE version"  # later source wins


def test_claude_rules_dir_is_discovered(tmp_path: Path) -> None:
    _write(tmp_path / ".claude" / "rules" / "host.md", "HOST_RULE_MARKER")
    registry, _errors = discover_rules(tmp_path)
    assert "HOST_RULE_MARKER" in registry.render()


# ── render + caps ────────────────────────────────────────────────────────────


def test_render_includes_names_and_content(tmp_path: Path) -> None:
    registry, _ = discover_rules(tmp_path)  # empty
    assert registry.render() == ""

    _write(tmp_path / ".zakcode" / "rules" / "a.md", "RULE_A_BODY")
    registry, _ = discover_rules(tmp_path)
    rendered = registry.render()
    assert "Project rules" in rendered
    assert "## a" in rendered
    assert "RULE_A_BODY" in rendered


def test_render_caps_per_rule(tmp_path: Path) -> None:
    _write(tmp_path / ".zakcode" / "rules" / "big.md", "z" * (MAX_RULE_FILE_CHARS * 2))
    registry, _ = discover_rules(tmp_path)
    rendered = registry.render()
    # The body is truncated to the per-rule cap (plus header/name overhead).
    assert rendered.count("z") == MAX_RULE_FILE_CHARS


def test_render_caps_total(tmp_path: Path) -> None:
    for i in range(10):
        _write(
            tmp_path / ".zakcode" / "rules" / f"r{i}.md",
            f"rule{i}-" + "y" * MAX_RULE_FILE_CHARS,
        )
    registry, _ = discover_rules(tmp_path)
    rendered = registry.render()
    assert len(rendered) <= MAX_RULES_TOTAL_CHARS + 200  # header + omission note slack
    assert "omitted" in rendered  # the budget note appears


# ── render_index (lean: Vinheim Lever A) ─────────────────────────────────────


def test_render_index_empty_is_blank(tmp_path: Path) -> None:
    registry, _ = discover_rules(tmp_path)  # empty
    assert registry.render_index() == ""


def test_render_index_lists_names_and_frontmatter_summaries(tmp_path: Path) -> None:
    _write(
        tmp_path / ".zakcode" / "rules" / "http.md",
        "---\nname: http-conventions\ndescription: where HTTP lives\n---\n" + ("BODY " * 200),
    )
    registry, _ = discover_rules(tmp_path)
    index = registry.render_index()
    assert "Project rules" in index
    assert "- http-conventions: where HTTP lives" in index  # name + frontmatter description
    assert "http.md" in index  # the on-disk path for on-demand reads


def test_render_index_summary_falls_back_to_first_body_line(tmp_path: Path) -> None:
    _write(tmp_path / ".zakcode" / "rules" / "style.md", "# Tabs over spaces\n\nLong body...")
    registry, _ = discover_rules(tmp_path)
    index = registry.render_index()
    # No frontmatter description -> first non-empty body line, heading marker stripped.
    assert "- style: Tabs over spaces" in index


def test_render_index_omits_full_bodies(tmp_path: Path) -> None:
    # The whole point: a long body is NOT folded into the index (only name + summary + path).
    _write(
        tmp_path / ".zakcode" / "rules" / "big.md",
        "---\ndescription: short summary\n---\n" + ("UNIQUE_BODY_TOKEN " * 500),
    )
    registry, _ = discover_rules(tmp_path)
    index = registry.render_index()
    assert "UNIQUE_BODY_TOKEN" not in index  # body excluded from the lean index
    assert "short summary" in index


def test_render_index_is_far_smaller_than_full_render(tmp_path: Path) -> None:
    # Many full-size rules: the index must be dramatically smaller than the full render.
    for i in range(12):
        _write(
            tmp_path / ".zakcode" / "rules" / f"r{i}.md",
            f"---\ndescription: rule {i} summary\n---\n" + ("z" * MAX_RULE_FILE_CHARS),
        )
    registry, _ = discover_rules(tmp_path)
    full = registry.render()
    index = registry.render_index()
    assert index  # non-empty
    assert len(index) < len(full) // 10  # at least a 10x reduction on the cached prefix


def test_render_index_summary_is_capped(tmp_path: Path) -> None:
    from zakcode.rules import _INDEX_SUMMARY_CHARS, Rule

    reg = RuleRegistry()
    reg.add(Rule("r", "body", Path("r.md"), description="d" * 500))
    index = reg.render_index()
    assert "..." in index  # the over-long summary is truncated
    # The rendered summary token never exceeds the cap (137 chars + the "..." ellipsis).
    assert "d" * _INDEX_SUMMARY_CHARS not in index


def test_render_index_prints_rule_paths_relative_to_the_workspace_root(tmp_path: Path) -> None:
    _write(tmp_path / ".claude" / "rules" / "style.md", "---\ndescription: tabs\n---\nBODY")
    registry, _ = discover_rules(tmp_path)
    index = registry.render_index(relative_to=tmp_path)
    shown = Path(".claude") / "rules" / "style.md"
    assert f"- style: tabs [{shown}]" in index  # the root's text is not repeated on the line
    assert str(tmp_path) not in index
    # The header says what the shorter path is relative to, so the model passes it as printed.
    assert "relative to the workspace root" in index


def test_render_index_keeps_the_absolute_path_of_a_rule_outside_the_workspace(
    tmp_path: Path,
) -> None:
    from zakcode.rules import Rule

    # A sibling directory whose name begins with the workspace's name shares the root's text as a
    # string prefix without lying inside it.
    workspace = tmp_path / "ws"
    outside = tmp_path / "ws2" / "outside.md"
    inside = workspace / ".claude" / "rules" / "inside.md"
    registry = RuleRegistry()
    registry.add(Rule("outside", "body", outside, description="d"))
    registry.add(Rule("inside", "body", inside, description="d"))
    index = registry.render_index(relative_to=workspace)
    assert f"- outside: d [{outside}]" in index
    assert f"- inside: d [{Path('.claude') / 'rules' / 'inside.md'}]" in index


def test_render_index_without_a_root_prints_absolute_paths_as_before(tmp_path: Path) -> None:
    _write(tmp_path / ".claude" / "rules" / "style.md", "---\ndescription: tabs\n---\nBODY")
    registry, _ = discover_rules(tmp_path)
    index = registry.render_index()
    assert f"- style: tabs [{tmp_path / '.claude' / 'rules' / 'style.md'}]" in index

    def header(text: str) -> str:
        return next(block for block in text.split("\n\n") if block.startswith("Project rules"))

    # The default header is the relative-mode header with only the path note swapped back.
    swapped = header(registry.render_index(relative_to=tmp_path)).replace(
        "path, relative to the workspace root when the rule lies inside it, is shown too, ",
        "path is shown too, ",
    )
    assert header(index) == swapped


def test_relative_paths_keep_index_lines_that_absolute_paths_overflow_the_budget() -> None:
    from zakcode.rules import Rule

    root = Path("/") / ("w" * 90)  # a deep workspace root, as a served home has
    registry = RuleRegistry()
    for i in range(150):
        name = f"rule-{i:03d}"
        registry.add(
            Rule(name, "body", root / ".claude" / "rules" / f"{name}.md", description="d" * 140)
        )
    absolute = registry.render_index()
    relative = registry.render_index(relative_to=root)
    assert "omitted" in absolute  # the premise: this corpus overflows the budget by absolute path
    assert absolute.count("- rule-") < 150
    assert "omitted" not in relative
    assert relative.count("- rule-") == 150  # every rule is still named
    assert len(relative) <= MAX_RULES_TOTAL_CHARS


def test_agent_lean_rules_index_prints_workspace_relative_paths(tmp_path: Path) -> None:
    from zakcode import Agent
    from zakcode.evals.harness import ScriptedProvider, reply

    rule = tmp_path / ".claude" / "rules" / "team.md"
    _write(rule, "---\ndescription: TEAM_RULE_SUMMARY\n---\nBODY")
    agent = Agent(
        provider=ScriptedProvider(script=[reply("ok")]),
        enable_rules=True,
        lean_rules=True,
        default_model="scripted/test",
        context_window=8192,
        workspace_root=str(tmp_path),
    )
    prompt = agent.loop.prompt_builder.build(agent.settings)
    stable = prompt[: prompt.index(DYNAMIC_BOUNDARY)]
    assert f"[{Path('.claude') / 'rules' / 'team.md'}]" in stable
    assert str(rule) not in stable  # the absolute path is not what the model is shown


def test_render_index_bounded_with_many_rules() -> None:
    from zakcode.rules import Rule

    reg = RuleRegistry()
    for i in range(5000):
        reg.add(Rule(f"r{i}", "x", Path(f"r{i}.md"), description="d" * 200))
    index = reg.render_index()
    assert len(index) <= MAX_RULES_TOTAL_CHARS  # genuinely bounded
    assert "omitted" in index  # the budget note appears


def test_agent_lean_rules_renders_index_not_bodies(tmp_path: Path) -> None:
    from zakcode import Agent
    from zakcode.evals.harness import ScriptedProvider, reply

    _write(
        tmp_path / ".zakcode" / "rules" / "team.md",
        "---\ndescription: TEAM_RULE_SUMMARY\n---\nALWAYS_RUN_TESTS_BODY_MARKER",
    )
    agent = Agent(
        provider=ScriptedProvider(script=[reply("ok")]),
        enable_rules=True,
        lean_rules=True,
        default_model="scripted/test",
        context_window=8192,
        workspace_root=str(tmp_path),
    )
    prompt = agent.loop.prompt_builder.build(agent.settings)
    boundary_at = prompt.index(DYNAMIC_BOUNDARY)
    stable = prompt[:boundary_at]
    assert "TEAM_RULE_SUMMARY" in stable  # the compact index summary lands in the cached tier
    assert "ALWAYS_RUN_TESTS_BODY_MARKER" not in prompt  # the full body is NOT injected


def test_agent_lean_rules_off_is_unchanged_full_render(tmp_path: Path) -> None:
    # Default (lean_rules=False): the full body still renders — byte-for-byte unchanged.
    from zakcode import Agent
    from zakcode.evals.harness import ScriptedProvider, reply

    _write(
        tmp_path / ".zakcode" / "rules" / "team.md",
        "---\ndescription: TEAM_RULE_SUMMARY\n---\nALWAYS_RUN_TESTS_BODY_MARKER",
    )
    agent = Agent(
        provider=ScriptedProvider(script=[reply("ok")]),
        enable_rules=True,
        default_model="scripted/test",
        context_window=8192,
        workspace_root=str(tmp_path),
    )
    prompt = agent.loop.prompt_builder.build(agent.settings)
    stable = prompt[: prompt.index(DYNAMIC_BOUNDARY)]
    assert "ALWAYS_RUN_TESTS_BODY_MARKER" in stable  # full body present when lean is off


# ── prompt-builder integration ───────────────────────────────────────────────


def test_rules_land_in_stable_tier(tmp_path: Path) -> None:
    settings = load_settings(workspace_root=tmp_path)
    rules_text = "Project rules:\n\n## x\nRULE_MARKER_77"
    prompt = SystemPromptBuilder(rules=rules_text).build(settings)
    boundary_at = prompt.index(DYNAMIC_BOUNDARY)
    # Rules are static guidance → cacheable STABLE tier, above the boundary.
    assert "RULE_MARKER_77" in prompt[:boundary_at]


def test_no_rules_omits_section(tmp_path: Path) -> None:
    settings = load_settings(workspace_root=tmp_path)
    prompt = SystemPromptBuilder().build(settings)
    assert "Project rules" not in prompt


# ── facade wiring ────────────────────────────────────────────────────────────


def test_agent_enable_rules_renders_into_prompt(tmp_path: Path) -> None:
    from zakcode import Agent
    from zakcode.evals.harness import ScriptedProvider, reply

    _write(tmp_path / ".zakcode" / "rules" / "team.md", "ALWAYS_RUN_TESTS_MARKER")
    agent = Agent(
        provider=ScriptedProvider(script=[reply("ok")]),
        enable_rules=True,
        default_model="scripted/test",
        context_window=8192,
        workspace_root=str(tmp_path),
    )
    assert agent.rule_registry is not None
    prompt = agent.loop.prompt_builder.build(agent.settings)
    boundary_at = prompt.index(DYNAMIC_BOUNDARY)
    assert "ALWAYS_RUN_TESTS_MARKER" in prompt[:boundary_at]


def test_registry_add_no_clobber() -> None:
    from zakcode.rules import Rule

    reg = RuleRegistry()
    assert reg.add(Rule("x", "first", Path("x.md"))) is True
    assert reg.add(Rule("x", "second", Path("x.md"))) is False  # no clobber
    assert reg.get("x").content == "first"
    assert reg.add(Rule("x", "third", Path("x.md")), replace=True) is True
    assert reg.get("x").content == "third"


def test_render_total_is_bounded_with_many_tiny_rules() -> None:
    # Many tiny rules: the un-counted separators/header must not blow the budget.
    from zakcode.rules import Rule

    reg = RuleRegistry()
    for i in range(5000):
        reg.add(Rule(f"r{i}", "x", Path(f"r{i}.md")))
    rendered = reg.render()
    assert len(rendered) <= MAX_RULES_TOTAL_CHARS  # genuinely bounded (docstring guarantee)
    assert "omitted" in rendered


# ── facade: skills + rules combined, injected builder, sub-agent inheritance ──


def test_agent_enable_skills_and_rules_both_in_stable(tmp_path: Path) -> None:
    from zakcode import Agent
    from zakcode.evals.harness import ScriptedProvider, reply

    _write(
        tmp_path / ".zakcode" / "skills" / "helper" / "SKILL.md",
        "---\nname: skillmarker\ndescription: SKILL_DESC_MARKER\n---\nbody",
    )
    _write(tmp_path / ".zakcode" / "rules" / "x.md", "RULE_MARKER_AB")
    agent = Agent(
        provider=ScriptedProvider(script=[reply("ok")]),
        enable_skills=True,
        enable_rules=True,
        default_model="scripted/test",
        context_window=8192,
        workspace_root=str(tmp_path),
    )
    assert agent.skill_registry is not None and agent.rule_registry is not None
    prompt = agent.loop.prompt_builder.build(agent.settings)
    stable = prompt[: prompt.index(DYNAMIC_BOUNDARY)]
    assert "skillmarker" in stable  # skills catalog
    assert "RULE_MARKER_AB" in stable  # rules


def test_injected_prompt_builder_is_populated_with_rules(tmp_path: Path) -> None:
    from zakcode import Agent
    from zakcode.evals.harness import ScriptedProvider, reply

    _write(tmp_path / ".zakcode" / "rules" / "x.md", "INJECTED_BUILDER_RULE")
    pb = SystemPromptBuilder()
    agent = Agent(
        provider=ScriptedProvider(script=[reply("ok")]),
        prompt_builder=pb,
        enable_rules=True,
        default_model="scripted/test",
        context_window=8192,
        workspace_root=str(tmp_path),
    )
    # enable_rules is not a silent no-op: the injected builder's empty rules slot is filled.
    assert agent.loop.prompt_builder is pb
    assert pb.rules is not None and "INJECTED_BUILDER_RULE" in pb.rules


def test_subagent_runner_carries_rules_into_child_prompt() -> None:
    from zakcode.agent.budget import IterationBudget
    from zakcode.agent.subagent import GENERAL_PURPOSE, SubAgentRunner
    from zakcode.evals.harness import ScriptedProvider, reply
    from zakcode.tools import default_registry

    settings = load_settings()
    runner = SubAgentRunner(
        provider=ScriptedProvider(script=[reply("ok")]),
        registry=default_registry(),
        settings=settings,
        budget=IterationBudget(10),
        rules="Project rules:\n\n## x\nSUBAGENT_RULE_MARKER",
    )
    child_prompt = runner.prompt_builder_for(GENERAL_PURPOSE).build(settings)
    assert "SUBAGENT_RULE_MARKER" in child_prompt[: child_prompt.index(DYNAMIC_BOUNDARY)]


def test_agent_subagents_inherit_parent_rules(tmp_path: Path) -> None:
    from zakcode import Agent
    from zakcode.evals.harness import ScriptedProvider, reply

    _write(tmp_path / ".zakcode" / "rules" / "x.md", "DELEGATED_RULE_MARKER")
    agent = Agent(
        provider=ScriptedProvider(script=[reply("ok")]),
        enable_rules=True,
        enable_subagents=True,
        default_model="scripted/test",
        context_window=8192,
        workspace_root=str(tmp_path),
    )
    # The runner behind the task spawner carries the parent's rendered rules.
    runner = agent.loop.spawner._runner  # type: ignore[union-attr]
    assert runner.rules is not None and "DELEGATED_RULE_MARKER" in runner.rules


# ── The env var must reach a NON-server Agent construction ───────────────────
#
# ZAKCODE_LEAN_RULES was documented as a deployment knob ("set ZAKCODE_LEAN_RULES=true
# for token-constrained deployments") but reached the Agent through exactly one call
# site — server/app.py — because the constructor parameter hard-defaulted to False.
# Every other construction (CLI, library, bench, evals) silently took the full render.
# The cost was a VACUOUS A/B: setting the env var produced byte-identical system
# prompts in both arms, which reads as "no regression" and invites flipping a default
# on a measurement that never varied the variable.


def _mind_with_rules(tmp_path: Path, n: int = 3) -> Path:
    rules = tmp_path / ".claude" / "rules"
    rules.mkdir(parents=True)
    for i in range(n):
        (rules / f"rule-{i}.md").write_text(
            f"---\ndescription: summary of rule {i}\n---\n# Rule {i}\nBODY-MARKER-{i} full text.\n",
            encoding="utf-8",
        )
    return tmp_path


def test_env_var_reaches_a_non_server_agent(tmp_path: Path, monkeypatch) -> None:
    """ZAKCODE_LEAN_RULES=true renders the index through a plain Agent construction."""
    from zakcode import Agent
    from zakcode.evals.harness import ScriptedProvider, reply
    from zakcode.permissions import PermissionPolicy

    ws = _mind_with_rules(tmp_path)
    monkeypatch.setenv("ZAKCODE_LEAN_RULES", "true")
    prov = ScriptedProvider([reply("ok")])
    agent = Agent(
        provider=prov,
        workspace_root=str(ws),
        enable_rules=True,
        permission_policy=PermissionPolicy("allow"),
    )
    agent.run_turn("go")
    system = (prov.systems or [""])[0]
    # The index instructs on-demand reading and does NOT inline rule bodies.
    # Marker must be INDEX-SPECIFIC. A bare "read_rule" does NOT work here: the tool is
    # registered whenever rules are on, so its name reaches this same system prompt through
    # the tool catalog ("- read_rule(name): ...") even when the FULL render is in use. That
    # marker passes against both arms and so proves nothing about which render ran — verified
    # by re-running this test against the pre-fix header. This phrase appears only in
    # render_index()'s header.
    assert "call read_rule with its name" in system
    assert "BODY-MARKER-0" not in system


def test_env_var_off_still_renders_full_bodies(tmp_path: Path, monkeypatch) -> None:
    """The DISCRIMINATING half: without the env var the full bodies still render.

    Without this, the test above would pass against an implementation that always
    renders the index — the assertion would no longer be about the env var at all.
    """
    from zakcode import Agent
    from zakcode.evals.harness import ScriptedProvider, reply
    from zakcode.permissions import PermissionPolicy

    ws = _mind_with_rules(tmp_path)
    monkeypatch.delenv("ZAKCODE_LEAN_RULES", raising=False)
    prov = ScriptedProvider([reply("ok")])
    agent = Agent(
        provider=prov,
        workspace_root=str(ws),
        enable_rules=True,
        permission_policy=PermissionPolicy("allow"),
    )
    agent.run_turn("go")
    system = (prov.systems or [""])[0]
    assert "BODY-MARKER-0" in system
    assert "READ the full rule file" not in system


def test_explicit_parameter_still_wins_over_the_env_var(tmp_path: Path, monkeypatch) -> None:
    """An explicit False from the host overrides ZAKCODE_LEAN_RULES=true.

    The deferral is None-means-defer, not env-always-wins — same shape as
    enable_output_style.
    """
    from zakcode import Agent
    from zakcode.evals.harness import ScriptedProvider, reply
    from zakcode.permissions import PermissionPolicy

    ws = _mind_with_rules(tmp_path)
    monkeypatch.setenv("ZAKCODE_LEAN_RULES", "true")
    prov = ScriptedProvider([reply("ok")])
    agent = Agent(
        provider=prov,
        workspace_root=str(ws),
        enable_rules=True,
        lean_rules=False,
        permission_policy=PermissionPolicy("allow"),
    )
    agent.run_turn("go")
    system = (prov.systems or [""])[0]
    assert "BODY-MARKER-0" in system
