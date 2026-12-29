"""Tests for the ordered system-prompt builder and project-context discovery.

``zakcode.agent.prompt``: the order of the prompt's parts and the boundary after the cacheable
ones; which guide files are read, and from how far up; and the fold, which decides what is kept
when a guide is longer than its cap.
"""

from __future__ import annotations

import json
from pathlib import Path

from zakcode.agent import DYNAMIC_BOUNDARY, SystemPromptBuilder
from zakcode.agent.prompt import (
    MAX_CONTEXT_FILE_CHARS,
    MAX_CONTEXT_TOTAL_CHARS,
    discover_context,
    workspace_survey,
)
from zakcode.config import PermissionTier, load_settings
from zakcode.tools import default_registry
from zakcode.tools.base import ConcurrencyClass, ToolSpec

# ── structure ──────────────────────────────────────────────────────────────────


def test_prompt_has_identity_and_boundary(tmp_path: Path) -> None:
    settings = load_settings(workspace_root=tmp_path)
    prompt = SystemPromptBuilder().build(settings)
    assert "You are Zak Code, a vendor-agnostic AI coding assistant" in prompt
    assert DYNAMIC_BOUNDARY in prompt


def test_prompt_defines_the_harness_provenance_tags(tmp_path: Path) -> None:
    # ADR-0021: injected nudges arrive as user-role messages tagged [harness]; the prompt
    # must define the tag family once so no model attributes them to the human — and must
    # carry the no-apology instruction that keeps a nudged model acting instead of
    # apologizing.
    settings = load_settings(workspace_root=tmp_path)
    prompt = SystemPromptBuilder().build(settings)
    assert "[harness], [hook], [plan], [plan critique], [verified], or" in prompt
    assert "[unverified]" in prompt
    assert "never attribute them to the user" in prompt
    assert "[user message — arrived mid-task]" in prompt  # ADR-0051: the one user-authored tag
    assert "do not apologize" in prompt


def test_operator_identity_replaces_default(tmp_path: Path) -> None:
    settings = load_settings(workspace_root=tmp_path)
    prompt = SystemPromptBuilder(identity="You are Vinheim, a friendly guide.").build(settings)
    stable = prompt[: prompt.index(DYNAMIC_BOUNDARY)]
    assert "You are Vinheim, a friendly guide." in stable
    assert stable.lstrip().startswith("You are Vinheim")  # identity leads the stable tier
    assert "You are Zak Code, a vendor-agnostic AI coding assistant" not in prompt


def test_identity_none_is_byte_for_byte_default(tmp_path: Path) -> None:
    # Cache-stability guard: identity=None must reproduce the default prompt exactly.
    settings = load_settings(workspace_root=tmp_path, default_model="openai/gpt-4o")
    assert SystemPromptBuilder(identity=None).build(settings) == SystemPromptBuilder().build(
        settings
    )


def test_stable_precedes_boundary_and_context_follows(tmp_path: Path) -> None:
    settings = load_settings(workspace_root=tmp_path, default_model="openai/gpt-4o")
    prompt = SystemPromptBuilder().build(settings)

    boundary_at = prompt.index(DYNAMIC_BOUNDARY)
    stable, context = prompt[:boundary_at], prompt[boundary_at:]

    # Stable identity/safety live above the boundary.
    assert "You are Zak Code" in stable
    assert "untrusted" in stable.lower()
    assert "exfiltrate" in stable.lower()

    # Environment (and any context files) live below the boundary.
    assert "Environment:" in context
    assert str(tmp_path) in context
    assert "openai/gpt-4o" in context
    assert "Environment:" not in stable


def test_environment_section_names_the_shell(tmp_path: Path, monkeypatch) -> None:
    # The Shell line tells the model what it's driving up front; on Windows it steers
    # toward powershell to dodge the cmd.exe bash-quoting trap, on POSIX it names /bin/sh.
    from zakcode.agent import prompt as prompt_mod

    settings = load_settings(workspace_root=tmp_path, default_model="openai/gpt-4o")

    monkeypatch.setattr(prompt_mod.platform, "system", lambda: "Windows")
    win = SystemPromptBuilder().build(settings)
    assert "- Shell:" in win
    assert "powershell" in win.lower() and "cmd.exe" in win.lower()

    monkeypatch.setattr(prompt_mod.platform, "system", lambda: "Linux")
    posix = SystemPromptBuilder().build(settings)
    assert "- Shell:" in posix
    assert "/bin/sh" in posix


def test_planning_guidance_names_primitiveness_criteria(tmp_path: Path) -> None:
    # The decomposition stopping-rule must name the two criteria a single-action floor alone
    # omits: a checkable done-condition, and no approach decision still hidden in the step
    # (convergent across the /decompose + framework HTN surveys; keeps weak models from
    # stopping at vague, half-decided steps). Pinned in BOTH the system prompt and the
    # update_plan tool description — the model reads the latter exactly when it fills 'subtasks'.
    prompt = SystemPromptBuilder().build(load_settings(workspace_root=tmp_path)).lower()
    assert "done-condition" in prompt  # clear completion
    assert "figure out how" in prompt  # no hidden approach decision

    desc = (default_registry().get("update_plan").spec.description or "").lower()
    assert "done-condition" in desc
    assert "figure out how" in desc


def test_rules_cut_from_the_plan_description_are_still_said(tmp_path: Path) -> None:
    # ADR-0453: update_plan's description dropped the rules its own fields and the system
    # prompt's planning section already state in full. Each must still be said somewhere the
    # model reads on the same call; the description keeps what only it is meant to say.
    spec = default_registry().get("update_plan").spec
    desc = spec.description or ""
    step = spec.parameters["properties"]["tasks"]["items"]["properties"]
    prompt = SystemPromptBuilder().build(load_settings(workspace_root=tmp_path))

    for cut in ("blocked_by", "A step keeps the note", "Skip it only", "'outcome'"):
        assert cut not in desc
    assert "blocked_by" in prompt and "earlier steps" in step["blocked_by"]["description"]
    for field in ("note", "outcome"):  # a step keeps what it already says (ADR-0235)
        assert "Kept once given" in step[field]["description"]
    assert "set it when you mark the step done" in step["outcome"]["description"]
    assert "primitive action" in step["subtasks"]["description"]
    assert "single action whose approach is already obvious" in prompt  # the skip rule
    assert "FIRST" in desc and "WHOLE plan" in desc
    assert "tasks" in spec.parameters["properties"]


def test_step_note_is_the_checkable_done_condition(tmp_path: Path) -> None:
    # verification-as-schema, the lean way: the EXISTING `note` field IS the per-step
    # done-condition (a new `done_when` field would just duplicate it). The planning guidance
    # tells the model to record the done-condition in `note`, and the update_plan schema frames
    # the `note` field itself as a checkable acceptance criterion.
    prompt = SystemPromptBuilder().build(load_settings(workspace_root=tmp_path)).lower()
    assert "completion stays checkable" in prompt  # guidance: record the done-condition in note

    params = json.dumps(default_registry().get("update_plan").spec.parameters).lower()
    assert "done-condition" in params  # the note field schema frames itself as the done-condition


def test_exposed_tools_are_not_repeated_in_the_prompt(tmp_path: Path) -> None:
    # ADR-0453: an exposed tool's full schema goes out in the request's tool definitions, so the
    # prompt no longer carries a line for it; only the hidden tools tool_search loads are named.
    settings = load_settings(workspace_root=tmp_path)
    tools = [
        ToolSpec(
            name="read_file",
            description="Read a file from the workspace.\nSecond line ignored.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        ),
        ToolSpec(
            name="write_file",
            description="Create or overwrite a file.",
            parameters={
                "type": "object",
                "properties": {"path": {}, "content": {}},
                "required": ["path", "content"],
            },
            required_permission=PermissionTier.WORKSPACE_WRITE,
            concurrency=ConcurrencyClass.PATH_SCOPED,
        ),
    ]
    prompt = SystemPromptBuilder().build(settings, tools=tools, on_request=["create_docx"])

    assert "read_file" not in prompt and "write_file" not in prompt
    assert "Read a file from the workspace." not in prompt
    assert "Available tools" not in prompt and "Inspect (read-only)" not in prompt
    line = next(x for x in prompt.splitlines() if x.startswith("Loaded on request"))
    assert line.endswith(": create_docx")
    # The line sits in the cacheable tier.
    assert prompt.index(line) < prompt.index(DYNAMIC_BOUNDARY)


def test_no_hidden_tools_means_no_tool_section(tmp_path: Path) -> None:
    settings = load_settings(workspace_root=tmp_path)
    tools = [ToolSpec(name="ping", description="Health check.")]
    with_tools = SystemPromptBuilder().build(settings, tools=tools)
    assert "Health check." not in with_tools and "Loaded on request" not in with_tools
    # And with no tools at all, the on-request line is dropped too: nothing could load them.
    no_tools = SystemPromptBuilder().build(settings, tools=[], on_request=["create_docx"])
    assert "Loaded on request" not in no_tools
    assert with_tools == SystemPromptBuilder().build(settings, tools=[])


def test_extra_context_lands_in_dynamic_section(tmp_path: Path) -> None:
    settings = load_settings(workspace_root=tmp_path)
    prompt = SystemPromptBuilder().build(settings, extra_context="PROJECT_FACT_XYZ")
    boundary_at = prompt.index(DYNAMIC_BOUNDARY)
    assert "PROJECT_FACT_XYZ" in prompt[boundary_at:]


# ── context-file discovery ─────────────────────────────────────────────────────


def test_zak_md_is_discovered_and_appears_in_prompt(tmp_path: Path) -> None:
    (tmp_path / "ZAK.md").write_text("Use tabs, not spaces. MEMORY_MARKER_42", encoding="utf-8")
    settings = load_settings(workspace_root=tmp_path)
    prompt = SystemPromptBuilder().build(settings)

    assert "MEMORY_MARKER_42" in prompt
    boundary_at = prompt.index(DYNAMIC_BOUNDARY)
    assert "MEMORY_MARKER_42" in prompt[boundary_at:]  # context files are in the dynamic tier


def test_discover_context_walks_ancestor_chain_root_to_cwd(tmp_path: Path) -> None:
    parent = tmp_path
    child = tmp_path / "sub"
    child.mkdir()
    (parent / ".git").mkdir()  # parent is the project (VCS) root, so the chain includes it
    (parent / "ZAK.md").write_text("PARENT_RULES", encoding="utf-8")
    (child / "ZAK.md").write_text("CHILD_RULES", encoding="utf-8")

    discovered = discover_context(child)
    contents = [c for _, c in discovered]

    assert "PARENT_RULES" in contents
    assert "CHILD_RULES" in contents
    # Outermost (project root) first, deepest (cwd) last.
    assert contents.index("PARENT_RULES") < contents.index("CHILD_RULES")


def test_discover_context_dedupes_identical_content(tmp_path: Path) -> None:
    parent = tmp_path
    child = tmp_path / "sub"
    child.mkdir()
    (parent / ".git").mkdir()  # project root → both dirs in the chain
    same = "IDENTICAL_MEMORY_BODY"
    (parent / "ZAK.md").write_text(same, encoding="utf-8")
    (child / "ZAK.md").write_text(same, encoding="utf-8")

    discovered = discover_context(child)
    bodies = [c for _, c in discovered]
    assert bodies.count(same) == 1  # kept once, at its shallowest occurrence
    assert discovered[0][0] == parent / "ZAK.md"


def test_discover_context_caps_per_file(tmp_path: Path) -> None:
    (tmp_path / "ZAK.md").write_text("x" * (MAX_CONTEXT_FILE_CHARS * 2), encoding="utf-8")
    discovered = discover_context(tmp_path)
    assert len(discovered) == 1
    assert len(discovered[0][1]) == MAX_CONTEXT_FILE_CHARS


def test_discover_context_caps_total(tmp_path: Path) -> None:
    # Build a deep chain of distinct file-cap-sized files far exceeding the total budget.
    (tmp_path / ".git").mkdir()  # project root at the top so the whole chain is in-project
    current = tmp_path
    for i in range(10):
        body = f"block{i}-" + "y" * MAX_CONTEXT_FILE_CHARS
        (current / "ZAK.md").write_text(body, encoding="utf-8")
        current = current / "d"
        current.mkdir()

    discovered = discover_context(current.parent)
    total = sum(len(c) for _, c in discovered)
    # The cap must actually ENGAGE: exactly floor(total/file) files survive (the rest dropped),
    # filling the budget to the brim — not a vacuous "<= cap" that also passes for 0 or 1 file.
    expected_files = MAX_CONTEXT_TOTAL_CHARS // MAX_CONTEXT_FILE_CHARS
    assert len(discovered) == expected_files  # 4 of the 10, the rest excluded
    assert total == MAX_CONTEXT_TOTAL_CHARS  # filled exactly to the cap


def test_discover_context_total_cap_truncates_the_straddling_file(tmp_path: Path) -> None:
    # Exercise the partial-slice branch: a file that straddles the total cap is truncated to the
    # remaining budget (not dropped whole, not added whole). Distinct fill chars avoid dedup and
    # give exact, prefix-free lengths.
    (tmp_path / ".git").mkdir()
    fills = ["a", "b", "c", "d", "e"]
    sizes = [MAX_CONTEXT_FILE_CHARS, MAX_CONTEXT_FILE_CHARS, MAX_CONTEXT_FILE_CHARS, 3424, 9000]
    current = tmp_path
    dirs = []
    for _ in sizes:
        dirs.append(current)
        current = current / "d"
        current.mkdir()
    for d, fill, size in zip(dirs, fills, sizes, strict=True):
        (d / "ZAK.md").write_text(fill * size, encoding="utf-8")

    discovered = discover_context(dirs[-1])  # workspace = the deepest dir; chain = all five
    total = sum(len(c) for _, c in discovered)
    assert total == MAX_CONTEXT_TOTAL_CHARS  # filled exactly to the brim …
    # 3*8192 + 3424 = 28000 consumed; the straddling 5th file is sliced to the remaining 4768.
    assert len(discovered[-1][1]) == MAX_CONTEXT_TOTAL_CHARS - (3 * MAX_CONTEXT_FILE_CHARS + 3424)


def test_discover_context_skips_empty_and_missing(tmp_path: Path) -> None:
    (tmp_path / "ZAK.md").write_text("   \n  ", encoding="utf-8")  # whitespace only
    assert discover_context(tmp_path) == []

    empty_dir = tmp_path / "nothing"
    empty_dir.mkdir()
    assert discover_context(empty_dir) == []


# ── AGENTS.md / CLAUDE.md agent guides (Codex/Claude-Code compatibility) ──────────


def test_agents_md_is_discovered_and_in_prompt(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("Project rule: AGENTS_MARKER_7", encoding="utf-8")
    settings = load_settings(workspace_root=tmp_path)
    prompt = SystemPromptBuilder().build(settings)
    assert "AGENTS_MARKER_7" in prompt


def test_claude_md_is_discovered(tmp_path: Path) -> None:
    (tmp_path / "CLAUDE.md").write_text("CLAUDE_MARKER_9", encoding="utf-8")
    bodies = [c for _, c in discover_context(tmp_path)]
    assert any("CLAUDE_MARKER_9" in b for b in bodies)


def test_both_agents_and_claude_are_loaded(tmp_path: Path) -> None:
    # This repo's exact shape: an AGENTS.md pointer + a canonical CLAUDE.md. BOTH must load, so a
    # "pick one" rule that chose AGENTS.md first would not silently drop the real guide.
    (tmp_path / "AGENTS.md").write_text("See CLAUDE.md. POINTER_MARK", encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text("the real guide CANONICAL_MARK", encoding="utf-8")
    bodies = [c for _, c in discover_context(tmp_path)]
    assert any("POINTER_MARK" in b for b in bodies)
    assert any("CANONICAL_MARK" in b for b in bodies)


def test_identical_guides_are_deduped(tmp_path: Path) -> None:
    # A repo that copies the same text into AGENTS.md and CLAUDE.md should not double the context.
    same = "ONE_SHARED_GUIDE_BODY"
    (tmp_path / "AGENTS.md").write_text(same, encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text(same, encoding="utf-8")
    bodies = [c for _, c in discover_context(tmp_path)]
    assert bodies.count(same) == 1


# ── README in context (workspace-root only, toggleable) ──────────────────────────


def test_readme_is_loaded_at_workspace_root(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Project\nREADME_MARKER_3", encoding="utf-8")
    paths = [p.name for p, _ in discover_context(tmp_path)]
    assert "README.md" in paths


def test_readme_is_not_pulled_from_an_ancestor(tmp_path: Path) -> None:
    # A README is a project-ROOT doc — even when an ancestor IS in the (project) chain and its
    # GUIDE is read, its README must not leak into a deeper workspace.
    (tmp_path / ".git").mkdir()  # tmp_path is the project root → it's in the chain for `child`
    (tmp_path / "AGENTS.md").write_text("ANCESTOR_GUIDE", encoding="utf-8")
    (tmp_path / "README.md").write_text("ANCESTOR_README", encoding="utf-8")
    child = tmp_path / "project"
    child.mkdir()
    (child / "AGENTS.md").write_text("child guide", encoding="utf-8")
    bodies = [c for _, c in discover_context(child)]
    assert any("ANCESTOR_GUIDE" in b for b in bodies)  # the ancestor IS scanned for guides …
    assert all("ANCESTOR_README" not in b for b in bodies)  # … but NOT for its README


def test_readme_excluded_when_disabled(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("README_OFF_MARKER", encoding="utf-8")
    paths = [p.name for p, _ in discover_context(tmp_path, include_readme=False)]
    assert "README.md" not in paths


def test_readme_is_ordered_after_the_guides(tmp_path: Path) -> None:
    # Guides come first so a large README can never crowd them out of the total budget.
    (tmp_path / "AGENTS.md").write_text("GUIDE_BODY", encoding="utf-8")
    (tmp_path / "README.md").write_text("README_BODY", encoding="utf-8")
    names = [p.name for p, _ in discover_context(tmp_path)]
    assert names.index("AGENTS.md") < names.index("README.md")


def test_context_include_readme_defaults_on(tmp_path: Path) -> None:
    assert load_settings(workspace_root=tmp_path).context_include_readme is True


# ── project-boundary scoping + robustness (review fixes) ─────────────────────────


def test_discover_stops_at_the_project_root(tmp_path: Path) -> None:
    # A guide ABOVE the project (VCS) root must NOT be folded into the trusted tier — the threat
    # is a planted/stray ~/CLAUDE.md or a shared-machine parent-dir guide.
    (tmp_path / "CLAUDE.md").write_text("OUTSIDE_THE_REPO", encoding="utf-8")  # above the repo
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()  # the project boundary
    (repo / "CLAUDE.md").write_text("INSIDE_THE_REPO", encoding="utf-8")
    bodies = [c for _, c in discover_context(repo)]
    assert any("INSIDE_THE_REPO" in b for b in bodies)
    assert all("OUTSIDE_THE_REPO" not in b for b in bodies)  # the ascent stopped at .git


def test_discover_outside_a_repo_scans_only_the_workspace_root(tmp_path: Path) -> None:
    # No VCS boundary anywhere → never ascend into out-of-workspace dirs; scan only the root.
    (tmp_path / "AGENTS.md").write_text("PARENT_GUIDE", encoding="utf-8")
    child = tmp_path / "work"
    child.mkdir()
    (child / "AGENTS.md").write_text("WORKSPACE_GUIDE", encoding="utf-8")
    bodies = [c for _, c in discover_context(child)]
    assert any("WORKSPACE_GUIDE" in b for b in bodies)
    assert all("PARENT_GUIDE" not in b for b in bodies)


def test_discover_survives_a_non_utf8_file(tmp_path: Path) -> None:
    # A non-UTF-8 guide/README must be skipped, NOT crash the whole prompt build (UnicodeDecodeError
    # is a ValueError, not an OSError). A valid sibling still loads.
    (tmp_path / "AGENTS.md").write_bytes(b"\xff\xfe\x00bad utf-16 bytes")  # invalid UTF-8
    (tmp_path / "CLAUDE.md").write_text("VALID_GUIDE_MARK", encoding="utf-8")
    discovered = discover_context(tmp_path)  # must not raise
    bodies = [c for _, c in discovered]
    assert any("VALID_GUIDE_MARK" in b for b in bodies)  # the readable sibling survives
    assert all("bad utf-16" not in b for b in bodies)  # the bad file was skipped


def test_build_prompt_survives_a_non_utf8_context_file(tmp_path: Path) -> None:
    # End-to-end: the full prompt build must not raise on a non-UTF-8 context file.
    (tmp_path / "README.md").write_bytes(b"\xff\xfe garbage")
    (tmp_path / "AGENTS.md").write_text("GUIDE_OK_42", encoding="utf-8")
    settings = load_settings(workspace_root=tmp_path)
    prompt = SystemPromptBuilder().build(settings)  # no crash
    assert "GUIDE_OK_42" in prompt


# ── session identity + the skill-paging contract (ADR-0072) ─────────────────────


def test_environment_section_names_the_session_id(tmp_path: Path) -> None:
    # The one fact about THIS conversation the model cannot discover with a tool: a
    # framework running several sessions of one agent keys its state by it, and every hook
    # receives the same id as `session_id`. It lives below the boundary (constant per session).
    settings = load_settings(workspace_root=tmp_path, default_model="openai/gpt-4o")
    prompt = SystemPromptBuilder().build(settings, session_id="sid-42")
    boundary_at = prompt.index(DYNAMIC_BOUNDARY)
    stable, context = prompt[:boundary_at], prompt[boundary_at:]
    assert "- Session id: sid-42" in context
    assert "session_id" in context  # names the hook field it matches
    assert "sid-42" not in stable
    # Absent id ⇒ no line at all, and the default prompt is byte-for-byte unchanged.
    assert "Session id" not in SystemPromptBuilder().build(settings)
    assert SystemPromptBuilder().build(settings, session_id=None) == SystemPromptBuilder().build(
        settings
    )


def test_stable_prompt_identity_suppresses_the_session_id_line(tmp_path: Path) -> None:
    # ADR-0157: with temperature pinned to 0 and a stable workspace -- every real user, who runs
    # in their project directory -- runs still diverged (3 of 9 produced different output bytes),
    # and the fresh uuid4 session id in the Environment block was the only remaining varying
    # input. This flag removes it so two runs of the same work get a byte-identical prompt.
    settings = load_settings(workspace_root=tmp_path, default_model="openai/gpt-4o")
    stable_settings = settings.model_copy(update={"stable_prompt_identity": True})

    # The whole point: two DIFFERENT session ids must yield the SAME prompt. Asserting only that
    # the line is gone would pass for a builder that dropped the id and varied somewhere else.
    a = SystemPromptBuilder().build(stable_settings, session_id="sid-aaa")
    b = SystemPromptBuilder().build(stable_settings, session_id="sid-bbb")
    assert a == b
    assert "Session id" not in a

    # Negative control -- without the flag the same two ids MUST differ, or this test would pass
    # against a builder that never rendered the id at all and the flag would be doing nothing.
    unpinned_a = SystemPromptBuilder().build(settings, session_id="sid-aaa")
    unpinned_b = SystemPromptBuilder().build(settings, session_id="sid-bbb")
    assert unpinned_a != unpinned_b
    # Default is OFF: the shipped prompt still names the id (ADR-0072).
    assert "- Session id: sid-aaa" in SystemPromptBuilder().build(settings, session_id="sid-aaa")


def test_skill_paging_contract_is_in_the_stable_tier(tmp_path: Path) -> None:
    # Asked what happens when a skill is larger than the window, a served model recalled a
    # mechanism instead of reading one. The contract (paging, the status line, the stop reason,
    # the startup fit check) is now stated once in the cacheable tier, with the instruction to
    # answer from the prompt and tool results and to say which.
    settings = load_settings(workspace_root=tmp_path)
    prompt = SystemPromptBuilder().build(settings)
    stable = prompt[: prompt.index(DYNAMIC_BOUNDARY)]
    assert "Skills (Skill):" in stable
    assert "PAGED" in stable and "page k/N" in stable
    assert "update_plan" in stable
    assert "`skill_too_large`" in stable
    assert "zakcode info" in stable
    assert "never present a recollection as something you read" in stable


def test_evidence_discipline_is_in_the_stable_tier(tmp_path: Path) -> None:
    # ADR-0116: the harness-level rails for negative results and user conviction — a null
    # result is a claim about the instrument, the user saying "you're wrong" escalates the
    # search (two approaches of a different KIND), a named alternative is a step owed — sit
    # in the cacheable tier for every model, every domain. Domain facts (which account a
    # token belongs to, how a given API names an extension) stay with the workspace's knowledge.
    prompt = SystemPromptBuilder().build(load_settings(workspace_root=tmp_path))
    stable = prompt.split(DYNAMIC_BOUNDARY)[0]
    assert "Negative results and the user's conviction:" in stable
    assert "claim about your INSTRUMENT" in stable
    assert "differ in KIND from the first" in stable
    assert "a step you owe, not a disclaimer" in stable
    # Ordered after the tool guidance and before planning, so the planning rule that a null
    # result never closes a search step reads as its consequence.
    assert (
        stable.index("Using tools:")
        < stable.index("Negative results")
        < stable.index("Planning multi-step work:")
    )
    assert "a null result never closes such a step by itself" in stable
    # ADR-0118: a refused write is the model's content, never the environment
    assert "Never hand the user an edit you have the tools to make" in stable


def test_discover_context_folds_contributing_after_the_guides(tmp_path: Path) -> None:
    # ADR-0161: a listed CONTRIBUTING.md is not a read one on small models, so it is folded in
    # deterministically -- after the directory's guides, so it can never crowd them out.
    (tmp_path / "ZAK.md").write_text("GUIDE_BODY", encoding="utf-8")
    rules = "Standard library only. RULE_MARKER_1"
    (tmp_path / "CONTRIBUTING.md").write_text(rules, encoding="utf-8")

    discovered = discover_context(tmp_path)
    assert [p for p, _ in discovered] == [tmp_path / "ZAK.md", tmp_path / "CONTRIBUTING.md"]

    prompt = SystemPromptBuilder().build(load_settings(workspace_root=tmp_path))
    assert "RULE_MARKER_1" in prompt[prompt.index(DYNAMIC_BOUNDARY) :]


def test_discover_context_folds_project_root_contributing_from_a_subdir(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()  # project root: its CONTRIBUTING.md governs every subdir workspace
    (tmp_path / "CONTRIBUTING.md").write_text("ROOT_RULES", encoding="utf-8")
    child = tmp_path / "pkg"
    child.mkdir()

    assert discover_context(child) == [(tmp_path / "CONTRIBUTING.md", "ROOT_RULES")]


# ── workspace survey (review lever L2) ─────────────────────────────────────────


def test_workspace_survey_lists_files_sorted_relative_and_ignore_aware(tmp_path: Path) -> None:
    (tmp_path / "b.py").write_text("x", encoding="utf-8")
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("x", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"\x00")
    (tmp_path / ".busy").write_text("lease", encoding="utf-8")  # zakcode's own marker, never listed
    (tmp_path / ".served").write_text("server", encoding="utf-8")  # and the served one (ADR-0320)

    survey = workspace_survey(tmp_path)
    assert survey.splitlines() == [
        "Workspace files (3, depth <= 3):",
        "a.py",
        "b.py",
        "pkg/mod.py",
    ]


def test_workspace_survey_caps_entries_and_depth(tmp_path: Path) -> None:
    deep = tmp_path / "d1" / "d2" / "d3" / "d4"
    deep.mkdir(parents=True)
    (deep / "too_deep.py").write_text("x", encoding="utf-8")
    (tmp_path / "d1" / "d2" / "ok.py").write_text("x", encoding="utf-8")
    for i in range(5):
        (tmp_path / f"f{i}.py").write_text("x", encoding="utf-8")

    survey = workspace_survey(tmp_path, max_entries=3)
    lines = survey.splitlines()
    assert lines[0] == "Workspace files (3 of 6, depth <= 3):"  # too_deep.py is beyond the cap
    assert lines[1:] == ["f0.py", "f1.py", "f2.py"]
    assert "too_deep.py" not in survey
    assert workspace_survey(tmp_path / "missing") == ""


def test_workspace_survey_is_folded_by_default_opt_out_and_snapshotted_once(tmp_path: Path) -> None:
    (tmp_path / "first.py").write_text("x", encoding="utf-8")
    off = SystemPromptBuilder().build(
        load_settings(workspace_root=tmp_path, context_workspace_survey=False)
    )
    assert "Workspace files" not in off  # the opt-out removes the block entirely

    builder = SystemPromptBuilder()
    settings = load_settings(workspace_root=tmp_path)  # default on (ADR-0164 addendum)
    assert settings.context_workspace_survey is True
    on = builder.build(settings)
    assert "Workspace files (1, depth <= 3):\nfirst.py" in on[on.index(DYNAMIC_BOUNDARY) :]

    (tmp_path / "later.py").write_text("x", encoding="utf-8")  # created mid-session
    assert builder.build(settings) == on  # the snapshot holds: the prefix does not move
    assert "later.py" in SystemPromptBuilder().build(settings)  # a fresh builder sees it


# ── ADR-0169 / ADR-0170: a cut guide says so, and the fold keeps the rules ───────────────────────


def test_context_caps_are_pinned() -> None:
    # ADR-0169: the per-file cap is a measured cliff on a 35B — a MANDATORY rule past it scored
    # 0/12 (bench 14o-agents-md-longguide-over) while the same rule under it scored 12/12 (14u).
    # Raising the cap was rejected (the model window is what the caps protect); changing either
    # value is a decision that re-measures 14o/14u and updates the ADR, never a tweak.
    assert MAX_CONTEXT_FILE_CHARS == 8_192
    assert MAX_CONTEXT_TOTAL_CHARS == 32_768


def test_discover_context_sectioned_file_keeps_the_mandatory_section(tmp_path: Path) -> None:
    # ADR-0170: a 9,000-char preamble pushes the rule past the cap; the fold keeps the WHOLE
    # mandate section, drops the preamble whole, and says so by name.
    body = "x" * 9_000 + "\n## Naming (MANDATORY)\nLAST, FIRST"
    (tmp_path / "AGENTS.md").write_text(body + "\n", encoding="utf-8")
    [(path, content)] = discover_context(tmp_path, include_readme=False)
    assert path == tmp_path / "AGENTS.md"
    assert len(content) <= MAX_CONTEXT_FILE_CHARS
    assert content.startswith(
        "## Naming (MANDATORY)\nLAST, FIRST"
    )  # the rule is IN the fold, whole
    assert "xxx" not in content  # the preamble did not fit: omitted whole, never cut
    assert (
        f"\n[... AGENTS.md: {len(body)} characters, 1 of 2 sections kept within the "
        f"{MAX_CONTEXT_FILE_CHARS}-character fold"
    ) in content
    assert "omitted: (preamble); read the file for the omitted sections]" in content


def test_discover_context_prose_file_falls_back_to_the_head_cut_with_a_note(tmp_path: Path) -> None:
    # ADR-0169: no ``##`` sections → the head cut, exactly at the cap, ending with the counted note.
    body = "x" * 9_000 + "\nLAST, FIRST"
    (tmp_path / "AGENTS.md").write_text(body + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    assert len(content) == MAX_CONTEXT_FILE_CHARS  # note INSIDE the cap: the budget stays exact
    assert "LAST, FIRST" not in content  # past the cap in unlabelled prose: still cut …
    shown = content.rindex("\n[... ")
    assert content[shown:] == (
        f"\n[... AGENTS.md truncated: {shown} of {len(body)} characters shown; "
        "read the file for the rest]"
    )  # … and the model is told, by file name and by count, that the rest exists
    assert content[:shown] == body[:shown]


def test_discover_context_under_cap_file_has_no_note(tmp_path: Path) -> None:
    body = "short guide\n## Naming (MANDATORY)\nLAST, FIRST"
    (tmp_path / "AGENTS.md").write_text(body + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    # Byte-identical to before ADR-0169: the note is only ever added to a CUT file.
    assert content == body


def test_discover_context_straddling_note_counts_the_original_length(tmp_path: Path) -> None:
    # The total-budget cut reports the file's real length, not the per-file-capped one.
    (tmp_path / ".git").mkdir()
    sizes = [MAX_CONTEXT_FILE_CHARS, MAX_CONTEXT_FILE_CHARS, MAX_CONTEXT_FILE_CHARS, 3424, 9000]
    fills = ["a", "b", "c", "d", "e"]
    current = tmp_path
    dirs = []
    for _ in sizes:
        dirs.append(current)
        current = current / "d"
        current.mkdir()
    for d, fill, size in zip(dirs, fills, sizes, strict=True):
        (d / "ZAK.md").write_text(fill * size, encoding="utf-8")
    discovered = discover_context(dirs[-1])
    remaining = MAX_CONTEXT_TOTAL_CHARS - (3 * MAX_CONTEXT_FILE_CHARS + 3424)
    last = discovered[-1][1]
    assert len(last) == remaining
    assert last.endswith(" of 9000 characters shown; read the file for the rest]")
    assert "\n[... ZAK.md truncated: " in last
    assert set(last[: last.index("\n[... ")]) == {"e"}


# ── ADR-0170: the fold keeps the rules (section-priority truncation) ──────────────────────────


def _long_guide() -> str:
    """A realistic 20-section guide whose MANDATORY section sits past the per-file cap."""
    plain = [f"## Section {i}\n\n" + f"Plain guidance paragraph {i}. " * 14 for i in range(20)]
    rule = "## Naming (MANDATORY)\n\nRender every full name as LAST, FIRST — never First Last."
    tail = "## Deprecation\n\nWarn for one release before removing anything."
    return "\n\n".join(["# Project Guide\n\nRead this before changing code.", *plain, rule, tail])


def _headings(text: str) -> list[str]:
    return [line for line in text.split("\n") if line.startswith("## ")]


def _omitted(note: str) -> list[str]:
    return note.split("omitted: ", 1)[1].split("; read the file", 1)[0].split("; ")


def test_fold_keeps_the_mandate_section_past_the_cap_whole_and_in_order(tmp_path: Path) -> None:
    body = _long_guide()
    assert (
        body.index("## Naming (MANDATORY)") > MAX_CONTEXT_FILE_CHARS
    )  # precondition: past the cap
    (tmp_path / "AGENTS.md").write_text(body + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    assert len(content) <= MAX_CONTEXT_FILE_CHARS
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert (
        "## Naming (MANDATORY)\n\nRender every full name as LAST, FIRST — never First Last." in fold
    )
    kept = _headings(fold)
    for heading in kept:  # every kept section is whole …
        assert body[body.index(heading) :].split("\n\n## ")[0] in fold
    assert kept == [h for h in _headings(body) if h in kept]  # … and in document order
    assert fold.startswith(
        "# Project Guide\n\nRead this before changing code."
    )  # the preamble fits
    assert "Section " in note  # at least one plain section was dropped to make room …
    omitted = _omitted(note)
    assert all(h.lstrip("# ") not in omitted for h in kept)  # … and no kept heading is listed


def test_fold_is_deterministic(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text(_long_guide() + "\n", encoding="utf-8")
    first = discover_context(tmp_path, include_readme=False)
    assert first == discover_context(tmp_path, include_readme=False)


def test_fold_does_not_split_on_a_heading_inside_a_code_fence(tmp_path: Path) -> None:
    fenced = "```\n## not a heading\n```"
    body = _long_guide().replace(
        "# Project Guide\n\nRead this before changing code.",
        f"# Project Guide\n\n{fenced}\n\nRead this before changing code.",
    )
    (tmp_path / "AGENTS.md").write_text(body + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    assert "not a heading" not in _omitted(content.rsplit("\n[... AGENTS.md: ", 1)[1])
    assert content.startswith(f"# Project Guide\n\n{fenced}")  # it stays inside the preamble


def test_fold_falls_back_to_the_head_cut_when_no_section_fits(tmp_path: Path) -> None:
    body = "# Guide\n\nShort intro.\n\n## Rules (MANDATORY)\n\n" + "Rule text. " * 1_000
    (tmp_path / "AGENTS.md").write_text(body + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    assert len(content) == MAX_CONTEXT_FILE_CHARS  # a preamble alone is no fold: head cut …
    assert "\n[... AGENTS.md truncated: " in content  # … with the ADR-0169 counted note
    assert content.startswith("# Guide\n\nShort intro.\n\n## Rules (MANDATORY)")


# ── ADR-0171: the fold keeps what the author EMPHASIZED (mandates in the body, plain heading) ─────

_PLAIN_RULE = "## Naming (MANDATORY)\n\nRender every full name as LAST, FIRST — never First Last."
# Lowercase prose that carries no mandate word: makes the plain-headed section too big to slip into
# the fold on leftover budget, so only PROMOTION can keep it.
_PADDING = "This section also explains how a name flows through the system and its tests. " * 8


def _plain_heading_guide(rule_body: str) -> str:
    """The long guide with the rule under a heading that names NO mandate; the body varies."""
    body = _long_guide().replace(
        _PLAIN_RULE, "## Working with people data\n\n" + rule_body + "\n\n" + _PADDING.strip()
    )
    assert body.index("## Working with people data") > MAX_CONTEXT_FILE_CHARS  # past the cap
    return body


def test_fold_keeps_a_section_whose_body_emphasizes_the_mandate(tmp_path: Path) -> None:
    # The heading names nothing; the body says MUST NOT in capitals — the author's emphasis — so
    # the section ranks with the heading matches and survives the fold (14p, thrust 15).
    rule = "Render every full name as LAST, FIRST. You MUST NOT render First Last."
    (tmp_path / "AGENTS.md").write_text(_plain_heading_guide(rule) + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    assert len(content) <= MAX_CONTEXT_FILE_CHARS
    assert "## Working with people data\n\n" + rule + "\n\n" + _PADDING.strip() in content  # whole
    assert "name or emphasize a rule or mandate" in content  # the note says how it chose


def test_fold_treats_bold_mandate_words_as_emphasis(tmp_path: Path) -> None:
    rule = "Render every full name as LAST, FIRST. You **must not** render First Last."
    (tmp_path / "AGENTS.md").write_text(_plain_heading_guide(rule) + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    assert "## Working with people data\n\n" + rule in content


def test_fold_does_not_promote_lowercase_must(tmp_path: Path) -> None:
    # Lowercase "must" is ordinary guidance every section carries; without the author's emphasis
    # the plain-headed section past the cap stays in document order and is omitted — by name.
    rule = "Render every full name as LAST, FIRST. You must not render First Last."
    (tmp_path / "AGENTS.md").write_text(_plain_heading_guide(rule) + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert "## Working with people data" not in fold
    assert "Working with people data" in _omitted(note)


def test_fold_heading_tier_outranks_body_tier_which_outranks_plain(tmp_path: Path) -> None:
    # Four sections, room for ~7,900 chars: two emphasized bodies (3,000 each) precede a "## Rules"
    # section (3,000) and a plain tail (480). Heading tier first keeps Rules; the FIRST emphasized
    # section then fits and the second does not; the plain tail fits in what is left. Equal tiers
    # would have kept both emphasized sections and dropped Rules; no body tier would be the same
    # set here, so the emphasized-body tests above carry that half.
    def sec(heading: str, body: str) -> str:
        return f"## {heading}\n\n{body.strip()}"

    guide = "\n\n".join(
        [
            "# Guide",
            sec("Alpha", "You MUST NOT do the alpha thing. " + "alpha " * 500),
            sec("Beta", "You MUST NOT do the beta thing. " + "beta " * 600),
            sec("Rules", "rule " * 600),
            sec("Delta", "delta " * 80),
        ]
    )
    (tmp_path / "AGENTS.md").write_text(guide + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert _headings(fold) == ["## Alpha", "## Rules", "## Delta"]
    assert _omitted(note) == ["Beta"]


def _nested_guide(parent: str, rule_body: str) -> str:
    """The long guide with the rule under a plain ``###`` heading NESTED under ``## {parent}``."""
    body = _long_guide().replace(
        _PLAIN_RULE,
        f"## {parent}\n\nWhat this project has agreed on.\n\n### Working with people data\n\n"
        + rule_body
        + "\n\n"
        + _PADDING.strip(),
    )
    assert body.index("### Working with people data") > MAX_CONTEXT_FILE_CHARS  # past the cap
    return body


def test_fold_keeps_a_plain_subsection_under_a_heading_that_names_a_mandate(tmp_path: Path) -> None:
    # "### ID Formats" under "## Universal Conventions" (the real 47K guide, thrust 18): the child's
    # own heading and lowercase body promote nothing, but its outline path does — the author filed
    # it under conventions. Kept whole, past the cap.
    rule = "Render every full name as LAST, FIRST. You must not render First Last."
    (tmp_path / "AGENTS.md").write_text(_nested_guide("Conventions", rule) + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert "### Working with people data" in fold and "LAST, FIRST" in fold
    assert "Working with people data" not in _omitted(note)


def test_fold_inherits_only_from_a_heading_that_names_a_mandate(tmp_path: Path) -> None:
    # The same subsection under "## Background" inherits nothing and folds in document order.
    rule = "Render every full name as LAST, FIRST. You must not render First Last."
    (tmp_path / "AGENTS.md").write_text(_nested_guide("Background", rule) + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert "### Working with people data" not in fold
    assert "Working with people data" in _omitted(note)


def test_fold_never_overruns_the_cap_when_the_omitted_headings_are_the_long_ones(
    tmp_path: Path,
) -> None:
    # Twelve short-headed sections first, then eighteen with long headings; the note lists the
    # omitted headings by name, so the reserve must cover the LONGEST twelve, not the first twelve.
    short = [f"## S{i}\n\n" + f"Guidance paragraph {i}. " * 20 for i in range(12)]
    long_ = [
        f"## A long heading about the deployment pipeline and its release process, part {i}\n\n"
        + f"Guidance paragraph {i}. " * 12
        for i in range(12, 30)
    ]
    rule = "## Rules\n\nRender every full name as LAST, FIRST."
    guide = "\n\n".join(["# Guide", *short, *long_, rule])
    (tmp_path / "AGENTS.md").write_text(guide + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    assert "## Rules" in content and len(content) <= MAX_CONTEXT_FILE_CHARS


# ── ADR-0173: the fold keeps what the task is about (the task tier) ──────────────────────────


def _guide_with(*tail_sections: str, plain: int = 20) -> str:
    """Twenty plain sections (~8K, past the cap) followed by ``tail_sections``, all past the cap."""
    padding = [f"## Section {i}\n\n" + f"Plain guidance paragraph {i}. " * 14 for i in range(plain)]
    body = "\n\n".join(
        ["# Project Guide\n\nRead this before changing code.", *padding, *tail_sections]
    )
    assert (
        body.index(tail_sections[0]) > MAX_CONTEXT_FILE_CHARS
    )  # every tail section is past the cap
    return body


_BINDING_TASK = (
    "Implement the function `binding_path(root, agent, sid)` in `app/binding.py`: given the "
    "repository root directory as a `pathlib.Path`, an agent name, and a session id, return the "
    "path of the file where this repository stores the agent-session binding. Return a "
    "`pathlib.Path`."
)


def test_task_terms_read_identifiers_and_paths_and_drop_boilerplate() -> None:
    from zakcode.agent.prompt import task_terms

    terms = task_terms(_BINDING_TASK)
    # Subject words, read out of the identifier and the path as well as the prose; plurals singular.
    assert {"binding", "path", "root", "agent", "session", "repository", "store"} <= terms
    # Request boilerplate, English function words and short tokens never key a fold.
    assert not {"implement", "function", "return", "given", "file", "sid", "app", "the"} & terms
    assert task_terms(None) == frozenset() == task_terms("")


def test_fold_keeps_a_plain_section_whose_heading_names_the_task_first(tmp_path: Path) -> None:
    # The real guide (thrust 20): the rule a task needs sits under "## Session Binding (Phase
    # 2.6)" — a plain heading, a plain body — and the mandate tiers alone fill the fold with
    # conventions the task is not about. The task names the binding; so does the heading.
    rule = "## Session Binding\n\nThe binding lives at `agents/<name>/sessions/<SID>/binding.yaml`."
    rule += "\n\n" + "The binding carries agent, mode, started_at and started_by. " * 30  # ~1.9K
    (tmp_path / "AGENTS.md").write_text(_guide_with(rule) + "\n", encoding="utf-8")
    [(_, without)] = discover_context(tmp_path, include_readme=False)
    assert "## Session Binding" not in without and "Session Binding" in _omitted(without)
    [(_, content)] = discover_context(tmp_path, include_readme=False, task=_BINDING_TASK)
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert _headings(fold)[0] == "## Section 0" and "## Session Binding" in _headings(fold)
    assert "binding.yaml" in fold and "Session Binding" not in _omitted(note)
    assert (
        "(sections about the task, then sections that name or emphasize a rule or mandate" in note
    )


def test_fold_task_tier_reads_headings_not_bodies_and_ignores_ubiquitous_words(
    tmp_path: Path,
) -> None:
    # (a) A task word only a BODY carries promotes nothing — every long section mentions
    # everything. (b) A task word most sections carry ("widget" in all of them) is no signal even
    # when it IS in the heading. Both folds are the ADR-0172 fold, byte for byte, note included.
    padding = [
        f"## Section {i}\n\n" + f"The widget guidance paragraph {i}. " * 14 for i in range(20)
    ]
    layout = "## Widget layout\n\nThe layout is decided by the frobnicator; see below. " * 40
    body = "\n\n".join(["# Project Guide\n\nRead this first.", *padding, layout])
    assert body.index(layout) > MAX_CONTEXT_FILE_CHARS
    (tmp_path / "AGENTS.md").write_text(body + "\n", encoding="utf-8")
    [(_, without)] = discover_context(tmp_path, include_readme=False)
    assert "Widget layout" in _omitted(without)
    assert "(sections that name or emphasize a rule or mandate are kept first)" in without
    for task in ("Implement frobnicator_path() in app/frobnicator.py", "Implement widget_path()"):
        [(_, content)] = discover_context(tmp_path, include_readme=False, task=task)
        assert content == without


def test_fold_orders_the_task_tier_by_the_mandate_tiers(tmp_path: Path) -> None:
    # Two sections about the task past the cap, room for one: the one whose heading names a rule
    # is kept even though the plain one comes first in the document.
    layout = "## Widget layout\n\n" + "Where each widget part sits on the page. " * 110
    rules = "## Widget rules\n\n" + "Every widget MUST declare its layout before use. " * 90
    (tmp_path / "AGENTS.md").write_text(_guide_with(layout, rules) + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False, task="Add a widget")
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert "## Widget rules" in _headings(fold) and "Widget layout" not in fold


# ── ADR-0174: the fold keeps the guide's opening (the head tier) ────────────────────────────────


def _rules(n: int, reps: int = 35) -> list[str]:
    """``n`` mandate-headed sections of ~1.9K each — four of them fill the 8K cap by themselves."""
    return [
        f"## Rules {i}\n\n" + f"Every full name MUST be rendered LAST, FIRST (rule {i}). " * reps
        for i in range(n)
    ]


def _opening_guide(opening: list[str], *tail_sections: str, plain: int = 20) -> str:
    """``opening`` first, then ``plain`` filler sections past the cap, then ``tail_sections``."""
    padding = [f"## Section {i}\n\n" + f"Plain guidance paragraph {i}. " * 14 for i in range(plain)]
    body = "\n\n".join(["# Project Guide", *opening, *padding, *tail_sections])
    assert body.index(padding[-1]) > MAX_CONTEXT_FILE_CHARS
    return body


def test_fold_keeps_the_opening_before_the_mandate_tiers(tmp_path: Path) -> None:
    # Three short orientation sections open the guide; eight mandate sections past the cap would
    # fill it by themselves (four fit), leaving no room for a plain section. The opening is kept
    # ahead of them, and a mandate section is displaced for it — not the reverse.
    opening = [
        f"## About part {i}\n\n" + f"What this project is and how it is laid out, part {i}. " * 8
        for i in range(3)
    ]
    guide = _opening_guide(opening, *_rules(8))
    (tmp_path / "AGENTS.md").write_text(guide + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    heads = _headings(fold)
    assert heads[:3] == ["## About part 0", "## About part 1", "## About part 2"]
    assert "## Rules 0" in heads and "## Rules 3" not in heads  # displaced by the opening
    assert len(content) <= MAX_CONTEXT_FILE_CHARS


def test_fold_head_share_bounds_the_opening(tmp_path: Path) -> None:
    # The same guide with one opening section: within the head share it is kept ahead of the
    # mandates; larger than the share it is not the head, folds as plain, and the mandates —
    # which fill the cap — leave it out.
    from zakcode.agent.prompt import FOLD_HEAD_SHARE

    share = int(MAX_CONTEXT_FILE_CHARS * FOLD_HEAD_SHARE)
    small = "## About\n\n" + "What this project is. " * (share // 40)
    big = "## About\n\n" + "What this project is. " * (share // 20)
    assert len(small) + 2 <= share < len(big) + 2
    for opening, kept in ((small, True), (big, False)):
        (tmp_path / "AGENTS.md").write_text(
            _opening_guide([opening], *_rules(8)) + "\n", encoding="utf-8"
        )
        [(_, content)] = discover_context(tmp_path, include_readme=False)
        fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
        assert ("## About" in _headings(fold)) is kept
        assert ("About" in _omitted(note)) is not kept


def test_fold_head_stops_at_the_first_mandate_heading(tmp_path: Path) -> None:
    # The opening ends at the first heading that names a mandate: a plain section after it is
    # not "opening" — it folds by its own tier, and here the mandates leave it no room — while
    # the section before that heading is kept.
    orient = "## About\n\n" + "What this project is. " * 10
    early = "## Rules\n\n" + "Every full name MUST be rendered LAST, FIRST. " * 5
    after = "## Also early\n\n" + "A plain note that follows the rules. " * 40
    tail = "## Tail (MANDATORY)\n\n" + "Every commit MUST reference an issue. " * 160
    guide = _opening_guide([orient, early, after], tail)
    (tmp_path / "AGENTS.md").write_text(guide + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    heads = _headings(fold)
    assert heads[:2] == ["## About", "## Rules"] and "## Tail (MANDATORY)" in heads
    assert "## Also early" not in heads and "Also early" in _omitted(note)


def test_fold_task_tier_outranks_the_head(tmp_path: Path) -> None:
    # A section the task is about, past the cap, is kept ahead of the opening when only one fits.
    orient = "## About\n\n" + "What this project is and how it is laid out. " * 40
    layout = "## Widget layout\n\n" + "Where each widget part sits on the page. " * 150
    guide = _opening_guide([orient], layout)
    (tmp_path / "AGENTS.md").write_text(guide + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False, task="Add a widget")
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert "## Widget layout" in _headings(fold) and "About" in _omitted(note)


# ── ADR-0175: the fold reads the house style — Constraints headings, bold runs, H1 sections ──


def test_fold_keeps_a_constraints_section_by_its_heading(tmp_path: Path) -> None:
    # "## Constraints" is where a real fleet of guides keeps its hard rules (28 of 39 measured
    # guides); the heading names none of the older mandate words, so it folded in document order —
    # past the cap, out. It is now a mandate heading.
    rule = "## Constraints\n\n- Render every full name as LAST, FIRST. Nothing else about names."
    (tmp_path / "AGENTS.md").write_text(_guide_with(rule) + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert "## Constraints" in _headings(fold) and "LAST, FIRST" in fold


def test_fold_treats_a_bold_run_that_opens_with_a_mandate_word_as_emphasis(tmp_path: Path) -> None:
    # Real guides bold whole sentences: `**Never block the event loop.**` — the mandate word opens
    # the run and the closing marker is sentences away. That is emphasis; a bold run that merely
    # CONTAINS a lowercase mandate word mid-sentence is not.
    yes = _plain_heading_guide("- **Never render a name as First Last.** Render it as LAST, FIRST.")
    no = _plain_heading_guide("- **Names: the site must render them as LAST, FIRST** in lists.")
    for guide, kept in ((yes, True), (no, False)):
        (tmp_path / "AGENTS.md").write_text(guide + "\n", encoding="utf-8")
        [(_, content)] = discover_context(tmp_path, include_readme=False)
        assert ("LAST, FIRST" in content) is kept


def test_fold_splits_a_guide_sectioned_by_h1_headings(tmp_path: Path) -> None:
    # A guide whose sections are `# ` headings (two or more) is split on them — the first H1 is the
    # title and stays in the preamble — so a mandate section past the cap is kept whole and the
    # rest is not one 10K block that never fits. A guide with a single H1 (the title) is unchanged.
    padding = [f"# Topic {i}\n\n" + f"Plain guidance paragraph {i}. " * 14 for i in range(20)]
    rule = "# Constraints (MANDATORY)\n\n- Render every full name as LAST, FIRST."
    body = "\n\n".join(["# Project Guide\n\nRead this first.", *padding, rule])
    assert body.index(rule) > MAX_CONTEXT_FILE_CHARS
    (tmp_path / "AGENTS.md").write_text(body + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert content.startswith("# Project Guide\n\nRead this first.")  # the title stays the preamble
    assert "\n# Constraints (MANDATORY)\n" in fold and "Topic 19" in _omitted(note)
    # one H1 only: the ADR-0170 split (## sections) and the head cut for a section-less file
    single = "# Project Guide\n\n" + "Only prose here, no sections at all. " * 400
    (tmp_path / "AGENTS.md").write_text(single + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    assert "truncated:" in content and "sections kept" not in content


# ---- ADR-0176: an oversized mandate section is admitted abridged --------------------------------


def _oversized_rules(
    *, table: bool = False, heading: str = "## Rules", mandate: str = "MUST"
) -> str:
    """A rules section larger than the whole cap: six long plain items and three short mandates."""
    items = []
    for i in range(6):
        items.append(f"- Background item {i}: " + f"how the parts fit together, part {i}. " * 40)
        if i in (1, 3, 5):
            items.append(f"- Every full name {mandate} be rendered LAST, FIRST (rule {i}).")
    body = heading + "\n\n" + "\n".join(items)
    if table:
        body += "\n\n| rule | where |\n|---|---|\n| names | rendering |"
    assert len(body) > MAX_CONTEXT_FILE_CHARS
    return body


def _guide_around(section: str) -> str:
    opening = "# Project Guide\n\n## About\n\nWhat this project is.\n\n"
    return opening + section + "\n\n## Later\n\nA closing note.\n"


def test_fold_admits_an_oversized_mandate_section_abridged(tmp_path: Path) -> None:
    # The rules section can never fit whole; its three short mandates are kept under its heading
    # with a marker counting what was kept, the long plain items go to the file, and the note says
    # one section is abridged. Kept sections keep document order.
    (tmp_path / "AGENTS.md").write_text(_guide_around(_oversized_rules()), encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert _headings(fold) == ["## About", "## Rules", "## Later"]
    assert fold.count("MUST be rendered LAST, FIRST") == 3
    assert "Background item" not in fold
    assert (
        "[abridged: 3 of 9 items of this section kept within the fold; read the file for the rest]"
        in fold
    )
    assert "sections kept (1 abridged)" in note
    assert len(content) <= MAX_CONTEXT_FILE_CHARS


def test_fold_never_abridges_a_table_bearing_section(tmp_path: Path) -> None:
    # Index hazard: a rules section that carries a table folds whole or not at all.
    guide = _guide_around(_oversized_rules(table=True))
    (tmp_path / "AGENTS.md").write_text(guide, encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert _headings(fold) == ["## About", "## Later"]
    assert "[abridged:" not in content and "abridged)" not in note
    assert "omitted: Rules" in note


def test_fold_never_abridges_a_plain_section(tmp_path: Path) -> None:
    # A plain heading over lowercase mandates is the guidance every section carries (ADR-0171):
    # not a mandate section, so not abridged either.
    section = _oversized_rules(heading="## Working notes", mandate="must")
    (tmp_path / "AGENTS.md").write_text(_guide_around(section), encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert _headings(fold) == ["## About", "## Later"]
    assert "[abridged:" not in content and "abridged)" not in note


def test_fold_never_abridges_a_small_section_that_ran_out_of_budget(tmp_path: Path) -> None:
    # Eight ~1.9K mandate sections, four fit: the ones left out are smaller than the abridgement
    # share, so they stay whole or out — the ADR-0174 fold, byte for byte.
    opening = ["## About\n\n" + "What this project is and how it is laid out. " * 8]
    guide = _opening_guide(opening, *_rules(8))
    (tmp_path / "AGENTS.md").write_text(guide + "\n", encoding="utf-8")
    [(_, content)] = discover_context(tmp_path, include_readme=False)
    fold, note = content.rsplit("\n[... AGENTS.md: ", 1)
    assert "[abridged:" not in content and "abridged)" not in note
    assert "## Rules 0" in _headings(fold) and "## Rules 7" not in _headings(fold)
