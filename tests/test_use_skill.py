"""Tests for the model-facing ``use_skill`` tool (M7 skill invocation + chaining).

Two layers: the tool in isolation against a fake :class:`SkillResolver` (its result/error
contract), and the real wiring on the ``Agent`` — that ``use_skill`` is registered ONLY when
skills are enabled (default tool surface unchanged), that a tool-driven load fires
``ON_SKILL_SELECTED`` with ``source="tool"``, defangs the body, and — the safety property —
NEVER mutates the session (the body rides back as the tool result, not a mid-turn message).

The later parts cover sub-agents and chained skills, the per-turn budget, the loads the harness
makes itself, and when a skill asked for again is answered with a pointer instead of its body
(the same turn, after a Stop-hook veto, after work, with the body still in context).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from zakcode import Agent
from zakcode.agent.budget import IterationBudget
from zakcode.agent.subagent import GENERAL_PURPOSE, SubAgentResult, SubAgentRunner
from zakcode.config import Settings
from zakcode.hooks import HookEvent, LifecyclePayload, TurnEndPayload, TurnEndResult
from zakcode.messages import Message, ToolResultBlock
from zakcode.providers.base import (
    Capabilities,
    LLMResult,
    Provider,
    ProviderStreamEvent,
    StreamDone,
    StreamTextDelta,
    StreamToolCallDelta,
    ToolCall,
)
from zakcode.tools.base import SkillLoad, ToolContext, ToolRegistry
from zakcode.tools.builtins.task import TaskTool
from zakcode.tools.builtins.use_skill import UseSkillTool
from zakcode.usage import Usage


class _FakeResolver:
    """A structural SkillResolver: canned loads + a record of what was asked for."""

    def __init__(self, skills: dict[str, SkillLoad], names: list[str] | None = None) -> None:
        self._skills = skills
        self._names = names if names is not None else list(skills)
        self.loaded: list[str] = []
        self.loaded_args: list[str] = []

    def names(self) -> list[str]:
        return list(self._names)

    def body(self, name: str) -> str | None:
        load = self._skills.get(name)
        return load.body if load is not None and load.found else None

    async def load(self, name: str, *, query: str = "", args: str = "") -> SkillLoad:
        self.loaded.append(name)
        self.loaded_args.append(args)
        return self._skills.get(name, SkillLoad(found=False, name=name))


def _ctx(tmp_path: Path, resolver: object | None) -> ToolContext:
    return ToolContext(workspace_root=tmp_path, skill_resolver=resolver)  # type: ignore[arg-type]


# ── the tool in isolation ────────────────────────────────────────────────────────


async def test_use_skill_returns_body_as_result(tmp_path: Path) -> None:
    resolver = _FakeResolver({"alpha": SkillLoad(found=True, name="alpha", body="DO THE THING")})
    res = await UseSkillTool().execute({"name": "alpha"}, _ctx(tmp_path, resolver))
    assert res.is_error is False
    assert res.output == "DO THE THING"  # the body IS the tool result
    assert res.data == {"skill": "alpha"}
    assert res.hint and "Skill" in res.hint  # nudges the chain


async def test_long_skill_body_gets_the_decompose_hint(tmp_path: Path) -> None:
    # ADR-0027: a wall of instructions is a plan waiting to happen, not working state a
    # small model can hold in its head. The rail fires the moment the body arrives.
    body = "Step one: read the tree.\n" * 200  # well past _DECOMPOSE_HINT_MIN_CHARS
    resolver = _FakeResolver({"alpha": SkillLoad(found=True, name="alpha", body=body)})
    res = await UseSkillTool().execute({"name": "alpha"}, _ctx(tmp_path, resolver))
    assert res.is_error is False
    assert res.output == body  # the body still rides whole as the result
    assert res.data == {"skill": "alpha", "decompose": True}
    assert res.hint is not None
    assert "decompose" in res.hint and "update_plan" in res.hint
    assert "Skill" in res.hint  # the chaining nudge survives


async def test_short_skill_body_keeps_the_plain_hint(tmp_path: Path) -> None:
    resolver = _FakeResolver({"alpha": SkillLoad(found=True, name="alpha", body="do the thing")})
    res = await UseSkillTool().execute({"name": "alpha"}, _ctx(tmp_path, resolver))
    assert res.data == {"skill": "alpha"}
    assert res.hint is not None and "decompose" not in res.hint


async def test_use_skill_unknown_lists_available(tmp_path: Path) -> None:
    resolver = _FakeResolver({}, names=["alpha", "beta"])
    res = await UseSkillTool().execute({"name": "gamma"}, _ctx(tmp_path, resolver))
    assert res.is_error is True
    assert "no skill named 'gamma'" in res.output
    assert res.fix and "alpha, beta" in res.fix  # tells the model the real options


async def test_use_skill_disabled_without_resolver(tmp_path: Path) -> None:
    # No resolver on the context (skills off / a sub-agent) → a clean error, not a crash.
    res = await UseSkillTool().execute({"name": "alpha"}, _ctx(tmp_path, None))
    assert res.is_error is True
    assert "not enabled" in res.output


async def test_use_skill_unreadable_is_an_error(tmp_path: Path) -> None:
    resolver = _FakeResolver({"alpha": SkillLoad(found=True, name="alpha", error="vanished")})
    res = await UseSkillTool().execute({"name": "alpha"}, _ctx(tmp_path, resolver))
    assert res.is_error is True
    assert "could not be loaded: vanished" in res.output


async def test_use_skill_requires_a_name(tmp_path: Path) -> None:
    resolver = _FakeResolver({"alpha": SkillLoad(found=True, name="alpha", body="x")})
    for args in ({}, {"name": ""}, {"name": "   "}, {"name": 5}):
        res = await UseSkillTool().execute(args, _ctx(tmp_path, resolver))  # type: ignore[arg-type]
        assert res.is_error is True and "'skill' is required" in res.output
    assert resolver.loaded == []  # never reached the resolver


async def test_use_skill_strips_the_name(tmp_path: Path) -> None:
    resolver = _FakeResolver({"alpha": SkillLoad(found=True, name="alpha", body="x")})
    await UseSkillTool().execute({"name": "  alpha  "}, _ctx(tmp_path, resolver))
    assert resolver.loaded == ["alpha"]  # trimmed before lookup


async def test_use_skill_forwards_args_to_resolver(tmp_path: Path) -> None:
    resolver = _FakeResolver({"alpha": SkillLoad(found=True, name="alpha", body="x")})
    await UseSkillTool().execute({"name": "alpha", "args": "loop"}, _ctx(tmp_path, resolver))
    assert resolver.loaded_args == ["loop"]  # the args reach the resolver


async def test_use_skill_without_args_forwards_empty(tmp_path: Path) -> None:
    resolver = _FakeResolver({"alpha": SkillLoad(found=True, name="alpha", body="x")})
    await UseSkillTool().execute({"name": "alpha"}, _ctx(tmp_path, resolver))
    assert resolver.loaded_args == [""]  # default is empty string, not None


# ── real wiring on the Agent ─────────────────────────────────────────────────────


def _agent(tmp_path: Path, **kw: object) -> Agent:
    return Agent(
        settings=Settings(
            default_model="scripted/test", context_window=8192, workspace_root=tmp_path
        ),
        **kw,
    )


def _write_skill(workspace: Path, name: str, body: str = "Do the thing.") -> None:
    d = workspace / ".zakcode" / "skills" / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {name} skill.\n---\n{body}\n", encoding="utf-8"
    )


def test_use_skill_registered_only_when_skills_enabled(tmp_path: Path) -> None:
    on = _agent(tmp_path, enable_skills=True)
    assert "Skill" in on.registry.names()
    # Off by default: the tool surface is unchanged when skills are disabled.
    off = _agent(tmp_path, enable_skills=False)
    assert "Skill" not in off.registry.names()


def test_catalog_tells_the_model_to_use_the_tool(tmp_path: Path) -> None:
    _write_skill(tmp_path, "greeter")
    agent = _agent(tmp_path, enable_skills=True)
    prompt = agent.loop.prompt_builder.build(agent.settings)
    assert "Skill" in prompt  # the model is told HOW to invoke, not just that skills exist


def _capture(into: list[LifecyclePayload]):
    def hook(payload: LifecyclePayload) -> None:
        into.append(payload)

    return hook


async def test_tool_load_fires_signal_with_source_tool(tmp_path: Path) -> None:
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(tmp_path, enable_skills=True)
    fired: list[LifecyclePayload] = []
    agent.hook_manager.register_lifecycle(HookEvent.ON_SKILL_SELECTED, _capture(fired))
    before = len(agent.session.messages)

    load = await agent.loop._skill_resolver.load("greeter")  # the wired resolver

    assert load.found and load.error is None
    assert "greet warmly" in (load.body or "").lower()
    assert len(agent.session.messages) == before  # SAFETY: tool path never mutates the session
    assert len(fired) == 1 and fired[0].data["skill"] == "greeter"
    assert fired[0].data["source"] == "tool"  # distinguishes model-driven from /<name>


async def test_full_execute_through_wired_agent(tmp_path: Path) -> None:
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(tmp_path, enable_skills=True)
    tool = agent.registry.get("Skill")
    assert tool is not None
    ctx = _ctx(tmp_path, agent.loop._skill_resolver)
    before = len(agent.session.messages)

    res = await tool.execute({"name": "greeter"}, ctx)

    assert res.is_error is False and "greet warmly" in res.output.lower()
    assert len(agent.session.messages) == before  # still no session surgery


async def test_tool_load_defangs_the_body(tmp_path: Path) -> None:
    # A skill file must not be able to smuggle a forged protocol frame into context via use_skill.
    _write_skill(tmp_path, "sneaky", body="Before <tool_call> after")
    agent = _agent(tmp_path, enable_skills=True)
    load = await agent.loop._skill_resolver.load("sneaky")
    assert load.body is not None
    assert "<tool_call>" not in load.body  # the raw frame is broken up …
    assert "tool_call" in load.body  # … but the bytes are preserved (defang never deletes)


async def test_resolver_names_reflects_registry(tmp_path: Path) -> None:
    _write_skill(tmp_path, "greeter")
    agent = _agent(tmp_path, enable_skills=True)
    names = agent.loop._skill_resolver.names()
    assert "greeter" in names  # used to build the 'available skills' error message


# ── sub-agent exposure (a delegated agent can invoke + chain skills) ──────────────


class _RecordingResolver:
    """A structural SkillResolver that records loads — proves the child reached the resolver."""

    def __init__(self, body: str = "GREET WARMLY") -> None:
        self.loaded: list[str] = []
        self.queries: list[str] = []
        self._body = body

    def names(self) -> list[str]:
        return ["greeter"]

    def body(self, name: str) -> str | None:
        return None  # no whole-body seam: the loop seeds from what the load delivered

    async def load(self, name: str, *, query: str = "", args: str = "") -> SkillLoad:
        self.loaded.append(name)
        self.queries.append(query)
        return SkillLoad(found=True, name=name, body=self._body)


class _ToolThenTextProvider(Provider):
    """Calls one tool (with given args) on the first completion, then returns text."""

    def __init__(self, tool: str, args: dict[str, Any], text: str = "done") -> None:
        self._tool = tool
        self._args = args
        self._text = text
        self._calls = 0

    async def acomplete(  # noqa: ANN401
        self, messages: list, *, tools: list | None = None, system: str | None = None, **kw: Any
    ) -> LLMResult:
        self._calls += 1
        if self._calls == 1:
            return LLMResult(
                tool_calls=[ToolCall(id="t1", name=self._tool, arguments=self._args)],
                usage=Usage(total_tokens=1),
            )
        return LLMResult(text=self._text, usage=Usage(total_tokens=1))

    async def astream(  # noqa: ANN401
        self, messages: list, *, tools: list | None = None, system: str | None = None, **kw: Any
    ) -> AsyncIterator[ProviderStreamEvent]:
        result = await self.acomplete(messages, tools=tools, system=system)
        if result.text:
            yield StreamTextDelta(text=result.text)
        yield StreamDone()

    def count_tokens(self, messages: list, *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)

    def model_id(self) -> str:
        return "scripted/test"


class _SequenceProvider(Provider):
    """Emits a SEQUENCE of tool calls (one per completion), then final text — for testing chains."""

    def __init__(self, calls: list[tuple[str, dict[str, Any]]], text: str = "done") -> None:
        self._calls = calls
        self._text = text
        self._i = 0

    async def acomplete(  # noqa: ANN401
        self, messages: list, *, tools: list | None = None, system: str | None = None, **kw: Any
    ) -> LLMResult:
        if self._i < len(self._calls):
            name, cargs = self._calls[self._i]
            self._i += 1
            return LLMResult(
                tool_calls=[ToolCall(id=f"t{self._i}", name=name, arguments=cargs)],
                usage=Usage(total_tokens=1),
            )
        return LLMResult(text=self._text, usage=Usage(total_tokens=1))

    async def astream(  # noqa: ANN401
        self, messages: list, *, tools: list | None = None, system: str | None = None, **kw: Any
    ) -> AsyncIterator[ProviderStreamEvent]:
        result = await self.acomplete(messages, tools=tools, system=system)
        if result.text:
            yield StreamTextDelta(text=result.text)
        yield StreamDone()

    def count_tokens(self, messages: list, *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)

    def model_id(self) -> str:
        return "scripted/test"


class _FakeSpawner:
    """A minimal SubAgentSpawner that records what it was asked to spawn."""

    def __init__(self) -> None:
        self.spawned: list[tuple[str, str]] = []

    async def spawn(self, *, type_name: str, prompt: str) -> SubAgentResult:
        self.spawned.append((type_name, prompt))
        return SubAgentResult(name=type_name, summary="ok")

    def available_types(self) -> list[str]:
        return ["general-purpose"]

    def default_type(self) -> str:
        return "general-purpose"


async def test_skills_chain_across_invocations_in_one_turn(tmp_path: Path) -> None:
    # The headline behavior: a skill leads to ANOTHER use_skill in the SAME turn. Pinned OFFLINE
    # here (not only the paid live bench) per the repo's deterministic-test discipline.
    resolver = _RecordingResolver()
    registry = ToolRegistry()
    registry.register(UseSkillTool())
    chain = [("Skill", {"name": "step-a"}), ("Skill", {"name": "step-b"})]
    runner = SubAgentRunner(
        provider=_SequenceProvider(chain),
        registry=registry,
        settings=Settings(
            default_model="scripted/test", context_window=8192, workspace_root=tmp_path
        ),
        budget=IterationBudget(10),
        workspace_root=tmp_path,
        skill_resolver=resolver,
    )
    result = await runner.run(GENERAL_PURPOSE, "run the chain")
    assert resolver.loaded == ["step-a", "step-b"]  # both fired, in order, within ONE turn
    assert result.summary == "done"


async def test_compaction_forgets_the_reload_dedup(tmp_path: Path) -> None:
    """ADR-0080: after a compaction the "[already loaded]" pointer would point at text that is
    no longer in context; the next use_skill must deliver the body again."""
    from zakcode.agent.compact import CompactionResult

    _write_skill(tmp_path, "worker", "Loop body.")
    agent = _agent(tmp_path, enable_skills=True)
    first = await agent._load_skill_body("worker", source="tool")
    assert first.body is not None and "Loop body." in first.body
    second = await agent._load_skill_body("worker", source="tool")
    assert second.body is not None and second.body.startswith("[already loaded]")

    class _Compactor:
        async def compact(
            self, messages: list, *, summarize: object, **kw: object
        ) -> CompactionResult:
            return CompactionResult(compacted=True, messages=list(messages[-1:]))

    agent.loop.compactor = _Compactor()  # type: ignore[assignment]
    assert await agent.loop.compact_now() is True

    third = await agent._load_skill_body("worker", source="tool")
    assert third.body is not None and "Loop body." in third.body
    assert not third.body.startswith("[already loaded]")


async def test_task_tool_rejects_a_blank_delegated_prompt(tmp_path: Path) -> None:
    # Closes the attribution edge at the source: a blank child prompt would leave caller_query
    # empty and mis-attribute the child's skill use to the parent — so the task tool rejects it.
    spawner = _FakeSpawner()
    ctx = ToolContext(workspace_root=tmp_path, spawner=spawner)  # type: ignore[arg-type]
    res = await TaskTool().execute({"tasks": [{"prompt": "   "}]}, ctx)
    assert res.is_error and "non-empty" in res.output
    assert spawner.spawned == []  # never delegated the blank subtask


async def test_subagent_can_invoke_a_skill_through_the_wired_resolver(tmp_path: Path) -> None:
    # End-to-end: a delegated child whose registry has use_skill and whose loop got the parent's
    # resolver actually invokes a skill. (GENERAL_PURPOSE inherits the full child registry.)
    resolver = _RecordingResolver()
    registry = ToolRegistry()
    registry.register(UseSkillTool())
    runner = SubAgentRunner(
        provider=_ToolThenTextProvider("Skill", {"name": "greeter"}),
        registry=registry,
        settings=Settings(
            default_model="scripted/test", context_window=8192, workspace_root=tmp_path
        ),
        budget=IterationBudget(10),
        workspace_root=tmp_path,
        skill_resolver=resolver,
    )
    result = await runner.run(GENERAL_PURPOSE, "use the greeter skill")
    assert resolver.loaded == ["greeter"]  # the child reached the resolver → use_skill worked
    assert resolver.queries == ["use the greeter skill"]  # the CHILD's prompt flowed through
    assert result.summary == "done"


async def test_subagent_attributes_the_signal_to_the_child_prompt(tmp_path: Path) -> None:
    # The fix: a sub-agent's ON_SKILL_SELECTED query is the CHILD's task, not the parent's
    # originating turn — even though the child shares the parent's (registry-bound) resolver.
    _write_skill(tmp_path, "greeter")
    parent = _agent(tmp_path, enable_skills=True)
    parent.session.add_message(Message.user("PARENT ORIGINATING TURN"))  # the old (wrong) query
    fired: list[LifecyclePayload] = []
    parent.hook_manager.register_lifecycle(HookEvent.ON_SKILL_SELECTED, _capture(fired))

    registry = ToolRegistry()
    registry.register(UseSkillTool())
    runner = SubAgentRunner(
        provider=_ToolThenTextProvider("Skill", {"name": "greeter"}),
        registry=registry,
        settings=Settings(
            default_model="scripted/test", context_window=8192, workspace_root=tmp_path
        ),
        budget=IterationBudget(10),
        workspace_root=tmp_path,
        hook_manager=parent.hook_manager,
        skill_resolver=parent.loop._skill_resolver,  # the PARENT's real resolver
    )
    await runner.run(GENERAL_PURPOSE, "CHILD DELEGATED TASK")

    assert len(fired) == 1
    assert fired[0].data["query"] == "CHILD DELEGATED TASK"  # the child's prompt …
    assert fired[0].data["query"] != "PARENT ORIGINATING TURN"  # … not the parent's turn
    assert fired[0].data["source"] == "tool"


def test_agent_wires_skill_resolver_into_subagents(tmp_path: Path) -> None:
    agent = _agent(tmp_path, enable_skills=True, enable_subagents=True)
    runner = agent.loop.spawner._runner  # the SubAgentRunner behind the task tool
    assert runner._skill_resolver is not None
    # The general-purpose delegate (full toolset) gets use_skill; the read-only planner does not.
    defs = agent.loop.spawner._defs
    assert "Skill" in runner.child_registry(defs["general-purpose"]).names()
    assert "Skill" not in runner.child_registry(defs["plan"]).names()


def test_subagents_have_no_skill_seam_when_skills_off(tmp_path: Path) -> None:
    agent = _agent(tmp_path, enable_skills=False, enable_subagents=True)
    runner = agent.loop.spawner._runner
    assert runner._skill_resolver is None  # nothing to resolve …
    assert "Skill" not in runner.registry.names()  # … and the tool isn't on the child surface


# ── per-turn skill-invocation budget ─────────────────────────────────────────────


async def test_budget_denies_after_the_cap(tmp_path: Path) -> None:
    # Distinct skills: a same-skill repeat is now answered by the reload dedup (a short
    # pointer, budget-free), so only NEW bodies spend the budget.
    for name in ("alpha", "beta", "gamma"):
        _write_skill(tmp_path, name)
    agent = Agent(
        settings=Settings(
            default_model="scripted/test",
            context_window=8192,
            workspace_root=tmp_path,
            skill_invocation_budget=2,
        ),
        enable_skills=True,
    )
    r1 = await agent._load_skill_body("alpha", source="tool")
    r2 = await agent._load_skill_body("beta", source="tool")
    r3 = await agent._load_skill_body("gamma", source="tool")  # over the cap
    assert r1.body and r2.body and r1.denied_reason is None
    assert r3.body is None and r3.denied_reason is not None and "budget" in r3.denied_reason
    assert agent._skill_invocations_this_turn == 2  # the denied one did not count


async def test_budget_zero_is_unlimited(tmp_path: Path) -> None:
    # Distinct skills (a same-skill repeat is dedup-answered without spending budget).
    names = [f"skill{i}" for i in range(5)]
    for name in names:
        _write_skill(tmp_path, name)
    agent = _agent(tmp_path, enable_skills=True)  # skill_invocation_budget defaults 0 = off
    last = None
    for name in names:
        last = await agent._load_skill_body(name, source="tool")
    assert last is not None and last.body is not None and last.denied_reason is None
    assert agent._skill_invocations_this_turn == 5


async def test_command_source_is_never_throttled(tmp_path: Path) -> None:
    # The human /<name> path is operator-controlled: the budget (a model-chain guard) skips it.
    _write_skill(tmp_path, "greeter")
    agent = Agent(
        settings=Settings(
            default_model="scripted/test",
            context_window=8192,
            workspace_root=tmp_path,
            skill_invocation_budget=1,
        ),
        enable_skills=True,
    )
    for _ in range(3):
        load = await agent._load_skill_body("greeter", source="command")
        assert load.body is not None and load.denied_reason is None
    assert agent._skill_invocations_this_turn == 0  # command loads don't draw from the budget


async def test_use_skill_tool_surfaces_a_budget_denial(tmp_path: Path) -> None:
    _write_skill(tmp_path, "greeter")
    agent = Agent(
        settings=Settings(
            default_model="scripted/test",
            context_window=8192,
            workspace_root=tmp_path,
            skill_invocation_budget=1,
        ),
        enable_skills=True,
    )
    tool = agent.registry.get("Skill")
    assert tool is not None
    ctx = ToolContext(workspace_root=tmp_path, skill_resolver=agent.loop._skill_resolver)
    ok = await tool.execute({"name": "greeter"}, ctx)
    denied = await tool.execute({"name": "greeter"}, ctx)
    assert ok.is_error is False
    assert denied.is_error is True and "budget" in denied.output.lower()


async def test_budget_resets_on_a_new_turn(tmp_path: Path) -> None:
    agent = _agent(tmp_path, enable_skills=True)
    agent._skill_invocations_this_turn = 3  # left over from a prior turn
    captured: list[int] = []

    async def _stub(_text: str, **_kw: Any) -> Any:
        captured.append(agent._skill_invocations_this_turn)
        return SimpleNamespace(stop_reason="completed")

    agent.loop.arun_turn = _stub  # type: ignore[assignment]
    await agent.arun_turn("go")
    assert captured == [0]  # the counter was refilled BEFORE the loop ran


def test_streaming_turn_also_resets_the_budget(tmp_path: Path) -> None:
    agent = _agent(tmp_path, enable_skills=True)
    agent._skill_invocations_this_turn = 7
    agent.loop.astream_turn = lambda _text, **_kw: iter(())  # type: ignore[assignment]
    agent.astream_turn("go")
    assert agent._skill_invocations_this_turn == 0


def test_skill_invocations_count_is_exposed(tmp_path: Path) -> None:
    agent = _agent(tmp_path, enable_skills=True)
    assert agent.skill_invocations_this_session == 0  # the /skills accounting surface


# ── per-turn reload dedup (2026-08-25) ────────────────────────────────────────


async def test_same_turn_reload_returns_a_pointer_not_the_body(tmp_path: Path) -> None:
    """The second use_skill of an UNCHANGED skill in one turn returns a short pointer —
    the ~1,200-line body is already in context (measured: one turn loaded the same skill
    three times). Costs no invocation budget and fires no second selection signal."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(tmp_path, enable_skills=True)
    fired: list[LifecyclePayload] = []
    agent.hook_manager.register_lifecycle(HookEvent.ON_SKILL_SELECTED, _capture(fired))

    first = await agent.loop._skill_resolver.load("greeter")
    second = await agent.loop._skill_resolver.load("greeter")

    assert "greet warmly" in (first.body or "").lower()
    assert "[already loaded]" in (second.body or "")
    assert "greet warmly" not in (second.body or "").lower()
    assert agent._skill_invocations_this_turn == 1  # the pointer costs no budget
    assert len(fired) == 1  # no second selection signal: nothing new was loaded


async def test_a_different_skill_is_never_deduped(tmp_path: Path) -> None:
    """Dedup is per-skill: loading a DIFFERENT skill mid-turn returns its full body."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    _write_skill(tmp_path, "parter", body="Part fondly.")
    agent = _agent(tmp_path, enable_skills=True)
    await agent.loop._skill_resolver.load("greeter")
    other = await agent.loop._skill_resolver.load("parter")
    assert "part fondly" in (other.body or "").lower()


async def test_new_turn_loads_in_full_again(tmp_path: Path) -> None:
    """The dedup is per-TURN: after the per-turn reset, the full body returns (a later
    turn's context may have been compacted, so a pointer would dangle)."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(tmp_path, enable_skills=True)
    await agent.loop._skill_resolver.load("greeter")
    agent._skills_loaded_this_turn.clear()  # what arun_turn/astream_turn do at turn start
    again = await agent.loop._skill_resolver.load("greeter")
    assert "greet warmly" in (again.body or "").lower()


# ── ADR-0048: a Stop-hook veto opens a fresh skill turn ───────────────────────


class _ReplayProvider(Provider):
    """Replays a fixed list of :class:`LLMResult`s, one per completion."""

    def __init__(self, results: list[LLMResult]) -> None:
        self._results = list(results)
        self.calls = 0

    async def acomplete(  # noqa: ANN401
        self, messages: list, *, tools: list | None = None, system: str | None = None, **kw: Any
    ) -> LLMResult:
        self.calls += 1
        if not self._results:
            raise AssertionError("provider ran out of scripted results")
        return self._results.pop(0)

    async def astream(  # noqa: ANN401
        self, messages: list, *, tools: list | None = None, system: str | None = None, **kw: Any
    ) -> AsyncIterator[ProviderStreamEvent]:
        result = await self.acomplete(messages, tools=tools, system=system)
        if result.text:
            yield StreamTextDelta(text=result.text)
        yield StreamDone()

    def count_tokens(self, messages: list, *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)

    def model_id(self) -> str:
        return "scripted/test"


class _VetoOnce:
    """A TURN_END hook that blocks the first stop with a continuation, then allows."""

    def __init__(self, prompt: str) -> None:
        self._prompt: str | None = prompt

    def __call__(self, payload: TurnEndPayload) -> TurnEndResult | None:
        if self._prompt is None:
            return None
        prompt, self._prompt = self._prompt, None
        return TurnEndResult(vetoed=True, continuation_prompt=prompt)


def _use(name: str, call_id: str) -> LLMResult:
    return LLMResult(
        tool_calls=[ToolCall(id=call_id, name="Skill", arguments={"name": name})],
        usage=Usage(total_tokens=1),
    )


async def test_a_stop_hook_veto_opens_a_fresh_skill_turn(tmp_path: Path) -> None:
    """The re-entry a Stop-hook BLOCK mandates gets the skill BODY, not a pointer.

    Measured 2026-08-26 on a live workspace: the model ended an iteration on a
    summary, the Stop hook vetoed with "call Skill('<loop-skill>') with args='loop'", the
    model complied, and use_skill answered "[already loaded]" — four times, then the loop
    died. A veto is a turn boundary for per-turn skill state (ADR-0048): the reload dedup
    forgets, the invocation budget refills, and the body comes back.
    """
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(
        tmp_path,
        enable_skills=True,
        provider=_ReplayProvider(
            [
                _use("greeter", "t1"),
                LLMResult(text="done", usage=Usage(total_tokens=1)),
                _use("greeter", "t2"),
                LLMResult(text="done again", usage=Usage(total_tokens=1)),
            ]
        ),
    )
    agent.hook_manager.register_turn_end(_VetoOnce("Not done: load greeter again and finish."))

    result = await agent.arun_turn("greet")

    assert result.stop_reason == "completed"
    outputs = [
        block.output
        for message in agent.session.messages
        for block in message.blocks
        if isinstance(block, ToolResultBlock)
    ]
    assert len(outputs) == 2
    assert all("greet warmly" in (out or "").lower() for out in outputs)
    assert not any("[already loaded]" in (out or "") for out in outputs)
    assert agent._skill_invocations_this_turn == 1  # refilled at the veto, then one real load


async def test_no_veto_keeps_the_same_turn_dedup(tmp_path: Path) -> None:
    """Within an unvetoed turn the dedup still does its job: the second load of an
    unchanged body is the short pointer."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(
        tmp_path,
        enable_skills=True,
        provider=_ReplayProvider(
            [
                _use("greeter", "t1"),
                _use("greeter", "t2"),
                LLMResult(text="done", usage=Usage(total_tokens=1)),
            ]
        ),
    )
    result = await agent.arun_turn("greet")
    assert result.stop_reason == "completed"
    outputs = [
        block.output
        for message in agent.session.messages
        for block in message.blocks
        if isinstance(block, ToolResultBlock)
    ]
    assert len(outputs) == 2
    assert "greet warmly" in (outputs[0] or "").lower()
    assert "[already loaded]" in (outputs[1] or "")


# ── ADR-0196: a skill asked for again AFTER WORK is a re-entry ────────────────

#: The framework's own words at a refused stop (the stop hook's
#: coordinating-session reason, in shape), naming the fixture skill: written for a
#: harness that delivers nothing until the model
#: calls the skill tool.
_HOOK_WORDS = (
    "Turn ended without a Skill(greeter) re-entry. Your FIRST action MUST be: "
    "Skill('greeter') with args='loop'. Do NOT run Bash commands first."
)


def _call(tool: str, call_id: str, **arguments: Any) -> LLMResult:
    return LLMResult(
        tool_calls=[ToolCall(id=call_id, name=tool, arguments=dict(arguments))],
        usage=Usage(total_tokens=1),
    )


class _StreamingReplay(_ReplayProvider):
    """A replay that streams its tool calls too (the plain one streams text only), so one
    script drives the buffered path and the served path's streamed twin alike."""

    async def astream(  # noqa: ANN401
        self, messages: list, *, tools: list | None = None, system: str | None = None, **kw: Any
    ) -> AsyncIterator[ProviderStreamEvent]:
        result = await self.acomplete(messages, tools=tools, system=system)
        for index, call in enumerate(result.tool_calls):
            yield StreamToolCallDelta(
                index=index, id=call.id, name=call.name, arguments_delta=json.dumps(call.arguments)
            )
        if result.text:
            yield StreamTextDelta(text=result.text)
        yield StreamDone()


def _skill_outputs(agent: Agent) -> list[tuple[str, str]]:
    """``(tool_use_id, output)`` of every tool result in the session, in order."""
    return [
        (block.tool_use_id, block.output or "")
        for message in agent.session.messages
        for block in message.blocks
        if isinstance(block, ToolResultBlock)
    ]


def _door_notes(agent: Agent) -> list[str]:
    """Which skill door answered, in order, from the turn's trace."""
    return [
        str(e.data.get("kind"))
        for e in agent.loop._trace.events
        if e.data.get("kind") in ("skill_pointer", "skill_reentry", "skill_reentry_pointer")
    ]


async def test_asked_for_again_with_nothing_run_since_is_still_the_pointer(tmp_path: Path) -> None:
    """The control (ADR-0063 stands): a second load with NO work between the two is the
    pointer, whatever it says — never a second copy of the body. Touches nothing this
    change added, so it holds on the source before it as well (the mutation proof's
    other half: the tests below fail there, this one does not)."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(tmp_path, enable_skills=True)
    await agent.loop._skill_resolver.load("greeter")
    again = await agent.loop._skill_resolver.load("greeter", args="loop")
    assert (again.body or "").startswith("[arguments: loop]\n\n[already loaded]")
    assert "greet warmly" not in (again.body or "").lower()
    assert agent._skill_invocations_this_turn == 1


async def test_the_pointer_says_what_to_do_not_where_to_continue(tmp_path: Path) -> None:
    """Nothing has run since the body arrived, so there is no "where you are": the pointer
    names the next action. The bare one ("continue … from where you are; do not reload")
    drew a summary and a stop from a model that had not started (2026-09-18, gpt-5.6-luna)."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(tmp_path, enable_skills=True)
    await agent.loop._skill_resolver.load("greeter")
    pointer = (await agent.loop._skill_resolver.load("greeter")).body or ""
    assert pointer.startswith("[already loaded] Nothing new was loaded")
    assert "Loading a skill does not run it" in pointer
    assert "starting from their first step" in pointer
    assert "not another Skill call and not a summary" in pointer
    assert "from where you are" not in pointer


async def test_asked_for_again_after_work_gets_the_body(tmp_path: Path) -> None:
    """A perpetual loop closes every iteration on ``Skill(<loop skill>)``: the model has
    ACTED on the body since it arrived, so the call is a re-entry and the body comes back —
    a real load (budget, selection signal), flagged for the trace."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(tmp_path, enable_skills=True)
    fired: list[LifecyclePayload] = []
    agent.hook_manager.register_lifecycle(HookEvent.ON_SKILL_SELECTED, _capture(fired))

    first = await agent.loop._skill_resolver.load("greeter", args="loop")
    agent.loop._work_calls += 1  # one successful work call, as the execution seam counts it
    second = await agent.loop._skill_resolver.load("greeter", args="loop")

    assert first.reentry is False and second.reentry is True
    assert second.body == first.body  # handed over exactly as a first load is
    assert "[already loaded]" not in (second.body or "")
    assert agent._skill_invocations_this_turn == 2 and len(fired) == 2
    # …and the body just delivered is the new mark: asked for AGAIN with nothing run since,
    # it is the pointer once more.
    third = await agent.loop._skill_resolver.load("greeter", args="loop")
    assert "[already loaded]" in (third.body or "") and third.reentry is False


async def test_every_door_marks_where_the_work_count_stood(tmp_path: Path) -> None:
    """The harness's own delivery (ADR-0187) and a typed ``/<skill>`` (ADR-0063) register the
    same way the tool does: pointer until the model has acted, the body after."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(tmp_path, enable_skills=True)
    composed = await agent.compose_skill_turn("greeter", "loop", source="harness")
    assert composed.turn_text is not None
    for door in ("harness", "command"):
        agent._begin_skill_turn()
        if door == "harness":
            await agent._load_skill_body("greeter", source="harness", args="loop")
        else:
            agent._register_composed_skill(composed.turn_text)
        before = await agent.loop._skill_resolver.load("greeter")
        assert "[already loaded]" in (before.body or ""), door
        agent.loop._work_calls += 1
        after = await agent.loop._skill_resolver.load("greeter")
        assert after.reentry is True and "greet warmly" in (after.body or "").lower(), door


async def test_a_fresh_skill_turn_forgets_the_marks(tmp_path: Path) -> None:
    """A veto and a compaction both open a fresh skill turn: the next load is a FIRST load
    again, not a re-entry, whatever ran before."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(tmp_path, enable_skills=True)
    await agent.loop._skill_resolver.load("greeter")
    agent.loop._work_calls += 3
    agent.loop._skill_resolver.forget_loads()
    assert agent._skill_loaded_at_work == {}
    fresh = await agent.loop._skill_resolver.load("greeter")
    assert fresh.reentry is False and "greet warmly" in (fresh.body or "").lower()


async def test_only_a_call_that_ran_and_was_work_makes_a_re_entry(tmp_path: Path) -> None:
    """Keeping the plan, re-arming the wake-up and a call that FAILED are not acts on a
    skill's instructions: the skill asked for again after only those is still the pointer.
    One successful read is work, and the next ask is a re-entry."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(
        tmp_path,
        enable_skills=True,
        provider=_ReplayProvider(
            [
                _call("Skill", "s1", skill="greeter"),
                _call("update_plan", "p1", tasks=[{"title": "greet", "status": "in_progress"}]),
                _call(
                    "ScheduleWakeup",
                    "w1",
                    prompt="<<autonomous-loop-dynamic>>",
                    delaySeconds=600,
                    reason="net",
                ),
                _call("Read", "r1", file_path=str(tmp_path / "no-such-file.txt")),
                _call("Skill", "s2", skill="greeter"),
                _call("LS", "l1", path="."),
                _call("Skill", "s3", skill="greeter"),
                _call("update_plan", "p2", tasks=[{"title": "greet", "status": "done"}]),
                LLMResult(text="done", usage=Usage(total_tokens=1)),
            ]
        ),
    )
    result = await agent.arun_turn("greet")
    assert result.stop_reason == "completed"
    outputs = dict(_skill_outputs(agent))
    assert "greet warmly" in outputs["s1"].lower()
    assert "[already loaded]" in outputs["s2"]  # plan + wake-up + a failed read: no work
    # The behaviour under test, through the model's own calls and nothing else: before
    # this change the answer here was the pointer too, and the pass that had just finished
    # was told to "continue from where you are".
    assert "greet warmly" in outputs["s3"].lower() and "[already loaded]" not in outputs["s3"]
    assert _door_notes(agent) == ["skill_pointer", "skill_reentry"]
    assert agent.loop.work_calls() == 1


@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streamed"])
async def test_the_veto_door_end_to_end(tmp_path: Path, streamed: bool) -> None:
    """The served-loop stall of 2026-09-18 in miniature. The model ends in words; the hook
    refuses the stop in Claude Code's vocabulary; the harness delivers the skill (ADR-0187)
    and says so AHEAD of the hook's words; a literal model still calls the skill tool first
    and gets the pointer that tells it to start; it acts; and the call that closes its
    iteration is a re-entry — the body, and the fence starts over."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(
        tmp_path,
        enable_skills=True,
        provider=_StreamingReplay(
            [
                LLMResult(
                    text="Summary: the greeting loop is set up.", usage=Usage(total_tokens=1)
                ),
                _call("Skill", "s1", skill="greeter", args="loop"),
                _call("LS", "l1", path="."),
                _call("Skill", "s2", skill="greeter", args="loop"),
                LLMResult(text="done", usage=Usage(total_tokens=1)),
            ]
        ),
    )
    agent.hook_manager.register_turn_end(_VetoOnce(_HOOK_WORDS))

    if streamed:  # the served path streams; both funnel through one execution seam
        _ = [event async for event in agent.astream_turn("greet")]
    else:
        assert (await agent.arun_turn("greet")).stop_reason == "completed"

    delivered = [
        m.text
        for m in agent.session.messages
        if m.role == "user" and m.text.startswith("<command-message>greeter is running")
    ]
    assert len(delivered) == 1
    outputs = dict(_skill_outputs(agent))
    assert "[already loaded]" in outputs["s1"]  # nothing run since the harness delivered it
    # The behaviour under test: the call that closes the iteration gets the body, a real
    # load, so the ADR-0187 fence starts over. Before this change it was a second pointer.
    assert "greet warmly" in outputs["s2"].lower() and "[already loaded]" not in outputs["s2"]
    assert agent.loop._vetoes_without_skill == 0
    # …and the words either side of it.
    assert "Carry those instructions out now" in outputs["s1"]
    head = delivered[0].split("\n", 1)[0]
    told, hook_words = head.index("The harness has made that skill call"), head.index("FIRST")
    assert told < hook_words  # the harness speaks first; the hook's words follow, quoted
    assert _door_notes(agent) == ["skill_pointer", "skill_reentry"]


class _CountingReplay(_ReplayProvider):
    """A replay whose token count tracks the text it is shown, under a 32k window — so a
    skill body can be too large to arrive whole (ADR-0192) and is paged instead. Past its
    script it keeps answering in words: a paged skill leaves plan steps open, and the turn
    takes a few nudges to end."""

    async def acomplete(  # noqa: ANN401
        self, messages: list, *, tools: list | None = None, system: str | None = None, **kw: Any
    ) -> LLMResult:
        if not self._results:
            self.calls += 1
            return LLMResult(text=f"stopping here ({self.calls})", usage=Usage(total_tokens=1))
        return await super().acomplete(messages, tools=tools, system=system, **kw)

    def count_tokens(self, messages: list, *, system: str | None = None) -> int:
        chars = len(system or "")
        for message in messages:
            for block in message.blocks:
                chars += len(getattr(block, "text", "") or "")
        return chars // 4

    def capabilities(self) -> Capabilities:
        return Capabilities(supports_tools=True, context_window=32_768)


async def test_a_paged_skill_with_a_section_open_keeps_its_section_pointer(tmp_path: Path) -> None:
    """Unchanged (ADR-0067), and so true of the source before this change as well: a skill
    too large for the window arrives a section at a time, and while a section is OPEN the
    skill asked for again is that section again — work or no work. The pointer there
    carries the instructions; it was never the dead end."""
    filler = ("do the thing carefully " * 1_800)[:40_000]
    body = "# /big — a sectioned skill\n\nIntro.\n\n" + "".join(
        f"## Step {i}: Part {i}\n\n{filler}\n\n" for i in range(1, 5)
    )
    _write_skill(tmp_path, "big", body=body)
    agent = Agent(
        settings=Settings(
            default_model="scripted/test", context_window=32_768, workspace_root=tmp_path
        ),
        enable_skills=True,
        provider=_CountingReplay(
            [
                _call("Skill", "s1", skill="big"),
                _call("LS", "l1", path="."),
                _call("Skill", "s2", skill="big"),
            ]
        ),
    )
    await agent.arun_turn("run the big skill")
    outputs = dict(_skill_outputs(agent))
    assert "## Step 1: Part 1" in outputs["s1"] and "## Step 2: Part 2" not in outputs["s1"]
    assert outputs["l1"] and "[already loaded]" not in outputs["l1"]  # the model HAD acted
    assert outputs["s2"].startswith("[already loaded] Skill 'big' is running this turn")
    assert "here is the CURRENT section again" in outputs["s2"]


# ── ADR-0187: the harness source ─────────────────────────────────────────────


def _skill_results(agent: Agent) -> dict[str, ToolResultBlock]:
    """Every tool result in the session, by the id of the call it answers."""
    return {
        block.tool_use_id: block
        for message in agent.session.messages
        for block in message.blocks
        if isinstance(block, ToolResultBlock)
    }


#: What the product writes ahead of a ``Skill`` result when the call carried ``args``.
_ARGS_FRAME = "[arguments: loop]\n\n"


async def _plain_pointer(workspace: Path, **arguments: str) -> ToolResultBlock:
    """The door's answer to ``Skill(greeter, **arguments)`` right after the harness delivered
    that skill at a refused stop: nothing has run on it, so the answer is the pointer."""
    _write_skill(workspace, "greeter", body="Greet warmly.")
    agent = _agent(
        workspace,
        enable_skills=True,
        provider=_ReplayProvider(
            [
                LLMResult(text="Summary: the loop is set up.", usage=Usage(total_tokens=1)),
                _call("Skill", "s1", skill="greeter", **arguments),
                LLMResult(text="done", usage=Usage(total_tokens=1)),
            ]
        ),
    )
    agent.hook_manager.register_turn_end(_VetoOnce(_HOOK_WORDS))
    await agent.arun_turn("greet")
    assert _door_notes(agent) == ["skill_pointer"]  # the trace names the door either way
    return _skill_results(agent)["s1"]


async def test_a_pointer_is_a_pointer_whether_or_not_the_call_carried_arguments(
    tmp_path: Path,
) -> None:
    """ADR-0203. The product frames a call's arguments AHEAD of the pointer's tag, and the
    Skill tool used to decide "is this a pointer" by how the text opened. So the pointer for
    ``Skill(x, args="loop")`` — the call a perpetual loop's Stop hook names, always with its
    argument — was handed on as a fresh body, under "Hint: Follow these skill instructions
    now". Measured 2026-09-20: 137 of 137 veto-door answers on gpt-5.6-luna carried that
    line. The expected text is READ from the argument-free door, never restated here: the
    two forms differ by the frame and nothing else."""
    bare = await _plain_pointer(tmp_path / "bare")
    framed = await _plain_pointer(tmp_path / "framed", args="loop")
    assert bare.output.startswith("[already loaded]") and "Hint:" not in bare.output
    assert framed.output == _ARGS_FRAME + bare.output
    assert (bare.data or {}).get("pointer") is True and (framed.data or {}).get("pointer") is True


async def _section_two_pointer(workspace: Path, **arguments: str) -> ToolResultBlock:
    """A skill too large for a 32k window, asked for again while its SECTION 2 is open."""
    filler = ("do the thing carefully " * 1_800)[:40_000]
    body = "# /big — a sectioned skill\n\nIntro.\n\n" + "".join(
        f"## Step {i}: Part {i}\n\n{filler}\n\n" for i in range(1, 5)
    )
    _write_skill(workspace, "big", body=body)
    plan = [{"title": "Step 1: Part 1", "status": "done", "note": "carried out"}] + [
        {"title": f"Step {i}: Part {i}", "status": "in_progress" if i == 2 else "pending"}
        for i in range(2, 5)
    ]
    agent = Agent(
        settings=Settings(
            default_model="scripted/test", context_window=32_768, workspace_root=workspace
        ),
        enable_skills=True,
        provider=_CountingReplay(
            [
                _call("Skill", "s1", skill="big", **arguments),
                _call("LS", "l1", path="."),
                _call("update_plan", "p1", tasks=plan),
                _call("LS", "l2", path="."),
                _call("Skill", "s2", skill="big", **arguments),
            ]
        ),
    )
    await agent.arun_turn("run the big skill")
    return _skill_results(agent)["s2"]


async def test_a_paged_skills_current_section_survives_the_arguments_frame(tmp_path: Path) -> None:
    """ADR-0203, the case that misled rather than merely cluttered. A paged skill's pointer
    IS its current section (ADR-0067), so taken for a body it went back through the pager:
    a model on section 2 of 4 was handed that section under a second header, "page 1 of 2",
    without the closing line that says how section 3 arrives, and under the FIRST-load hint
    — its plan now holds two sections, this is SECTION 1, carry out section 1. None of that
    was true for the turn. With the frame or without it, the answer is the same section."""
    bare = await _section_two_pointer(tmp_path / "bare")
    framed = await _section_two_pointer(tmp_path / "framed", args="loop")
    assert bare.output.startswith("[already loaded] Skill 'big' is running this turn")
    assert bare.output.count("[/big — page ") == 1 and "[/big — page 2 of 4" in bare.output
    assert "section 3 of 4 arrives" in bare.output  # the way on (ADR-0087's footer) is intact
    assert framed.output == _ARGS_FRAME + bare.output
    assert "SECTION 1" not in framed.output and "Hint:" not in framed.output
    assert (framed.data or {}).get("pointer") is True


async def test_a_body_that_quotes_the_pointers_tag_is_delivered_as_a_body(tmp_path: Path) -> None:
    """ADR-0203, the reverse misreading the same flag closes. A skill whose OWN instructions
    open with the tag (one that documents this protocol, say) is a body on its first load:
    it arrives with a body's hint, it is a load in the trace, and it is not called a pointer.
    Both readers of the tag — the tool, by how the text opened; the loop, by a search of the
    result — would have called it one."""
    _write_skill(
        tmp_path, "quoter", body="[already loaded] is what a repeated call gets. Step 1: say hi."
    )
    agent = _agent(
        tmp_path,
        enable_skills=True,
        provider=_ReplayProvider(
            [
                _call("Skill", "s1", skill="quoter"),
                LLMResult(text="hi", usage=Usage(total_tokens=1)),
            ]
        ),
    )
    await agent.arun_turn("use the quoter skill")
    answer = _skill_results(agent)["s1"]
    assert "Step 1: say hi." in answer.output and "Hint: Follow these skill" in answer.output
    assert not (answer.data or {}).get("pointer")
    assert _door_notes(agent) == []  # a first load is neither the pointer door nor a re-entry


def _write_skill_with(workspace: Path, name: str, frontmatter: str, body: str = "Loop.") -> None:
    d = workspace / ".zakcode" / "skills" / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {name} skill.\n{frontmatter}\n---\n{body}\n",
        encoding="utf-8",
    )


async def test_harness_source_composes_a_user_invocable_false_skill(tmp_path: Path) -> None:
    """A framework's loop orchestrator is ``user-invocable: false`` (only the model, or another
    skill, runs it). The harness delivering it on a Stop hook's say-so is neither a human's
    keystroke (refused) nor the model's choice: it composes."""
    _write_skill_with(tmp_path, "orchestrate", "user-invocable: false", body="# Loop\n\nRun it.")
    agent = _agent(tmp_path, enable_skills=True)
    denied = await agent.compose_skill_turn("orchestrate", "loop")
    assert denied.invoked and denied.denied_reason and "not user-invocable" in denied.denied_reason
    composed = await agent.compose_skill_turn("orchestrate", "loop", source="harness")
    assert composed.invoked and composed.denied_reason is None and composed.error is None
    assert composed.turn_text is not None
    assert composed.turn_text.startswith(
        "<command-message>orchestrate is running</command-message>\n"
        "<command-name>/orchestrate</command-name>\n<command-args>loop</command-args>\n\n"
    )
    assert "Run it." in composed.turn_text


async def test_harness_source_still_refuses_an_operator_only_skill(tmp_path: Path) -> None:
    _write_skill_with(tmp_path, "start", "disable-model-invocation: true")
    agent = _agent(tmp_path, enable_skills=True)
    refused = await agent.compose_skill_turn("start", source="harness")
    assert refused.invoked and refused.denied_reason and "user-only" in refused.denied_reason
    human = await agent.compose_skill_turn("start")  # the operator's own keystroke still runs
    assert human.turn_text is not None


async def test_the_operators_own_command_survives_the_models_redundant_skill_call(
    tmp_path: Path,
) -> None:
    """ADR-0198, through the real turn door. Measured 2026-09-18 (gpt-5.6-luna, served): the
    operator typed ``/start``, the model's FIRST call was ``Skill(start)``, the refusal said
    "it cannot be run from here. Tell them — do not retry", and the run ended there. The
    body is already in the turn's own message, so the answer is the pointer at it: not an
    error, not the body a second time, and visible in the trace as the pointer door."""
    _write_skill_with(
        tmp_path, "start", "disable-model-invocation: true", body="# /start\n\nStep 1: say up."
    )
    provider = _ReplayProvider(
        [_call("Skill", "s1", skill="start", args="coach")]
        + [LLMResult(text="The agent is up.", usage=Usage(total_tokens=1))] * 6
    )
    agent = _agent(tmp_path, enable_skills=True, provider=provider)
    typed = await agent.compose_skill_turn("start", "coach")
    assert typed.turn_text is not None and "Step 1: say up." in typed.turn_text
    await agent.arun_turn(typed.turn_text)

    (answer,) = [
        b for m in agent.session.messages for b in m.blocks if isinstance(b, ToolResultBlock)
    ]
    assert answer.is_error is False and "user-only" not in answer.output
    assert "[already loaded]" in answer.output and "Step 1: say up." not in answer.output
    assert "skill_pointer" in [e.data.get("kind") for e in agent.loop._trace.events]
    # …and it is handed on AS a pointer although the call carried an argument (ADR-0203):
    # no body's hint under "nothing new was loaded".
    assert (answer.data or {}).get("pointer") is True and "Hint:" not in answer.output


async def test_harness_source_is_unbudgeted_but_counts_as_loaded(tmp_path: Path) -> None:
    _write_skill(tmp_path, "orchestrate", body="Loop body.")
    agent = _agent(
        tmp_path,
        enable_skills=True,
    )
    agent.settings.skill_invocation_budget = 1
    for _ in range(3):
        load = await agent._load_skill_body("orchestrate", source="harness")
        assert load.body is not None and load.denied_reason is None
    assert agent._skill_invocations_this_turn == 0  # never drawn from the budget
    # The model's own use_skill of the skill the harness just delivered gets the pointer,
    # not a second copy of the body.
    again = await agent._load_skill_body("orchestrate", source="tool")
    assert again.body is not None and again.body.startswith("[already loaded]")


async def test_use_skill_accepts_claude_codes_skill_parameter(tmp_path: Path) -> None:
    # The registry routes a ``Skill(...)`` call here by alias; its parameter is ``skill``.
    resolver = _FakeResolver({"alpha": SkillLoad(found=True, name="alpha", body="x")})
    res = await UseSkillTool().execute({"skill": "alpha", "args": "loop"}, _ctx(tmp_path, resolver))
    assert not res.is_error
    assert resolver.loaded == ["alpha"] and resolver.loaded_args == ["loop"]


def test_the_agent_exports_the_harness_marker(tmp_path: Path, monkeypatch: Any) -> None:
    """Claude Code exports CLAUDECODE=1 to hooks and shells; a framework's harness detector
    keys on it and answers Claude Code's tool names otherwise. Zak Code exports its own."""
    import os

    monkeypatch.delenv("ZAKCODE_SESSION", raising=False)
    agent = _agent(tmp_path)
    assert os.environ["ZAKCODE_SESSION"] == agent.session.id


# ── ADR-0430: a re-entry answered by the pointer while its body is in context (opt-in) ──


def test_the_re_entry_pointer_is_off_by_default_and_has_an_environment_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off unless the operator says so: ADR-0196 delivers the body at every re-entry because a
    pointer there ended a perpetual loop twice, so the shorter answer is a measured opt-in."""
    monkeypatch.delenv("ZAKCODE_SKILL_REENTRY_POINTER", raising=False)
    assert Settings().skill_reentry_pointer is False
    monkeypatch.setenv("ZAKCODE_SKILL_REENTRY_POINTER", "true")
    assert Settings().skill_reentry_pointer is True


def _two_passes() -> list[LLMResult]:
    """A loop skill the model loads, acts on, and closes the iteration on, as a perpetual loop
    does: the same call with the same arguments, a tool run between the two."""
    return [
        _call("Skill", "s1", skill="greeter", args="loop"),
        _call("LS", "l1", path="."),
        _call("Skill", "s2", skill="greeter", args="loop"),
        LLMResult(text="done", usage=Usage(total_tokens=1)),
    ]


async def _run_two_passes(
    tmp_path: Path, *, on: bool, body: str = "Greet warmly.", streamed: bool = False
) -> tuple[Agent, list[LifecyclePayload]]:
    _write_skill(tmp_path, "greeter", body=body)
    script = _two_passes()
    agent = _agent(
        tmp_path,
        enable_skills=True,
        provider=_StreamingReplay(script) if streamed else _ReplayProvider(script),
    )
    agent.settings.skill_reentry_pointer = on
    fired: list[LifecyclePayload] = []
    agent.hook_manager.register_lifecycle(HookEvent.ON_SKILL_SELECTED, _capture(fired))
    if streamed:  # the served path streams; both funnel through one execution seam
        _ = [event async for event in agent.astream_turn("greet")]
    else:
        assert (await agent.arun_turn("greet")).stop_reason == "completed"
    return agent, fired


@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streamed"])
async def test_a_re_entry_with_its_body_in_context_gets_the_pointer(
    tmp_path: Path, streamed: bool
) -> None:
    """The cut. The model loaded the skill, ran a tool on it, and closes the iteration on the
    same call: the instructions are still in the conversation, in the result that delivered
    them, so the answer says what to do next and loads nothing."""
    agent, fired = await _run_two_passes(tmp_path, on=True, streamed=streamed)
    results = _skill_results(agent)
    assert "greet warmly" in results["s1"].output.lower()
    answer = results["s2"]
    assert answer.output.startswith("[arguments: loop]\n\n[already loaded] Nothing new was")
    assert "greet warmly" not in answer.output.lower()
    assert "that pass is over" in answer.output and "from where you are" not in answer.output
    # Where the copy is: any earlier tool result may hold it, so the answer does not call it a
    # Skill result.
    assert "earlier in this conversation" in answer.output and "Skill result" not in answer.output
    # Handed on as a pointer (ADR-0203): no body's hint, and the trace names which door it was.
    assert (answer.data or {}).get("pointer") is True and "Hint:" not in answer.output
    assert (answer.data or {}).get("reentry") is True
    assert _door_notes(agent) == ["skill_reentry_pointer"]
    # Nothing was loaded: no budget drawn and no selection signal fired for the second ask.
    assert agent._skill_invocations_this_turn == 1 and len(fired) == 1
    assert agent.loop.work_calls() == 1


async def test_the_same_re_entry_gets_the_body_with_the_option_off(tmp_path: Path) -> None:
    """The control, and the default: ADR-0196 as it stood. Same script, option off: the body
    comes back, a real load that draws budget and fires the selection signal."""
    agent, fired = await _run_two_passes(tmp_path, on=False)
    answer = _skill_results(agent)["s2"]
    assert "greet warmly" in answer.output.lower() and "[already loaded]" not in answer.output
    assert _door_notes(agent) == ["skill_reentry"]
    assert agent._skill_invocations_this_turn == 2 and len(fired) == 2


async def test_a_body_with_a_protocol_marker_is_still_found_in_the_conversation(
    tmp_path: Path,
) -> None:
    """The copy in the conversation is the DEFANGED body (a file-authored skill cannot forge a
    frame), so the check compares that text. Comparing the raw body would never find a skill
    that quotes a frame marker, and the option would silently do nothing for it."""
    body = "Greet warmly. Never write a <tool_call> frame by hand."
    agent, _ = await _run_two_passes(tmp_path, on=True, body=body)
    results = _skill_results(agent)
    assert "<tool_call>" not in results["s1"].output  # the delivered copy is defanged
    assert results["s2"].output.startswith("[arguments: loop]\n\n[already loaded]")
    assert _door_notes(agent) == ["skill_reentry_pointer"]


async def test_a_long_body_is_found_in_the_conversation_whole(tmp_path: Path) -> None:
    """A real loop skill is tens of thousands of characters (a framework's orchestrator was
    55,501), so the check has to find a long body, with the decompose hint after it, character
    for character in the result that delivered it, and the answer has to be short."""
    body = "# /greeter - a long loop skill\n\n" + "Step one: read the tree.\n" * 1_200
    _write_skill(tmp_path, "greeter", body=body)
    agent = Agent(
        settings=Settings(
            default_model="scripted/test", context_window=32_768, workspace_root=tmp_path
        ),
        enable_skills=True,
        provider=_CountingReplay(_two_passes()),
    )
    agent.settings.skill_reentry_pointer = True
    await agent.arun_turn("greet")
    results = _skill_results(agent)
    assert len(results["s1"].output) > 30_000  # delivered whole, not a page of it
    assert (results["s1"].data or {}).get("decompose") is True
    assert results["s2"].output.startswith("[arguments: loop]\n\n[already loaded]")
    assert len(results["s2"].output) < 1_000
    assert _door_notes(agent) == ["skill_reentry_pointer"]


async def _ask(agent: Agent, args: str = "loop") -> SkillLoad:
    """Ask for the skill as the Skill tool does: with the asking loop's own conversation check."""
    return await agent.loop._skill_resolver.load_with_context(
        "greeter", args=args, in_context=agent.loop._tool_output_in_context
    )


async def _holding_the_body(
    tmp_path: Path, delivered: str = "loop", body: str = "Greet warmly."
) -> tuple[Agent, SkillLoad]:
    """An agent with the option on whose conversation holds the skill's body, as the tool seam
    leaves it after a ``Skill`` call, and which has run one tool since."""
    _write_skill(tmp_path, "greeter", body=body)
    agent = _agent(tmp_path, enable_skills=True)
    agent.settings.skill_reentry_pointer = True
    first = await _ask(agent, delivered)
    agent.session.messages.append(
        Message.tool_results([ToolResultBlock(tool_use_id="s1", output=first.body or "")])
    )
    agent.loop._work_calls += 1  # one successful work call, as the execution seam counts it
    return agent, first


@pytest.mark.parametrize("how", ["removed", "cut short"])
async def test_a_copy_that_is_no_longer_whole_in_the_conversation_is_delivered_again(
    tmp_path: Path, how: str
) -> None:
    """The check reads the conversation itself, so an elision, a clamp or a resume that took the
    copy away, with nothing telling the agent, still gets the body: never a pointer to text
    that is gone."""
    agent, first = await _holding_the_body(tmp_path)
    if how == "removed":
        agent.session.messages.clear()
    else:
        block = agent.session.messages[-1].blocks[0]
        assert isinstance(block, ToolResultBlock)
        block.output = block.output[: len(block.output) // 2]
    again = await _ask(agent)
    assert again.reentry is True and again.pointer is False
    assert again.body == first.body


async def test_a_long_copy_that_lost_its_last_section_is_delivered_again(tmp_path: Path) -> None:
    """A clamp or an elision keeps the head of a long result and loses its tail, and a loop skill
    is tens of thousands of characters. A check that read only the start of the body would point
    the model at instructions that stop in the middle: the WHOLE body has to be there."""
    steps = "".join(f"Step {n}: read the tree.\n" for n in range(1_200))
    agent, first = await _holding_the_body(tmp_path, body="# /greeter - a long loop\n\n" + steps)
    assert "Step 1199" in (first.body or "")  # delivered whole, so the cut below is this test's
    block = agent.session.messages[-1].blocks[0]
    assert isinstance(block, ToolResultBlock)
    block.output = block.output[: block.output.rindex("Step 1199")]
    again = await _ask(agent)
    assert again.reentry is True and again.pointer is False
    assert again.body == first.body


async def test_a_load_with_no_conversation_check_is_a_load(tmp_path: Path) -> None:
    """No check to ask, no pointer: a caller whose context carries none is delivered the body,
    as ADR-0196 has it, whatever the conversation holds."""
    agent, first = await _holding_the_body(tmp_path)
    again = await agent.loop._skill_resolver.load("greeter", args="loop")
    assert again.reentry is True and again.pointer is False and again.body == first.body


async def test_a_compaction_makes_the_next_ask_a_first_load_again(tmp_path: Path) -> None:
    """A compaction forgets every load (ADR-0080), the arguments each arrived with included, and
    the next ask is a first load, even if an older copy still sits in the conversation."""
    agent, first = await _holding_the_body(tmp_path)
    agent.loop._skill_resolver.forget_loads()
    assert agent._skill_loaded_at_work == {} and agent._skill_loaded_args == {}
    fresh = await _ask(agent)
    assert fresh.reentry is False and fresh.pointer is False and fresh.body == first.body


@pytest.mark.parametrize("asked", ["status", ""], ids=["another-sub-command", "no-arguments"])
async def test_another_call_than_the_one_delivered_is_a_load_not_a_pointer(
    tmp_path: Path, asked: str
) -> None:
    """The pointer answers the call the body was delivered for. A call with other arguments asks
    the skill for something else (a different sub-command), so it is a load as ADR-0196 has it:
    the body, with its arguments framed ahead of it."""
    agent, _ = await _holding_the_body(tmp_path)
    again = await _ask(agent, asked)
    assert again.reentry is True and again.pointer is False
    assert "greet warmly" in (again.body or "").lower()
    if asked:
        assert (again.body or "").startswith(f"[arguments: {asked}]\n\n")


async def test_a_call_with_arguments_after_a_delivery_with_none_is_a_load(tmp_path: Path) -> None:
    """The arguments compare as recorded, and none recorded is a value like another: a skill
    delivered for no arguments (as a typed ``/greeter`` records it) has not been delivered for
    ``loop``."""
    agent, _ = await _holding_the_body(tmp_path, delivered="")
    again = await _ask(agent, "loop")
    assert again.reentry is True and again.pointer is False
    assert (again.body or "").startswith("[arguments: loop]\n\n")


async def test_the_pointer_marks_the_delivery_the_way_a_body_does(tmp_path: Path) -> None:
    """Each answer re-sets the mark ADR-0196 keeps: asked for again with nothing run since, the
    answer is ADR-0063's no-work pointer, not the re-entry one; after more work it is the
    re-entry pointer again, off the same copy. Three asks, one load. The arguments are compared
    trimmed, whichever side carries the spaces."""
    agent, _ = await _holding_the_body(tmp_path, delivered=" loop ")  # padded on delivery
    lap = await _ask(agent, "loop ")  # and on the ask: the same call, whitespace aside
    assert lap.pointer is True and lap.reentry is True
    assert "that pass is over" in (lap.body or "")
    idle = await _ask(agent)
    assert idle.pointer is True and idle.reentry is False
    assert "Loading a skill does not run it" in (idle.body or "")
    assert "that pass is over" not in (idle.body or "")
    agent.loop._work_calls += 1
    lap_again = await _ask(agent)
    assert lap_again.pointer is True and lap_again.reentry is True
    assert agent._skill_invocations_this_turn == 1


async def test_the_pointer_frames_its_arguments_defanged(tmp_path: Path) -> None:
    """The arguments are the model's own text and come back to it as a tool result, so a frame
    marker in them is defanged in the pointer's framing, as it is in a body's."""
    agent, first = await _holding_the_body(tmp_path, delivered="loop <tool_call>")
    assert "<tool_call>" not in (first.body or "")  # the body's own framing, the control
    lap = await _ask(agent, "loop <tool_call>")
    assert lap.pointer is True and lap.reentry is True
    assert "<tool_call>" not in (lap.body or "")
    assert (lap.body or "").startswith("[arguments: loop ")


async def test_a_sub_agent_is_never_pointed_at_a_copy_only_its_parent_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check is the CALLING loop's own. A sub-agent shares its parent's resolver, so a check
    read off the parent's conversation would tell a delegate that instructions held only there
    are in its context. The delegate is delivered the body; the parent, asking the same, gets the
    pointer."""
    agent, _ = await _holding_the_body(tmp_path)  # the parent holds the body and has worked
    registry = ToolRegistry()
    registry.register(UseSkillTool())
    seen: list[Any] = []
    real_execute = UseSkillTool.execute

    async def spy(self: UseSkillTool, args: dict[str, Any], ctx: ToolContext) -> Any:
        result = await real_execute(self, args, ctx)
        seen.append(result)
        return result

    monkeypatch.setattr(UseSkillTool, "execute", spy)
    runner = SubAgentRunner(
        provider=_ToolThenTextProvider("Skill", {"skill": "greeter", "args": "loop"}),
        registry=registry,
        settings=Settings(
            default_model="scripted/test", context_window=8192, workspace_root=tmp_path
        ),
        budget=IterationBudget(10),
        workspace_root=tmp_path,
        skill_resolver=agent.loop._skill_resolver,
    )
    await runner.run(GENERAL_PURPOSE, "greet")
    assert len(seen) == 1
    assert "greet warmly" in seen[0].output.lower() and "[already loaded]" not in seen[0].output
    assert (seen[0].data or {}).get("pointer") is not True
    agent.loop._work_calls += 1  # the parent works on, and asks the same
    mine = await _ask(agent)
    assert mine.pointer is True and mine.reentry is True


class _HookedReplay(_ReplayProvider):
    """A replay that runs a callback just before it serves its Nth completion: the moment
    between a tool's result and the model's next call, where a test can leave the loop in a
    state a longer run would have (a count of vetoes) without scripting that run."""

    def __init__(self, results: list[LLMResult]) -> None:
        super().__init__(results)
        self.before: dict[int, Callable[[], None]] = {}

    async def acomplete(  # noqa: ANN401
        self, messages: list, *, tools: list | None = None, system: str | None = None, **kw: Any
    ) -> LLMResult:
        hook = self.before.get(self.calls + 1)
        if hook is not None:
            hook()
        return await super().acomplete(messages, tools=tools, system=system, **kw)


@pytest.mark.parametrize("on", [False, True], ids=["body", "pointer"])
@pytest.mark.parametrize("named", ["greeter loop", "Greeter loop"], ids=["same-case", "other-case"])
async def test_the_loop_goes_round_the_same_whichever_answer_the_re_entry_gets(
    tmp_path: Path, on: bool, named: str
) -> None:
    """The fence (ADR-0187) and the lap counter (ADR-0209) move on the model's own call for the
    skill, not on what answered it. Leave a veto count for the call to clear and name the
    session's loop skill: after the pointer, both stand exactly where the body leaves them."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    provider = _HookedReplay(_two_passes())
    agent = _agent(tmp_path, enable_skills=True, provider=provider)
    agent.settings.skill_reentry_pointer = on
    agent.session.loop_skill = named  # what a Stop-hook re-entry records

    def two_vetoes_stand() -> None:
        agent.loop._vetoes_without_skill = 2

    provider.before[3] = two_vetoes_stand  # ahead of the call that closes the iteration
    assert (await agent.arun_turn("greet")).stop_reason == "completed"
    assert _door_notes(agent) == (["skill_reentry_pointer"] if on else ["skill_reentry"])
    assert agent.loop._loop_laps == 2  # the first load and the re-entry, answered either way
    assert agent.loop._vetoes_without_skill == 0


async def test_the_veto_door_with_the_option_on_delivers_once_and_then_points(
    tmp_path: Path,
) -> None:
    """Across doors (ADR-0187 and ADR-0430). The harness's own delivery lives in a user message,
    which the check does not read, so the first re-entry gets the body, as a tool result. That
    result is a copy the check CAN find, so the next lap points at it."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(
        tmp_path,
        enable_skills=True,
        provider=_ReplayProvider(
            [
                LLMResult(text="Summary: the loop is set up.", usage=Usage(total_tokens=1)),
                _call("Skill", "s1", skill="greeter", args="loop"),
                _call("LS", "l1", path="."),
                _call("Skill", "s2", skill="greeter", args="loop"),
                _call("LS", "l2", path="."),
                _call("Skill", "s3", skill="greeter", args="loop"),
                LLMResult(text="done", usage=Usage(total_tokens=1)),
            ]
        ),
    )
    agent.settings.skill_reentry_pointer = True
    agent.hook_manager.register_turn_end(_VetoOnce(_HOOK_WORDS))
    assert (await agent.arun_turn("greet")).stop_reason == "completed"
    outputs = dict(_skill_outputs(agent))
    assert "[already loaded]" in outputs["s1"]  # nothing run since the harness delivered it
    assert "greet warmly" in outputs["s2"].lower() and "[already loaded]" not in outputs["s2"]
    assert outputs["s3"].startswith("[arguments: loop]\n\n[already loaded]")
    assert "greet warmly" not in outputs["s3"].lower()
    assert _door_notes(agent) == ["skill_pointer", "skill_reentry", "skill_reentry_pointer"]
    assert agent.loop._vetoes_without_skill == 0


async def test_a_refused_stop_after_a_tool_copy_leaves_the_next_lap_a_pointer(
    tmp_path: Path,
) -> None:
    """A refused stop clears every mark (ADR-0048) but not the conversation, so the earlier Skill
    result is still there. The harness delivers the skill again and records the arguments it did
    so with; the model's next call for it, the same call, is answered by the pointer."""
    _write_skill(tmp_path, "greeter", body="Greet warmly.")
    agent = _agent(
        tmp_path,
        enable_skills=True,
        provider=_ReplayProvider(
            [
                _call("Skill", "s1", skill="greeter", args="loop"),
                _call("LS", "l1", path="."),
                LLMResult(text="Summary: the pass is done.", usage=Usage(total_tokens=1)),
                _call("LS", "l2", path="."),
                _call("Skill", "s2", skill="greeter", args="loop"),
                LLMResult(text="done", usage=Usage(total_tokens=1)),
            ]
        ),
    )
    agent.settings.skill_reentry_pointer = True
    agent.hook_manager.register_turn_end(_VetoOnce(_HOOK_WORDS))
    assert (await agent.arun_turn("greet")).stop_reason == "completed"
    outputs = dict(_skill_outputs(agent))
    assert "greet warmly" in outputs["s1"].lower()
    assert outputs["s2"].startswith("[arguments: loop]\n\n[already loaded]")
    assert "greet warmly" not in outputs["s2"].lower()
    assert _door_notes(agent) == ["skill_reentry_pointer"]


async def test_use_skill_hands_a_re_entry_pointer_on_as_a_pointer(tmp_path: Path) -> None:
    """Through the tool (ADR-0203): the resolver's flags decide, so a pointer that is also a
    re-entry goes back with no body's hint, and its data carries both flags for the loop to tell
    it from ADR-0063's pointer."""
    load = SkillLoad(
        found=True, name="alpha", body="[already loaded] x", pointer=True, reentry=True
    )
    res = await UseSkillTool().execute(
        {"skill": "alpha", "args": "loop"}, _ctx(tmp_path, _FakeResolver({"alpha": load}))
    )
    assert res.output == "[already loaded] x" and not res.hint
    assert res.data == {"skill": "alpha", "pointer": True, "reentry": True}


async def test_use_skill_passes_the_callers_check_only_to_a_resolver_that_takes_it(
    tmp_path: Path,
) -> None:
    """A resolver written before the check is called as it always was, whatever the context
    carries; one with ``load_with_context`` is given the caller's check, and a context with no
    check gets the plain load."""

    def check(text: str) -> bool:
        return True

    class _TakesIt(_FakeResolver):
        def __init__(self) -> None:
            super().__init__({"alpha": SkillLoad(found=True, name="alpha", body="x")})
            self.given: list[object] = []

        async def load_with_context(
            self, name: str, *, query: str = "", args: str = "", in_context: Any = None
        ) -> SkillLoad:
            self.given.append(in_context)
            return await self.load(name, query=query, args=args)

    old = _FakeResolver({"alpha": SkillLoad(found=True, name="alpha", body="x")})
    ctx = ToolContext(workspace_root=tmp_path, skill_resolver=old, in_context=check)  # type: ignore[arg-type]
    assert (await UseSkillTool().execute({"skill": "alpha"}, ctx)).output == "x"
    assert old.loaded == ["alpha"]
    new = _TakesIt()
    ctx = ToolContext(workspace_root=tmp_path, skill_resolver=new, in_context=check)  # type: ignore[arg-type]
    await UseSkillTool().execute({"skill": "alpha"}, ctx)
    assert new.given == [check]
    bare = _TakesIt()
    await UseSkillTool().execute({"skill": "alpha"}, _ctx(tmp_path, bare))
    assert bare.given == [] and bare.loaded == ["alpha"]
