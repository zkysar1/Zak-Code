"""A delegated child's usage records reach the parent's session (ADR-0451).

Until this change a child's model calls lived only on the child's own session, which is discarded
when it returns, so ``/cost``, ``GET /sessions/{id}`` (``usage``, ``usage_by_model``,
``call_count``) and any tally read from the parent's records left delegation out. Each test runs
the real runner and a real child loop on a scripted provider, except the tagging rule for a
child's own side calls, which is checked on ``_record_in_parent`` directly.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import pytest

import zakcode.providers.litellm_provider as llm_mod
from zakcode import Agent
from zakcode.agent.budget import IterationBudget
from zakcode.agent.subagent import GENERAL_PURPOSE, PLAN, SUB_AGENT_SIDE_CALL, SubAgentRunner
from zakcode.cli.throughput import _paired
from zakcode.config import Settings
from zakcode.messages import Message
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.server.wire import SessionInfo
from zakcode.session.store import Session
from zakcode.tools.base import ToolRegistry
from zakcode.usage import Usage

CHILD_TOKENS = 7


class _ChildProvider(Provider):
    """A child that answers once, spending a recognisable amount."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    async def acomplete(
        self, messages: list, *, tools: list | None = None, system: str | None = None, **kw
    ) -> LLMResult:
        self.calls += 1
        if self.fail and self.calls > 1:
            raise RuntimeError("provider went away")
        if self.fail:
            return LLMResult(
                tool_calls=[ToolCall(id="t1", name="missing_tool", arguments={})],
                usage=Usage(total_tokens=CHILD_TOKENS, cost_usd=0.5),
            )
        return LLMResult(text="CHILD", usage=Usage(total_tokens=CHILD_TOKENS, cost_usd=0.5))

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)

    def model_id(self) -> str:
        return "scripted/test"


def _runner(tmp_path: Path, provider: Provider, parent: Session | None) -> SubAgentRunner:
    return SubAgentRunner(
        provider=provider,
        registry=ToolRegistry(),
        settings=Settings(
            default_model="scripted/test", context_window=8192, workspace_root=tmp_path
        ),
        budget=IterationBudget(10),
        workspace_root=tmp_path,
        parent_session=parent,
    )


async def test_a_childs_calls_are_copied_into_the_parent_tagged_with_its_type(
    tmp_path: Path,
) -> None:
    parent = Session(cwd=str(tmp_path), model="parent-model")
    result = await _runner(tmp_path, _ChildProvider(), parent).run(GENERAL_PURPOSE, "go")
    assert result.usage.total_tokens == CHILD_TOKENS
    assert len(parent.usages) == 1
    record = parent.usages[0]
    assert record.side_call == f"{SUB_AGENT_SIDE_CALL}:general-purpose"
    assert record.model == "scripted/test", "the copy keeps the model the child ran on"
    assert (record.total_tokens, record.cost_usd) == (CHILD_TOKENS, 0.5)
    info = SessionInfo.from_session(parent)
    assert info.call_count == 1 and info.usage.total_tokens == CHILD_TOKENS
    assert info.usage_by_model["scripted/test"].total_tokens == CHILD_TOKENS


async def test_without_a_parent_session_nothing_is_copied(tmp_path: Path) -> None:
    result = await _runner(tmp_path, _ChildProvider(), None).run(PLAN, "go")
    assert result.usage.total_tokens == CHILD_TOKENS


async def test_a_child_that_fails_still_has_its_spend_counted(tmp_path: Path) -> None:
    parent = Session(cwd=str(tmp_path), model="parent-model")
    # The loop may surface the provider's error or stop on it; either way the spend counts.
    with contextlib.suppress(Exception):
        await _runner(tmp_path, _ChildProvider(fail=True), parent).run(GENERAL_PURPOSE, "go")
    assert parent.usages, "the first call was made and billed before the provider failed"
    assert parent.usages[0].total_tokens == CHILD_TOKENS
    assert parent.usages[0].side_call == f"{SUB_AGENT_SIDE_CALL}:general-purpose"


def test_a_childs_own_side_call_keeps_its_kind_under_the_type(tmp_path: Path) -> None:
    parent = Session(cwd=str(tmp_path), model="parent-model")
    child = Session(cwd=str(tmp_path), model="child-model")
    child.last_envelope = "env-child"
    child.add_usage(Usage(total_tokens=3), model="child-model")
    child.add_usage(Usage(total_tokens=2), model="judge-model", side_call="critic")
    parent.last_envelope = "env-parent"
    _runner(tmp_path, _ChildProvider(), parent)._record_in_parent(child, "plan")
    assert [(u.side_call, u.model) for u in parent.usages] == [
        ("sub_agent:plan", "child-model"),
        ("sub_agent:plan/critic", "judge-model"),
    ]
    assert {u.envelope for u in parent.usages} == {"env-child"}, "the child's envelope is kept"
    assert child.usages[1].side_call == "critic", "the child's own records are not changed"


class _DelegatingProvider(Provider):
    """Serves the parent (which delegates once, then answers) and the child."""

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        pass

    async def acomplete(
        self, messages: list[Message], *, tools: list | None = None, system: str | None = None, **kw
    ) -> LLMResult:
        first = next((m.text for m in messages if m.role == "user"), "")
        if first == "DELEGATE":
            if any(m.role == "tool" for m in messages):
                return LLMResult(text="PARENT", usage=Usage(total_tokens=1))
            return LLMResult(
                tool_calls=[
                    ToolCall(id="t1", name="task", arguments={"tasks": [{"prompt": "SUB"}]})
                ],
                usage=Usage(total_tokens=1),
            )
        return LLMResult(text="CHILD", usage=Usage(total_tokens=CHILD_TOKENS))

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)


async def test_the_agent_wires_its_session_as_the_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm_mod, "LiteLLMProvider", _DelegatingProvider)
    agent = Agent(
        settings=Settings(
            default_model="scripted/test",
            context_window=8192,
            workspace_root=tmp_path,
            permission_mode="allow",
        ),
        enable_subagents=True,
        budget=IterationBudget(50),
    )
    result = await agent.arun_turn("DELEGATE")
    assert result.stop_reason == "completed"
    tags = [u.side_call for u in agent.session.usages]
    assert tags.count("sub_agent:general-purpose") == 1
    assert tags.count("") == 2, "the parent's own two calls stay untagged"
    assert agent.session.cumulative_usage().total_tokens == 2 + CHILD_TOKENS
    # zakcode throughput pairs replies only with untagged records: the child's call, whose
    # reply never reached the parent's transcript, moves no reply onto the wrong record.
    paired = _paired(agent.session)
    assert len(paired) == 2 and all(u.side_call == "" for _, u in paired)
