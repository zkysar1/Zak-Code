"""Sub-agent delegation (M4): run an isolated child agent, return a condensed summary.

A *sub-agent* is a lightweight child :class:`~zakcode.agent.loop.AgentLoop` the parent
spawns to handle a self-contained subtask. The three isolation properties that make
delegation safe and cheap:

* **Fresh history** — the child runs on a brand-new :class:`~zakcode.session.store.Session`
  (empty message list), so the parent's conversation never bleeds into the child's context
  and vice-versa. The child sees only the prompt it was handed.
* **Filtered tools** — the child gets a :meth:`ToolRegistry.subset` exposing only the tools
  its :class:`SubAgentDefinition` allows (the schema-level mechanism behind Plan Mode's
  write-tool absence, and behind giving a researcher read-only tools).
* **Shared budget** — every child draws from the *same* :class:`IterationBudget` as the
  parent, so the whole delegation tree's iteration count is bounded by one pool rather than
  multiplying per-agent caps. Spawning also counts against the budget's child cap.

The child returns a small :class:`SubAgentResult` (its final assistant text, not its raw
transcript), so the parent's context stays compact regardless of how much work the child did.

This module is pure orchestration over the existing frozen contracts (loop, registry, budget,
session) — it adds no new agent behavior and imports no vendor SDK.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from zakcode.agent.budget import IterationBudget
from zakcode.agent.compact import Compactor
from zakcode.agent.loop import AgentLoop, TurnResult
from zakcode.agent.prompt import SystemPromptBuilder
from zakcode.config import Settings
from zakcode.events import AgentToolCall, AgentToolResult
from zakcode.hooks import HookManager, SubAgentHookManager
from zakcode.permissions import PermissionPolicy
from zakcode.providers.base import Provider
from zakcode.session.status_file import get_writer as _status_writer
from zakcode.session.store import Session
from zakcode.tools.base import SkillResolver, ToolRegistry
from zakcode.usage import Usage


class SubAgentDefinition(BaseModel):
    """A named sub-agent *type* the parent may delegate to.

    ``allowed_tools=None`` gives the child every tool in the runner's registry; a list restricts
    it to exactly those tools (canonical names or aliases). ``system_suffix`` is
    appended to the child's system prompt to specialize its behavior (e.g. a planner
    that is told to produce a plan rather than edit files). ``model`` optionally routes
    this sub-agent type to a DIFFERENT model than the parent's (e.g. a cheap/local model
    for a read-only planner); ``None`` uses the parent's ``default_model``.
    """

    name: str
    description: str = ""
    allowed_tools: list[str] | None = None
    system_suffix: str | None = None
    model: str | None = None
    #: zakpick task category for this sub-agent type (e.g. ``"plan"`` / ``"delegate"``). When
    #: set AND the runner has a ``provider_for_task`` hook AND ``model`` is unset, the child is
    #: routed by category (the zakpick path). An explicit ``model`` (e.g. a ``model_roles``
    #: override) always wins, so the existing per-role routing is unchanged.
    category: str | None = None


class SubAgentResult(BaseModel):
    """The condensed handoff a sub-agent returns to its parent.

    ``summary`` is the child's final assistant text — deliberately *not* its raw
    transcript — so the parent's context does not balloon with the child's
    intermediate reasoning and tool chatter.
    """

    name: str
    summary: str = ""
    stop_reason: str = "completed"
    iterations: int = 0
    usage: Usage = Field(default_factory=Usage)


#: The ``Usage.side_call`` prefix of a sub-agent's calls as copied into the parent's session
#: (ADR-0451): ``sub_agent:<type>``, or ``sub_agent:<type>/<kind>`` for the child's own side calls.
SUB_AGENT_SIDE_CALL = "sub_agent"

#: Appended to EVERY sub-agent's prompt (R6): the child's final message is the ONLY thing
#: passed back to the parent (:meth:`SubAgentRunner._summarize`), so a lossy or context-assuming
#: summary is the documented multi-agent failure mode. Require a self-contained, structured
#: handoff so the parent never has to reconstruct what the child did.
_HANDOFF = (
    "Handoff: when you finish, end with a brief, self-contained summary for the agent that "
    "delegated to you — what you did, the key files or decisions, and anything that remains or "
    "is uncertain. Your final message is the ONLY thing passed back; the parent cannot see your "
    "intermediate steps, so do not refer to them."
)

#: The read-only file tools. The planner (Plan Mode) gets these and ``update_plan`` only,
#: so the write tools (Write / Edit / Bash) are ABSENT from its tool schema entirely: the
#: model is never offered them, rather than being offered them and refused at runtime. This
#: is the structural, schema-level guarantee behind "a planner literally cannot edit" (see
#: docs/ROADMAP.md M4 exit criteria).
READ_ONLY_TOOLS = ["Read", "LS", "Glob", "Grep"]

#: A general-purpose sub-agent (the default delegate): every tool in the runner's registry.
#: The registry ``zakcode.Agent`` builds for it holds the built-in tools and the skill tool;
#: ``task``, ``tool_search``, the rule and skill writers, MCP and plugin tools stay with the
#: parent.
GENERAL_PURPOSE = SubAgentDefinition(
    name="general-purpose",
    description="A capable agent with the full toolset for self-contained subtasks.",
)

#: The planner used by Plan Mode: read-only tools only, instructed to investigate and
#: return a step-by-step plan rather than make changes. Because its registry is a
#: subset over READ_ONLY_TOOLS, every write tool is absent from the schema it is given.
PLAN = SubAgentDefinition(
    name="plan",
    description="A read-only planner: investigates and returns a step-by-step plan, never edits.",
    # READ_ONLY_TOOLS plus update_plan (itself READ_ONLY — it only touches the in-memory plan,
    # never the workspace), so the planner can structure its plan hierarchically (and runs on the
    # model_roles['planner'] model when configured) rather than only emitting prose.
    allowed_tools=[*READ_ONLY_TOOLS, "update_plan"],
    system_suffix=(
        "You are in PLAN MODE. You have read-only tools only and cannot modify the "
        "workspace. Investigate the request, lay out the steps with the update_plan tool "
        "(decompose to primitive actions; use blocked_by for dependencies), then return a "
        "clear, ordered, step-by-step plan as your final answer. Do not attempt to make "
        "changes yourself."
    ),
)


class SubAgentRunner:
    """Spawns isolated child agents that share the parent's iteration budget.

    Constructed once with the parent's collaborators (provider, base registry,
    settings, permission policy, hooks) and the shared budget; :meth:`run` then
    launches one child per call. The runner is deliberately stateless beyond its
    injected collaborators, so a parent can fan out several children from it.
    """

    def __init__(
        self,
        *,
        provider: Provider,
        registry: ToolRegistry,
        settings: Settings,
        budget: IterationBudget,
        permission_policy: PermissionPolicy | None = None,
        hook_manager: HookManager | None = None,
        workspace_root: Path | None = None,
        extra_workspace_roots: Sequence[Path] | None = None,
        virtual_roots: Mapping[str, Path] | None = None,
        rules: str | None = None,
        provider_for: Callable[[str | None], Provider] | None = None,
        provider_for_task: Callable[[str], tuple[Provider, str]] | None = None,
        skill_resolver: SkillResolver | None = None,
        trace_session: str | None = None,
        compactor: Compactor | None = None,
        summarizer_provider: Provider | None = None,
        summarizer_thinking: bool | None = None,
        parent_session: Session | None = None,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.settings = settings
        self.budget = budget
        # The parent's session id: a child's trace dump lands in the parent's per-session
        # trace directory, beside the turns that spawned it (a child's own session is fresh
        # and would otherwise scatter one directory per delegation).
        self.trace_session = trace_session
        # The parent's session, which a child's usage records are copied into when it returns
        # (ADR-0451). ``None`` (a bare runner, most tests) leaves them on the child alone.
        self.parent_session = parent_session
        self.permission_policy = permission_policy
        self.hook_manager = hook_manager
        # Resolves a sub-agent's optional ``model`` override to a provider (e.g. the parent
        # Agent's model-routing seam). ``None`` here — or a definition with no ``model`` — means
        # every child uses the parent ``provider``, so the default delegation path is unchanged.
        self._provider_for = provider_for
        # zakpick category routing for a definition that names a ``category`` but no ``model``:
        # resolves (category) → (provider, concrete model string). ``None`` (non-zakpick) means
        # a category-only definition falls through to the parent provider, so nothing changes.
        self._provider_for_task = provider_for_task
        self.workspace_root = workspace_root or settings.workspace_root
        # The parent's multi-root sandbox, so a child gets the SAME roots (not a narrower
        # one) and a delegated --skill-dir-granted path isn't wrongly rejected. (audit4 #4)
        self.extra_workspace_roots = list(extra_workspace_roots or [])
        # The parent's world/ and meta/ prefixes, so a child opens the same virtual paths
        # (ADR-0282).
        self.virtual_roots = dict(virtual_roots or {})
        # The parent's rendered always-on rules, threaded into every child's prompt so
        # delegated work runs under the same standing guidance as the parent.
        self.rules = rules
        # The parent's skill resolver, so a child's use_skill tool (when its definition exposes it
        # — the general-purpose delegate does; the read-only planner does not) resolves against the
        # same discovered skills and draws from the same per-turn skill budget. ``None`` (skills
        # off) leaves a child's use_skill returning a clean "not enabled" error.
        self._skill_resolver = skill_resolver
        # Monotonic per-spawn sequence for the children's trace_label — children share the
        # parent's trace_dir, so unlabeled child dumps would overwrite the root turn_N files.
        self._spawn_seq = itertools.count(1)
        # The parent's compactor and compaction summarizer. A child's transcript grows with
        # every tool result exactly as the parent's does, and without a compactor the child
        # has no recovery when it reaches the window: the overflow ends the child's turn and
        # the parent gets a stop instead of the child's answer. With one, each child loop
        # watches its OWN transcript against its own model's window. At the threshold a child
        # is asked for its report and ends with it (ADR-0412) rather than being summarized and
        # reading on; the compactor recovers, once, an overflow the threshold check did not see
        # coming, so that report has room. The compactor object is shared because it holds only
        # settings and no per-session state, so one tuning governs the whole delegation tree.
        # ``None`` (compaction off) leaves a child uncompacted, as before.
        # ``summarizer_provider=None`` means each loop asks its own provider for the summary, as
        # the parent loop does.
        self.compactor = compactor
        self.summarizer_provider = summarizer_provider
        # The summarizer's thinking setting (ADR-0366), as the session resolved it: a child asks
        # its summarizer the way the parent does.
        self.summarizer_thinking = summarizer_thinking
        # Says whether the parent's turn may start no model call any more (ADR-0499); None when
        # nobody asked for that.
        self.calls_over: Callable[[], bool] | None = None

    def child_registry(self, definition: SubAgentDefinition) -> ToolRegistry:
        """The tool registry a child of ``definition`` will see (full, or a subset)."""
        if definition.allowed_tools is None:
            return self.registry
        return self.registry.subset(definition.allowed_tools)

    def prompt_builder_for(self, definition: SubAgentDefinition) -> SystemPromptBuilder:
        """The system-prompt builder for a child (specialized iff a suffix is set).

        The parent's always-on rules are carried through so a sub-agent obeys the
        same operator guidance; the definition's ``system_suffix`` (e.g. Plan Mode)
        coexists with them in the stable tier. The shared structured-handoff
        instruction (:data:`_HANDOFF`, R6) is appended for every sub-agent type.
        """
        suffix = definition.system_suffix
        combined = f"{suffix}\n\n{_HANDOFF}" if suffix and suffix.strip() else _HANDOFF
        return SystemPromptBuilder(extra_instructions=combined, rules=self.rules)

    async def run(
        self,
        definition: SubAgentDefinition,
        prompt: str,
        *,
        progress: Callable[[AgentToolCall | AgentToolResult], None] | None = None,
    ) -> SubAgentResult:
        """Run one sub-agent to completion and return its condensed summary.

        Counts the spawn against the shared budget's child cap (raising
        :class:`~zakcode.agent.budget.ChildLimitExceeded` past it), builds an
        isolated child loop (fresh session, filtered tools, shared budget, same
        permission gate + hooks as the parent), runs a single turn, and condenses
        the child's assistant output into a :class:`SubAgentResult`. ``progress``
        (ADR-0435) is handed each of the child's tool calls and results as they happen.
        """
        # Count this child against the shared cap before doing any work (raises if
        # the cap is already reached — the parent/task tool decides how to surface it).
        self.budget.register_child()

        registry = self.child_registry(definition)
        # Route this sub-agent type to its own model when the definition names one AND a
        # resolver is wired (production); otherwise the parent provider/model is used — so the
        # default path, and any path with an injected provider (tests), is unchanged.
        child_provider = self.provider
        child_model = self.settings.default_model
        if definition.model and self._provider_for is not None:
            routed = self._provider_for(definition.model)
            # Only adopt the role-model label when it actually routes to a DISTINCT provider. If
            # the resolver short-circuits to the parent (an injected provider, or model ==
            # default), keep the default label so Session.model never disagrees with the
            # provider that will actually run. (review: Session.model honesty)
            if routed is not self.provider:
                child_provider = routed
                child_model = definition.model
        elif definition.category and self._provider_for_task is not None:
            # zakpick: an explicit ``model`` (model_roles) wins above; otherwise route by the
            # definition's task category. The hook returns the resolved (provider, model) so
            # Session.model records the model that actually runs (same honesty guard).
            routed, routed_model = self._provider_for_task(definition.category)
            if routed is not self.provider:
                child_provider = routed
                child_model = routed_model
        session = Session(cwd=str(self.workspace_root), model=child_model)
        # A child gets its OWN permission view (same mode + blocklist, isolated session
        # grants) so a child's "allow for session" cannot bleed into the parent/siblings.
        child_policy = (
            self.permission_policy.child_view() if self.permission_policy is not None else None
        )
        loop = AgentLoop(
            child_provider,
            registry,
            session,
            prompt_builder=self.prompt_builder_for(definition),
            settings=self.settings,
            permission_policy=child_policy,
            # The session's tool hooks gate a child's tool calls too, as Claude Code's do
            # (ADR-0367): a workspace's PreToolUse gates judge every write and command, a
            # child's included, and a hook keyed on the session id sees the child's work as
            # the session's. Only the tool events run (SubAgentHookManager): the session's
            # SessionStart, turn-end and prompt hooks stay out of the child, as in Claude Code.
            # A child spawned with no hooks gets a fresh empty set.
            hook_manager=(
                SubAgentHookManager(
                    self.hook_manager,
                    session_id=self.trace_session or "",
                    agent_id=session.id,
                    agent_type=definition.name,
                )
                if self.hook_manager is not None
                else None
            ),
            fire_session_start=False,  # SubAgentHookManager holds no SessionStart hook anyway
            budget=self.budget,
            workspace_root=self.workspace_root,
            extra_workspace_roots=self.extra_workspace_roots,  # same sandbox as the parent
            virtual_roots=self.virtual_roots,  # and the same world/ + meta/ spelling
            skill_resolver=self._skill_resolver,  # child use_skill resolves the parent's skills
            trace_label=f"sub{next(self._spawn_seq)}-{definition.name}",  # no turn_N clobber
            trace_session=self.trace_session,  # under the parent's session directory
            # Compaction, when the parent has it on (see __init__). With skills on, a child
            # compaction also resets the per-turn skill state of the resolver it shares with
            # the parent (the reload dedup and the invocation budget), so the parent may be
            # handed a skill body again that is still in its context. That costs tokens. Not
            # resetting would cost instructions: a child that lost a body to compaction would
            # be pointed back at text it no longer has.
            compactor=self.compactor,
            summarizer_provider=self.summarizer_provider,
            summarizer_thinking=self.summarizer_thinking,
            # ADR-0412: at the compaction threshold a child is asked for its report instead of
            # being summarized, and its turn ends with that reply. The compactor above stays for
            # the one overflow recovery that makes room for the report when the size went unseen.
            report_at_window=True,
            # Write-grounding + the verify-before-finish gate are always-on in AgentLoop, so
            # delegated create-and-run work is grounded/gated automatically — nothing to thread.
            # The child's own tool calls and results, as they happen, for the parent's stream
            # (ADR-0435). None when nothing is relaying: the child runs unreported.
            tool_observer=progress,
        )
        if self.calls_over is not None:
            loop.start_no_call_once(self.calls_over)
        try:
            # The child's session is its own, which the status file ignores. Registered here, the
            # child's model calls show in the parent's file for as long as it runs (ADR-0444).
            with _status_writer().sub_agent(session.id):
                result = await loop.arun_turn(prompt)
        finally:
            # Before the child is discarded, its calls go into the parent's session, so /cost,
            # GET /sessions/{id} and the session tally count delegation (ADR-0451). In the
            # finally, because a child that raised has still spent what it spent.
            self._record_in_parent(session, definition.name)
            # The child loop is discarded here; release its egress-proxy listener (a no-op when
            # off) so a delegation tree doesn't leak one listener per child on a long-lived loop.
            await loop.aclose()
        summary = self._summarize(result)
        return SubAgentResult(
            name=definition.name,
            summary=summary,
            stop_reason=result.stop_reason,
            iterations=result.iterations,
            usage=result.usage,
        )

    def _record_in_parent(self, child: Session, type_name: str) -> None:
        """Copy each of the child's usage records into the parent's session (ADR-0451).

        A copy keeps its ``model`` and is tagged ``side_call="sub_agent:<type>"``, or
        ``"sub_agent:<type>/<kind>"`` for the child's own side calls (its summarizer, critic and
        judges), so the per-model and per-call totals include the delegation while
        ``zakcode throughput``, which pairs replies only with untagged records, leaves it out:
        the child's replies never reach the parent's transcript. The budget is untouched; the
        child already charged the shared one. The record is appended as a copy rather than
        through ``add_usage``, which would stamp the parent's last perception envelope over the
        one the child's call actually saw.
        """
        if self.parent_session is None:
            return
        for usage in child.usages:
            tag = f"{SUB_AGENT_SIDE_CALL}:{type_name}"
            if usage.side_call:
                tag = f"{tag}/{usage.side_call}"
            self.parent_session.usages.append(usage.model_copy(update={"side_call": tag}))

    @staticmethod
    def _summarize(result: TurnResult) -> str:
        """Condense a child turn into a handoff string for the parent.

        Prefers the child's final assistant text. When there is none (e.g. the
        child stopped mid-tool-loop at the shared budget), it falls back to the
        last tool result, then to a terse status line — so the parent is never
        handed an empty summary for a child that actually did work.
        """
        text = "\n".join(m.text for m in result.assistant_messages if m.text).strip()
        if text:
            return text
        if result.tool_results:
            last = result.tool_results[-1].output.strip()
            if last:
                return last
        return (
            f"(sub-agent produced no final text; stop_reason={result.stop_reason}, "
            f"iterations={result.iterations})"
        )


class SubAgentManager:
    """A concrete :class:`~zakcode.tools.base.SubAgentSpawner` over a runner + type table.

    Maps named sub-agent *types* (a registry of :class:`SubAgentDefinition`) to the
    :class:`SubAgentRunner` that launches them. This is the object the ``Agent``
    facade places on the loop so the ``task`` tool can delegate. One named type is
    the explicit default (returned by :meth:`default_type`), so the ``task`` tool
    never has to guess from list ordering.
    """

    def __init__(
        self,
        runner: SubAgentRunner,
        definitions: list[SubAgentDefinition],
        *,
        default: str,
    ) -> None:
        if not definitions:
            raise ValueError("a SubAgentManager needs at least one sub-agent definition")
        self._runner = runner
        self._defs: dict[str, SubAgentDefinition] = {d.name: d for d in definitions}
        if default not in self._defs:
            raise ValueError(f"default type {default!r} is not among the definitions")
        self._default = default

    async def spawn(
        self,
        *,
        type_name: str,
        prompt: str,
        progress: Callable[[AgentToolCall | AgentToolResult], None] | None = None,
    ) -> SubAgentResult:
        definition = self._defs.get(type_name)
        if definition is None:
            raise KeyError(f"unknown sub-agent type {type_name!r}")
        return await self._runner.run(definition, prompt, progress=progress)

    def start_no_call_once(self, calls_over: Callable[[], bool]) -> None:
        """Hand the parent turn's question to every sub-agent started from now on (ADR-0499)."""
        self._runner.calls_over = calls_over

    def available_types(self) -> list[str]:
        return list(self._defs)

    def default_type(self) -> str:
        return self._default


__all__ = [
    "SubAgentDefinition",
    "SubAgentResult",
    "SubAgentRunner",
    "SubAgentManager",
    "GENERAL_PURPOSE",
    "PLAN",
    "READ_ONLY_TOOLS",
]
