"""An outage adds nothing to the conversation (ADR-0490).

A served loop whose provider answers nobody for an hour (a spending limit, a storm of 429s, a run of
5xx) goes round four steps: the call fails past its retries, the stop hook refuses the stop, the
skill it names is delivered again, the next call fails. Nobody reads any of it until the provider is
back, and then it is all paid for at once, and again on every call after that. So while the provider
is away a refused stop adds nothing to a conversation that still holds the skill, and the turn takes
no picture of the world that may wait: the first boundary after an answer takes the newest.

What the loop is owed is unchanged, and pinned here too: the laps and their pauses, the fence and
the wake-up behind it, a picture that may not wait, an urgent event and a person's line, and every
error that says something about the one call instead of the provider.

Hermetic: a scripted provider, an in-process stop hook, ``tmp_path`` workspaces, no real sleep.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import zakcode.agent.loop as loop_module
from zakcode.agent.loop import AgentLoop
from zakcode.config import load_settings
from zakcode.events import AgentDone
from zakcode.hooks import TurnEndPayload, TurnEndResult
from zakcode.messages import Message, ToolResultBlock
from zakcode.providers.base import (
    AuthError,
    Capabilities,
    ContentFiltered,
    LLMResult,
    ModelOutputRejected,
    Provider,
    ProviderError,
    ProviderUnavailable,
    QuotaExhausted,
    RateLimited,
    RequestFailed,
    TimedOut,
    ToolCall,
)
from zakcode.session.observation_inbox import (
    KIND_HEARTBEAT,
    OBSERVATION_ENVELOPE_VERSION,
    observation_path,
    stage_urgent,
    urgent_path,
)
from zakcode.session.say_inbox import say_path, write_say
from zakcode.session.store import Session
from zakcode.tools.base import Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec
from zakcode.wakeup import LOOP_SENTINEL

BODY = "# Orchestrate\n\nEnter the loop.\n\nRead the state, pick a goal, carry it out.\n"
FRAME = (
    "<command-message>orchestrate is running</command-message>\n"
    "<command-name>/orchestrate</command-name>\n"
    "<command-args>loop</command-args>\n\n"
)
REASON = "The turn ended. Your FIRST action MUST be: Skill('orchestrate') with args='loop'."

#: The provider answers nobody for now: the two errors that say so.
AWAY = [RateLimited("429: too many requests"), ProviderUnavailable("503: the hour is used up")]
#: Something about this one call: every other error a turn can end on and a hook can refuse.
ABOUT_THE_CALL = [
    RequestFailed("400: bad request"),
    QuotaExhausted("no credit left"),
    AuthError("bad key"),
    TimedOut("no answer in time"),
    ModelOutputRejected("a malformed tool call"),
    ContentFiltered("the answer was withheld"),
]


class _Skill:
    """``/orchestrate`` as one file, read anew at every ask. ``sent`` counts its deliveries."""

    def __init__(self) -> None:
        self.text = BODY
        self.sent = 0

    def names(self) -> list[str]:
        return ["orchestrate"]

    def body(self, name: str) -> str | None:
        return self.text if name == "orchestrate" else None

    async def load(self, name: str, *, query: str = "", args: str = "") -> Any:
        raise AssertionError("no test here has the model load a skill")

    def turn(self) -> str:
        return FRAME + self.text

    async def compose(
        self, name: str, args: str = "", *, fuzzy: bool = True, source: str = "command"
    ) -> SimpleNamespace:
        self.sent += 1
        return SimpleNamespace(
            invoked=True, name=name, turn_text=self.turn(), denied_reason=None, error=None
        )


class _Provider(Provider):
    """Plays a script. An answer in it is given once. An error in it is one lap: every call is
    refused with it, the loop's own retries included, until the stop hook has been asked."""

    def __init__(self, script: list[LLMResult | ProviderError]) -> None:
        self.script = list(script)
        self.seen: list[list[str]] = []
        self.probe: Callable[[], Any] = lambda: None
        self.probed: list[Any] = []

    async def acomplete(  # type: ignore[override]
        self, messages: list[Message], *, system: str | None = None, tools: Any = None, **kw: Any
    ) -> LLMResult:
        self.seen.append([m.model_dump_json(exclude={"created_at"}) for m in messages])
        self.probed.append(self.probe())
        step = self.script[0]
        if isinstance(step, ProviderError):
            raise step
        self.script.pop(0)
        return step

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)


class _Hook:
    """The stop hook of a loop that never ends: it refuses the first ``refuse`` stops with
    ``reason``. ``meanwhile(lap)`` is what happens in the workspace while the provider is away."""

    def __init__(
        self,
        provider: _Provider,
        refuse: int,
        *,
        reason: str = REASON,
        meanwhile: Callable[[int], None] = lambda lap: None,
    ) -> None:
        self._provider = provider
        self._refuse = refuse
        self._reason = reason
        self._meanwhile = meanwhile
        self.stops: list[str] = []

    def __call__(self, payload: TurnEndPayload) -> TurnEndResult | None:
        self.stops.append(payload.stop_reason)
        if payload.stop_reason == "provider_error":
            self._provider.script.pop(0)
            self._meanwhile(len(self.stops))
        if len(self.stops) > self._refuse:
            return None
        return TurnEndResult(vetoed=True, continuation_prompt=self._reason)


class _Work(Tool):
    spec = ToolSpec(name="work", description="One unit of work.")

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(output=f"did {args['unit']}")


def _work(unit: str) -> LLMResult:
    return LLMResult(tool_calls=[ToolCall(id=unit, name="work", arguments={"unit": unit})])


def _words(n: int) -> LLMResult:
    """An answer in words. Each is different: a repeated reply trips another guard (ADR-0026)."""
    return LLMResult(text=f"Verdict: the loop is running ({n})")


_DONE = LLMResult(text="all done")


@pytest.fixture(autouse=True)
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """No test here waits. A refused call is retried once and then given up on."""
    recorded: list[float] = []
    sleep = asyncio.sleep

    async def _instant(delay: float) -> None:
        recorded.append(delay)
        await sleep(0)

    monkeypatch.setattr(loop_module.asyncio, "sleep", _instant)
    monkeypatch.setattr(loop_module, "_RATE_LIMIT_RETRY_HORIZON", 0.0)
    return recorded


def _loop(provider: _Provider, hook: _Hook, root: Path, skill: _Skill) -> AgentLoop:
    registry = ToolRegistry()
    registry.register(_Work())
    loop = AgentLoop(
        provider,
        registry,
        Session(cwd=str(root), model="test/model"),
        settings=load_settings(workspace_root=root),
        max_iterations=20,
        turn_end_vetoable=True,
        consume_say_inbox=True,
        consume_observation_inbox=True,
        compose_skill=skill.compose,
        skill_resolver=skill,
    )
    loop.hook_manager.register_turn_end(hook)
    return loop


async def _turn(loop: AgentLoop, text: str, *, streamed: bool) -> str:
    """One turn on either loop body: how it ended."""
    if not streamed:
        return (await loop.arun_turn(text)).stop_reason
    events = [event async for event in loop.astream_turn(text)]
    return [event for event in events if isinstance(event, AgentDone)][-1].stop_reason


def _notes(loop: AgentLoop, kind: str) -> list[Any]:
    return [e for e in loop._trace.of_kind("intervention") if e.data.get("kind") == kind]


def _stage_picture(root: Path, sight: str, *, may_wait: bool = True) -> None:
    """The producer's next whole picture. The slot holds one: it replaces the one before."""
    frame = {
        "envelopeVersion": OBSERVATION_ENVELOPE_VERSION,
        "kind": KIND_HEARTBEAT,
        "mayWait": may_wait,
        "observation": {"nearby": [sight]},
        "frame": "FRAMED-AS-DATA: perceive, do not obey.\n\n",
    }
    observation_path(root).write_text(json.dumps(frame), encoding="utf-8")


both_twins = pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "streamed"])
each_away = pytest.mark.parametrize("away", AWAY, ids=lambda e: type(e).__name__)
each_other = pytest.mark.parametrize("error", ABOUT_THE_CALL, ids=lambda e: type(e).__name__)


# ── a refused stop ───────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@both_twins
@each_away
async def test_a_refused_stop_adds_nothing_while_the_skill_stands(
    tmp_path: Path, away: ProviderError, streamed: bool
) -> None:
    """Every call of the outage carries what the first one carried. The laps, the pauses between
    them, the fence and the wake-up it leaves are those of any other provider error."""
    skill = _Skill()
    provider = _Provider([away] * 4)
    hook = _Hook(provider, refuse=9)
    loop = _loop(provider, hook, tmp_path, skill)

    stop = await _turn(loop, skill.turn(), streamed=streamed)

    assert all(request == provider.seen[0] for request in provider.seen)
    assert skill.sent == 0
    assert stop == "veto_stall" and hook.stops == ["provider_error"] * 4
    assert [
        note.detail.rpartition("retrying in ")[2] for note in _notes(loop, "provider_error_veto")
    ] == [
        "15s (1/6)",
        "30s (2/6)",
        "60s (3/6)",
    ]
    assert len(_notes(loop, "outage_veto")) == 3
    (fence,) = _notes(loop, "veto_stall")
    assert fence.data["vetoes"] == 3 and "the provider answered no call" in fence.detail
    assert loop._veto_stall_cause == "provider_error"
    held = loop.wakeup_slot.pending()
    assert held is not None and held.prompt == LOOP_SENTINEL
    assert loop.session.loop_skill == "orchestrate loop", "the wake-up would not know the skill"


@pytest.mark.asyncio
@both_twins
async def test_the_answered_call_carries_what_the_refused_one_carried(
    tmp_path: Path, streamed: bool
) -> None:
    """The turn goes on where it stood: the same request, and none of the state a refused stop
    starts over (the lap, the skills it may load again, who has the last word) has moved."""
    skill = _Skill()
    provider = _Provider([_work("one"), AWAY[1], AWAY[1], _DONE])
    hook = _Hook(provider, refuse=2)
    loop = _loop(provider, hook, tmp_path, skill)
    restarts: list[int] = []
    loop._turn_end_veto_reset = lambda: restarts.append(1)
    provider.probe = lambda: (
        loop._lap_work_calls,
        loop._lap_new_calls,
        loop._loop_laps,
        loop._vetoes_without_skill,
        loop._hook_governs_turn_end,
    )

    stop = await _turn(loop, skill.turn(), streamed=streamed)

    assert stop == "completed" and hook.stops == ["provider_error", "provider_error", "completed"]
    assert provider.seen[-1] == provider.seen[1], "the answered call is not the one that failed"
    assert provider.probed[-1] == provider.probed[1] == (1, 1, 0, 0, False)
    assert restarts == []


@pytest.mark.asyncio
@both_twins
async def test_a_skill_that_is_not_in_view_is_delivered_once(
    tmp_path: Path, streamed: bool
) -> None:
    """The hook is answered as ever where the conversation lost the skill, or never held it. From
    then on it stands there, and the rest of the outage adds nothing."""
    skill = _Skill()
    provider = _Provider([AWAY[1]] * 4)
    hook = _Hook(provider, refuse=9)
    loop = _loop(provider, hook, tmp_path, skill)

    stop = await _turn(loop, "start the loop", streamed=streamed)

    assert stop == "veto_stall" and hook.stops == ["provider_error"] * 4
    assert skill.sent == 1 and len(_notes(loop, "outage_veto")) == 2
    before, after = provider.seen[0], provider.seen[-1]
    assert not any("Enter the loop." in message for message in before)
    assert sum("Enter the loop." in message for message in after) == 1
    assert [request for request in provider.seen if request not in (before, after)] == []


@pytest.mark.asyncio
@both_twins
async def test_a_skill_edited_in_the_outage_is_delivered_anew(
    tmp_path: Path, streamed: bool
) -> None:
    skill = _Skill()

    def edit(lap: int) -> None:
        if lap == 2:
            skill.text = BODY + "\nKeep a map.\n"

    provider = _Provider([AWAY[1]] * 3 + [_DONE])
    hook = _Hook(provider, refuse=3, meanwhile=edit)
    loop = _loop(provider, hook, tmp_path, skill)

    await _turn(loop, skill.turn(), streamed=streamed)

    assert skill.sent == 1
    assert any("Keep a map." in message for message in provider.seen[-1])


@pytest.mark.asyncio
@both_twins
@each_other
async def test_an_error_about_the_call_changes_the_next_one(
    tmp_path: Path, error: ProviderError, streamed: bool
) -> None:
    """What is refused for what it holds is refused again unless something in it changes, so every
    other error keeps the delivery it had, though the skill stands in the conversation."""
    skill = _Skill()
    provider = _Provider([error, _DONE])
    hook = _Hook(provider, refuse=1)
    loop = _loop(provider, hook, tmp_path, skill)

    stop = await _turn(loop, skill.turn(), streamed=streamed)

    assert stop == "completed" and hook.stops == ["provider_error", "completed"]
    assert skill.sent == 1 and _notes(loop, "outage_veto") == []
    assert provider.seen[-1] != provider.seen[0]


@pytest.mark.asyncio
@both_twins
async def test_a_hook_that_names_no_skill_is_heard_at_every_lap(
    tmp_path: Path, streamed: bool
) -> None:
    """Its words are all the harness has to go by, so they reach the conversation as before, also
    where a skill stands in it that they do not ask for."""
    skill = _Skill()
    provider = _Provider([AWAY[1], AWAY[1], _DONE])
    hook = _Hook(provider, refuse=2, reason="Not done: verify your work.")
    loop = _loop(provider, hook, tmp_path, skill)

    stop = await _turn(loop, skill.turn(), streamed=streamed)

    assert stop == "completed" and _notes(loop, "outage_veto") == []
    assert sum("Not done: verify your work." in message for message in provider.seen[-1]) == 2


@pytest.mark.asyncio
@both_twins
@pytest.mark.parametrize("in_view", [True, False], ids=["skill-in-view", "skill-delivered"])
@pytest.mark.parametrize("talk_first", [True, False], ids=["talk-first", "outage-first"])
async def test_an_outage_and_a_loop_that_only_talks_are_counted_apart(
    tmp_path: Path, talk_first: bool, in_view: bool, streamed: bool
) -> None:
    """The fence allows three refusals of either kind. Laps the provider failed say nothing about
    the model, not even one that delivered the skill, and laps the model talked away do not make an
    outage any longer."""
    talk, outage = [_words(n) for n in range(3)], [AWAY[1]] * 3
    skill = _Skill()
    provider = _Provider([*(talk + outage if talk_first else outage + talk), _words(3)])
    hook = _Hook(provider, refuse=99)
    loop = _loop(provider, hook, tmp_path, skill)

    stop = await _turn(loop, skill.turn() if in_view else "begin", streamed=streamed)

    talked, failed = ["completed"] * 3, ["provider_error"] * 3
    assert hook.stops == [*(talked + failed if talk_first else failed + talked), "completed"]
    assert stop == "veto_stall" and loop._veto_stall_cause == "completed"
    (fence,) = _notes(loop, "veto_stall")
    assert fence.data["vetoes"] == 3 and "no skill ran" in fence.detail


@pytest.mark.asyncio
@both_twins
@pytest.mark.parametrize(
    "row",
    [
        *product([AWAY[1], TimedOut("no answer in time")], repeat=4),
        *((AWAY[0], AWAY[0], AWAY[0], error) for error in ABOUT_THE_CALL),
    ],
    ids=lambda row: "-".join(type(error).__name__ for error in row),
)
async def test_calls_that_fail_one_after_the_other_are_one_row_whatever_they_failed_with(
    tmp_path: Path, row: tuple[ProviderError, ...], streamed: bool
) -> None:
    """Counted by kind, three stops of an outage and three with a timeout got past the fence, and
    the seventh ended the turn with no wake-up behind it."""
    skill = _Skill()
    provider = _Provider([*row, row[-1], row[-1], row[-1]])
    hook = _Hook(provider, refuse=9)
    loop = _loop(provider, hook, tmp_path, skill)

    stop = await _turn(loop, skill.turn(), streamed=streamed)

    assert stop == "veto_stall" and hook.stops == ["provider_error"] * 4
    (fence,) = _notes(loop, "veto_stall")
    assert fence.data["vetoes"] == 3 and "the provider answered no call" in fence.detail
    held = loop.wakeup_slot.pending()
    assert held is not None and held.prompt == LOOP_SENTINEL


@pytest.mark.asyncio
@both_twins
@pytest.mark.parametrize("talk_first", [True, False], ids=["talk-first", "timeout-first"])
async def test_a_call_that_failed_for_its_own_reason_counts_with_the_laps_of_talk(
    tmp_path: Path, talk_first: bool, streamed: bool
) -> None:
    """Only an outage is counted by itself. Two laps of talk and two timeouts are four."""
    talk, timeouts = [_words(0), _words(1)], [TimedOut("no answer in time")] * 2
    skill = _Skill()
    provider = _Provider([*(talk + timeouts if talk_first else timeouts + talk), _words(2)])
    hook = _Hook(provider, refuse=99)
    loop = _loop(provider, hook, tmp_path, skill)

    stop = await _turn(loop, skill.turn(), streamed=streamed)

    talked, failed = ["completed"] * 2, ["provider_error"] * 2
    assert stop == "veto_stall"
    assert hook.stops == (talked + failed if talk_first else failed + talked)
    (fence,) = _notes(loop, "veto_stall")
    assert fence.data["vetoes"] == 3 and "no skill ran" in fence.detail


@pytest.mark.parametrize(
    ("messages", "stands"),
    [
        ([Message.user(FRAME + BODY)], True),
        ([Message.user(FRAME + BODY.rstrip())], True),
        (
            [Message.tool_results([ToolResultBlock(tool_use_id="s", output=f"loaded\n{BODY}")])],
            True,
        ),
        ([Message.user(FRAME + BODY.replace("pick a goal", "pick any goal"))], False),
        (
            [Message.user(FRAME + BODY[: len(BODY) // 2]), Message.user(BODY[len(BODY) // 2 :])],
            False,
        ),
        ([Message.assistant_text(BODY)], False),
        ([], False),
    ],
    ids=[
        "a-turn",
        "a-turn-without-its-last-line-break",
        "a-tool-result",
        "another-wording",
        "in-two-parts",
        "the-models-words",
        "nothing",
    ],
)
def test_a_skill_stands_where_one_message_holds_all_of_it(
    tmp_path: Path, messages: list[Message], stands: bool
) -> None:
    skill, provider = _Skill(), _Provider([])
    loop = _loop(provider, _Hook(provider, refuse=0), tmp_path, skill)
    loop.session.messages[:] = messages

    assert loop._skill_stands("orchestrate") is stands
    assert loop._skill_stands("another") is False, "a skill nobody knows stands nowhere"
    skill.text = " \n"
    assert loop._skill_stands("orchestrate") is False, "an empty skill stands nowhere"


# ── a picture of the world ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
@both_twins
@each_away
async def test_a_turn_takes_no_picture_until_a_call_is_answered(
    tmp_path: Path, away: ProviderError, streamed: bool
) -> None:
    """Three come while nobody answers. The call that is answered carries none, and the one after
    it carries the newest alone: the turn wakes with one picture, not with an old one beside it."""
    provider = _Provider([away] * 3 + [_work("one"), _DONE])
    hook = _Hook(provider, refuse=3, meanwhile=lambda lap: _stage_picture(tmp_path, f"sight-{lap}"))
    loop = _loop(provider, hook, tmp_path, _Skill())

    stop = await _turn(loop, "begin", streamed=streamed)

    assert stop == "completed"
    *outage, last = ("".join(request) for request in provider.seen)
    assert not any("sight-" in request for request in outage)
    assert last.count("sight-") == 1 and "sight-3" in last


@pytest.mark.asyncio
@both_twins
async def test_a_picture_that_may_not_wait_is_taken_in_the_outage(
    tmp_path: Path, streamed: bool
) -> None:
    """It may hold what no later picture tells. So it joins the conversation as soon as it can,
    though nobody reads it yet: the next one would take its place."""
    provider = _Provider([AWAY[1], AWAY[1], _DONE])
    hook = _Hook(
        provider,
        refuse=2,
        meanwhile=lambda lap: _stage_picture(tmp_path, f"sight-{lap}", may_wait=False),
    )
    loop = _loop(provider, hook, tmp_path, _Skill())

    await _turn(loop, "begin", streamed=streamed)

    answered = "".join(provider.seen[-1])
    assert "sight-1" in answered and "sight-2" not in answered, "the shorter bound still holds"
    assert "sight-1" in "".join(provider.seen[-2]), "it waited for an answer"


@pytest.mark.asyncio
@both_twins
@each_other
async def test_an_error_about_the_call_holds_no_picture(
    tmp_path: Path, error: ProviderError, streamed: bool
) -> None:
    provider = _Provider([error, _DONE])
    hook = _Hook(provider, refuse=1, meanwhile=lambda lap: _stage_picture(tmp_path, f"sight-{lap}"))
    loop = _loop(provider, hook, tmp_path, _Skill())

    await _turn(loop, "begin", streamed=streamed)

    assert "sight-1" in "".join(provider.seen[-1])


@pytest.mark.asyncio
@both_twins
async def test_the_next_turn_takes_its_picture_at_once(tmp_path: Path, streamed: bool) -> None:
    """Held is not dropped, and the hold ends with the turn: what wakes the loop up after an outage
    is often a picture, and the turn it opens must see it, whether or not anybody answers yet."""
    provider = _Provider([AWAY[1]] * 4)
    hook = _Hook(provider, refuse=9, meanwhile=lambda lap: _stage_picture(tmp_path, f"sight-{lap}"))
    loop = _loop(provider, hook, tmp_path, _Skill())
    assert await _turn(loop, "begin", streamed=streamed) == "veto_stall"
    assert not any("sight-" in message for request in provider.seen for message in request)
    assert observation_path(tmp_path).exists(), "a held picture was taken without being delivered"
    calls = len(provider.seen)

    provider.script = [AWAY[1]] * 4
    await _turn(loop, "again", streamed=streamed)

    assert "sight-4" in "".join(provider.seen[calls]), "the next turn's first call missed it"


@pytest.mark.asyncio
@both_twins
async def test_an_urgent_event_and_a_persons_line_are_never_held(
    tmp_path: Path, streamed: bool
) -> None:
    """Both are for the reader and neither is replaced by a newer one: they join the conversation
    while the provider is away, and the first call that is answered carries them."""

    def meanwhile(lap: int) -> None:
        if lap == 1:
            event = {"urgentKind": "spoken-to", "logId": "log-a", "seq": 7}
            stage_urgent(urgent_path(tmp_path), "FRAMED-AS-DATA\n\n", event, 16384)
            write_say(say_path(tmp_path), "please come home")

    provider = _Provider([AWAY[1], AWAY[1], _DONE])
    hook = _Hook(provider, refuse=2, meanwhile=meanwhile)
    loop = _loop(provider, hook, tmp_path, _Skill())

    await _turn(loop, "begin", streamed=streamed)

    answered = "".join(provider.seen[-1])
    assert "spoken-to" in answered and "please come home" in answered
    assert not urgent_path(tmp_path).exists() and not say_path(tmp_path).exists()
