"""Who goes over to other letters is answered in the language they write in now (ADR-0507)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from zakcode.agent.letters import letters_of
from zakcode.agent.loop import AgentLoop
from zakcode.config import load_settings
from zakcode.messages import Message
from zakcode.providers.base import Capabilities, LLMResult, Provider, ToolCall
from zakcode.session.say_inbox import say_path, write_say
from zakcode.session.store import Session
from zakcode.tools.base import Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec


@pytest.mark.parametrize(
    ("text", "letters"),
    [
        ("What did you find out today?", "Latin letters"),
        ("¿Qué has encontrado hoy en casa?", "Latin letters"),
        ("你今天学到了什么新东西?", "Chinese characters"),
        ("今日は何を見つけましたか", "Japanese"),
        ("Что ты нашёл сегодня?", "Cyrillic letters"),
        ("오늘 무엇을 찾았어 말해줘", "Hangul letters"),
        ("请把 README.md 里的 installation 一节改短一点", "Chinese characters"),
        ("看看 /home/me/notes/today/list.txt 里写了什么", "Chinese characters"),
        ("Please put 你好 into the title", "Latin letters"),
        ("Translate this: 今天我们去公园玩了很久", None),
        ("请翻译这句话: The weather is nice today", None),
        ("帮我写一个 hello 程序好吗", "Chinese characters"),
        ("I don't", None),
        ("ok thanks", None),
        ("好的", None),
        ("/home/me/some/long/path/to/a/file.txt", None),
        ("12 34 56 78", None),
        ("", None),
    ],
)
def test_the_letters_of_a_message(text: str, letters: str | None) -> None:
    assert letters_of(text) == letters


class _Scripted(Provider):
    """Replays scripted results and records the messages of every call."""

    def __init__(self, results: list[LLMResult]) -> None:
        self._results = results
        self.calls = 0
        self.seen: list[list[Message]] = []

    async def acomplete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        self.seen.append(list(messages))
        i = min(self.calls, len(self._results) - 1)
        self.calls += 1
        return self._results[i]

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        return 0

    def capabilities(self) -> Capabilities:
        return Capabilities(context_window=8192)


class _Says(Tool):
    """A person who sends the next of *lines* each time the running turn uses a tool."""

    spec = ToolSpec(name="poke", description="Send the next line.")

    def __init__(self, inbox: Path, lines: list[str]) -> None:
        self._inbox = inbox
        self._lines = list(lines)

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        write_say(self._inbox, self._lines.pop(0))
        return ToolResult.ok(output="sent")


async def _framed(tmp_path: Path, lines: list[str], *, program: str | None = None) -> list[str]:
    registry = ToolRegistry()
    registry.register(_Says(say_path(tmp_path), lines))
    session = Session(cwd=str(tmp_path), model="test/model")
    calls = [
        LLMResult(text="", tool_calls=[ToolCall(id=f"t{i}", name="poke", arguments={"n": i})])
        for i in range(len(lines))
    ]
    loop = AgentLoop(
        _Scripted([*calls, LLMResult(text="all done")]),
        registry,
        session,
        settings=load_settings(workspace_root=tmp_path),
        max_iterations=10,
        consume_say_inbox=True,
    )
    loop.program_wrote = lambda text: text == program
    await loop.arun_turn("do the thing")
    return [m.text for m in session.messages if "arrived mid-task" in m.text]


TO_LATIN = (
    "(The person wrote in Chinese characters before and writes in Latin letters now: "
    "answer in the language they write in now.)"
)
TO_CHINESE = (
    "(The person wrote in Latin letters before and writes in Chinese characters now: "
    "answer in the language they write in now.)"
)


@pytest.mark.asyncio
async def test_only_the_message_that_changes_says_so(tmp_path: Path) -> None:
    lines = [
        "Which room is the best?",
        "这里有没有书可以看?",
        "And what is outside?",
        "Is it warm?",
    ]
    first, chinese, english, more = await _framed(tmp_path, lines)
    assert "The person wrote" not in first
    assert chinese.endswith("\n" + TO_CHINESE)
    assert english.endswith("\n" + TO_LATIN)
    assert "The person wrote" not in more


@pytest.mark.asyncio
async def test_a_bare_word_changes_nothing_and_is_not_what_the_next_is_compared_with(
    tmp_path: Path,
) -> None:
    _, bare, same, other = await _framed(
        tmp_path, ["这里有没有书可以看?", "ok thanks", "你今天看到了什么?", "What is outside now?"]
    )
    assert "The person wrote" not in bare
    assert "The person wrote" not in same
    assert other.endswith(TO_LATIN)


@pytest.mark.asyncio
async def test_who_asks_in_english_for_chinese_answers_is_not_told_otherwise(
    tmp_path: Path,
) -> None:
    framed = await _framed(tmp_path, ["Please always answer in Chinese.", "What is outside now?"])
    assert not any("The person wrote" in text for text in framed)


@pytest.mark.asyncio
async def test_a_text_to_translate_is_no_change(tmp_path: Path) -> None:
    lines = [
        "Which room is the best?",
        "Translate this: 今天我们去公园玩了很久",
        "And what is outside?",
    ]
    framed = await _framed(tmp_path, lines)
    assert not any("The person wrote" in text for text in framed)


@pytest.mark.asyncio
async def test_what_a_program_wrote_is_not_the_person(tmp_path: Path) -> None:
    note = "Your home has a new lamp."
    _, program, person = await _framed(
        tmp_path, ["这里有没有书可以看?", note, "你今天看到了什么?"], program=note
    )
    assert "The person wrote" not in program
    assert "The person wrote" not in person
