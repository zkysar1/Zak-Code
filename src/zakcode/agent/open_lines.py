"""Lines people sent into a running turn that nobody has answered yet (ADR-0497).

Messages reach a running turn one at a time. When a second one arrives before the first was
answered, the reply is usually about the second, and nothing says that the first is still open.
:class:`OpenLines` keeps the lines word for word and says when to name them. No model is asked.

It errs on the side of keeping a line open: a line named once too often costs a few tokens, a
line closed too early is a person who gets no answer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

#: At most this many lines are named at once, the newest ones.
MAX_NAMED = 3
#: A line is cut to this many characters where it is named.
MAX_CHARS = 160
#: How often a line is named, a summary's own naming not counted.
MAX_TIMES = 2
#: Model calls between a naming and the next one that only a finished step asks for.
STEP_GAP = 5
#: No line is named later than this after it arrived. An answer to it would jump back.
MAX_AGE_S = 300.0
#: Shorter text beside a tool call is no answer.
MIN_ANSWER_CHARS = 20

_HEAD = (
    "[harness] Still open: said to you, and not answered here yet. They read only the plain text "
    "of your reply. A refused say, words printed in a shell and notes reach nobody. Answer now in "
    "a sentence or two, then go on."
)

#: A script told to say something to somebody, in a shell command.
_SPOKEN = re.compile(
    r"\.(?:sh|py)[\"']?\s+(?:say|whisper|shout)\b|\.(?:sh|py)\b[^|;&]*\s--say\b", re.I
)
#: What such a script prints when it did not say it.
_NOT_SPOKEN = re.compile(r"\bnot spoken\b|\bERROR\b|\busage:|\bHTTP [45]\d\d\b")

#: Words such a command does not carry itself: what another command prints, or a file.
_ELSEWHERE = re.compile(
    r"\$\(\s*(?:cat\s+|<\s*)(?P<sub>[^()\s]+)\s*\)|`\s*cat\s+(?P<tick>[^`\s]+)\s*`"
    r"|(?<!<)<\s*(?P<input>[^<>()&|;\s]+)|\$\([^()]*\)|`[^`]*`|(?<=\")\$\{?\w+\}?(?=\")"
)

_COMMON_WORDS = (
    "the and for you your with that this what have from about would could there here they them "
    "then than into some any can are was were will not but how who why when where which did does "
    "today just like right now one thank thanks should somebody someone tell"
)
_COMMON = frozenset(_COMMON_WORDS.split())
#: A line made of these alone wants no answer.
_COURTESY_WORDS = (
    "ok okay k yes no thanks thank you thx very much so bye goodbye cheers great good nice cool "
    "fine alright all right perfect see later night now then that's that was lol haha danke merci "
    "gracias ciao"
)
_COURTESY = frozenset(_COURTESY_WORDS.split())
#: Somebody who takes their leave. What else the line says still counts.
_LEAVING = re.compile(
    r"\b(?:i'm|im|i am) off(?: to bed)?\b|\b(?:i )?(?:have to|must|gotta|got to) go\b", re.I
)
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
_SPEAKER = re.compile(r"\s*([^\W\d_]{2,})\s*:\s")


def _stems(text: str) -> set[str]:
    """The words of ``text`` that say what it is about, cut so that forms of one word meet."""
    words = (word.casefold() for word in _WORD.findall(text))
    return {word[:6] for word in words if len(word) >= 3 and word not in _COMMON}


def _names(text: str) -> set[str]:
    """The names in a line: a speaker in front of a colon, and capitalised words inside a
    sentence."""
    found = set()
    speaker = _SPEAKER.match(text)
    if speaker:
        found.add(speaker.group(1))
    for match in _WORD.finditer(text):
        before = text[: match.start()].rstrip()
        if before and before[-1] not in ".!?:\"'" and match.group()[0].isupper():
            found.add(match.group())
    return {name.casefold()[:6] for name in found if len(name) >= 2 and name.casefold() != "i"}


def wants_no_answer(text: str) -> bool:
    """Whether a line is a courtesy ("ok", "thank you", "good night, I'm off") and nothing more."""
    rest = _LEAVING.sub(" bye ", text.replace("’", "'"))
    words = [word.casefold() for word in _WORD.findall(rest)]
    return "?" not in text and bool(words) and all(word in _COURTESY for word in words)


def spoken_by_command(command: str, output: str) -> bool:
    """Whether a shell command that succeeded said something to somebody."""
    return bool(_SPOKEN.search(command)) and not _NOT_SPOKEN.search(output)


def words_in(command: str, written: dict[str, str]) -> str | None:
    """What ``command`` says, the words it reads from a file in their place, or ``None`` when it
    says words that nobody here has seen. ``written`` holds the files the model wrote, by path."""
    spoken = _SPOKEN.search(command)
    if spoken:  # what stands before it, such as a goal or a plan, is said to nobody
        command = command[spoken.end() :]
    unseen = False

    def put_in(match: re.Match[str]) -> str:
        nonlocal unseen
        path = (match["sub"] or match["tick"] or match["input"] or "").strip("\"'")
        path = path.removeprefix("./")
        for name, words in reversed(written.items()):
            if path and (name == path or name.endswith("/" + path) or path.endswith("/" + name)):
                return words
        unseen = True
        return ""

    filled = _ELSEWHERE.sub(put_in, command)
    return None if unseen else filled


@dataclass(eq=False)
class _Line:
    text: str
    at: float
    owed: bool
    stems: set[str] = field(default_factory=set)
    names: set[str] = field(default_factory=set)
    named: int = 0
    due: bool = False


class OpenLines:
    """The lines of people that are open, oldest first, and whether a naming is due."""

    def __init__(self) -> None:
        self._lines: list[_Line] = []
        #: Everybody a line named, also in lines closed since: words to one of them are not
        #: an answer to somebody else.
        self._people: set[str] = set()
        self._after_summary = False
        self._calls_since_named = STEP_GAP
        #: The lines of the last naming, until something is said or a line arrives.
        self._just_named: list[_Line] = []

    @property
    def open(self) -> list[str]:
        """The open lines that want an answer, oldest first."""
        return [line.text for line in self._lines if line.owed]

    def arrived(self, text: str, now: float, *, from_program: bool = False) -> None:
        """A line was delivered. The ones still open before it are due to be named.

        One that a program wrote (``from_program``) is never open. Like a courtesy it is kept only
        to take the words that are about it, so that they don't close a person's line."""
        self._name_all()
        self._just_named = []
        owed = not from_program and not wants_no_answer(text)
        line = _Line(text, now, owed, _stems(text), set() if from_program else _names(text))
        self._lines.append(line)
        self._people |= line.names

    def _name_all(self) -> None:
        for line in self._lines:
            line.due = line.owed

    def step_closed(self) -> None:
        """A step of the plan was finished: a moment to look at who still waits."""
        if self._calls_since_named >= STEP_GAP:
            self._name_all()

    def summarized(self) -> None:
        """The conversation was replaced by a summary, which can lose who still waits."""
        self._name_all()
        self._after_summary = True

    def call_made(self) -> None:
        """A model call was answered."""
        self._calls_since_named += 1

    def answered(self, words: str) -> None:
        """Something was said. It closes the newest line, and an older one it is plainly about.

        "Plainly about" is two of the line's own words and at least half of them. Words that are
        about an older line, or speak to another person than the newest line's, leave the newest
        open."""
        self._just_named = []
        if not self._lines:
            return
        said = _stems(words)
        about = {
            id(line)
            for line in self._lines
            if len(line.stems & said) >= 2 and 2 * len(line.stems & said) >= len(line.stems)
        }
        newest = self._lines[-1]
        others = self._people - newest.names
        spoken_to = {word.casefold()[:6] for word in _WORD.findall(words)}
        elsewhere = not newest.stems & said and (
            bool(about) or (bool(newest.names) and bool(others & spoken_to))
        )
        if newest.names & spoken_to or not elsewhere:
            about.add(id(newest))
        self._lines = [line for line in self._lines if id(line) not in about]

    def answered_unseen(self) -> None:
        """Something was said, and its words are not known. Only the lines just named are taken
        for answered: which other line it was about, nobody can tell."""
        self._lines = [line for line in self._lines if line not in self._just_named]
        self._just_named = []

    def take_naming(self, now: float) -> str | None:
        """The text that names the lines due, for one model call, or ``None``."""
        self._lines = [line for line in self._lines if now - line.at <= MAX_AGE_S]
        due = [
            line
            for line in self._lines
            if line.due and (self._after_summary or line.named < MAX_TIMES)
        ][-MAX_NAMED:]
        counted = not self._after_summary
        for line in self._lines:
            line.due = False
        self._after_summary = False
        if not due:
            return None
        self._calls_since_named = 0
        self._just_named = due
        for line in due:
            line.named += counted
        return "\n".join([_HEAD, *(f"- {_quoted(line.text)}" for line in due)])


def _quoted(text: str) -> str:
    """A person's words on one line, in quotes: what was said, never the harness speaking."""
    flat = " ".join(text.split())
    if len(flat) > MAX_CHARS:
        flat = flat[: MAX_CHARS - 1].rstrip() + "…"
    return json.dumps(flat, ensure_ascii=False)
