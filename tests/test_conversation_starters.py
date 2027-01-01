"""What a new chat offers, read from the workspace's settings files (ADR-0473).

``conversationStarters`` holds a title, a few words and the first lines on offer. These tests pin
what the reader makes of each value: which file decides, which names a line is offered for, what a
wrong shape costs, and that the answer is read from the disk on every ask. The web page's and the
terminal's side are in ``test_webclient_conversation_starters.py`` and
``test_cli_conversation_starters.py``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from zakcode.conversation_starters import ConversationStarters, Starter, conversation_starters

#: The settings files, in the order they are read.
FILES = (
    ".claude/settings.json",
    ".claude/settings.local.json",
    ".zakcode/settings.json",
)

KIM = {"label": "Review as Kim", "prompt": "/review-as kim"}
LEE = {"label": "Review as Lee", "prompt": "/review-as lee"}
#: One line for each reviewer whose notes the workspace holds.
EACH = {
    "each": "reviewers/*/notes.md",
    "label": "Review as {name}",
    "prompt": "/review-as {name} --as {name}",
}
OFFER = {
    "title": "Pick a reviewer before you ask",
    "text": "Each reviewer knows this code.\n\nA question typed first is answered without one.",
    "starters": [KIM, LEE],
}


def offering(root: Path, value: object = OFFER, *, file: str = ".zakcode/settings.json") -> Path:
    """``root`` as a workspace one of whose settings files declares ``value``."""
    path = root / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"conversationStarters": value}), encoding="utf-8")
    return root


def reviewer(root: Path, name: str) -> None:
    """Give ``root`` a reviewer: a directory that holds their notes."""
    (root / "reviewers" / name).mkdir(parents=True)
    (root / "reviewers" / name / "notes.md").write_text("notes\n", encoding="utf-8")


def prompts(root: Path) -> list[str]:
    offer = conversation_starters(root)
    return [] if offer is None else [starter.prompt for starter in offer.starters]


def logged(caplog: pytest.LogCaptureFixture) -> list[str]:
    """What the reader logged. Another logger's lines are not its."""
    return [r.getMessage() for r in caplog.records if r.name == "zakcode.conversation_starters"]


@pytest.mark.parametrize("file", FILES)
def test_each_settings_file_can_declare_the_offer(tmp_path: Path, file: str) -> None:
    assert conversation_starters(offering(tmp_path, file=file)) == ConversationStarters(
        title="Pick a reviewer before you ask",
        text=("Each reviewer knows this code.", "A question typed first is answered without one."),
        starters=(
            Starter("Review as Kim", "/review-as kim"),
            Starter("Review as Lee", "/review-as lee"),
        ),
    )


def test_a_workspace_that_declares_none_offers_nothing(tmp_path: Path) -> None:
    assert conversation_starters(tmp_path) is None
    assert conversation_starters(tmp_path / "no-such-workspace") is None


@pytest.mark.parametrize("later", range(1, len(FILES)))
def test_the_last_file_that_declares_the_offer_decides_alone(tmp_path: Path, later: int) -> None:
    offering(tmp_path, {"starters": [KIM]}, file=FILES[later - 1])
    offering(tmp_path, {"starters": [LEE]}, file=FILES[later])
    assert prompts(tmp_path) == ["/review-as lee"]


def test_null_in_a_later_file_declares_nothing_and_an_empty_list_offers_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    offering(tmp_path, {"starters": [KIM]}, file=".claude/settings.json")
    offering(tmp_path, None)
    assert prompts(tmp_path) == ["/review-as kim"]
    offering(tmp_path, {"starters": []})
    assert conversation_starters(tmp_path) is None
    assert logged(caplog) == []  # neither is a mistake to name


def test_the_title_and_the_text_may_be_left_out(tmp_path: Path) -> None:
    offer = conversation_starters(offering(tmp_path, {"starters": [KIM]}))
    assert offer == ConversationStarters("", (), (Starter("Review as Kim", "/review-as kim"),))


def test_what_no_screen_can_show_is_taken_out_of_every_text(tmp_path: Path) -> None:
    """Half a surrogate pair cannot be encoded: printing it, or sending it to the page, raises. A
    control character is obeyed: a terminal can clear the line, hide it or move back over it."""
    hidden = "\ud83d\x1b\x9b\x07\r\x7f"
    value = {
        "title": f" Pick{hidden} one ",
        "text": f"First.{hidden}\n \n\tSecond \U0001f600.{hidden}",
        "starters": [{"label": f"{hidden} Review as Kim", "prompt": f"/review-as {hidden}kim"}],
    }
    assert conversation_starters(offering(tmp_path, value)) == ConversationStarters(
        "Pick one",
        ("First.", "Second \U0001f600."),  # a whole pair is one character, and stays
        (Starter("Review as Kim", "/review-as kim"),),
    )


def test_a_saved_change_is_offered_at_the_next_ask(tmp_path: Path) -> None:
    offering(tmp_path, {"starters": [KIM]})
    assert prompts(tmp_path) == ["/review-as kim"]
    offering(tmp_path, {"starters": [KIM, LEE]})
    assert prompts(tmp_path) == ["/review-as kim", "/review-as lee"]


def test_a_line_is_offered_for_each_name_the_workspace_holds(tmp_path: Path) -> None:
    root = offering(tmp_path, {"starters": [KIM, EACH]})
    assert prompts(root) == ["/review-as kim"]  # no reviewers yet, and the other line stands
    for name in ("lee", "ada", "a.b-c_2"):
        reviewer(root, name)
    (root / "reviewers" / "no-notes").mkdir()
    (root / "reviewers" / "README.md").write_text("not a reviewer\n", encoding="utf-8")
    offer = conversation_starters(root)
    assert offer is not None
    assert offer.starters == (
        Starter("Review as Kim", "/review-as kim"),
        Starter("Review as a.b-c_2", "/review-as a.b-c_2 --as a.b-c_2"),
        Starter("Review as ada", "/review-as ada --as ada"),
        Starter("Review as lee", "/review-as lee --as lee"),
    )


@pytest.mark.parametrize(
    ("each", "names"),
    [
        ("reviewers/*", ["README.md", "ada", "lee"]),
        ("reviewers/*/", ["ada", "lee"]),  # directories only
        ("./reviewers//*/notes.md", ["ada", "lee"]),
        ("reviewers/l*/notes.md", ["ee"]),
        ("reviewers/ada/*.md", ["notes"]),
        ("*/ada", ["reviewers"]),
        ("nobody/*/notes.md", []),
        pytest.param("*" + "/y" * 2000, [], id="more-parts-than-pathlib-can-follow"),
    ],
)
def test_the_name_is_what_the_star_stands_for(tmp_path: Path, each: str, names: list[str]) -> None:
    for name in ("ada", "lee"):
        reviewer(tmp_path, name)
    (tmp_path / "reviewers" / "README.md").write_text("not a reviewer\n", encoding="utf-8")
    offering(tmp_path, {"starters": [{"each": each, "label": "{name}", "prompt": "{name}"}]})
    assert prompts(tmp_path) == names


@pytest.mark.parametrize("name", ["two words", ".hidden", "-n", "a;b", "a`b", "a\nb", "ünal"])
def test_a_name_that_is_not_one_plain_word_is_left_out(tmp_path: Path, name: str) -> None:
    root = offering(tmp_path, {"starters": [EACH]})
    reviewer(root, "ada")
    try:
        reviewer(root, name)
    except OSError:
        pytest.skip("this file system has no such name")
    assert prompts(root) == ["/review-as ada --as ada"]


@pytest.mark.parametrize(
    "each",
    [
        "reviewers",
        "*/*/notes.md",
        "reviewers/**",
        "../*",
        "reviewers/../../*",
        "/*",
        "..\\*",  # Windows reads the backslash as a separator
        "[ab]*",
        "reviewers/a?a*",
        "",
        7,
    ],
)
def test_a_path_without_one_star_in_the_workspace_is_skipped_and_named(
    tmp_path: Path, each: object, caplog: pytest.LogCaptureFixture
) -> None:
    offering(tmp_path / "ws", {"starters": [{**EACH, "each": each}, KIM]})
    reviewer(tmp_path / "ws", "ada")
    with caplog.at_level(logging.WARNING, logger="zakcode.conversation_starters"):
        assert prompts(tmp_path / "ws") == ["/review-as kim"]
    assert logged(caplog) == [
        ".zakcode/settings.json:conversationStarters.starters[0].each: needs a path in the "
        "workspace with one `*`; skipped"
    ]


def test_a_name_s_braces_stay_as_they_are_in_a_line_without_each(tmp_path: Path) -> None:
    line = {"label": "Say {name}", "prompt": "what does {name} mean", "each": None}
    assert prompts(offering(tmp_path, {"starters": [line]})) == ["what does {name} mean"]


@pytest.mark.parametrize("value", ["/review-as kim", [KIM], {"title": "Pick one"}, 7])
def test_a_value_without_a_list_of_starters_is_skipped_and_named(
    tmp_path: Path, value: object, caplog: pytest.LogCaptureFixture
) -> None:
    offering(tmp_path, {"starters": [KIM]}, file=".claude/settings.json")
    offering(tmp_path, value)
    with caplog.at_level(logging.WARNING, logger="zakcode.conversation_starters"):
        assert prompts(tmp_path) == ["/review-as kim"]  # what the earlier file declares stands
    assert logged(caplog) == [
        ".zakcode/settings.json:conversationStarters: expected an object with a "
        "`starters` list; skipped"
    ]


def test_an_entry_without_a_label_and_a_prompt_is_skipped_and_named(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bad = [{"label": "No prompt"}, {"label": "  ", "prompt": "/x"}, {"label": 1, "prompt": 2}, "/x"]
    offering(tmp_path, {"title": 5, "text": "Words.", "starters": [*bad, KIM]})
    with caplog.at_level(logging.WARNING, logger="zakcode.conversation_starters"):
        offer = conversation_starters(tmp_path)
    assert offer == ConversationStarters(
        "", ("Words.",), (Starter("Review as Kim", "/review-as kim"),)
    )
    where = ".zakcode/settings.json:conversationStarters"
    assert logged(caplog) == [
        f"{where}.title: not text; left out",
        *(f"{where}.starters[{i}]: needs a label and a prompt; skipped" for i in range(len(bad))),
    ]


@pytest.mark.parametrize(
    "broken",
    [b"{not json", b'{"a": 1}\xff', b"9" * 5000, b"[" * 100_000, b"[]"],
    ids=["not-json", "not-utf8", "huge-number", "deep", "not-an-object"],
)
def test_a_settings_file_that_cannot_be_read_costs_nothing(tmp_path: Path, broken: bytes) -> None:
    offering(tmp_path, {"starters": [KIM]}, file=".claude/settings.json")
    (tmp_path / ".zakcode").mkdir()
    (tmp_path / ".zakcode" / "settings.json").write_bytes(broken)
    assert prompts(tmp_path) == ["/review-as kim"]
