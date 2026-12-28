"""The terminal offers a workspace's first lines on a chat with nothing in it (ADR-0473).

The web page's offer, in the terminal: under the welcome box and after ``/clear``, the two places a
chat starts empty, and never on a resumed chat. Elsewhere nothing new is printed.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from rich.console import Console

import zakcode
from tests.test_cli_chat import FakeAgent, runner
from tests.test_conversation_starters import KIM, OFFER, offering
from zakcode.cli import _print_starters, app
from zakcode.cli._theme import ZAK_THEME
from zakcode.session.store import Session, SessionStore


def _printed(workspace: Path) -> list[str]:
    console = Console(file=io.StringIO(), width=120, theme=ZAK_THEME, color_system=None)
    _print_starters(console, workspace)
    out = console.file.getvalue()  # type: ignore[attr-defined]
    assert isinstance(out, str)
    return [line.strip() for line in out.splitlines()]


def test_the_offer_prints_the_title_each_line_to_type_and_the_words(tmp_path: Path) -> None:
    assert _printed(offering(tmp_path)) == [
        "Pick a reviewer before you ask",
        "/review-as kim   Review as Kim",
        "/review-as lee   Review as Lee",
        "Each reviewer knows this code.",
        "A question typed first is answered without one.",
    ]


def test_lines_alone_are_offered_without_a_title(tmp_path: Path) -> None:
    assert _printed(offering(tmp_path, {"starters": [KIM]})) == ["/review-as kim   Review as Kim"]


def test_a_workspace_that_offers_nothing_prints_nothing_new(tmp_path: Path) -> None:
    assert _printed(tmp_path) == []
    assert _printed(offering(tmp_path, {**OFFER, "starters": []})) == []


@pytest.mark.parametrize(
    ("resume", "typed", "offers"),
    [(False, "/exit\n", 1), (False, "/clear\n/exit\n", 2), (True, "/exit\n", 0)],
    ids=["new-chat", "after-clear", "resumed"],
)
def test_the_chat_offers_them_where_a_chat_starts_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool, typed: str, offers: int
) -> None:
    monkeypatch.chdir(offering(tmp_path))  # the workspace the chat runs in
    monkeypatch.setattr(zakcode, "Agent", FakeAgent)
    args = []
    if resume:  # a chat saved in the store the conftest roots in tmp_path
        saved = Session(cwd=str(tmp_path), model="scripted/test")
        SessionStore().save(saved)
        args = ["--session", saved.id]
    result = runner.invoke(app, ["cli", *args], input=typed)
    assert result.exit_code == 0, result.output
    assert result.output.count("Pick a reviewer before you ask") == offers
