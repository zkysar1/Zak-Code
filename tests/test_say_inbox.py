"""Unit tests for the shared say-inbox contract (``zakcode.session.say_inbox``)."""

from __future__ import annotations

import codecs
from pathlib import Path

import pytest

from zakcode.session.say_inbox import (
    peek_say,
    read_say,
    requeue_say,
    say_path,
    say_pending,
    write_say,
)


def test_write_then_read_is_exactly_once(tmp_path: Path) -> None:
    inbox = say_path(tmp_path)
    assert write_say(inbox, "hello")
    assert say_pending(inbox)
    assert read_say(inbox) == "hello"
    assert not say_pending(inbox)
    assert read_say(inbox) is None


def test_single_slot_refuses_second_write(tmp_path: Path) -> None:
    inbox = say_path(tmp_path)
    assert write_say(inbox, "first")
    assert not write_say(inbox, "second")
    assert read_say(inbox) == "first"
    assert write_say(inbox, "second")


def test_requeue_skipped_when_newer_message_pending(tmp_path: Path) -> None:
    inbox = say_path(tmp_path)
    assert write_say(inbox, "newer")
    requeue_say(inbox, "older-recovered")
    assert read_say(inbox) == "newer"


def test_requeue_restores_message_into_empty_slot(tmp_path: Path) -> None:
    inbox = say_path(tmp_path)
    requeue_say(inbox, "recovered")
    assert read_say(inbox) == "recovered"


def test_write_creates_parent_and_read_strips(tmp_path: Path) -> None:
    inbox = say_path(tmp_path / "deep" / "workspace")
    assert write_say(inbox, "  padded  ")
    assert read_say(inbox) == "padded"


def test_empty_file_reads_as_no_say(tmp_path: Path) -> None:
    inbox = say_path(tmp_path)
    inbox.write_text("\n", encoding="utf-8")
    assert read_say(inbox) is None
    assert not inbox.exists()


@pytest.mark.parametrize(
    ("mark", "encoding"),
    [
        (b"", "utf-8"),
        (codecs.BOM_UTF8, "utf-8"),
        (codecs.BOM_UTF16_LE, "utf-16-le"),
        (codecs.BOM_UTF16_BE, "utf-16-be"),
    ],
)
def test_a_message_is_read_as_a_shell_on_windows_writes_it(
    tmp_path: Path, mark: bytes, encoding: str
) -> None:
    inbox = say_path(tmp_path)
    inbox.write_bytes(mark + "grüße\r\nzwei Zeilen\r\n".encode(encoding))
    assert read_say(inbox) == "grüße\nzwei Zeilen"
    assert not inbox.exists()


def test_a_carriage_return_alone_ends_a_line(tmp_path: Path) -> None:
    say_path(tmp_path).write_bytes(b"one\rtwo\r")
    assert read_say(say_path(tmp_path)) == "one\ntwo"


@pytest.mark.parametrize(("raw", "text"), [(b"\xef\xbb\xbfhello\r\n", "hello"), (b" \n", "")])
def test_a_look_leaves_the_message_there(tmp_path: Path, raw: bytes, text: str) -> None:
    inbox = say_path(tmp_path)
    assert peek_say(inbox) is None
    inbox.write_bytes(raw)
    assert peek_say(inbox) == text
    assert inbox.read_bytes() == raw


@pytest.mark.parametrize("raw", [b"\xffhello", b"\xff\xfeh\x00\x00\xd8", b"\xc3"])
def test_no_file_stays_in_the_slot_because_it_is_no_text(tmp_path: Path, raw: bytes) -> None:
    """One that did would close the slot for good: nobody could send another message."""
    inbox = say_path(tmp_path)
    inbox.write_bytes(raw)
    assert read_say(inbox)
    assert not inbox.exists()


def test_interrupt_request_take_idempotent(tmp_path: Path) -> None:
    from zakcode.session.say_inbox import interrupt_path, request_interrupt, take_interrupt

    sig = interrupt_path(tmp_path)
    assert not take_interrupt(sig)
    request_interrupt(sig)
    request_interrupt(sig)  # idempotent — two asks are one stop
    assert take_interrupt(sig)
    assert not take_interrupt(sig)
