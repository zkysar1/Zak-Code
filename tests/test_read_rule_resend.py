"""A plain ask for a rule the model holds gets its text again, marked, before a pointer (ADR-0429).

Measured over 24 hours to 2026-11-29T07:40Z on eleven worker sessions on one local model: the same
rule was asked again within three tool calls after 388 of 709 pointers and after 27 of 437 texts.
So a window answers a held rule with its text ``_MAX_RESENDS`` more times, numbered from copy 2,
and the pointers of ADR-0372, ADR-0379 and ADR-0387 answer only past that. These cases pin the
resends at the tool, at ``would_point`` (so the lookup-only bound of ADR-0399 never refuses one),
and through both turn paths of the loop.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_read_rule_tool import _loop, _outputs
from tests.test_rule_reask import _ask, _ctx, _pinned, _registry, _text
from zakcode.tools.builtins.read_rule import (
    _MAX_RESENDS,
    ALREADY_READ,
    JUST_ASKED,
    REFRESH_HEAD,
    RESENT_HEAD,
    would_point,
)


def _copy(registry, name: str, n: int) -> str:
    return RESENT_HEAD.format(n=n, name=name) + _text(registry, name)


def _pointer(n: int = 1) -> str:
    return ALREADY_READ.format(n=n, name="alpha-rule", step="", summary=" Its summary: Alpha")


def test_the_window_sends_two_copies_more() -> None:
    assert _MAX_RESENDS == 2


def test_a_held_rule_gets_its_text_again_marked_as_copy_two() -> None:
    registry = _registry()
    first = _text(registry, "alpha-rule")
    res = _ask(_ctx(registry, held=(first,), last=first), "alpha-rule")
    assert res.output == _copy(registry, "alpha-rule", 2)
    assert res.verbatim
    assert not res.is_error
    assert not (res.data or {}).get("rule_pointer")


def test_the_next_ask_gets_copy_three_then_the_pointer() -> None:
    registry = _registry()
    first, two = _text(registry, "alpha-rule"), _copy(registry, "alpha-rule", 2)
    third = _ask(_ctx(registry, held=(first, two)), "alpha-rule")
    assert third.output == _copy(registry, "alpha-rule", 3)
    three = third.output
    fourth = _ask(_ctx(registry, held=(first, two, three)), "alpha-rule")
    assert fourth.output == _pointer(1)
    assert not fourth.verbatim


def test_right_after_its_own_pointer_past_the_copies_the_firmer_line_answers() -> None:
    registry = _registry()
    held = (_text(registry, "alpha-rule"), _copy(registry, "alpha-rule", 2))
    held += (_copy(registry, "alpha-rule", 3), _pointer(1))
    res = _ask(_ctx(registry, held=held, last=_pointer(1)), "alpha-rule")
    assert res.output == JUST_ASKED.format(n=2, name="alpha-rule", step="")


def test_a_compaction_that_took_the_copies_starts_the_count_over() -> None:
    """The count is read from the conversation: with only the first text left, copy 2 goes out."""
    registry = _registry()
    res = _ask(_ctx(registry, held=(_text(registry, "alpha-rule"),)), "alpha-rule")
    assert res.output.startswith(RESENT_HEAD.format(n=2, name="alpha-rule"))


def test_another_rules_copies_do_not_count() -> None:
    registry = _registry()
    held = (_text(registry, "alpha-rule"), _copy(registry, "error-response", 2))
    held += (_copy(registry, "error-response", 3),)
    res = _ask(_ctx(registry, held=held), "alpha-rule")
    assert res.output == _copy(registry, "alpha-rule", 2)


def test_a_pinned_rule_gets_its_text_on_its_first_ask_in_a_window() -> None:
    registry = _registry()
    res = _ask(_ctx(registry))
    assert res.output == _text(registry, "error-response")
    assert res.verbatim


def test_a_pinned_rule_then_gets_two_copies_and_then_its_line() -> None:
    registry = _registry()
    first = _text(registry, "error-response")
    two = _ask(_ctx(registry, held=(first,)))
    assert two.output == _copy(registry, "error-response", 2)
    three = _ask(_ctx(registry, held=(first, two.output)))
    assert three.output == _copy(registry, "error-response", 3)
    line = _ask(_ctx(registry, held=(first, two.output, three.output)))
    assert line.output == _pinned(1)


def test_a_refresh_is_answered_as_before() -> None:
    """ADR-0413 unchanged: the first refresh of a held rule sends the text marked as a refresh."""
    registry = _registry()
    first = _text(registry, "alpha-rule")
    res = _ask(_ctx(registry, held=(first,)), "alpha-rule", refresh=True)
    assert res.output == REFRESH_HEAD.format(name="alpha-rule") + first


def test_would_point_is_false_for_every_copy_and_true_past_them() -> None:
    registry = _registry()
    first, two = _text(registry, "alpha-rule"), _copy(registry, "alpha-rule", 2)
    three = _copy(registry, "alpha-rule", 3)
    ask = {"name": "alpha-rule"}
    assert not would_point(ask, _ctx(registry, held=(first,)))
    assert not would_point(ask, _ctx(registry, held=(first, two)))
    assert would_point(ask, _ctx(registry, held=(first, two, three)))
    assert not would_point({"name": "error-response"}, _ctx(registry))


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_the_loop_sends_the_text_then_two_copies_then_the_pointer(
    tmp_path: Path, streaming: bool
) -> None:
    """Five reads in a row through each turn path. The doom-loop guard declines the third
    identical batch, so the assertions read the answers in order without fixing positions."""
    loop = _loop(tmp_path, "r1", "r2", "r3", "r4", "r5")
    if streaming:
        async for _event in loop.astream_turn("go"):
            pass
    else:
        await loop.arun_turn("go")
    outputs = [o for o in _outputs(loop) if "alpha" in o]
    texts = [o for o in outputs if "Always do the alpha thing." in o]
    assert texts[0].startswith("# alpha-rule\n")
    assert [t.split("]", 1)[0] for t in texts[1:]] == ["[sent again; copy 2", "[sent again; copy 3"]
    assert outputs[-1] == _pointer(1)
