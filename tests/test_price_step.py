"""A price step that litellm's own calculation loses (ADR-0496).

Some models bill a long prompt at a higher rate, all of it, once it passes a length. litellm's price
map names such a step (``input_cost_per_token_above_100k_tokens``), but ``cost_per_token`` knows a
fixed list of them: a ``claude-haiku-5-5`` prompt above 100,000 tokens was priced at a fifth of what
is billed, and the budget meter trusts the figure. These tests pin that the map's step is the price.

Hermetic: no network, no credentials (the shipped price snapshot prices the models).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import zakcode.providers.litellm_provider as lp
from zakcode.providers.litellm_provider import LiteLLMProvider

HAIKU = "anthropic/claude-haiku-5-5"
STEP = 100_000


def _rate(name: str, model: str = "claude-haiku-5-5") -> float:
    """A rate as the map has it, so that a price that moves does not turn a test red."""
    rate = lp.litellm.model_cost[model][name]
    assert rate
    return float(rate)


def _price(prompt: int, completion: int = 0, read: int = 0, written: int = 0, **kw: Any) -> float:
    cost = LiteLLMProvider._litellm_token_cost(
        kw.get("model", HAIKU), prompt, completion, read, written
    )
    assert cost is not None
    return cost


def test_the_whole_prompt_is_priced_at_the_step_it_passed() -> None:
    base, stepped = (
        _rate("input_cost_per_token"),
        _rate("input_cost_per_token_above_100k_tokens"),
    )
    assert stepped > base
    assert _price(STEP) == pytest.approx(STEP * base)
    assert _price(STEP + 1) == pytest.approx((STEP + 1) * stepped)


def test_what_is_read_written_and_answered_is_priced_at_the_step_too() -> None:
    # The prompt's length decides, and the parts read from the cache are part of that length.
    assert _price(130_000, completion=2_000, read=110_000, written=15_000) == pytest.approx(
        5_000 * _rate("input_cost_per_token_above_100k_tokens")
        + 110_000 * _rate("cache_read_input_token_cost_above_100k_tokens")
        + 15_000 * _rate("cache_creation_input_token_cost_above_100k_tokens")
        + 2_000 * _rate("output_cost_per_token_above_100k_tokens")
    )


def test_litellm_alone_still_loses_the_step() -> None:
    # The control. If this ever fails, litellm reads the step itself, and _step_litellm_drops only
    # has to stay for the steps it still loses.
    alone = sum(lp.litellm.cost_per_token(model=HAIKU, prompt_tokens=130_000, completion_tokens=0))
    assert alone == pytest.approx(130_000 * _rate("input_cost_per_token"))


def test_a_step_lost_in_part_is_taken_from_the_map_whole() -> None:
    # litellm hands on the 272k step's input and read rates of this model, and not its write rate.
    model, above = "gpt-6-luna", "_above_272k_tokens"
    assert _price(300_000, read=200_000, written=100_000, model=f"openai/{model}") == pytest.approx(
        200_000 * _rate(f"cache_read_input_token_cost{above}", model)
        + 100_000 * _rate(f"cache_creation_input_token_cost{above}", model)
    )


@pytest.mark.parametrize("prompt", [150_000, 250_000])
def test_a_step_litellm_reads_is_left_to_litellm(prompt: int) -> None:
    model = "gemini/gemini-2.5-pro"
    assert _rate("input_cost_per_token_above_200k_tokens", model), "premise: a step litellm knows"
    assert LiteLLMProvider._step_litellm_drops(model, prompt) is None
    asked = {"model": model, "prompt_tokens": prompt, "completion_tokens": 100}
    assert _price(prompt, 100, model=model) == sum(lp.litellm.cost_per_token(**asked))


@pytest.mark.parametrize(
    ("prompt", "rate"), [(500, 1e-6), (501, 2e-6), (32_000, 2e-6), (32_001, 3e-6), (300_000, 4e-6)]
)
def test_the_highest_step_passed_is_the_one(
    monkeypatch: pytest.MonkeyPatch, prompt: int, rate: float
) -> None:
    entry = {
        "input_cost_per_token": 1e-6,
        "input_cost_per_token_above_500_tokens": 2e-6,  # a step may be named without its k
        "input_cost_per_token_above_32k_tokens": 3e-6,
        "input_cost_per_token_above_256k_tokens": 4e-6,
        "input_cost_per_token_above_1k_tokens_batches": 9e-6,  # another service's rate
        "input_cost_per_token_above_2k_tokens": None,  # a name without a rate is no step
        "output_cost_per_token": 5e-6,  # no step of its own: its one rate holds
    }
    monkeypatch.setitem(lp.litellm.model_cost, "a-model", entry)
    known = {"key": "a-model", "input_cost_per_token": 1e-6, "output_cost_per_token": 5e-6}
    monkeypatch.setattr(lp.litellm, "get_model_info", lambda model: dict(known))
    step = LiteLLMProvider._step_litellm_drops("a-model", prompt)
    assert (step or known)["input_cost_per_token"] == rate
    assert (step or known)["output_cost_per_token"] == 5e-6


@pytest.mark.parametrize("model", ["", "openai/some-model-of-my-own"])
def test_a_model_without_a_price_stays_without_one(model: str) -> None:
    assert LiteLLMProvider._step_litellm_drops(model, 500_000) is None
    assert LiteLLMProvider._litellm_token_cost(model, 500_000, 0) is None


def _extract(prompt: int, reported: float | None) -> float:
    """The cost booked for one response, whole (litellm put its own cost on it) or streamed."""
    usage = SimpleNamespace(prompt_tokens=prompt, completion_tokens=0, total_tokens=prompt)
    hidden = {} if reported is None else {"response_cost": reported}
    response = SimpleNamespace(choices=[], usage=usage, model=HAIKU, _hidden_params=hidden)
    return LiteLLMProvider._extract_usage(response).cost_usd


@pytest.mark.parametrize("whole", [True, False])
def test_a_long_call_is_booked_at_the_step(whole: bool) -> None:
    # A whole response brings the cost litellm worked out without the step; a stream brings none.
    low = 130_000 * _rate("input_cost_per_token")
    billed = 130_000 * _rate("input_cost_per_token_above_100k_tokens")
    assert _extract(130_000, low if whole else None) == pytest.approx(billed)


def test_a_cost_the_backend_names_is_never_lowered_and_a_short_one_never_touched() -> None:
    assert _extract(130_000, 5.0) == 5.0
    assert _extract(90_000, 0.000_123) == 0.000_123
