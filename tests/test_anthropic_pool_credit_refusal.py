"""ADR-0323, rule 4: which 400 responses the pool reads as a spent account.

The API answers with a 400 when usage reaches a spend limit the account's owner set, in an
organization form and a workspace form
(https://platform.claude.com/docs/en/api/rate-limits, "Setting your own spend limit"). The pool
reads a 400 as a credit refusal when its message says the balance is too low, or when the message,
lower-cased, holds both "reached your specified" and "api usage limit".

The shared policy vectors run two messages that open as the page documents and one message that
holds a single phrase. This file pins the rest of the clause one atom at a time: the status test,
each phrase on its own, the letter case, the order of the phrases and the line they are on, the
tier's own cap message (a 429, which is not a credit refusal), a missing message, and the balance
clause that shares the status test and the letter case.
"""

from __future__ import annotations

import pytest

from zakcode.providers.anthropic_pool import Pool

# The page documents the opening of each message and says the message states when access resumes;
# the sentence after the opening is the shared vectors' own.
_ORGANIZATION = (
    "You have reached your specified API usage limits. You will regain access on 2026-11-01 at "
    "00:00 UTC."
)
_WORKSPACE = (
    "You have reached your specified workspace API usage limits. You will regain access on "
    "2026-11-01 at 00:00 UTC."
)

# The tier's own monthly cap: an HTTP 429 ``rate_limit_error`` with this message
# (https://platform.claude.com/docs/en/api/rate-limits, "Reaching your spend cap").
_TIER_CAP = (
    "You have reached your API usage limits: your organization has crossed its monthly API usage "
    "threshold, set based on your organization's API tier. You will regain access on 2026-09-01 "
    "at 00:00 UTC."
)

_CASES: list[tuple[str, int, str | None, str | None, bool]] = [
    # id, status, error type, message, whether the pool reads it as a credit refusal
    ("organization_limit", 400, "invalid_request_error", _ORGANIZATION, True),
    ("workspace_limit", 400, "invalid_request_error", _WORKSPACE, True),
    ("any_letter_case_upper", 400, None, _ORGANIZATION.upper(), True),
    ("any_letter_case_lower", 400, None, _ORGANIZATION.lower(), True),
    # The rule tests the stem "api usage limit", so a message that ends there still counts.
    (
        "the_second_phrase_is_a_stem",
        400,
        None,
        "You have reached your specified API usage limit.",
        True,
    ),
    ("first_phrase_alone", 400, None, "You have reached your specified rate.", False),
    (
        "second_phrase_alone",
        400,
        None,
        "Your request exceeds the API usage limits of this model.",
        False,
    ),
    # The status test comes first: the same text on another status moves nothing.
    ("a_429_with_the_text", 429, "rate_limit_error", _ORGANIZATION, False),
    ("a_500_with_the_text", 500, None, _ORGANIZATION, False),
    ("a_401_with_the_text", 401, "authentication_error", _ORGANIZATION, False),
    ("a_402_without_billing_error_with_the_text", 402, None, _ORGANIZATION, False),
    ("a_403_with_the_text", 403, "permission_error", _ORGANIZATION, False),
    # The tier's own cap opens "You have reached your API usage limits", with no "specified": a
    # different response, and not a credit refusal on either status.
    ("the_tier_cap_response", 429, "rate_limit_error", _TIER_CAP, False),
    ("the_tier_cap_message_on_a_400", 400, None, _TIER_CAP, False),
    (
        "the_second_phrase_needs_the_word_api",
        400,
        None,
        "You reached your specified usage limit.",
        False,
    ),
    # Both phrases have to be there, in either order and on any line.
    (
        "either_order",
        400,
        None,
        "The API usage limits you set were hit: you have reached your specified cap.",
        True,
    ),
    ("across_lines", 400, None, "You have reached your specified\nAPI usage limits.", True),
    # The balance clause shares the status test and the letter case.
    ("balance_too_low", 400, None, "Your credit balance is too low to access the API.", True),
    ("balance_too_low_any_letter_case", 400, None, "YOUR CREDIT BALANCE IS TOO LOW.", True),
    ("balance_too_low_on_a_429", 429, "rate_limit_error", "Your credit balance is too low.", False),
    ("no_message", 400, None, None, False),
    ("empty_message", 400, None, "", False),
]


@pytest.mark.parametrize(
    ("status", "error_type", "message", "expected"),
    [pytest.param(*row[1:], id=row[0]) for row in _CASES],
)
def test_a_400_is_a_credit_refusal_when_it_says_so(
    status: int, error_type: str | None, message: str | None, expected: bool
) -> None:
    assert Pool.is_credit_refusal(status, error_type, message) is expected
