"""The bundled CA trust store must not carry roots the bundle has since removed.

uv.lock pins certifi 2026.11.20 (previous pin was 2026.5.20). The older bundle still
contained ``emSign ECC Root CA - G3``; certifi removed it in a later release (2026.5.20
and below are affected). This test pins the guarantee the upgrade buys: the trust store
the runtime actually uses no longer carries that root, so any TLS verification path
that goes through the default bundle cannot trust it.
"""

from __future__ import annotations

import re
from importlib.metadata import version

import certifi
import pytest

# Roots the pinned bundle must NOT carry anymore. Each entry is (marker in the PEM
# file, version in which certifi first dropped it).
_REMOVED_ROOTS = [
    ("emSign ECC Root CA - G3", "2026.10.19"),
]


def _pin_meets_min(pin: str, minimum: str) -> bool:
    def parts(value: str) -> tuple[int, int, int]:
        return tuple(int(x) for x in re.match(r"(\d+)\.(\d+)\.(\d+)", value).groups())

    return parts(pin) >= parts(minimum)


def test_pinned_certifi_is_new_enough_to_drop_removed_roots() -> None:
    """The lock must resolve to a certifi release that removed the revoked roots."""
    pin = version("certifi")
    _, earliest = _REMOVED_ROOTS[0]
    assert _pin_meets_min(pin, earliest), (
        f"certifi {pin} predates {earliest}; the bundle still carries removed roots"
    )


def test_bundled_trust_store_carries_no_removed_roots() -> None:
    """The actual CA file the runtime trusts must not contain the removed roots.

    A version bump alone is not the guarantee: the file is what OpenSSL-style
    verification loads. Scan the bundled PEM directly.
    """
    pem = certifi.contents()
    for marker, earliest in _REMOVED_ROOTS:
        assert marker not in pem, (
            f"certifi {version('certifi')} still bundles {marker!r} (removed in {earliest})"
        )


def test_removed_roots_absent_even_when_matching_case_insensitively() -> None:
    """PEM subject lines can differ in case between bundles; the check must hold anyway."""
    pem = certifi.contents()
    for marker, earliest in _REMOVED_ROOTS:
        assert marker.lower() not in pem.lower(), (
            f"case-insensitive match found {marker!r} in the bundle (removed in {earliest})"
        )


@pytest.mark.parametrize(
    "pin,expected", [("2026.5.20", False), ("2026.10.19", True), ("2026.11.20", True)]
)
def test_pin_comparison(pin: str, expected: bool) -> None:
    assert _pin_meets_min(pin, "2026.10.19") is expected
