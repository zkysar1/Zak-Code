"""A new install gets the litellm that this suite runs with (ADR-0508).

An install by the README and ``zakcode update`` of one resolve ``pyproject.toml`` and never read
``uv.lock``. While that asked for a range, they took the newest litellm of the day, which no test
had run with, and three times in two weeks this code did not work with it. These tests hold what
``pyproject.toml`` asks for; the two model calls in ``tests/test_update_e2e.py`` show that an
install made from it can use it.

Hermetic: it reads ``pyproject.toml`` and ``uv.lock`` and nothing else.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

ROOT = Path(__file__).resolve().parents[1]
PROJECT: dict[str, Any] = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
    "project"
]
DECLARED = {found.name: found for found in map(Requirement, PROJECT["dependencies"])}


def _locked(name: str) -> str:
    packages = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    [version] = [package["version"] for package in packages if package["name"] == name]
    return str(version)


def test_litellm_is_one_exact_release_and_it_is_the_locks() -> None:
    assert str(DECLARED["litellm"].specifier) == f"=={_locked('litellm')}"


def test_the_mcp_sdk_is_asked_for_by_name() -> None:
    """It came with litellm's own ``mcp`` extra, which the pinned release does not have."""
    assert DECLARED["mcp"].marker is None


def test_a_python_without_a_build_of_fastuuid_is_left_out() -> None:
    """uv reads the limit for a new install and fetches a Python that fits. An update keeps the
    Python it runs on, whatever the limit says, and has to stop while uv only resolves: by the time
    a build fails, uv has deleted the old install."""
    assert not SpecifierSet(PROJECT["requires-python"]).contains("3.15.0")
    left_out = DECLARED["fastuuid"]
    assert not left_out.specifier.contains(_locked("fastuuid"))
    assert left_out.marker is not None
    pythons = ("3.11", "3.14", "3.15")
    assert [p for p in pythons if left_out.marker.evaluate({"python_version": p})] == ["3.15"]
