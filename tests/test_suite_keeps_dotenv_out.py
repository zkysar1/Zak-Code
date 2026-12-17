"""The suite's two guards against a developer's ``.env`` (``tests/conftest.py``): litellm loads
none while it is imported, and what one test loads never reaches the next.

CI's checkout has no ``.env``, so these hold both guards in place without one. Each ``and_`` test
reads what the test before it left behind; pytest runs a module's tests in the order written.
"""

from __future__ import annotations

import os
from pathlib import Path

import litellm
import pytest

from zakcode import config

_CANARY = "ZC_SUITE_DOTENV_CANARY"


def test_litellm_loads_no_dotenv_of_its_own() -> None:
    mode = os.environ.get("LITELLM_MODE")
    assert mode == "PRODUCTION"
    # What litellm read while it was imported: a mode set after the imports comes too late.
    assert litellm.litellm_mode == "PRODUCTION"


def test_a_test_may_load_a_dotenv_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(f"{_CANARY}=1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    config.load_settings()
    value = os.environ.get(_CANARY)
    assert value == "1"
    assert config.env_source(_CANARY) == "workspace .env"


def test_and_the_next_test_sees_nothing_of_it(monkeypatch: pytest.MonkeyPatch) -> None:
    present = _CANARY in os.environ  # a bare ``in`` would print the environment when it fails
    assert not present
    assert config.env_source(_CANARY) == "not set"
    monkeypatch.setenv(_CANARY, "2")
    assert config.env_source(_CANARY) == "env"


def test_a_test_may_change_what_a_dotenv_exported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(f"{_CANARY}=1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    config.load_settings()
    # monkeypatch remembers the exported value and puts it back when this test ends.
    monkeypatch.setenv(_CANARY, "2")


def test_and_the_change_leaves_nothing_behind() -> None:
    present = _CANARY in os.environ
    assert not present
    assert config.env_source(_CANARY) == "not set"
