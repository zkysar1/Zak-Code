"""The suite keeps a developer's ``.env`` out of the test run (``tests/conftest.py``).

CI's checkout has no ``.env``, so these hold both guards in place without one. The last test reads
what the one before it left behind; pytest runs a module's tests in the order they are written.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from zakcode import config

_CANARY = "ZC_SUITE_DOTENV_CANARY"


def test_litellm_loads_no_dotenv_of_its_own() -> None:
    assert os.environ.get("LITELLM_MODE") == "PRODUCTION"


def test_a_test_may_load_a_dotenv_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(f"{_CANARY}=1\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    config.load_settings()
    assert os.environ.get(_CANARY) == "1"
    assert config.env_source(_CANARY) == "workspace .env"


def test_and_the_next_test_sees_nothing_of_it(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _CANARY not in os.environ
    assert config.env_source(_CANARY) == "not set"
    monkeypatch.setenv(_CANARY, "2")
    assert config.env_source(_CANARY) == "env"
