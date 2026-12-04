"""Zak Code imports litellm without litellm's own ``.env`` load (ADR-0437).

Every case runs in a fresh interpreter whose environment names no ``LITELLM_MODE`` unless the case
sets one: the suite's own environment may name one, and a child that inherited it would prove
nothing. The child counts the calls made to ``dotenv.load_dotenv`` while the module is imported.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from zakcode.providers import _env

_ROOT = Path(__file__).resolve().parent.parent

_PROBE = """
import importlib, json, os, sys

import dotenv

calls = []
dotenv.load_dotenv = lambda *args, **kwargs: calls.append(1)
importlib.import_module(sys.argv[1])
print(json.dumps({"litellm_imported": "litellm" in sys.modules, "dotenv_loads": len(calls),
                  "mode_after": os.environ.get("LITELLM_MODE")}))
"""


def _import_in_fresh_interpreter(module: str, **extra: str) -> Any:
    env = {k: v for k, v in os.environ.items() if k != "LITELLM_MODE"}
    env.update(
        PYTHONPATH=str(_ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        LITELLM_LOG="ERROR",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        **extra,
    )
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, module],
        capture_output=True,
        text=True,
        timeout=100,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


@pytest.mark.parametrize("module", ["zakcode", "zakcode.providers", "zakcode.cli"])
def test_importing_zakcode_runs_no_dotenv_load_and_leaves_no_mode_behind(module: str) -> None:
    seen = _import_in_fresh_interpreter(module)
    assert seen == {"litellm_imported": True, "dotenv_loads": 0, "mode_after": None}


def test_a_mode_the_environment_names_is_kept() -> None:
    # Also the control on the count: in DEV, litellm's own calls are seen.
    seen = _import_in_fresh_interpreter("zakcode.providers", LITELLM_MODE="DEV")
    assert seen["mode_after"] == "DEV"
    assert seen["dotenv_loads"] >= 1


@pytest.mark.parametrize("mode", ["DEV", "PRODUCTION", ""])
def test_the_context_leaves_a_named_mode_alone(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_MODE", mode)
    with _env.litellm_import_mode():
        inside = os.environ.get("LITELLM_MODE")
    # Locals first: a failing assert that reads ``os.environ`` can print the environment.
    after = os.environ.get("LITELLM_MODE")
    assert (inside, after) == (mode, mode)


def test_the_context_takes_its_mode_back_when_the_import_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LITELLM_MODE", raising=False)
    inside = None
    with pytest.raises(ImportError), _env.litellm_import_mode():
        inside = os.environ.get("LITELLM_MODE")
        raise ImportError("litellm could not be imported")
    present = "LITELLM_MODE" in os.environ
    assert inside == "PRODUCTION"
    assert not present
