"""Zak Code imports litellm without litellm's own ``.env`` load (ADR-0437).

The import cases run in a fresh interpreter, given only the environment names it needs: no
``LITELLM_MODE`` unless the case sets one, since a child that inherited one would prove nothing, and
no key, since a failing case can print what the child was given. The child counts the calls made to
``dotenv.load_dotenv`` while the module is imported. The other cases enter the context in process.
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


#: The names a fresh interpreter needs from this environment, and no others: a failing assertion
#: or a timed-out child can print the frames that hold what the child was given.
_CHILD_NEEDS = (
    "APPDATA",
    "COMSPEC",
    "HOME",
    "HOMEDRIVE",
    "HOMEPATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "LD_LIBRARY_PATH",
    "LOCALAPPDATA",
    "PATH",
    "PATHEXT",
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "USERPROFILE",
    "WINDIR",
    "ZAKCODE_HOME",
)


def _child_env(mode: str | None) -> dict[str, str]:
    env = {name: os.environ[name] for name in _CHILD_NEEDS if name in os.environ}
    env.update(
        PYTHONPATH=str(_ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        LITELLM_LOG="ERROR",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
    )
    if mode is not None:
        env["LITELLM_MODE"] = mode
    return env


# No ``**kwargs`` here: pytest 9.0.3 prints the locals after one as arguments, the child's
# environment among them.
def _import_in_fresh_interpreter(module: str, mode: str | None = None) -> Any:
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, module],
        capture_output=True,
        text=True,
        timeout=100,
        env=_child_env(mode),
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
    seen = _import_in_fresh_interpreter("zakcode.providers", "DEV")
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
