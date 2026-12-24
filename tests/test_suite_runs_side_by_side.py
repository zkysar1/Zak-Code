"""The whole suite runs in workers, and a test that hangs still ends the run (ADR-0466).

CI and ``uv run poe check`` have to use the same options: a test that breaks only next to another
file must break before the push too.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TOOLS = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]
SUITE = TOOLS["poe"]["tasks"]["test"]


def test_ci_runs_the_suite_as_poe_check_does() -> None:
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    steps = [str(step.get("run", "")) for step in ci["jobs"]["verify"]["steps"]]
    suites = [run for run in steps if "pytest" in run]
    assert len(suites) == 2  # Linux and Windows
    for command in (*suites, TOOLS["poe"]["tasks"]["cov"]):
        assert f"{SUITE} " in command
    assert " -n " in SUITE


def test_a_test_that_hangs_fails_once_and_the_log_shows_where(tmp_path: Path) -> None:
    """Without ``--max-worker-restart=0`` each new worker is handed the same file, and hangs too."""
    limits = TOOLS["pytest"]["ini_options"]
    assert limits["faulthandler_timeout"] < limits["timeout"]  # the stacks come before the end
    (tmp_path / "pytest.ini").write_text(
        f"[pytest]\ntimeout = 4\ntimeout_method = {limits['timeout_method']}\n"
        "faulthandler_timeout = 2\n",
        encoding="utf-8",
    )
    (tmp_path / "test_other.py").write_text("def test_other(): pass\n", encoding="utf-8")
    (tmp_path / "test_stuck.py").write_text(
        "import time\n\n\ndef test_stuck():\n    time.sleep(60)\n", encoding="utf-8"
    )
    run = subprocess.run(
        [sys.executable, "-m", *shlex.split(SUITE)],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=100,
    )
    crashed = re.findall(r"^worker '\w+' crashed while running '(.+)'$", run.stdout, re.M)
    assert crashed == ["test_stuck.py::test_stuck"], run.stdout
    assert "in test_stuck" in run.stdout, run.stdout
    assert "1 failed, 1 passed" in run.stdout, run.stdout
    assert run.returncode == 1
