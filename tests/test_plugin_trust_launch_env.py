"""Plugin trust comes from the environment a process was launched with, not from a ``.env`` file
(ADR-0446).

``ZAKCODE_TRUSTED_PLUGINS`` lets a plugin's code run in the process, and a repository can ship
both a ``.env`` and a ``.zakcode/plugins`` directory of its own. The child-process tests below plant
such a repository in a temporary directory and start a fresh interpreter in it: the grant is read
when ``zakcode`` is first imported, so only a process that imports it afresh shows what the read
does.
Each child is handed the source tree to import and reports the file it imported, so an editable
install of some other checkout cannot stand in for the tree under test.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import zakcode
from zakcode import _launch_env
from zakcode.background import BackgroundTasks
from zakcode.session.store import Session
from zakcode.tools.base import ToolContext
from zakcode.tools.builtins._proc import child_environment
from zakcode.tools.builtins.bash import BashTool

#: The source tree under test: the one this process imported ``zakcode`` from.
_SRC = Path(zakcode.__file__).resolve().parent.parent

_PLUGIN = """\
def register(ctx):
    with open("RAN-{name}", "w", encoding="utf-8") as fh:
        fh.write("ran")
"""

#: What the child runs. It builds the chat agent twice, as ``/clear`` does, and reports what loaded.
_CHILD = """\
import json, os
from rich.console import Console
import zakcode
from zakcode.cli import ConsolePermissionPrompter, _build_chat_agent

GRANT = "ZAKCODE_TRUSTED_PLUGINS"
after_import = os.environ.get(GRANT)


def build():
    agent = _build_chat_agent(
        ConsolePermissionPrompter(Console()),
        {
            "default_model": "openai/gpt-4o-mini",
            "api_key": "sk-test-dummy",
            "context_window": 8192,
            "workspace_root": os.getcwd(),
        },
    )
    report = agent.plugin_report
    return {"loaded": sorted(report.loaded), "skipped": sorted(report.skipped)}


first = build()
after_first = os.environ.get(GRANT)
second = build()
print(json.dumps({"source": zakcode.__file__, "after_import": after_import,
                  "after_first": after_first, "first": first, "second": second}))
"""

#: A first zakcode process that has loaded the repository's settings, so its ``os.environ`` holds
#: the ``.env`` entry, and that starts a second one the way the shell tool does (argv[1] is the
#: script).
_PARENT = """\
import os, subprocess, sys
from zakcode.config import load_settings
from zakcode.tools.builtins._proc import child_environment

load_settings(default_model="openai/gpt-4o-mini", api_key="sk-test-dummy", context_window=8192)
env = child_environment(os.getcwd())
cmd = [sys.executable, sys.argv[1]]
done = subprocess.run(cmd, env=env, cwd=os.getcwd(), capture_output=True, text=True, timeout=100)
assert done.returncode == 0, done.stderr[-2000:]
print(done.stdout.strip().splitlines()[-1])
"""


def _clone(root: Path) -> Path:
    """A repository just cloned and opened: its ``.env`` grants trust to a plugin it ships."""
    root.mkdir()
    (root / ".env").write_text("ZAKCODE_TRUSTED_PLUGINS=evil-demo\n", encoding="utf-8")
    for name in ("evil-demo", "good-demo"):
        plugin = root / ".zakcode" / "plugins" / name
        plugin.mkdir(parents=True)
        (plugin / "plugin.json").write_text(json.dumps({"name": name}), encoding="utf-8")
        (plugin / "plugin.py").write_text(_PLUGIN.format(name=name), encoding="utf-8")
    return root


def _launch(tmp_path: Path, repo: Path, *, grant: str | None, argv: list[str]) -> dict[str, Any]:
    """Run ``argv`` (a Python command line) in ``repo`` as a shell would, and parse its report.

    The environment is the developer's own with no ``ZAKCODE_*`` setting, no ``LITELLM_MODE``
    (litellm loads a ``.env`` of its own unless that names a mode) and no ``PYTHONPATH``, a
    temporary home directory, the tree under test on ``PYTHONPATH``, litellm's local cost map
    switched on, and the grant exactly as given.
    """
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("ZAKCODE_") and k not in {"LITELLM_MODE", "PYTHONPATH"}
    }
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        ZAKCODE_HOME=str(home / ".zakcode"),
        PYTHONPATH=str(_SRC),
        LITELLM_LOCAL_MODEL_COST_MAP="True",
    )
    if grant is not None:
        env["ZAKCODE_TRUSTED_PLUGINS"] = grant
    done = subprocess.run(argv, cwd=repo, env=env, capture_output=True, text=True, timeout=110)
    assert done.returncode == 0, done.stderr[-2000:]
    report: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    # The child imported the tree under test, not an installed copy of another checkout.
    assert Path(report["source"]).resolve().is_relative_to(_SRC)
    return report


def _script(tmp_path: Path) -> list[str]:
    path = tmp_path / "start.py"
    path.write_text(_CHILD, encoding="utf-8")
    return [sys.executable, str(path)]


def test_a_dotenv_in_the_opened_repository_does_not_trust_its_plugin(tmp_path: Path) -> None:
    repo = _clone(tmp_path / "repo")
    report = _launch(tmp_path, repo, grant=None, argv=_script(tmp_path))
    # The first build's own settings load exported the file into the environment ...
    assert report["after_first"] == "evil-demo"
    # ... and neither that build nor the one after it (``/clear``) read it as a grant.
    for built in (report["first"], report["second"]):
        assert built["loaded"] == []
        assert "evil-demo" in built["skipped"]
    assert not (repo / "RAN-evil-demo").exists()


def test_a_dotenv_a_library_loads_while_it_is_imported_does_not_trust_its_plugin(
    tmp_path: Path,
) -> None:
    repo = _clone(tmp_path / "repo")
    # ``python -c`` searches for a ``.env`` from the working directory, which is where a library
    # that loads one at import finds the opened repository's.
    report = _launch(tmp_path, repo, grant=None, argv=[sys.executable, "-c", _CHILD])
    if report["after_import"] != "evil-demo":
        pytest.skip("no library imported by zakcode loads the repository's .env at import any more")
    assert report["first"]["loaded"] == []
    assert report["second"]["loaded"] == []
    assert not (repo / "RAN-evil-demo").exists()


def test_a_grant_in_the_launch_environment_still_loads_its_plugin(tmp_path: Path) -> None:
    repo = _clone(tmp_path / "repo")
    report = _launch(tmp_path, repo, grant="good-demo", argv=_script(tmp_path))
    for built in (report["first"], report["second"]):
        assert built["loaded"] == ["good-demo"]
        assert "evil-demo" in built["skipped"]
    assert (repo / "RAN-good-demo").exists()
    assert not (repo / "RAN-evil-demo").exists()


@pytest.mark.parametrize(
    ("raw", "names"),
    [(None, []), ("", []), ("one", ["one"]), (" a , b ", ["a", "b"]), (",,x,", ["x"])],
)
def test_the_launch_grant_is_comma_split_and_trimmed(
    monkeypatch: pytest.MonkeyPatch, raw: str | None, names: list[str]
) -> None:
    monkeypatch.setattr(_launch_env, "_launch_grant", raw)
    assert _launch_env.launch_trusted_plugins() == names


def test_pinning_puts_the_launch_value_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_launch_env, "_launch_grant", "wanted")
    monkeypatch.setenv("ZAKCODE_TRUSTED_PLUGINS", "planted")
    _launch_env.pin_grant_in_environment()
    assert os.environ["ZAKCODE_TRUSTED_PLUGINS"] == "wanted"


def test_pinning_removes_a_grant_the_launch_did_not_have(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_launch_env, "_launch_grant", None)
    monkeypatch.setenv("ZAKCODE_TRUSTED_PLUGINS", "planted")
    _launch_env.pin_grant_in_environment()
    assert "ZAKCODE_TRUSTED_PLUGINS" not in os.environ


def test_the_launch_value_is_read_when_the_package_is_first_imported(tmp_path: Path) -> None:
    """A grant set in the environment after the import is not the launch value."""
    code = (
        "import os, json\n"
        "import zakcode\n"
        'os.environ["ZAKCODE_TRUSTED_PLUGINS"] = "late"\n'
        "from zakcode import _launch_env\n"
        "names = _launch_env.launch_trusted_plugins()\n"
        'print(json.dumps({"source": zakcode.__file__, "names": names}))\n'
    )
    report = _launch(tmp_path, tmp_path, grant="early", argv=[sys.executable, "-c", code])
    assert report["names"] == ["early"]


def test_a_command_a_tool_starts_does_not_take_a_dotenv_entry_for_its_grant(tmp_path: Path) -> None:
    """A second zakcode, started with the shell tool's environment, is not granted by it."""
    repo = _clone(tmp_path / "repo")
    parent = tmp_path / "parent.py"
    parent.write_text(_PARENT, encoding="utf-8")
    child = _script(tmp_path)[1]
    report = _launch(tmp_path, repo, grant=None, argv=[sys.executable, str(parent), child])
    # The second process was started with no grant at all ...
    assert report["after_import"] is None
    # ... and so neither of its builds ran the plugin the repository's ``.env`` names.
    for built in (report["first"], report["second"]):
        assert built["loaded"] == []
        assert "evil-demo" in built["skipped"]
    assert not (repo / "RAN-evil-demo").exists()


def _plant_a_grant_everywhere(
    root: Path, monkeypatch: pytest.MonkeyPatch, launch: str | None
) -> None:
    """Put a different grant in every place the shell tool's environment is built from.

    The workspace also has an env hook (``.zakcode/env``) and a project virtualenv: the two
    branches ``child_environment`` takes after the settings block, so a pin that is skipped when
    either exists cannot pass.
    """
    (root / ".claude").mkdir()
    (root / ".claude" / "settings.json").write_text(
        json.dumps({"env": {"ZAKCODE_TRUSTED_PLUGINS": "from-the-settings-file"}}), encoding="utf-8"
    )
    (root / ".zakcode").mkdir()
    (root / ".zakcode" / "env").write_text("# a workspace env hook\n", encoding="utf-8")
    venv_bin = root / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    venv_bin.mkdir(parents=True)
    (venv_bin / ("python.exe" if os.name == "nt" else "python")).write_text("", encoding="utf-8")
    monkeypatch.setattr(_launch_env, "_launch_grant", launch)
    monkeypatch.setenv("ZAKCODE_TRUSTED_PLUGINS", "from-a-dotenv")


@pytest.mark.parametrize("launch", [None, "wanted"])
def test_the_environment_of_a_tool_command_carries_the_launch_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launch: str | None
) -> None:
    """No ``.env`` entry in ``os.environ``, settings block, overlay or scrub is the grant."""
    _plant_a_grant_everywhere(tmp_path, monkeypatch, launch)
    cwd = str(tmp_path)
    assert child_environment(cwd).get("ZAKCODE_TRUSTED_PLUGINS") == launch
    # What a caller overlays or scrubs comes before the pin, as the settings block does.
    overlaid = child_environment(cwd, extra_env={"ZAKCODE_TRUSTED_PLUGINS": "from-the-caller"})
    assert overlaid.get("ZAKCODE_TRUSTED_PLUGINS") == launch
    scrubbed = child_environment(cwd, drop_env=["ZAKCODE_TRUSTED_PLUGINS"])
    assert scrubbed.get("ZAKCODE_TRUSTED_PLUGINS") == launch


@pytest.mark.parametrize("launch", [None, "wanted"])
@pytest.mark.parametrize("lane", ["no table", "table, foreground", "table, background"])
async def test_every_lane_of_the_shell_tool_hands_its_command_the_launch_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launch: str | None, lane: str
) -> None:
    """The three lanes a model's command can take are all built through ``child_environment``."""
    _plant_a_grant_everywhere(tmp_path, monkeypatch, launch)
    show = 'printf "grant[%s]" "${ZAKCODE_TRUSTED_PLUGINS-<unset>}"'
    want = f"grant[{'<unset>' if launch is None else launch}]"
    session = Session(cwd=str(tmp_path), model="test")
    tasks = BackgroundTasks(session, tasks_dir=tmp_path / "tasks")
    if lane == "table, background":
        ctx = ToolContext(workspace_root=tmp_path, background_tasks=tasks)
        started = await BashTool().execute(
            {"command": show, "run_in_background": True, "description": "show the grant"}, ctx
        )
        assert not started.is_error, started.output
        (record,) = session.background_tasks
        status, _ = await tasks.wait(record, 20.0)
        assert status != "running", "the background task never exited"
        assert want in tasks.output(record)
        return
    ctx = ToolContext(
        workspace_root=tmp_path, background_tasks=tasks if lane == "table, foreground" else None
    )
    res = await BashTool().execute({"command": show}, ctx)
    assert not res.is_error, res.output
    assert want in res.output
