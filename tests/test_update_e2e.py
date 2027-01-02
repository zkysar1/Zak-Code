"""``zakcode update`` end to end, with a real uv, a real git remote and a real tool environment.

The unit tests for the update command fake uv and git. They cannot show what Windows does when the
command replaces the environment it is running from, nor what uv installs after a pull, and both
went wrong for a user (ADR-0291): the reinstall deleted its own program and left an environment
that held nothing, and an editable install came back as a copy at the newest version of every
dependency. This drives the real thing.

It installs the project into a throwaway uv tool directory the way a user does (editable, from a
local checkout, unpinned), pushes commits to a local remote, and runs ``zakcode update`` from the
installed program. Until that update the install holds the newest releases that ``pyproject.toml``
allows, as every new install does and no other test, so the program also asks a stand-in model there
(ADR-0508). It needs uv and the network and takes minutes, so it is skipped unless
``ZAKCODE_UPDATE_E2E=1``; the ``update-e2e`` CI job sets that, the offline suite does not.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("ZAKCODE_UPDATE_E2E") != "1",
        reason="set ZAKCODE_UPDATE_E2E=1 to run (needs uv and the network, takes minutes)",
    ),
    pytest.mark.timeout(1800),
]

REPO = Path(__file__).resolve().parents[1]
WINDOWS = sys.platform == "win32"
#: What a user does not get from a checkout: tests, docs and benchmarks are not needed to install.
_SKIP_TOP = ("tests", "docs", "bench")
#: An older build backend than ``pyproject.toml`` pins. The seed is built with it, so the update
#: has to build with the pinned one, read from the tree it pulls, whatever is newest that day.
_PREVIOUS_BACKEND = "hatchling==1.31.0"
#: A package added with ``uv tool install --with``: small, pure Python, and no dependency of
#: zakcode's, so it is installed after the update only if the update kept it (ADR-0359).
_WITH = "pyjokes>=0.6"


def _run(
    cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None, timeout: int = 900
) -> subprocess.CompletedProcess[str]:
    # UTF-8 on purpose: the programs print it (PYTHONUTF8=1 below), and the Windows default is
    # cp1252, which cannot decode the glyphs in `zakcode update`'s messages.
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _ok(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    proc = _run(cmd, cwd=cwd, env=env)
    assert proc.returncode == 0, f"{cmd} -> rc {proc.returncode}\n{proc.stdout}\n{proc.stderr}"
    return proc.stdout


def _git(cwd: Path, *args: str) -> str:
    return _ok(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd)


def _seed_remote(base: Path, uv: str) -> tuple[Path, Path, Path]:
    """A remote, a working clone to push new commits from, and the checkout that gets installed.

    The project's own tracked files are copied into a fresh repository rather than cloning the CI
    checkout: that one is shallow and detached, and a pull needs a branch with an upstream.
    """
    author, remote, checkout = base / "author", base / "remote.git", base / "checkout"
    tracked = _ok(["git", "ls-files", "-z"], cwd=REPO).split("\0")
    for name in filter(None, tracked):
        if name.split("/", 1)[0] in _SKIP_TOP:
            continue
        target = author / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, target)
    _set_backend(author, _PREVIOUS_BACKEND)
    _hold_one_package_back(uv, author)
    _git(author, "init", "-q", "-b", "main")
    _git(author, "add", "-A")
    _git(author, "commit", "-q", "-m", "seed")
    _git(base, "init", "-q", "--bare", "-b", "main", str(remote))
    _git(author, "remote", "add", "origin", str(remote))
    _git(author, "push", "-q", "origin", "main")
    _git(base, "clone", "-q", str(remote), str(checkout))
    return author, remote, checkout


def _push_commit(author: Path, note: str) -> str:
    """A harmless commit on the remote, so the next update has something to pull."""
    readme = author / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8") + f"\n<!-- {note} -->\n", encoding="utf-8")
    _git(author, "add", "-A")
    _git(author, "commit", "-q", "-m", note)
    _git(author, "push", "-q", "origin", "main")
    return _git(author, "rev-parse", "HEAD").strip()


def _head(checkout: Path) -> str:
    return _git(checkout, "rev-parse", "HEAD").strip()


def _backend_requirement(project: Path) -> str:
    """The build requirement that names hatchling in ``project``'s ``pyproject.toml``."""
    text = (project / "pyproject.toml").read_text(encoding="utf-8")
    requires = tomllib.loads(text)["build-system"]["requires"]
    found = [r for r in requires if r.lower().startswith("hatchling")]
    assert len(found) == 1, f"expected one hatchling build requirement: {requires}"
    return str(found[0])


def _set_backend(project: Path, requirement: str) -> None:
    """Make ``requirement`` the only build requirement of ``project``, keeping its line endings."""
    path = project / "pyproject.toml"
    text, count = re.subn(
        r"(?m)^requires = \[[^\]\r\n]*\]",
        f'requires = ["{requirement}"]',
        path.read_bytes().decode("utf-8"),
    )
    assert count == 1, f"expected one build requirement line in {path}, found {count}"
    path.write_bytes(text.encode("utf-8"))


def _built_by(tool_python: Path) -> str:
    """The backend that built the installed project, as the ``Generator`` line of its wheel."""
    code = "import importlib.metadata as m; print(m.distribution('zakcode').read_text('WHEEL'))"
    wheel = _ok([str(tool_python), "-c", code])
    found = re.findall(r"(?m)^Generator:\s*(.+?)\s*$", wheel)
    assert len(found) == 1, f"no single Generator line in the installed WHEEL:\n{wheel}"
    return str(found[0])


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _installed(tool_python: Path) -> dict[str, str]:
    """``{normalised name: version}`` of every distribution in the tool environment."""
    code = (
        "import importlib.metadata as m, json;"
        "print(json.dumps({d.metadata['Name']: d.version for d in m.distributions()}))"
    )
    got: dict[str, str] = json.loads(_ok([str(tool_python), "-c", code]))
    return {_norm(name): version for name, version in got.items()}


def _locked(uv: str, checkout: Path) -> dict[str, str]:
    """The project's own lock as ``{normalised name: pinned version}``.

    A package can be pinned once per resolution marker (anyio pins 4.14.2 for
    ``python_full_version < '3.15'`` and 4.16.0 for ``>= '3.15'``). The tool environment
    installs the pin whose marker matches the interpreter it runs on, so the export must be
    filtered to the marker that matches *this* Python too — otherwise the dict collapses the
    split and compares the installed pin against the wrong branch.
    """
    out = _ok(
        [
            uv,
            "export",
            "--locked",
            "--all-extras",
            "--no-dev",
            "--no-emit-project",
            "--no-hashes",
            "--no-header",
            "--no-annotate",
        ],
        cwd=checkout,
    )
    pyver = sys.version_info
    pins: dict[str, str] = {}
    for line in out.splitlines():
        found = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)(?:\s*;(.+))?$", line)
        if not found:
            continue
        name, version, marker = _norm(found.group(1)), found.group(2), found.group(3)
        if marker and not _marker_matches(marker, pyver):
            continue
        pins[name] = version
    return pins


def _marker_matches(marker: str, pyver) -> bool:
    """Evaluate an export marker (e.g. ``python_full_version < '3.15'``) against ``pyver``."""
    from packaging.markers import Marker

    try:
        return Marker(marker).evaluate()
    except Exception:
        # An unparseable marker is not a reason to drop the pin; keep it so the
        # comparison stays conservative (a false mismatch, not a silent pass).
        return True


#: Plain-Python packages near the leaves of the project's dependency tree. One held a release
#: behind cannot stop the project importing; the first one the lock has is used.
_LEAVES = ("idna", "certifi", "sniffio", "h11", "click", "pygments")


def _hold_one_package_back(uv: str, project: Path) -> str:
    """Re-lock ``project`` with one package a release behind its newest, and name it.

    A reinstall that ignores the lock resolves to the newest releases. On the day the lock already
    names them, "pinned to the lock" cannot be told from "not pinned" and the pin check would
    prove nothing (or the job would go red for a reason that is not a defect). Holding one package
    back makes the two differ whatever today's releases are.
    """
    pins = _locked(uv, project)
    tried: list[str] = []
    for name in _LEAVES:
        pin = pins.get(name)
        if pin is None:
            continue
        proc = _run([uv, "lock", "--upgrade-package", f"{name}<{pin}"], cwd=project)
        if proc.returncode == 0 and _locked(uv, project).get(name, pin) != pin:
            return name
        tried.append(
            f"{name} (rc {proc.returncode}): {(proc.stderr or proc.stdout).strip()[-300:]}"
        )
    raise AssertionError(f"could not hold any package behind its newest release: {tried}")


def _read_log(log: Path) -> str:
    return log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""


def _wait_for_log(log: Path, markers: tuple[str, ...], seconds: int = 600) -> str:
    """Poll the helper's log until one of ``markers`` shows, and return the log."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        text = _read_log(log)
        if any(marker in text for marker in markers):
            return text
        time.sleep(2)
    raise AssertionError(f"none of {markers} in {log} after {seconds}s:\n{_read_log(log)}")


#: What the stand-in model answers; nothing else prints it.
_ANSWER = "the stand-in model answers"


def _ask_a_model(zakcode: Path, env: dict[str, str], folder: Path) -> None:
    """One streamed and one buffered call of the installed program, to a stand-in on loopback.

    For seven weeks no install made without the lock could send a model call, and nothing here made
    one (ADR-0508). The text protocol for tools is what makes the program ask without a stream.
    """
    streamed: list[bool] = []

    class StandIn(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - the http.server hook name
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            stream = bool(body.get("stream"))
            streamed.append(stream)
            head = {"id": "stand-in", "created": 0, "model": "stand-in"}
            said = {"role": "assistant", "content": _ANSWER}
            done = {"index": 0, "finish_reason": "stop"}
            if stream:
                head["object"] = "chat.completion.chunk"
                steps = [{"index": 0, "finish_reason": None, "delta": said}, {**done, "delta": {}}]
                lines = [json.dumps({**head, "choices": [step]}) for step in steps]
                text = "".join(f"data: {line}\n\n" for line in [*lines, "[DONE]"])
            else:
                head["object"] = "chat.completion"
                text = json.dumps({**head, "choices": [{**done, "message": said}]})
            self.send_response(200)
            self.send_header("content-type", "text/event-stream" if stream else "application/json")
            self.send_header("content-length", str(len(text)))
            self.end_headers()
            self.wfile.write(text.encode())

        def log_message(self, *args: object) -> None:
            pass

    folder.mkdir()
    server = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    model = {
        "ZAKCODE_DEFAULT_MODEL": "openai/gpt-4o-mini",
        "ZAKCODE_API_BASE": f"http://127.0.0.1:{server.server_address[1]}/v1",
        "ZAKCODE_API_KEY": "no-key-needed",
    }
    ask = [str(zakcode), "cli", "-p", "hello"]
    try:
        for mode in ("auto", "text"):
            asking = {**env, **model, "ZAKCODE_TOOL_CALLING_MODE": mode}
            try:
                proc = _run(ask, cwd=folder, env=asking, timeout=240)
            except subprocess.TimeoutExpired as late:
                # A call that cannot be sent is tried again for 15 minutes, as in an outage.
                pytest.fail(f"no answer in {late.timeout:.0f}s ({mode}): {late.stdout!r}")
            assert proc.returncode == 0 and _ANSWER in proc.stdout, proc.stdout + proc.stderr
    finally:
        server.shutdown()
        server.server_close()
    assert streamed == [True, False]


def test_update_replaces_the_install_it_runs_from(tmp_path: Path) -> None:
    uv = shutil.which("uv")
    assert uv, "uv is not on PATH"
    # A space in the path on purpose: a Windows profile folder has one, and so did the report.
    base = tmp_path / "zak code up"
    base.mkdir()
    author, _remote, checkout = _seed_remote(base, uv)
    tool_dir, bin_dir, home = base / "tools", base / "bin", base / "home"
    env = {
        **os.environ,
        "UV_TOOL_DIR": str(tool_dir),
        "UV_TOOL_BIN_DIR": str(bin_dir),
        "ZAKCODE_HOME": str(home),
        "PYTHONUTF8": "1",
    }
    if WINDOWS:
        # A uv cache of the test's own. uv links the files it installs from its cache, and Windows
        # keeps a loaded file from deletion through every link to it: with the cache the machine's
        # other environments use, the test runner itself held a file the update had to delete
        # (measured, ADR-0360), so what the update could delete hung on what else was running.
        env["UV_CACHE_DIR"] = str(base / "uv cache")
    scripts = "Scripts" if WINDOWS else "bin"
    exe = ".exe" if WINDOWS else ""
    zakcode = bin_dir / f"zakcode{exe}"
    tool_env = tool_dir / "zakcode"
    tool_python = tool_env / scripts / f"python{exe}"
    log = home / "update" / "update.log"

    # ── the install a user has: editable, from a local checkout, dependencies at the newest ──
    # ...and a package added beside it with --with, which every update must keep (ADR-0359).
    _ok(
        [uv, "tool", "install", "--python", "3.11", "--editable", "--with", _WITH]
        + [f"zakcode @ {checkout.as_uri()}"],
        env=env,
    )
    assert zakcode.is_file(), f"no {zakcode} after the install"
    before = _installed(tool_python)
    pins = _locked(uv, checkout)
    off_lock = {n for n, v in pins.items() if n in before and before[n] != v}
    assert off_lock, (
        "the unpinned install already matches the lock; the pin check would prove nothing"
    )
    assert "editable" in (tool_env / "uv-receipt.toml").read_text(encoding="utf-8")
    assert _built_by(tool_python) == _PREVIOUS_BACKEND.replace("==", " ")
    _ask_a_model(zakcode, env, base / "work")

    if WINDOWS:
        # ── 1. another process runs from this install: refuse before touching anything ──
        old_head = _head(checkout)
        _push_commit(author, "first")
        decoy = subprocess.Popen([str(tool_python), "-c", "import time; time.sleep(900)"], env=env)
        try:
            time.sleep(2)
            blocked = _run([str(zakcode), "update"], env=env)
        finally:
            decoy.kill()
            decoy.wait()
        shown = blocked.stdout + blocked.stderr
        assert blocked.returncode != 0, (
            f"update ran while another process held the install:\n{shown}"
        )
        held = sorted(p.name for p in tool_env.iterdir()) if tool_env.is_dir() else "nothing"
        assert str(decoy.pid) in shown, (
            f"the busy process is not named:\n{shown}\nthe install holds: {held}"
        )
        assert _head(checkout) == old_head, "update pulled before it knew it could finish"
        assert not (tool_dir / "zakcode.update-backup").exists()
        _ok([str(tool_python), "-c", "import zakcode"])  # the install is untouched

        # ── 2. a process works in the environment's folder: the move refuses, nothing changes ──
        # No program runs from the install, so the listing finds nothing and the update goes ahead
        # and pulls. The process's working directory holds the folder, the rename of it fails, and
        # the log says so, that the checkout was pulled and how to go back. A terminal left open
        # in the folder does the same, and the listing cannot see it.
        receipt_before = (tool_env / "uv-receipt.toml").read_text(encoding="utf-8")
        # The base interpreter, not the venv's launcher: killing the launcher need not end the
        # process behind it, and that process is the one holding the folder.
        base_python = getattr(sys, "_base_executable", None) or sys.executable
        holder = subprocess.Popen(
            [base_python, "-c", "print('up', flush=True); import time; time.sleep(900)"],
            cwd=tool_env,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert holder.stdout is not None and holder.stdout.readline().strip() == "up"
            proc = _run([str(zakcode), "update"], env=env)
            assert proc.returncode == 0, f"the update did not start:\n{proc.stdout}\n{proc.stderr}"
            # The note about the checkout is the last thing written after the refusal.
            text = _wait_for_log(log, ("reset --hard", "update complete"))
        finally:
            holder.kill()
            holder.wait()
            if holder.stdout is not None:
                holder.stdout.close()
        assert "cannot be moved" in text, text
        assert "was pulled from" in text, text
        assert _head(checkout) != old_head, "the update should have pulled before it found out"
        assert (tool_env / "uv-receipt.toml").read_text(encoding="utf-8") == receipt_before
        assert not (tool_dir / "zakcode.update-backup").exists(), "the backup was left behind"
        _ok([str(tool_python), "-c", "import zakcode"])  # the install is untouched

        # ── 3. the programs cannot be listed and one runs from the install: the update goes on ──
        # PowerShell is what lists them. With it off PATH the update cannot know, and a program
        # that merely RUNS from the environment does not stop the move (measured on windows-latest,
        # 2026-10-14: the rename went through). The new install is built and started; the old one
        # cannot be deleted while that program runs, and the log says so. The update is complete.
        no_powershell = os.pathsep.join(
            p for p in env["PATH"].split(os.pathsep) if "powershell" not in p.lower()
        )
        decoy = subprocess.Popen([str(tool_python), "-c", "import time; time.sleep(900)"], env=env)
        try:
            time.sleep(2)
            proc = _run([str(zakcode), "update"], env={**env, "PATH": no_powershell})
            assert proc.returncode == 0, f"the listing was still available:\n{proc.stdout}"
            text = _wait_for_log(log, ("update complete", "update failed"))
        finally:
            decoy.kill()
            decoy.wait()
        assert "update complete" in text and "updated " in text, text
        assert "could not delete" in text and "safe to delete by hand" in text, text
        assert (tool_dir / "zakcode.update-backup").is_dir(), "the old install should be left"
        _ok([str(tool_python), "-c", "import zakcode"])  # the new install works
        receipt_before = (tool_env / "uv-receipt.toml").read_text(encoding="utf-8")

        # ── 4. a program holds a file in the leftover of 3, and the reinstall fails ──
        # The leftover cannot be deleted while the file is held, so the update moves it aside and
        # goes on (ADR-0360). Then the reinstall fails, and the old install comes back, whole.
        # How much of the leftover is left depends on how far its delete got in 3, so the held
        # file is put there: a DLL loaded from a folder stops its delete and not its rename
        # (measured on Windows).
        held = tool_dir / "zakcode.update-backup" / "held.dll"
        shutil.copy2(Path(sys.base_prefix, "python3.dll"), held)
        loads = "import ctypes, sys; ctypes.CDLL(sys.argv[1]); print('up', flush=True); "
        holder = subprocess.Popen(
            [base_python, "-I", "-c", loads + "sys.stdin.read()", str(held)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            assert holder.stdout is not None and holder.stdout.readline().strip() == "up"
            offline = {**env, "UV_OFFLINE": "1", "UV_NO_CACHE": "1"}
            proc = _run([str(zakcode), "update"], env=offline)
            assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
            # The last lines, not the first: "update failed" is written before the old install is
            # put back, so a test that stopped there would read the tree while it was still being
            # restored. This update pulls nothing, so no note about the checkout follows them.
            text = _wait_for_log(
                log,
                (
                    "restored the previous environment",
                    "could NOT be put back",
                    "update complete",
                    "can be neither deleted",
                ),
            )
            assert (tool_dir / "zakcode.update-backup.stale-1").is_dir(), text
        finally:
            holder.communicate(timeout=60)  # its input closes, so it exits and lets the folder go
        assert "could not delete" in text and "left by an earlier update" in text, text
        assert "Moved it to" in text, text
        assert "update failed" in text and "restored the previous environment" in text, text
        assert tool_python.is_file() and _ok([str(tool_python), "-c", "import zakcode"]) is not None
        assert (tool_env / "uv-receipt.toml").read_text(encoding="utf-8") == receipt_before
        assert not (tool_dir / "zakcode.update-backup").exists(), "the backup was left behind"

    # ── the update itself: pulled, pinned to the lock, still editable, working ──
    # The pushed commit restores the backend the project pins, so the rebuild must use the one
    # the pulled tree names (ADR-0300) and not the one the install was built with.
    pinned = _backend_requirement(REPO)
    assert pinned != _PREVIOUS_BACKEND, f"the project pins {pinned}, the seed's backend"
    _set_backend(author, pinned)
    new_head = _push_commit(author, "second")
    proc = _run([str(zakcode), "update"], env=env)
    shown = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"update failed:\n{shown}"
    if WINDOWS:
        # The program cannot replace the files it runs from, so the reinstall finishes in a
        # second process once the command has exited, and says so in its log.
        assert str(log) in shown or log.name in shown, f"the log is not named:\n{shown}"
        text = _wait_for_log(log, ("update failed", "update complete"))
        assert "update complete" in text, text
        # Nothing runs from the folder 4 moved aside any more, so this update deletes it.
        assert "which an earlier update moved aside" in text, text
        assert not list(tool_dir.glob("zakcode.update-backup.stale-*")), text
    assert _head(checkout) == new_head, "the checkout was not pulled"
    assert tool_python.is_file(), f"no environment at {tool_env}:\n{shown}"
    _ok([str(tool_python), "-c", "import zakcode, zakcode.cli"])
    receipt = tomllib.loads((tool_env / "uv-receipt.toml").read_text(encoding="utf-8"))
    requirement = next(r for r in receipt["tool"]["requirements"] if r["name"] == "zakcode")
    assert "editable" in requirement, f"the install is no longer editable: {requirement}"
    kept = [r for r in receipt["tool"]["requirements"] if r["name"] == "pyjokes"]
    assert kept == [{"name": "pyjokes", "specifier": ">=0.6"}], receipt["tool"]["requirements"]
    _ok([str(tool_python), "-c", "import pyjokes"])  # installed, not only recorded
    built = _built_by(tool_python)
    assert built == pinned.replace("==", " "), f"built by {built}; the pulled tree pins {pinned}"
    after = _installed(tool_python)
    moved = {n: (after.get(n), v) for n, v in pins.items() if n in after and after[n] != v}
    assert not moved, f"dependencies not at the version the lock pins: {moved}"
    assert {n for n in off_lock if n in after}, "none of the off-lock packages is installed"
    assert not (tool_dir / "zakcode.update-backup").exists(), "the backup was left behind"
