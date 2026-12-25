"""Shared pytest configuration and fixtures.

The FastAPI server is an **optional** extra (``zakcode[server]``). Its test modules
import ``fastapi`` / ``httpx`` at module scope, so when the extra is not installed
(a plain ``uv sync && pytest``, or a ``uv run pytest`` that did not carry
``--extra server``) they would fail at *collection* with ``ModuleNotFoundError``
rather than skipping. Ignore those modules when the extra is absent — they run
normally whenever it is present (CI installs it; see ``.github/workflows/ci.yml``).
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

# Every test reads litellm's BUNDLED price map (ADR-0348). litellm fetches its remote map when it is
# imported and falls back to the bundled one when the fetch fails, so a test that named a model only
# the fetched map holds passed on a runner whose fetch worked and failed on one whose fetch did not.
# Set before the imports below, which import litellm; the subprocesses a test starts inherit it.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

# Nor may litellm load a developer's .env into every test process. While it is imported, it calls
# load_dotenv() unless LITELLM_MODE is set to something other than DEV. In a plain run that search
# walks up from litellm's own folder (from the working directory under python -c, or while a
# debugger or a coverage tracer traces the run), so a virtual environment inside a checkout reaches
# the checkout's .env: a developer's settings turned tests red while CI, whose checkout has no .env,
# stayed green. Set before the imports below; the subprocesses a test starts inherit it.
# Sources, at the versions uv.lock pins:
# https://raw.githubusercontent.com/BerriAI/litellm/v1.86.2/litellm/__init__.py
# https://raw.githubusercontent.com/theskumar/python-dotenv/v1.2.2/src/dotenv/main.py
os.environ["LITELLM_MODE"] = "PRODUCTION"

from zakcode import config  # noqa: E402
from zakcode.messages import Message  # noqa: E402
from zakcode.providers.base import Capabilities, LLMResult, Provider  # noqa: E402

#: litellm's own entries, verbatim, for the models the tests name that the bundled map lacks.
#: Written from the fetched map by ``python scripts/refresh_litellm_model_entries.py --models
#: <ids> --output tests/fixtures/litellm_model_entries.json``; rerun it when the litellm pin moves.
_TEST_MODEL_ENTRIES = Path(__file__).parent / "fixtures" / "litellm_model_entries.json"


def _register_test_model_entries() -> None:
    """Register each fixture entry the loaded map lacks, as the provider registers its own.

    Unlike the provider's best-effort registration this raises: a fixture that cannot be read must
    fail the run, not leave the tests on a map that quietly lacks their models.
    """
    import litellm

    entries = json.loads(_TEST_MODEL_ENTRIES.read_text(encoding="utf-8"))["entries"]
    for model_id, entry in entries.items():
        if model_id not in litellm.model_cost:
            litellm.register_model({model_id: entry})


_register_test_model_entries()


@pytest.fixture(autouse=True)
def _restore_environment() -> Iterator[None]:
    """Put the environment back after every test, so one test's exports never reach the next.

    ``load_settings()`` exports the working directory's ``.env`` into ``os.environ``, where it
    stays for the life of the process. pytest runs from the checkout root, so a test that loads
    settings from there reads the developer's own ``.env`` and every later test ran on it: with
    the import-time load above already closed, a full run on such a box still failed the two
    HIPAA startup-gate tests on a ``fallback_model`` an earlier test had exported. The records of
    where each name came from go back with it, so ``env_source()`` still agrees with the result.
    """
    with (
        mock.patch.dict(os.environ),
        mock.patch.dict(config._ENV_SOURCES),
        mock.patch.dict(config._DOTENV_EXPORTED),
    ):
        yield


@pytest.fixture(autouse=True)
def _restore_root_logging() -> Iterator[None]:
    """Snapshot/restore the root logger around every test (ADR-0186).

    ``chat()`` installs the transcript log sink on the ROOT logger for the life of the
    process, and ``_configure_logging`` replaces the root handlers outright; a test that
    reaches either would otherwise leave those handlers behind for every later test.
    """
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    try:
        yield
    finally:
        for handler in root.handlers[:]:
            if handler not in saved_handlers:
                root.removeHandler(handler)
                handler.close()
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)


@pytest.fixture(autouse=True)
def _isolated_config_home(
    _restore_environment: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Give every test its own config home, so the suite cannot read the machine's.

    ``config.config_home()`` resolves ``~/.zakcode`` unless ``ZAKCODE_HOME`` is set --
    an override that exists, in its own words, for "tests / portable installs".
    Nothing was setting it, so the suite inherited whatever Zak Code config the box
    running it happened to have: on a machine where Zak Code is INSTALLED the tests
    read its real settings, skills and endpoints. Measured on such a box (same
    tree and commit): **154 failed / 3467 passed** with the ambient config against
    **0 failed / 3621 passed** with this override -- 154 failures that are purely the
    developer's own installation, in the suite they would run to check their change.

    Per-test rather than per-session: a shared home would let one test's writes reach
    the next. A test that needs a particular home still sets its own; this runs first.
    ``_restore_environment`` is named so it is set up before ``monkeypatch`` and torn down
    after it: the other way round, ``monkeypatch`` would put back a value a test changed
    after a ``.env`` had exported it, and the value would reach every later test.
    """
    monkeypatch.setenv("ZAKCODE_HOME", str(tmp_path / ".zakcode"))


@pytest.fixture(autouse=True)
def _no_ambient_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test an environment that names no proxy, so the suite cannot use the machine's.

    The provider's httpx clients honour HTTP_PROXY, HTTPS_PROXY, ALL_PROXY and NO_PROXY
    (ADR-0280), so a loopback stub a test calls would otherwise be reached through whatever
    proxy the box running the suite has configured. ``urllib.request.getproxies`` is narrowed
    to the environment alone, because on macOS and Windows it falls back to the system settings.
    A test that wants a proxy sets its own; this runs first.
    """
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.setattr(urllib.request, "getproxies", urllib.request.getproxies_environment)


class StubProvider(Provider):
    """Minimal concrete Provider for testing the ABC contract."""

    def __init__(
        self,
        result: LLMResult | None = None,
        caps: Capabilities | None = None,
    ) -> None:
        self._result = result or LLMResult(text="stub response")
        self._caps = caps or Capabilities(context_window=8192)

    async def acomplete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        return self._result

    def count_tokens(self, messages: list[Message], *, system: str | None = None) -> int:
        total = sum(len(m.text) for m in messages)
        if system:
            total += len(system)
        return total // 4

    def capabilities(self) -> Capabilities:
        return self._caps


#: Packages that ONLY the optional ``server`` extra installs. ``httpx`` is
#: deliberately absent: it ships with the ``web`` extra, so its presence says
#: nothing about whether the server extra is installed.
_SERVER_EXTRA_IMPORT = re.compile(
    r"^(?:import|from)\s+(?:fastapi|starlette|sse_starlette|uvicorn|websockets)\b",
    re.MULTILINE,
)


def _modules_needing_the_server_extra() -> list[str]:
    """Test modules that import a ``server``-extra package at MODULE scope.

    DERIVED, never hand-listed. The hand-listed form went stale in both
    directions: it named four modules, two of which no longer exist, while
    seventeen import the extra -- so the plain ``uv sync && pytest`` this block
    exists to protect died with collection errors in the fourteen it missed.
    A filename glob would not fix it either, because one of the seventeen
    (``test_sdk_iface_parity.py``) is not named ``test_server_*``; the import is
    the only reliable signal.

    The line anchor is load-bearing: an import nested inside a function or a
    fixture is lazy and cannot break *collection*, which is the only failure
    this guards against.
    """
    here = Path(__file__).parent
    return sorted(
        path.name
        for path in here.glob("test_*.py")
        if _SERVER_EXTRA_IMPORT.search(path.read_text(encoding="utf-8", errors="replace"))
    )


collect_ignore: list[str] = []
if importlib.util.find_spec("fastapi") is None:
    collect_ignore += _modules_needing_the_server_extra()


#: The suite's workers (pytest-xdist) that went down before the run was over.
_lost_workers: list[str] = []


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: Any, error: object) -> None:
    if error:
        _lost_workers.append(node.gateway.id)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """A run that lost a worker is red (ADR-0466).

    A worker that dies while it still reads the test files takes no test with it. So nothing has
    failed, and pytest would report success for a run that it broke off before the first test.
    """
    if _lost_workers and session.exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):  # type: ignore[no-untyped-def]
    outcome = yield
    report = outcome.get_result()
    if report.when == "call" and report.failed and "test_what_a_command_runs" in item.nodeid:
        from tests.test_what_a_command_runs import SAID

        report.sections.append(("SAID", "\n".join(SAID)))
