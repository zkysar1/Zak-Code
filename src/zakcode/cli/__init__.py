"""The Zak Code terminal client: the ``zakcode`` command (a thin client of the core engine).

The chat builds one :class:`~zakcode.Agent`, reads a line, and draws the events of
``agent.astream_turn`` with :class:`~zakcode.cli.render.StreamRenderer` as they arrive; with
``--server`` the same events come from a remote server. All agent/tool logic lives in the core
engine. What is decided here is the session around the turns: which door a line comes in by, what
to do at an idle prompt or after a turn that collapsed, and when to restart into a newer build.

Parts of this file, roughly in order:

* the small commands: ``version``, ``status``, ``update`` (a uv tool install on Windows
  finishes in ``swap_install.py``, outside the environment it replaces), ``info``, ``eval``;
* the terminal: help, what a Ctrl-C means (``_ctrl_c_disposition``, ``_absorb_interrupts``) and
  the set-up (``_prepare_interactive_terminal``);
* resuming and restarting: ``_announce_resume``, ``_loop_sentinel_turn``,
  ``_unattended_continuation``, ``_after_turn``, ``_restart_into_new_build``, and the replay of a
  saved conversation (``_render_replay``);
* input: :class:`_InputMux` (the keyboard and the say inbox as one queue) and
  :class:`ConsolePermissionPrompter`;
* the slash commands' views (``_render_permissions`` to ``_render_skills``) and a skill typed as
  a command (``_skill_command_turn``); the banner; the wait line (:class:`_WaitHandle`);
* one turn: ``_drive_stream``, ``_run_streamed_turn``, ``_build_chat_agent``, ``_run_one_shot``;
* ``chat`` (the command ``zakcode cli``, with the REPL loop and its slash commands),
  ``_run_server_chat``, ``serve`` (the command ``zakcode webapp``) and ``main``.

``say``, ``interrupt`` and the cockpit's commands live in ``cockpit.py``, ``throughput`` in
``throughput.py``; both files' commands are registered near the end of this one.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import ipaddress
import json
import logging
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Coroutine, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import typer
from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.live import Live
from rich.markup import escape
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from zakcode import __version__
from zakcode._launch_env import launch_trusted_plugins, pin_grant_in_environment
from zakcode.agent.compact import is_summary
from zakcode.background import prepare_restart
from zakcode.build_info import (
    build_dir,
    build_url,
    install_changed,
    running_build,
    version_line,
)
from zakcode.cli._glyphs import enable_utf8, resolve_glyphs
from zakcode.cli._layout import (
    block,
    close_input_frame,
    heading,
    kv_table,
    margin,
    notice_error,
    notice_info,
    notice_warn,
    open_input_frame,
    panel,
    read_prompt,
    user_line,
)
from zakcode.cli._theme import ZAK_THEME
from zakcode.cli.logsink import (
    LOG_LEVEL_ENV,
    RedactingFilter,
    install_transcript_logging,
    log_level_from_env,
    set_provider_labels,
)
from zakcode.cli.render import StreamRenderer, cost_text, display_call, stop_label
from zakcode.cli.saybox import fold_lines
from zakcode.config import (
    PermissionTier,
    Settings,
    drop_dotenv_exports,
    drop_folder_key_exports,
    env_source,
    load_settings,
    zakcode_home,
)
from zakcode.conversation_starters import conversation_starters
from zakcode.events import AgentDone, AgentToolCall, AgentToolResult
from zakcode.permissions import PermissionOutcome, PermissionRequest, parse_permission_answer
from zakcode.providers.base import ProviderError, UnknownContextWindow
from zakcode.providers.labels import display_model_id, provider_label
from zakcode.secrets import strip_url_credentials

if TYPE_CHECKING:
    from zakcode import Agent
    from zakcode.cli.served_mirror import ServedChatMirror
    from zakcode.events import AgentEvent

app = typer.Typer(
    name="zakcode",
    help="Zak Code — a clean-room, vendor-agnostic, API-first agentic coding tool.",
    add_completion=False,
)


@app.callback(invoke_without_command=True)
def _root(ctx: typer.Context) -> None:
    """Zak Code — a clean-room, vendor-agnostic, API-first agentic coding tool.

    Bare ``zakcode`` starts the chat (elevating itself into the cockpit wherever
    the environment supports it) — the interface is the interface, no launch
    ceremony. ``zakcode --help`` lists the full command surface.
    """
    if ctx.invoked_subcommand is None:
        # chat's params are typer-declared `str` with None defaults (the typer
        # idiom), so route the explicit defaults through an Any-typed mapping.
        defaults: dict[str, Any] = {
            "model": None,
            "prompt": None,
            "provider": None,
            "session": None,
            "workspace": None,
            "server": None,
            "no_rules": False,
            "skill_dir": None,
            "extra_root": None,
            "trace": False,
            "dangerously_skip_permissions": False,
        }
        chat(**defaults)


# Upgrade the console to UTF-8 where possible, then build it with the Zak theme and
# highlight=False (so rich never auto-colors our metadata). GLYPHS resolves to ASCII
# fallbacks on a cp1252 console.
enable_utf8()
console = Console(theme=ZAK_THEME, highlight=False)
GLYPHS = resolve_glyphs(console)

# Quiet third-party startup noise the operator can do nothing about at the prompt:
# the HuggingFace tokenizer-cache symlink warning on Windows and litellm's
# import-time WARNING chatter (missing optional backends). Both are read while the
# library imports, so they count only when set before that. For litellm the setting
# that counts is the one in ``zakcode.providers._env``: the imports above have loaded
# litellm by the time this line runs, so LITELLM_LOG here is only a backstop. Real
# errors still surface via the provider error taxonomy.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("LITELLM_LOG", "ERROR")

# Provider / service API keys we report the *presence* of (never the value).
_PROVIDER_KEY_ENV = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "TAVILY_API_KEY"]


def _sourced(name: str, value: str) -> str:
    """``value`` annotated with WHERE the env var came from.

    A real environment variable always outranks ``~/.zakcode/.env`` (see
    ``config.load_settings``), so an operator editing the user file can be looking at a
    value that never applied. Naming the source turns that silent shadowing into a
    visible one — the panel already does this for provider keys; the settings that
    decide cost and routing deserve it at least as much.
    """
    source = env_source(name)
    if source in ("not set", "env"):
        return value
    # Parentheses, NOT square brackets: rich parses "[...]" as style markup and silently
    # swallows an unknown tag, so "[user .env]" renders as nothing at all. Measured while
    # building this — build_info_lines returned the annotation and the panel did not show
    # it, which is the failure mode this whole change exists to remove.
    return f"{value}  (from {source})"


def _cost_rows(settings: Settings) -> list[tuple[str, str]]:
    """Rows for the cost guarantee and request-shaping knobs.

    These were absent from ``info`` while being exactly the settings that fail SILENTLY:
    an older build simply has no ``local_only`` field, and a shadowed one never applies —
    in both cases every visible row still reads correct. Surfacing them is what makes
    "did my config take?" answerable in one command.
    """
    rows: list[tuple[str, str]] = []
    on = settings.local_only
    rows.append(
        ("Local only", _sourced("ZAKCODE_LOCAL_ONLY", "on" if on else "off (metered allowed)"))
    )
    if on:
        # Only meaningful while the guarantee is on, and the empty case is the actionable
        # one: local_only classifies by model prefix, so with no allowlist a gateway that
        # forwards to metered providers is trusted as local.
        allow = settings.local_api_bases
        rows.append(
            (
                "Local api_bases",
                ", ".join(allow) if allow else "any base trusted -- set ZAKCODE_LOCAL_API_BASES",
            )
        )
    if settings.extra_body:
        rows.append(("Extra body", _sourced("ZAKCODE_EXTRA_BODY", json.dumps(settings.extra_body))))
    if settings.extra_headers:
        # NAMES ONLY, never values: headers are the usual carrier for an auth token and
        # `info` must never print a secret (CLAUDE.md rule 4).
        names = ", ".join(sorted(settings.extra_headers))
        rows.append(("Extra headers", _sourced("ZAKCODE_EXTRA_HEADERS", f"{names} (names only)")))
    return rows


def _provider_key_status() -> dict[str, str]:
    """Map each known provider key env-var to its provenance (never its value).

    Sources: ``env`` / ``workspace .env`` / ``user .env`` (``~/.zakcode/.env``) /
    ``not set`` — the debugging story for "why is it using that key on this
    machine" (D20). Accurate after ``load_settings()`` has run.
    """
    return {name: env_source(name) for name in _PROVIDER_KEY_ENV}


def _gateway_key_row(settings: Settings) -> tuple[str, str]:
    """The gateway key's row: did ``ZAKCODE_API_KEY`` resolve, and from where (ADR-0299).

    A machine that reaches its models through an OpenAI-compatible gateway sends this key and
    none of the cloud-provider keys, so a panel that listed only those read ``not set`` for a
    working setup and could not answer "did my key take?". Provenance only, like theirs: the
    value is never formatted into the row. Whether a key exists is read off ``settings``, the
    object the provider is built from, and where it came from off ``env_source``. A blank
    value gets its own word, because ``ZAKCODE_API_KEY=`` left empty in a file is present to a
    presence check and is still not a key: litellm reads an empty string as no key, so the
    request carries ``OPENAI_API_KEY`` if the environment has one and is not sent otherwise.
    """
    label = "ZAKCODE_API_KEY"
    if settings.api_key is None:
        return label, "not set"
    source = env_source(label)
    # A key handed to ``Settings`` directly (the SDK, a test) has no file or variable behind it.
    where = "in process" if source == "not set" else source
    if not settings.api_key.strip():
        return label, f"empty ({where})"
    return label, f"set ({where})"


def build_info_lines(settings: Settings) -> list[tuple[str, str]]:
    """Build the (label, value) rows shown by ``info``.

    Secret-safe: provider and gateway keys are reported as ``set (<source>)`` / ``not set``
    only — the source names where the value came from, never what it is.
    """
    if settings.default_model in ("auto", "zakpick"):
        # Resolve live (read-only probes) so the panel answers "which model WOULD run here,
        # and why". For `zakpick` this is a friendly per-task table; for `auto`, the single pick.
        from zakcode.providers.resolve import describe_resolution

        model_row = describe_resolution(settings)
    else:
        model_row = display_model_id(settings.default_model, settings.provider_labels)
    rows: list[tuple[str, str]] = [
        ("Model", model_row),
        ("Provider", settings.provider),
        (
            "API base",
            _sourced(
                "ZAKCODE_API_BASE",
                strip_url_credentials(settings.api_base) or "(default for provider)",
            ),
        ),
        ("Fallback model", settings.fallback_model or "(none)"),
        (
            "Temperature",
            "(model default)" if settings.temperature is None else str(settings.temperature),
        ),
        ("Ollama base URL", settings.ollama_base_url),
        ("Permission mode", _sourced("ZAKCODE_PERMISSION_MODE", settings.permission_mode)),
        ("Workspace root", str(settings.workspace_root)),
        ("Search backend", settings.search_backend),
        (
            "WebFetch egress",
            (
                ", ".join(settings.web_allowed_domains)
                if settings.web_allowed_domains
                else "any public host"
            )
            + (" (confirm per call)" if settings.web_fetch_confirm else ""),
        ),
    ]
    if settings.provider_labels:
        # Display only (ADR-0314): the Model row and every line a session shows a person read
        # these names for the token, so the panel says where a name came from. The Provider
        # row above stays the token as configured.
        labels = f"{json.dumps(settings.provider_labels)} (display only)"
        rows.insert(2, ("Provider labels", _sourced("ZAKCODE_PROVIDER_LABELS", labels)))
    if settings.search_backend == "searxng":
        rows.append(("SearXNG URL", strip_url_credentials(settings.searxng_url) or "(not set)"))
    if settings.egress_proxy:
        rows.append(
            (
                "Subprocess egress",
                "proxy -> " + (", ".join(settings.egress_allowed_domains) or "deny all"),
            )
        )
    rows.extend(_cost_rows(settings))
    rows.extend(_window_rows(settings))
    rows.append(_gateway_key_row(settings))
    for name, source in _provider_key_status().items():
        rows.append((name, "not set" if source == "not set" else f"set ({source})"))
    return rows


def _window_rows(settings: Settings) -> list[tuple[str, str]]:
    """One ``Context window`` row per effective model (ADR-0066): the number in force,
    where it came from (the model's config entry or the registry), and whether the server's
    ``/models`` listing agrees — or ``unknown``, which is the value that refuses to run.
    Same enumeration and resolver as the Agent's startup assertion, so ``info`` shows
    exactly what ``cli`` would refuse on. Read-only probes; never raises."""
    from zakcode.providers.litellm_provider import resolve_context_window
    from zakcode.providers.routing import effective_model_entries

    zakpick = settings.default_model == "zakpick"
    listing_cache: dict[str, Any] = {}
    rows: list[tuple[str, str]] = []
    for label, model, declared in effective_model_entries(settings, zakpick=zakpick):
        if model in ("auto", "zakpick"):
            continue  # a routing name, not a model; its categories are listed below it
        shown = display_model_id(model, settings.provider_labels)
        try:
            resolution = resolve_context_window(
                model,
                declared,
                api_base=settings.api_base,
                api_key=settings.api_key,
                local_only=settings.local_only,
                local_api_bases=list(getattr(settings, "local_api_bases", []) or []),
                verify=True,
                listing_cache=listing_cache,
            )
        except Exception:  # noqa: BLE001 — an info panel must never crash on a probe
            rows.append((f"Context window ({label})", f"{shown}: (could not resolve)"))
            continue
        text = f"{shown}: {resolution.describe()}"
        if resolution.window is None and resolution.source == "unknown":
            text += " — REFUSES TO RUN; declare context_window in this model's entry"
        rows.append((f"Context window ({label})", text))
    return rows


@app.command()
def version() -> None:
    """Print the Zak Code version (and the commit, for a VCS install)."""
    typer.echo(f"zakcode {version_line(__version__)}")


def _format_duration(seconds: float) -> str:
    """Format seconds into a compact, human-readable duration string."""
    if seconds < 0:
        seconds = 0
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    h = s // 3600
    m = (s % 3600) // 60
    if m == 0:
        return f"{h}h"
    return f"{h}h{m:02d}m"


def _parse_utc(stamp: Any) -> float | None:
    """Epoch seconds for a status file's ``YYYY-MM-DDTHH:MM:SSZ`` stamp, or ``None``."""
    if not isinstance(stamp, str) or not stamp:
        return None
    try:
        return datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def _resolved_path(path: str) -> str:
    """``path`` made absolute with symlinks resolved, or unchanged when it cannot be."""
    try:
        return str(Path(path).resolve())
    except (OSError, RuntimeError):
        return path


#: What a side call is doing, by the ``call.kind`` the status file records for it (ADR-0276). A
#: kind missing here, from a newer writer, still reads as a side call, by its own name.
_SIDE_CALL_DOING = {
    "summarizer": "compacting the conversation",
    "critic": "reviewing the answer",
    "plan_critique": "critiquing the plan",
    "quality_gate": "scoring the work",
    "difficulty_classifier": "classifying the request",
    "deep_think": "deliberating",
}


def _state_detail(row: dict[str, Any], now: float) -> str:
    """Build a per-state detail string for the status line.

    A model call that has produced output says how long the first output took, which
    tells a slow prompt read from slow generation. A side call says what it is doing, such
    as compacting the conversation. An idle session names its armed wake-up relative to
    ``now`` (an overdue one is the thing to notice) and how its last turn ended.
    """
    st = row.get("state", "?")
    if st == "model_call":
        call = row.get("call") or {}
        phase = call.get("phase", "waiting")
        model = call.get("model") or row.get("model", "")
        kind = call.get("kind")
        if kind:
            # A side call's output is not counted into the file, so it has no phase or
            # character count to show; what it is doing is the news.
            doing = _SIDE_CALL_DOING.get(kind, f"side call {kind}")
            return f"{doing} ({model})" if model else doing
        if phase == "waiting":
            return f"waiting for {model}" if model else "waiting"
        progress = f"{call.get(f'{phase}_chars', 0)} chars"
        started = _parse_utc(call.get("started_at"))
        first_output = _parse_utc(call.get("first_output_at"))
        if started is not None and first_output is not None:
            progress += f", first output after {_format_duration(first_output - started)}"
        return f"{phase} {model} ({progress})" if model else f"{phase} ({progress})"
    if st == "tool":
        tool = row.get("tool") or {}
        name = tool.get("name", "?")
        running = tool.get("running", 1)
        if running > 1:
            return f"{name} (+{running - 1} concurrent)"
        return name
    if st == "working":
        turn = row.get("turn") or {}
        mc = turn.get("model_calls", 0)
        tc = turn.get("tool_calls", 0)
        return f"{mc} calls, {tc} tools"
    parts: list[str] = []
    if st == "idle":
        due = _parse_utc((row.get("wakeup") or {}).get("due_at"))
        if due is not None:
            if due >= now:
                parts.append(f"wake-up in {_format_duration(due - now)}")
            else:
                parts.append(f"wake-up overdue by {_format_duration(now - due)}")
    if st in ("idle", "exited"):
        last = row.get("last_turn") or {}
        if last.get("stop_reason"):
            parts.append(f"last turn {last['stop_reason']}")
    return ", ".join(parts)


@app.command()
def status(
    all_sessions: bool = typer.Option(
        False,
        "--all",
        "-a",
        help="Include stale and exited sessions (the JSON view always does).",
    ),
    workspace_filter: str | None = typer.Option(
        None, "-w", "--workspace", help="Show only sessions in this workspace directory."
    ),
    output_json: bool = typer.Option(
        False, "--json", help="Emit machine-readable JSON: every session, with its liveness."
    ),
) -> None:
    """Show live process status for running sessions.

    Reads the per-session status files that a running ``zakcode cli`` writes.  Each line
    shows the session id, pid, what the process is doing right now, and for how long.  A
    session whose status file has not been updated for 120 seconds is marked ``stale``
    (the process is probably gone); ``--all`` includes those and ``exited`` sessions.

    ``--json`` always lists every session, each with its ``_liveness``: a script reading
    it must be able to tell "no session here" from "the session's process is gone".

    Use ``-w DIR`` to show only sessions whose workspace is that directory.
    """
    from zakcode.session.status_file import STALE_THRESHOLD_SECONDS, read_status_files, status_dir

    sdir = status_dir()
    entries = read_status_files()
    if not entries:
        if output_json:
            typer.echo("[]")
        else:
            typer.echo(f"No status files in {sdir}")
        return

    # Both sides resolved, so a relative, symlinked or differently-rooted spelling of the
    # same directory still matches (on Windows a POSIX-style path resolves onto the drive).
    abs_workspace_filter: str | None = None
    if workspace_filter is not None:
        abs_workspace_filter = _resolved_path(workspace_filter)

    now = time.time()
    rows: list[dict[str, Any]] = []
    for entry in entries:
        # Classify liveness by staleness alone (ADR-0266): never by probing the pid.
        updated = _parse_utc(entry.get("updated_at"))
        if entry.get("state") == "exited":
            liveness = "exited"
        elif updated is None:
            liveness = "unknown"
        else:
            liveness = "stale" if now - updated > STALE_THRESHOLD_SECONDS else "live"

        # Only the human view hides stale and exited sessions. Hiding them from the JSON
        # view would print [] for a box whose one process died, and [] also means "no
        # session", so a script could not tell the two apart (ADR-0266).
        if not all_sessions and not output_json and liveness in ("stale", "exited"):
            continue
        if abs_workspace_filter is not None:
            entry_ws = entry.get("workspace") or ""
            if not entry_ws or _resolved_path(entry_ws) != abs_workspace_filter:
                continue

        entry["_liveness"] = liveness
        rows.append(entry)

    if output_json:
        typer.echo(json.dumps(rows, indent=2))
        return

    if not rows:
        msg = "No live sessions."
        if entries:
            msg += " Pass --all to include stale/exited."
        typer.echo(msg)
        return

    for row in rows:
        sid = row.get("session", "?")[:8]
        pid = row.get("pid", "?")
        lv = row.get("_liveness", "?")
        st = row.get("state", "?")
        since = _parse_utc(row.get("since"))
        dur = _format_duration(now - since) if since is not None else "?"
        detail = _state_detail(row, now)
        tag = f" [{lv}]" if lv != "live" else ""
        line = f"{sid}  pid {pid}  {st} for {dur}"
        if detail:
            line += f"  {detail}"
        line += tag
        typer.echo(line)


#: Files a `uv tool install` from a local checkout rewrites in that checkout; safe to
#: auto-revert before a pull because the install regenerates them anyway.
_INSTALL_CHURN_FILES = frozenset({"pyproject.toml", "uv.lock"})


def _refresh_checkout(directory: str) -> tuple[str, str]:
    """``git pull --ff-only`` the checkout a local-path install came from.

    Reverts ONLY the known install-churn files when they are the whole dirty set
    (the exact manual step operators were performing); any other local change makes
    this refuse rather than risk someone's work. Exits loudly on a non-repo or a
    failed pull. Returns ``(old_sha, new_sha)`` — a local-path install's PEP 610
    metadata records no commit, so these shas are the ONLY truthful before/after
    identity ``update`` has (2026-08-25 field report: the metadata-based verdict
    printed "same commit — you were already current" on a real 2d3134d→c5a1725
    update, because both sides read "0.0.1 (local path)").
    """

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-C", directory, *args], capture_output=True, text=True)

    head = git("rev-parse", "--short", "HEAD")
    if head.returncode != 0:
        notice_error(
            console,
            f"{directory} is not a git checkout",
            "Update it by hand (or reinstall from a git URL), then rerun zakcode update.",
        )
        raise typer.Exit(code=1)
    old_sha = head.stdout.strip()
    status = git("status", "--porcelain")
    dirty = sorted({line[3:].strip() for line in status.stdout.splitlines() if line.strip()})
    if dirty and set(dirty) <= _INSTALL_CHURN_FILES:
        git("checkout", "--", *dirty)
        _dim(console, f"reverted install churn in {', '.join(dirty)}")
    elif dirty:
        notice_error(
            console,
            "checkout has local changes — not touching it",
            "\n".join(dirty[:10]) + "\nCommit, stash, or revert them, then rerun zakcode update.",
        )
        raise typer.Exit(code=1)
    pull = git("pull", "--ff-only")
    if pull.returncode != 0:
        notice_error(console, "git pull failed", (pull.stderr or pull.stdout).strip()[-2000:])
        raise typer.Exit(code=pull.returncode)
    new_sha = git("rev-parse", "--short", "HEAD").stdout.strip()
    if new_sha == old_sha:
        _dim(console, f"checkout already at {old_sha}")
    else:
        _dim(console, f"checkout {old_sha} {GLYPHS['dash']} pulled {GLYPHS['dash']} {new_sha}")
    return old_sha, new_sha


def _uv_receipt_requirements() -> list[dict[str, Any]]:
    """Every requirement uv's install receipt records, or ``[]`` when the receipt is unreadable.

    The receipt (``uv-receipt.toml`` at the tool env root) records each requirement
    as originally requested: zakcode's with its extras and whether it was installed
    editable, then each package added with ``uv tool install --with``. All of it has
    to survive an update. Unreadable receipt ⇒ ``[]``: the update still lands, worst
    case a provider needs one manual reinstall.
    """
    try:
        import tomllib

        data = tomllib.loads((Path(sys.prefix) / "uv-receipt.toml").read_text(encoding="utf-8"))
        found = data.get("tool", {}).get("requirements", [])
    except Exception:  # noqa: BLE001 - the receipt is a nicety, never block the update
        return []
    return [req for req in found if isinstance(req, dict)] if isinstance(found, list) else []


def _uv_receipt_requirement() -> dict[str, Any]:
    """The ``zakcode`` entry of uv's install receipt, or ``{}`` when it has none."""
    return next((req for req in _uv_receipt_requirements() if req.get("name") == "zakcode"), {})


def _uv_with_options() -> list[str]:
    """``--with`` and ``--with-editable`` for each package the receipt records beside zakcode.

    uv writes the receipt from the command that installs, so a reinstall naming zakcode alone
    dropped every package added with ``uv tool install --with`` (ADR-0359). Each comes back in
    the form uv recorded it: a name with its extras, version and marker; a URL; a git
    repository at the ref it named (not the commit that ref was then), so an update follows a
    branch as the install did; a local folder or file; an editable folder.
    """
    from urllib.parse import parse_qs, urlsplit, urlunsplit

    options: list[str] = []
    for req in _uv_receipt_requirements():
        name = req.get("name")
        if not isinstance(name, str) or not name or name == "zakcode":
            continue
        if isinstance(req.get("editable"), str):
            options += ["--with-editable", req["editable"]]
            continue
        extras = req.get("extras")
        if isinstance(extras, list) and extras:
            name += "[" + ",".join(e for e in extras if isinstance(e, str)) + "]"
        local, url, git = req.get("directory") or req.get("path"), req.get("url"), req.get("git")
        if isinstance(url, str):
            sub = req.get("subdirectory")
            spec = f"{name} @ {url}" + (f"#subdirectory={sub}" if isinstance(sub, str) else "")
        elif isinstance(git, str):
            # Recorded as https://host/repo?subdirectory=pkg&rev=main, the ref as it was typed
            # whatever it names; read back as git+https://host/repo@main#subdirectory=pkg.
            parts = urlsplit(git)
            query = parse_qs(parts.query)
            ref = query.get("rev", [""])[0]
            repo = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
            spec = f"{name} @ " + ("" if repo.startswith("git+") else "git+") + repo
            spec += (f"@{ref}" if ref else "") + (
                f"#subdirectory={query['subdirectory'][0]}" if "subdirectory" in query else ""
            )
        elif isinstance(local, str):
            spec = f"{name} @ {Path(local).absolute().as_uri()}"
        else:
            specifier = req.get("specifier")
            spec = name + (specifier if isinstance(specifier, str) else "")
        marker = req.get("marker")
        options += ["--with", spec + (f" ; {marker}" if isinstance(marker, str) and marker else "")]
    return options


def _uv_tool_spec(source: str, added: Sequence[str] = ()) -> str:
    """``zakcode[extras] @ source``, extras recovered from uv's install receipt, then ``added``.

    Dropping the extras on update would silently uninstall a provider (e.g.
    ``[google]`` = the vertex deps). An extra ``added`` is in the receipt the reinstall writes,
    so every update after it keeps it too (ADR-0340).
    """
    got = _uv_receipt_requirement().get("extras")
    extras = [e for e in got if isinstance(e, str)] if isinstance(got, list) else []
    extras += [e for e in added if e not in extras]
    name = "zakcode" + (f"[{','.join(extras)}]" if extras else "")
    return f"{name} @ {source}"


def _declared_extras() -> frozenset[str] | None:
    """The optional extras this zakcode declares, read from its install metadata.

    None when the metadata cannot be read; ``update --extra`` then passes the name on unchecked
    and the installer judges it.
    """
    try:
        from importlib.metadata import metadata

        return frozenset(metadata("zakcode").get_all("Provides-Extra") or ())
    except Exception:  # noqa: BLE001 - a check that cannot run must not block the update
        return None


def _checkout_note(checkout: str, old_sha: str, new_sha: str) -> str:
    """What is true of the checkout once the update has pulled it, for a message or a log that says
    the update stopped: it stays pulled, and an editable install runs it (ADR-0291). Empty when
    the pull brought nothing."""
    if old_sha == new_sha:
        return ""
    return (
        f"The checkout {checkout} was pulled from {old_sha} to {new_sha} and stays there. An "
        f"editable install runs the checkout's code, so to run the old code again: "
        f'git -C "{checkout}" reset --hard {old_sha}'
    )


def _unchanged(note: str) -> str:
    """The closing sentences of a refusal that comes after the pull, before anything is replaced."""
    return "The installed environment was not changed." + (f" {note}" if note else "")


def _update_dir(note: str = "") -> Path:
    """Where an update keeps its working files, created on the way: the lock export and, on
    Windows, the second process's script, job and log.

    A home that cannot be written stops the update here with a message, not a traceback after the
    pull; ``note`` is what to say about the checkout when it was already pulled.
    """
    work = zakcode_home() / "update"
    try:
        work.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        notice_error(
            console, "cannot keep the update's working files", f"{work}: {exc}\n{_unchanged(note)}"
        )
        raise typer.Exit(code=1) from exc
    return work


def _pin_to_lock(uv: str, checkout: str, note: str = "") -> Path:
    """Export the checkout's ``uv.lock`` as a constraints file for the reinstall.

    Without it ``uv tool install`` resolves every dependency afresh to the newest version, which
    is neither what CI tested nor what an install pinned to the lock was meant to get (measured:
    of the 78 packages an unpinned install and the lock share, 52 came out at another version,
    and the install added 10 more that the lock does not contain). ``--locked`` refuses a lock
    that no longer matches ``pyproject.toml`` instead of quietly pinning to a stale one. This runs
    before anything is replaced, so a refusal leaves the installed environment as it was; the
    checkout it reads is already pulled, which ``note`` says (ADR-0291).

    The export carries no hashes, because ``uv tool install`` does not check one in a constraints
    file (measured on uv 0.12.5 and 0.13.1: a wrong hash installed, where ``uv pip install``
    refused it), so they would promise a check nobody makes. The lock pins versions, not bytes,
    and it does not pin the build backend either: ``pyproject.toml`` pins that, and the build
    reads it from the checkout this export reads (ADR-0300).
    """
    dest = _update_dir(note) / "constraints.txt"
    proc = subprocess.run(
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
            "--output-file",
            str(dest),
        ],
        cwd=checkout,
        capture_output=True,
        text=True,
        errors="replace",
    )
    if proc.returncode != 0:
        notice_error(
            console,
            "cannot pin the update to uv.lock",
            (proc.stderr or proc.stdout).strip()[-2000:] + f"\n{_unchanged(note)}",
        )
        raise typer.Exit(code=proc.returncode)
    return dest


#: Prints the build identity of the zakcode this interpreter imports. Run in a fresh process,
#: because the one that ran the update has its importlib metadata cached from before it.
_VERSION_PROBE = (
    "from zakcode import __version__ as v;"
    "from zakcode.build_info import version_line;"
    "print(version_line(v))"
)


def _reinstall_commands(
    source: str, checkout: str | None = None, note: str = "", extras: Sequence[str] = ()
) -> list[list[str]]:
    """The reinstall invocations for this environment: uv when uv owns it, else pip.

    A uv tool environment has NO pip module, so ``sys.executable -m pip`` fails
    there; the ``uv-receipt.toml`` at the env root is the discriminator. uv is one
    command (a full resolve, dependencies included) and it carries four things
    forward that a bare ``uv tool install`` would drop (ADR-0291): the Python the
    install runs on, ``--editable`` when the install was editable, the packages
    added with ``--with`` (ADR-0359), and, for a ``checkout``, the versions its
    ``uv.lock`` pins. pip is TWO: the
    ``--force-reinstall --no-deps`` pass replaces the package code even when the
    version string is unchanged (pip's same-version no-op trap) without churning
    the whole dependency tree — but it also means a build that ADDS a dependency
    installs without it (measured live 2026-08-25: prompt_toolkit missing after
    an update, the say box silently fell back to its no-Esc reader). The second,
    plain pass resolves the freshly-installed package's dependency list and
    installs only what is missing.

    The commands run in the update folder (``_update_dir``) and name the constraints file
    without its folder: uv before 0.13.0 splits a ``--constraints`` value at a space (measured on
    0.11.33, 0.12.5 and 0.12.24), and a Windows profile folder, which holds the update folder,
    can have one (ADR-0301).
    """
    if (Path(sys.prefix) / "uv-receipt.toml").is_file():
        uv = shutil.which("uv")
        if uv is None:
            notice_error(
                console,
                "this install is uv-managed but no uv on PATH",
                "Install uv (or run its reinstall by hand), then rerun zakcode update.",
            )
            raise typer.Exit(code=1)
        options = ["--python", f"{sys.version_info.major}.{sys.version_info.minor}"]
        if _uv_receipt_requirement().get("editable"):
            options.append("--editable")
        options += _uv_with_options()
        if checkout is not None:
            options += ["--constraints", _pin_to_lock(uv, checkout, note).name]
        spec = _uv_tool_spec(source, extras)
        return [[uv, "tool", "install", "--force", "--reinstall", *options, spec]]
    pip = [sys.executable, "-m", "pip", "install"]
    with_extras = "zakcode" + (f"[{','.join(extras)}]" if extras else "")
    return [
        [*pip, "--force-reinstall", "--no-deps", f"zakcode @ {source}"],
        [*pip, f"{with_extras} @ {source}"],  # the extras' dependencies come with this pass
    ]


def _replaces_its_own_env() -> bool:
    """True when the reinstall would replace the environment this process runs from, on Windows.

    That is the one case that cannot be done in this process: Windows will not delete the files
    of a program that is running, and ``uv tool install --force --reinstall`` deletes the whole
    environment before it builds the next. Run from inside it, uv removed every dependency and
    then stopped at ``Scripts\\python.exe``, leaving an install that could not start (ADR-0291).
    """
    return sys.platform == "win32" and (Path(sys.prefix) / "uv-receipt.toml").is_file()


def _other_programs_in(env_dir: Path) -> list[tuple[int, str]] | None:
    """``(pid, program)`` of every OTHER process that runs from a file inside ``env_dir``.

    ``None`` when they cannot be listed (no PowerShell, a policy that blocks it). That is not
    fatal, but the listing is the only thing that refuses a busy install: a program that merely
    runs from the environment does not stop the second process's move (measured on Windows,
    ADR-0291). The update then completes, the old install is left where it cannot be deleted, and
    the program keeps running from it until it is restarted. A program that has a file open in the
    environment, or works in its folder, is refused by the move and not by this listing.
    """
    script = (
        "Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and "
        "$_.ExecutablePath.StartsWith($env:ZAKCODE_ENV_DIR, "
        "[StringComparison]::OrdinalIgnoreCase) } | "
        "ForEach-Object { '{0}|{1}|{2}' -f $_.ProcessId, $_.ParentProcessId, $_.ExecutablePath }"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            env={**os.environ, "ZAKCODE_ENV_DIR": str(env_dir).rstrip("\\/") + os.sep},
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    running: dict[int, tuple[int, str]] = {}
    for line in proc.stdout.splitlines():
        pid, _, rest = line.partition("|")
        parent, _, program = rest.partition("|")
        if pid.strip().isdigit() and parent.strip().isdigit():
            running[int(pid)] = (int(parent.strip()), program.strip())
    # This command runs under the interpreter the environment was built from, outside it, and was
    # started by the environment's own `Scripts\python.exe` shim, which sits inside it and exits
    # with this process. That shim, and any other process between this one and the first ancestor
    # outside the environment, is not an "other program". The launcher in the tool bin directory
    # is outside the environment and is never listed.
    mine = {os.getpid()}
    ancestor = os.getppid()
    while ancestor in running and ancestor not in mine:
        mine.add(ancestor)
        ancestor = running[ancestor][0]
    return [
        (pid, program) for pid, (_parent, program) in sorted(running.items()) if pid not in mine
    ]


#: Win32 process-creation flags. Spelled as numbers because ``subprocess`` defines the names on
#: Windows only, and this module is type-checked everywhere.
_DETACHED_PROCESS = 0x00000008
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def _manual_reinstall(commands: list[list[str]], work: Path) -> str:
    """The reinstall as the lines to run by hand from a shell that is not running zakcode, starting
    in ``work``, the update folder the commands run in (ADR-0301). ``pushd`` changes folder, and
    drive, in both cmd and PowerShell."""
    lines = [f'pushd "{work}"', *(subprocess.list2cmdline(command) for command in commands)]
    return "\n".join("  " + line for line in lines)


def _finish_in_second_process(
    commands: list[list[str]], old: str, new_sha: str, note: str = ""
) -> None:
    """Hand the reinstall to ``swap_install.py``, which runs after this process has exited.

    The helper is copied out of the package first and run by the interpreter the environment was
    built from, which lives outside it: neither may sit in the environment being replaced. It is
    detached, with no console to close under it, and asked to leave any job object this process
    is in, so closing the terminal does not stop an update half way. It moves the environment
    aside, reinstalls, checks the result starts, and puts the old environment back if anything
    fails; its log ends with ``update complete`` or ``update failed`` and what was done about it,
    and says before the move how to undo it by hand. ``note`` is the sentence about the checkout
    this update pulled, which the helper writes after any failure (ADR-0291).
    """
    env_dir = Path(sys.prefix)
    base = Path(getattr(sys, "_base_executable", None) or sys.executable)
    work = _update_dir(note)
    if env_dir.resolve() in base.resolve().parents:
        notice_error(
            console,
            "cannot update from this install on Windows",
            f"Its Python ({base}) lives inside the environment the update replaces. "
            f"{_unchanged(note)}\nReinstall from a shell that is not running zakcode:\n"
            f"{_manual_reinstall(commands, work)}",
        )
        raise typer.Exit(code=1)
    script, job_file, log = work / "swap_install.py", work / "job.json", work / "update.log"
    backup = env_dir.with_name(env_dir.name + ".update-backup")
    job = {
        "wait_pid": os.getpid(),
        "env_dir": str(env_dir),
        "backup_dir": str(backup),
        "commands": commands,
        "verify": [str(env_dir / "Scripts" / "python.exe"), "-c", _VERSION_PROBE],
        "cwd": str(work),
        "log": str(log),
        "old": old,
        "new_sha": new_sha,
        "checkout_note": note,
    }
    try:
        shutil.copyfile(Path(__file__).with_name("swap_install.py"), script)
        job_file.write_text(json.dumps(job, indent=2), encoding="utf-8")
        log.write_text(f"{time.strftime('%H:%M:%S')} update handed to a second process\n", "utf-8")
    except OSError as exc:  # a full disk, a file another program holds: the pull has already run
        notice_error(
            console,
            "could not prepare the second process",
            f"{exc}\n{_unchanged(note)}\nReinstall from a shell that is not running zakcode:\n"
            f"{_manual_reinstall(commands, work)}",
        )
        raise typer.Exit(code=1) from exc
    flags = _DETACHED_PROCESS | _CREATE_NEW_PROCESS_GROUP
    for extra in (_CREATE_BREAKAWAY_FROM_JOB, 0):  # a job that forbids breakaway refuses the flag
        try:
            subprocess.Popen(
                [str(base), str(script), str(job_file)],
                creationflags=flags | extra,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
            break
        except OSError as exc:
            last = exc
    else:
        notice_error(
            console,
            "could not start the second process",
            f"{last}\n{_unchanged(note)}\nReinstall from a shell that is not running zakcode:\n"
            f"{_manual_reinstall(commands, work)}",
        )
        raise typer.Exit(code=1)
    _dim(
        console,
        "Windows will not replace the program it is running, so the reinstall finishes in a "
        "second process once this command exits",
    )
    _dim(console, f"progress and result: {log}")
    _dim(
        console,
        'zakcode is unavailable for about a minute; the log ends with "update complete", or says '
        "how the old install was put back",
    )
    _dim(
        console,
        f"the old install is kept in {backup} until the new one starts; if the update is cut "
        "off, the log says how to put it back by hand",
    )


@app.command()
def update(
    ref: str = typer.Argument("main", help="Git ref to install (VCS-URL installs only)."),
    extra: list[str] = typer.Option(  # noqa: B008 — typer convention
        [],
        "--extra",
        help=(
            "Add one of zakcode's optional extras to the install, e.g. google for Vertex AI. "
            "May be repeated. Updates after this one keep it."
        ),
    ),
) -> None:
    """Update Zak Code in place, whichever way it was installed.

    Both supported shapes come from the install's own PEP 610 metadata, so nothing
    needs configuring:

    - **git-URL install** (``pip/uv install 'zakcode @ git+https://…'``): reinstall
      from that URL at ``REF``.
    - **local-checkout install** (``uv tool install 'zakcode[…] @ file:///path'``):
      ``git pull`` the checkout first — auto-reverting the ``pyproject.toml`` /
      ``uv.lock`` churn a prior install left behind — then force-reinstall from it,
      with every dependency at the version the checkout's ``uv.lock`` pins, an
      editable install kept editable, and the same Python (ADR-0291).

    Owns the traps: a plain ``pip install --upgrade`` silently keeps the old build
    when the version string is unchanged (measured 2026-08-21), and a uv tool
    environment carries no pip, so the reinstall leg goes through ``uv tool install
    --force --reinstall`` whenever uv owns this install (extras recovered from uv's
    receipt). On Windows that reinstall replaces the environment this command runs
    from, which Windows refuses to do under a running program, so it finishes in a
    second process after this one exits, refuses while another program runs from the
    install, and puts the old install back if anything fails (ADR-0291). Prints
    old → new build identity. Elsewhere, running chat sessions notice the new
    install at their next idle prompt and restart themselves into it, resuming
    their session (ADR-0034), and a running web app does the same once no turn is
    in flight, continuing its chat (ADR-0333) — no operator action needed. On
    Windows they run from the install being replaced, so the command refuses until
    they are closed.

    ``--extra NAME`` adds one of zakcode's optional extras (``google`` for Vertex AI) to the
    install, which is how an install that lacks one gets it without being reinstalled by hand. A
    name zakcode does not declare is refused before anything is pulled (ADR-0340).
    """
    known = _declared_extras()
    unknown = [name for name in extra if known is not None and name not in known]
    if unknown:
        notice_error(
            console,
            f"zakcode has no extra named {', '.join(unknown)}",
            f"Its extras are: {', '.join(sorted(known or ()))}. Nothing was changed.",
        )
        raise typer.Exit(code=2)
    old = version_line(__version__)
    url = build_url()
    directory = build_dir()
    second_process = _replaces_its_own_env()
    if second_process:
        busy = _other_programs_in(Path(sys.prefix))
        if busy:
            notice_error(
                console,
                "other programs are running from this install",
                "\n".join(f"  pid {pid}  {program}" for pid, program in busy[:10])
                + "\nWindows will not replace files a running program holds. Close them (every "
                "zakcode session, the web app included) and run zakcode update again. Nothing "
                "was changed.",
            )
            raise typer.Exit(code=1)
    shas: tuple[str, str] | None = None
    note = ""  # what to tell the reader about the checkout if the update stops after the pull
    if url is not None:
        source = f"git+{url}@{ref}"
        _dim(console, f"updating from {url} @ {ref} …")
    elif directory is not None:
        if ref != "main":
            _dim(console, "ref ignored — a local-checkout install pulls its tracked branch")
        shas = _refresh_checkout(directory)
        note = _checkout_note(directory, *shas)
        source = Path(directory).as_uri()
        _dim(console, f"reinstalling from {directory} …")
    else:
        notice_error(
            console,
            "cannot self-update — no recorded install source",
            "This build was installed from neither a git URL nor a local checkout,\n"
            "so there is nothing to pull from. Reinstall from your original source, e.g.:\n"
            '  pip install --force-reinstall --no-deps "zakcode @ git+https://github.com/<owner>/Zak-Code.git"',
        )
        raise typer.Exit(code=1)
    commands = _reinstall_commands(source, directory, note, extra)
    if second_process:
        before = old.replace("(local path)", f"(git {shas[0]})") if shas is not None else old
        _finish_in_second_process(commands, before, shas[1] if shas is not None else "", note)
        return
    work = _update_dir(note)  # where the commands run: they name the constraints file alone
    for command in commands:
        proc = subprocess.run(command, capture_output=True, text=True, cwd=work)
        if proc.returncode != 0:
            notice_error(console, "reinstall failed", (proc.stderr or proc.stdout).strip()[-2000:])
            raise typer.Exit(code=proc.returncode)
    # Fresh process: this one's importlib metadata is cached pre-update.
    probe = subprocess.run([sys.executable, "-c", _VERSION_PROBE], capture_output=True, text=True)
    new = probe.stdout.strip() if probe.returncode == 0 and probe.stdout.strip() else "(unreadable)"
    if shas is not None:
        # A local-path install's metadata carries no commit — both sides would read
        # "(local path)" and the verdict below would ALWAYS say "same commit", even
        # right after a real pull. The checkout's own before/after shas are the
        # truthful identity, so display and compare with those instead.
        old = old.replace("(local path)", f"(git {shas[0]})")
        if new != "(unreadable)":
            new = new.replace("(local path)", f"(git {shas[1]})")
    console.print(
        margin(
            Text.assemble(
                ("updated  ", ""),
                (old, "notice.dim"),
                ("  →  ", "notice.dim"),
                (new, "arg.value"),
            )
        )
    )
    if new == old != "(unreadable)":
        _dim(console, "same commit — you were already current")
    _dim(
        console,
        "running chat sessions and web apps restart into the new build once they are idle",
    )


@app.command()
def info() -> None:
    """Show resolved configuration and detected providers (never prints secrets)."""
    settings = load_settings()
    g = GLYPHS
    console.print(
        margin(
            Text.assemble(
                (g["spark"] + " ", "brand"),
                ("Zak Code ", "banner.title"),
                (version_line(__version__), "banner.version"),
            )
        )
    )
    console.print()
    console.print(margin(kv_table(build_info_lines(settings))))
    console.print()
    console.print(
        margin(
            Text.assemble(
                ("start the interactive agent with ", "banner.hint"),
                ("zakcode cli", "banner.title"),
            )
        )
    )


@app.command(name="eval")
def eval_(
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Show each probe's detail/error line."
    ),
) -> None:
    """Run the behavioral eval suite against the agent (offline, scripted providers).

    Drives the real agent loop with deterministic no-network providers and checks the
    invariants the project must never regress (completion detection, safety rejection,
    plan-mode read-only, doom-loop halting, partial-failure recovery, long-horizon
    compaction). Exits non-zero if any probe fails, so it can gate CI.
    """
    import tempfile

    from zakcode.evals import hermetic_env, run_evals_sync
    from zakcode.evals.probes import build_default_suite

    with tempfile.TemporaryDirectory(prefix="zakcode-eval-") as workspace, hermetic_env():
        report = run_evals_sync(build_default_suite(workspace))

    table = Table(
        title="Zak Code - behavioral evals",
        show_header=True,
        box=None,
        header_style="banner.label",
    )
    table.add_column("probe")
    table.add_column("result")
    if verbose:
        table.add_column("detail")
    for r in report.results:
        mark = Text("PASS", style="ok") if r.passed else Text("FAIL", style="err")
        row: list[RenderableType] = [Text(r.name), mark]
        if verbose:
            row.append(Text(r.detail) if r.passed else Text(r.error or "", style="err"))
        table.add_row(*row)
    console.print(table)
    # ASCII-only summary line: the Windows console default (cp1252) cannot encode
    # marks like U+2713, which would crash rendering on a plain terminal.
    summary = f"{report.passed}/{report.total} passed"
    if report.ok:
        console.print(Text(f"OK: {summary}", style="ok"))
    else:
        console.print(Text(f"FAIL: {summary} - {report.failed} failed", style="err"))
        raise typer.Exit(code=1)


# ── chat: interactive REPL (thin client) ──────────────────────────────────────

#: Rotating banner tips (one per day, never random — stable for eyeball diffs).
_TIPS: tuple[str, ...] = (
    "mention a file by path and Zak reads it before answering",
    "/plan <task> drafts a read-only plan before anything runs",
    "/todo shows the live plan in full (the harness prints one line per edit)",
    "/compact summarizes older history to free up context",
    "ctrl-c interrupts a running reply without leaving the chat",
    "/skills lists what Zak can load; invoke one with /<name>",
)

#: Grouped /help sections (section heading, (command, description) rows) — the
#: full current command set, grouped session / agent / integrations.
_HELP_SECTIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "session",
        (
            ("/help", "this list"),
            ("/model", "show the active model"),
            ("/cost", "session token usage and cost"),
            ("/compact", "summarize older history to free context"),
            ("/clear", "start a fresh session"),
            ("/resume [id]", "list saved sessions, or resume one"),
            ("/exit /quit", "leave the chat"),
        ),
    ),
    (
        "agent",
        (
            ("/permissions", "permission mode and session grants"),
            ("/hooks", "configured lifecycle hooks"),
            ("/agents", "sub-agent types available for delegation"),
            ("/plan <task>", "draft a plan (read-only, never executes)"),
            ("/todo", "the live plan in full"),
        ),
    ),
    (
        "integrations",
        (
            ("/mcp [connect]", "list or connect MCP servers"),
            ("/plugins", "discovered plugins (loaded / skipped / failed)"),
            ("/skills", "discovered skills (invoke one with /<name>)"),
        ),
    ),
)


def _print_help(console: Console) -> None:
    """Print the grouped /help layout: spark header, three sections, dim hint."""
    g = resolve_glyphs(console)
    console.print(
        margin(
            Text.assemble(
                (g["spark"] + " ", "brand"),
                ("Zak Code ", "banner.title"),
                (version_line(__version__), "banner.version"),
            )
        )
    )
    for name, rows in _HELP_SECTIONS:
        console.print()
        console.print(Padding(heading(name), (0, 0, 0, 4)))
        # escape(): table cells parse markup, and "/mcp [connect]" must render
        # its brackets literally (the same trap as the old "[y]" key hints).
        console.print(Padding(kv_table([(escape(k), escape(v)) for k, v in rows]), (0, 0, 0, 6)))
    console.print()
    console.print(
        Padding(
            Text.assemble(
                ("ctrl-c interrupts a running reply", "banner.hint"),
                (f" {g['dot']} ", "banner.hint"),
                ("anything else talks to Zak", "banner.hint"),
            ),
            (0, 0, 0, 4),
        )
    )


def _dim(console: Console, msg: str) -> None:
    """One dim line in the shared document margin (the slash-command notice style)."""
    console.print(margin(Text(msg, style="notice.dim")))


#: Seconds within which a second Ctrl-C at the input prompt exits the REPL.
#: One press never exits (it clears the moment and hints); see the prompt loops.
_CTRL_C_EXIT_WINDOW_S = 2.0

#: Presses closer together than this are one physical GESTURE (a frustrated hammer at a
#: hung turn), never a deliberate "yes, exit" second press. Applied only when the window
#: was armed by a MID-TURN interrupt: at an idle prompt a rapid double-press is the
#: documented exit gesture and stays one. Field incident 2026-08-26: a hammer at a
#: slow model call rode the freshly-armed window straight into REPL exit — and the
#: cockpit chat pane chains the whole tmux session's teardown onto REPL exit, so one
#: gesture took down every pane.
_CTRL_C_GESTURE_S = 0.35

#: How long the mid-turn interrupt teardown pumps the loop waiting for the cancelled
#: turn task to unwind. A tool that ignores cancellation must not hang the teardown
#: forever — state is already persisted at message boundaries, so after this the CLI
#: abandons the drain and returns to the prompt.
_INTERRUPT_DRAIN_TIMEOUT_S = 5.0

#: Monotonic time of the most recent Ctrl-C anywhere in the CLI — the prompt loops AND a
#: mid-turn interrupt share this one window, so two presses total always exit. Module-level
#: because the presses land in different functions: with a per-loop local, interrupting a
#: RUNNING turn did not arm the window and exiting took interrupt + arm + exit = three
#: presses (field report 2026-08-26 — and a fourth to kill the cockpit's say pane on
#: builds predating the #210 teardown chain).
_LAST_CTRL_C = 0.0

#: True when _LAST_CTRL_C was stamped by a mid-turn interrupt (or a press absorbed as
#: part of that same gesture) rather than an at-prompt press. Gates the gesture
#: refractory in _ctrl_c_disposition: only a mid-turn-armed window absorbs rapid
#: follow-on presses.
_LAST_CTRL_C_MID_TURN = False


def _ctrl_c_disposition() -> str:
    """Classify an at-prompt Ctrl-C against the shared double-press window.

    Returns ``"exit"`` (deliberate second press inside the window), ``"absorb"``
    (rapid tail of the same hammer gesture that just interrupted a turn — never an
    exit), or ``"arm"`` (first press: warn and start the window). Owns all writes to
    the module window state, so both prompt loops share one contract.
    """
    global _LAST_CTRL_C, _LAST_CTRL_C_MID_TURN
    now = time.monotonic()
    elapsed = now - _LAST_CTRL_C
    from_turn = _LAST_CTRL_C_MID_TURN
    _LAST_CTRL_C = now
    if from_turn and elapsed <= _CTRL_C_GESTURE_S:
        # Same physical gesture as the press that interrupted the turn: the hammer
        # continues for as long as presses stay rapid, however many there are.
        return "absorb"
    _LAST_CTRL_C_MID_TURN = False
    if elapsed <= _CTRL_C_EXIT_WINDOW_S:
        return "exit"
    return "arm"


def _absorb_interrupts(step: Callable[[], None]) -> None:
    """Run one teardown step to completion, absorbing hammered Ctrl-C presses.

    Between a mid-turn interrupt and the next live prompt there is no place a
    KeyboardInterrupt can mean anything except "still mashing at the hung thing" —
    and one escaping here unwinds the REPL itself (in the cockpit, the pane chain
    then tears down the whole tmux session). Retry the step until it completes.
    """
    while True:
        try:
            step()
            return
        except KeyboardInterrupt:
            continue


def _drop_stale_size_env() -> None:
    """Ignore COLUMNS/LINES env vars that contradict the real terminal size.

    Terminal width detection prefers the ``COLUMNS``/``LINES`` env vars over the
    tty ioctl (``shutil.get_terminal_size`` contract). Bash keeps these as UNexported
    shell vars, so when they appear in the environment it is almost always a stale
    export from a sourced env script or a parent launched at a different size — and
    every wrapped line then renders in a narrow column with dead whitespace to the
    right (2026-08-25 operator report, wide terminal rendering at ~80 cols). Dropped
    whenever a real tty disagrees with them, so a deliberate ``COLUMNS=80 zakcode cli``
    in a wider terminal is dropped too. A matching value — or a non-tty stdout, where
    the vars are the only signal — is left alone.
    """
    stdout = sys.__stdout__
    if stdout is None:
        return
    try:
        real = os.get_terminal_size(stdout.fileno())
    except (OSError, ValueError):
        return  # no tty behind stdout — the env vars are the only width signal; keep them
    for var, true_value in (("COLUMNS", real.columns), ("LINES", real.lines)):
        raw = os.environ.get(var, "").strip()
        if raw and raw != str(true_value):
            del os.environ[var]


def _enable_multiline_paste() -> None:
    """Make a multi-line paste land in the input line instead of auto-sending.

    Without readline, ``input()`` returns at the FIRST pasted newline — the first
    line fires as a message immediately and the remaining lines fire one-by-one as
    subsequent messages (2026-08-25 operator report). Loading readline and turning
    on bracketed paste makes the terminal deliver the whole paste as one editable
    block: nothing is sent until the operator presses Enter, and the returned string
    carries the embedded newlines. POSIX-only nicety — a platform without readline
    (or a libedit that rejects the binding) just keeps today's behavior.
    """
    if sys.platform == "win32":
        return  # no GNU readline; pastes keep today's behavior
    if not sys.stdin.isatty():
        return
    try:
        import readline

        readline.parse_and_bind("set enable-bracketed-paste on")
    except Exception:  # noqa: BLE001 - strictly a best-effort enhancement
        return


def _prepare_interactive_terminal() -> None:
    """One-time terminal hygiene for an interactive command: width truth + paste safety."""
    _drop_stale_size_env()
    _enable_multiline_paste()


def _age_str(seconds: float) -> str:
    """Compact human age for the ``/resume`` picker: ``12s`` / ``3m`` / ``5h`` / ``2d`` ago."""
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{int(seconds)}s ago"
    if seconds < 3600:
        return f"{int(seconds // 60)}m ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h ago"
    return f"{int(seconds // 86400)}d ago"


#: Replay caps for a resumed transcript: last N visible messages, chars per message.
_REPLAY_MESSAGE_LIMIT = 12
_REPLAY_CHAR_LIMIT = 2000


def _rebind_status(agent: Any) -> None:
    """Point the live status file at the session ``/clear`` or ``/resume`` swapped in.

    The status writer is bound to one session id (ADR-0266), so without this the file
    stopped following the REPL at its first session swap. Fire-and-forget, like the
    writer's start: a status file that cannot follow costs the file, never the session.
    """
    from zakcode.session.status_file import get_writer

    with contextlib.suppress(Exception):
        wakeup = getattr(agent.session, "pending_wakeup", None)
        get_writer().rebind(
            agent.session.id, wakeup_due_at=wakeup.due_at if wakeup is not None else None
        )


def _announce_resume(console: Console, agent: Any) -> None:
    """Resume safety (ADR-0033): compact a transcript that is unsafe to continue verbatim.

    A document last saved by another build, or whose last turn collapsed
    (``RESUME_COMPACT_STOP_REASONS``), is compacted before the first prompt so neither the
    stale build's behavior nor the failure spiral carries over into the resumed session — the
    2026-08-26 field collapse resumed an old-build transcript on a process that was itself
    still the old build. The human is told why in one line. Must run on the session event
    loop (the compaction is a provider call that shares the loop every later turn uses).

    The build compared is :func:`running_build`, the reading the loop stamps the document
    with when it saves (ADR-0034). ``build_commit`` is ``None`` on an install from a local
    path, whose label is its checkout's HEAD: read here, it made every such resume look
    like another build's, and compacted a transcript this same build had written.
    """
    notice = agent.session.resume_notice(running_build=running_build())
    if notice is None:
        return
    notice_warn(console, notice)
    compacted = _run_async(agent.loop.compact_now(trigger="resume"))
    notice_info(
        console,
        "context compacted before resuming" if compacted else "nothing old enough to compact",
    )


def _harness_skill_turn(agent: Any, name: str, args: str, note: str) -> str | None:
    """``/<name> <args>`` composed the way the loop delivers a hook-named skill (ADR-0187):
    the command frame with ``note`` folded into its message line, plus page 1 — or ``None``
    when this agent cannot compose it (a stand-in without the seam, an unknown, refused or
    unreadable skill); the caller then falls back to its prose line."""
    compose = getattr(agent, "compose_skill_turn", None)
    if compose is None:
        return None
    import inspect

    if "source" not in inspect.signature(compose).parameters:
        return None
    try:
        result = _run_async(compose(name, args, source="harness"))
    except Exception:  # noqa: BLE001 — a broken composer must never break the door
        return None
    turn_text = getattr(result, "turn_text", None)
    if not getattr(result, "invoked", False) or not turn_text:
        return None
    if getattr(result, "denied_reason", None) or getattr(result, "error", None):
        return None
    from zakcode.agent.loop import harness_skill_turn_text

    return harness_skill_turn_text(str(turn_text), note)


def _hook_named_skill_turn(agent: Any, reason: str, note: str) -> str | None:
    """The skill a Stop hook's continuation names, composed for delivery (ADR-0187), or
    ``None`` when it names none or it cannot be composed."""
    from zakcode.agent.loop import skill_reentry_in

    reentry = skill_reentry_in(reason)
    if reentry is None:
        return None
    return _harness_skill_turn(agent, reentry[0], reentry[1], note)


def _hold_sentinel_if_provider_down(console: Console, agent: Any, slot: Any) -> bool:
    """Hold a due autonomous-loop sentinel when the provider would refuse the turn it opens
    (ADR-0250); ``True`` when it was held and no turn should open.

    The session's current provider is asked ``unreachable()`` — one short ``GET /models``
    against its ``api_base`` — and a provider without that method, without a base, or with a
    base that answers lets the sentinel fire as before. Otherwise the slot puts the sentinel
    back at the provider backoff (600 s doubling to 3600 s across consecutive failures, the
    same streak a provider-failed sentinel turn counts on) and the human is told in one line.
    Measured 2026-09-25: without this, each firing into a powered-off pod cost a compaction
    whose summarizer failed, four 900 s retry budgets and a ``veto_stall`` — and on the second
    identical cycle the repeat guard cancelled the net for good.
    """
    provider = getattr(getattr(agent, "loop", None), "provider", None)
    probe = getattr(provider, "unreachable", None)
    reason = probe() if callable(probe) else None
    if reason is None:
        return False
    held = slot.hold_unfired_sentinel()
    notice_warn(
        console,
        f"wake-up held: {reason}; the loop re-enters in {held.delay_seconds}s "
        f"(provider failure {getattr(agent.session, 'sentinel_provider_repeats', '?')} running)",
    )
    return True


def _loop_sentinel_turn(console: Console, agent: Any) -> str | None:
    """The turn that resolves a fired autonomous-loop sentinel (ADR-0187): the skill the
    session's last hook-named re-entry ran (``Session.loop_skill``), composed by the
    harness — after the context of a ``veto_stall`` or a ``degenerated`` end (ADR-0414) is
    compacted, as a collapsed turn's is — or ``None`` when no such skill is known, in which
    case the sentinel fires as the prose line it always did (ADR-0094)."""
    from zakcode.wakeup import LOOP_WAKE_NOTE

    session = getattr(agent, "session", None)
    spec = str(getattr(session, "loop_skill", "") or "").strip()
    if not spec:
        return None
    name, _, args = spec.partition(" ")
    if getattr(session, "last_stop_reason", "") in ("veto_stall", "degenerated"):
        _announce_resume(console, agent)  # the stalled context is compacted, as on a resume
    return _harness_skill_turn(agent, name, args.strip(), LOOP_WAKE_NOTE)


#: Turn ends after which an unattended session is continued (ADR-0090): the turn collapsed
#: with nobody at the prompt to notice. The same set gates the continuation after a build
#: restart (ADR-0263): a restart continues only what the old build would have continued.
_KICK_STOP_REASONS = frozenset({"doom_loop", "gave_up", "degenerated", "stuck"})


def _unattended_continuation(
    agent: Any, *, restarted: str | None, stop_reason: str | None
) -> str | None:
    """The line that continues an unattended session at an idle prompt, or ``None``
    (ADR-0090).

    A worker session runs under a permission mode that never asks, so an idle prompt is
    a dead session: nobody types. Two ways it lands there with work still open — a build
    restart (ADR-0034 resumes the session at the prompt) and a turn that collapsed
    (``doom_loop`` …; the transcript is compacted first, as a resume would). Measured
    2026-08-29 on a self-hosted pod: a doom-loop end, the restart into the next build,
    then
    46 minutes at the prompt with 20 of 23 steps open. An attended session, a plan with
    nothing open, and a turn that ended any other way are left alone.

    ``stop_reason`` is how the last turn ended; after a restart it is the one the session
    document recorded before the exec. Only a collapse is continued, restart or not
    (ADR-0263): a restart is an upgrade, so the session does at the new build's prompt what
    it would have done at the old one's. A turn that ended any other way stays ended — a
    finished answer, an operator's stop that the turn-end hooks allowed, a spent budget, a
    question — and whatever would have woken it (a due wake-up, a say, an exit note)
    persists across the exec and reaches the fresh process through its own door. Measured
    2026-09-28: a worker session its operator had stopped restarted into a pending build
    at a later idle prompt, and was told to carry on with its plan.
    """
    unattended = getattr(getattr(agent, "loop", None), "unattended", None)
    if unattended is None or not unattended():
        return None
    network = agent.session.task_network
    if network.is_empty() or network.is_complete():
        return None
    if stop_reason not in _KICK_STOP_REASONS:
        return None
    if restarted is not None:
        why = f"this session was restarted into build {restarted} (a zakcode update)"
    else:
        why = f"the previous turn ended {stop_reason!r} and its context was compacted"
    done, total = network.progress()
    return (
        f"[harness] {why}. {total - done} of {total} plan steps are still open and nobody is "
        "at the prompt: continue with the plan's current step. Read the plan in your "
        "context, carry the step out, and mark it done with update_plan (send the whole "
        "plan); if something repeated before, take a different approach. Do not stop to "
        "wait for instructions."
    )


def _restart_kick(
    agent: Any, *, restarted: str | None, carried: str | None, boundary: str | None = None
) -> str | None:
    """The line that continues a session a build restart put back at the prompt, or None.

    A restart taken at a Stop-hook boundary (ADR-0099) or a skill re-entry (ADR-0101)
    carries the continuation the loop set aside across the exec; delivering it verbatim
    resumes the loop exactly where it was, whatever the plan's state — a loop whose plan
    happened to be complete at that boundary would otherwise sit at the prompt forever.
    ``boundary`` (``"skill"`` or ``"stop-hook"``) words the preface for what actually
    happened. Any other restart falls back to the open-plan kick (ADR-0090), which follows
    only a turn that collapsed (ADR-0263): after a turn that ended on purpose the session
    waits at the prompt, as it would have on the old build. Not a restart at all: nothing.
    """
    if restarted is None:
        return None
    if carried:
        if boundary == "skill":
            return (
                f"[harness] this session was restarted into build {restarted} (a zakcode "
                "update) at a skill boundary; the skill call it was about to make did not "
                f"run. Nothing was lost; make that call now:\n{carried}"
            )
        # ADR-0187: a continuation that names a skill re-entry is delivered as that skill
        # in the new process too — the loop would have composed it had the veto been
        # honoured in the old one; the restart must not hand the model the bare tool name.
        composed = _hook_named_skill_turn(
            agent,
            carried,
            f"this session was restarted into build {restarted} (a zakcode update) at a turn "
            f"boundary where a Stop hook had asked it to continue; the hook said: {carried}",
        )
        if composed is not None:
            return composed
        return (
            f"[harness] this session was restarted into build {restarted} (a zakcode update) "
            "at a turn boundary where a Stop hook had asked it to continue. Nothing was "
            f"lost; do exactly what it asked:\n{carried}"
        )
    # How the last turn ended, as the old process saved it just before the exec.
    last = str(getattr(getattr(agent, "session", None), "last_stop_reason", "") or "")
    return _unattended_continuation(agent, restarted=restarted, stop_reason=last)


def _restart_now(done: Any, mux: Any, agent: Any) -> bool:
    """Whether the turn that just ended hands the session to the new build BEFORE the REPL
    consults any input door or queues a continue-once kick (ADR-0101, amended 2026-09-26;
    ADR-0099, amended 2026-09-30).

    The loop ends a turn for a restart in two ways, both because a newer build is installed:
    at a skill re-entry, with stop reason ``restart``; or at a Stop hook's veto, where the
    turn keeps its own stop reason and the hook's continuation is set aside for the fresh
    process (``restart_boundary == "stop-hook"``). The idle wait that used to follow
    served whatever already waited at a door first — a due wake-up, a background command's
    exit note — because those are polled every 0.3 s while the install probe fires every
    5 s. The model then ran one more turn on the build it was leaving, reached the same
    boundary, and restarted again: measured 2026-09-26 on two worker sessions, three extra
    turns of
    361–488 s each, one of them opened by a wake-up whose premise was hours stale.

    The Stop-hook case lost one step earlier: a turn that ended ``stuck`` got its
    continue-once kick (ADR-0090) queued before the restart was even considered. Measured
    2026-09-27 on a worker session: the veto-restart log line, then "continuing once", then
    a new model call, and the build it had been told to leave kept running.

    A typed-ahead line is the one door still served first: it lives only in this process's
    queue and would die with the exec. A line typed during the turn is handed to the running
    agent, and the REPL moves it onto that queue when the turn ends, before this is asked.
    Every other door persists — the wake-up on the
    session, a say in its file, an exit note on the task record — and reaches the fresh
    process through its own doors.

    Any other turn end restarts first too while a newer build is installed (ADR-0406): an
    operator's interrupt, a collapse, a finished answer. Its idle wait served the same doors
    ahead of the same 5 s probe, so a session that never sat idle with nothing waiting never
    took the build. Measured 2026-11-25 on unattended sessions mid-way through one long task
    with a build installed under them: an operator's interrupt meant to move each onto it
    opened a new turn on the old build at once whenever a wake-up had come due or a
    background command had exited during the task (8 of 11 sampled sessions held an overdue
    wake-up), and one session took three interrupts to move. A say held back from a
    permission prompt lives only in this process too, so it is served first like a typed
    line.
    """
    if not mux.queue.empty():
        return False
    boundary = getattr(getattr(agent, "loop", None), "restart_boundary", None)
    if getattr(done, "stop_reason", None) == "restart" or boundary == "stop-hook":
        return True
    return not getattr(mux, "_held_says", None) and install_changed() is not None


def _after_turn(console: Console, agent: Any, mux: _InputMux, done: Any, kicks: int) -> int:
    """What the REPL does between a turn's end and its next input. Returns the updated count
    of continue-once kicks in a row (ADR-0090).

    A restart comes FIRST (:func:`_restart_now`): one the turn ended for, or any turn end while
    a newer build is installed (ADR-0406). It is taken before the kick is queued and before
    any door is consulted: either would run one more turn on the build being left behind. A
    successful exec never returns here. When the exec failed or nothing had changed, the REPL
    goes on as it does after that stop reason with no restart pending: the kick after a
    collapse, nothing after any other end; the idle probe tries the new build again at the next
    idle prompt. The caller has ended the mux's turn first, so a line typed during the turn is
    on the queue and holds the restart back.
    """
    if _restart_now(done, mux, agent):
        _restart_into_new_build(console, agent)
    return _continue_after_collapse(console, agent, mux, done, kicks)


def _continue_after_collapse(
    console: Console, agent: Any, mux: _InputMux, done: Any, kicks: int
) -> int:
    """After a turn: queue the continuation of an unattended session whose turn collapsed
    with plan steps open (ADR-0090) — once in a row; a second collapse ends at the prompt
    for the operator to see. A ``degenerated`` end left at the prompt that way, or with no
    open plan to continue, leaves the loop's stall net behind it (ADR-0414). Returns the
    updated count of continuations in a row."""
    stop_reason = getattr(done, "stop_reason", None)
    if stop_reason not in _KICK_STOP_REASONS:
        return 0
    if kicks >= 1:
        _arm_collapse_net(console, agent, stop_reason)
        return kicks
    kick = _unattended_continuation(agent, restarted=None, stop_reason=stop_reason)
    if kick is None:
        _arm_collapse_net(console, agent, stop_reason)
        return kicks
    _announce_resume(console, agent)  # the collapsed context is compacted, as on a resume
    notice_info(
        console,
        f"unattended session: the turn ended {stop_reason!r} with plan steps open "
        f"{GLYPHS['dash']} continuing once (ADR-0090)",
    )
    mux.queue.put(("harness", kick))
    return kicks + 1


def _arm_collapse_net(console: Console, agent: Any, stop_reason: str) -> None:
    """Arm the loop's stall net behind an unattended ``degenerated`` end the REPL leaves at
    its prompt (ADR-0414). No turn-end hook may veto that stop (ADR-0018), so nothing else
    would bring the session back; every other collapse reaches the hooks, which own the
    re-entry, and an attended session is its operator's."""
    if stop_reason != "degenerated":
        return
    loop = getattr(agent, "loop", None)
    unattended = getattr(loop, "unattended", None)
    arm = getattr(loop, "arm_collapse_net", None)
    if unattended is None or arm is None or not unattended():
        return
    if arm():
        notice_info(
            console,
            f"unattended session: the turn ended 'degenerated' and nothing will continue it "
            f"{GLYPHS['dash']} armed the loop's stall net (ADR-0414)",
        )


def _restart_args(argv: list[str], session_id: str) -> list[str]:
    """``argv`` (this process's arguments, program name excluded) with ``--session`` pinned
    to ``session_id`` — any ``-s``/``--session`` already present is replaced — so the fresh
    process resumes exactly this conversation with every other option intact.

    A bare ``zakcode`` (the root callback) takes no chat options, so the ``cli`` command is
    named explicitly whenever the original invocation did not name a command. (The command
    was ``chat`` until #204 renamed it; inserting the old name made every bare-``zakcode``
    self-restart exec a command Typer no longer has.)
    """
    out: list[str] = []
    skip = False
    for arg in argv:
        if skip:
            skip = False
            continue
        if arg in ("-s", "--session"):
            skip = True
            continue
        if arg.startswith("--session="):
            continue
        out.append(arg)
    if not out or out[0].startswith("-"):
        out.insert(0, "cli")
    return [*out, "--session", session_id]


def _exec_argv(argv: list[str]) -> list[str]:
    """``argv`` in the form ``os.execv`` must be given for the new process to receive it as is.

    POSIX hands the list to the new program untouched. Windows has no exec: the C runtime
    starts a new process from ONE command line, which it builds by joining the arguments with
    spaces and quoting none of them, and the new process splits that line back up. Measured
    on a Windows CI runner, unquoted: an argument with a space arrived as two, an empty one
    vanished, and a double quote opened a quoted run that swallowed the argument after it.
    The interpreter's own path is in that line too, as argv[0]: one with a space split, and
    the new interpreter tried to run the next word of its own path as a script. The old process
    has exited by then, so the restart's ``OSError`` fallback never sees it. On Windows each
    argument is therefore quoted the way that split undoes, by the same rules ``subprocess``
    uses to build its command lines.
    """
    if sys.platform != "win32":
        return argv
    return [subprocess.list2cmdline([arg]) for arg in argv]


def _restart_into_new_build(console: Console, agent: Any) -> None:
    """Replace this process with one running the newly installed build (ADR-0034).

    Called at an idle boundary only (nothing in flight). The session document is
    stamped with the build that will read it FIRST, so the resumed session is not
    compacted as a cross-build resume (ADR-0033) — this restart is an upgrade, not a
    collapse. The ``exec`` keeps the terminal, the cwd, and every original argument;
    only ``--session`` is pinned. If the exec itself fails the REPL keeps serving on
    the old build and says so.
    """
    changed = install_changed()
    if changed is None:
        return
    old, new = changed
    what = (
        f"build {new} reinstalled"
        if new and new == old
        else f"{old or 'previous build'} → {new or 'new build'}"
    )
    notice_info(
        console,
        f"update installed ({what}) {GLYPHS['dash']} restarting to apply; this session resumes",
    )
    with contextlib.suppress(Exception):  # a failed stamp costs one compaction, never the restart
        agent.session.build = new
        store = getattr(agent.loop, "store", None)
        if store is not None:
            store.save(agent.session)
    args = _restart_args(sys.argv[1:], agent.session.id)
    # The fresh process learns it is a restart, not a human's resume (ADR-0090): an
    # unattended session then continues its open plan instead of idling at the prompt.
    os.environ["ZAKCODE_RESTARTED_INTO"] = new or "new build"
    # A Stop hook's continuation the loop set aside for this restart (ADR-0099) rides
    # along, so the fresh process resumes exactly where the hook pointed — never a stale
    # one from an earlier restart.
    carried = getattr(getattr(agent, "loop", None), "restart_continuation", None)
    boundary = getattr(getattr(agent, "loop", None), "restart_boundary", None)
    if carried:
        os.environ["ZAKCODE_RESTART_CONTINUATION"] = carried
        os.environ["ZAKCODE_RESTART_BOUNDARY"] = boundary or "stop-hook"
    else:
        os.environ.pop("ZAKCODE_RESTART_CONTINUATION", None)
        os.environ.pop("ZAKCODE_RESTART_BOUNDARY", None)
    # Background tasks keep running across the exec. Hand their jobs on so the fresh process
    # can still kill their whole trees (Windows; nothing to do elsewhere). A failure here
    # only costs that, never the restart.
    with contextlib.suppress(Exception):
        prepare_restart()
    from zakcode.session.status_file import get_writer

    get_writer().set_restarting()  # the fresh process's first write replaces this (ADR-0266)
    sys.stdout.flush()
    sys.stderr.flush()
    pin_grant_in_environment()  # the new build gets the plugin-trust grant this one launched with
    drop_folder_key_exports()  # and reads this folder's addresses and keys itself (ADR-0476)
    try:
        os.execv(sys.executable, _exec_argv([sys.executable, "-m", "zakcode", *args]))
    except OSError as exc:
        load_settings()  # this process goes on, so it needs them again
        get_writer().set_idle(agent.session.id)  # still serving, so no longer "restarting"
        notice_error(console, "restart failed — still on the previous build", str(exc))


def _render_transcript(
    console: Console, session: object, *, limit: int = _REPLAY_MESSAGE_LIMIT
) -> None:
    """Replay the visible tail of a resumed session so the human sees where they were.

    The model gets the FULL history from the session document; this paints the human's
    copy — user lines in the prompt style, assistant text plain, tool activity as one dim
    count per message. Without it a resume prints ``resumed (N messages)`` over a blank
    screen: the model remembers a conversation the operator cannot see (2026-08-24
    operator report, first field use of ``/resume``). Long messages are elided at
    ``_REPLAY_CHAR_LIMIT`` — the replay is orientation, not an archive dump. A turn that did not
    simply finish is drawn as the footer it ended on, after the messages it followed, as the page
    draws a saved one (ADR-0361).
    """
    from zakcode.agent.loop import said_by_session_start, typed_command

    messages = list(getattr(session, "messages", []))
    ends = list(getattr(session, "turn_ends", []))
    rows: list[tuple[str, str, int, str]] = []

    def ends_up_to(count: int) -> None:
        while ends and ends[0].after <= count:
            end = ends.pop(0)
            at: float | None = None
            try:
                stamp = datetime.fromisoformat(end.at)
                at = (stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)).timestamp()
            except ValueError:
                pass  # a stamp this build cannot read: the row goes without its time
            rows.append(
                _turn_end_row(console, end.stop_reason, end.degraded, end.open_steps, end.error, at)
            )

    for index, msg in enumerate(messages):
        ends_up_to(index)
        if msg.role not in ("user", "assistant") or is_summary(msg):
            continue  # a compaction summary is not a line anyone said
        role = msg.role
        tool_count = len(msg.tool_uses) if role == "assistant" else 0
        text = msg.text.strip()
        if role == "user":
            # Drawn as the page draws them (ADR-0346): what a SessionStart hook said is a note
            # from the workspace, not a line typed in the chat (ADR-0344), and a skill turn is
            # the command as it was typed, not its frame (ADR-0335).
            said = said_by_session_start(text)
            if said is not None:
                role, text = "hook", said.strip()
            else:
                text = typed_command(text) or text
        if text or tool_count:
            rows.append((role, text, tool_count, ""))
    ends_up_to(len(messages))  # an end placed past the messages the session has is not drawn
    _render_replay(console, rows, limit=limit)


def _turn_end_row(
    console: Console,
    stop_reason: str,
    degraded: bool,
    open_steps: int,
    error: str,
    at: float | None,
) -> tuple[str, str, int, str]:
    """A replay row for how a saved turn ended (ADR-0361): the footer the turn drew, from what the
    session keeps of its done frame. Its tokens and its time taken are not kept, so the row has
    neither; ``at`` (epoch seconds) is when it ended."""
    g = resolve_glyphs(console)
    label, tone = stop_label(stop_reason, degraded, open_steps, error, dash=g["dash"])
    if at is not None:
        label += f" {g['dot']} {time.strftime('%H:%M', time.localtime(at))}"
    return ("end", label, 0, tone)


def _render_replay(
    console: Console,
    rows: list[tuple[str, str, int, str]],
    *,
    limit: int = _REPLAY_MESSAGE_LIMIT,
) -> None:
    """Draw the last ``limit`` messages of a resumed session's replay.

    A row is ``(role, text, tool calls, tone)``, its role ``user``, ``assistant``, ``hook`` (what
    a SessionStart hook said) or ``end``: how a turn that did not simply finish ended, drawn as the
    footer it ended on with its marker in ``tone`` (ADR-0361). An end is not a message: it is
    shown when the message before it is. A cockpit pane joining the web app's chat draws that
    chat's saved conversation the same way (ADR-0352).
    """
    g = resolve_glyphs(console)
    said = [index for index, row in enumerate(rows) if row[0] != "end"]
    if not said:
        return
    shown = rows[said[-limit] :] if len(said) > limit else rows
    count = min(limit, len(said))
    console.print()
    if count < len(said):
        _dim(console, f"{g['dash']} replaying the last {count} of {len(said)} messages")
    else:
        _dim(console, f"{g['dash']} replaying {count} message{'s' if count != 1 else ''}")
    for role, text, tool_count, tone in shown:
        console.print()
        if role == "end":
            body = Text(text, style="footer")
            console.print(block(console, body, marker=g["marker"], marker_style=tone))
            continue
        if role == "hook":
            lines = text.splitlines()
            more = len(lines) - 1
            rest = f"  (+{more} more line{'s' if more != 1 else ''})" if more else ""
            _dim(console, f"{g['dot']} SessionStart hook: {lines[0]}{rest}")
            continue
        if len(text) > _REPLAY_CHAR_LIMIT:
            elided_chars = len(text) - _REPLAY_CHAR_LIMIT
            text = text[:_REPLAY_CHAR_LIMIT].rstrip() + f" … (+{elided_chars} chars)"
        if role == "user":
            console.print(
                margin(Text.assemble((g["prompt"] + " ", "prompt.marker"), (text, "notice.dim")))
            )
        else:
            if text:
                console.print(margin(Text(text)))
            if tool_count:
                plural = "s" if tool_count != 1 else ""
                _dim(console, f"{g['dot']} ran {tool_count} tool call{plural}")
    console.print()
    _dim(console, f"{g['dash']} end of replay — the conversation continues from here")


def _abbrev(value: object, *, limit: int = 80) -> str:
    """One-line, length-capped rendering of an argument value for a prompt."""
    text = str(value).replace("\n", " ").replace("\r", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


# The y/a/n answer grammar lives in the CORE (zakcode.permissions) so every
# surface that reads answers off the say contract — this CLI, the server's
# inbox prompter — parses identically. Kept under the old private name here
# because it is referenced throughout this module and its tests.
_parse_permission_answer = parse_permission_answer


#: Humanized blast-radius labels (the raw enum name never prints). ``{dash}``
#: resolves per console so the label stays glyph-table-clean in ASCII mode.
_TIER_LABEL: dict[PermissionTier, str] = {
    PermissionTier.READ_ONLY: "read-only",
    PermissionTier.WORKSPACE_WRITE: "writes inside the workspace",
    PermissionTier.DANGER_FULL_ACCESS: "full access {dash} touches paths outside the workspace",
}


def _read_stdin_line() -> str:
    """Read one raw keyboard line — the pump's single read point (patchable in tests)."""
    # This frame holds stdin for the whole read (ADR-0353). The pump is a daemon thread, still
    # blocked here at interpreter shutdown, and when stdin and stdout are not both terminals
    # ``input()`` reads through stdin's buffered reader and holds its lock. On CPython 3.11
    # ``input()`` keeps no reference of its own to stdin (3.12 does), so shutdown freed stdin,
    # and closing it needs that lock: a clean /exit aborted with "Fatal Python error:
    # _enter_buffered_busy". Shutdown leaves a daemon thread's frames alone, so this reference
    # keeps stdin alive, and unclosed, for as long as the pump waits.
    held = sys.stdin  # noqa: F841
    return input()


#: What a cockpit pane says when a web app starts or stops serving its workspace (ADR-0346).
_SERVED_NOTICE = {
    "served": (
        "a web app is serving this workspace {dash} the say box now feeds the web app's chat, "
        "and nothing reaches this one until it stops"
    ),
    "unserved": (
        "the web app stopped serving this workspace {dash} the say box feeds this chat again"
    ),
}


def _served_chat_mirror(
    console: Console, settings: Settings, *, kept: ServedChatMirror | None = None
) -> ServedChatMirror | None:
    """The view of the web app's chat a cockpit pane shows while a web app serves its workspace
    (ADR-0352), saying so, or None, saying why: a web app too old to name its address. ``kept`` is
    the view the pane showed before; a web app back at the same address goes on in it."""
    from zakcode.cli.served_mirror import ServedChatMirror
    from zakcode.session.say_inbox import served_url

    dash = GLYPHS["dash"]
    url = served_url(settings.workspace_root)
    if url is None:
        notice_info(
            console,
            f"this pane cannot show the web app's chat {dash} the web app does not say where it "
            "listens (an older build); its chat is on its page",
        )
        return None
    notice_info(
        console,
        f"showing the web app's chat from {url} {dash} lines from the say box or the page appear "
        "here with the replies",
    )
    if kept is not None and kept.url == url and not kept.stopped:
        return kept
    return ServedChatMirror(console, url, token=settings.auth_token)


class _InputMux:
    """The ONE owner of interactive input for a chat session.

    Multiplexes the two doors — the keyboard (via a pump thread) and the
    workspace say inbox — and hands the next line to whoever is currently
    asking the operator a question: the REPL's message prompt, or a mid-turn
    permission prompt. Exactly one thread ever blocks on stdin.

    Inside a cockpit pane there is only ONE door: the say box below is the
    canonical input, so the mux is built with ``keyboard=False`` and never
    reads the pane's own stdin at all — text typed into the screen pane goes
    nowhere, by design (the say-inbox FILE is the input contract; that is what
    lets outside programs inject into a session, and it must never grow a
    parallel keystroke door).

    Why it exists (2026-08-25 field incident): the permission prompter used to
    run its own ``console.input`` in a second thread while the stdin pump was
    also blocked reading — two readers racing one file descriptor. The
    operator's y/a/n answers were swallowed into the message frame, two
    answers concatenated ("aa") reached the model as a prompt, and the
    permission prompt re-asked into a broken screen.
    """

    def __init__(
        self,
        inbox: Path,
        interrupt_fp: Path,
        *,
        keyboard: bool = True,
        idle_probe: Callable[[], bool] | None = None,
        inject: Callable[[str], None] | None = None,
        take: Callable[[], list[str]] | None = None,
        wakeup_probe: Callable[[], str | None] | None = None,
        report_served: bool = False,
    ) -> None:
        from zakcode.session.say_inbox import (
            busy_elsewhere,
            busy_path,
            read_say,
            served_path,
            take_interrupt,
        )

        self._read_say = read_say
        self._take_interrupt = take_interrupt
        self._busy_elsewhere = busy_elsewhere
        self.inbox = inbox
        self.interrupt_fp = interrupt_fp
        #: True while a turn runs in THIS process (the REPL sets it around each turn). A
        #: line typed then is a message for the running agent, handed to it in-process
        #: (``inject`` → ``Agent.inject_user_line``, ADR-0078) and folded in at the next
        #: iteration boundary (ADR-0051) instead of waiting in the queue for a turn end
        #: that a runner never reaches (ADR-0073: an operator's ``/stop`` sat unread in a
        #: live runner's queue). The keyboard never writes the say inbox FILE, which every
        #: session on the workspace shares: a mux with no agent attached (only tests build
        #: one; the chat REPL always attaches its agent) leaves the line on the queue.
        self.turn_active = False
        self._inject = inject
        #: The lines the agent was handed and never delivered (``take`` →
        #: ``Agent.take_typed_lines``), taken by :meth:`end_turn` for the prompt (ADR-0354).
        self._take = take
        #: Held while a typed line is routed and while a turn ends, so no line reaches the
        #: agent after :meth:`end_turn` has taken what it holds.
        self._turn_lock = threading.Lock()
        #: The workspace's busy marker (ADR-0060): while a turn runs in ANOTHER process,
        #: this idle REPL leaves the inbox to it — a say is for the agent doing the work.
        self._busy_marker = busy_path(inbox.parent)
        #: The workspace's served marker (ADR-0320): while ANOTHER process serves the
        #: workspace, its say slot and interrupt file are that server's — a say there was
        #: written for the chat its page has open, a stop for that chat's turn — so this
        #: REPL reads, clears and reports neither, idle or prompting.
        self._served_marker = served_path(inbox.parent)
        #: Whether the idle wait reports the served marker's changes (ADR-0346): a cockpit pane's
        #: only door is the say inbox, so while a web app serves the workspace nothing it is sent
        #: reaches the pane. ``next_input(idle=True)`` then answers ``("served", None)`` once when
        #: a server starts and ``("unserved", None)`` once when it stops, for the REPL to say so.
        #: A permission prompt's wait answers ``("served", None)`` too, for as long as a server
        #: serves: nothing can answer that prompt any more (ADR-0352).
        self._report_served = report_served
        self._served_reported = False
        #: Set when a pane's permission prompt met a served workspace (ADR-0352). The prompt is
        #: denied, and the turn waiting on it stops: ``_run_streamed_turn`` watches this.
        self.served_stop = threading.Event()
        #: Polled while the REPL is truly idle (ADR-0034): a True verdict ends the wait
        #: with ``("restart", None)`` so the REPL can hand the session to a fresh process.
        #: Never consulted mid-turn (a permission prompt is not an idle boundary).
        self._idle_probe = idle_probe
        #: Asked while the REPL is idle (ADR-0094): a due wake-up's line ends the wait as
        #: ``("harness", line)`` — the session's own scheduled prompt, delivered exactly where
        #: a typed line would be. Never consulted mid-turn: a wake-up fires at a prompt only.
        #: Asked even while another process's turn holds the busy marker — that marker
        #: guards the SHARED say slot, and this session's wake-up is nobody else's to take.
        self._wakeup_probe = wakeup_probe
        self._idle_probe_every = 5.0
        # First probe one interval in, not on the first idle poll: a restart at the very
        # first prompt would race whatever is still settling around a fresh process (and
        # a suite that drives the real REPL must never be able to exec itself away).
        self._idle_probe_at = time.monotonic()
        self.queue: queue.Queue[tuple[str, str | None]] = queue.Queue()
        #: Says consumed during a permission prompt that were NOT answers to it —
        #: held here and delivered as ordinary input once the REPL is idle again,
        #: never swallowed by the prompt's re-ask loop.
        self._held_says: list[str] = []
        #: Sticky EOF: once the pump reports end-of-stdin, every later consumer
        #: sees it too (a prompter consuming the one eof item must not leave the
        #: REPL waiting forever on a queue that can no longer fill).
        self._eof = False
        if keyboard:
            threading.Thread(target=self._pump, daemon=True, name="stdin-pump").start()

    def _pump(self) -> None:
        while True:
            try:
                line = _read_stdin_line()
            except EOFError:
                self.queue.put(("eof", None))
                return
            except KeyboardInterrupt:
                self.queue.put(("interrupt", None))
                continue
            except BaseException:  # noqa: BLE001 — a dying pump must not kill chat
                self.queue.put(("eof", None))
                return
            self._route_typed(line)

    def _route_typed(self, line: str) -> None:
        """Hand a typed line to whoever can act on it now (ADR-0073, ADR-0078).

        A turn running in this process: the running agent itself (``inject``, ADR-0078),
        which folds the line into the conversation at its next iteration boundary — a typed
        ``/stop`` on a runner whose turn never ends therefore RUNS instead of waiting for the
        prompt that never comes. Everything else goes to the queue, read at the prompt: a
        line typed while the REPL is idle, an empty line, a REPL command (``/help``,
        ``/exit`` …), and any line on a mux with no agent attached. The keyboard never
        writes the workspace say inbox: that slot is a FILE every session on the workspace
        polls, which is how a line typed at one cockpit reached a sibling session. (The thin
        ``--server`` REPL builds no mux: it reads nothing while its turn runs, and reads the
        next line at its prompt.)
        """
        with self._turn_lock:
            if (
                self._inject is not None
                and self.turn_active
                and line.strip()
                and not _is_repl_command(line)
            ):
                self._inject(line)
                return
            self.queue.put(("line", line))

    def end_turn(self) -> None:
        """End this process's turn: a line typed from now on waits for the prompt, and a line
        the agent was handed but never delivered goes to the prompt's queue (ADR-0354).

        A line typed during the turn's last model call reaches no later iteration boundary,
        so the agent still holds it when the turn ends. Left there, it would reach the model
        one turn late, framed as a mid-turn message behind the next prompt. At the prompt it
        runs as the next turn, echoed like any line typed ahead. The routing lock is held
        throughout, so no line reaches the agent after its lines are taken.
        """
        with self._turn_lock:
            self.turn_active = False
            if self._take is not None:
                for line in self._take():
                    self.queue.put(("line", line))

    def next_input(
        self, *, idle: bool, stop: threading.Event | None = None
    ) -> tuple[str, str | None]:
        """Block until input arrives from either door.

        Kinds: ``line`` (keyboard), ``say`` (inbox), ``eof``, ``interrupt``
        (Ctrl-C forwarded by the pump), ``stop`` (the interrupt FILE, mid-turn
        only), ``cancelled`` (the ``stop`` event was set — the asker abandoned
        this wait). ``idle=True`` is the REPL between turns: a stop signal has
        nothing to stop and is cleared, and says held aside during a permission
        prompt are delivered first. ``idle=False`` is a mid-turn consumer (the
        permission prompt): the signal is LEFT IN PLACE — reported as ``stop``
        here, while the turn's interrupt watcher consumes it and cancels the
        turn. ``stop`` lets a cancelled asker end this wait promptly — without
        it, an abandoned worker thread would poll forever, stealing the next
        input and blocking interpreter exit. With ``report_served``, an idle wait
        also answers ``served`` / ``unserved`` when a web app starts or stops
        serving the workspace (ADR-0346).
        """
        while True:
            if stop is not None and stop.is_set():
                return ("cancelled", None)
            # While another process serves the workspace its say slot and its interrupt file
            # are that server's (ADR-0320): this REPL neither reads nor clears them.
            served = self._busy_elsewhere(self._served_marker)
            if idle and self._report_served and served != self._served_reported:
                self._served_reported = served
                return ("served" if served else "unserved", None)
            if not idle and served and self._report_served:
                # A pane's prompt has one door, the say box, and on a served workspace the box
                # feeds the web app's chat (ADR-0320): this prompt can no longer be answered, and
                # its turn's hold on the busy marker would keep the web app waiting (ADR-0352).
                return ("served", None)
            if idle:
                if not served:
                    self._take_interrupt(self.interrupt_fp)
                if self._held_says:
                    return ("say", self._held_says.pop(0))
            elif not served and self.interrupt_fp.exists():
                return ("stop", None)
            # An idle REPL stands back while another process's turn owns the inbox
            # (ADR-0060); a mid-turn consumer (the permission prompt) is that turn's own.
            standing_back = served or (idle and self._busy_elsewhere(self._busy_marker))
            say_text = None if standing_back else self._read_say(self.inbox)
            if say_text is not None:
                return ("say", say_text)
            try:
                got = self.queue.get(timeout=0.3)
            except queue.Empty:
                if self._eof:
                    return ("eof", None)
                if idle and self._idle_probe is not None:
                    now = time.monotonic()
                    if now - self._idle_probe_at >= self._idle_probe_every:
                        self._idle_probe_at = now
                        if self._idle_probe():
                            return ("restart", None)
                # A due wake-up is the session's own prompt (ADR-0094): it fires only at an
                # idle prompt that nothing typed or said has claimed first. It does NOT
                # stand back behind the busy marker: the marker guards the say inbox — ONE
                # slot the whole workspace shares — while a wake-up is held per session and
                # no other process can take it. Eight worker sessions on one checkout keep
                # the marker fresh around the clock, and a parked session that waited behind
                # it never woke
                # (ADR-0094 amendment).
                if idle and self._wakeup_probe is not None:
                    woke = self._wakeup_probe()
                    if woke is not None:
                        return ("harness", woke)
                continue
            if got[0] == "eof":
                self._eof = True
            return got

    def try_input(self) -> tuple[str, str | None] | None:
        """Non-blocking peek-and-take: input that arrived while the REPL was busy.

        Lets the loop skip drawing an input frame around input that is already
        here (a queued say, or a line typed during the turn) — a frame opened and
        instantly closed renders as a glitched empty box. Idle semantics: a stale
        stop signal is cleared, same as ``next_input(idle=True)``.
        """
        served = self._busy_elsewhere(self._served_marker)  # the server's files (ADR-0320)
        if not served:
            self._take_interrupt(self.interrupt_fp)
        if self._held_says:
            return ("say", self._held_says.pop(0))
        # Idle semantics (ADR-0060), and a served workspace's slot is its server's (ADR-0320).
        standing_back = served or self._busy_elsewhere(self._busy_marker)
        say_text = None if standing_back else self._read_say(self.inbox)
        if say_text is not None:
            return ("say", say_text)
        try:
            got = self.queue.get_nowait()
        except queue.Empty:
            if self._eof:
                return ("eof", None)
            if self._wakeup_probe is not None:  # never behind the marker (ADR-0094 amendment)
                woke = self._wakeup_probe()  # a due wake-up is already here too (ADR-0094)
                if woke is not None:
                    return ("harness", woke)
            return None
        if got[0] == "eof":
            self._eof = True
        return got

    def answer_line(
        self,
        console: Console,
        *,
        stop: threading.Event | None = None,
        accept: Callable[[str], object | None] | None = None,
    ) -> str:
        """One answer line for a mid-turn question (the permission prompt).

        A say answers exactly like a typed line (echoed with provenance) — this
        is what lets the cockpit say box approve tool calls. A say that does NOT
        parse as an answer (``accept`` returns None — e.g. the operator sends a
        real message while a prompt is open) is HELD and delivered as ordinary
        input after the turn, never burned on the prompt's re-ask loop; typed
        lines always pass through (a typo should re-ask). EOF denies; Ctrl-C or
        a stop signal denies AND (for the stop file) the turn watcher cancels
        the turn moments later. So does a web app serving a pane's workspace,
        through ``served_stop`` (ADR-0352). A set ``stop`` event ends the wait
        quietly — the asker was cancelled and nobody will read the result.
        """
        while True:
            kind, value = self.next_input(idle=False, stop=stop)
            if kind == "cancelled":
                return ""
            if kind == "line":
                return value or ""
            if kind == "say":
                text = value or ""
                if accept is not None and text.strip() and accept(text) is None:
                    self._held_says.append(text)
                    preview = text.splitlines()[0][:60]
                    console.print()
                    console.print(
                        f"  (say) held {GLYPHS['dash']} not an answer to this prompt; "
                        f"runs after this turn: {escape(preview)!s}",
                        style="notice.dim",
                    )
                    continue
                console.print(f"(say) {escape(fold_lines(text))}", style="notice.dim")
                return text
            if kind == "eof":
                raise EOFError
            if kind == "served":
                self.served_stop.set()  # the turn's watcher stops the turn (ADR-0352)
            raise KeyboardInterrupt  # 'interrupt', 'stop' or 'served'


class ConsolePermissionPrompter:
    """Asks the operator to confirm an escalated tool call at the terminal.

    Implements the :class:`~zakcode.permissions.PermissionPrompter` protocol. It
    shows the tool call headline (the renderer's own ``display_call``), the
    humanized blast radius, the *exact* arguments (so the operator approves the
    real action, not a summary — see ``docs/GUARDRAILS.md`` §3), and the reason it
    was escalated, then offers the numbered options 1/2/3 with their y/a/n keys.
    A non-interactive or unrecognized answer defaults to **deny** (fail toward
    safe). The prompter owns its own spacing: one blank before the panel, one
    after the decision line — it never touches renderer state.
    """

    def __init__(
        self,
        console: Console,
        line_source: Callable[[threading.Event], str] | None = None,
    ) -> None:
        self.console = console
        # When set, answers come from the session's input mux instead of a
        # direct console.input — mandatory whenever a stdin pump is running
        # (two blocking readers on one fd race; see _InputMux), and it is what
        # lets a cockpit say box answer y/a/n at all. The Event passed in is the
        # cancellation token: set when this prompt stops waiting for any reason,
        # so the worker thread ends instead of polling forever.
        self._line_source = line_source

    async def confirm(self, request: PermissionRequest) -> PermissionOutcome:
        # The REPL's wait line repaints the bottom row; pause it while the panel
        # and the blocking input prompt own the screen, resume once decided.
        wait = _ACTIVE_WAIT
        if wait is not None:
            wait.pause()
        try:
            return await self._confirm(request)
        finally:
            if wait is not None:
                wait.resume()

    async def _confirm(self, request: PermissionRequest) -> PermissionOutcome:
        g = resolve_glyphs(self.console)
        dash = g["dash"]
        tier_label = _TIER_LABEL.get(
            request.tier, request.tier.name.lower().replace("_", " ")
        ).format(dash=dash)

        args = Table(show_header=False, box=None, padding=(0, 2), pad_edge=False)
        args.add_column(style="arg.key", min_width=8, no_wrap=True)
        args.add_column(style="arg.value", overflow="fold")
        for key, val in request.arguments.items():
            # Both cells as Text: a model-supplied argument NAME containing rich
            # markup (e.g. "[/]") must print literally, never parse — a MarkupError
            # here would unwind the whole REPL mid-consent.
            args.add_row(Text(key), Text(_abbrev(val)))

        options = Table(show_header=False, box=None, padding=(0, 2), pad_edge=False, expand=True)
        options.add_column(style="perm.key", no_wrap=True)
        options.add_column(style="perm.option", overflow="fold", ratio=1)
        options.add_column(style="perm.key", justify="right", no_wrap=True)
        options.add_row("1", "allow once", "y")
        options.add_row("2", "allow for this session", "a")
        options.add_row("3", f"deny {dash} tell Zak what to do instead", "n")

        body: list[RenderableType] = [
            display_call(request.tool_name, request.arguments, glyphs=g),
            Text(tier_label, style="perm.reason"),
        ]
        if request.reason:
            body.append(Text(request.reason, style="notice.dim"))
        body.append(Text(""))
        body.append(args)
        body.append(Text(""))
        body.append(options)
        self.console.print()
        self.console.print(
            panel(
                self.console,
                "[perm.title]permission[/perm.title]",
                Group(*body),
                border_style="perm.border",
            )
        )

        prompt = f"  permit (1-3 or y/a/n) [prompt.marker]{g['prompt']}[/prompt.marker] "
        for _ in range(3):
            try:
                # Offload the blocking read so concurrent sub-agents (TaskTool runs children
                # via asyncio.gather, sharing this one prompter) don't freeze the event loop.
                # (audit2 #11)
                if self._line_source is not None:
                    self.console.print(prompt, end="")
                    # The stop event ends the worker if this wait is abandoned
                    # (turn cancelled mid-prompt) — an orphaned poller would
                    # steal the next input and block interpreter exit.
                    stop = threading.Event()
                    try:
                        answer = await asyncio.to_thread(self._line_source, stop)
                    finally:
                        stop.set()
                else:
                    answer = await asyncio.to_thread(self.console.input, prompt)
            except (EOFError, KeyboardInterrupt):
                self.console.print(margin(Text("denied", style="notice.dim")))
                self.console.print()
                return PermissionOutcome.DENY_ONCE
            decision = _parse_permission_answer(answer)
            if decision is not None:
                self.console.print()
                return decision
            self.console.print(
                margin(
                    Text(
                        "please answer 1-3, or y (allow once) / a (allow for session) / n (deny)",
                        style="notice.dim",
                    )
                )
            )
        self.console.print(margin(Text("no clear answer - denied", style="notice.dim")))
        self.console.print()
        return PermissionOutcome.DENY_ONCE


def _render_permissions(console: Console, agent: Agent) -> None:
    """Render the active permission mode and any session grants (the /permissions cmd)."""
    policy = agent.permission_policy
    allow = policy.session_allow()
    deny = policy.session_deny()
    console.print(
        margin(
            Text.assemble(("permission mode  ", "banner.label"), (policy.mode.value, "arg.value"))
        )
    )
    console.print(margin(Text(f"session allow    {len(allow)} grant(s)", style="notice.dim")))
    for name in allow:
        console.print(
            Padding(Text.assemble((GLYPHS["add"] + " ", "ok"), (name, "arg.value")), (0, 0, 0, 4))
        )
    console.print(margin(Text(f"session deny     {len(deny)} block(s)", style="notice.dim")))
    for name in deny:
        console.print(
            Padding(Text.assemble((GLYPHS["del"] + " ", "err"), (name, "arg.value")), (0, 0, 0, 4))
        )


def _render_hooks(console: Console, agent: Agent) -> None:
    """List configured lifecycle hooks (the /hooks cmd)."""
    manager = agent.hook_manager
    shell = manager.shell_hooks
    in_proc = sum(len(v) for v in manager.in_process.values())
    if not shell and not in_proc:
        _dim(console, "no hooks configured.")
        return
    for spec in shell:
        line = Text(spec.event.value, style="notice.dim")
        line.append(f" [{spec.matcher}] -> {' '.join(spec.command)}")
        console.print(margin(line))
    if in_proc:
        _dim(console, f"{in_proc} in-process hook(s) registered.")


def _render_agents(console: Console, agent: Agent) -> None:
    """List the sub-agent types available for delegation (the /agents cmd)."""
    spawner = agent.loop.spawner
    if spawner is None:
        _dim(console, "delegation is not enabled for this session.")
        return
    default = spawner.default_type()
    for name in spawner.available_types():
        line = Text.assemble(("  ", ""), (name, "bold"))
        if name == default:
            line.append(" (default)", style="notice.dim")
        console.print(line)


def _run_plan(console: Console, agent: Agent, task: str) -> None:
    """Run the read-only planner sub-agent and print its plan (the /plan cmd).

    Plan Mode never edits: the planner's tool schema omits write tools. The plan is
    printed for the operator to review; it is NOT auto-executed.
    """
    spawner = agent.loop.spawner
    if spawner is None:
        _dim(console, "delegation is not enabled for this session.")
        return
    if not task:
        _dim(console, "usage: /plan <what you want planned>")
        return
    _dim(console, "planning (read-only)...")
    try:
        result = _run_async(spawner.spawn(type_name="plan", prompt=task))
    except ProviderError as exc:
        notice_error(console, "provider error", str(exc))
        return
    if result.summary:
        console.print(margin(Text(result.summary)))
    else:
        _dim(console, "(the planner produced no plan)")


def _render_mcp(console: Console, agent: Agent, arg: str) -> None:
    """Show or connect MCP servers (the /mcp command).

    ``/mcp`` (or ``/mcp list``) lists configured servers and any config errors.
    ``/mcp connect`` spawns the servers and registers their tools into the live
    session — gated, so nothing connects until the operator asks. MCP is opt-in;
    with none configured this is a no-op notice.
    """
    manager = agent.extension_manager
    if manager is None:
        _dim(console, "MCP is not enabled for this session.")
        return
    g = resolve_glyphs(console)
    action = (arg.strip().split(maxsplit=1) or ["list"])[0] if arg.strip() else "list"
    if action == "connect":
        _dim(console, "connecting MCP servers...")
        report = _run_async(agent.connect_mcp())
        if report is None:
            _dim(console, "MCP is not enabled.")
            return
        if report.registered:
            console.print(margin(Text(f"registered {len(report.registered)} tool(s):", style="ok")))
            for name in report.registered:
                console.print(
                    Padding(
                        Text.assemble((g["add"] + " ", "ok"), (name, "arg.value")), (0, 0, 0, 4)
                    )
                )
        if report.deferred:
            _dim(
                console,
                f"{len(report.deferred)} more tool(s) registered but hidden "
                "(use tool_search to surface them).",
            )
        for server, err in report.failed.items():
            console.print(
                Padding(
                    Text.assemble((g["fail"] + " ", "err"), (f"{server}: {err}", "arg.value")),
                    (0, 0, 0, 4),
                )
            )
        if not report.registered and not report.deferred and not report.failed:
            _dim(console, "no MCP tools discovered.")
        return
    names = manager.server_names
    if not names and not agent.mcp_config_errors:
        _dim(console, "no MCP servers configured.")
        return
    for name in names:
        console.print(Text.assemble(("  ", ""), (name, "bold")))
    for server, err in agent.mcp_config_errors.items():
        console.print(Text.assemble(("  ", ""), (server, "err"), (f": {err}", "notice.dim")))
    _dim(console, "use /mcp connect to spawn servers and register their tools.")


def _render_plugins(console: Console, agent: Agent) -> None:
    """List discovered plugins: what loaded, was skipped, or failed (the /plugins cmd)."""
    report = agent.plugin_report
    errors = agent.plugin_discovery_errors
    if report is None:
        _dim(console, "plugins are not enabled for this session.")
        return
    if not report.loaded and not report.skipped and not report.failed and not errors:
        _dim(console, "no plugins discovered.")
        return
    # Built with Text + console-resolved glyphs (never f-string markup) so a cp1252
    # console can't crash on a glyph and a plugin-supplied name/reason can't inject or
    # drop rich markup.
    g = resolve_glyphs(console)

    def _status_line(glyph: str, glyph_style: str, name: str, detail: str) -> Text:
        line = Text.assemble(("  ", ""), (glyph + " ", glyph_style), (name, "arg.value"))
        if detail:
            line.append(f" ({detail})", style="notice.dim")
        return line

    for name in report.loaded:
        contrib = report.contributions.get(name, {})
        parts = [
            f"{len(contrib.get(kind, []))} {kind}"
            for kind in ("tools", "commands", "hooks")
            if contrib.get(kind)
        ]
        console.print(_status_line(g["ok"], "ok", name, ", ".join(parts)))
    for name, reason in report.skipped.items():
        console.print(_status_line(g["dash"], "warn", name, reason))
    for name, err in report.failed.items():
        console.print(_status_line(g["fail"], "err", name, err))
    for name, err in errors.items():
        console.print(_status_line(g["fail"], "err", name, f"discovery: {err}"))


def _render_skills(console: Console, agent: Agent) -> None:
    """List discovered skills + any discovery errors (the /skills cmd)."""
    registry = getattr(agent, "skill_registry", None)
    g = resolve_glyphs(console)
    if registry is None or len(registry) == 0:
        _dim(console, "no skills discovered.")
    else:
        for name, desc in registry.catalog():
            line = Text.assemble(("  ", ""), (name, "bold"))
            if desc:
                line.append(f" {g['dash']} {desc}", style="notice.dim")
            console.print(line)
        _dim(console, f"run a skill with /<name> [args] {g['dash']} it executes as this turn.")
        invoked = getattr(agent, "skill_invocations_this_session", 0)
        if invoked:
            _dim(console, f"the model has invoked skills {invoked}x this session (Skill).")
    for name, err in getattr(agent, "skill_errors", {}).items():
        line = Text.assemble(("  ", ""), (name, "err"))
        line.append(f" ({err})", style="notice.dim")
        console.print(line)


class _SkillCommandOutcome(NamedTuple):
    """What the REPL should do with a ``/<token>`` that may be a skill."""

    handled: bool  # True → the token matched a discovered skill; stop command fallthrough
    turn_text: str | None  # set → run this text as the current turn's user message
    suggestions: tuple[str, ...] = ()  # not handled → skill names the token is close to


#: The REPL's own commands — the did-you-mean pool for a mistyped slash (ADR-0040). Never
#: auto-corrected: a typo must not run ``/clear`` or ``/exit`` on the operator's behalf.
_REPL_COMMANDS = (
    "/help",
    "/model",
    "/permissions",
    "/hooks",
    "/clear",
    "/resume",
    "/cost",
    "/agents",
    "/plan",
    "/todo",
    "/mcp",
    "/plugins",
    "/skills",
    "/compact",
    "/exit",
    "/quit",
)


def _is_repl_command(line: str) -> bool:
    """True for a line the REPL itself answers (``/help``, ``/exit`` …): never a message for
    the agent, so it waits for the prompt even while a turn runs (ADR-0073)."""
    head = line.strip().split(None, 1)
    return bool(head) and head[0].lower() in _REPL_COMMANDS


def _unknown_command(
    console: Console,
    command: str,
    skill_suggestions: tuple[str, ...],
    *,
    agent: object | None = None,
) -> None:
    """Name what a mistyped slash is closest to, from the REPL's commands and the catalog.

    ``/enocde-session is not yet supported`` told the operator nothing while the prose
    "encode the session" routed to the skill through the classifier (2026-08-27) — the
    strict path must not be dumber than the fuzzy one.

    And when the catalog is EMPTY, say so, with the workspace: an operator typing a
    project skill (``/start``) in a chat rooted outside the project gets zero matches
    and zero suggestions, and "unknown command" reads as "the update broke slash
    commands" (measured on a live deployment, 2026-08-27 — the chat was simply not
    launched from the project root, so ``.claude/skills`` was never discovered).
    """
    import difflib

    options = list(difflib.get_close_matches(command.lower(), _REPL_COMMANDS, n=2, cutoff=0.72))
    options.extend(f"/{name}" for name in skill_suggestions if f"/{name}" not in options)
    if options:
        _dim(console, f"unknown command {command} — did you mean {' or '.join(options[:3])}?")
        return
    workspace = getattr(getattr(agent, "settings", None), "workspace_root", None)
    if workspace is not None:
        # Mirrors the project tiers of skills.default_skill_dirs (bundled/user tiers exist
        # regardless of the workspace, so "registry empty" is never the tell — the tell is
        # that THIS workspace contributes no skills at all).
        project_dirs = (
            Path(workspace) / ".zakcode" / "skills",
            Path(workspace) / ".claude" / "skills",
        )
        if not any(d.is_dir() and any(d.glob("*/SKILL.md")) for d in project_dirs):
            _dim(
                console,
                f"unknown command {command} — and this workspace ({workspace}) has no "
                f"project skills (.claude/skills or .zakcode/skills). If {command} is a "
                "project skill, relaunch from the project root or pass -w <project-root>.",
            )
            return
    _dim(console, f"unknown command {command}. /help lists commands; /skills lists skills.")


def _skill_command_turn(
    console: Console, agent: Agent, name: str, args: str = "", *, fuzzy: bool = True
) -> _SkillCommandOutcome:
    """If ``name`` is a skill, compose its body as THIS turn's input (Claude Code semantics).

    Delegates to the CORE :meth:`Agent.compose_skill_turn` (which loads, defangs, and fires
    the observe-only skill-selection signal); this function only renders the outcome. On
    success the REPL streams ``turn_text`` through the same path as any typed message — the
    slash command IS the turn, so ``/start <agent>`` runs now instead of waiting for a second
    "describe your task" message.
    """
    # The live agent may be any AgentLike (a thin/remote client) with no skills surface; a
    # missing compose_skill_turn just means "not a skill here" — fall through to other paths.
    compose = getattr(agent, "compose_skill_turn", None)
    if compose is None:
        return _SkillCommandOutcome(False, None)
    import inspect

    # An AgentLike whose compose_skill_turn predates typo tolerance (no ``fuzzy`` kwarg) is
    # exact-only: both REPL probes resolve the same way and a miss stays a miss.
    accepts_fuzzy = "fuzzy" in inspect.signature(compose).parameters
    result = _run_async(compose(name, args, fuzzy=fuzzy) if accepts_fuzzy else compose(name, args))
    if not result.invoked:
        # Not a skill — try other command paths; carry the near names for the did-you-mean.
        return _SkillCommandOutcome(False, None, tuple(getattr(result, "suggestions", ()) or ()))
    if result.error:
        # The file may have changed/vanished since discovery; report, don't crash the REPL.
        notice_error(console, "could not load skill", f"{result.name}: {result.error}")
        return _SkillCommandOutcome(True, None)
    if result.denied_reason:
        # A policy refusal (e.g. user-invocable: false), not a failure — a friendly notice.
        notice_info(console, result.denied_reason)
        return _SkillCommandOutcome(True, None)
    corrected_from = getattr(result, "corrected_from", None)
    console.print(
        margin(
            Text.assemble(
                ("running skill ", "notice.dim"),
                (result.name, "bold"),
                ((f" (you typed /{corrected_from})" if corrected_from else ""), "notice.dim"),
                ((f" {GLYPHS['dot']} {args}" if args else ""), "notice.dim"),
            )
        )
    )
    return _SkillCommandOutcome(True, result.turn_text)


def _trim_kv_value(value: str, limit: int, g: dict[str, str]) -> str:
    """Left-truncate an over-long banner value so its tail (the filename) survives."""
    if len(value) <= limit:
        return value
    ellipsis = g["ellipsis"]
    return ellipsis + value[-(max(1, limit - len(ellipsis))) :]


def _welcome_panel(console: Console, rows: list[tuple[str, str]], hint: Text) -> Padding:
    """The welcome box: spark + bold title, dim kv rows, dim hint line."""
    g = resolve_glyphs(console)
    # Mirror panel()'s width clamp, then truncate against the box INTERIOR
    # (borders + padding cost 6 columns) so long values never fold mid-row —
    # a left-truncated Windows path keeps its tail on one line.
    width = max(24, min(console.width - 4, 60))
    limit = max(1, (width - 6) - 20)
    # Trim first, then escape: cells parse markup, and a real path may contain
    # literal brackets that must survive (markup immunity, not just truncation).
    trimmed = [(key, escape(_trim_kv_value(value, limit, g))) for key, value in rows]
    body = Group(
        Text.assemble((g["spark"] + " ", "brand"), ("Zak Code", "banner.title")),
        Text(""),
        Padding(kv_table(trimmed), (0, 0, 0, 2)),
        Text(""),
        Padding(hint, (0, 0, 0, 2)),
    )
    return panel(console, "", body, border_style="banner.border")


def _window_notice_lines(agent: Agent) -> list[str]:
    """The startup half of the loud block (ADR-0066), as printable lines.

    Server/config window disagreements first (the Agent collected them at startup), then
    the skill-fit report against the smallest effective window: ``too_large`` skills
    cannot load on this model at all; ``large`` ones load only with the transcript
    compacted. Nothing is printed when everything fits — silence means fit.
    """
    from zakcode.skills.fit import flagged

    lines = list(getattr(agent, "window_warnings", None) or [])
    try:
        report = agent.skill_fit_report()
    except Exception:  # noqa: BLE001 — advisory; never keep the banner from printing
        return lines
    fits = flagged(report)
    if fits:
        lines.append(
            f"skill fit against the {fits[0].window:,}-token window "
            f"({len(fits)} of {len(report)} skills flagged):"
        )
        lines.extend("  " + fit.describe() for fit in fits)
    return lines


def _print_banner(console: Console, agent: Agent) -> None:
    """Print the one-shot welcome box (model, build, workspace, perms, session) + tip."""
    settings = agent.settings
    g = resolve_glyphs(console)
    # "claude-sonnet-4-5 · anthropic", not "anthropic/claude-… · anthropic": the
    # provider half of the row already names the prefix. Under zakpick the model varies per
    # task category, so the row names the mode (the per-task table is on /model + the info panel).
    if getattr(agent, "_zakpick", False):
        model_cell = f"zakpick {g['dot']} picks a model per task"
    else:
        model_id = settings.default_model.removeprefix(settings.provider + "/")
        provider = provider_label(settings.provider, settings.provider_labels)
        model_cell = f"{model_id} {g['dot']} {provider}"
    rows = [
        ("model", model_cell),
        # The code this session runs, in the log from its first line: a restart announces
        # its build (ADR-0034), but a launch said nothing, so a monitor reading the log
        # kept reporting the previous session's build for a session on a newer install.
        ("build", version_line(__version__)),
        ("workspace", str(settings.workspace_root)),
        ("permissions", settings.permission_mode),
        ("session", agent.session.id),
    ]
    hint = Text.assemble(
        ("/help for commands", "banner.hint"),
        (f" {g['dot']} ", "banner.hint"),
        ("/exit to quit", "banner.hint"),
    )
    console.print(_welcome_panel(console, rows, hint))
    # Surface a self.md that was present but failed to load (unreadable / empty after
    # frontmatter) — otherwise the operator silently gets the default identity with no signal.
    identity_error = getattr(agent, "identity_error", None)
    if identity_error:
        console.print(
            Padding(
                Text(f"self.md present but not loaded: {identity_error}", style="warn"),
                (0, 0, 0, 2),
            )
        )
    # Loud at start (ADR-0066): a server that disagrees with the configured window, and
    # every skill that cannot load on this model or would crowd out the work. Red, not a
    # footnote — a skill flagged here would end a turn as skill_too_large later.
    for line in _window_notice_lines(agent):
        console.print(Padding(Text(line, style="err"), (0, 0, 0, 2)))
    # The daily tip: date-ordinal rotation (deterministic within a day) and only on a
    # real terminal — hermetic StringIO tests never see it.
    if console.is_terminal:
        tip = _TIPS[date.today().toordinal() % len(_TIPS)]
        console.print(
            margin(Text.assemble((g["spark_soft"] + " ", "brand.soft"), (f"tip: {tip}", "tip")))
        )


def _print_starters(console: Console, workspace_root: Path) -> None:
    """On a chat with nothing in it, print the first lines the workspace offers (ADR-0473).

    The web page's offer, in the terminal: the same title, lines and words, with a line to type
    where the page has a button. Nothing is printed where the workspace offers nothing.
    """
    offer = conversation_starters(workspace_root)
    if offer is None:
        return
    lines = [Text(offer.title, style="warn")] if offer.title else []
    lines += [
        Text.assemble(("  " + starter.prompt, "bold"), ("   " + starter.label, "notice.dim"))
        for starter in offer.starters
    ]
    lines += [Text(paragraph, style="notice.dim") for paragraph in offer.text]
    console.print(Padding(Group(*lines), (0, 0, 0, 2)))


#: A factory that produces one turn's event stream. The CLI is agnostic to where
#: the stream comes from — a local in-process ``Agent`` or a remote ``ServerClient``
#: — so the same cancellable runner and renderer drive both.
StreamFactory = Callable[[], "AsyncIterator[AgentEvent]"]


# ── the wait line (REPL-owned; the renderer never animates) ────────────────────

#: The gerund corpus the wait line cycles through between tool calls. All
#: randomness lives here, never in StreamRenderer (which stays deterministic).
_GERUNDS: tuple[str, ...] = (
    "Thinking",
    "Brewing",
    "Wiring",
    "Sketching",
    "Reading",
    "Tinkering",
    "Untangling",
    "Stitching",
    "Pondering",
    "Polishing",
)


class _WaitLine:
    """The transient wait-line renderable: spark frame + verb + dim elapsed hint.

    A plain renderable hosted in ``rich.live.Live`` — never registered into rich's
    spinner machinery. Frames are always built via ``Text`` (never markup-parsed),
    so the ASCII frames ``\\`` and ``|`` are safe literals.
    """

    def __init__(self, console: Console) -> None:
        self._g = resolve_glyphs(console)
        self._start = time.monotonic()
        self.verb: str = random.choice(_GERUNDS)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        g = self._g
        elapsed = time.monotonic() - self._start
        frames = (g["spin1"], g["spin2"], g["spin3"], g["spin4"])
        line = Text("  ")
        line.append(frames[int(elapsed // 0.12) % 4], style="spinner")
        line.append(f" {self.verb}{g['ellipsis']} ")
        line.append(f"(ctrl-c to interrupt {g['dot']} {int(elapsed)}s)", style="notice.dim")
        yield line


class _WaitHandle:
    """One turn's live wait line, with the pause handle the prompter needs.

    The verb goes concrete (``Running…``) while any tool call is outstanding and
    returns to a fresh gerund once results drain; ``AgentDone`` stops the line so
    the footer prints onto a clean bottom row.
    """

    def __init__(self, console: Console) -> None:
        self.console = console
        self.line = _WaitLine(console)
        self._live = Live(self.line, console=console, transient=True, refresh_per_second=8)
        self._outstanding = 0
        self._active = False
        #: Outstanding pause() calls. Concurrent permission prompts share this one
        #: handle (sub-agents gather on a single prompter), so resume() may only
        #: restart the live region when the LAST pauser releases — else the first
        #: decision repaints the spinner over a prompt that still owns stdin.
        self._pauses = 0
        #: stop() is terminal: a straggling resume() (e.g. a prompt unwinding after
        #: the turn was cancelled) must never restart a stopped live region.
        self._stopped = False

    def start(self) -> None:
        if self._stopped:
            return
        if not self._active:
            self._live.start()
            self._active = True

    def pause(self) -> None:
        """Stop the live region (transient — it erases) so a prompt can own the tty."""
        self._pauses += 1
        if self._active:
            self._live.stop()
            self._active = False

    def resume(self) -> None:
        self._pauses = max(0, self._pauses - 1)
        if self._pauses == 0:
            self.start()

    def stop(self) -> None:
        global _ACTIVE_WAIT
        self._stopped = True
        if self._active:
            self._live.stop()
            self._active = False
        if _ACTIVE_WAIT is self:
            _ACTIVE_WAIT = None

    def observe(self, event: AgentEvent) -> None:
        if isinstance(event, AgentToolCall):
            self._outstanding += 1
            self.line.verb = "Running"
        elif isinstance(event, AgentToolResult):
            self._outstanding = max(0, self._outstanding - 1)
            if self._outstanding == 0:
                self.line.verb = random.choice(_GERUNDS)
        elif isinstance(event, AgentDone):
            self.stop()


#: The live wait line for the in-flight turn, if any — the permission prompter
#: pauses it before printing its panel/reading input and resumes after.
_ACTIVE_WAIT: _WaitHandle | None = None


def _start_wait(console: Console) -> _WaitHandle | None:
    """Start the wait line for a turn, or ``None`` where it must not exist.

    Auto-disabled on legacy conhost (no VT control), off-tty (hermetic tests,
    pipes), and under ``ZAKCODE_NO_SPINNER``; the next printed ``●`` block is the
    fallback narrative.
    """
    global _ACTIVE_WAIT
    if console.legacy_windows or not console.is_terminal:
        return None
    if os.environ.get("ZAKCODE_NO_SPINNER"):
        return None
    handle = _WaitHandle(console)
    _ACTIVE_WAIT = handle
    handle.start()
    return handle


async def _watch_stream(
    stream: AsyncIterator[AgentEvent], wait: _WaitHandle
) -> AsyncIterator[AgentEvent]:
    """Feed the wait line from each event without disturbing the stream."""
    try:
        async for event in stream:
            wait.observe(event)
            yield event
    finally:
        aclose = getattr(stream, "aclose", None)
        if aclose is not None:
            await aclose()


async def _drive_stream(make_stream: StreamFactory, renderer: StreamRenderer) -> None:
    """Render one streamed turn live.

    ``make_stream()`` yields :class:`~zakcode.events.AgentEvent`s (from a local
    agent or a remote server); the renderer writes them to the console
    incrementally. The stream is created here, inside the task's event loop, so a
    loop-bound transport (e.g. httpx) is constructed on the right loop. Where the
    console supports it, the turn hosts the transient wait line (renderer prints
    flow above the shared live region).
    """
    stream = make_stream()
    wait = _start_wait(renderer.console)
    if wait is not None:
        stream = _watch_stream(stream, wait)
    try:
        await renderer.render(stream)
    finally:
        if wait is not None:
            wait.stop()
        # The renderer breaks out of the stream on AgentDone, leaving the underlying
        # async generator suspended; close it now (if it supports aclose) so it does
        # not pile up across turns until session shutdown. AsyncIterator does not
        # guarantee aclose(), but our producers (agent/server astream) are async gens
        # — and the _watch_stream wrapper closes its inner stream on its way out.
        aclose = getattr(stream, "aclose", None)
        if aclose is not None:
            await aclose()


# ── session event loop (one per REPL, never one per turn) ──────────────────────
# The whole REPL session runs on a single event loop. This keeps background tasks
# that libraries spawn — notably litellm's logging worker — bound to a *live* loop,
# instead of being orphaned when a per-turn loop closes (which surfaced as
# "RuntimeError: Event loop is closed", "Task was destroyed but it is pending", and
# "coroutine ... was never awaited" floods after a couple of turns). See
# docs/ROADMAP.md: "One async event loop for the whole session."
_SESSION_LOOP: asyncio.AbstractEventLoop | None = None


def _run_async(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run ``coro`` to completion on the active session loop, or a fresh loop if none.

    Inside an interactive REPL the session loop (installed by ``chat`` /
    ``_run_server_chat``) is reused so library background tasks stay valid across
    calls; outside one — e.g. a unit test calling a handler directly — this falls
    back to ``asyncio.run``.
    """
    loop = _SESSION_LOOP
    if loop is not None and not loop.is_closed():
        return loop.run_until_complete(coro)
    return asyncio.run(coro)


def _shutdown_session_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Drain and close the REPL's session loop (best-effort; never raises).

    Closes async generators still suspended on the loop (the renderer breaks out of
    each turn's stream on ``AgentDone``), then cancels any tasks still pending —
    notably background workers libraries spawn (e.g. litellm's logging worker) — and
    lets them unwind on the still-open loop, so nothing is destroyed on a closed
    loop. Finally closes the loop and clears the session reference.
    """
    global _SESSION_LOOP
    with contextlib.suppress(Exception):
        loop.run_until_complete(loop.shutdown_asyncgens())
    pending = asyncio.all_tasks(loop)
    for task in pending:
        task.cancel()
    if pending:
        with contextlib.suppress(Exception):
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
    with contextlib.suppress(Exception):
        loop.close()
    _SESSION_LOOP = None
    asyncio.set_event_loop(None)


#: How many clean, un-escalated deep_code turns before the one-time "your deep coder wasn't
#: needed" advisory fires (zakpick only, once per session — a gentle nudge, never naggy).
_ZAKPICK_ADVISORY_AFTER = 3


def _maybe_zakpick_advisory(console: Console, done: AgentDone | None, state: list[int]) -> None:
    """Once per session, gently note that the user's deep coder handled routine work without
    needing to — so they can reconsider their deep_code assignment. Inspired by "Intelligence
    per Watt" (most turns are easy enough for a smaller model).

    ``state`` is ``[count, shown]`` carried across turns. No-ops unless zakpick is active
    (``done.routed_category`` is set), the turn ended cleanly on ``deep_code``, and the soft
    latch never fired (``routed_escalated`` False) — i.e. the strong model wasn't actually
    exercised. Fires at most once, after :data:`_ZAKPICK_ADVISORY_AFTER` such turns.
    """
    if done is None or state[1]:
        return
    if (
        done.routed_category != "deep_code"
        or done.routed_escalated
        or done.stop_reason != "completed"
    ):
        return
    state[0] += 1
    if state[0] < _ZAKPICK_ADVISORY_AFTER:
        return
    state[1] = 1
    console.print(
        margin(
            Text(
                "tip: your deep coder (deep_code) has handled several turns this session "
                "without ever hitting a struggle signal — if those felt routine, a cheaper "
                "model in deep_code may keep up. See per-model spend with /cost.",
                style="tip",
            )
        )
    )


def _maybe_render_status_line(console: Console, agent: Agent) -> None:
    """Render the configured Claude Code statusLine as a dim line after a turn (cosmetic).

    No-ops unless this Agent has a statusLine configured (``status_line_spec``) — which is
    itself gated on the ``status_line`` opt-in. Builds the CC-shaped status JSON from the
    session/usage/model/cwd snapshot, runs the command (env-scrubbed, short timeout), and
    prints its first stdout line dimmed. FAIL-SAFE end to end: ``render_status_line`` swallows
    every error and returns ``None``, and this wrapper guards the whole thing — a broken status
    script prints nothing and NEVER disturbs the REPL or the turn that just finished.
    """
    spec = getattr(agent, "status_line_spec", None)
    if spec is None:
        return
    try:
        from zakcode.status_line import build_status_input, render_status_line

        usage = agent.session.cumulative_usage()
        status = build_status_input(
            session_id=agent.session.id,
            cwd=str(agent.settings.workspace_root),
            model_id=agent.settings.default_model,
            cost_usd=usage.cost_usd,
            total_tokens=usage.total_tokens,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            version=__version__,
        )
        line = _run_async(render_status_line(spec, status))
    except Exception:  # noqa: BLE001 — a cosmetic status line never disturbs the REPL
        return
    if line:
        # Plain Text (never markup) so a status script's output can't inject rich markup
        # or crash a cp1252 console; dimmed in the shared document margin.
        console.print(margin(Text(line, style="notice.dim")))


def _run_streamed_turn(
    console: Console,
    make_stream: StreamFactory,
    renderer: StreamRenderer,
    interrupt_file: Path | None = None,
    served_stop: threading.Event | None = None,
) -> bool:
    """Run a streamed turn on the session loop; cancellable via Ctrl-C.

    Uses the REPL's session-wide loop (see :data:`_SESSION_LOOP`) — never a loop per
    turn — so library background tasks stay bound to a live loop across turns.
    Returns ``True`` if the turn completed, ``False`` if the user interrupted it
    (Ctrl-C): the in-flight task is cancelled cleanly (the loop persists state at
    message boundaries), a dim ``interrupted`` notice is printed, and control
    returns to the REPL prompt without exiting. ``served_stop`` stops the turn the
    same way, once a cockpit pane's permission prompt has met a web app serving the
    workspace and could no longer be answered (ADR-0352).
    """
    loop = _SESSION_LOOP
    if loop is None:  # pragma: no cover — chat()/_run_server_chat always install one
        raise RuntimeError("session loop not initialized")
    if served_stop is not None:
        served_stop.clear()  # set for an earlier turn, it is nothing to this one
    task = loop.create_task(_drive_stream(make_stream, renderer))
    # The interrupt FILE is the transport-level twin of Ctrl-C: written by Esc in
    # the cockpit say box or `zakcode interrupt` from any terminal. The watcher
    # consumes the signal and CANCELS the turn task — the same cancellation the
    # Ctrl-C branch performs — so both stops unwind identically (state persisted
    # at message boundaries, the "interrupted" notice, back to the prompt).
    stopped_by_file: list[bool] = []
    stopped_by_served: list[bool] = []
    watcher = None
    if interrupt_file is not None:
        from zakcode.session.say_inbox import busy_elsewhere, served_path, take_interrupt

        served = served_path(interrupt_file.parent)

        async def _watch_interrupt_file() -> None:
            while True:
                await asyncio.sleep(0.25)
                if served_stop is not None and served_stop.is_set():
                    served_stop.clear()
                    stopped_by_served.append(True)
                    task.cancel()
                    return
                # While another process serves the workspace, the file stops THAT server's
                # turn (the page's Stop): this turn leaves it there (ADR-0320).
                if not busy_elsewhere(served) and take_interrupt(interrupt_file):
                    stopped_by_file.append(True)
                    task.cancel()
                    return

        watcher = loop.create_task(_watch_interrupt_file())
    try:
        loop.run_until_complete(task)
        return True
    except asyncio.CancelledError:
        if not stopped_by_file and not stopped_by_served:
            raise  # not our cancellation — propagate
        if _ACTIVE_WAIT is not None:
            _ACTIVE_WAIT.stop()
        if stopped_by_served:
            notice_warn(
                console,
                f"a web app is serving this workspace {GLYPHS['dash']} the say box feeds its "
                "chat, so nothing could answer this turn's permission prompt; turn stopped",
            )
        else:
            notice_warn(console, f"interrupted {GLYPHS['dash']} turn stopped, returning to prompt")
        return False
    except KeyboardInterrupt:
        global _LAST_CTRL_C, _LAST_CTRL_C_MID_TURN
        # The whole teardown runs under _absorb_interrupts: a frustrated operator
        # hammers Ctrl-C at a hung turn, and any later press that landed in a gap
        # here used to escape as a raw KeyboardInterrupt, unwind the REPL, and —
        # via the cockpit pane's teardown chain — kill the entire tmux session
        # (field incident 2026-08-26: one gesture, dead cockpit).

        def _drain() -> None:
            task.cancel()
            # Pump the loop so the task observes the cancellation and unwinds (its
            # CancelledError handler persists state). asyncio.wait — never
            # run_until_complete(task) — for two reasons: a task that already
            # FINISHED with the KeyboardInterrupt as its own exception (a press
            # delivered inside the task tree, e.g. during an open permission
            # prompt) would hang that pump forever (asyncio's
            # _run_until_complete_cb refuses to stop the loop for it, bpo-22429),
            # and a tool that ignores cancellation must not hang the teardown —
            # wait() gives up after _INTERRUPT_DRAIN_TIMEOUT_S; the turn's state
            # is already persisted at message boundaries.
            with contextlib.suppress(asyncio.CancelledError, KeyboardInterrupt):
                loop.run_until_complete(asyncio.wait({task}, timeout=_INTERRUPT_DRAIN_TIMEOUT_S))
            if task.done() and not task.cancelled():
                task.exception()  # retrieve, so an errored turn cannot warn at GC

        def _stop_wait() -> None:
            # A press during the drain can abort before the task's finally ran —
            # stop the wait line unconditionally, or its refresh thread keeps
            # repainting over the next REPL prompt.
            if _ACTIVE_WAIT is not None:
                _ACTIVE_WAIT.stop()

        _absorb_interrupts(_drain)
        _absorb_interrupts(_stop_wait)
        # Arm the double-press exit window AFTER the drain (so it starts when the
        # prompt is actually back): the next DELIBERATE Ctrl-C inside the window
        # exits the session — two presses total. The mid-turn flag makes the
        # prompt absorb presses that are just the rapid tail of this same gesture
        # (_ctrl_c_disposition) instead of reading them as "yes, exit".
        _LAST_CTRL_C = time.monotonic()
        _LAST_CTRL_C_MID_TURN = True
        _absorb_interrupts(
            lambda: notice_warn(
                console,
                f"interrupted {GLYPHS['dash']} turn stopped (ctrl-c again exits)",
            )
        )
        return False
    finally:
        # The watcher must not outlive the turn: a leftover task would stack a
        # duplicate per turn and could fire a stale interrupt into a LATER turn.
        # Absorbing, for the same reason as the interrupt teardown above — this
        # finally is on the hammer path too.
        if watcher is not None:
            pending_watcher = watcher

            def _drop_watcher() -> None:
                pending_watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError, KeyboardInterrupt):
                    loop.run_until_complete(pending_watcher)

            _absorb_interrupts(_drop_watcher)


async def _server_turn_stream(
    base_url: str, message: str, session_id: str | None, model: str | None = None
) -> AsyncIterator[AgentEvent]:
    """Stream one turn from a remote server, creating + closing a client per turn.

    A fresh :class:`~zakcode.server.client.ServerClient` (and its httpx client) is
    built inside the consuming event loop and closed when the turn ends, so the
    loop-bound httpx client never outlives its turn.
    """
    from zakcode.server.client import ServerClient

    client = ServerClient(base_url, auth_token=os.environ.get("ZAKCODE_AUTH_TOKEN"))
    try:
        async for event in client.astream_turn(message, session_id, model):
            yield event
    finally:
        await client.aclose()


def _create_remote_session(base_url: str) -> str:
    """Create a session on the remote server and return its id (one-shot)."""

    async def _go() -> str:
        from zakcode.server.client import ServerClient

        client = ServerClient(base_url, auth_token=os.environ.get("ZAKCODE_AUTH_TOKEN"))
        try:
            return await client.create_session()
        finally:
            await client.aclose()

    return asyncio.run(_go())


def _build_chat_agent(
    prompter: ConsolePermissionPrompter,
    overrides: dict[str, Any],
    *,
    enable_rules: bool = True,
    extra_skill_dirs: list[str] | None = None,
    extra_workspace_roots: list[str] | None = None,
    session_id: str | None = None,
) -> Agent:
    """Build the in-process chat Agent with every interactive feature enabled.

    One builder for the initial session, ``/clear`` and ``/resume``, so they never drift.
    ``enable_rules`` mirrors the ``--no-rules`` chat flag (on by default). Trusted plugins
    come from ``ZAKCODE_TRUSTED_PLUGINS`` (comma-separated names) as the process was launched
    with it, never from a ``.env`` file (ADR-0448); a discovered plugin runs only if it is
    named there (else it is listed by ``/plugins`` as skipped/untrusted).
    """
    from zakcode import Agent
    from zakcode.session.store import SessionStore

    trusted = launch_trusted_plugins()
    settings = load_settings(**overrides)
    # The transcript handler is installed before any settings load, so it learns this session's
    # labels here, before the Agent logs its startup model while it is built (ADR-0314).
    set_provider_labels(settings.provider_labels)
    # The transcript store (~/.zakcode/sessions): persists every turn so -s can resume it later.
    # Opened after the load, so a ZAKCODE_HOME that the user's .env names holds the transcript,
    # and a restart into a new build, which inherits it, finds the session there (ADR-0437).
    store = SessionStore()
    session = store.load(session_id) if session_id else None
    return Agent(
        settings=settings,
        prompter=prompter,
        session=session,
        session_store=store,
        enable_subagents=True,
        enable_mcp=True,
        enable_plugins=True,
        trusted_plugins=trusted,
        enable_skills=True,
        extra_skill_dirs=extra_skill_dirs,
        extra_workspace_roots=extra_workspace_roots,
        enable_rules=enable_rules,
        enable_compaction=True,
    )


def _run_one_shot(
    loop: asyncio.AbstractEventLoop,
    stream_factory: Callable[[], AsyncIterator[AgentEvent]],
) -> int:
    """Run ONE streamed turn and return a shell exit code: 0 if it completed cleanly, 1 otherwise
    (max-iterations, budget, provider/server error, stuck, ...). The loop is torn down before
    returning. Used by ``cli -p`` for non-interactive / scripted runs; a one-shot must yield a
    code, never a traceback.
    """
    renderer = StreamRenderer(console=console)
    try:
        _run_streamed_turn(console, stream_factory, renderer)
    except Exception as exc:  # noqa: BLE001 — a one-shot returns a code, never crashes a script
        notice_error(console, "turn failed", str(exc))
        return 1
    finally:
        _shutdown_session_loop(loop)
    done = renderer.last_done
    return 0 if done is not None and done.stop_reason == "completed" else 1


def _cockpit_elevation(
    *,
    prompt: str | None,
    server: str | None,
    session: str | None,
    model: str | None,
    no_rules: bool,
    skill_dir: list[str] | None,
    extra_root: list[str] | None,
    trace: bool,
) -> tuple[bool, str | None]:
    """Should this chat invocation become the cockpit? ``(yes, obstacle)``.

    One interface, chosen by zakcode rather than the operator: a plain
    interactive chat on a tty with tmux available elevates; anything that can't
    host panes (or explicitly configures a one-off in-process engine) runs the
    inline REPL. ``obstacle`` names the first reason elevation was skipped —
    only ``"no-tmux"`` is worth a hint, because it is the one an operator can fix.
    """
    if prompt is not None or server:
        return (False, "non-interactive")
    if any([session, model, no_rules, skill_dir, extra_root, trace]):
        return (False, "expert-flags")
    if os.environ.get("ZAKCODE_COCKPIT_PANE") == "1":
        return (False, "inside-pane")
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return (False, "no-tty")
    if os.name != "posix":
        return (False, "platform")
    if shutil.which("tmux") is None:
        return (False, "no-tmux")
    return (True, None)


@app.command(name="cli")
def chat(
    model: str = typer.Option(None, "--model", "-m", help="Override the model id."),
    prompt: str = typer.Option(
        None,
        "--prompt",
        "-p",
        help="Run a SINGLE task non-interactively and exit (no REPL). Exit code is 0 if the task "
        "completed, non-zero otherwise, so it composes in scripts. Unattended runs want "
        "ZAKCODE_PERMISSION_MODE=allow (or autonomous) -- 'ask' fails closed with no terminal.",
    ),
    provider: str = typer.Option(  # noqa: ARG001 — derived from the model; reserved for clarity
        None, "--provider", help="Hint the provider family (informational)."
    ),
    session: str = typer.Option(None, "--session", "-s", help="Resume a saved session by id."),
    workspace: str = typer.Option(
        None, "--workspace", "-w", help="Workspace root for tools and the session."
    ),
    server: str = typer.Option(
        None,
        "--server",
        help="Drive a remote zakcode server (e.g. http://127.0.0.1:8000) instead of "
        "running the engine in-process. Proves the client/server boundary.",
    ),
    no_rules: bool = typer.Option(
        False, "--no-rules", help="Disable always-on rules (.zakcode/rules, .claude/rules)."
    ),
    skill_dir: list[str] | None = typer.Option(  # noqa: B008 — typer convention
        None,
        "--skill-dir",
        help=(
            "Extra directory to scan for SKILL.md skills (one subdir per skill). "
            "May be repeated. Later directories shadow earlier same-named skills. "
            "The skill directory's owning repo root (and any external paths from "
            "its local-paths.conf) are automatically added as extra workspace roots."
        ),
    ),
    extra_root: list[str] | None = typer.Option(  # noqa: B008 — typer convention
        None,
        "--extra-root",
        help=(
            "Additional trusted workspace root for file tools. May be repeated. "
            "File reads/writes under any extra root are allowed alongside the "
            "primary workspace root."
        ),
    ),
    trace: bool = typer.Option(
        False,
        "--trace",
        help="Write a structured per-turn decision trace (JSONL, one file per turn) to "
        ".zakcode/traces/ in the workspace: routing, gate firings, tool calls, and why each turn "
        "ended. For a custom location, set ZAKCODE_TRACE_DIR instead.",
    ),
    dangerously_skip_permissions: bool = typer.Option(
        False,
        "--dangerously-skip-permissions",
        help="Never prompt for permission: everything auto-allows, including undeclared "
        "package installs, protected-path writes, and confirm-on-use tools. Only the "
        "catastrophic-command blocklist and explicit tool denies still refuse (as "
        "recoverable errors). For unattended deployments whose own stack is the guardrail "
        "layer — an interactive prompt there is an infinite stall. Equivalent to "
        "ZAKCODE_PERMISSION_MODE=bypassPermissions (exported, so an elevated cockpit "
        "inherits it).",
    ),
) -> None:
    """Start an interactive agent session.

    By default the engine runs **in-process**. With ``--server <url>`` the CLI is a
    thin client of a remote server, streaming the same ``AgentEvent``s over SSE — the
    same renderer displays either. (In server mode a permission prompt does not appear
    here: under ``ask`` the server announces it on the chat's full watch stream and
    waits for a y/a/n answer in the workspace's say inbox, sent from the web page, with
    ``zakcode say`` or to ``POST /say``. With no answer in time the call is refused.)
    """
    # Log records become transcript lines (ADR-0186): the daemon-shaped stdout handler
    # the entry point installed would print timestamped records into the grid.
    install_transcript_logging(console)
    _prepare_interactive_terminal()
    if dangerously_skip_permissions:
        # One mechanism for every launch path — the inline REPL, a -p run, and the elevated
        # cockpit's child processes (which inherit this environment): export the canonical
        # setting and let every load_settings() downstream read it.
        os.environ["ZAKCODE_PERMISSION_MODE"] = "bypassPermissions"
        notice_warn(
            console,
            "permissions bypassed (--dangerously-skip-permissions): nothing prompts; only "
            "the catastrophic blocklist and explicit tool denies refuse",
        )
    if server:
        ignored = [
            flag
            for flag, val in (
                ("--workspace", workspace),
                ("--no-rules", no_rules),
                ("--skill-dir", skill_dir),
                ("--extra-root", extra_root),
                ("--trace", trace),
                ("--session/-s", session),
            )
            if val
        ]
        if ignored:
            notice_warn(
                console,
                f"server mode ignores {', '.join(ignored)} "
                "(these configure the in-process engine, not the remote server)",
            )
        if prompt is not None:
            notice_error(
                console,
                "--prompt is not supported with --server yet",
                "run the task in-process (drop --server), or open an interactive --server session.",
            )
            raise typer.Exit(code=2)
        _run_server_chat(server, model)
        return

    if prompt is not None and not prompt.strip():
        notice_error(console, "--prompt was empty", 'pass a task, e.g. -p "fix the tests".')
        raise typer.Exit(code=2)

    # The cockpit IS the chat interface. A plain interactive `zakcode` / `zakcode
    # cli` elevates itself into the workspace's two-pane cockpit whenever the
    # environment supports it — the operator never launches or wires it by hand.
    # The inline REPL below remains ONLY for environments that cannot host panes
    # (no tty, no tmux, Windows console, scripted/-p runs) and for expert flags
    # that configure a one-off in-process engine.
    elevate, obstacle = _cockpit_elevation(
        prompt=prompt,
        server=server,
        session=session,
        model=model,
        no_rules=no_rules,
        skill_dir=skill_dir,
        extra_root=extra_root,
        trace=trace,
    )
    if elevate:
        from zakcode.cli.cockpit import launch_cockpit

        root = Path(workspace).resolve() if workspace else load_settings().workspace_root
        drop_folder_key_exports()  # the chat reads its own folder's addresses and keys (ADR-0476)
        launch_cockpit(Path(root))
        return
    if obstacle == "no-tmux":
        _dim(
            console,
            "tip: install tmux to get the full cockpit (scrolling screen + message box) "
            "— running inline chat",
        )

    overrides: dict[str, Any] = {}
    if model:
        overrides["default_model"] = model
    if workspace:
        overrides["workspace_root"] = workspace
    if trace:
        trace_dir = (Path(workspace).resolve() if workspace else Path.cwd()) / ".zakcode" / "traces"
        overrides["trace_dir"] = str(trace_dir)
        console.print(f"[dim]decision trace -> {trace_dir}[/dim]")

    # A console prompter lets the in-core permission gate escalate to the operator,
    # so 'ask' mode is usable interactively (rather than failing closed). The gate
    # itself still lives in the core; the CLI only renders the prompt.
    extra_skill_dirs = skill_dir if skill_dir else None
    extra_roots = extra_root if extra_root else None
    repl_mux: list[_InputMux] = []

    def _prompter_line(stop: threading.Event) -> str:
        if not repl_mux:
            raise EOFError  # non-interactive (one-shot -p): fail toward deny, as before
        # A say that isn't a parseable y/a/n answer is a real message for the
        # model — held by the mux and run after this turn, never burned here.
        return repl_mux[0].answer_line(console, stop=stop, accept=_parse_permission_answer)

    prompter = ConsolePermissionPrompter(console, line_source=_prompter_line)

    from zakcode.session.store import SessionError

    try:
        agent = _build_chat_agent(
            prompter,
            overrides,
            enable_rules=not no_rules,
            extra_skill_dirs=extra_skill_dirs,
            extra_workspace_roots=extra_roots,
            session_id=session,
        )
    except ProviderError as exc:
        # The loud startup failure for default_model='auto' with nothing viable:
        # the diagnosis (per-source reasons + key provenance) IS the message.
        notice_error(console, "no model available", str(exc))
        raise typer.Exit(code=1) from exc
    except UnknownContextWindow as exc:
        # ADR-0066: a model with no known context window does not run. The message names
        # every offender and the number the server declares, so the fix is one paste.
        notice_error(console, "no context window for a configured model", str(exc))
        raise typer.Exit(code=1) from exc
    except SessionError as exc:
        # A bad/missing/corrupt --session id: name the id, don't dump a traceback.
        notice_error(console, f"could not resume session {session!r}", str(exc))
        raise typer.Exit(code=1) from exc
    if prompt is None:
        _print_banner(console, agent)
        if session is not None:
            # `-s <id>` resumes: replay the tail so the human sees where they were,
            # exactly as the in-REPL /resume does.
            _render_transcript(console, agent.session)
        else:
            _print_starters(console, agent.settings.workspace_root)

    # Start the live status file writer: one JSON file per session that an outside observer
    # can read to learn what the process is doing (ADR-0266). Fire-and-forget: a status
    # file that cannot be started costs the file, never the session.
    from zakcode.build_info import running_build as _running_build
    from zakcode.session.status_file import get_writer as _get_status_writer

    with contextlib.suppress(Exception):
        _wakeup = getattr(agent.session, "pending_wakeup", None)
        _get_status_writer().start(
            session_id=agent.session.id,
            workspace=str(agent.settings.workspace_root),
            model=agent.provider.model_id() if hasattr(agent, "provider") else "",
            build=_running_build(),
            wakeup_due_at=_wakeup.due_at if _wakeup is not None else None,
        )

    # One event loop for the whole session (never one per turn) — see
    # _SESSION_LOOP / _shutdown_session_loop.
    global _SESSION_LOOP
    _SESSION_LOOP = loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    if session is not None:
        # Resume safety (ADR-0033) — after the session loop exists, so the compaction's
        # provider call runs on the loop every later turn uses, never a throwaway one.
        _announce_resume(console, agent)
    # Set by the process that exec'd into this one (ADR-0034) — popped so a later restart
    # cannot inherit it.
    restarted = os.environ.pop("ZAKCODE_RESTARTED_INTO", None)
    # The continuation the previous process set aside for this restart (ADR-0099 / ADR-0101)
    # and which boundary set it aside.
    carried = os.environ.pop("ZAKCODE_RESTART_CONTINUATION", None)
    boundary = os.environ.pop("ZAKCODE_RESTART_BOUNDARY", None)

    # Headless one-shot (`-p/--prompt`): run a single task, no REPL, and exit with a code that
    # reflects the outcome (0 = completed cleanly, non-zero otherwise) so it composes in scripts.
    if prompt is not None:
        task_text = prompt
        stripped_prompt = prompt.strip()
        if stripped_prompt.startswith("/"):
            # One-shot slash dispatch (#148): `-p "/skill [args]"` runs the skill as THE task —
            # the cron/systemd shape of the REPL's immediate slash turn, through the same
            # helper (same rendering, same provenance frame). A discovered-but-refused or
            # unreadable skill exits 1: a scripted boot must fail loudly, never silently hand
            # the slash line to the model as prose. An UNKNOWN /token falls through as plain
            # text exactly as before — a one-shot prompt may legitimately start with a
            # slash-path, and a thin/remote AgentLike with no skills surface behaves the same.
            token = stripped_prompt.split(maxsplit=1)[0].lower()
            skill_args = stripped_prompt[len(token) :].strip()
            outcome = _skill_command_turn(console, agent, token.lstrip("/"), args=skill_args)
            if outcome.handled:
                if outcome.turn_text is None:
                    _shutdown_session_loop(loop)
                    raise typer.Exit(code=1)  # denied / unreadable — the notice already rendered
                task_text = outcome.turn_text
        raise typer.Exit(code=_run_one_shot(loop, functools.partial(agent.astream_turn, task_text)))

    # zakpick advisory state for this session: [count of clean un-escalated deep_code turns,
    # 1 once the one-time nudge has fired]. See _maybe_zakpick_advisory.
    zakpick_advisory = [0, 0]

    # ── one input rule, two doors, ONE reader ───────────────────────────────────
    # An interactive chat listens to (a) its keyboard and (b) its workspace's
    # say inbox (<workspace>/.say — the same single-slot contract the server's
    # POST /say and `zakcode say` write), (b) only while no web app serves the
    # workspace (ADR-0320; the cockpit pane says so, ADR-0346). Both arrive as ordinary lines,
    # slash commands included; inbox lines echo with "(say)" provenance. The
    # _InputMux is the ONLY stdin owner — the permission prompt takes its answers
    # from the same mux (never a second console.input), and the input frame is
    # drawn just-in-time by THIS loop, so mid-turn output never renders inside a
    # dangling frame.
    #
    # ONE staleness rule, in ONE place: launch_cockpit deletes any .say that
    # predates the cockpit (dead-session leftover, repo-shipped file) once at
    # session creation. From then on the inbox is LIVE operator input — chat
    # itself never second-guesses it, so a message typed while the agent was
    # still booting (or queued across a chat relaunch) is delivered, never
    # eaten (2026-08-25 field report: the boot-time first message was
    # discarded as "stale" and Enter looked dead).
    from zakcode.session.say_inbox import (
        busy_elsewhere,
        interrupt_path,
        say_path,
        served_path,
        take_interrupt,
    )

    inbox_path = say_path(agent.settings.workspace_root)
    interrupt_fp = interrupt_path(agent.settings.workspace_root)
    # A stop signal predating the session has nothing to stop — unless another process serves
    # the workspace, whose running turn it may be meant for (ADR-0320).
    if not busy_elsewhere(served_path(agent.settings.workspace_root)):
        take_interrupt(interrupt_fp)

    # Inside a cockpit pane the say box is the ONE door: the pane's own keyboard
    # is not read at all, so the box (and the file contract behind it — remote
    # `zakcode say`, POST /say) is canonically the only way anything reaches
    # this session. Everywhere else the keyboard is the local door into the
    # same mux. Ctrl-C stays signal-driven and works in both.
    def _due_wakeup() -> str | None:
        # ADR-0094: a wake-up the model armed with ScheduleWakeup fires here, at the idle
        # prompt, as the session's own line. Late-bound through `agent` (rebuilt on /clear
        # and /resume); an agent that holds no loop — a stand-in — holds no wake-up either.
        # ADR-0187: the autonomous-loop sentinel resolves to the skill the session's last
        # Stop-hook re-entry ran, composed by the harness — the model is not asked to
        # remember which skill runs the loop, and a stalled turn's context is compacted
        # first; with no such skill known it fires as the prose line it always did.
        from zakcode.wakeup import LOOP_SENTINEL, fired_line

        loop = getattr(agent, "loop", None)
        # ADR-0191: a background command that exited is reported first, as the harness's
        # own line — the <task-notification> Claude Code delivers, at this same door.
        tasks = getattr(loop, "background_tasks", None)
        if tasks is not None:
            note = tasks.take_notifications()
            if note is not None:
                return note
        slot = getattr(loop, "wakeup_slot", None)
        if slot is None:
            return None
        prompt = slot.take_due_prompt()
        if prompt is None:
            return None
        if prompt.strip() == LOOP_SENTINEL:
            # ADR-0250: a sentinel fired into a provider that is not there buys a compaction
            # whose summarizer call fails, an hour of retry budgets and a turn the repeat
            # guard must then read — so the door asks first, and holds the sentinel at a
            # backoff when the base does not answer. One cheap probe per cycle instead.
            if _hold_sentinel_if_provider_down(console, agent, slot):
                return None
            composed = _loop_sentinel_turn(console, agent)
            if composed is not None:
                return composed
        return fired_line(prompt)

    pane = os.environ.get("ZAKCODE_COCKPIT_PANE") == "1"
    mux = _InputMux(
        inbox_path,
        interrupt_fp,
        keyboard=not pane,
        # ADR-0346: the pane's one door is the say box, and a web app serving the workspace
        # takes everything it sends (ADR-0320), so the pane says when one starts and stops.
        report_served=pane,
        # ADR-0034: a `zakcode update` that lands while this REPL sits idle restarts it
        # into the new build (resuming this session) instead of leaving it on stale code.
        idle_probe=lambda: install_changed() is not None,
        # ADR-0078: a line typed while THIS session's turn runs goes to THIS session's
        # agent, in-process — never to the workspace say slot, which any sibling session
        # on the same checkout would consume first. Late-bound: `agent` is rebuilt on
        # /clear and /resume below, and the mux must follow it.
        inject=lambda text: agent.inject_user_line(text),
        # ADR-0354: a line it was handed that no iteration boundary took comes back to the
        # prompt when the turn ends, and runs as the next turn.
        take=lambda: agent.take_typed_lines(),
        wakeup_probe=_due_wakeup,
    )
    repl_mux.append(mux)

    # ADR-0090: an unattended session (nobody types) that a restart put back at the prompt
    # with plan steps open continues its plan if its last turn collapsed (ADR-0263); `kicks`
    # bounds the same for collapsed turns.
    kicks = 0
    kick = _restart_kick(agent, restarted=restarted, carried=carried, boundary=boundary)
    if kick is not None:
        if carried and boundary == "skill":
            what = (
                f"restarted at a skill boundary {GLYPHS['dash']} re-invoking the skill (ADR-0101)"
            )
        elif carried:
            what = (
                f"restarted at a Stop-hook boundary {GLYPHS['dash']} delivering the hook's "
                "continuation (ADR-0099)"
            )
        else:
            what = (
                f"unattended session with plan steps open {GLYPHS['dash']} continuing after "
                "the restart (ADR-0090)"
            )
        notice_info(console, what)
        mux.queue.put(("harness", kick))

    global _LAST_CTRL_C, _LAST_CTRL_C_MID_TURN
    _LAST_CTRL_C = 0.0  # the double-press window is per-session; never inherit one
    _LAST_CTRL_C_MID_TURN = False
    # ADR-0352: while a web app serves the workspace, a cockpit pane shows the web app's chat.
    # The view draws only while this loop waits idle, so the pane's own output never lands in it.
    # It is kept when the web app stops: one restarting into a new build marks the workspace
    # again moments later, and the view goes on in the same chat without drawing it twice.
    mirror: ServedChatMirror | None = None
    showing = False
    while True:
        # Input that arrived during the turn (a queued say, a typed-ahead line)
        # is taken WITHOUT a frame — opening one just to slam it shut renders a
        # glitched empty box. The frame is drawn only when the REPL truly waits.
        got = mux.try_input()
        framed = got is None
        if framed:
            open_input_frame(console)
            if showing and mirror is not None:
                _absorb_interrupts(mirror.resume)
            try:
                got = mux.next_input(idle=True)
            except KeyboardInterrupt:
                got = ("interrupt", None)
            finally:
                if mirror is not None:
                    _absorb_interrupts(mirror.pause)
        kind, value = got
        if framed:
            close_input_frame(console, newline=kind != "line")
        if kind == "eof":
            notice_info(console, f"session closed {GLYPHS['dash']} goodbye")
            break
        if kind == "restart":
            # A newer build is installed (ADR-0034): at this idle boundary nothing is in
            # flight, so hand the session to a fresh process and resume it there.
            _restart_into_new_build(console, agent)
            continue  # reached only when the exec itself failed — keep serving
        if kind in _SERVED_NOTICE:
            notice_info(console, _SERVED_NOTICE[kind].format(dash=GLYPHS["dash"]))
            showing = kind == "served"
            if showing:
                mirror = _served_chat_mirror(console, agent.settings, kept=mirror)
            continue
        if kind == "interrupt":
            # A single Ctrl-C at the prompt must NOT kill the session — terminal
            # muscle memory sends it constantly (aborting a copy, clearing a
            # half-typed line), and a live transcript is too expensive to lose to
            # one keystroke (2026-08-24 operator report: Ctrl-C-to-copy exited a
            # mid-ceremony session). Double-press within the window exits, the
            # Claude Code convention. The window is the module-wide _LAST_CTRL_C,
            # so a press that interrupted a running turn counts as the first press
            # — but the rapid tail of that same interrupt gesture is absorbed
            # (_ctrl_c_disposition), never read as the deliberate exit press.
            disposition = _ctrl_c_disposition()
            if disposition == "exit":
                notice_info(console, f"session closed {GLYPHS['dash']} goodbye")
                break
            if disposition == "arm":
                _dim(console, "press ctrl-c again to exit")
            continue
        line = value or ""
        via_say = kind == "say"
        # A line the harness composed (a due wake-up, a finished background command's report, a
        # continuation kick) reaches this door as ("harness", line), and its turn is stored as the
        # harness's own (ADR-0432). A typed or said line passes no keyword and stays "said".
        turn_kw: dict[str, Any] = {"written_by": "harness"} if kind == "harness" else {}
        if line.strip() and (via_say or not framed):
            # Echo input that never appeared in a frame — an injected say (with
            # provenance), the harness's own continuation (ADR-0090), or a line typed
            # ahead during the turn — where a typed line would have echoed: the
            # transcript must show what the agent was just told. It is the turn's bright
            # anchor (ADR-0185): the operator's line, its door and the wall clock, behind
            # the two-blank seam (the idle wait already printed one of the two).
            # A long message folds after a few lines (ADR-0119): the transcript shows
            # what the agent was told without a 200-line paste burying the turn.
            user_line(
                console,
                fold_lines(line),
                via=kind if kind in ("say", "harness") else "",
                stamp=time.strftime("%H:%M"),
                blanks=1 if framed else 2,
            )

        stripped = line.strip()
        if not stripped:
            continue

        if stripped.startswith("/"):
            command = stripped.split(maxsplit=1)[0].lower()
            if command in ("/exit", "/quit"):
                notice_info(console, f"session closed {GLYPHS['dash']} goodbye")
                break
            if command != "/clear":
                # One blank under the echoed prompt before command output. /clear is
                # excluded because its notice_info (like the close bookend) prints
                # its own leading blank; streamed turns get theirs from the
                # renderer's first _gap().
                console.print()
            if command == "/help":
                _print_help(console)
                continue
            if command == "/model":
                if getattr(agent, "_zakpick", False):
                    # default_model was rewritten to the concrete startup model; show the live
                    # per-task table + the one lever instead of a single slug.
                    from zakcode.providers.routing import describe_zakpick

                    console.print(margin(Text(describe_zakpick(agent.settings))))
                    console.print(
                        margin(
                            Text(
                                "assign a model per category with ZAKCODE_ZAKPICK_MODELS "
                                '(JSON, e.g. {"deep_code":{"model":"qwen3:32b","source":"local"}})',
                                style="dim",
                            )
                        )
                    )
                else:
                    shown = display_model_id(
                        agent.settings.default_model, agent.settings.provider_labels
                    )
                    console.print(margin(Text(shown)))
                continue
            if command == "/permissions":
                _render_permissions(console, agent)
                continue
            if command == "/hooks":
                _render_hooks(console, agent)
                continue
            if command == "/clear":
                agent = _build_chat_agent(
                    prompter,
                    overrides,
                    enable_rules=not no_rules,
                    extra_skill_dirs=extra_skill_dirs,
                    extra_workspace_roots=extra_roots,
                )
                # A fresh session resets the per-session zakpick advisory (count + once-shown
                # latch), so it never leaks across the documented session boundary.
                zakpick_advisory[:] = [0, 0]
                _rebind_status(agent)
                notice_info(console, "started a fresh session")
                _print_starters(console, agent.settings.workspace_root)
                continue
            if command == "/resume":
                # In-REPL twin of the `-s/--session` startup flag (2026-08-24 operator
                # report: the flag existed but the slash command fell through to "not
                # yet supported"). Bare `/resume` lists newest-first; `/resume <id>`
                # swaps the live agent for one rebuilt on the stored transcript —
                # the same rebuild shape as /clear, same store the flag uses.
                from zakcode.session.store import SessionError, SessionStore

                store = SessionStore()
                arg = stripped[len(command) :].strip()
                rows = store.list_recent()
                if not arg:
                    if not rows:
                        _dim(console, "no saved sessions yet.")
                        continue
                    current_id = getattr(getattr(agent, "session", None), "id", None)
                    for sid, mtime in rows[:10]:
                        marker = "  (current)" if sid == current_id else ""
                        console.print(
                            margin(
                                Text.assemble(
                                    (sid, "arg.value"),
                                    (f"  {_age_str(time.time() - mtime)}{marker}", "notice.dim"),
                                )
                            )
                        )
                    _dim(console, "resume one with /resume <id> — a unique prefix works.")
                    continue
                matches = [sid for sid, _ in rows if sid == arg] or [
                    sid for sid, _ in rows if sid.startswith(arg)
                ]
                if not matches:
                    notice_error(console, f"no saved session matches {arg!r}", "")
                    continue
                if len(matches) > 1:
                    notice_error(
                        console,
                        f"ambiguous session prefix {arg!r}",
                        f"{len(matches)} sessions match — give more characters.",
                    )
                    continue
                sid = matches[0]
                try:
                    agent = _build_chat_agent(
                        prompter,
                        overrides,
                        enable_rules=not no_rules,
                        extra_skill_dirs=extra_skill_dirs,
                        extra_workspace_roots=extra_roots,
                        session_id=sid,
                    )
                except SessionError as exc:
                    notice_error(console, f"could not resume session {sid!r}", str(exc))
                    continue
                zakpick_advisory[:] = [0, 0]
                _rebind_status(agent)
                notice_info(
                    console,
                    f"resumed session {sid} ({len(agent.session.messages)} messages)",
                )
                _render_transcript(console, agent.session)
                _announce_resume(console, agent)  # resume safety (ADR-0033)
                continue
            if command == "/todo":
                # The live plan on demand (ADR-0124): the harness no longer prints the whole
                # checklist on every edit, so this is where the full view lives.
                network = agent.session.task_network
                rendered = network.render()
                if not rendered:
                    console.print(margin(Text("no plan for the current goal", style="notice.dim")))
                else:
                    finished, total = network.progress()
                    console.print(
                        margin(Text(f"plan {finished}/{total} steps done", style="notice.dim"))
                    )
                    for ln in rendered.splitlines()[1:]:
                        console.print(margin(Text(ln, style="result.output")))
                continue
            if command == "/cost":
                usage = agent.session.cumulative_usage()
                dot = f" {GLYPHS['dot']} "
                # Surface cached prompt tokens when the backend reports them (a subset
                # of prompt_tokens billed at the cache discount) — the visible signal
                # that prompt caching is actually hitting (Anthropic explicit; OpenAI/
                # Groq automatic). Absent => 0 => no annotation, no clutter.
                cached_note = (
                    f", {usage.cache_read_tokens} cached" if usage.cache_read_tokens else ""
                )
                if usage.cache_unsplit_tokens:
                    # Cached, but the backend gave no read/write split (ADR-0294).
                    cached_note += f", {usage.cache_unsplit_tokens} cached, read/write unknown"
                console.print(
                    margin(
                        Text.assemble(
                            (f"total={usage.total_tokens} tok", "arg.value"),
                            (
                                f"  (prompt {usage.prompt_tokens}{cached_note} / "
                                f"completion {usage.completion_tokens})",
                                "notice.dim",
                            ),
                            (dot, "notice.dim"),
                            (cost_text(usage, f"${usage.cost_usd:.4f}"), "arg.value"),
                        )
                    )
                )
                # Per-model attribution: only worth showing once a session actually spanned more
                # than one model (e.g. zakpick routed easy vs hard turns differently). Untagged
                # entries (empty key) are dropped from the breakdown.
                by_model = {m: u for m, u in agent.session.usage_by_model().items() if m}
                if len(by_model) >= 2:
                    console.print(margin(Text("by model:", style="notice.dim")))
                    labels = agent.settings.provider_labels
                    for model_name, model_usage in by_model.items():
                        console.print(
                            margin(
                                Text.assemble(
                                    (f"  {display_model_id(model_name, labels)}", "arg.value"),
                                    (dot, "notice.dim"),
                                    (f"{model_usage.total_tokens} tok", "notice.dim"),
                                    (dot, "notice.dim"),
                                    (
                                        cost_text(model_usage, f"${model_usage.cost_usd:.4f}"),
                                        "arg.value",
                                    ),
                                )
                            )
                        )
                    if getattr(agent, "_zakpick", False):
                        console.print(
                            margin(
                                Text(
                                    "zakpick routes per task; compaction & sub-agent costs are "
                                    "not broken out here. (a 'vs all-deep' savings estimate lands "
                                    "with the cost-metadata seam)",
                                    style="notice.dim",
                                )
                            )
                        )
                continue
            if command == "/agents":
                _render_agents(console, agent)
                continue
            if command == "/plan":
                _run_plan(console, agent, stripped[len("/plan") :].strip())
                continue
            if command == "/mcp":
                _render_mcp(console, agent, stripped[len("/mcp") :].strip())
                continue
            if command == "/plugins":
                _render_plugins(console, agent)
                continue
            if command == "/skills":
                _render_skills(console, agent)
                continue
            if command == "/compact":
                _run_async(agent.loop.compact_now())
                _dim(console, agent.loop.last_compaction or "nothing to compact yet.")
                continue
            # A bare /<skill-name> RUNS the skill (Claude Code slash semantics): the
            # <command-name> expansion frame (+ <command-args> when trailing text was
            # given) plus the body becomes THIS turn's user message, and control falls
            # through to the shared streaming path below. No second "describe your task"
            # message needed — and the frame tells the model a HUMAN typed the slash.
            skill_args = stripped[len(command) :].strip()
            skill = _skill_command_turn(
                console, agent, command.lstrip("/"), args=skill_args, fuzzy=False
            )
            if not skill.handled:
                # Fall through to plugin-registered commands before typo tolerance. ``getattr``
                # because the live agent may be any AgentLike (a thin/remote one without a
                # command registry); a missing registry just means no plugin commands.
                registry = getattr(agent, "command_registry", None)
                cmd_result = (
                    registry.run(command, stripped[len(command) :].strip())
                    if registry is not None
                    else None
                )
                if cmd_result is not None:
                    # Opaque plugin output: render as plain Text so a bare [/] can't raise
                    # MarkupError (crashing the REPL) and style tags can't drop the literal.
                    console.print(
                        margin(Text(cmd_result.output, style="err" if cmd_result.is_error else ""))
                    )
                    continue
                # Nothing exact anywhere: a mistyped skill name runs when the catalog holds
                # exactly one near-identical name (ADR-0040); otherwise say what it is close to.
                skill = _skill_command_turn(
                    console, agent, command.lstrip("/"), args=skill_args, fuzzy=True
                )
            if skill.handled:
                if skill.turn_text is None:
                    continue  # denied / unreadable — the notice already rendered
                stripped = skill.turn_text  # the skill body is the turn; stream it below
            else:
                _unknown_command(console, command, skill.suggestions, agent=agent)
                continue

        # Stream the model response token by token through the renderer. A fresh
        # renderer per turn keeps the text/usage buffers from leaking across turns.
        renderer = StreamRenderer(console=console)
        mux.turn_active = True  # typed lines now reach the running turn (ADR-0073)
        try:
            _run_streamed_turn(
                console,
                functools.partial(agent.astream_turn, stripped, **turn_kw),
                renderer,
                interrupt_file=interrupt_fp,
                served_stop=mux.served_stop,
            )
            _maybe_zakpick_advisory(console, renderer.last_done, zakpick_advisory)
            # Cosmetic Claude Code statusLine (opt-in; no-op unless configured). After the
            # turn, in-process only — it never gated or slowed the turn that just ran.
            _maybe_render_status_line(console, agent)
            # A line typed during the turn is still in the agent: move it onto the queue first,
            # so the restart below sees it and serves it before the exec that would drop it.
            # The `finally` runs end_turn again, which finds nothing left to take.
            mux.end_turn()
            # A restart this turn ended for (ADR-0099, ADR-0101), or any turn end while a newer
            # build is installed (ADR-0406), is taken here, before any door is consulted or any
            # continue-once kick is queued; see _after_turn.
            kicks = _after_turn(console, agent, mux, renderer.last_done, kicks)
        except ProviderError as exc:
            notice_error(console, "provider error", str(exc))
            continue
        except KeyboardInterrupt:
            # A press that slipped past the turn's interrupt teardown is the tail
            # of the SAME gesture, never the deliberate at-prompt exit press.
            # Absorb it: leaving the REPL over one gesture ends the chat, and in a
            # cockpit pane the next press would then close the whole cockpit.
            continue
        except Exception as exc:  # noqa: BLE001 — the REPL survives any turn failure
            # A turn-level crash (renderer, session store, event-loop edge) must not
            # unwind the REPL: one bad turn would end the chat, and drop a cockpit
            # pane to its relaunch prompt. The session is persisted at message
            # boundaries: report it and keep the prompt.
            notice_error(console, "turn failed", str(exc))
            continue
        finally:
            mux.end_turn()

    _shutdown_session_loop(loop)


def _run_server_chat(base_url: str, model: str | None) -> None:
    """REPL that drives a remote server over SSE (``zakcode cli --server``)."""
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        console.print(
            "[red]The server extra is not installed.[/red] "
            "Install it with: [bold]pip install 'zakcode[server]'[/bold]"
        )
        raise typer.Exit(code=1) from exc

    try:
        session_id = _create_remote_session(base_url)
    except (httpx.HTTPError, OSError) as exc:
        notice_error(console, f"could not reach server at {base_url}", str(exc))
        raise typer.Exit(code=1) from exc

    g = GLYPHS
    rows = [
        ("server", base_url),
        ("model", model if model else "(server default)"),
        ("session", session_id),
    ]
    hint = Text.assemble(
        (f"server mode: turns run headless {g['dot']} ", "banner.hint"),
        ("/exit to quit", "banner.hint"),
    )
    console.print(_welcome_panel(console, rows, hint))

    # One event loop for the whole session (never one per turn) — see
    # _SESSION_LOOP / _shutdown_session_loop.
    global _SESSION_LOOP
    _SESSION_LOOP = loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    global _LAST_CTRL_C, _LAST_CTRL_C_MID_TURN
    _LAST_CTRL_C = 0.0  # the double-press window is per-session; never inherit one
    _LAST_CTRL_C_MID_TURN = False
    while True:
        try:
            line = read_prompt(console)
        except EOFError:
            notice_info(console, f"session closed {g['dash']} goodbye")
            break
        except KeyboardInterrupt:
            # Same double-press exit convention as the local REPL — one Ctrl-C
            # never kills the session (see the local loop's rationale). Shares
            # _ctrl_c_disposition, so a mid-turn interrupt counts as the first
            # press while its rapid hammer tail is absorbed.
            disposition = _ctrl_c_disposition()
            if disposition == "exit":
                notice_info(console, f"session closed {g['dash']} goodbye")
                break
            if disposition == "arm":
                _dim(console, "press ctrl-c again to exit")
            continue
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower() in ("/exit", "/quit"):
            notice_info(console, f"session closed {g['dash']} goodbye")
            break

        renderer = StreamRenderer(console=console)
        try:
            _run_streamed_turn(
                console,
                functools.partial(_server_turn_stream, base_url, stripped, session_id, model),
                renderer,
            )
        except httpx.HTTPError as exc:
            notice_error(console, "server error", str(exc))
            continue
        except KeyboardInterrupt:
            # Tail of the same interrupt gesture (see the local REPL) — absorb.
            continue
        except Exception as exc:  # noqa: BLE001 — the REPL survives any turn failure
            notice_error(console, "turn failed", str(exc))
            continue

    _shutdown_session_loop(loop)


def _is_loopback_host(host: str) -> bool:
    """True if ``host`` only reaches the local machine (so an unauthenticated bind is safe).

    Parses the address with :mod:`ipaddress` so the whole ``127.0.0.0/8`` range and every IPv6
    loopback spelling are accepted, while ``0.0.0.0`` / ``::`` (all interfaces) and lookalike
    hostnames (``127.com``, ``127.0.0.1.evil.com``) are correctly NOT loopback. A non-IP host
    is treated as non-loopback — fail-safe: the bind guard then demands a token or ``--insecure``.
    """
    if host == "localhost":
        return True
    candidate = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    try:
        return ipaddress.ip_address(candidate).is_loopback
    except ValueError:
        return False


def _served_url(host: str, port: int) -> str | None:
    """Where a process on this machine reaches a web app bound to ``host``:``port`` (ADR-0352).

    The served marker carries it to a cockpit pane on the workspace. A bind to every interface
    (``0.0.0.0``, ``::``) is reached over loopback, and an IPv6 address goes in brackets. None
    for port 0, whose port is not known until the server binds.
    """
    if port <= 0:
        return None
    candidate = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    if candidate in ("", "0.0.0.0"):
        candidate = "127.0.0.1"
    elif candidate == "::":
        candidate = "::1"
    if ":" in candidate:
        candidate = f"[{candidate}]"
    return f"http://{candidate}:{port}"


@app.command(name="webapp")
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port."),
    workspace: str | None = typer.Option(
        None,
        "--workspace",
        "-w",
        help="Workspace root the served mind loads identity/rules/skills from.",
    ),
    insecure: bool = typer.Option(
        False,
        "--insecure",
        help="Allow binding a non-loopback host with NO auth token (unauthenticated exposure).",
    ),
    dangerously_skip_permissions: bool = typer.Option(
        False,
        "--dangerously-skip-permissions",
        help="Never prompt for permission in the served mind: everything auto-allows; only "
        "the catastrophic-command blocklist and explicit tool denies still refuse. "
        "Equivalent to ZAKCODE_PERMISSION_MODE=bypassPermissions.",
    ),
    new_session: bool = typer.Option(
        True,
        "--new-session/--no-new-session",
        help="Launch on a fresh chat (the default); earlier chats stay in the page's chat "
        "list. --no-new-session resumes the workspace's current chat instead.",
    ),
) -> None:
    """Serve the web app: the browser chat page + HTTP API, over the same core.

    The network front door: REST + SSE + the built-in web page at ``/`` — see
    ``docs/ARCHITECTURE.md``. Requires the ``server`` extra
    (``pip install 'zakcode[server]'``). ``--workspace`` points the served mind at one
    customer env (one container per env); without it the server uses the configured
    workspace root (``ZAKCODE_WORKSPACE_ROOT`` / cwd). It is a pointer, not a behavior
    toggle.

    Input rides the ONE say contract: ``POST /say`` (and the web page, and ``zakcode
    say``) writes the workspace say inbox, and the webapp runs a turn per say —
    including y/a/n permission answers mid-prompt. The webapp is always the
    workspace's turn-runner; there is no second consumer to configure around.

    Launch starts a fresh chat by default; ``--no-new-session`` resumes the workspace's
    current chat instead, as a restart must. (A message still queued for the current chat,
    or a same-boot duration-cap restart, keeps it either way.) The page's chat list opens
    any earlier one (ADR-0319).

    Auth: set ``ZAKCODE_AUTH_TOKEN`` to require ``Authorization: Bearer <token>`` on
    every request. Without a token the server is unauthenticated, so binding a
    non-loopback ``--host`` is refused unless you pass ``--insecure`` (acknowledging
    the exposure).
    """
    try:
        import uvicorn

        from zakcode.server.app import NewBuild, create_app
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        console.print(
            "[red]The server extra is not installed.[/red] "
            "Install it with: [bold]pip install 'zakcode[server]'[/bold]"
        )
        raise typer.Exit(code=1) from exc

    if dangerously_skip_permissions:
        # Same single mechanism as `zakcode cli`: export the canonical setting before any
        # load_settings() so the served mind (and anything it spawns) inherits it.
        os.environ["ZAKCODE_PERMISSION_MODE"] = "bypassPermissions"
        console.print(
            "[yellow]permissions bypassed (--dangerously-skip-permissions): nothing prompts; "
            "only the catastrophic blocklist and explicit tool denies refuse[/yellow]"
        )
    # Resolve settings once (also drives the bind guard); only PASS them to create_app when a
    # workspace was given, so --workspace stays a pointer and the no-workspace path resolves
    # settings inside the server from env (unchanged contract).
    resolved_settings = (
        load_settings(workspace_root=workspace) if workspace is not None else load_settings()
    )
    if not _is_loopback_host(host) and not resolved_settings.auth_token and not insecure:
        console.print(
            f"[red]Refusing to bind non-loopback host {host!r} without authentication.[/red]\n"
            "Set [bold]ZAKCODE_AUTH_TOKEN[/bold] to require a bearer token, or pass "
            "[bold]--insecure[/bold] to expose the server unauthenticated (not recommended)."
        )
        raise typer.Exit(code=1)

    # A bounded run has to be able to END the process, or the cap buys nothing: stopping
    # the turn loop while uvicorn keeps serving leaves the vessel idle and still billing,
    # which is the whole failure ZAKCODE_RUN_MAX_DURATION exists to prevent. So the server
    # is constructed rather than `uvicorn.run(...)`-ed, and the app is handed a callback
    # that asks it to exit. The holder breaks the cycle app -> callback -> server -> app.
    server_holder: dict[str, Any] = {}

    async def _on_run_end(reason: str) -> None:
        if "restart" not in server_holder:
            console.print(f"[bold]Zak Code[/bold] run ended ({reason}) — shutting down.")
        server = server_holder.get("server")
        if server is not None:
            # uvicorn's documented cooperative stop: it finishes in-flight requests and
            # runs lifespan shutdown. Never os.kill ourselves — that would skip the very
            # shutdown path that persists sessions.
            server.should_exit = True

    def _exiting() -> bool:
        # Set by the signal handler, well before the lifespan shutdown (ADR-0499).
        return bool(getattr(server_holder.get("server"), "should_exit", False))

    async def _on_new_build(build: NewBuild) -> None:
        # ADR-0333: the same cooperative stop, then an exec into the new build once uvicorn has
        # returned (below). It closes the page's streams too: sse-starlette ends them when it
        # sees this server's should_exit, and the page reconnects to the new process.
        what = (
            f"build {build.installed} reinstalled"
            if build.installed and build.installed == build.running
            else f"{build.running or 'previous build'} → {build.installed or 'new build'}"
        )
        console.print(
            f"[bold]Zak Code[/bold] update installed ({what}) — restarting to apply; "
            "the chat continues"
        )
        server_holder["restart"] = build
        server = server_holder.get("server")
        if server is not None:
            server.should_exit = True

    # ADR-0333: set by the process that exec'd into this one, popped so a later restart cannot
    # inherit them: the hand-off the terminal REPL's restart uses (ADR-0034, ADR-0099).
    restarted = os.environ.pop("ZAKCODE_RESTARTED_INTO", None)
    carried = os.environ.pop("ZAKCODE_RESTART_CONTINUATION", None)
    boundary = os.environ.pop("ZAKCODE_RESTART_BOUNDARY", None)
    # No agent here, so a Stop hook's skill re-entry is delivered in the hook's own words, as the
    # REPL delivers it whenever it cannot compose the skill (ADR-0187).
    resume_turn = (
        _restart_kick(None, restarted=restarted, carried=carried, boundary=boundary)
        if carried
        else None
    )
    # ADR-0352: the served marker names this address, so a cockpit pane shows the chat.
    served_url = _served_url(host, port)
    fastapi_app = (
        create_app(
            settings=resolved_settings,
            on_run_end=_on_run_end,
            new_session=new_session,
            on_new_build=_on_new_build,
            resume_turn=resume_turn,
            served_url=served_url,
            exiting=_exiting,
        )
        if workspace is not None
        else create_app(
            on_run_end=_on_run_end,
            new_session=new_session,
            on_new_build=_on_new_build,
            resume_turn=resume_turn,
            served_url=served_url,
            exiting=_exiting,
        )
    )
    auth_note = " [auth: on]" if resolved_settings.auth_token else ""
    where = f" (mind workspace: {workspace})" if workspace is not None else ""
    cap = resolved_settings.run_max_duration
    bound_note = f" [run cap: {cap:.0f}s]" if cap is not None else ""
    console.print(
        f"[bold]Zak Code[/bold] {__version__} — serving on "
        f"http://{host}:{port}{where}{auth_note}{bound_note}"
    )
    if restarted is not None:
        console.print(f"[bold]Zak Code[/bold] restarted into build {restarted} (a zakcode update)")
    # The stdlib event loop, never uvicorn's "auto" (ADR-0197). "auto" picks uvloop wherever it is
    # installed, and `uvicorn[standard]` installs it on every non-Windows box. Under uvloop a
    # child's own ends of its stdin/stdout/stderr stay open at high descriptor numbers in every
    # descendant, whatever that descendant redirects, so a hook or a shell command that leaves
    # anything running — the framework's daemon, a `nohup ... &` — is never seen to finish: the
    # read waits out the whole timeout and the tree is then killed. Measured 2026-09-18: a
    # SessionStart hook that spawned a daemon took 95.0 s here and 0.7 s on the stdlib loop. The
    # CLI and the test suite already run on the stdlib loop; the served path now runs on it too.
    server = uvicorn.Server(uvicorn.Config(fastapi_app, host=host, port=port, loop="asyncio"))
    server_holder["server"] = server
    server.run()
    build = server_holder.get("restart")
    if build is None:
        return
    # ADR-0333: the server has shut down cleanly (sessions saved, nothing in flight). Replace
    # this process with one on the new build: same pid, so a supervisor sees no restart, and the
    # same arguments. The environment is kept but for what the .env files put in it, so the new
    # process reads them afresh; a change to the supervisor's own environment needs its restart.
    drop_dotenv_exports()
    os.environ["ZAKCODE_RESTARTED_INTO"] = build.installed or "new build"
    if build.continuation:
        os.environ["ZAKCODE_RESTART_CONTINUATION"] = build.continuation
        os.environ["ZAKCODE_RESTART_BOUNDARY"] = build.boundary or "stop-hook"
    with contextlib.suppress(Exception):  # costs only the hand-on of background tasks' jobs
        prepare_restart()
    sys.stdout.flush()
    sys.stderr.flush()
    args = _webapp_restart_args(sys.argv[1:])
    try:
        os.execv(sys.executable, _exec_argv([sys.executable, "-m", "zakcode", *args]))
    except OSError as exc:
        notice_error(console, "restart failed — the web app stopped on its old build", str(exc))
        raise typer.Exit(code=1) from exc


def _webapp_restart_args(argv: list[str]) -> list[str]:
    """``argv`` (this process's arguments, program name excluded) for the web app restarting into
    a new build (ADR-0333): every option kept, the launch's chat choice replaced by
    ``--no-new-session``, because a restart continues the chat it was serving."""
    kept = [arg for arg in argv if arg not in ("--new-session", "--no-new-session")]
    return [*kept, "--no-new-session"]


# Registered at the bottom so cockpit's lazy imports back into this module (banner
# helpers) always find a fully initialized package.
from zakcode.cli.cockpit import register_cockpit_commands  # noqa: E402
from zakcode.cli.throughput import register_throughput_command  # noqa: E402

register_cockpit_commands(app)
register_throughput_command(app)


#: Env var controlling the root log level configured by :func:`_configure_logging`.
# ``LOG_LEVEL_ENV`` lives in ``zakcode.cli.logsink`` and is re-exported here.
__all_logging__ = (LOG_LEVEL_ENV,)


def _configure_logging() -> None:
    """Configure stdlib logging so zakcode's own records reach the process stdout.

    Until this existed, zakcode configured NO stdlib logging ANYWHERE — zero
    ``basicConfig``/``dictConfig`` across ``src/zakcode``. Every ``logger.info`` in
    the tree therefore fell through to the root logger's last-resort handler, which
    emits at WARNING and to stderr, so INFO records were discarded outright. That
    silently hid the one record of the vessel-to-mind channel working
    (``perception-intake`` in the server, ``observation inbox: delivered
    perception`` in the agent loop): an operator tailing serve.log saw NEITHER a
    delivered perception NOR a dropped one. That is the worst possible shape for
    this channel specifically, because P4 makes every failure on it a SILENT DROP
    by design — so success and failure were indistinguishable from outside.

    stdout, not stderr: the deployment redirects stdout into serve.log, which is the
    file an operator actually tails.

    ``force=True`` because an import-time configurator in a dependency would
    otherwise leave this call a no-op with no error — the failure mode would be
    exactly the invisible one this function exists to remove.

    An unrecognised level falls back to INFO rather than raising: a typo in an env
    var must not stop the server from starting.
    """
    logging.basicConfig(
        level=log_level_from_env(),
        stream=sys.stdout,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )
    # Every record that reaches stdout passes the credential scrub (ADR-0186): httpx logs
    # the full URL of each request, and some providers carry the API key in its query.
    for handler in logging.getLogger().handlers:
        handler.addFilter(RedactingFilter())


def main() -> None:
    """Console-script entry point (see ``[project.scripts]`` in pyproject.toml)."""
    _configure_logging()
    app()


if __name__ == "__main__":
    main()
