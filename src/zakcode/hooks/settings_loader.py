"""Load hook specs from workspace ``settings.json`` files (PR-T5).

Discovery order:
1. ``<workspace>/.claude/settings.json``
2. ``<workspace>/.claude/settings.local.json`` (Claude Code's per-machine local overrides)
3. ``<workspace>/.zakcode/settings.json``

All are read; hooks from each are merged into a single list.

Event-name mapping: Claude Code's ``"Stop"`` event IS the ``TURN_END`` seam.
Unknown or unimplemented events (``StopFailure``, ``UserPromptExpansion``) are
skipped with a warning in the returned errors dict.

Security: every command string is scanned against ``DANGEROUS_PATTERNS`` before
registration. In autonomous mode a match is hard-denied (hook not registered);
in other modes the hook is registered with a warning.

TE-R1: every returned ``HookSpec`` carries ``drop_env`` populated with
:func:`~zakcode.secrets.provider_key_env_names`, so the generic shell runners
scrub provider keys from ALL workspace-sourced hooks — not just TURN_END.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from zakcode._subprocess import resolve_executable, split_command
from zakcode.file_questions import is_file
from zakcode.hooks import (
    DEFAULT_HOOK_TIMEOUT,
    HookEvent,
    HookManager,
    HookSpec,
    invalid_matcher,
)

logger = logging.getLogger("zakcode.hooks.settings_loader")

#: Claude Code settings.json event names -> HookEvent.  ``"Stop"`` maps to
#: ``TURN_END`` (the seam a host framework's turn-end hook targets).
#: Cross-repo: ``OnSkillSelected`` and ``ObservationReceived`` are Zak Code's own names, and the
#: framework's ``.zakcode/settings.json`` declares a hook under each.
_EVENT_MAP: dict[str, HookEvent] = {
    "PreToolUse": HookEvent.PRE_TOOL_USE,
    "PostToolUse": HookEvent.POST_TOOL_USE,
    "PreLLMCall": HookEvent.PRE_LLM_CALL,
    "SessionStart": HookEvent.SESSION_START,
    "SessionEnd": HookEvent.SESSION_END,
    "PreCompact": HookEvent.PRE_COMPACT,
    "OnSkillSelected": HookEvent.ON_SKILL_SELECTED,
    "Stop": HookEvent.TURN_END,
    "UserPromptSubmit": HookEvent.USER_PROMPT_SUBMIT,
    # Zak Code's own event (ADR-0270). Declared in .zakcode/settings.json, which Claude Code
    # never reads, so a Claude Code session never meets an event it does not know.
    "ObservationReceived": HookEvent.OBSERVATION_RECEIVED,
}

#: Real Claude Code events deferred FOR SCOPE — recognised and skipped with a warning (not silently
#: dropped), so a configured hook degrades loudly rather than vanishing. A robustness tail, not
#: loop-blockers — but NOT no-ops for a framework that uses them: StopFailure (fired on a
#: provider-error turn end; since ADR-0181 the ``Stop`` seam itself fires there, bounded, so a
#: framework's stop hook already sees a provider-failed turn end — StopFailure would add only the
#: past-the-cap breadcrumb) lets a framework leave a crash breadcrumb for the next session, and
#: UserPromptExpansion captures human-typed slash invocations (distinct from the model-path
#: ON_SKILL_SELECTED signal).
#:
#: UserPromptSubmit GRADUATED OUT of this set (ADR-0134): it now maps to
#: ``HookEvent.USER_PROMPT_SUBMIT`` and fires once at the user-message boundary, its returned
#: ``additionalContext`` folded into the turn as an ephemeral tail (injection only; exit-2
#: prompt-blocking is a documented follow-up). See ``HookManager.gather_user_prompt_context``.
_SKIP_EVENTS: set[str] = {"StopFailure", "UserPromptExpansion"}


def _split_command(cmd: str, project_dir: str | None = None) -> list[str]:
    """Split a shell command string into an argv array (platform-aware).

    ``argv[0]`` is resolved to a real executable path so a hook's ``bash <script>``
    spawns the actual Git Bash, not the Windows WSL app-exec stub (see ``resolve_executable``).
    *project_dir* is filled into ``$CLAUDE_PROJECT_DIR`` after the split (see ``split_command``).
    """
    argv = split_command(cmd, project_dir=project_dir)
    if argv:
        argv[0] = resolve_executable(argv[0])
    return argv


def _is_dangerous(command_str: str) -> str | None:
    """Return the reason *command_str* is catastrophic, else None.

    Delegates to the permission gate's shared scan (the DANGEROUS_PATTERNS regexes + the recursive
    root/home ``rm`` tokeniser) so the hook loader and the gate never drift.
    """
    from zakcode.permissions import scan_command_danger

    return scan_command_danger(command_str)


def _settings_candidates(workspace_root: Path) -> list[Path]:
    """The settings files hooks are read from, in read order."""
    return [
        workspace_root / ".claude" / "settings.json",
        # Per-machine local overrides (Claude Code's settings.local.json), read AFTER the shared
        # settings.json so its hooks add to the project's (non-hook config would override later).
        workspace_root / ".claude" / "settings.local.json",
        workspace_root / ".zakcode" / "settings.json",
    ]


def load_settings_hooks(
    workspace_root: Path,
    *,
    permission_mode: str = "ask",
) -> tuple[list[HookSpec], dict[str, str]]:
    """Load hook specs from workspace settings.json files.

    Args:
        workspace_root: The project workspace root.
        permission_mode: Current permission mode string (e.g. ``"autonomous"``,
            ``"ask"``).  In ``"autonomous"`` mode, dangerous commands are
            hard-denied rather than warned.

    Returns:
        ``(specs, errors)`` where *errors* maps ``"<event>/<index>"`` to a
        human-readable reason the spec was skipped or flagged.
    """
    specs: list[HookSpec] = []
    errors: dict[str, str] = {}

    # Lazy import so the module import is cheap when unused.
    from zakcode.secrets import provider_key_env_names

    scrub_names = provider_key_env_names()
    # Claude Code's $CLAUDE_PROJECT_DIR (the project root); hooks reference scripts through
    # it (e.g. `bash $CLAUDE_PROJECT_DIR/scripts/x.sh`). We run hook argv WITHOUT a
    # shell, so substitute it ourselves, in each argument after the split — forward-slash form so
    # Git Bash resolves the path.
    project_dir = workspace_root.as_posix()

    for settings_path in _settings_candidates(workspace_root):
        try:
            # Inside the guard: in a directory the process can no longer enter, is_file() itself
            # raises PermissionError. Outside it, that escaped the refresh a running turn makes
            # before every model call (ADR-0079) and ended the turn.
            if not is_file(settings_path):
                continue
            data = json.loads(settings_path.read_text(encoding="utf-8"))
        # A file that is not UTF-8 is unreadable the same way broken JSON is, so it is reported
        # the same way. Raised, it stopped the agent from starting, and at a turn start it escaped
        # once after SettingsHooks.refresh had already advanced its signature, so it was never
        # reported (tests/test_settings_not_utf8.py, tests/test_settings_hooks_refresh.py).
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            errors[str(settings_path)] = f"parse error: {exc}"
            continue
        if not isinstance(data, dict):
            continue
        hooks_block = data.get("hooks")
        if not isinstance(hooks_block, dict):
            continue
        for event_name, entries in hooks_block.items():
            if event_name in _SKIP_EVENTS:
                errors[event_name] = f"event not implemented: {event_name}"
                continue
            hook_event = _EVENT_MAP.get(event_name)
            if hook_event is None:
                errors[event_name] = f"unknown event: {event_name}"
                continue
            if not isinstance(entries, list):
                continue
            for i, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    continue
                matcher = entry.get("matcher", "*")
                if not isinstance(matcher, str):
                    matcher = "*"
                # A tool gate whose matcher can never fire is reported instead of registered
                # dead (ADR-0267). Every other event ignores its matcher, so it is not judged.
                tool_event = hook_event in (HookEvent.PRE_TOOL_USE, HookEvent.POST_TOOL_USE)
                dead = invalid_matcher(matcher) if tool_event else None
                if dead:
                    errors[f"{event_name}/{i}"] = dead
                    continue
                inner_hooks = entry.get("hooks")
                if not isinstance(inner_hooks, list):
                    continue
                for j, hook_def in enumerate(inner_hooks):
                    if not isinstance(hook_def, dict):
                        continue
                    if hook_def.get("type") != "command":
                        continue
                    command_str = hook_def.get("command")
                    if not isinstance(command_str, str) or not command_str.strip():
                        continue
                    timeout = hook_def.get("timeout", DEFAULT_HOOK_TIMEOUT)
                    if not isinstance(timeout, (int, float)):
                        timeout = DEFAULT_HOOK_TIMEOUT

                    # Security gate: DANGEROUS_PATTERNS scan.
                    danger = _is_dangerous(command_str)
                    key = f"{event_name}/{i}/{j}"
                    if danger:
                        if permission_mode == "autonomous":
                            errors[key] = f"DENIED in autonomous mode: {danger}"
                            logger.warning(
                                "settings.json hook %s denied (autonomous): %s",
                                key,
                                danger,
                            )
                            continue  # Do not register.
                        else:
                            errors[key] = f"WARNING: {danger}"
                            logger.warning(
                                "settings.json hook %s: dangerous pattern (%s), "
                                "registering with warning",
                                key,
                                danger,
                            )
                            # Fall through to register with warning.

                    try:
                        argv = _split_command(command_str, project_dir)
                    except ValueError as exc:
                        errors[key] = f"command parse error: {exc}"
                        continue
                    if not argv:
                        continue

                    specs.append(
                        HookSpec(
                            event=hook_event,
                            command=argv,
                            matcher=matcher,
                            timeout=float(timeout),
                            drop_env=scrub_names,
                        )
                    )

    return specs, errors


def settings_hooks_signature(workspace_root: Path) -> tuple[tuple[str, int, int], ...]:
    """``(path, mtime_ns, size)`` for every candidate settings file that exists (ADR-0079).

    Three stats; the cheap change detector behind :class:`SettingsHooks`. A missing file
    contributes nothing, so deleting one changes the signature too.
    """
    sig: list[tuple[str, int, int]] = []
    for p in _settings_candidates(workspace_root):
        try:
            st = p.stat()
        except OSError:
            continue
        sig.append((str(p), st.st_mtime_ns, st.st_size))
    return tuple(sig)


class SettingsHooks:
    """The settings.json-sourced slice of a :class:`HookManager`'s shell hooks (ADR-0079).

    Owns the specs it loaded and the file signature they came from, so a later
    :meth:`refresh` can tell "nothing changed" (three stats) from "re-read and replace
    exactly my slice" without touching hooks registered programmatically.
    """

    def __init__(self, workspace_root: Path, *, permission_mode: str = "ask") -> None:
        self.workspace_root = Path(workspace_root)
        self.permission_mode = permission_mode
        self.specs: list[HookSpec] = []
        self.signature: tuple[tuple[str, int, int], ...] = ()

    def load(self) -> tuple[list[HookSpec], dict[str, str]]:
        """First read. Returns ``(specs, errors)`` exactly like :func:`load_settings_hooks`."""
        self.signature = settings_hooks_signature(self.workspace_root)
        specs, errors = load_settings_hooks(
            self.workspace_root, permission_mode=self.permission_mode
        )
        self.specs = specs
        return specs, errors

    def refresh(self, manager: HookManager) -> tuple[bool, dict[str, str]]:
        """Re-read when any settings file changed; replace this slice in ``manager``.

        Returns ``(changed, errors)``. A parse error keeps the previous specs in place
        (a bad edit must never strip a workspace's gates) but still advances the
        signature, so the broken file is reported once rather than re-parsed every turn.
        """
        sig = settings_hooks_signature(self.workspace_root)
        if sig == self.signature:
            return False, {}
        self.signature = sig
        specs, errors = load_settings_hooks(
            self.workspace_root, permission_mode=self.permission_mode
        )
        if any(err.startswith("parse error") for err in errors.values()):
            return False, errors
        old = self.specs
        manager.shell_hooks[:] = [
            h for h in manager.shell_hooks if not any(h is o for o in old)
        ] + specs
        self.specs = specs
        return True, errors
