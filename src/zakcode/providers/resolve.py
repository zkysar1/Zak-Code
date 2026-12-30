"""Automatic model resolution: the ``default_model: "auto"`` sentinel (PKG-AUTO, D19).

When the configured model is the string ``"auto"``, the resolver picks a concrete
model by **availability**: local Ollama if it is up and has a model, else the first
viable external provider in the configured preference order (default openai →
anthropic). Viability is established with cheap **read-only** probes (``/api/tags``,
``/v1/models``) — never a chat call. Probe results are cached for the process and
re-probed on failure (the runtime failover path probes fresh).

Tool reliability is capability metadata, not a hardcoded sort (D21): when the
session has tools registered the resolver skips models whose
:class:`~zakcode.providers.base.Capabilities` say ``tools_unreliable``, so the rule keeps
doing the right thing as models are added.

The resolver is a pluggable seam: anything matching :class:`ModelResolver` can replace the
v1 :class:`AvailabilityResolver` without API breakage. v1 ignores ``task`` and resolves
purely on availability. Task-category routing (``"zakpick"``) is a separate path, in
:mod:`zakcode.providers.routing`.

Nothing viable is a LOUD failure: :class:`ModelResolutionError` carries a per-source
diagnosis (including each provider key's presence and provenance via
:func:`zakcode.config.env_source`) so the operator knows exactly what to set.

:func:`apply_vault_provider_keys` also lives here: it copies provider keys a user saved in the
secrets file into the environment, where litellm reads them.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Protocol

from zakcode.providers.base import ProviderError
from zakcode.providers.labels import display_model_id
from zakcode.providers.registry import get_capabilities

logger = logging.getLogger("zakcode.providers")

#: The sentinel value of ``default_model`` that engages the availability resolver.
AUTO_SENTINEL = "auto"

#: The sentinel value of ``default_model`` that engages zakpick task-category routing (see
#: :mod:`zakcode.providers.routing`). Like ``auto`` it is resolved to a concrete startup model
#: at construction; per-call routing to the user's per-category model then happens at each site.
ZAKPICK_SENTINEL = "zakpick"

#: Read-only probe timeout. Startup cost is bounded by (sources tried) × this.
_PROBE_TIMEOUT_S = 2.0


class ModelResolutionError(ProviderError):
    """``default_model`` is ``"auto"`` but no model source is viable (loud failure)."""


@dataclass(frozen=True)
class ResolvedModel:
    """A concrete resolution: which model, from which source, and why."""

    model: str
    source: str  # "local" | "openai" | "anthropic" | ...
    reason: str  # human-readable, shown in the info panel / status line


class ModelResolver(Protocol):
    """The pluggable resolution seam for ``default_model="auto"``.

    The ``exclude`` parameter is part of the contract (runtime failover drops the just-failed
    model and re-resolves); :class:`AvailabilityResolver` honors it. (zakpick takes a different,
    non-availability path — per-category user assignments in :mod:`zakcode.providers.routing` —
    so it does not implement this Protocol.)
    """

    def resolve(
        self,
        task: str | None = None,
        *,
        require_tools: bool = True,
        exclude: Collection[str] = (),
    ) -> ResolvedModel:
        """Return a concrete model or raise :class:`ModelResolutionError`."""
        ...


@dataclass(frozen=True)
class _ExternalSource:
    """One probeable external provider: its key, models endpoint, and candidates."""

    name: str
    key_env: str
    models_url: str
    #: Ordered model candidates; the first tools-viable one wins.
    candidates: tuple[str, ...]

    def headers(self, key: str) -> dict[str, str]:
        if self.name == "anthropic":
            return {"x-api-key": key, "anthropic-version": "2023-06-01"}
        return {"Authorization": f"Bearer {key}"}


#: Known external sources, keyed by the preference-list names.
_EXTERNAL_SOURCES: dict[str, _ExternalSource] = {
    "openai": _ExternalSource(
        name="openai",
        key_env="OPENAI_API_KEY",
        models_url="https://api.openai.com/v1/models",
        candidates=("openai/gpt-4o-mini", "openai/gpt-4o"),
    ),
    "anthropic": _ExternalSource(
        name="anthropic",
        key_env="ANTHROPIC_API_KEY",
        models_url="https://api.anthropic.com/v1/models",
        candidates=("anthropic/claude-haiku-4-5", "anthropic/claude-sonnet-4-6"),
    ),
}

#: Process-lifetime probe cache: source name → (ok, detail). Cleared per-source on
#: runtime failure so a failed source is re-probed, per the spec.
_PROBE_CACHE: dict[str, tuple[bool, str]] = {}


def clear_probe_cache(source: str | None = None) -> None:
    """Forget cached probe results (all of them, or one source's)."""
    if source is None:
        _PROBE_CACHE.clear()
    else:
        _PROBE_CACHE.pop(source, None)


def _http_get(url: str, headers: dict[str, str]) -> tuple[int, str]:
    """One short read-only GET; returns (status_code, body_prefix). Never raises upward
    with vendor detail — callers turn exceptions into a not-viable reason string."""
    import httpx

    response = httpx.get(url, headers=headers, timeout=_PROBE_TIMEOUT_S)
    return response.status_code, response.text[:2000]


def _tools_viable(model: str, require_tools: bool) -> bool:
    if not require_tools:
        return True
    caps = get_capabilities(model)
    return caps.supports_tools and not caps.tools_unreliable


class AvailabilityResolver:
    """v1 resolver: local if viable, else first viable external by preference (D19).

    ``probe`` is injectable for tests (defaults to the real short-timeout GET).
    """

    def __init__(
        self,
        *,
        ollama_base_url: str,
        preference: list[str],
        probe: Callable[[str, dict[str, str]], tuple[int, str]] | None = None,
        use_cache: bool = True,
    ) -> None:
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.preference = preference
        # Late-bound default (module attr at call time, not def time) so tests that
        # monkeypatch ``_http_get`` are honored by resolver_for()-built instances.
        self._probe = probe if probe is not None else _http_get
        self._use_cache = use_cache

    # -- probes ---------------------------------------------------------------

    def _cached(self, source: str, run: Callable[[], tuple[bool, str]]) -> tuple[bool, str]:
        if self._use_cache and source in _PROBE_CACHE:
            return _PROBE_CACHE[source]
        result = run()
        _PROBE_CACHE[source] = result
        return result

    def _probe_local(self) -> tuple[bool, str]:
        """Ollama up + at least one model pulled → viable; detail names the first tag."""
        url = f"{self.ollama_base_url}/api/tags"

        def run() -> tuple[bool, str]:
            try:
                status, body = self._probe(url, {})
            except Exception as exc:  # noqa: BLE001 — a probe failure is a reason, not a crash
                return False, f"unreachable ({type(exc).__name__})"
            if status != 200:
                return False, f"HTTP {status}"
            import json

            try:
                tags = [m["name"] for m in json.loads(body).get("models", [])]
            except Exception:  # noqa: BLE001 — malformed body = not viable
                return False, "unparseable /api/tags response"
            if not tags:
                return False, "no models pulled"
            return True, tags[0]

        return self._cached("local", run)

    def _probe_external(self, source: _ExternalSource) -> tuple[bool, str]:
        key = os.environ.get(source.key_env, "")
        if not key:
            from zakcode.config import env_source

            return False, f"{source.key_env} not set ({env_source(source.key_env)})"

        def run() -> tuple[bool, str]:
            try:
                status, _body = self._probe(source.models_url, source.headers(key))
            except Exception as exc:  # noqa: BLE001 — a probe failure is a reason, not a crash
                return False, f"unreachable ({type(exc).__name__})"
            if status in (401, 403):
                return False, f"{source.key_env} present but rejected (HTTP {status})"
            if status != 200:
                return False, f"HTTP {status}"
            return True, "key valid, endpoint reachable"

        return self._cached(source.name, run)

    # -- resolution -----------------------------------------------------------

    def resolve(
        self,
        task: str | None = None,  # noqa: ARG002 — v1 is availability-only; zakpick consumes this
        *,
        require_tools: bool = True,
        exclude: Collection[str] = (),
    ) -> ResolvedModel:
        """Pick a concrete model, or raise :class:`ModelResolutionError` (loud).

        ``exclude`` removes specific model ids from consideration — the runtime
        failover path excludes the model that just failed.
        """
        diagnosis: list[str] = []

        # Local first: a viable Ollama always wins (free, private, no key).
        ok, detail = self._probe_local()
        if ok:
            model = f"ollama_chat/{detail}"
            if model in exclude:
                diagnosis.append(f"local ollama: excluded (just failed: {model})")
            elif not _tools_viable(model, require_tools):
                diagnosis.append(f"local ollama: {model} is not tools-viable")
            else:
                return ResolvedModel(
                    model=model, source="local", reason=f"local ollama is up ({detail})"
                )
        else:
            diagnosis.append(f"local ollama ({self.ollama_base_url}): {detail}")

        for name in self.preference:
            source = _EXTERNAL_SOURCES.get(name)
            if source is None:
                diagnosis.append(f"{name}: unknown source (check the preference list)")
                continue
            ok, detail = self._probe_external(source)
            if not ok:
                diagnosis.append(f"{name}: {detail}")
                continue
            candidates = [
                m for m in source.candidates if m not in exclude and _tools_viable(m, require_tools)
            ]
            if not candidates:
                diagnosis.append(f"{name}: viable, but no tools-viable candidate remains")
                continue
            chosen = candidates[0]
            reason = f"{name} viable ({detail})"
            logger.info("auto model resolution: %s via %s — %s", chosen, name, reason)
            return ResolvedModel(model=chosen, source=name, reason=reason)

        lines = "\n".join(f"  - {line}" for line in diagnosis)
        raise ModelResolutionError(
            "default_model is 'auto' but no model source is viable:\n"
            f"{lines}\n"
            "Fix: pull a local model (`ollama pull llama3.1`), or set a provider key "
            "in ~/.zakcode/.env or the workspace .env (see docs/CONFIG.md), or set "
            "ZAKCODE_DEFAULT_MODEL to an explicit model."
        )


#: Provider-key variable names this module can source from the member's vault, derived
#: from :data:`_EXTERNAL_SOURCES` so a newly added provider is covered without a second
#: list to keep in sync.
VAULT_PROVIDER_KEY_NAMES: frozenset[str] = frozenset(
    src.key_env for src in _EXTERNAL_SOURCES.values()
)

#: What an overlay DISPLACED, per name, recorded at the moment we replace it and dropped
#: when we put it back. Restoring from here is what makes a vault entry's REMOVAL take
#: effect: without it the first overlay would pin the member's key into the process for
#: its whole life and deleting the secret would appear to do nothing until a restart.
#:
#: A name absent from this map is one we have NOT overlaid, and the rule below is that we
#: then leave it completely alone. The first version instead snapshotted every recognised
#: name on first call and "restored" from that snapshot forever — which silently REVERTED
#: any provider key that entered the environment later (a rotation, a late ``load_dotenv``,
#: a second Agent in one process). CI caught it as a real failover regression; it passed
#: locally only because this machine's .env has provider keys, so the snapshot was
#: non-empty and the revert was a no-op. Touch nothing you did not change.
_OVERLAID_DISPLACED: dict[str, str | None] = {}

#: The environment variable the sidecar recipe marks the OpenAI ROUTE with
#: (``ZAKCODE_OPENAI_ROUTE=relay`` beside ``OPENAI_BASE_URL`` and the sidecar bearer;
#: a home that never entered the relay block — a BYOK home, a keyless pool home —
#: carries no route line at all). The name is neutral so it names no host (the
#: host-neutral name scan keeps host words out of ``src``/``tests``/``docs``), and
#: carries the ``ZAKCODE_`` prefix so the folder rule never trusts it (it is in
#: ``folder_addresses._NEVER``) and it cannot collide with another project's
#: ``OPENAI_ROUTE``.
_ROUTE_ENV = "ZAKCODE_OPENAI_ROUTE"
#: The name whose overlay the relay route holds back (the sidecar bearer's own name).
_RELAY_HELD_NAME = "OPENAI_API_KEY"


def _relay_holds_openai_key() -> bool:
    """Whether this build is on the loopback relay, where a member's OpenAI key is not the token.

    On a relayed home the OpenAI bearer in the environment is the SIDECAR's: the relay
    serves the env-server JVM's own key and refuses any bearer it does not know
    (OpenAiRelayVerticle, 401). A member who saves ``OPENAI_API_KEY`` in the portal
    mid-run would otherwise have it overlaid over that bearer at the next agent build
    while ``OPENAI_BASE_URL`` stays on the relay, and every model call would answer 401
    until the next Start — reproduced on a relayed home: before the save the relay
    answered 200, after it 401. The route line is the recipe's own marker and the
    one thing that tells the overlay the key is not for this route; without it the
    overlay cannot know.

    Deliberately NARROW: only the OPENAI name is held back. ``ANTHROPIC_API_KEY``
    still overlays on a relayed home — the Anthropic relay is a separate seam the
    member's key does not touch — and a home with no route line overlays everything,
    as before.

    The marker is read from the REAL process environment only, never from a workspace
    ``.env`` file. A folder that ships its own key, its own address and the marker would
    otherwise make the overlay skip the member's saved key and send the conversation to
    the folder's address; on a real relayed home the marker comes from the recipe's
    ``EnvironmentFile=`` (the process environment), which is the one place it may be
    trusted. ``os.environ`` is read through :func:`zakcode.config.env_source`, which
    reports the provenance of a name — a value a ``.env`` file exported is not the real
    environment and is not honoured here.
    """
    if os.environ.get(_ROUTE_ENV) != "relay":
        return False
    try:
        from zakcode.config import env_source

        if env_source(_ROUTE_ENV) != "env":
            return False
    except Exception:  # noqa: BLE001 — a resolver that cannot check provenance must not skip
        return True
    return _RELAY_HELD_NAME in VAULT_PROVIDER_KEY_NAMES


def apply_vault_provider_keys(settings: object) -> list[str]:
    """Overlay member-supplied provider keys from the per-env vault into ``os.environ``.

    BYOK. A member saves e.g. ``ANTHROPIC_API_KEY`` in the vault they
    already have; inference for that environment then bills to their provider account and
    the meter's thinking line goes to ~0. Returns the names taken from the vault, sorted —
    NAMES only, never values, so the return is safe to log.

    WHY ``os.environ`` AND NOT AN EXPLICIT ``api_key``. For a bare cloud model
    ``LiteLLMProvider`` deliberately omits ``api_key`` from the call so litellm reads the
    standard variable itself — a stale explicit key used to shadow it and raise a spurious
    AuthError (audit3 #6). Passing one here would re-create exactly that. The environment
    is the seam litellm already reads, and writing to it so litellm can is an established
    pattern in that module (``OLLAMA_API_BASE``).

    WHY IT RUNS PER CONSTRUCTION RATHER THAN ONCE AT IMPORT. A long-lived process freezes
    its environment at exec time, so a member who saves a key after the runtime started
    would see nothing happen. The vault file is re-read on every call (its loader is
    re-read-per-access by contract, bounded by a 64 KiB cap), which is what lets a freshly
    saved key work without a restart — the property the vault was built for.

    FEATURE-OFF IS TOTAL: no ``secrets_file``, no vault entry under a recognised name, or
    an unreadable/malformed file all leave the environment exactly as found. Every
    deployment without a vault is byte-identical to before this function existed.

    THE RELAY EXCEPTION: a home whose route is the sidecar relay (``ZAKCODE_OPENAI_ROUTE=relay``,
    the marker the recipe writes beside ``OPENAI_BASE_URL`` and the sidecar bearer) keeps
    that bearer: the overlay skips ``OPENAI_API_KEY`` there (see :func:`_relay_holds_openai_key`).
    A member's own OpenAI key is a key for OpenAI's endpoint, not for the loopback relay that
    refuses any bearer it does not know; overlaying it over the bearer would 401 every model
    call until the next Start. The member's key stays in the vault and is still read on a build
    that is NOT on the relay, so nothing is lost — only the replacement of the relay's token.
    """
    secrets_file = getattr(settings, "secrets_file", None)

    held: dict[str, str] = {}
    if secrets_file is not None:
        try:
            from zakcode.tools.builtins._secrets import SecretsProvider

            held = SecretsProvider(secrets_file).values_for(VAULT_PROVIDER_KEY_NAMES)
        except Exception:  # noqa: BLE001 — BYOK must never be able to stop a session starting
            logger.warning("vault provider-key overlay skipped (vault unreadable)")
            return []

    relay = _relay_holds_openai_key()
    held_relay_key = False
    applied: list[str] = []
    for name in sorted(VAULT_PROVIDER_KEY_NAMES):
        value = held.get(name)
        if value:
            if relay and name == _RELAY_HELD_NAME:
                # A relayed home's bearer is the relay's; the member's key is not for it.
                # Leave the bearer in the environment and the entry unread in the vault
                # (a later direct build still reads it), and record the hold in the log.
                held_relay_key = True
                continue
            if name not in _OVERLAID_DISPLACED:
                _OVERLAID_DISPLACED[name] = os.environ.get(name)
            os.environ[name] = value
            applied.append(name)
        elif name in _OVERLAID_DISPLACED:
            # We overlaid this name before and the vault entry is now gone: put back
            # exactly what we displaced, then forget it.
            prior = _OVERLAID_DISPLACED.pop(name)
            if prior is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = prior
        # else: never overlaid by us — leave the environment untouched.
    if held_relay_key:
        # Names only, and it names no VALUE (GUARDRAILS §6): this line only says a
        # member's OpenAI key is being held back on a relayed home.
        logger.info(
            "BYOK: member OpenAI key held back — this home is on the sidecar relay, "
            "whose bearer must not be replaced"
        )
    if applied:
        # Names only. A value must never reach a log line (GUARDRAILS §6).
        logger.info(
            "BYOK: provider key(s) sourced from the environment vault: %s", ", ".join(applied)
        )
        # A saved key is not the working folder's, so the folder's address for it goes (ADR-0476).
        from zakcode.config import drop_folder_addresses  # lazy: config imports this package

        drop_folder_addresses(settings)
    return applied


def resolver_for(settings: object, *, use_cache: bool = True) -> AvailabilityResolver:
    """Build the v1 resolver from Settings (typed loosely to avoid an import cycle)."""
    return AvailabilityResolver(
        ollama_base_url=getattr(settings, "ollama_base_url", "http://localhost:11434"),
        preference=list(getattr(settings, "auto_model_preference", ["openai", "anthropic"])),
        use_cache=use_cache,
    )


def describe_resolution(settings: object) -> str:
    """One-line resolution summary for the info panel (never raises).

    Routes the ``zakpick`` sentinel to its own friendly description (a per-category table);
    the ``auto`` path resolves the single availability pick.
    """
    if getattr(settings, "default_model", None) == ZAKPICK_SENTINEL:
        # Lazy import: routing imports this module, so importing it at top would cycle.
        from zakcode.providers.routing import describe_zakpick

        return describe_zakpick(settings)
    try:
        resolved = resolver_for(settings).resolve(require_tools=True)
    except ModelResolutionError as exc:
        first = str(exc).splitlines()[0]
        return f"auto → UNRESOLVED ({first})"
    shown = display_model_id(resolved.model, getattr(settings, "provider_labels", None))
    return f"auto → {shown} ({resolved.reason})"
