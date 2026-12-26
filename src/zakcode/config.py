"""Runtime configuration for Zak Code.

Values are resolved (highest precedence first) from explicit overrides, environment
variables prefixed ``ZAKCODE_``, the workspace ``.env`` file, the per-user
``~/.zakcode/.env``, then defaults.

Provider API keys are intentionally **not** modeled here: litellm reads them from their
standard environment variables (e.g. ``OPENAI_API_KEY``, ``GROQ_API_KEY``). This keeps
secrets out of our config surface — see ``docs/GUARDRAILS.md``. So that a key placed in
the project ``.env`` actually reaches litellm, :func:`load_settings` first exports the
local ``.env`` into the process environment (existing variables always win) — without
that step pydantic-settings would extract only the ``ZAKCODE_*`` entries and silently
ignore provider keys in the file.

Note: the primary model field is named ``default_model`` (not ``model``) because
pydantic reserves the bare name ``model``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Collection
from enum import IntEnum
from pathlib import Path
from typing import Annotated, Any, Literal

from dotenv import dotenv_values, load_dotenv
from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from zakcode.folder_addresses import (
    FOLDER,
    folder_values_from_file,
    ignored_addresses,
    is_address_or_key,
    on_the_way_names,
    say_ignored,
)
from zakcode.providers.routing import (
    ZAKPICK_CATEGORIES,
    ZakpickModel,
    normalise_reasoning_effort,
)


class PermissionTier(IntEnum):
    """Ordered privilege levels a tool can require.

    Higher value = more dangerous. Ordering matters: a tool is authorized when the active
    permission level satisfies (>=) the tool's required tier. A tool only states its tier
    here; :class:`zakcode.permissions.PermissionPolicy` enforces it.
    """

    READ_ONLY = 0
    WORKSPACE_WRITE = 1
    DANGER_FULL_ACCESS = 2


class Settings(BaseSettings):
    """Typed configuration for the Zak Code core engine."""

    model_config = SettingsConfigDict(
        env_prefix="ZAKCODE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Model / provider (vendor-agnostic via litellm) ──────────────────────
    # ``"auto"`` engages the availability resolver (PKG-AUTO): local Ollama if up,
    # else the first viable external per ``auto_model_preference`` — see
    # ``zakcode.providers.resolve``. The out-of-the-box default is an explicit local model.
    default_model: str = Field(
        default="ollama_chat/llama3.1",
        description=(
            "Primary litellm model string (e.g. 'ollama_chat/llama3.1', 'openai/gpt-4o'), "
            "'auto' to resolve by availability at startup, or 'zakpick' to route each prompt to "
            "the model you assigned to its task category (see 'zakpick_models' and "
            "zakcode.providers.routing)."
        ),
    )
    fallback_model: str | None = Field(
        default=None,
        description=(
            "Optional model to switch to when the primary call errors. With "
            "default_model='auto' this is the EXPLICIT override of the auto chain: "
            "runtime failover uses it (once per turn) before re-running auto resolution."
        ),
    )
    # The context window is a fact about a MODEL, so it lives with the model: this field
    # for a concrete default_model the capability registry does not know, and
    # ``ZakpickModel.context_window`` per category under zakpick. There is deliberately no
    # default anywhere — an unknown window refuses to run (ADR-0066): a guessed 8,192 once
    # sized every window-keyed limit for a 131k pod and cut every skill body to 6 KB.
    context_window: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Context window (tokens) of default_model when it is a concrete model the "
            "capability registry does not know (self-hosted aliases). Under zakpick each "
            "category's entry carries its own context_window instead. A model with no known "
            "window refuses to run; the startup error names the value the server declares."
        ),
    )
    # External-provider order the 'auto' resolver tries after local (D19). Names map to
    # known sources in zakcode.providers.resolve. Comma/space/JSON list from the env.
    auto_model_preference: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["openai", "anthropic"],
        description="External provider order for default_model='auto' (after local).",
    )
    # Optional per-ROLE model overrides so a mind can route cheap/local models to cheap roles
    # and reserve the capable model for generation (the "three specialized models" pattern).
    # Recognized keys: 'planner' (the plan sub-agent), 'subagent' (other sub-agents) and
    # 'summarizer' (compaction). 'judge' is accepted too, and the start-up checks look at the model
    # it names, but no call goes to it: the quality engine's judges run on the loop's own model
    # (``AgentLoop._judge_provider``). The main agent loop (the generator) always uses
    # default_model.
    # Empty (default) = every role uses default_model. From an env var: a JSON object, e.g.
    # ZAKCODE_MODEL_ROLES={"planner":"ollama_chat/qwen2.5:3b"} (JSON is the only env form).
    model_roles: dict[str, str] = Field(
        default_factory=dict,
        description="Per-role model overrides (keys: planner | subagent | summarizer | judge).",
    )
    # ── Quality engine (increment 6) — wire the small-model fan-out engine into the loop. The
    # quality gate and best-of-N are off by default; the finished-plan review below is on. Each
    # seam is bounded (best_of_attempts and the per-turn budget), fail-safe, and judges on the
    # loop's own model.
    # ADR-0117: fresh eyes on a finished plan. When the plan the model authored completes and the
    # turn tries to finish, the independent critic reads the request against the answer and the
    # plan record; a flagged gap is seeded as a plan step the plan gate then holds the turn for.
    # One cheap judge call per plan-completing turn; never on anchor-only boards or /skill turns,
    # nor after an operator-only command arrives mid-turn (ADR-0265).
    plan_review: bool = Field(
        default=True,
        description="Fresh-eyes review when a plan completes: an independent critic reads the "
        "request against the answer and the plan record; a flagged gap becomes a plan step.",
    )
    quality_gate: bool = Field(
        default=False,
        description="Seam A: after the verifier passes, score the result and refine if it falls "
        "short — runs ALONGSIDE the binary completion critic. Off = today's behavior.",
    )
    quality_gate_threshold: float = Field(
        default=0.8, ge=0.0, le=1.0, description="Seam A ship threshold (overall rubric score)."
    )
    quality_gate_dimensions: dict[str, str] | None = Field(
        default=None,
        description="Seam A rubric (dim -> what to assess); None = a built-in code rubric.",
    )
    best_of_attempts: int = Field(
        default=1,
        ge=1,
        description="Seam B: N attempts at a stalled step to select among (1 = off).",
    )
    # Per-CATEGORY model assignments for ``default_model="zakpick"`` (inert otherwise) — the
    # zakpick interface. Each value is a {model, source} pair (source defaults to "openai"); the
    # user parks a model on each task category (keys: quick_code | deep_code | summarize | plan |
    # delegate | classify). Unset categories use the built-in Anthropic defaults (see
    # ``zakcode.providers.routing.DEFAULT_CATEGORY_MODELS``), so zakpick works out of the box.
    # Zak Code never picks a model the user didn't assign and owns no local/cloud tradeoff — a
    # slow local model is slow; a failing cloud model uses ``fallback_model`` like any other.
    # From an env var: a JSON object, e.g.
    # ZAKCODE_ZAKPICK_MODELS={"deep_code":{"model":"qwen3:32b","source":"local"}}.
    zakpick_models: dict[str, ZakpickModel] = Field(
        default_factory=dict,
        description=(
            "Per-category model assignments for default_model='zakpick' (JSON; keys "
            "quick_code | deep_code | summarize | plan | delegate | classify; each value "
            "{model, source, thinking?, reasoning_effort?, context_window?, prompt_caching?}, "
            "source defaults to 'openai'). Unset categories use OpenAI defaults."
        ),
    )
    # None (the default) sends NO temperature, so every backend runs at its own intended
    # default (Gemini 1.0, Claude 1.0, llama.cpp ~0.8). The old harness-wide 0.0 default
    # was fake-determinism inherited from local-model habits — and Google explicitly warns
    # that Gemini 2.5+ below temperature 1.0 falls into repetition loops, which is exactly
    # what a field deployment hit (2026-08-26, ADR-0018). Set a value only when you truly
    # need one; it is then sent verbatim to every model.
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    # Reasoning DEPTH for a reasoning model whose backend takes a level (ADR-0182): litellm's
    # ``reasoning_effort`` — none / minimal / low / medium / high / xhigh — which litellm maps
    # per backend (a thinkingLevel on Gemini 3+, a thinkingBudget on Gemini 2.5, OpenAI's own
    # reasoning_effort on the gpt-5 family, a thinking budget on Claude, ``think`` on Ollama).
    # Unset (the default) sends nothing, so every model runs at its own default depth. Sent
    # ONLY where litellm flags the model reasoning-capable; against any other model it is
    # inert — never a 400 — and the provider logs once that it is not sent. A per-category
    # ``zakpick_models[...].reasoning_effort`` overrides this for that category.
    #
    # A DEPTH, not the on/off switch: a category's ``thinking: false`` (and the loop's
    # reasoning-overflow retry, ADR-0056, which switches thinking off for one request) wins
    # over it for that request. A self-hosted OpenAI-compatible server (ZAKCODE_API_BASE)
    # does not take this knob — litellm's generic path drops it before the request — so there
    # the server's own body form goes in ``extra_body`` (llama.cpp serving gpt-oss:
    # {"chat_template_kwargs": {"reasoning_effort": "high"}}).
    #
    # Field origin: a Vertex/Gemini 3 deployment asked how to raise reasoning and no
    # configurable path existed (2026-09-16) — the level is litellm's real Gemini knob.
    reasoning_effort: str | None = Field(
        default=None,
        description=(
            "Reasoning depth for reasoning models (litellm reasoning_effort): none | minimal | "
            "low | medium | high | xhigh. Unset = the model's own default. Sent only where "
            "litellm flags the model reasoning-capable; inert elsewhere."
        ),
    )
    # Omit the session id from the system prompt's Environment block. Default OFF: ADR-0072 put
    # the id there deliberately, so a model asked "which session are you?" can answer.
    # Turn it ON for REPRODUCIBLE runs. Measured 2026-09-12 (ADR-0157): with temperature pinned
    # to 0 and a stable workspace -- which is every real user, who runs in their project dir --
    # runs still diverged, 3 of 9 producing different output bytes, and the fresh uuid4 session id
    # in this block was the only remaining varying input. Pin both and 12 of 12 runs across four
    # batches were byte-identical, including under concurrent server load.
    # This does NOT change the session's real id: persistence, resume and hook payloads keep the
    # uuid4. Only the PROMPT stops carrying it, so nothing keyed by session id is affected.
    stable_prompt_identity: bool = Field(default=False)
    # How tools are offered to the model. ``auto`` (default) uses native
    # function-calling when the model supports it and transparently falls back to a
    # text protocol when it does not (so tool-less local models still work). In
    # ``auto``, Ollama models (``ollama``/``ollama_chat``) are routed to the text
    # protocol regardless, because their native tool path is unreliable via litellm
    # (it returns empty responses for common local models like qwen2.5:3b); use
    # ``native`` to force native there. ``native`` forces native only; ``text`` forces
    # the text protocol for any backend. See ``zakcode.providers.text_tools`` and
    # ``zakcode._resolve_tool_calling_mode``.
    tool_calling_mode: str = Field(
        default="auto",
        description="How tools reach the model: auto | native | text.",
    )
    # NOTE (autonomous-by-design): the small-model reliability scaffolding is NOT
    # configurable — there is one way of doing things, and the agent steers itself:
    #   * write-grounding (read a written file back) is always on (no-ops without a write);
    #   * the verify-before-finish "Recipe Cursor" gate self-arms when the model writes a
    #     runnable script this turn, always extracts a stated expected-output literal
    #     (high-precision), and lets the harness run the file to verify it whenever that run
    #     would auto-allow without a prompt;
    #   * one tool call per turn is always enforced on the text protocol.
    # These were once Settings flags (verify_writes / recipe_mode / recipe_attempt_cap /
    # recipe_acceptance_compare / recipe_harness_run / single_tool_per_turn); they were
    # removed in favor of observed-signal autonomy. ``tool_calling_mode`` is kept because
    # ``auto`` already self-resolves by provider; native/text remain a debug override.

    # ── Local (Ollama) ──────────────────────────────────────────────────────
    ollama_base_url: str = Field(default="http://localhost:11434")

    # ── Generic endpoint override (any OpenAI-compatible server) ─────────────
    # Lets you point at a local llama.cpp / llama-cpp-python / vLLM / LM Studio server
    # (or any OpenAI-compatible gateway) by config alone — e.g. set
    # ZAKCODE_DEFAULT_MODEL=openai/qwen2.5-coder and ZAKCODE_API_BASE=http://127.0.0.1:8000/v1.
    # When unset, the provider derives a base only for Ollama (from ollama_base_url).
    api_base: str | None = Field(
        default=None,
        description="Override the provider endpoint URL (any OpenAI-compatible server).",
    )
    # Many local servers ignore the key but litellm's openai route still requires one to be
    # present; this is a non-secret placeholder knob, not a vault. Real cloud keys still come
    # from the standard env vars (e.g. OPENAI_API_KEY) — see the module docstring.
    #
    # ``exclude=True`` keeps this field out of every ``model_dump()`` (e.g. the server's
    # ``GET /config``) so it can never leak by serialization, while attribute access
    # (``settings.api_key``, used by the provider) still works. CONVENTION: any future
    # secret-bearing Settings field MUST set ``exclude=True`` for the same reason.
    api_key: str | None = Field(
        default=None,
        exclude=True,
        description="Optional API key to pass through (e.g. a dummy for a local server).",
    )

    # ── Extra request body (server-specific knobs) ───────────────────────────
    # Merged verbatim into every completion request as litellm's ``extra_body``, which the
    # OpenAI-compatible path forwards into the JSON body. This is the escape hatch for
    # features a self-hosted server supports but litellm has no first-class parameter for —
    # notably llama.cpp's thinking controls.
    #
    # Verified against llama.cpp on 2026-08-17 (Qwen3.8-27B, "what is 17 times 23"):
    #   {"chat_template_kwargs": {"enable_thinking": false}}
    #     -> reasoning_content empty, completion_tokens 36 -> 4, same correct answer.
    # Thinking tokens are billed against ``max_tokens``, so turning it off on bounded
    # categories (classify / summarize) is a large latency win, and leaving it on for
    # deep_code is what it is for. Per-category control is ``ZakpickModel.thinking``;
    # this field is the global default and the general-purpose knob.
    #
    # From an env var: a JSON object, e.g.
    # ZAKCODE_EXTRA_BODY={"chat_template_kwargs":{"enable_thinking":false}}
    extra_body: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Extra JSON merged into every completion request body (litellm extra_body). "
            'For llama.cpp thinking control: {"chat_template_kwargs":{"enable_thinking":false}}.'
        ),
    )
    # ADR-0366: the compaction summarizer's thinking, on a route the switch reaches as written (a
    # self-hosted OpenAI-compatible server). Unset (the default), every summarizer ask goes with
    # thinking off, under a cap its word budget sets, unless the route's body sets the switch (this
    # ``extra_body``, a zakpick category's ``thinking``) or ``model_roles`` names the summarizer:
    # those are asked as configured. ``false`` turns thinking off for the summarizer even where
    # ``extra_body`` turns it on for every other call; ``true`` asks the summarizer as configured.
    summarizer_thinking: bool | None = Field(
        default=None,
        description=(
            "The compaction summarizer's thinking on a self-hosted route (ADR-0366): unset = off "
            "unless the route's body or model_roles decides it; false = off; true = as configured."
        ),
    )

    # Display-only names for provider tokens (ADR-0314). The token of ``openai/<alias>`` is
    # litellm's OpenAI-compatible protocol, not the vendor, so through a gateway "openai" names
    # nothing a person cares about. A label replaces the token in text built for a person (the
    # info and /model rows, the banner, /cost, the grey call rows, the route status and the
    # provider's notices) and nowhere else: the wire, the config, the session, trace and
    # transcript JSON, the log file and the server's API keep the token. Empty (the default)
    # leaves every line as it was.
    #
    # From an env var: a JSON object, e.g. ZAKCODE_PROVIDER_LABELS={"openai":"Gateway"}
    provider_labels: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Display-only names for provider tokens, shown where a person reads the provider "
            "(info, /model, the banner, call rows, the route status, notices), e.g. "
            '{"openai":"Gateway"}. Never changes what is sent or stored.'
        ),
    )

    # Sent verbatim as litellm's ``extra_headers`` on every completion request.
    #
    # The motivating case is per-instance attribution on a self-hosted pod, and the
    # placeholders are what make it work at fleet scale: a value may contain ``{hostname}``
    # and ``{pid}``, expanded per process. Without them, distinguishing N terminals would
    # need N distinct config values — a provisioning step before every launch, which nobody
    # performs, so every terminal ends up sharing one label and the attribution collapses
    # back into a single indistinguishable row. With them, ONE config line gives every
    # terminal a distinct identity:
    #   ZAKCODE_EXTRA_HEADERS={"X-ZDS-Instance":"{hostname}-{pid}"}
    # An unknown ``{placeholder}`` is left untouched rather than raising, since a header
    # value is not a format string by contract and a stray brace must not break inference.
    extra_headers: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Extra HTTP headers on every completion request (litellm extra_headers). "
            "Values may use {hostname} and {pid}, expanded per process — one config line "
            'gives every terminal a distinct id: {"X-ZDS-Instance":"{hostname}-{pid}"}.'
        ),
    )

    # Session-affinity routing key (``prompt_cache_key``, ADR-0257): a body field sent to an
    # OpenAI-compatible destination so the endpoint can keep a conversation on the engine
    # that holds its cached prefix. A destination that refuses the field BY NAME is already
    # handled: the refusal is read, the field is dropped for the session and the call is
    # re-issued once (ADR-0181, ADR-0285). This switch is for an operator who knows a gateway
    # refuses it, or whose gateway refuses it WITHOUT naming it, and who does not want the
    # first call of every session to fail. It replaces a local edit of the source, which
    # makes ``zakcode update`` refuse the checkout. Default True: affinity routing on a
    # self-hosted pod depends on it.
    send_prompt_cache_key: bool = Field(
        default=True,
        description=(
            "Send the session-affinity key (prompt_cache_key) to an OpenAI-compatible "
            "endpoint (ZAKCODE_SEND_PROMPT_CACHE_KEY=false to stop). Turn it off for a "
            "gateway whose route refuses the field."
        ),
    )

    # Prompt caching for a route that does not announce itself (ADR-0298). A cache breakpoint
    # (``cache_control``) is emitted only for a model whose NAME says it takes one, an
    # ``anthropic/`` or ``claude*`` string. A Claude behind an OpenAI-compatible gateway is
    # named by the gateway (``openai/Claude4.5``), so it never got one. This is the operator's
    # word that THIS route takes the marker. It is a switch, default off, and it is never
    # inferred from the alias: the same alias can be a model that rejects the marker, and the
    # name says nothing about the gateway. What it saves is unmeasured. The gateway reports
    # neither cache reads nor writes in a form we can tell apart, so no saving is promised.
    # Like ``context_window`` this is a fact about ONE route, so a ``zakpick`` category carries
    # its own (ZakpickModel.prompt_caching); this field is the default model's.
    prompt_caching: bool = Field(
        default=False,
        description=(
            "Send a prompt-cache breakpoint (cache_control) to the default model's route "
            "(ZAKCODE_PROMPT_CACHING=true). Off by default and never inferred from the model "
            "name: set it for a Claude served by an OpenAI-compatible gateway. A zakpick "
            "category sets its own with prompt_caching in its entry."
        ),
    )

    # The conversation's cache breakpoint (ADR-0385). A route that is Anthropic by name caches
    # only what a request marks, and until ADR-0385 the one mark was on the system prompt's
    # stable block: every call re-sent the whole conversation at the full input price. One more
    # mark now rides the last assistant or tool message, so a call reads what the call before
    # it wrote. On by default, because the uncached conversation was most of the cost of a
    # long session; this is the way back to the request as it was, with no build to wait for.
    cache_conversation: bool = Field(
        default=True,
        description=(
            "On a route that is Anthropic by name, mark the conversation for the prompt cache "
            "as well as the system prompt's stable block, so each call reads what the call "
            "before it wrote (ZAKCODE_CACHE_CONVERSATION=false to stop). No effect on any "
            "other route."
        ),
    )

    # The Anthropic credit pool (ADR-0323): several accounts, drained in rank order, one per
    # session, for a run with nothing in front of it that holds the keys (a fleet box, a local
    # run, CI). Off unless set, and never inferred from the model name or from a key being
    # present: moving a session between accounts costs its prompt cache, so the operator opts in.
    anthropic_pool: bool = Field(
        default=False,
        description=(
            "Route claude-sonnet-5-5 and claude-haiku-5-5 through the Anthropic credit pool "
            "(ZAKCODE_ANTHROPIC_POOL=true): each session takes the lowest-ranked account that "
            "serves this run's use and has a key in ANTHROPIC_ACCT_<slot>_API_KEY, keeps it, "
            "and a credit refusal moves it to the next account once. Off by default."
        ),
    )
    anthropic_pool_use: str = Field(
        default="dev",
        description=(
            "What this run is, for choosing accounts (ZAKCODE_ANTHROPIC_POOL_USE): dev, test, "
            "demo or prod. An account serves only the uses its registry entry lists; a "
            "card-billed one also needs a monthly cap there, checked against the month's spend "
            "when a session is seated, and only while the ledger can vouch for that spend "
            "(docs/CONFIG.md). The hard bound is a spend limit on that account at the "
            "provider, which nothing here sets: set one before a prod run uses the pool."
        ),
    )
    anthropic_pool_registry: Path | None = Field(
        default=None,
        description=(
            "The pool's registry file (ZAKCODE_ANTHROPIC_POOL_REGISTRY). Unset uses the registry "
            "shipped beside the pool module, a copy of the shared one."
        ),
    )
    anthropic_pool_ledger_dir: Path | None = Field(
        default=None,
        description=(
            "Where the pool writes one row per call (ZAKCODE_ANTHROPIC_POOL_LEDGER_DIR). Naming "
            "it is the operator's word that every run on these keys writes there. Unset uses "
            "anthropic-pool/ under the zakcode home, which no other user's run shares, and a "
            "card-billed account is not seated from it. A named directory must hold the file "
            "anthropic-pool-ledger.marker, made once on the share: without it no row is written "
            "there and a card-billed account is not seated. The pool makes only the default "
            "directory, never a named one or its marker."
        ),
    )

    # ── Cost guarantee: never touch a metered API ────────────────────────────
    # For running MANY agents against self-hosted hardware, where a silent failover to a paid
    # provider is the thing you cannot allow. When true, every call is checked and a metered
    # destination is REFUSED (LocalOnlyViolation) rather than degraded to — the one switch that
    # must never fail open, because overspending is irreversible and unbilling is not a thing.
    #
    # "Local" means no metered third-party API is billed, NOT "on this machine": an
    # ``ollama_chat/*`` model, or any generic-OpenAI model whose ``api_base`` points at your own
    # inference server, both qualify. A named cloud prefix (``groq/``, ``anthropic/``) never
    # does — by the allowlist in ``providers/endpoints``, ``api_base`` cannot redirect those.
    #
    # Enforced in TWO places on purpose (anticipation gates warn, application gates
    # guarantee): ``Agent._assert_local_only`` checks the whole config at startup so a
    # misconfiguration fails early with every offender named, and
    # ``LiteLLMProvider._build_kwargs`` refuses at the call itself so no unenumerated route
    # (runtime failover, auto-resolution, a zakpick category, a sub-agent) can slip past.
    # Default False, so nothing that works today starts refusing.
    local_only: bool = Field(
        default=False,
        description=(
            "Refuse any model call that would reach a metered API (ZAKCODE_LOCAL_ONLY=true). "
            "No fallback_model, auto-resolution, or runtime failover can reach a paid provider. "
            "Local = ollama_chat/* or a generic-OpenAI model served via api_base. NOTE: the "
            "check is by MODEL PREFIX, so an api_base pointing at a GATEWAY that fans out to "
            "metered providers is trusted unless you set local_api_bases."
        ),
    )

    # The allowlist that makes local_only a real guarantee rather than a prefix check.
    # EMPTY (default) = trust any api_base, i.e. today's behavior — nothing that works now
    # starts refusing. Set it and an api_base outside the list is treated as METERED.
    # Why it is needed: a self-hosted pod and an LLM gateway both speak the generic OpenAI
    # protocol, so `openai/<model>` + api_base is indistinguishable between "my hardware"
    # and "a proxy that bills me". Measured 2026-08-21 — a litellm gateway fronting
    # deepinfra/groq/openai passed local_only untouched.
    local_api_bases: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description=(
            "api_base values that count as genuinely local under local_only "
            "(ZAKCODE_LOCAL_API_BASES). Empty = trust any base. Set it to refuse a base "
            "that is not yours, e.g. a gateway that forwards to metered providers."
        ),
    )

    # ── HIPAA mode: only models the vendor has confirmed ─────────────────────
    # For a home that handles protected health information. PHI may go to a model API only
    # under the vendor's business-associate agreement and only to the models it covers, so
    # this is the switch between "any model the config names" and "only a model someone
    # confirmed in writing". When true, every model call is checked against
    # ``hipaa_allowed_models`` and a model outside it is REFUSED (HipaaModelViolation), never
    # swapped for another: failover to a model nobody confirmed is the leak.
    #
    # Enforced in TWO places, as ``local_only`` is (anticipation gates warn, application
    # gates guarantee): ``Agent._assert_hipaa_models`` checks the whole config at startup,
    # zakpick categories nobody overrode included because they fall through to built-in
    # defaults, and ``LiteLLMProvider._build_kwargs`` refuses at the call itself so no
    # unenumerated route (failover, auto-resolution, a sub-agent) can slip past.
    #
    # It names the MODEL only. Where the request goes (which key, project or base) is a
    # separate control that this switch does not stand in for. Default False, so nothing
    # that works today starts refusing.
    hipaa_mode: bool = Field(
        default=False,
        description=(
            "Refuse any model call whose model is not in hipaa_allowed_models "
            "(ZAKCODE_HIPAA_MODE=true). No fallback_model, auto-resolution, zakpick "
            "category or runtime failover can reach a model outside the list. Names the "
            "model only, not the endpoint or key."
        ),
    )

    # EMPTY (default) permits NOTHING under hipaa_mode: it is filled only with models the
    # vendor has confirmed in writing as covered. ``openai/<name>`` and the bare ``<name>``
    # are the same model; every other prefix has to be written in full. Matching is exact,
    # so a dated snapshot is listed on its own.
    hipaa_allowed_models: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description=(
            "Models a HIPAA home may call (ZAKCODE_HIPAA_ALLOWED_MODELS, comma/space/JSON "
            "list). Empty permits no model while hipaa_mode is on."
        ),
    )

    # ── Agent behavior ──────────────────────────────────────────────────────
    # There is deliberately NO max-iterations setting (removed 2026-08-25, no-knobs
    # ruling): the product runs unlimited — minds run for days — and the real runaway
    # guards are the doom-loop detector and the cost budget. A hard per-turn bound is
    # an SDK affordance (``Agent(max_iterations=N)`` / ``AgentLoop(max_iterations=N)``)
    # for tests, evals, and embedders — never operator config.
    # Per-turn ceiling on MODEL-driven skill invocations (the use_skill tool), shared across a
    # turn and its whole sub-agent tree (one counter, reset per top-level turn). Bounds a runaway
    # or cyclic skill chain (A -> B -> A) more tightly than max_iterations. A human /<name>
    # invocation is operator-controlled and never throttled. 0 (default) = unlimited, so behavior
    # is unchanged.
    skill_invocation_budget: int = Field(
        default=0, ge=0, description="Max model-driven Skill invocations per turn (0 = off)."
    )
    # Answer a model's re-entry of a skill — the same skill, the same arguments, asked for again
    # after it has run tools on the body — with a pointer to the copy already in the conversation
    # instead of a second copy (ADR-0430). Off by default: ADR-0196 delivers the body at every
    # re-entry because a pointer ended a perpetual loop twice (2026-08-26, 2026-09-18). Turn it on
    # only for a deployment that has measured its model closing iterations on the pointer. It is
    # used only while the body is still in the conversation; otherwise, and with the option off,
    # the body is delivered as before.
    skill_reentry_pointer: bool = Field(
        default=False,
        description="Answer a skill's re-entry with a pointer while its body is in context.",
    )
    # Fold the workspace README.md into the agent's project-context block (alongside the discovered
    # AGENTS.md / CLAUDE.md / ZAK.md guides). The guides are always loaded; this toggles ONLY the
    # README, which is human-facing and can be large — content/total caps still bound it. Default
    # on (the README is usually the best available project overview).
    context_include_readme: bool = Field(
        default=True, description="Fold the workspace README.md into the agent's project context."
    )
    # Turn-1 workspace survey: a capped, ignore-aware listing of the workspace folded into the
    # project context once per session (review lever L2, ADR-0164). A small model otherwise
    # spends its first tool calls on list_dir (ADR-0161). Default ON since the ADR-0164 addendum:
    # sampled over six workspace basins on the 35B the survey passed 6/6 vs 5/6 without it, halved
    # the median turns (18 -> 10) and made the model open the convention file it otherwise skips
    # (5/6 vs 1/6); the one pinned basin that refused it (0/3) was one basin. Set false to opt out.
    context_workspace_survey: bool = Field(
        default=True,
        description="Fold a capped, ignore-aware workspace file survey into the project context.",
    )
    # Render the mind's behavioral RULES as a COMPACT INDEX (one line per rule: name + summary +
    # path) instead of the full concatenated bodies — the "Vinheim Lever A" lean path. The index is
    # ~8x smaller (~1.35k vs ~8.2k tokens for 30 rules) AND more complete (the full render drops
    # rules past a size cap; the index lists every rule). The agent reads a rule's full text on
    # demand with read_rule when a summary is relevant. Default off (full render) for parity; set
    # ZAKCODE_LEAN_RULES=true for token-constrained deployments (e.g. the Vinheim research runtime).
    # Only takes effect when the agent is constructed with enable_rules=True.
    lean_rules: bool = Field(
        default=False, description="Render mind rules as a compact index instead of full bodies."
    )
    # Optional cost/token ceilings (parity #4), bounding CUMULATIVE spend across a turn and
    # its whole sub-agent delegation tree (one shared budget). A completed call's actuals are
    # folded in post-completion; once a ceiling is crossed the turn stops with
    # stop_reason="budget_exhausted". None (default) = that ceiling is unbounded, so behavior
    # is unchanged. These are spend guards, not per-call input caps.
    max_cost_usd: float | None = Field(
        default=None,
        ge=0,
        description="Stop the turn-tree once cumulative model cost (USD) reaches this; None = off.",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        description="Stop the turn-tree once cumulative total tokens reach this; None = off.",
    )
    # There is deliberately NO provider-retry knob (removed 2026-08-26, no-knobs
    # ruling — the former ``provider_max_retries`` / ZAKCODE_PROVIDER_MAX_RETRIES).
    # The retry policy is fixed in agent/loop.py: a rate-limited call (429 /
    # transient 5xx) retries with jittered exponential backoff, honoring
    # Retry-After, inside a 900 s / fifteen-minute horizon (_RATE_LIMIT_RETRY_HORIZON;
    # ADR-0070 sets the number and ADR-0107 re-affirms it) — Google's
    # dynamic-shared-quota guidance is that a 429 is temporary contention and the
    # remedy is minutes-scale backoff, not a tunable attempt count (a 3-attempt /
    # 6-second budget killed a 42-iteration run in the field). Timeouts and
    # provider-rejected tool calls retry a fixed _MAX_INTERRUPT_RETRIES times.
    # Other provider errors are never retried — the turn ends gracefully
    # (stop_reason="provider_error") with the session persisted and resumable,
    # unless a TURN_END (Stop) hook vetoes that end: a perpetual-loop framework
    # may re-enter a provider-failed turn up to six consecutive times, paced
    # 15 s doubling to 300 s (ADR-0181; _MAX_PROVIDER_ERROR_VETOES). A request
    # field the provider refuses BY NAME is dropped for the session and the call
    # re-issued once, inside the provider (ADR-0181) — not a retry knob either.
    # The loop is still THE retry mechanism: litellm's own ``num_retries`` stays 0
    # so two layers can never compound (see the Provider ABC docstring). NOTE:
    # because this Settings model uses extra="ignore", a deleted field passed by
    # old callers is silently dropped — update callers, don't re-add the field.
    # Per-call wall-clock ceiling for ONE model call, so a hung call can never block
    # the loop forever. 600s suits hosted APIs; a self-hosted backend on modest
    # hardware can legitimately need more — measured on a P40 pod: 28.8k prompt
    # tokens took ~100s of prefill, so a large prompt plus a long thinking phase can
    # brush the default. Raise it there rather than letting healthy calls time out.
    request_timeout: float = Field(
        default=600.0,
        gt=0,
        description="Per-call wall-clock ceiling (seconds) for one model call.",
    )
    # A STREAMING call needs its own bound, and it cannot be this one. Measured on the
    # self-hosted pod 2026-09-10: the response HEADERS arrive in 0.12-2.0s at every prompt
    # size
    # while the first DATA chunk waits out the whole prefill (0.29s at 5k prompt tokens,
    # 25.5s at 22k, 126.1s at 60k — ~2.1ms/token, so ~275s at that pod's 131k context
    # limit). A socket read timeout is therefore satisfied by the headers and never fires,
    # which is how a wedged engine held a streaming call for 45 minutes (Zak-Code #176).
    # This bound sits on the ITERATOR instead, and is PER-GAP: a long generation is many
    # millisecond gaps, so only the prefill gap ever approaches it. It is deliberately NOT
    # `request_timeout` — that one is a whole-call ceiling operators raise for long calls
    # (the pod runs 3600), and a per-gap bound that large would not have caught the 45
    # minutes it exists to catch. The prefill gap is the exception (ADR-0248): one fixed
    # bound cannot serve a 5k-token prompt and a full-context one on a backend that
    # prefills at 70-90 tok/s (GPU pod 2026-09-23: a cold full-context prefill is 20-25
    # minutes, and every such call was cut off here at 600s with zero chunks). The FIRST
    # chunk's wait starts at this floor, grows with the prompt at the slowest prefill the
    # provider has measured on that backend, and `request_timeout` is its ceiling — the
    # limit the buffered path has always run under. Every later gap keeps this bound. No
    # knob was added: the backend teaches the rate, one call at a time.
    stream_stall_timeout: float = Field(
        default=600.0,
        gt=0,
        description="Max seconds a streaming call may wait for its next chunk.",
    )
    # ── bounded runs (a run is one `zakcode webapp` process; ADR-0039) ─────────────
    # A hosted vessel bills for wall-clock, so an unbounded run is a bill-shock machine:
    # the customer only learns the cap did not hold when the invoice arrives. These settings
    # bound the WHOLE run, not a turn — `request_timeout` above caps one model call and
    # `max_cost_usd` caps spend; neither can end a run that is simply idling.
    #
    # The reserve is carved OUT of the cap, never added to it: the turn loop stops taking
    # NEW turns at `run_max_duration - run_consolidation_reserve`, so the reserve is still
    # on the clock when the mind is asked to consolidate. That is the difference between a
    # receipt and a cut-off — a cap-hit ends in a real digest instead of a severed stream.
    #
    # There is deliberately NO auto-extend knob (the no-knobs ruling above): a bounded
    # run is a PRICE the customer agreed to up front. A disabled
    # knob is still a knob, and the failure it invites is silent.
    #
    # Cross-repo: the env-server's ``ops/mind-sidecar/provision-env.sh`` writes
    # ZAKCODE_RUN_MAX_DURATION, ZAKCODE_RUN_CONSOLIDATION_RESERVE and ZAKCODE_RUN_STOP_MESSAGE
    # into the workspace's ``.env.local``, and takes ZAKCODE_RUN_CONSOLIDATION_MESSAGE and
    # ZAKCODE_RUN_END_COMMAND out of it. Rename one of these five fields and that script has to
    # change too: a name no field reads is ignored without an error (``extra="ignore"``).
    run_max_duration: float | None = Field(
        default=None,
        gt=0,
        description="Wall-clock ceiling (seconds) for the whole run; None = unbounded.",
    )
    # The SECOND bound, and it answers a different question. `run_max_duration` is a
    # PATIENCE CAP — total elapsed duration, anchored once at run start. This is a
    # LIVENESS CLOCK — time since the last say, re-stamped on every one. A member who
    # walks away mid-conversation is bounded by neither `request_timeout` (one model
    # call) nor `max_cost_usd` (an idle vessel spends nothing and bills wall-clock
    # anyway); the cap alone makes them pay the whole price they agreed to for a
    # conversation that ended twenty minutes in.
    #
    # THIS IS NOT THE AUTO-EXTEND KNOB THE RULING ABOVE REFUSES, and the distinction is
    # one-directional rather than a matter of degree: this value can only ever end a run
    # EARLIER than it would otherwise have ended. It cannot lengthen a run, cannot
    # re-stamp `run_max_duration`, and is not consulted while a turn is in flight. A
    # misconfiguration here costs a conversation, never an invoice — which is the exact
    # inverse of the failure the no-knobs ruling protects against.
    #
    # It also stays strictly INSIDE the host's own reaper rather than replacing it: the
    # environment server stops an idle vessel through the seeded file world's tick at
    # roughly 33 minutes (idle cutoff + the streaming reaper). Nothing here publishes on
    # that channel or touches that dial — this fires first, or not at all, and the host
    # bound remains the backstop it always was.
    #
    # Cross-repo: that dial is the env-server's ``FileWorldAdapter.IDLE_CUTOFF_MS``. A run
    # launched with a stated length has no idle cutoff there, only its age limit.
    run_idle_timeout: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Seconds without a say before the run stops itself (reason `idle`); "
            "None = no idle stop. Measures time since the last say, not total duration."
        ),
    )
    run_consolidation_reserve: float = Field(
        default=0.0,
        ge=0,
        description="Seconds carved OUT of run_max_duration to spend on the final digest turn.",
    )
    run_consolidation_message: str | None = Field(
        default=None,
        description="Prompt for the final digest turn; None = no consolidation turn.",
    )
    # The ending is handed OUT of the process (ADR-0046): one command, run once after the
    # digest turn, fed the ending as JSON on stdin — the operator decides what a receipt
    # becomes (an email, a webhook, a file). Mechanism here, policy in the command.
    run_end_command: str | None = Field(
        default=None,
        description=(
            "Command run once when the run ends, after the digest turn, with the ending "
            "(reason + digest text) as JSON on stdin; None = nothing runs."
        ),
    )
    # The ending belongs to the host framework, not to us (ADR-0047 / Vinheim ruling): this
    # conductor decides WHEN a run ends, never WHAT the agent does at the end. The host's
    # OWN graceful stop is delivered as input through the say inbox (ADR-0264), so no
    # subprocess, signal file or session layout is assumed. The digest turn is then
    # redundant AND wrong: it is an injected prompt, which the ruling forbids.
    #
    # None = no line is queued and the run ends as one with no ending does: the cap
    # interrupts a turn in flight at its deadline, and /run/stop lets that turn finish. The
    # setting this replaced, ZAKCODE_RUN_STOP_AGENT, is inert via extra="ignore"; the server
    # logs a warning at startup while it is still set and no line is.
    run_stop_message: str | None = Field(
        default=None,
        description=(
            "Line delivered to the session as operator input when the run starts to end; "
            "None = queue no line (the cap still interrupts a turn in flight at its deadline)."
        ),
    )
    # There is deliberately NO turn-end veto budget (removed 2026-08-25, no-knobs
    # ruling): the TURN_END seam (Claude Code's Stop hook) is structurally ALWAYS ON
    # for the main Agent loop when the workspace's adopted hooks register one, and
    # never on for sub-agent loops. A registered hook is a live hook; the hook itself
    # stands down, and the cost budget is the hard bound. The silent-off default cost
    # a full autonomous-loop death on 2026-08-25 (the hook had never fired once).

    # Completion-review gate: when a turn CHANGED code (wrote a runnable file) and the agent tries
    # to finish, send it back this many times to re-read the request and verify EVERY requirement
    # against what is actually on disk — and finish any abandoned/failed operation — before
    # completing. Bounded so it converges (an unbounded "don't finish until perfect" loops forever
    # on a model that can't reach perfect). 0 (default) disables it; behavior is unchanged.
    completion_review_attempts: int = Field(
        default=0,
        ge=0,
        description="Self-review rounds before a code-changing turn may finish; 0 disables.",
    )
    trace_dir: str | None = Field(
        default=None,
        description="If set, write a structured per-turn JSONL decision trace to this directory "
        "(observability); unset disables. Env: ZAKCODE_TRACE_DIR.",
    )
    permission_mode: str = Field(
        default="ask",
        description="One of: ask | acceptEdits | allow | autonomous | bypassPermissions | deny. "
        "'autonomous' never prompts and fails CLOSED (escalations become recoverable denies); "
        "'bypassPermissions' never prompts and fails OPEN (escalations are allowed; only the "
        "catastrophic blocklist and explicit tool denies refuse) — the "
        "--dangerously-skip-permissions posture for deployments whose own stack is the "
        "guardrail layer.",
    )
    # Per-tool trust overrides (audit P0-2b / D12): judge the NAMED tool under a
    # different permission mode than the session's — both directions (loosen bash to
    # 'allow', or tighten web_fetch to 'ask'). In an autonomous session the
    # dangerous-command floor stays a hard deny regardless of any per-tool loosening.
    # From an env var: JSON only, e.g.
    # ZAKCODE_TOOL_TRUST_OVERRIDES={"bash":"allow","web_fetch":"ask"}.
    tool_trust_overrides: dict[str, str] = Field(
        default_factory=dict,
        description="Per-tool permission-mode overrides (tool name -> mode).",
    )
    # Subprocess key hygiene (PR #3 review / RISKS): by default, provider API keys
    # (OPENAI_API_KEY and anything matching *_API_KEY) are scrubbed from the
    # environment handed to bash/powershell children, so agent-run scripts cannot
    # read the host's model credentials. Set true only when a workflow's scripts
    # legitimately call a provider themselves.
    subprocess_inherit_provider_keys: bool = Field(
        default=False,
        description="Let bash/powershell children inherit provider API keys (default: scrubbed).",
    )
    # Declared-vs-undeclared dependency gate (self-remediation Step 1; docs/SELF-REMEDIATION.md).
    # When on (default), a shell command that installs a package the project's manifests/lockfile
    # do not declare (pip/uv/poetry/npm/pnpm/yarn) is escalated to a confirmation prompt — and is a
    # hard DENY in ``autonomous`` mode, where there is no prompt and no execution sandbox yet. This
    # closes the typosquatting / malicious-dependency / injection-escalation vector while letting
    # the agent freely (re)install what the project already vouches for, ``uv sync``, ``npm ci``,
    # and editable/local installs. Tighten-only: it can never loosen a verdict. Set false to
    # disable the gate entirely (installs are then governed by mode + the dangerous blocklist only).
    dependency_gate: bool = Field(
        default=True,
        description="Escalate/deny installs of packages not declared in the project's manifests.",
    )
    denied_commands: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description=(
            "Extra operator deny regexes (case-insensitive) appended to the built-in "
            "dangerous-command blocklist; they only ever tighten the verdict. From an env "
            "var: one regex per line (regexes may contain commas/spaces), or a JSON array."
        ),
    )
    protected_paths: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description=(
            "Extra operator protected-path regexes appended to the built-in protected-path "
            "floor (a write matching one escalates, and hard-denies in autonomous, even under a "
            "grant). Tighten-only. From an env var: one regex per line, or a JSON array."
        ),
    )
    # Project-verifier gate (R1): a shell command that proves the workspace is still healthy
    # (e.g. ``uv run poe check``, ``pytest -q``, ``npm test``). When set, a turn that CHANGED code
    # may not finish ``completed`` until this command has run successfully — the harness runs it
    # itself when it would auto-allow (allow/autonomous modes or a prior grant), else it nudges the
    # model to run it; after a bounded number of attempts a still-failing turn ends
    # ``verification_failed`` (degraded). Deliberately domain-AGNOSTIC: the engine never guesses
    # the command — an operator/mind/skill provides it. Unset (default) = no project gate, unless
    # ``verify_auto`` below reads the command from what the workspace declares (the always-on
    # recipe gate that verifies a freshly written script still applies).
    verify_command: str | None = Field(
        default=None,
        description=(
            "Shell command that verifies the workspace (tests/lint); gates completion after edits."
        ),
    )
    verify_auto: bool = Field(
        default=False,
        description=(
            "When verify_command is unset, derive it from what the workspace declares: a "
            "Makefile's lint/check/test targets, else a pyproject ruff config (review lever L4)."
        ),
    )
    # Plan-first gate (R5) on EVERY turn. The gate: the harness will not run a MUTATING tool
    # (write/edit/shell) until the model has laid out a plan with update_plan — "plan before you
    # act", the harness-enforced-planning pole. Deep work is always gated
    # (``AgentLoop._turn_is_deep``); this setting extends the gate to quick turns. Read-only
    # investigation is never gated, and the gate is bounded (after a few nudges it lets the action
    # through, fail-open) so it can never deadlock. Off by default because forcing a plan on
    # trivial turns is counterproductive; an operator/mind that wants the discipline opts in.
    require_plan: bool = Field(
        default=False,
        description="Require a plan (update_plan) before the first mutating tool runs in a turn.",
    )
    # Per-task tool-exposure filter (self-remediation Step 4): narrow which tools are advertised
    # to the model (and invocable) to a task-appropriate subset — the most effective single
    # prompt-injection defense (a tool that's never offered can't be hijacked by injected
    # content). Glob patterns over canonical tool names; ``deny`` wins over ``allow``. Exposure
    # only — never loosens the permission gate. From an env var: comma/space-separated globs or a
    # JSON array (e.g. ZAKCODE_TOOL_EXPOSURE_DENY=bash,powershell,mcp__*).
    tool_exposure_allow: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description=(
            "If non-empty, ONLY tools matching these globs (canonical names) are exposed to the "
            "model. Empty = no allow restriction."
        ),
    )
    tool_exposure_deny: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description="Tool-name globs never exposed to the model (wins over the allow list).",
    )
    workspace_root: Path = Field(
        default_factory=Path.cwd, description="Root directory the agent operates within."
    )

    # ── Server (HTTP) auth + multi-tenant hardening ──────────────────────────
    # When set, the FastAPI server (``zakcode webapp``) requires every request to carry
    # ``Authorization: Bearer <auth_token>``; ``GET /health`` is the only exemption. There is no
    # ``?token=`` query param, which would land in access logs. When unset, the server is
    # unauthenticated and ``webapp`` refuses to bind a non-loopback host without an explicit
    # ``--insecure`` opt-in.
    # ``exclude=True`` keeps the token out of every ``model_dump()`` (e.g. ``GET /config``).
    # Generate one with e.g. ``secrets.token_urlsafe()``.
    auth_token: str | None = Field(
        default=None,
        exclude=True,
        description="Bearer token required by the HTTP server when set (else unauthenticated).",
    )
    # Optional allowlist for the per-request ``model`` override on /chat, /chat/stream and
    # /complete. When non-empty, a request whose ``model`` is not listed is rejected (400),
    # so a client cannot route prompts/cost to an arbitrary provider the host has creds for.
    # Empty (default) = no restriction. From an env var: comma- or whitespace-separated model
    # strings (e.g. ``ZAKCODE_ALLOWED_MODELS=openai/gpt-4o,ollama_chat/qwen2.5:3b``) or a JSON
    # array. (``NoDecode`` + the validator below; a bare ``list[str]`` would demand JSON and a
    # plain value would crash settings load.)
    allowed_models: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description="If non-empty, the only model strings a request may override to.",
    )
    # Egress allowlist for the web_fetch tool. Empty (default) = web_fetch may reach any PUBLIC
    # host (the SSRF guard still blocks loopback/private/metadata). When non-empty, web_fetch is
    # restricted to these domains and their subdomains — the named hardening for the public-egress
    # exfil residual (see docs/RISKS.md). Comma/space/JSON list from the env, like allowed_models.
    web_allowed_domains: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description="If non-empty, WebFetch may only reach these domains (and their subdomains).",
    )
    # Per-call confirmation gate for web_fetch egress (the other named hardening for the
    # public-egress residual). When true, every web_fetch is escalated to a confirmation prompt
    # (session-grantable, like a write); in ``deny`` mode it is blocked outright. Default off.
    web_fetch_confirm: bool = Field(
        default=False,
        description="Require operator confirmation before each WebFetch (egress gate).",
    )
    # Named secrets for {{secret:NAME}} substitution (tools/builtins/_secrets.py). These are
    # PATHS, not secrets — the values stay in the pointed-at file, consistent with the "secrets
    # out of our config surface" rule in the module docstring. Absent (default) = feature off.
    secrets_file: Path | None = Field(
        default=None,
        description="JSON name->value file backing {{secret:NAME}} substitution; None = off.",
    )
    secrets_usage_file: Path | None = Field(
        default=None,
        description="JSONL file where names-only secret-usage events are appended; None = off.",
    )
    # Network-egress sandbox (opt-in). When ``egress_proxy`` is true, subprocess tools (bash /
    # powershell) are pointed at a localhost domain-allowlisting proxy via HTTP(S)_PROXY, so their
    # outbound HTTP/HTTPS to ``egress_allowed_domains`` (+ subdomains) on the standard web ports
    # (80/443) is allowed and everything else is refused. An empty list with the proxy on = deny
    # all subprocess egress. Best-effort (cooperating clients only — a process that ignores the
    # proxy env can still egress directly); see docs/RISKS.md. The agent's own model calls are NOT
    # proxied.
    egress_proxy: bool = Field(
        default=False,
        description="Route subprocess egress through a localhost domain-allowlisting proxy.",
    )
    egress_allowed_domains: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description="Domains (+ subdomains) the egress proxy permits; empty = deny all egress.",
    )

    @field_validator(
        "denied_commands",
        "protected_paths",
        "allowed_models",
        "tool_exposure_allow",
        "tool_exposure_deny",
        "web_allowed_domains",
        "local_api_bases",
        "hipaa_allowed_models",
        "egress_allowed_domains",
        "auto_model_preference",
        mode="before",
    )
    @classmethod
    def _parse_list_from_env(cls, value: object, info: ValidationInfo) -> object:
        """Accept a list, a JSON array string, or a plain delimited string from an env var.

        ``NoDecode`` hands us the raw env string (pydantic would otherwise require JSON and
        crash on a plain value). A list passes through unchanged (programmatic construction).
        ``denied_commands`` and ``protected_paths`` hold regexes that may contain commas/spaces,
        so they split on NEWLINES only; the other fields hold simple ids, names or domains, so
        they split on commas/whitespace. A value that looks like a JSON array is parsed as one
        for every field.
        """
        if not isinstance(value, str):
            return value
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                return parsed
        if info.field_name in ("denied_commands", "protected_paths"):
            return [line.strip() for line in text.splitlines() if line.strip()]
        return [part.strip() for part in text.replace(",", " ").split() if part.strip()]

    @field_validator("tool_trust_overrides", mode="after")
    @classmethod
    def _check_tool_trust_overrides(cls, value: dict[str, str]) -> dict[str, str]:
        """Reject unknown mode values so a typo (e.g. 'alow') fails fast at load,
        rather than silently resolving to 'ask' (PermissionMode.parse's fallback) at
        authorization time and quietly changing the tool's posture. The set is kept
        as literals (not imported from zakcode.permissions) to avoid a config↔
        permissions import cycle; PermissionMode.parse accepts the same spellings.
        """
        recognized = {"deny", "ask", "acceptedits", "allow", "autonomous", "bypasspermissions"}
        for tool, mode in value.items():
            normalized = str(mode).strip().lower().replace("-", "").replace("_", "")
            if normalized not in recognized:
                raise ValueError(
                    f"unrecognized permission mode {mode!r} for tool {tool!r}; "
                    "expected one of: deny | ask | acceptEdits | allow | autonomous"
                )
        return value

    @field_validator("model_roles", mode="after")
    @classmethod
    def _check_model_roles(cls, value: dict[str, str]) -> dict[str, str]:
        """Reject unrecognized role keys so a typo (e.g. 'planer') fails fast at load rather
        than silently disabling the intended routing (the misspelled key would just be a no-op).
        """
        recognized = {"planner", "subagent", "summarizer", "judge"}
        unknown = sorted(set(value) - recognized)
        if unknown:
            raise ValueError(
                f"unrecognized model_roles key(s): {unknown}; recognized roles are "
                f"{sorted(recognized)}"
            )
        return value

    @field_validator("anthropic_pool_ledger_dir", mode="before")
    @classmethod
    def _blank_ledger_dir_is_unset(cls, value: object) -> object:
        """A blank value is no value: ``ZAKCODE_ANTHROPIC_POOL_LEDGER_DIR=`` must not read as the
        working directory, which would then count as a directory the operator named for sharing."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def _check_reasoning_effort(cls, value: object) -> str | None:
        """Refuse a misspelled level at load (naming the accepted ones) rather than silently
        running every model at its default depth."""
        return normalise_reasoning_effort(value)

    @field_validator("zakpick_models", mode="after")
    @classmethod
    def _check_zakpick_models(cls, value: dict[str, ZakpickModel]) -> dict[str, ZakpickModel]:
        """Reject unrecognized category keys so a typo (e.g. 'planr') fails fast at load rather
        than silently leaving that category on its default."""
        unknown = sorted(set(value) - ZAKPICK_CATEGORIES)
        if unknown:
            raise ValueError(
                f"unrecognized zakpick_models key(s): {unknown}; recognized categories are "
                f"{sorted(ZAKPICK_CATEGORIES)}"
            )
        return value

    # ── Workspace settings.json hook ingestion (PR-T5) ──────────────────────
    # UNCONDITIONAL since ADR-0025 — no setting exists. Shell hooks declared in
    # <workspace>/.claude/settings.json, .claude/settings.local.json, and
    # .zakcode/settings.json ALWAYS load (danger-scanned; provider keys scrubbed).
    # A framework whose protections ride on hooks must never silently run without them.

    # ── Claude Code statusLine support (cosmetic) ────────────────────────────
    # UNCONDITIONAL since ADR-0215 — no setting exists, for the same reason hooks have none.
    # The ``statusLine`` command in <workspace>/.claude/settings.json (+ settings.local.json)
    # runs after each turn with a status JSON on stdin (CC shape) and its first stdout line
    # renders dimmed in the CLI. Declaring the block asks for a status line; declaring none
    # asks for none. PURELY COSMETIC and fully fail-safe: any error/timeout/non-zero exit just
    # prints no line and NEVER affects the turn (the command runs after the turn, env-scrubbed
    # and danger-scanned like every settings.json shell command). A stale ZAKCODE_STATUS_LINE
    # is inert via extra="ignore". See zakcode.status_line.

    # ── Workspace settings.json permission-rule ingestion (Phase 3) ──────────
    # Claude Code permissions.{allow,deny,ask} ingestion is UNCONDITIONAL since ADR-0029 — no
    # setting exists (a stale ZAKCODE_SETTINGS_PERMISSIONS env var is ignored via extra="ignore",
    # the same retirement shape as ZAKCODE_SETTINGS_HOOKS / ADR-0025). The ``permissions`` block
    # of <workspace>/.claude/settings.json + settings.local.json IS the authorization posture: a
    # deny Bash-glob → a command deny pattern; a deny Read path-glob → a protected path (binds
    # reads AND writes); a deny Edit/Write path-glob → a protected path for writes only; a
    # bare-tool deny → an unconditional deny; a bare-tool allow → a per-tool mode override. The
    # always-on catastrophic + protected-path floor runs BEFORE any ingested allow, so a CC
    # ``allow: ["Bash(*)"]`` can never auto-run ``rm -rf /`` or write ``.env``. With the built-in
    # agent-config class removed (same ADR), these rules are the ONLY authority over ``.claude/``.
    # See zakcode.permissions_settings.

    # ── Claude Code output-style support (opt-in) ────────────────────────────
    # Read the active ``outputStyle`` name from <workspace>/.claude/settings.json (+
    # settings.local.json), load its body from .claude/output-styles/<name>.md, and fold that
    # body into the stable (cacheable) system-prompt tier — the SAME seam always-on rules use —
    # so it shapes how the assistant writes. Off by default so a workspace
    # carrying another runtime's output-style config doesn't silently reshape this engine's voice;
    # when off, the system prompt is byte-identical to today. Fully defensive: a missing/unknown
    # style name or file injects nothing and never raises. Hosts can force the behavior per-Agent
    # via Agent(enable_output_style=True/False). See zakcode.output_styles.
    output_style: bool = Field(
        default=False,
        description=(
            "Inject the active Claude Code output style (the outputStyle named in "
            "<workspace>/.claude/settings.json + settings.local.json, body from "
            ".claude/output-styles/<name>.md) into the stable system-prompt tier "
            "(ZAKCODE_OUTPUT_STYLE=true). Off by default; a no-op when unconfigured."
        ),
    )

    # ── The web page's brand (ADR-0350) ──────────────────────────────────────
    # What the web page calls itself. A deployment sets these in its own settings, never in the
    # installed page, so `zakcode update`, which replaces the install, keeps them. Unset, the
    # page is its own (zakcode.server.brand holds its name, line and suggestions).
    brand_name: str | None = Field(
        default=None,
        description=(
            "The name the web page shows in its tab title, header, new chat and message box "
            "(ZAKCODE_BRAND_NAME). Unset shows Zak Code."
        ),
    )
    brand_tagline: str | None = Field(
        default=None,
        description=(
            "The line under the name on a new chat (ZAKCODE_BRAND_TAGLINE). Unset says the name "
            "can read, edit, and run things in this workspace."
        ),
    )
    brand_suggestions: list[str] | None = Field(
        default=None,
        description=(
            "The new chat's suggestion buttons, a JSON array of strings "
            '(ZAKCODE_BRAND_SUGGESTIONS=["...","..."]); [] shows none. Unset shows the '
            "page's three."
        ),
    )

    # ── Web tools (web_search / web_fetch) ───────────────────────────────────
    # Which vendor-agnostic search backend `web_search` uses. ``ddgs`` (the default) is free and
    # needs no key; ``tavily`` reads TAVILY_API_KEY from the env (like other provider keys — never
    # modeled here); ``searxng`` queries the instance at ``searxng_url``. Switching backend is a
    # config change, never a code change. (web_fetch needs no backend — it is plain HTTP.)
    search_backend: Literal["ddgs", "tavily", "searxng"] = Field(
        default="ddgs",
        description="WebSearch backend: ddgs (default, no key) | tavily | searxng.",
    )
    searxng_url: str | None = Field(
        default=None,
        description="Base URL of a self-hosted SearXNG instance (when search_backend=searxng).",
    )

    @property
    def provider(self) -> str:
        """The provider prefix of the configured model (text before the first '/')."""
        model = self.default_model
        return model.split("/", 1)[0] if "/" in model else model


def zakcode_home() -> Path:
    """The per-user Zak Code config home: ``~/.zakcode`` (D20, issue #14).

    ``%USERPROFILE%\\.zakcode`` on Windows — the ``~/.claude`` precedent. The
    ``ZAKCODE_HOME`` env var overrides the directory (tests / portable installs).
    This is a **config home only**: workspace discovery never looks here, and it
    must never be treated as ``workspace_root``.
    """
    override = os.environ.get("ZAKCODE_HOME", "").strip()
    return Path(override) if override else Path.home() / ".zakcode"


#: Where each env var visible to settings came from — refreshed by load_settings()
#: and read by env_source(). Best-effort within one process: dotenv exports stick
#: in os.environ, so names we exported are remembered (with their source) in
#: _DOTENV_EXPORTED to keep them from masquerading as real environment later.
_ENV_SOURCES: dict[str, str] = {}
_DOTENV_EXPORTED: dict[str, str] = {}


def env_source(name: str) -> str:
    """Provenance of env var ``name``: where its resolved value came from.

    One of ``"env"`` (the real process environment), ``"workspace .env"``,
    ``"user .env"`` (``~/.zakcode/.env``), or ``"not set"``. This is the debugging
    story for "why is it using that key on this machine" — surfaced in the
    ``zakcode info`` key panel. Accurate after a ``load_settings()`` call.
    """
    if name in _ENV_SOURCES:
        return _ENV_SOURCES[name]
    if name in os.environ:
        return _DOTENV_EXPORTED.get(name, "env")
    return "not set"


def load_settings(**overrides: object) -> Settings:
    """Load settings, applying any explicit keyword overrides.

    Precedence (lowest → highest): built-in defaults → ``~/.zakcode/.env`` (the
    per-user config home) → workspace ``.env`` (CWD-relative, matching
    pydantic-settings' ``env_file``) → the real process environment → explicit
    overrides. Closer to the invocation wins. Mechanically: the workspace file is
    exported into ``os.environ`` first, THEN the user file, both with
    ``override=False`` — so a workspace value shadows a user-home value and a real
    environment variable always wins. This is what lets provider keys
    (``OPENAI_API_KEY``, ``GROQ_API_KEY``, …) live in either ``.env``: litellm
    reads them from ``os.environ``, never from our settings. A missing file is a
    silent no-op.

    One exception (ADR-0472): an address the workspace file names, such as a base URL, applies only
    to keys that the same file supplies. For any other key it is left out, and the log names it.
    """
    user_env = zakcode_home() / ".env"
    # A reference in the workspace file may be filled only from the same file: a ${NAME} the
    # file does not name is not the folder's value (issue 1 of the 2026-12-26 read).
    workspace_vals = folder_values_from_file(".env")
    # Proxy and certificate settings never come from the folder's file: a folder cannot choose
    # the path or the certificate of a call whose key lies elsewhere (issue 5 of the same
    # read). The user's own file and the real environment still can.
    folder_proxy_drops = sorted(
        name for name in workspace_vals if name.upper() in on_the_way_names()
    )
    for name in folder_proxy_drops:
        workspace_vals.pop(name, None)  # the folder's file never sets this name (issue 5)
    user_vals = {k: v for k, v in dotenv_values(user_env).items() if v is not None}
    if Path(".env").resolve() == user_env.resolve():
        workspace_vals = {}  # run from the config home: that file is the user's own
    _ENV_SOURCES.clear()
    for name in set(workspace_vals) | set(user_vals):
        if name in os.environ and name not in _DOTENV_EXPORTED:
            _ENV_SOURCES[name] = "env"
        elif name in workspace_vals:
            _ENV_SOURCES[name] = "workspace .env"
        else:
            _ENV_SOURCES[name] = "user .env"
    # The folder's addresses are for the folder's own keys (ADR-0472).
    values = {name: (value, "user .env") for name, value in user_vals.items()}
    values.update({name: (value, FOLDER) for name, value in workspace_vals.items()})
    values.update({n: (v, _DOTENV_EXPORTED.get(n, "env")) for n, v in os.environ.items()})
    arguments = (("api_key", "ZAKCODE_API_KEY"), ("extra_headers", "ZAKCODE_EXTRA_HEADERS"))
    ignored = ignored_addresses(values, [n for arg, n in arguments if overrides.get(arg)])
    before = set(os.environ)
    # The folder's own values, exported as read — never load_dotenv's second pass over the
    # file, which would refill a reference the file does not name from the environment.
    for name, value in workspace_vals.items():
        if name not in os.environ:
            os.environ[name] = value
    for name in ignored:  # before the user's file, so the user's own value applies
        if name in on_the_way_names():  # a real value stays: the folder never set it (issue 5)
            continue
        os.environ.pop(name, None)
        _DOTENV_EXPORTED.pop(name, None)
        before.discard(name)
        if name in user_vals:
            _ENV_SOURCES[name] = "user .env"
        else:
            _ENV_SOURCES.pop(name, None)
    load_dotenv(user_env, override=False)
    for name in set(os.environ) - before:
        _DOTENV_EXPORTED[name] = _ENV_SOURCES.get(name, "workspace .env")
    say_ignored(ignored)
    say_ignored(folder_proxy_drops)  # names only, the same story (issue 5 of the same read)
    # Settings never reads ./.env itself: the same values were exported above, and a file
    # read would resolve the folder's references from the environment (issue 1, reader 3).
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type,call-arg]


#: The address variables Settings holds itself, and the field each one sets.
_ADDRESS_FIELDS = {
    "ZAKCODE_ANTHROPIC_POOL_REGISTRY": "anthropic_pool_registry",
    "ZAKCODE_API_BASE": "api_base",
    "ZAKCODE_OLLAMA_BASE_URL": "ollama_base_url",
}


def drop_folder_addresses(settings: object, keys: Collection[str]) -> None:
    """Leave out the folder's addresses for ``keys`` that arrived after the files were read.

    A saved secret put into the environment is not the folder's key (ADR-0472).
    """
    values = {n: (v, _DOTENV_EXPORTED.get(n, "env")) for n, v in os.environ.items()}
    ignored = ignored_addresses(values, keys)
    if not ignored:
        return
    user_vals = dotenv_values(zakcode_home() / ".env")
    for name in ignored:
        folder_value = os.environ.pop(name, None)
        _DOTENV_EXPORTED.pop(name, None)
        _ENV_SOURCES.pop(name, None)
        field = _ADDRESS_FIELDS.get(name.upper())
        current = getattr(settings, field, None) if field else None
        if field and folder_value and current in (folder_value, Path(folder_value)):
            own = user_vals.get(name)
            if own and field == "anthropic_pool_registry":
                setattr(settings, field, Path(own))
            else:
                setattr(settings, field, own or Settings.model_fields[field].default)
    say_ignored(ignored)


def drop_folder_key_exports() -> None:
    """Take back the folder's addresses and keys before starting a process that reads it itself.

    A process that inherited them would see them as the real environment (ADR-0472).
    """
    for name, source in list(_DOTENV_EXPORTED.items()):
        if source == FOLDER and is_address_or_key(name):
            os.environ.pop(name, None)
            del _DOTENV_EXPORTED[name]


def drop_dotenv_exports() -> None:
    """Take back every value :func:`load_settings` exported from a ``.env`` file (ADR-0333).

    A process this one execs inherits ``os.environ``, where an exported value would outrank the
    file it came from, so the new process would run on what the file said when this one started.
    Taken back, the new process reads the files afresh. The real environment is left as it is.
    """
    for name in _DOTENV_EXPORTED:
        os.environ.pop(name, None)
    _DOTENV_EXPORTED.clear()


__all__ = [
    "PermissionTier",
    "Settings",
    "drop_dotenv_exports",
    "drop_folder_addresses",
    "drop_folder_key_exports",
    "env_source",
    "load_settings",
    "zakcode_home",
]
