"""zakpick — task-category model routing (the general form of per-role routing).

When ``default_model`` is the sentinel ``"zakpick"`` the engine stops using one model for
everything and instead **picks a model per task category**. The categories ARE the interface:
the user parks a concrete model on each one — a small/cheap model on the easy/bounded
categories (classification, summaries, quick coding), a capable model on the hard ones
(deep coding, planning). Each entry is a ``(model, source)`` pair, so the same model name can
live at different providers (``qwen3:32b`` hosted vs locally is the user's explicit choice).

Crucially, zakpick does **not** own any local-vs-cloud tradeoff. It never curates tiers, masks
sources, or degrades between providers at runtime. It routes each prompt to exactly the model
the user assigned to that category — and the user owns the consequences (a slow local model on
a weak GPU is slow; a rate-limited cloud model fails like any other provider error, handled by
the existing ``fallback_model`` seam). The one automatic decision is the cheap, deterministic
quick-vs-deep coder split (:func:`classify_main_turn`), which only ever chooses between the two
*coder models the user already configured*.

Out of the box (no config) every category has a sensible default. Defaults all use
``source="anthropic"``: one model for the conversation and a small one for the classifier.
Override any category — model and/or source — via ``Settings.zakpick_models``. See
:data:`DEFAULT_CATEGORY_MODELS` for the choice and its history.

This module imports **no** vendor SDK / litellm, so the clean-room contract test stays green.
Model strings here are data (like the candidate lists in ``resolve._EXTERNAL_SOURCES``), not a
hardcoded vendor *sort*.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Literal, NamedTuple

from pydantic import BaseModel, field_validator, model_validator

from zakcode.providers.labels import provider_label

#: The task categories zakpick routes on. These ARE the strings passed as the routing ``task``.
#: ``classify`` powers the cheap difficulty side-call that routes the main turn quick-vs-deep
#: (:func:`should_consult_classifier` → :func:`classify_main_turn`'s ``difficulty_hint``). It is
#: an INTERNAL meta-route, not user-facing main work, so it stays out of
#: :data:`ROUTED_CATEGORIES` (the info panel only advertises where real work runs). See ADR-0009.
ZakpickCategory = Literal["quick_code", "deep_code", "summarize", "plan", "delegate", "classify"]

#: Recognized override keys for ``Settings.zakpick_models`` (the validator rejects others).
ZAKPICK_CATEGORIES: frozenset[str] = frozenset(
    {"quick_code", "deep_code", "summarize", "plan", "delegate", "classify"}
)


def thinking_extra_body(enabled: bool) -> dict[str, object]:
    """The request-body fragment that switches a reasoning model's thinking on or off.

    Zak Code's ONE internal spelling — the llama.cpp / vLLM ``chat_template_kwargs``
    form — shared by the per-category knob below and the loop's reasoning-overflow retry
    (ADR-0056), which sends it for a single request. It is NOT what every backend
    receives: the provider renders it for the destination at request-build time
    (``zakcode.providers.thinking``, ADR-0181) — kept verbatim for a self-hosted
    OpenAI-compatible server, litellm's ``reasoning_effort`` for a Gemini model, dropped
    elsewhere — because a strict-schema cloud (Vertex AI, measured 2026-09-17) refuses
    the whole request over a body key it does not know rather than ignoring it.
    """
    return {"chat_template_kwargs": {"enable_thinking": enabled}}


#: The reasoning DEPTHS a category or the whole deployment may ask for (ADR-0182) — exactly
#: litellm's ``reasoning_effort`` literal (``litellm.types.llms.openai.REASONING_EFFORT``,
#: pinned by a test against the installed version), which litellm maps per backend: a
#: ``thinkingLevel`` on Gemini 3+, a ``thinkingBudget`` on Gemini 2.5, OpenAI's own
#: ``reasoning_effort`` on the gpt-5 family, a thinking budget on Claude, ``think`` on Ollama.
REASONING_EFFORT_LEVELS: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh")


def normalise_reasoning_effort(value: object) -> str | None:
    """A configured reasoning depth as the level string litellm takes, or ``None`` for unset.

    Case and surrounding whitespace are forgiven (``" High "`` → ``"high"``); an empty
    string is unset. Anything else — a misspelling, a number, a boolean — is refused with
    the accepted levels named, so a typo fails at load rather than silently running the
    model at its default depth.
    """
    if value is None:
        return None
    if isinstance(value, str):
        level = value.strip().lower()
        if not level:
            return None
        if level in REASONING_EFFORT_LEVELS:
            return level
    raise ValueError(
        f"reasoning_effort must be one of {', '.join(REASONING_EFFORT_LEVELS)}; got {value!r}"
    )


class ZakpickModel(BaseModel):
    """A ``(model, source)`` assignment for one category.

    ``model`` is the provider's own model id (e.g. ``"gpt-4o"`` as OpenAI names it, or
    ``"qwen3:32b"`` as Ollama tags it). ``source`` is the provider/runtime: ``"openai"`` (the
    default), ``"local"`` (Ollama), or any litellm provider prefix (``"anthropic"`` / …). The
    two are deliberately separate because a model name alone is ambiguous — the same weights
    run hosted and locally — so the user states both. ``litellm_string`` joins them
    into the ``provider/model`` form the provider layer consumes.
    """

    model: str
    source: str = "openai"
    #: Per-category thinking control for reasoning models; ``None`` leaves the server's own
    #: default alone (what every non-reasoning model wants).
    #:
    #: This is the per-call half of the thinking knob. Reasoning tokens are billed against
    #: ``max_tokens`` and cost real latency, so the cheap bounded categories (``classify``,
    #: ``summarize``) generally want it OFF while ``deep_code`` wants it ON. Measured on
    #: llama.cpp / Qwen3.8-27B 2026-08-17: ``enable_thinking=false`` took a trivial answer
    #: from 36 completion tokens to 4, answer unchanged.
    #:
    #: Emitted as ``extra_body={"chat_template_kwargs": {"enable_thinking": <bool>}}`` — the
    #: form llama.cpp honours — and RENDERED per destination by the provider (ADR-0181):
    #: a Gemini category gets litellm's ``reasoning_effort`` instead; any other cloud
    #: category gets no switch at all (its thinking is the model's own default). Setting
    #: it against a cloud model is therefore inert, never a 400 — which it was on Vertex
    #: AI until 2026-09-17, when the "unknown keys are ignored" assumption this comment
    #: used to state met a server that validates the whole payload.
    #:
    #: A BOOLEAN, not a level, because per-request thinking *depth* does not work. Measured
    #: on llama.cpp 2026-08-17 with a prompt that provokes long reasoning: a per-request
    #: ``reasoning_budget`` of 64 and of 256 produced 12,914 and 13,283 reasoning characters
    #: against an unbudgeted baseline of 13,130 — i.e. ignored entirely. ``--reasoning-budget``
    #: is a server STARTUP flag; there is no per-request equivalent. Do not add one here
    #: without re-measuring. (All three runs also spent the whole 3000-token ``max_tokens``
    #: on reasoning and returned an EMPTY answer, which is the failure mode this knob exists
    #: to avoid: thinking tokens are billed against ``max_tokens``.)
    thinking: bool | None = None
    #: Per-category reasoning DEPTH (ADR-0182) — one of :data:`REASONING_EFFORT_LEVELS`,
    #: litellm's ``reasoning_effort``, mapped per backend (a ``thinkingLevel`` on Gemini 3+,
    #: a ``thinkingBudget`` on Gemini 2.5, OpenAI's own on the gpt-5 family, a budget on
    #: Claude, ``think`` on Ollama). ``None`` (the default) inherits ``Settings.reasoning_effort``,
    #: and an unset deployment sends nothing, so the model runs at its own default depth.
    #: Rendered by the provider ONLY where litellm flags the model reasoning-capable; against
    #: any other model it is inert, never a 400. A self-hosted OpenAI-compatible server is not
    #: reached this way at all — litellm's generic-OpenAI path drops the kwarg, and the servers
    #: that take a level take it in their own body form, which is ``extra_body``'s job.
    #:
    #: A DEPTH, not the switch above: ``thinking: false`` beside a level is refused at load
    #: ("off" is not a depth), and the loop's reasoning-overflow retry (ADR-0056), which
    #: switches thinking off for one request, withholds the level for that request too.
    reasoning_effort: str | None = None
    #: The model's context window in tokens — a fact about the MODEL, so it lives in the
    #: model's entry (ADR-0066). Required for a model the capability registry does not know
    #: (every self-hosted alias): with no window from here or the registry the provider
    #: refuses to run, and the startup error names the value the server's ``/v1/models``
    #: listing declares so it can be pasted once. The listing is a CHECK, never a source —
    #: a mismatch (config says 131,072, server says 43,690) is reported loudly, and the
    #: config wins, because a per-engine figure can overstate the per-request window.
    context_window: int | None = None
    #: The operator's word that this route takes a prompt-cache breakpoint (ADR-0298), also a
    #: fact about the MODEL as served, so it lives in the model's entry like the window. Off
    #: unless set, and never inferred from the alias: ``openai/Claude4.5`` names the gateway,
    #: not the model behind it. The default model's own switch is ``Settings.prompt_caching``;
    #: an entry never inherits it, so one category's opt-in cannot reach another model.
    prompt_caching: bool = False
    #: How tools reach this entry's route (ADR-0304): ``auto``, ``native`` or ``text``, as
    #: ``Settings.tool_calling_mode`` takes them, for a route that differs from the others behind
    #: one endpoint, such as one that accepts ``tools`` and drops them with no error to learn
    #: from. ``None`` (the default) inherits ``Settings.tool_calling_mode``, never another
    #: entry's mode, and ``auto`` is resolved for this entry's own model as the global one is.
    tool_calling_mode: str | None = None

    @field_validator("reasoning_effort", mode="before")
    @classmethod
    def _normalise_reasoning_effort(cls, value: object) -> str | None:
        return normalise_reasoning_effort(value)

    @field_validator("tool_calling_mode", mode="before")
    @classmethod
    def _known_tool_calling_mode(cls, value: object) -> str | None:
        # Imported here: the providers package imports this module while it loads.
        from zakcode.providers.text_tools import TOOL_CALLING_MODES

        if value is None:
            return None
        mode = str(value).strip().lower()
        if mode not in TOOL_CALLING_MODES:
            raise ValueError(f"tool_calling_mode must be auto, native or text, not {value!r}")
        return mode

    @model_validator(mode="after")
    def _thinking_off_takes_no_depth(self) -> ZakpickModel:
        if self.thinking is False and self.reasoning_effort is not None:
            raise ValueError(
                "thinking=false and reasoning_effort contradict each other for one category "
                "('off' is not a depth); drop one of them"
            )
        return self

    @property
    def litellm_string(self) -> str:
        """The ``provider/model`` litellm id. ``local``/``ollama`` map to the ``ollama_chat``
        backend; every other source is used as the litellm provider prefix verbatim."""
        src = self.source.strip().lower()
        if src in ("local", "ollama", "ollama_chat"):
            return f"ollama_chat/{self.model}"
        return f"{self.source}/{self.model}"

    @property
    def extra_body(self) -> dict[str, object]:
        """The ``extra_body`` fragment this assignment contributes, or ``{}`` for none."""
        if self.thinking is None:
            return {}
        return thinking_extra_body(self.thinking)


def _a(model: str, effort: str, context_window: int | None = None) -> ZakpickModel:
    """A first-party Anthropic default (litellm reads ``ANTHROPIC_API_KEY`` directly)."""
    return ZakpickModel(
        model=model, source="anthropic", reasoning_effort=effort, context_window=context_window
    )


#: The conversation categories' window: a compaction TRIGGER, not the model's maximum
#: (1,000,000 on Sonnet 5.5). The compactor fires at :meth:`Compactor.threshold`, which for
#: this window and Sonnet 5.5's 16,384-token answer room (ADR-0240, ADR-0192) is 139,264
#: tokens. That caps every request's prompt, and with it the price of a turn: the whole
#: prompt is re-read on every call, at the cache-read rate when the cache is warm and at the
#: full input rate when it is not. Unpinned, the registry's 1M window puts the trigger at
#: 900,000, so a long session re-reads about 6.5 times as much on every turn before anything
#: compacts. Skill bodies still fit: the fit check needs only body + system + 16,384 <= the
#: window (ADR-0066). Raise it for a measured reason, knowing the per-turn price rises with it.
_SONNET_CONVERSATION_WINDOW = 163_840

#: Out-of-the-box defaults, since 2026-10-19: Claude for every category.
#:
#: ONE MODEL FOR EVERY CATEGORY THAT SHARES THE CONVERSATION. A prompt cache is scoped to
#: its model, and a Sonnet 5.5 thinking block can be read back only by that model, so a
#: model switch mid-conversation re-writes the whole cached prefix at full price and drops
#: the reasoning. ONE EFFORT for the same reason: changing the top-level effort between
#: requests also invalidates the cache. medium is Anthropic's starting point for agentic
#: coding. Varying depth per category needs a per-MESSAGE effort (the
#: ``mid-conversation-output-config-2026-07-01`` beta), which keeps the cache; this engine
#: does not send one yet, so every conversation category runs at one level.
#:
#: ``classify`` is the exception on both counts. It is a one-shot side-call with its own
#: short prompt, so it shares no cache: the small model at the lowest level, and no window
#: pin, since it never accumulates context to compact.
#:
#: Both ids were live-verified 2026-10-19 with a billed completion each.
#:
#: HISTORY. Before 2026-10-19 every category ran on ``openai/gpt-4o-mini``.
#:
#: THE COST/CAPABILITY TIER SPLIT COLLAPSED ON PURPOSE back then. The
#: cheap/read-only/easy-turn tier used to run on Groq's
#: fast open models; Groq was retired as a provider on 2026-09-11 under the
#: owner's 100%-OpenAI directive, so that tier had no backing provider left.
#: The four categories it served (classify, summarize, quick_code, plan) were re-pointed to
#: ``gpt-4o-mini`` — NOT an invented pin, but this module's own twice-measured conclusion
#: below, which already governed deep_code/delegate. No OpenAI model was benchmarked here
#: for the cheap categories specifically, so re-tiering (e.g. a cheaper model for classify
#: and summarize) is an OPEN, measurable question, not a settled one. Anyone re-tiering
#: should run the bench arms the way the 2026-07-29 entry below did rather than reasoning
#: from price lists.
#:
#: Why deep_code/delegate moved OFF Groq's open models in the first place — retained because
#: it is the measurement that chose gpt-4o-mini (live-verified 2026-06-18):
#:   * ``openai/gpt-oss-120b`` emits malformed NATIVE tool calls that Groq's strict parser
#:     rejects with ``tool_use_failed`` — near-deterministically on a multi-tool schema, so
#:     every hard turn died with provider_error (it is a REASONING model, so the text-tool
#:     fallback returns empty content — broken in both modes).
#:   * ``groq/llama-3.3-70b-versatile`` is also tools_unreliable natively (pseudo-XML
#:     rejected); the text protocol works for FOCUSED tasks but stalls on complex multi-file
#:     prompts, and Groq does not cache it (costly across agentic iterations).
#:   * ``openai/gpt-4o-mini`` completed the full deep-task benchmark (incl. a multi-file
#:     task) with plain native tool calling and ~85% prompt-cache hit — most reliable AND
#:     cheapest per completed task. Requires ``OPENAI_API_KEY``; a Groq-only fork should
#:     override deep_code/delegate to ``llama-3.3-70b-versatile`` with
#:     ``ZAKCODE_TOOL_CALLING_MODE=text`` (focused tasks) instead.
#:
#: RE-TESTED 2026-07-29 UNDER LEAN RULES, because the caching argument above was
#: measured against an ~8.2k-token rule block re-sent every turn. With ``lean_rules`` on that
#: block is ~0.9k, so the uncached per-turn penalty that made Groq expensive should have
#: largely vanished. It did not change the answer:
#:   * 3 bench tasks, both arms with lean rules active (ZBENCH_RULES_ROOT + ZAKCODE_LEAN_RULES).
#:   * ``openai/gpt-4o-mini``: 1/3 verified, $0.0328 total — real attempts on all three
#:     (the two failures were a tie-break and an even-length-median bug, not missing work).
#:   * ``groq/qwen/qwen3.6-27b`` (native): 0/3 verified, $0.0330 total. On 2 of 3 it wrote NO
#:     FILE AT ALL and stopped after ONE iteration ("wordfreq.py not found", "lru.py missing")
#:     — the same tool-unreliability signature as the other Groq open models above.
#: CONCLUSION: the binding constraint was never per-turn token cost, so shrinking the prompt
#: cannot fix it. Cost came out within 0.6% of each other; reliability did not move. Keep
#: gpt-4o-mini — which is why it was then the default for every category. The hand-maintained
#: Groq rate table these comments cite (``providers/pricing.py``, ``GROQ_RATES_PER_M``) was
#: DELETED with the provider; litellm prices every surviving model itself.
#: CAVEAT — this tested qwen3.6-27b NATIVE only; the ``llama-3.3-70b-versatile``
#: + ``ZAKCODE_TOOL_CALLING_MODE=text`` fork path above remains UNTESTED under lean rules, and
#: n=3 is small (gpt-4o-mini's own 1/3 did not reproduce the "completed the full benchmark"
#: claim above, so treat both numbers as directional).
DEFAULT_CATEGORY_MODELS: dict[str, ZakpickModel] = {
    "classify": _a("claude-haiku-5-5", "low"),  # one-shot JSON gate; shares no cache
    "summarize": _a("claude-sonnet-5-5", "medium", _SONNET_CONVERSATION_WINDOW),
    "quick_code": _a("claude-sonnet-5-5", "medium", _SONNET_CONVERSATION_WINDOW),
    "plan": _a("claude-sonnet-5-5", "medium", _SONNET_CONVERSATION_WINDOW),
    "deep_code": _a("claude-sonnet-5-5", "medium", _SONNET_CONVERSATION_WINDOW),
    "delegate": _a("claude-sonnet-5-5", "medium", _SONNET_CONVERSATION_WINDOW),
}

#: Categories with a LIVE routable call site in v1, so the info panel only advertises routes the
#: engine actually takes (a receipt must never claim a route it doesn't make). ``classify`` IS
#: now called (the difficulty side-call), but it is an internal meta-route that picks BETWEEN
#: quick_code/deep_code rather than running user-facing work, so it stays omitted here.
ROUTED_CATEGORIES: tuple[str, ...] = ("deep_code", "quick_code", "plan", "summarize", "delegate")

#: Plain-English labels for the internal category names (no jargon leaks to the user).
CATEGORY_LABEL: dict[str, str] = {
    "deep_code": "hard coding",
    "quick_code": "easy coding",
    "summarize": "summaries",
    "plan": "planning",
    "delegate": "delegated work",
    "classify": "classification",
}


def effective_model_entries(
    settings: object, *, zakpick: bool
) -> list[tuple[str, str, int | None]]:
    """Every model this configuration can actually call, as ``(label, model, declared_window)``.

    EFFECTIVE models, not configured ones: under zakpick a category the operator never
    overrode still routes to its built-in default, so it is listed too. The declared window
    is the model's own entry (``ZakpickModel.context_window``) or, for the default model,
    ``Settings.context_window``; ``None`` means "ask the registry". Shared by the Agent's
    startup assertion and ``zakcode info`` so the two can never enumerate differently.
    Blank models are dropped; sentinels are kept (their resolution says ``sentinel``).
    """
    entries: list[tuple[str, str, int | None]] = []
    default_model = getattr(settings, "default_model", None)
    if default_model:
        entries.append(("default_model", default_model, getattr(settings, "context_window", None)))
    fallback = getattr(settings, "fallback_model", None)
    if fallback:
        entries.append(("fallback_model", fallback, None))
    if zakpick:
        for category in sorted(ZAKPICK_CATEGORIES):
            spec = model_spec_for_category(category, settings)
            entries.append((f"zakpick '{category}'", spec.litellm_string, spec.context_window))
    for role, role_model in sorted((getattr(settings, "model_roles", None) or {}).items()):
        if role_model:
            entries.append((f"model_roles['{role}']", role_model, None))
    return entries


def model_spec_for_category(category: str, settings: object) -> ZakpickModel:
    """The effective ``(model, source)`` for ``category``: a user override else the built-in
    default. An unknown category falls back to the ``deep_code`` default (the safe, capable one).
    """
    overrides = getattr(settings, "zakpick_models", None) or {}
    spec = overrides.get(category)
    if spec is not None:
        return spec
    return DEFAULT_CATEGORY_MODELS.get(category, DEFAULT_CATEGORY_MODELS["deep_code"])


def model_for_category(category: str, settings: object) -> str:
    """The litellm model string the provider layer should build for ``category``."""
    return model_spec_for_category(category, settings).litellm_string


# ── quick-vs-deep classifier thresholds (EXPECT TO TUNE THESE) ───────────────────────
# These two numbers are the entire heuristic that decides whether a main turn runs on the
# user's cheap (quick_code) or capable (deep_code) coder. They are deliberately conservative
# *first* values, chosen to bias toward deep_code (fail UP) so a misjudged turn errs on the side
# of quality, not a broken-but-cheap result. They WILL need tuning as we gather real usage —
# treat them as the one knob to turn, and prefer adjusting these constants over adding new signals.
#
# How to know they need tuning (the signals to watch, once usage data exists):
#   * Raise (loosen) them if lots of genuinely-easy turns are landing on deep_code — i.e. cheap
#     turns we're overpaying for. Symptom: deep_code share is high but those turns rarely trip a
#     struggle signal (so they didn't actually need the strong model).
#   * Lower (tighten) them if quick_code turns frequently escalate via the soft latch (stuck /
#     doom-loop / verify-gate) — i.e. we routed too cheap and paid for it in churn before the
#     latch flipped to deep_code. Symptom: high latch rate / verify-gate failures on quick turns.
# Whatever you change, keep the fail-UP bias: when uncertain, deep_code is the safe default.
#
#: A request shorter than this many characters is a candidate for the cheap coder. ~600 chars is
#: roughly a few sentences — a typo fix, a one-liner, a small tweak — vs. a multi-paragraph spec.
_QUICK_MAX_USER_CHARS = 600
#: ...and only when the conversation is still using less than this fraction of the model's context
#: window. Past ~25% there is usually enough accumulated state (files read, prior edits) that the
#: turn is no longer "quick" regardless of how short the latest message is.
_QUICK_MAX_CONTEXT_FRAC = 0.25


def classify_main_turn(
    *,
    last_user_len: int,
    context_frac: float,
    signal_latched: bool,
    difficulty_hint: Literal["quick_code", "deep_code"] | None = None,
) -> Literal["quick_code", "deep_code"]:
    """Classify the main turn's difficulty — deterministic, offline, and biased to **fail UP**.

    Picks which of the user's two configured coder models drives this turn:

    * ``signal_latched`` (a stuck / doom-loop / verify-gate signal fired this turn, latched
      one-way) ALWAYS returns ``deep_code`` — the only promotion trigger, so a turn that starts
      cheap moves to the user's capable coder the moment it struggles. Iteration count is NOT an
      input, so steady-state tool loops stay on the cheap model until a real struggle signal.
    * ``difficulty_hint`` — a SCOPE judgment from the cheap ``classify``-model side-call
      (:func:`should_consult_classifier`), supplied when available. It OVERRIDES the length
      heuristic below, because message length is a poor proxy for difficulty (a terse "build a
      PDF reader and maker" is a deep task no character count reveals). A ``"deep_code"`` hint
      routes straight to the capable coder; a ``"quick_code"`` hint still yields to the
      context-size guard (lots of accumulated state is no longer a quick turn). Once a hint
      exists, length is NEVER used to pick ``quick_code``.
    * Otherwise (no hint — the classifier was unavailable, or a bare/legacy loop) a short
      request over a small context (under :data:`_QUICK_MAX_USER_CHARS` chars AND under
      :data:`_QUICK_MAX_CONTEXT_FRAC` of the window) is ``quick_code``; anything longer/larger
      is ``deep_code``. Those two thresholds are the legacy tuning knob.
    * Any ambiguity resolves to ``deep_code``. Never raises.
    """
    if signal_latched:
        return "deep_code"
    if difficulty_hint is not None:
        if difficulty_hint == "deep_code":
            return "deep_code"
        # A "quick" scope verdict still defers to the context-size guard.
        return "quick_code" if context_frac < _QUICK_MAX_CONTEXT_FRAC else "deep_code"
    if last_user_len < _QUICK_MAX_USER_CHARS and context_frac < _QUICK_MAX_CONTEXT_FRAC:
        return "quick_code"
    return "deep_code"


# ── difficulty side-call (the activated ``classify`` category) ───────────────────────
# The quick-vs-deep split above used to read message LENGTH, which mis-routes a terse but huge
# request ("build a pdf reader and maker") onto the cheap coder. Instead, for exactly the
# ambiguous case (short request, small context — where the length rule would say quick), the
# engine spends ONE cheap ``classify``-model call to judge the request's SCOPE and feeds the
# verdict back as :func:`classify_main_turn`'s ``difficulty_hint``. The call is made by the
# Agent (it needs a provider); these helpers are the pure policy it uses, kept here next to the
# thresholds. Failure of that call FAILS UP to ``deep_code`` — never a length-based guess.

#: JSON schema for the difficulty side-call: one enum plus an OPTIONAL skill name, so even a
#: small/fast model can emit it reliably (it is a plain JSON gate, no tools — the path Groq's
#: open models handle). ``skill`` (ADR-0035) is the catalogued skill the request is asking
#: to RUN, or null; a verdict that omits it is still valid (only ``difficulty`` is required).
DIFFICULTY_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "difficulty": {"type": "string", "enum": ["quick", "deep"]},
        "skill": {"type": ["string", "null"]},
    },
    "required": ["difficulty"],
    "additionalProperties": False,
}


class DifficultyVerdict(NamedTuple):
    """The classify side-call's verdict (ADR-0035): the routing category plus, when the
    request is unmistakably an ask to RUN one catalogued skill, that skill's exact name.

    Field incident 2026-08-26: "finish forging this skill" carried no ``/slash``
    token, so nothing in the harness knew the skill-forging skill WAS the task — no plan
    step was seeded, the coverage backstop stayed unarmed, and the model never read the
    skill before collapsing. The same cheap call that judges scope can name the skill.
    """

    category: Literal["quick_code", "deep_code"]
    skill: str | None = None
    #: Where ``category`` came from (ADR-0429): ``"model"`` (the classify model answered),
    #: ``"fast_path"`` (a long request or large context, decided deep with no call),
    #: ``"provider_error"`` or ``"invalid_output"`` (the call failed and the verdict failed UP).
    #: The loop records it on the turn's trace so a consult and its outcome can be paired later.
    source: Literal["model", "fast_path", "provider_error", "invalid_output"] = "model"


#: Bounds on the catalog shown to the classifier: enough for any real workspace, small
#: enough that the side-call stays cheap.
_SKILL_CATALOG_CAP = 60
_SKILL_DESC_CAP = 100


def should_consult_classifier(user_text: str, context_frac: float) -> bool:
    """Whether the difficulty side-call is worth a model call for this turn.

    Only the AMBIGUOUS case — a short request over a small context, i.e. exactly where the
    length heuristic would (often wrongly) pick ``quick_code`` — is worth the call. A long
    request or an already-large context is decided ``deep_code`` with NO call (the safe
    direction; length only ever fast-paths UP to deep, never down to quick).
    """
    return len(user_text) < _QUICK_MAX_USER_CHARS and context_frac < _QUICK_MAX_CONTEXT_FRAC


def difficulty_system_prompt(
    skills: Sequence[tuple[str, str]] = (), user_only: Sequence[tuple[str, str]] = ()
) -> str:
    """System prompt for the one-shot difficulty classifier (cheap model, JSON out).

    ``skills`` — the workspace's ``(name, description)`` catalog — adds the skill-intent half
    (ADR-0035): the classifier also names the ONE catalogued skill the request is asking to
    run, or null. Without a catalog the prompt is the plain scope judgment.

    ``user_only`` — the commands the operator alone may run (``disable-model-invocation:
    true``, ADR-0109) — is listed under its own heading (ADR-0127) so the classifier can NAME
    one. Left out, a request for ``/start`` has no right answer and the classifier picks the
    nearest skill the model may run (field 2026-09-10: "Start yourself as X in
    assistant mode" → ``prime``, seeded, thirty iterations inside the wrong
    skill). Named, the loop
    hands the command back to the operator instead of seeding anything.
    """
    base = (
        "You are a fast router for a coding agent. Classify the user's request by the SCOPE of "
        "work it implies, NOT by how long the message is.\n"
        '- "quick": a small, bounded change a capable coder finishes in a few steps — a typo or '
        "one-line fix, a tiny tweak, a single short function, or answering a question about the "
        "code.\n"
        '- "deep": substantial or open-ended work — building a feature, adding a module/tool, '
        "multi-file changes, design or refactoring, or anything ambiguous or ambitious.\n"
        'A request can be SHORT yet "deep" — e.g. "build a pdf reader and maker" or "add auth" '
        'are deep. When unsure, answer "deep".\n'
    )
    if not skills and not user_only:
        return base + (
            'Reply with ONLY a JSON object: {"difficulty": "quick"} or {"difficulty": "deep"}.'
        )

    def _rows(entries: Sequence[tuple[str, str]]) -> str:
        return "\n".join(
            f"- {name}: {desc[:_SKILL_DESC_CAP]}" if desc else f"- {name}"
            for name, desc in entries[:_SKILL_CATALOG_CAP]
        )

    sections: list[str] = []
    if skills:
        sections.append(
            "The agent also has these skills (name: what it does):\n" + _rows(skills) + "\n"
        )
    if user_only:
        sections.append(
            "These commands exist but ONLY the operator can run them — the agent never can, "
            "and it must not stand in for one with a different skill:\n" + _rows(user_only) + "\n"
        )
    return (
        base
        + "".join(sections)
        + (
            "If the request is asking to RUN one of these skills or commands — by name, or by an "
            'unmistakable description of what it does — add "skill": "<exact name>"; otherwise '
            '"skill": null. Never guess: a request that merely touches the same topic is null, and '
            "a request for an operator-only command names THAT command, never a neighbouring "
            "skill.\n"
            'Reply with ONLY a JSON object, e.g. {"difficulty": "quick", "skill": null} or '
            '{"difficulty": "deep", "skill": "<exact name>"}.'
        )
    )


def parse_difficulty(data: object) -> Literal["quick_code", "deep_code"]:
    """Map a validated classifier result to a routing category; anything unexpected FAILS UP.

    Only an explicit ``{"difficulty": "quick"}`` yields ``quick_code``; every other value —
    ``"deep"``, a missing/odd field, or a non-dict — resolves to ``deep_code`` (the capable,
    reliable coder), so a garbled verdict can never strand a real task on the cheap model.
    """
    if isinstance(data, dict) and data.get("difficulty") == "quick":
        return "quick_code"
    return "deep_code"


def parse_skill(data: object, known: Iterable[str]) -> str | None:
    """The catalogued skill a validated verdict names — in the catalog's casing — or ``None``.

    Only an exact (case-insensitive, leading-slash-tolerant) match against ``known`` counts:
    a name the catalog does not carry is a guess and is dropped, so the loop never seeds a
    plan step for a skill ``use_skill`` could not load.
    """
    if not isinstance(data, dict):
        return None
    raw = data.get("skill")
    if not isinstance(raw, str) or not raw.strip():
        return None
    wanted = raw.strip().lstrip("/").lower()
    for name in known:
        if name.lower() == wanted:
            return name
    return None


def parse_verdict(data: object, known: Iterable[str] = ()) -> DifficultyVerdict:
    """Both halves of a validated classifier result (ADR-0035); each fails safe on its own."""
    return DifficultyVerdict(parse_difficulty(data), parse_skill(data, known))


#: Function words that carry no skill-identifying content (>=4 chars only — shorter tokens
#: never anchor). Kept small on purpose: an over-eager list would strip real anchors.
_ANCHOR_STOPWORDS = frozenset(
    [
        "this",
        "that",
        "with",
        "from",
        "your",
        "into",
        "then",
        "than",
        "when",
        "what",
        "will",
        "also",
        "have",
        "does",
        "done",
        "just",
        "some",
        "them",
        "they",
        "only",
        "over",
        "here",
        "there",
        "please",
        "should",
        "would",
        "could",
        "about",
        "after",
        "before",
        "again",
        "need",
        "want",
        "like",
        "make",
        "take",
        "help",
        "thing",
        "things",
        "each",
        "every",
        "very",
        "much",
        "more",
        "most",
        "such",
        "same",
        "other",
        "another",
        "which",
        "where",
        "while",
        "whose",
        "been",
        "being",
        "were",
        "their",
        "these",
        "those",
        "using",
        "used",
        "uses",
        "runs",
        "running",
        "skill",
        "skills",
        "tool",
        "tools",
    ]
)
_ANCHOR_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _anchor_stems(text: str) -> set[str]:
    """4-char stems of the content words in ``text`` (``forging``/``forge`` → ``forg``)."""
    return {
        tok[:4]
        for tok in _ANCHOR_TOKEN_RE.findall(text.lower().replace("-", " ").replace("_", " "))
        if len(tok) >= 4 and tok not in _ANCHOR_STOPWORDS
    }


#: Everyday action/state words that double as skill names (``start``, ``stop``, ``test``,
#: ``review``…). They occur in ordinary sentences about anything at all — "lets start from
#: scratch" (2026-09-05, seeded a framework's user-only ``/start``, which the plan gate
#: then made the model run) — so a NAME built only from these words does not anchor on a
#: shared stem:
#: the request must reference it AS a skill (:func:`_references_skill`) or the description
#: rule must carry it. Words under 4 chars never anchor anyway. A distinctive activity
#: (research, forge, notify, deploy) is not here and still anchors on its stem (ADR-0109).
_GENERIC_NAME_WORDS = frozenset(
    [
        "start", "stop", "begin", "finish", "continue", "resume", "restart", "reset",
        "clear", "open", "close", "check", "test", "review", "build", "update", "create",
        "make", "remove", "delete", "save", "load", "read", "write", "search", "find",
        "show", "list", "help", "plan", "think", "status", "verify", "debug", "explain",
        "report", "note", "notes", "watch", "wait", "retry", "undo", "copy", "move",
        "rename", "format", "sync", "refresh", "reload", "restore", "import", "export",
        "print", "edit", "view", "fetch", "send", "answer", "reply", "respond", "focus",
        "mode", "switch", "stage", "step", "next", "back", "apply", "learn", "evaluate",
        "score", "sort", "filter", "count", "measure", "done", "complete", "cancel",
        "abort", "exit", "quit", "init", "setup", "install", "commit", "push", "pull",
        "merge", "release", "ship", "work", "task",
    ]
)  # fmt: skip
_INVOKE_VERBS = r"(?:run|use|invoke|call|execute|launch|trigger|fire)"


def _name_is_generic(name: str) -> bool:
    """True when EVERY content word of the skill's name is an everyday word — judged on the
    name's WHOLE words, never on the 4-char stems the anchor compares: stems collide
    (``reset`` / ``research`` → ``rese``), and a stem test would strip distinctive names of
    the anchor they have always had. ``create-project`` is not generic (``project``);
    ``start``, ``reset`` and ``test-report`` are.
    """
    words = [
        tok
        for tok in _ANCHOR_TOKEN_RE.findall(name.lower().replace("-", " ").replace("_", " "))
        if len(tok) >= 4 and tok not in _ANCHOR_STOPWORDS
    ]
    return bool(words) and all(tok in _GENERIC_NAME_WORDS for tok in words)


def _references_skill(request: str, name: str) -> bool:
    """True when the request names the skill AS a skill: a ``/name`` token, "<name> skill" /
    "<name> command", or an invocation verb in front of it ("run the notifier"). Hyphens,
    underscores and spaces in a multi-word name are interchangeable. Case-insensitive.
    """
    tokens = [re.escape(t) for t in re.split(r"[-_\s]+", name.strip().lower()) if t]
    if not tokens:
        return False
    nm = r"[-_ ]?".join(tokens)
    text = request.lower()
    patterns = (
        rf"(?<![\w/])/{nm}\b",
        rf"\b{nm}\s+(?:skill|command)s?\b",
        rf"\b{_INVOKE_VERBS}\s+(?:(?:the|a|an|your|my|our|that|this)\s+)?/?{nm}\b",
    )
    return any(re.search(p, text) for p in patterns)


def implied_skill_anchored(request: str, name: str, description: str = "") -> bool:
    """True when the request shares at least one content word with the skill's name or
    description (ADR-0036) — the deterministic floor under the classifier's "never guess".

    A model told "never guess" still guessed in the field: "then make one" came back as
    ``create-project`` (make = create). A skill the request is genuinely asking to RUN is
    named or described in the request's own words — "finish forging this skill" carries
    ``forg`` for ``forge-skill``; a request with no such word is a topic match at best,
    and the skill is dropped rather than seeded. Stems are 4-char prefixes so inflection
    (forging/forge, projects/project) still anchors.

    The NAME anchors on one shared stem — unless the name is made of everyday words
    (:func:`_name_is_generic`, ADR-0109): "lets start from scratch" shares ``star`` with a
    skill named ``start`` and is not asking to run it. Such a name anchors only when the
    request references it AS a skill (:func:`_references_skill`) or the description rule
    carries it. A DESCRIPTION is prose, and one shared word with prose is a topic overlap,
    not a request to run the skill: "go actually try to FETCH some of those" seeded
    ``/research`` off a description's "fetch" (2026-08-27), and the turn that followed never
    touched a tool. Two distinct description stems are required (ADR-0040) — "send the
    operator a message" still anchors a skill described that way.
    """
    asked = _anchor_stems(request)
    if not asked:
        return False
    shared = asked & _anchor_stems(name)
    if shared and (not _name_is_generic(name) or _references_skill(request, name)):
        return True
    return len(asked & _anchor_stems(description)) >= 2


def describe_zakpick(settings: object) -> str:
    """One-line, friendly summary of the live per-category routing for the info panel / ``/model``.

    Shows only categories with a real call site (:data:`ROUTED_CATEGORIES`) and uses
    ``model (source)`` form, never a raw litellm slug, with the source's display label where
    ``provider_labels`` sets one (ADR-0314). Never raises.
    """
    labels = getattr(settings, "provider_labels", None)
    parts: list[str] = []
    for category in ROUTED_CATEGORIES:
        try:
            spec = model_spec_for_category(category, settings)
            source = provider_label(spec.source, labels)
            parts.append(f"{CATEGORY_LABEL[category]} → {spec.model} ({source})")
        except Exception:  # noqa: BLE001 — the panel is diagnostic; never crash it
            parts.append(f"{CATEGORY_LABEL[category]} → (unset)")
    return "zakpick — " + "; ".join(parts)


__all__ = [
    "ZakpickCategory",
    "ZAKPICK_CATEGORIES",
    "ZakpickModel",
    "REASONING_EFFORT_LEVELS",
    "normalise_reasoning_effort",
    "DEFAULT_CATEGORY_MODELS",
    "ROUTED_CATEGORIES",
    "CATEGORY_LABEL",
    "model_spec_for_category",
    "model_for_category",
    "classify_main_turn",
    "DIFFICULTY_SCHEMA",
    "DifficultyVerdict",
    "should_consult_classifier",
    "difficulty_system_prompt",
    "parse_difficulty",
    "parse_skill",
    "implied_skill_anchored",
    "parse_verdict",
    "describe_zakpick",
]
