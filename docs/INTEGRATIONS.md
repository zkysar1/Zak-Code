# Integrations: folding in a self-learning framework

Zak Code ships **no learning policy of its own** — it does not decide what to
remember, when to forge a skill, or how to consolidate a session. Instead it
exposes a set of **substrate seams** so an external self-learning framework (for
example, a host framework) can
provide that policy *on top of* Zak Code's storage and event mechanism.

This document is the contract: what each seam is, how to plug into it, and what is
deliberately **deferred**. The division of labor is intentional —

> **Zak Code = mechanism (storage, retrieval, events, gating). The framework =
> policy (what/when/how to learn).**

so the two never fight over the same files, hooks, or learning loop.

---

## Claude Code compatibility (what's supported)

Zak Code is a **generic, behavior-free Claude-Code host**: anything built for Claude Code's extension
surface (skills, `settings.json` hooks, permissions, statusLine, output-styles) runs on it unmodified,
while the *behavior* comes from whatever plugs in. The full plan and boundary rule are in
[`docs/CLAUDE-CODE-HOST-ROADMAP.md`](CLAUDE-CODE-HOST-ROADMAP.md); this is the supported surface.

**Every compatibility surface is OFF by default at the library layer.** Each is enabled
per-`Agent` (e.g. `Agent(enable_settings_hooks=True)`) or via its env flag, so a workspace carrying
*another* runtime's `.claude/` config never changes Zak Code's behavior unless someone opts in.
**Hooks, permissions and the statusLine are the exceptions — always on (ADR-0025, ADR-0029,
ADR-0215)**: what a workspace declares there loads
unconditionally at Agent construction, with no flag, prompt, or override. A framework whose
protections ride on hooks must never silently run without them; the security floor (danger scan,
hard-deny in autonomous, provider-key scrubbing) is not a flag and always applies. The
failure this fixes was the worst kind: a Claude-Code workspace's hooks block was silently ignored
and the miss surfaced layers away as a missing hook-injected variable. Headless runs never prompt —
they print a one-line pointer and stay off. An explicit env/`.env` `true`/`false` is honored
silently everywhere, and the SDK/server defaults are unchanged.

| Surface | What's supported | Turn it on with |
| --- | --- | --- |
| **Skills** | `.claude/skills/<name>/SKILL.md` discovery; slash dispatch by skill **name** OR a `triggers:` token (case-insensitive); a CLI `/<skill> [args]` **runs immediately** — the turn's user message is Claude Code's command-expansion frame (`<command-message>`/`<command-name>`/`<command-args>`, echoing the typed token) plus the body, which is **invocation provenance**: the model can see a HUMAN typed the slash, so skills whose own rules say "user-invocable only / the model must not invoke this" execute instead of refusing (the system-prompt skills section states this contract; via `Agent.compose_skill_turn`, `Agent.invoke_skill` remains the deferred stage-context-then-run-later variant); **skill arguments** threaded either way (`<command-args>` on the human path, `[arguments: …]` on `Skill(args=…)` — the two frames stay distinct on purpose); frontmatter lists parse in BOTH YAML spellings (inline `[a, b]` and block `- item` lines — the block form is what real skill trees use); a **headless one-shot** (`zakcode cli -p "/skill args"`) dispatches identically (denied/unreadable exits 1; an unknown `/token` falls through to the model); `user-invocable: false` enforced (gates a human-typed `/x` while still allowing model→skill chaining via `Skill`); a composed turn's body is **elided from the persisted transcript once its turn ends** — the frame stays, so provenance and every reader keyed on it are unchanged (ADR-0045). | `Agent(enable_skills=True)` |
| **Hooks** | A Claude-Code `settings.json` (**and `settings.local.json`**, local-over-project) hook block, parsed verbatim: `Stop` → `TURN_END` continuation, `PreToolUse` / `PostToolUse` (incl. `additionalContext`), `SessionStart` (with `source`; what it prints reaches the model, ADR-0211), `PreCompact` (`trigger` at the stdin top level), `UserPromptSubmit` (once at the user-message boundary; its `additionalContext` is folded into that turn, ADR-0134); `$CLAUDE_PROJECT_DIR` expansion; every command security-scanned; and a Claude-Code-shaped `transcript_path` projection handed to hooks. | always on — no flag or prompt (ADR-0025) |
| **Permissions** | `permissions.{allow,deny}` `Tool(pattern)` gestures translated into Zak Code's (stronger) deny-first policy — **deny-first, tighten-only**: the catastrophic floor is preserved (ingested allows can't loosen it), a bare whole-tool deny binds **even read-only tools**, and the path-glob verb is retained (ADR-0030): `Read` denies bind reads and writes, `Edit`/`Write` denies bind writes only — CC parity. The sole authority over `.claude/` — the engine hardcodes no agent-config protection (ADR-0029). | always on — no flag or prompt (ADR-0029) |
| **statusLine** | The `statusLine` command from settings, fed session JSON per turn and rendered (cosmetic, fail-safe). | *(none — the settings block is the switch, ADR-0215)* |
| **output-styles** | A named output style (`.claude/output-styles/<name>.md`, selected via `outputStyle`) injected into the system prompt to shape generation. | `ZAKCODE_OUTPUT_STYLE` / `Agent(enable_output_style=True)` |

**Settings location.** Hooks additionally read `<workspace>/.zakcode/settings.json` (Zak Code's own
settings location); permissions, statusLine, and output-styles read the `.claude/` files only
(`settings.json` + `settings.local.json`), so a Claude-Code plug-in's `.claude/` config is what they honor.

**The guardian.** Each contract area has a generic conformance test that *never names a plug-in*, in
`tests/test_cc_conformance.py` (`pytest -m cc_conformance`); `tests/test_cc_ecosystem.py` is the
ecosystem proof — a complete, framework-agnostic Claude-Code plug-in (slash-triggered skill +
`settings.json` Stop hook + permission denies + output style + always-on rule) running end-to-end on
one Agent. No contract piece is "done" without a test that proves it generically.

---

## The seams

### 1. Lifecycle hooks (the automation backbone)

`zakcode.hooks.HookManager` fires session-lifecycle events that a framework hooks
its prime / encode / serialize automation onto. None can block or rewrite a turn
(every failure is isolated), and all but one are **observe-only**: a hook runs for
its side effects. The one that also speaks is `SessionStart` (ADR-0211): what a
`SessionStart` **shell** hook prints on exit 0 (plain stdout, or the JSON
`hookSpecificOutput.additionalContext`) is handed to the model once, as a `[hook]`
user message where the hook fired, which is what Claude Code does with it. A hook
that fails, times out or prints nothing says nothing.

| Event | Fires | Typical framework use |
| --- | --- | --- |
| `SessionStart` | on the first turn of a session (`source` = `startup` or `resume`), and again after every compaction (`source` = `compact`) | "prime" — load durable state into the framework's working memory; after a compaction, tell the model what the summary lost |
| `PreCompact` | before the transcript is compacted (auto or `/compact`) | serialize learning state before context is dropped |
| `SessionEnd` | on `Agent.aclose()` | "encode" — consolidate the just-finished session |
| `OnSkillSelected` | when a skill is used (via `Agent.invoke_skill`); `data` = `{skill, query, source}` | learn **habitual skill preferences** — record `(query → skill)` to bias future selection (e.g. via a bandit + the `PreLLMCall` hook) |
| `ObservationReceived` | Zak Code's own event: once per accepted `change`, `farewell` or `urgent` frame on the served run's `POST /observe`, after the frame is staged; `data` = `{kind, observation_path}`, `kind` says which of the three it is, and for an `urgent` frame `observation_path` is the urgent queue's file (`.observation-urgent`), not the single-slot inbox's. Declare it in `.zakcode/settings.json` | wake the framework's sleeping loop when its world changes, a body ends or an urgent event arrives. Its exit code is read: 0 reports the wake `delivered`, anything else `dropped` (ADR-0270, ADR-0328, ADR-0384) |

Register in-process:

```python
agent.hook_manager.register_lifecycle(HookEvent.SESSION_START, my_prime_fn)
```

…or as a shell hook (the framework's scripts), which receives a JSON
`LifecyclePayload` (`event`, `session_id`, `cwd`, `data`) on **stdin**:

```python
HookSpec(event=HookEvent.SESSION_START, command=["bash", "scripts/prime.sh"])
```

The tool-gate pair (`PreToolUse` / `PostToolUse`) is also available and can **veto**
or **rewrite** a tool call (exit code `2` = block; stdout JSON may rewrite
arguments) — the seam for runtime guardrails.

**Turn-end continuation (`Stop`).** A `Stop` hook (Claude Code's name; it maps to the
`TURN_END` seam) fires when a turn would otherwise end. Returning
`{"decision": "block", "reason": "…"}` (or exit `2`) **vetoes the stop and re-enters the
loop** with `reason` as the next instruction — the mechanism a perpetual / autonomous
framework uses to keep itself running. Always on for the main loop when a `Stop` hook is
registered (sub-agent loops are never vetoable); vetoes are unbounded — the hook stands
down, and the cost budget is the hard bound. A `reason` that names a skill re-entry
(`Skill('orchestrate') with args='loop'`, `Skill(skill=…, args=…)`) is **delivered as
that skill** (ADR-0187): the loop composes it — command frame with the reason folded in,
page 1, plan steps — instead of relaying the instruction; after three such vetoes with no
skill run and no lap of real work between them (ADR-0438: three successful calls, or one the
turn had not made before) the next ends the turn `veto_stall` and arms the autonomous-loop
sentinel wake-up when none is held. While the provider answers nobody, such a veto adds nothing
to a conversation that still holds the whole skill (ADR-0490). Any other reason is relayed as a
`[harness] Hint:` line, unbounded.

### 2. Per-turn context injection (`PreLLMCall`)

A **context hook** contributes background text before each model call. The loop
folds it into an *ephemeral* tail message — appended after all real history, never
persisted, and **fenced + defanged as untrusted** (`<injected_context>…`) — so the
cached system+history prefix is untouched (prompt-cache safe) and recalled content
is never treated as instructions. One exception, measured and never guessed (ADR-0193):
a provider that reuses only a WHOLE earlier prompt gets nothing from a shared prefix, so
once a session has watched such a provider read back a tail-less prompt, the whole tail —
hook context, the turn's prompt context and the plan reminder — rides every OTHER model
call there (the turn's first call always carries it). Background text still reaches the
model on the next call; a hook that must be seen on every call is the wrong seam — gate
the action with a `PreToolUse` hook instead.

```python
agent.hook_manager.register_context(lambda payload: retrieve_relevant(payload.user_text))
```

Shell context hooks get the `LLMContextPayload` (`user_text`, `cwd`, `iteration`) on
stdin and return the text to inject on stdout (plain, or `{"context": "..."}`) — a
direct home for a `lookup.sh`-style retrieval script.

**Built-in convenience (opt-in).** `Agent(enable_context_gathering=True)` registers a
deterministic gatherer (`zakcode.context`) on this seam: it injects relevant
*current-workspace* context **every turn** — deterministic collectors plus a swappable
`RelevanceClassifier` (a zero-model heuristic by default; `context_classifier="model"` ranks with
one cheap model call per turn, fail-soft to the heuristic; a fine-tuned model drops in behind the
same Protocol later). It is *within-session* context assembly,
distinct from the cross-session memory below; off by default, so the clean substrate ships no
gatherer. `context_signal_log=<path>` appends each turn's offered-vs-used relevance signal as JSONL
— the training data for a learned ranker (`context_signal_judge=True` labels `used` via a cheap-model
judge that also catches *in-context* use, not just explicit references). Train one with
`train_relevance(<log>)` and point
`context_classifier_weights` at it to rank with your own model (fail-soft to the heuristic) — the
whole loop, dependency-free.

### 3. Skills (`.claude/skills/<name>/SKILL.md`)

The skills loader discovers Agent-Skills-format `SKILL.md` files from, in increasing
precedence: bundled → `~/.config/zakcode/skills` → `<workspace>/.zakcode/skills` →
**`<workspace>/.claude/skills`** (the last for Claude-Code
compatibility). The frontmatter parser reads `name`/`description`/`version`/
`allowed-tools` and **tolerates any extra keys** (`user-invocable`, `triggers`,
`forged`, …). The `name` + `description` catalog goes into the cacheable prompt tier;
the body loads on demand. A settings file can shorten or hide a skill's line in it with
Claude Code's `skillOverrides` (ADR-0475), which leaves the `SKILL.md` as it is.

A framework can **author** skills two ways: write `SKILL.md` files directly (they
are discovered next session), or call `zakcode.skills.save_skill(...)` (validates a
kebab-case name so the write can never escape the skills dir). Zak Code's own
`save_skill` tool (enabled with `enable_skills`) lets the *model* author skills the
same way.

### 4. Rules (`.claude/rules/*.md`)

Always-on, operator-authored Markdown guidance discovered from bundled → user →
`.zakcode/rules` → **`.claude/rules`** (last wins) and rendered into the **stable,
cacheable** prompt tier — the Claude-Code `CLAUDE.md` model. Bounded by a total char
budget so a large rules dir can never blow the context window. Sub-agents inherit the
parent's rules. (For *on-demand* rules a framework loads selectively, keep them as
files its skills read via the file tools rather than relying on always-on injection.)

### 5. Memory — bring your own (the harness ships none)

Cross-session **memory is the host framework's job, not the harness's** (see
[`docs/PERSISTENCE-BOUNDARY.md`](PERSISTENCE-BOUNDARY.md)). The harness records the transcript
(`SessionStore`, powering `/resume`) and exposes the **generic seams** a framework attaches its own
recall/store to — it ships no store, no recall, and no `remember`/`recall` tools. To add memory:

- **Recall** — register a `PreLLMCall` *context hook* (seam #2) that returns the text to fold into
  the turn (your store's relevant hits). The loop fences it as untrusted, prompt-cache safe.
- **Encode / prime** — use the `SessionStart` / `SessionEnd` / `PreCompact` lifecycle hooks (seam #3)
  to load and consolidate your store at session boundaries.
- **Model-facing store/fetch** — register your own `remember` / `recall` *tools* on the tool registry.
- **Secrets** — redact at your write/recall boundaries with `zakcode.secrets.redact_secrets`
  (`docs/GUARDRAILS.md` §6); the loop also defangs injected context.

### 6. Permissions & deny rules

The deny-first gate (`PermissionPolicy`) enforces every privileged call in the core.
Operator/project deny **regexes** (`ZAKCODE_DENIED_COMMANDS`, compiled via
`compile_deny_patterns`) are *appended* to the built-in blocklist — they can only
ever **tighten** the verdict, never remove a baseline footgun. A `PreToolUse` hook
can additionally veto any call.

### 7. Local-model robustness (`tool_calling_mode`)

`TextToolCallingProvider` gives models without native function-calling tool use via a
text protocol (auto / native / text). A framework targeting self-hosted Llama/Qwen/
Mistral can rely on tools working regardless of the model's native capability.

---

## Mapping a host framework onto the seams

| Framework need | Zak Code seam |
| --- | --- |
| prime context at session start | `SessionStart` lifecycle hook |
| retrieve relevant memory per turn | `PreLLMCall` context hook (shell `lookup.sh`) |
| encode / consolidate after a session | `SessionEnd` lifecycle hook |
| serialize before compaction | `PreCompact` lifecycle hook |
| learn which skill to use for a task | `OnSkillSelected` lifecycle hook (record) + `PreLLMCall` (bias) |
| runtime guardrail that can block a tool | `PreToolUse` hook (exit 2) |
| keep an autonomous agent running (perpetual loop) | `Stop` hook → `TURN_END` veto + continuation |
| skills (read + author) | `.claude/skills` loader + `save_skill` |
| rules / conventions | `.claude/rules` loader |
| durable cross-session store | bring your own (harness ships none); wire it behind the recall/encode hooks |
| path-scoped / command denies | `denied_commands` grammar + `PreToolUse` veto |
| run on self-hosted models | `tool_calling_mode` text fallback |

---

## Now supported (previously deferred)

Two pieces the original fold-in scoped out are now built — together they are the spine of
running an autonomous framework on Zak Code:

- **Turn-end continuation ("never terminate").** A `Stop` hook can veto turn-end and inject a
  continuation (seam #1) — always armed on the main loop. This is the perpetual-loop engine.
  A continuation naming a skill is delivered as that skill; a re-entry nobody runs is fenced
  with a wake-up behind it (ADR-0187).
- **`settings.json` hook ingestion.** A Claude-Code `settings.json` hook block is parsed verbatim
  (`zakcode.hooks.settings_loader`): event names mapped (`Stop` → `TURN_END`, `PreToolUse`, …),
  `$CLAUDE_PROJECT_DIR` substituted into each argument (a project directory with a space stays
  one argument, quoted or not), every command security-scanned; always on (ADR-0025).
  Read from `.claude/settings.json`, `.claude/settings.local.json`, and `.zakcode/settings.json`.

## Still the framework's job (the host won't do these — by design)

- **The `mind_api` (or any) background daemon.** Zak Code does not spawn or manage a framework's
  background services; the framework owns its own process lifecycle (e.g. start it from a
  `SessionStart` hook). The host stays generic — the boundary, and the broader plan to make Zak
  Code a faithful Claude-Code host, are in [`docs/CLAUDE-CODE-HOST-ROADMAP.md`](CLAUDE-CODE-HOST-ROADMAP.md).

---

## Clean-room note

Zak Code's skills/rules formats are re-expressed from the **public** Anthropic Agent
Skills spec, not copied from any framework's skill bodies. A framework's own content
(skill bodies, scripts, prompts) stays in *that* framework's repo and is loaded at
runtime through these seams — never vendored into Zak Code core. See
[`docs/GUARDRAILS.md`](GUARDRAILS.md).
