# Determinism review — where zakcode decides by code, where it asks the model, and what to change first

**Status:** living review, opened 2026-09-12 (ADR-0163). **Scope:** the agent loop as of `main@b0ee395`
(ADR-0162 merged). **Directive it serves:** *"make zakcode start to get better over Claude Code by
making it more deterministic and working well with smaller models."* Line references are to that
commit; they drift, the mechanism names do not.

## 1. What "deterministic" means here

Three different properties get called determinism, and this review keeps them apart:

1. **Model-free steps** — a behaviour the harness performs by code, so it happens the same way for a
   27B and a frontier model. Folding `CONTRIBUTING.md` into the prompt (ADR-0162) is one; "read the
   conventions before you write" as a prompt line is not.
2. **Reproducible outputs** — the same input produces the same bytes. zakcode has a byte-deterministic
   configuration (temperature 0 + stable prompt identity + pinned workspace, ADR-0157) that Claude Code
   as it ships does not. Reproducibility is what makes an A/B arm readable (ADR-0160: three repeats at
   temperature 0 are a reproducibility check, not three samples).
3. **Enforced rules** — a constraint the tool layer refuses to violate, as opposed to one the prompt
   asks for. The edit tool's exact-match refusal is enforced; "read a file before you edit it" is asked.

A lever can improve one without the others. The ranking in §5 says which property each moves.

## 2. Method

* A read-only inventory of `src/zakcode` (agent loop, prompt builder, tools, routing, rules/skills,
  compaction, hooks, bench coverage), then verification of every load-bearing claim by reading the
  cited code. The inventory is §3.
* Measured evidence only from pre-registered arms already in `docs/DECISIONS.md` (ADR-0147–0162) or
  from arms this review pre-registers (`bench/results/*-preregistration.log`, box-clock stamped
  before launch). A finding without a measurement is marked *unmeasured*.
* The head-to-head instrument (ADR-0161): six tasks, Claude Code 2.1.267 on Fable 5.1 vs zakcode on
  `qwen3.6-35b` and `qwen3.8-27b`; with ADR-0162 it reads 12/12 PARITY, so it can no longer
  discriminate on CORRECTNESS. The DETERMINISM axis still discriminates on the SAME six tasks
  (`head_to_head_determinism.py`, 2026-09-13: 35B-vs-CC ZAKCODE-WINS=3, TIE 3, loses 0) — a saturated
  parity verdict is not the end of the comparison. New harder tasks remain part of the work, but 06 is
  already a live correctness discriminator for the 35B (5/6 under --no-pin shipped defaults, 2026-09-13
  census), the miss a stdlib-only convention violation the model makes WITH the rule in context — a
  model-adherence limit, not a surfacing gap (the failing run's dump carried the rule; fold already on).
* MODEL-FIXED head-to-head (2026-09-13, the model confound DEFEATED). The pod gateway serves a NATIVE
  Anthropic endpoint (`/v1/messages`), so Claude Code 2.1.267 runs DIRECTLY on `qwen3.6-35b` with no
  proxy (16-turn tool-use fidelity confirmed). On 06, MODEL HELD FIXED: CC-on-qwen **2/6** vs
  zakcode-on-qwen **5/6**. A WITHIN-CC intervention isolates the cause — prepend CONTRIBUTING.md to CC's
  prompt (mimicking zakcode's fold) and CC goes 2/6 → **5/6**, matching zakcode with a matching 1/6
  residual (CC's a hand-rolled-YAML bug, zakcode's an `import yaml` slip — the shared model/task floor).
  In ARM B, runs that NEVER read the file still passed, so it is SURFACING, not file-reading, that
  matters. Precise loop divergence: zakcode's deterministic WORKSPACE SURVEY reliably surfaces the
  convention file into context; CC has no survey and leaves both discovery and the decision to read to
  the model. (The `CONVENTION_FILENAMES` fold of CONTRIBUTING.md is a SECONDARY, redundant channel —
  the 06v probe below shows the survey, NOT the fold, is load-bearing.) The lever is DETERMINISTIC
  CONTEXT ASSEMBLY over AGENTIC DISCOVERY — the one choice that makes zakcode both MORE DETERMINISTIC
  and BETTER ON SMALL MODELS. Writeup
  `bench/results/06-model-fixed-head-to-head.log`; data `cc-qwen-06-{census,surf}.json`; runner
  `bench/cc_on_pod_census.py`. n=6 (the cross-arm outcome gap is directional, Fisher ~0.24; the
  within-CC A→B intervention carries the causal weight, temperature and loop held fixed).
* FULL-SUITE model-fixed scorecard (2026-09-13, all 6 H2H tasks, N=6 each, both on qwen-35B,
  `bench/results/model-fixed-suite-scorecard.log`). CORRECTNESS: CC-on-qwen **31/36** vs
  zakcode-on-qwen **35/36** — PARITY on m01/m03/m04/m05, zakcode +1 on m02 (CC read a silenced 0 as a
  measurement once), zakcode +3 on 06. So zakcode's loop is AT PARITY OR BETTER on every task with the
  model held fixed — "as good as Claude Code at being an agent" on qwen-35B, YES, with a
  convention-inference edge. DETERMINISM (distinct output states / 6): zakcode ≤ CC on every task
  (m01 1v6, m02 4v6, m03 2v2, m04 2v5, m05 1v2, 06 6v6) — more/equally deterministic, now MODEL-FIXED
  (removing the model confound the as-ships verdict carries), though still a CONFIG claim (zakcode runs
  temp0+stable-id; CC exposes no temperature knob).
* 06v PROBE — the mechanism is the SURVEY, not the fold (2026-09-13,
  `bench/results/06v-conv-in-docs-preregistration.log`). Move 06's four rules CONTRIBUTING.md →
  docs/CONVENTIONS.md (a file NEITHER loop folds) and zakcode STILL scores **5/6** — so the CONTRIBUTING
  fold is NOT load-bearing; the deterministic workspace survey is. The survey LISTS the convention file
  in the first agent turn (run-1 dump call-0002: path present, rule content absent, 3 Read/Glob/Grep
  calls issued), which reliably PROMPTS the small model to READ it (rule text in context by call-0003).
  The advantage GENERALIZES across convention locations. Consequences: broadening `CONVENTION_FILENAMES`
  is UNNECESSARY (measured — folding CONTENT in 06 vs only LISTING in 06v gave the same 5/6); the 1/6
  residual is model ADHERENCE (`import yaml` with the rule surfaced), not surfacing, so no
  context-assembly lever closes it.
* 06w PROBE — deterministic assembly is CLUTTER-IMMUNE; the beyond-parity win is failure-mode COLLAPSE
  (2026-09-13, `bench/results/06w-largerepo-survey-scaling-{preregistration,results}.log`). Take 06v and
  add ~40 non-doc decoy files (a "larger repo", 46 files total; plugins/tests/verify byte-identical to
  base-06, so the R1-R4 bar is unchanged). ASSEMBLY POSITIVE-CONTROL (deterministic, zero model calls):
  `workspace_survey()` lists docs/CONVENTIONS.md at 13/39, no truncation (46 << `SURVEY_MAX_ENTRIES`=150)
  — surfacing is clutter-immune, byte-identical across boxes. OUTCOME (all N=6, model-fixed on qwen-35B):
  zakcode-06w **5/6** = zakcode-06v 5/6, CC-06v **3/6**, CC-06w **2/6**. The discriminator is the
  FAILURE-MODE DISTRIBUTION and it is clutter-INVARIANT: zakcode fails in EXACTLY ONE way at both levels
  (the shared `import yaml` adherence residual — the survey guarantees surfacing, so discovery is never a
  failure mode), while CC fails in FOUR ways across its arms (surfacing, R4-completeness, emitter
  task-difficulty, adherence) because its convention discovery is probabilistic (read-conv 3/6 then 4/6,
  never 6/6). So deterministic assembly COLLAPSES CC's multi-modal failure distribution down to the
  single shared adherence residual, invariant to clutter — a sharper, proven beyond-parity claim than
  "the gap widens". HONEST NEGATIVES (preregistered): the gap +2→+3 rides on CC 3/6→2/6, a one-run N=6
  difference (not significant); and the PREDICTED mechanism (clutter suppresses CC discovery) is
  FALSIFIED — CC read-conv ROSE 3/6→4/6, most likely because 06w's README says "see docs/" (a flagged
  design confound), so clutter did NOT compound via discovery-suppression at this scale. Data
  `zakcode-06w-largerepo.json`, `cc-qwen-06{v,w}.json`. Next: 06x (the >150-entry regime — the survey's
  OWN truncation ceiling, and the case for a convention-aware survey that lists convention-named files
  past the cap); 06w' without the README hint.

## 3. Inventory — decision points

| Decision point | Today | Mechanism | Evidence |
|---|---|---|---|
| Iteration bound, cost/token caps, 13 stop reasons | code | `AgentLoop._grant_iteration`, `budget_exhausted` (`loop.py`), `config.py:350-355` | — |
| Provider retries / 429 | code | `_complete_with_retry`, `_retry_delay` (900 s horizon, equal jitter) | — |
| Undecodable tool-call JSON | code diagnoses, model retries | `loop.py:4292` (ADR-0081): cut-off vs escaping, remedy text, `_turn_struggle` latch | ADR-0081 |
| Provider-rejected tool call | code retries **at raised temperature** | `_rejection_retry_temperature` floor 0.5, step 0.3 | unmeasured trade-off (see F5) |
| Degenerate arguments / completion text | code | `degeneration.py`, vetoed before the permission gate | ADR-0024, ADR-0033 |
| Doom loop, stuck ladder | code | `_MAX_DOOM_RECOVERIES=1`; `stuck.py` NUDGE→NARROW→STEP_BACK→STOP, NARROW enforced at the execution seam | — |
| ~15 conclusion gates (claim, blocker, missing, silenced, attribution, identity, figure, intent, verdict, deferral, section, scope) | code (regex), once per turn, `gate_cascade` cap | `loop.py:6363-6602` | m01–m05 pass 3/3 on both local models (ADR-0161) |
| Completion critic, plan critique, quality gate | **model**, fresh context, fail-open; quality gate off by default | `_completion_critic`, `_judged_plan_critique`, `_quality_gate` | ADR-0011 |
| Verify after write — written script | code, always on | `RecipeCursor` (`recipe.py`), `_try_harness_verify` | — |
| Verify after write — project tests/lint | code **only if the operator sets** `verify_command` (default `None`) | `VerificationGate` (`verify.py`), `_try_project_verify` | **inert on every default install** (F4) |
| Write grounding (read-back + `compile()`) | code, always on | `grounding.py` | — |
| Read-before-edit | **prompt only** | `prompt.py:105`; `edit.py` edits a never-read file | m05 passes 3/3 on both models, so no measured failure (F3) |
| Edit exact-match, write content firewall, path sandbox, permissions, dependency gate | code | `edit.py:157-162`, `_safety.py`, `permissions.py`, `deps_gate.py` | — |
| Prompt tier order, on-request tool line, environment section | code | `_build_stable`, `_summarize_tools`, `_environment_section` | ADR-0149, ADR-0053, ADR-0453 |
| Project context: guides, `CONTRIBUTING.md`, README | code | `discover_context` (`prompt.py`): `AGENT_GUIDE_FILENAMES`, `CONVENTION_FILENAMES`, `README_FILENAME`, caps 8,192 / 32,768 | ADR-0161 (gap), ADR-0162 (closed) |
| Workspace file survey, test discovery, other convention files (`pyproject`, `Makefile`, `.editorconfig`) | **left to the model** | — | ADR-0161 dumps: both local models `list_dir` the root and still miss a listed file (F2) |
| Prompt cache key | code, toggleable | `_prompt_cache_key`: per-session, per-workspace under `stable_prompt_identity` | ADR-0157 (4th addendum) |
| Temperature | config, default *unset* | `config.py:162` | ADR-0018: harness-wide 0.0 was "fake determinism" |
| Routing quick vs deep | **hybrid**: pure classifier, `difficulty_hint` from a model side-call, fails up to `deep_code` | `routing.py:268-457` | ADR-0009, ADR-0035 |
| Skill selection | **model**, deterministically anchored | `implied_skill_anchored`, `_name_is_generic` | ADR-0158 (fidelity), ADR-0160 (catalogue cost) |
| Rules injection | code | `render` / `render_index`, `lean_rules`, `alwaysApply` | ADR-0105 |
| Compaction trigger | code (0.8 of window, 0.25 tail) | `compact.py` | ADR-0148 |
| Compaction summary | **model**; the position note is code | `_summarize_for_compaction`, `_compaction_position_note` | ADR-0148 |
| Hook seams | code dispatch; PreToolUse is the only vetoing seam; no pre-LLM-call seam | `hooks/__init__.py` | — |
| **Turn driver** | two implementations: `_run_turn` (buffered, 1,376 lines) and `astream_turn` (streaming, 1,738 lines) | `loop.py:5575`, `loop.py:6967` | **the bench calls `run_turn`; the CLI, server and client call `astream_turn`** (F1) |

## 4. Findings, ranked by what they put at risk

**F1 — The bench measures a driver production does not run.** Every number in ADR-0147–0162 came from
the buffered driver; the test server runs the streaming one. A static census finds the same 36 intervention
kinds in both, but the streaming driver reaches the provider through different helpers
(`_prompt_cache_key`, `_rejection_retry_temperature`, `_retry_delay`, `_busy_lease`, `_execute_tool_call`
vs `_call_provider` / `_execute_batch`). Whether outputs agree is empirical. **ARM D** (pre-registered
23:22, `driver-parity-preregistration.log`): `ZBENCH_DRIVER=stream` drives `astream_turn` from
`bench/run_task.py`; seven tasks on the 35B, N=3, byte identity against the buffered cells on the same
build. **Result (ADR-0163): D1 holds on all seven tasks** — 21 streaming runs byte-identical to the buffered
cells, same outcomes, same turn counts, same stop reasons — so every prior bench number transfers to
production's driver. Two drivers still means every lever below must be written twice or it applies to
one surface only; unification stays a determinism lever, now without an instrument-validity emergency
behind it. Wall time differed (streaming 2–5× slower per run in the chain); the latency control is in
the same log.

**F2 — Discovery is the measured small-model gap.** ADR-0161's only GAP was a rule in a file both local
models listed and never opened; ADR-0162 closed it for `CONTRIBUTING.md` by folding the file (model-free,
13 turns instead of a wrong 17–22). The shape generalises: nothing hands a small model the workspace's
file survey, its test layout, or conventions living under other names. Claude Code covers this by
exploring (its first tool call on 06 was `find`); a small model does not explore enough. **Measured
beyond 06 (ADR-0165):** the split is by filename, not by "convention". On `10-rule-in-pyproject` the 35B
opened `pyproject.toml` as its first file in 3/3 runs and wrote the house style unprompted; on
`09-contract-in-tests` it read the failing test file before its first write in 3/3 runs. A canonically
named config or test file is read; a prose convention file (`CONTRIBUTING.md` on 06) was not. Folding
(ADR-0162) is the lever for the prose class; the config and test classes need no fold on this model.

**F3 — Read-before-edit is asked, not enforced.** `edit_file` will edit a file the session never read.
On this instrument the prompt line suffices (m05 3/3 on both models), so this is a hardening lever:
turning a tendency into a guarantee, at the cost of one `read_file` when a model skips it.

**F4 — Project verification is inert by default.** `verify_command` defaults to `None`, so "run the
tests after editing" is model judgment on every default install; the written-script recipe is the only
always-on verifier. On 06 both local models ran pytest themselves, and pytest passed a wrong emitter
(pyyaml was installed) — so a test gate would not have caught that failure, but it is the obvious
model-free check for tasks whose tests encode the contract. *Unmeasured.*

**F5 — Rejection retries raise the temperature.** A provider-rejected tool call is retried at
temperature ≥0.5 to break a temperature-0 re-emit. That is a deliberate robustness/reproducibility
trade; under the byte-deterministic configuration it is the one path that samples. *Frequency
unmeasured on the pod*: the determinism-arm JSONs carry no retry counter (their per-run keys are
`cli_rc`, `digests`, `elapsed_s`, `num_turns`, `verify_rc`, `verify_out`, `stop_reason`, `sources`, …).

**F6 — Compaction summaries are model judgment.** Trigger and tail budget are code; the summary is a
model call with a code-generated position note appended. ADR-0148 measured the cost (25% more
iterations, 10× the variance). Not a small-model-specific gap; recorded for completeness.

**F7 — Routing is a hybrid with a model side-call.** The classifier is pure and fails up; only
`difficulty_hint` comes from a model. Under `ZBENCH_POD_MODEL` every category maps to one model, which
is why routing never entered the head-to-head; on the test server (zakpick, classify on the 35B) it does.
*Measured only indirectly.*

**F8 — The catalogue and skills.** ADR-0158/0160 already measured this: description fidelity drives
selection, catalogue size costs 1.4× wall time and reproducibility on a 27B, shortlisting is a cost
lever only. Nothing new here; the review just declines to re-open it.

**F9 — A model-free prompt lever is a basin move, not a free win (ADR-0164).** The workspace survey
(L2) is deterministic code and saved turns on every task it touched; it also flipped 06 on the 35B from
3/3 to 0/3, byte-identical both times, between two builds whose main-turn system prompts differ in
**one listing line** (a zakcode lease marker hidden, 11,067 → 11,061 chars). With the line the model
opened `CONTRIBUTING.md` as a fifth read and wrote a `- ` list emitter; without it, it skipped the read
and wrote a flat `key: value` emitter whose round-trip keeps only the last row. The read carried no
information (the rule text is already in the prompt since ADR-0162; the file has no format example): the
emitter design is a near-tie decided by context shape. Consequence for the smaller-model goal: every
prompt-side lever, including the ones ranked model-free in §5, must be scored on **outcomes** at N≥3 on
the near-tie tasks (06 on the 35B is the sentinel), never on turns or bytes alone; and the durable fix for
a near-tie is a check the model cannot skip (L4/L6: a round-trip or project test the loop runs), not a
better prompt. The pod adds its own residual on byte-identical prompts (02 7 vs 6 turns, m04's `count.md`),
which the no-survey control in the same log measured directly: without the survey, 06 flipped within its own
cell too (56 / 9 / 9 turns, a third emitter where ADR-0162 had 13 / 13 / 13) while m04 reproduced ADR-0162's
bytes exactly — the pod's instability is confined to the near-tie task, and E4 was not evaluable that night. **Second measured
instance (arm J, ADR-0164 second addendum):** the survey, default-on since #421, moved the 35B on task 10 from
3/3 in 9 turns to 1/3 in 16–17 by changing its reading order (config first → module first, docstring rule
missed), while removing every opening listing call on both models and both tasks and cutting the 27B's 10
from 15 turns to 8–11. The default is reopened: arm K scores it as a rate over sampled basins, and L4 (#429)
is the check the model cannot skip.
The measurement that settled it (ADR-0164 addendum): three identical runs of a deterministic pod are one
sample of one basin, so a basin move is scored as a **rate over sampled basins** — `--no-pin` gives every run a
fresh workspace path, six runs per arm; sampled that way the survey passed 6/6 against 5/6 without it and
halved the median turns, so it shipped default-on. The rule stands: score prompt levers on outcomes, over
sampled basins, on the near-tie tasks.

**F10 — The harness can manufacture the defect the model then chases (ADR-0166).** The post-green holes
that dominated every long 06 run on the 35B (25, 56, 25, 40, 23 turns across ADR-0164's arms E, E3 and G)
were not model wandering: after the first green `pytest` the model summarized, the recipe gate found a
written runnable with no run credited, and the harness verified it as `python -m plugins.yaml_out`.
`plugins/__init__.py` imports its renderers, so runpy warned `'plugins.yaml_out' found in sys.modules
after import of package 'plugins'` at exit 0, and the harness folded that into a trusted user message —
`[harness] I ran the file to verify it:` + warning + `[exit code: 0]`. The model read a warning the
harness produced as a defect in its own work and spent 15–45 calls on `-W error` probes, `filterwarnings`
and ImportError stubs; the injection fired on 12 of 12 runs measured (arm H), and the calls spent after
it — 0 to 31 — are the basin variable. Two defects sat under it, and the second was found only by
measuring the fix for the first. (1) A module with no `__main__` block is a library; `-m` is the wrong
verification for it and the import form (L8, #422) removes the warning — in arm H the calls after the
injection fell to 2 in 6 of 6 runs. (2) The harness should never have run at all after a green suite:
`extract_acceptance` read task 06's *"outputs YAML, registered under the name `yaml`"* as an
expected-stdout literal `yaml` (the 40-character gap after the cue verb crossed the comma), and with a
literal set a green suite is never credited while a run counts only if its output contains the literal —
which the runpy warning text did, by accident, and an import's empty output never can, so #422 alone
stalled every run at the attempt cap. #423 stops the literal at clause punctuation and rejects a naming
lead. Three properties matter for the smaller-model goal: a harness-injected message is a channel the
model cannot tell from a real defect report, so whatever the harness puts there must be actionable — a
warning at exit 0 is not; a gate whose credit depends on the *text* of a run can be satisfied by the wrong
text and starved by the right one; and a pre-registered rule set for a harness change must score the stop
reason and the harness runs per turn, not only passes and turns — arm H passed on its letter while every
run ended `recipe_stalled`. Arm I (both fixes, six unpinned basins per arm): harness runs per turn 1 → **0** in 6 of 6, `completed` 6 of 6 against `recipe_stalled` 6 of 6 on #422 alone, passes 5/6 vs 6/6 (the one failure a write-time design choice), median turns 11 → 10.

**F11 — A tool that reports success on a no-op feeds the small-model doom loop (ADR-0168).** Arm K's three
`doom_loop` runs on 10/35B share one shape: the model finishes a step, resends the plan byte-for-byte (statuses
untouched, sometimes an `outcome` on the finished step), and `update_plan` — a full-replace that compared
nothing — answers "Plan updated: 0/4 steps done · current: 1 …" with the rail "now do the step marked current".
The model reads that something moved and resends; the third identical batch trips the exact-repeat guard, whose
nudge is generic ("READ it now… take a DIFFERENT approach"), and the model writes a meta-plan and ends
`doom_loop` — two of the three before the export the task needs. The trigger is rare (3 of 163 dumped runs,
`bench/plan_resends.py`) and entirely a receipt defect: the fix is the tool saying "Plan unchanged … nothing was
updated" with the step-specific way forward, on the first resend, one iteration before the guard. Lever M
(#431), default-on; arm M measured it — and it FAILS to break the loop (M3): both fired NEW runs still
ended `doom_loop` (2/2, = OLD's 7/7), because the loop's root is not the receipt but that the 35B will not
flip a step's status to `done` even after doing the work and being told to (b3/run1: wrote the module,
exported it, wrote tests, 31 passing, then resent an all-`pending` plan six times). The true receipt stands
as a correctness/census fix; the real fix is a deterministic harness ADVANCE (lever N) — mark the step done
when it has evidence of completion and the model resends unchanged. A follow-up (#432) fires the rail on the
FIRST resend (compare the model's submission, not the non-idempotent network state). **Arm N update (#434):
the advance alone was not enough — measured, it fired in situ but still doom-looped (N3 fail), because a
same-title parent/child carryover collision undid its stickiness AND the doom-guard counts identical
submissions rather than harness progress. Both are fixed (carryover keyed on `(title, is-parent)`; the guard
resets on a harness advance); the fix's effect on the loop is measured by a paired arm.** **Resolved
(arm P + arm R, 2026-09-13): the fixed build breaks the loop in situ (arm-P `--no-pin` diagnostic — 2/6
runs triggered, both completed + verified, 0 doom, vs ~80% doom among triggered runs on the unfixed build),
and arm R measured the sticky-reopen risk ABSENT on the best-available better-behaved model
(`qwen3.8-27b`, N=18) — a genuine model reopen DID occur but the lever stayed dormant during it (a
reopen is an edit, not a byte-unchanged resend; unchanged-resends and reopens were disjoint across 9 ON
runs), and ON was strictly better than OFF (doom 2/6→0/6). Lever N is now **default-on** (opt-out ships;
no model >35B was testable, so that regime stays inferred-not-measured).**

## 5. Levers, ranked

| # | Lever | Property (§1) | Seam | How it is measured | Status |
|---|---|---|---|---|---|
| L1 | **One turn driver** (or a standing driver-parity cell in the bench) | reproducible, enforced | `loop.py` `_run_turn` / `astream_turn` | ARM D byte identity; then the full suite + bench byte identity as the refactor's control | ARM D held D1 on all 7 tasks (ADR-0163): the bench measures production's driver, so a one-driver refactor has its control; the refactor itself is unmeasured and unscheduled |
| L2 | **Turn-1 workspace survey** — capped, ignore-aware file tree folded into the dynamic tier | model-free | `prompt.py` `_build_context` | turns and wall time on 06/02 (same-trajectory latency arm, ADR-0160's design); outcomes must hold; bytes will change | **shipped default-on (ADR-0164 addendum)** — refused first on one pinned basin (06 3/3→0/3 on a one-line listing change), then measured by basin sampling over six unpinned paths: 6/6 vs 5/6, median turns 18→10, long runs 3→1, `CONTRIBUTING.md` opened 5/6 vs 1/6 (F9) — **reopened by arm J** (ADR-0164 second addendum: 35B on 10 3/3 → 1/3 with the survey, a docstring rule the lint would catch; 0 opening listing calls vs 3 on every pair; 27B on 10 15 → 8–11 turns); arm K decided it (ADR-0164 third addendum): **5/6 vs 5/6** over six unpinned basins per arm, listing calls 3 → 0 in every run — **the default stays on**; the live failure on 10 is F11's doom loop, not the docstring |
| L3 | **`edit_file` refuses a path not read this session** (a write of the same path counts) | enforced | pre-execution veto seam (`loop.py:4292` class) — in both drivers | no regression on m01–m05/06/02; refusal counter in the results JSON | measured (`bench/unread_edits.py`, #427): **0 of 361** `edit_file` calls in 127 pod runs touched a path the run had not read or written (control: with reads discounted, 157 of 361); the 361 known edits failed once — these models read before they edit, so the refusal has no trigger here |
| L4 | **Auto-derived `verify_command`** (detect `pytest`/`pyproject`/`Makefile test`) | model-free | `VerificationGate` construction | tasks whose tests encode the contract; needs at least one new task of that shape | **built opt-in (#429, `verify_auto`)**: a Makefile's lint/check/test recipes (else a pyproject ruff config) become the R1 gate's command; arm J found the trigger (the 35B never runs task 10's lint and ships a docstring the lint rejects under the survey); arm L stays drafted: arm K's twelve basins produced 0 lint-rejected outputs, so the gate would not have fired; launch when a basin census shows a lint-class failure |
| L5 | **More convention filenames** (`pyproject.toml [tool.*]`, `Makefile` targets, `.editorconfig`) | model-free | `CONVENTION_FILENAMES` | needs a task whose rule lives in such a file | needs tasks |
| L6 | **Test-file hint on edit** (append `tests/test_<name>.py` to the edit result when it exists) | model-free | grounding message | same tasks as L4 | needs tasks |
| L7 | **Repair, not bounce, a truncated `write_file`** | model-free | `loop.py:4295` `cut_off=True` | count of `cut_off` bounces on the pod first (unmeasured) | measured (`bench/undecodable_bounces.py`, #426): **0** bounces in 127 pod runs / 1,817 tool calls across 43 cells (27B + 35B, 2026-09-12 → 13; positive control 397 shell results) — the trigger is a long single-call module (ADR-0081's long-module case) and no bench task is that size; nothing to repair until a task of that shape exists (joins L4–L6's "needs tasks") |
| L8 | **Verify a library module by import, not `-m`** — a package module without a `__main__` guard is checked with `python -c "import pkg.mod"`; `-m` stays for modules with a guard and for unreadable files | model-free | `recipe.py` `_python_run_command` / `_executed_targets` | long runs (> 20 turns) and median turns on 06/35B by basin sampling, OLD vs NEW build, outcomes must hold (ADR-0166 arm H) | **shipped (#422 + #423, ADR-0166)** — arm H: warning gone 6/6 but `recipe_stalled` 6/6 on a mis-extracted acceptance literal; arm I with the literal fixed: 0 harness runs, `completed` 6/6, 5/6 vs 6/6, median turns 11 → 10 (F10) |
| N | **Deterministic plan advance** — when the model resends the plan unchanged and a worked-on step is left non-terminal, the harness marks it done and walks the frontier | model-free, **unconditional** since ADR-0202 | `update_plan` `harness_advance` / `plan_autoadvance` | doom-loop rate among triggered runs (N3), pass rate (verify is ground truth), turns | **built opt-in (#433)** — arm M's M3 failure showed a text rail cannot move a 35B that will not emit `status: done`; lever N does it deterministically and makes the advance stick against the full-replace; **arm N measured (#434): the advance FIRED end to end in situ (N2 wiring confirmed, `adv=5` on the one triggered run) but did NOT break the loop (N3 FAIL — 1/1 doom-loop among triggered, vs OFF 3/4), defeated by two now-fixed bugs — a same-title parent/child carryover collision, and a doom-guard that counts identical submissions not harness progress; ON drew only 1/9 triggers (basin starvation), so the FIX's effect on N3 was routed to a paired arm (#435). **Arm P + diagnostic (2026-09-13): the pinned basin would not trigger (endpoint drifted to complete-but-wrong; P4 confirmed — flag byte-identically inert on all 10 non-triggering runs), so the fix was confirmed by a `--no-pin` flag-ON diagnostic instead — 2/6 runs entered the resend pattern (adv=3, adv=4) and BOTH walked to a COMPLETE, verified finish (stop_reason=completed, verify_rc=0, 0 doom), vs ~80% doom among triggered runs on the unfixed build. The fix breaks the loop in situ. **Arm R (2026-09-13, #439): the pod serves no model >35B, so the best-available capability proxy `qwen3.8-27b` (newest minor version) was run, N=18. All three safety rules pass — R1: ON byte-identical to OFF when dormant (6 pinned runs → 1 digest); R2: ON strictly better (`--no-pin` pass 3/6→5/6, doom 2/6→0/6, lever N broke the 27B's doom runs too); R3: a GENUINE model-driven reopen occurred in BOTH arms byte-identically and passed — a reopen is an edit, not an unchanged resend, so the lever stays dormant during it (unchanged-resends and reopens were DISJOINT across all 9 ON runs). **FLIPPED `plan_autoadvance` default-on**; residual: no >35B model testable here (favourable-but-inferred), opt-out ships. **ADR-0202 then REMOVED the flag entirely** — a correctness fix does not get a switch, and the residual is answered by narrowing the trigger if a large model is ever harmed, not by handing operators a knob. See `bench/results/plan-capability-27b-preregistration.log`.** |
| P | **Plan-only bound** — the third completion in a row that calls only the plan tools and moves nothing is answered unexecuted, naming the current step; the refusals drive the stuck ladder | model-free, unconditional | `StuckTracker.refuses_plan_only` / `AgentLoop._refuse_plan_only`, in both drivers | per served session: share of calls and minutes in plan-only runs of 3+, goals completed; one session on the build against its own previous window and the sessions on the previous build | **built (ADR-0364)**; the fleet measurement is pending |
| P2 | **Print-only bound** — the third completion in a row that only prints literal words is answered unexecuted, naming the current step; the refusals drive the stuck ladder | model-free, unconditional | `StuckTracker.refuses_print_only` / `_refuse_plan_only` | a served fleet, 24 h: one run of 149, no other above 2 (ADR-0373) | shipped |
| P3 | **Lookup-only bound** — the third completion in a row that only asks `read_rule` for rules the model holds, every answer a pointer, is answered unexecuted, naming the current step; a first read, and a `refresh=true` ask its text goes out for, always run; a refresh answered by a pointer counts as a plain lookup (ADR-0426); the refusals drive the stuck ladder | model-free, unconditional | `StuckTracker.lookup_only_due` / `read_rule.would_point` / `_refuse_plan_only` | a served fleet: 374 single-rule completions in 90 min, 344 pointers, no guard fired (ADR-0399); one worker session: 212 `read_rule` asks in a row, and of the 76 for two of its rules 71 were `refresh=true` asks answered by `REFRESHED`, none of them counted (ADR-0426) | shipped |
| P4 | **Held-rule asks not sent** — a completion that only asked `read_rule` for rules the model holds goes out, with its pointer answers, as one harness line naming the rules; the session keeps both | model-free, unconditional | `_hide_pointer_asks` in `_messages_for_call`, both drivers and the resting call | a served fleet, 24 h: lookup-only completions were 3% with no lookup among the 25 before and 80% with 11 or more (ADR-0400) | built; the trial is pending |
| P5 | **Poll bound** — the sixth completion in a row that runs the same shell check and is told the same answer, up to numbers (kept for a check that printed nothing) and output-file names, is a stuck signal that climbs the ladder by the length of the run; rung 1 seeds one step, when no investigation step is open, to act on the answer or wait without checking | model-free, unconditional | `StuckTracker._observe_poll` / `poll_command` / `poll_answer`, in both drivers | served sessions, 5 days: 34 repeat episodes, 1,162 calls, 459 sending their output to a file; a replay of 108,207 recorded completions fired on 8 runs, all waits in the shell (ADR-0407) | built; the trial is pending |
| P6 | **Line-round bound** — a round that a line from outside began, in which the model asked again what an earlier round of the turn had told it, got the same answer and saw at most three new results, adds one to a row; any other such round ends it. A row of 8, of 16 and of 32 draws a hint that puts no step in the plan and raises no count, and from the 64th on each round is a stop. A line starts the outcome counts over (ADR-0484), not this one | model-free, unconditional | `StuckTracker._end_line_round` / `question_of`, `AgentLoop._begin_outside_lap`, in both drivers | stored sessions: 346 turns that got 1,824 lines, longest row 4; in a replay of 1,632 turns with 116,391 iterations no iteration got another step (ADR-0493) | built; no live run yet |
| — | Lint/format after write (extend `syntax_note`) | model-free | `grounding.py` | — | deferred: no measured failure |

**What not to do, because it was measured:** temperature 0 harness-wide (ADR-0018); a routing shortlist
for accuracy (ADR-0158: cost lever only); the full catalogue on a 27B (ADR-0160); rewriting skill
descriptions with the 35B (ADR-0158 fourth addendum).

## 6. Instrument notes

* The head-to-head instrument is saturated at 12/12. Task shapes worth building next, each chosen
  because a lever above needs it: a rule that lives in `pyproject.toml` or a `Makefile` (L5), a
  contract that only the existing tests state (L4/L6), a workspace large enough that the survey's cap
  matters (L2). **Built (ADR-0165):** `09-contract-in-tests` (L4/L6) and `10-rule-in-pyproject` (L5),
  each self-tested to fail on its seed and on every plausible wrong solution; Claude Code passes both
  in one attempt. Their baselines say which levers still have an outcome to buy — see the ADR.
* `bench/intervention_coverage.py --census` already lists which deterministic paths the bench never
  exercises; ADR-0154 measured that production leans on exactly those. Any new lever should land with
  a `kind=` intervention so the census can see it fire.
* `determinism_arm.py` stores the verifier's tail under `verify_out` and the stop reason under
  `stop_reason` since ADR-0161; older JSONs carry the stop reason in `verify_out`.
* `determinism_arm.py` captures `sources` for every small text file (`.py`, `.md`, `.txt`, `.csv`,
  `.json`, `.toml`, `.yaml`, `.cfg`, `.ini`, ≤4 KB) since ADR-0164; before that only `*.py`, so ADR-0164's
  m04 digest difference on `count.md` is a difference of unknown content.
* `bench/harness_verify_holes.py <cell-dir>...` reads a cell's wire dumps and prints, per run, the call at
  which the harness verify message first appears, its body kind, the calls the model made after it, and
  its first response — the hole-length instrument behind F10 / ADR-0166. The injection itself fires on
  every 06 run, so "calls after it" is the quantity a fix moves; `harness verify at call N` with no
  message means the model ran its own file before finishing and the harness never had to.
* `bench/plan_resends.py <dumps-root> [cell …]` replays every run's recorded `update_plan` calls through the
  real tool on a fresh network and prints one receipt letter per call (U updated, N unchanged, C cleared) — the
  positive control for ADR-0168's rail (fires in exactly the three arm-K doom loops over 163 runs, 12 receipts,
  and in no other run). Since that ADR the loop notes each unchanged receipt as `kind="plan_unchanged"`.
* Since #425 the loop notes every harness-issued run as an intervention (`kind="harness_verify"` with
  the target basename, the command form — tests / import / module / script — the exit code and the
  error flag; `kind="project_verify"` for the project checks), so `intervention_coverage.py` counts
  the one intervention the loop makes on the model's behalf without reading dumps. The census lists
  both as reachable; they show as recorded once a bench run fires them.
* `bench/undecodable_bounces.py <dump-root>` counts ADR-0081's undecodable-argument bounces over the
  wire dumps and prints its own positive control. Per run it reads the LARGEST dump, not the last:
  the turn-end side requests (structured output, system + user only) are a few KB and often sort
  last, and taking them scored 18 of 127 runs as "no tool calls" — the same wrong-file zero
  ADR-0165's mechanism reader made, caught here by the control.
* `bench/unread_edits.py <dump-root>` scores every `edit_file` call in the dumps as known or unread
  (a prior `read_file` / `write_file` / `edit_file` of the path) and by the result the model saw;
  `--reads-dont-count` is its positive control for the unread branch. Zero unread edits in 127 runs
  (ADR-0167).
* `intervention_coverage.py` reads arm-cell rows (`runs`) since #428; before, only suite files
  (`tasks`) counted, so no `determinism_arm.py` cell — 112 of 161 result files — was in the census.
* `bench/head_to_head_determinism.py <results-dir>` is the DETERMINISM-axis sibling of
  `head_to_head.py`: per H2H task it reports each arm's byte-determinism (distinct output-tree states
  across runs over every agent-visible file, cache excluded) and a cross-agent verdict. Where the
  parity instrument reads 12/12 (saturated), this discriminates — 35B-vs-CC tally ZAKCODE-WINS=3,
  TIE-DET=2, TIE-NONDET=1 (2026-09-13): CC as-ships varies output on m01 `finding.md`, m02 `report.md`,
  m04 `count.md`, 06 `yaml_out.py`; zakcode in its determinism config (pinworkspace+temp0+stable-id) is
  byte-identical on 5/6. HONEST CAVEAT in the tool header: NOT matched sampling (determinism-config vs
  as-ships) AND confounded by model (CC=Claude/Fable, zakcode=qwen-35B). NOTE run_claude_code.py's "the
  pod can't serve Claude" is FALSIFIED (2026-09-13, see §2 model-fixed bullet): the pod's native
  Anthropic endpoint runs CC on qwen-35B, so a MODEL-FIXED loop comparison now exists — but THIS
  determinism instrument still runs CC as-ships (Fable), so its verdict stays PRODUCT-level (the two
  stacks as they run), not a loop-vs-loop
  claim; and under --no-pin zakcode is itself non-deterministic on 06 — the absolute workspace
  path sits in the system prompt (`Workspace root (cwd)` + a workspace-derived cache key) and the
  bench randomizes it per run; a BENCH artifact, not a defect (a real re-run at a fixed path gets a
  byte-identical prompt, deterministic per pin1/ARM-B/ARMC modulo a small provider residual). Tests
  `tests/test_head_to_head_determinism.py` pin the
  all-files metric — an earlier *.py-only analyzer scored the m0x `.md` deliverables deterministic
  while they varied, the false-negative this instrument exists to prevent.
