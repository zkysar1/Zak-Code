#!/usr/bin/env python
"""Lane-D benchmark runner: run ONE zak-code task headless against a hosted provider, capture cost.

Usage (from the Zak-Code repo root, with the repo venv):
    ./.venv/Scripts/python.exe bench/run_task.py bench/tasks/01-wordfreq
    ./.venv/Scripts/python.exe bench/run_task.py --preflight bench/tasks/01-wordfreq

A task dir contains:
    task.json   {id, title, prompt, max_iterations?, max_cost_usd?, verify_timeout_s?}
    workspace/  (optional) seed files copied into a fresh temp workspace
    verify.py   exits 0 on success; run with cwd = the temp workspace (held-out oracle)

The runner sets up an isolated temp workspace, drives the agent to completion with
permission_mode=autonomous (no prompts; dangerous ops hard-DENY), runs verify.py, and
emits a single JSON result to stdout. --preflight constructs the agent and checks the
cost/permission API WITHOUT any LLM call (cheap API smoke).
"""
from __future__ import annotations

import asyncio
import collections
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any


def _ensure_interpreter_on_path() -> None:
    """Put THIS runner's interpreter dir first on PATH for the agent's SUBPROCESS tools.

    The agent verifies its work by shelling out (`python -m pytest ...`) via bash/powershell,
    which resolve `python` from PATH. The isolated temp workspace has no project venv, so a bare
    `python` hits the *system* interpreter — which typically lacks pytest. The model's correct
    test-suite verification then fails with "No module named pytest" (and `pip install` is
    hard-denied in autonomous mode), so the recipe gate stalls a turn whose code is actually
    fine — while the held-out oracle, run with THIS interpreter (the repo venv, which HAS
    pytest), passes. That mismatch is exactly the bench's `recipe_stalled`-but-oracle-passes
    artifact. A real user runs zakcode inside an activated project venv, so the representative
    fix is to expose the runner's own (pytest-capable) environment to the subprocess. Idempotent.
    """
    scripts_dir = str(Path(sys.executable).parent)
    path = os.environ.get("PATH", "")
    if scripts_dir not in path.split(os.pathsep):
        os.environ["PATH"] = scripts_dir + os.pathsep + path


def _cost_ceiling(spec: dict) -> float | None:
    """The run's ``max_cost_usd``: the task's own ($1.00 by default) unless ``ZBENCH_MAX_COST_USD``
    says otherwise — a number replaces it, and EMPTY means no ceiling at all.

    Why a way to run uncapped exists: a ceiling the meter cannot enforce now stops the run.
    A self-hosted model is absent from litellm's price map, so every call on it is unpriced,
    and since 2026-09-19 (#574) the loop ends such a turn with ``budget_unpriced`` rather than
    run blind under a ceiling that reads $0.00 — the honest choice for a paid lane, and a
    dead instrument for this one. Measured 2026-09-25 on the ZDS pod (nine ``zds-qwen3.8-27b``
    engines): every run of a five-lane campaign ended after ONE turn at $0.00, ``turns=1``,
    ``stop_reason=budget_unpriced``, across every cell — the campaign was aborted, not scored.
    A pod run costs nothing, so it runs with no ceiling.
    The pod wrapper sets the variable empty; a hosted-provider run never sets it and keeps the
    task's ceiling byte-for-byte.
    """
    raw = os.environ.get("ZBENCH_MAX_COST_USD")
    if raw is None:
        return spec.get("max_cost_usd", 1.0)
    if not raw.strip():
        return None
    return float(raw)


def _install_request_dumps(target: Path) -> None:
    """Dump every provider request under ``target`` (``ZBENCH_DUMP_REQUESTS=<dir>``).

    Writes the canonical INPUT of every provider call (system + the full message list + the
    tool schemas) as one JSON file per call. It exists to answer a question the whole
    determinism lane had been ANSWERING BY INFERENCE: when two runs of an identical
    configuration diverge, was the ENGINE non-deterministic, or were the two runs never given
    the same input? Those are opposite verdicts with opposite remedies, and nothing here could
    tell them apart -- ADR-0150 partitioned variance into `sampler + engine` and attributed the
    residual to the engine without ever checking that the inputs matched.
    `bench/probe_provider_determinism.py` established the other half: this pod reproduces 4,000
    greedy tokens byte-for-byte five times, so a divergence downstream of identical input would
    be the engine's -- and a divergence from NON-identical input is not evidence about the engine
    at all.
    Messages are pydantic models: dump with model_dump(mode="json"), never `default=str`, which
    would stamp `<object at 0x7f...>` memory addresses into the payload and manufacture a
    guaranteed difference between any two runs -- an instrument that always reports "different"
    is exactly as useless as one that always reports "same".

    Three kinds of file: ``call-N`` (what the engine handed ``acomplete``), ``echo-N`` (what
    served it) and ``wire-N`` (what litellm was handed). ``call`` and ``echo`` exist only for
    the buffered path; ``wire`` for every request, on its own counter -- the comment at the
    wire dump says why the two counters are separate.
    """
    from zakcode.providers.litellm_provider import LiteLLMProvider

    target.mkdir(parents=True, exist_ok=True)
    counter = {"n": 0}
    original_acomplete = LiteLLMProvider.acomplete

    async def dumping_acomplete(self, messages, *, system=None, tools=None, **kw):
        counter["n"] += 1
        idx = counter["n"]
        try:
            payload = {
                "system": system,
                "messages": [m.model_dump(mode="json") for m in messages],
                "tools": tools,
                # EVERY other kwarg too, and the instance-level sampling state. The first
                # version of this dump recorded only system/messages/tools, and that gap read
                # as a positive result: two runs whose dumps were byte-identical produced
                # different completions, which looked like provider non-determinism until the
                # same payload replayed 5/5 identical. What a dump omits, it silently
                # exonerates.
                "kwargs": {k: repr(v) for k, v in sorted(kw.items())},
                "provider_state": {
                    "temperature": repr(getattr(self, "temperature", None)),
                    "extra_body": repr(getattr(self, "extra_body", None)),
                    "model": repr(getattr(self, "model", None)),
                },
            }
            (target / f"call-{idx:04d}.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:  # a dump failure must never change the run it observes
            (target / f"call-{idx:04d}.DUMPFAIL").write_text(repr(exc), encoding="utf-8")
        result = await original_acomplete(self, messages, system=system, tools=tools, **kw)
        # ...and the RESPONSE's own account of what served it (ADR-0214). The two dumps
        # above record only what was SENT, so a whole campaign of runs could say which
        # id it asked for and nothing at all about which weights replied -- which is the
        # gap that let "the 27B" mean the 35B for a month here. The pod's access ledger
        # is no help in the other direction either: it records the name it resolved to,
        # never the one the caller sent, so neither side alone can pair them. One small
        # file per call does, and it carries no prompt text, only the pairing.
        try:
            (target / f"echo-{idx:04d}.json").write_text(
                json.dumps({
                    "requested_model": getattr(self, "model", None),
                    "served_model": getattr(result, "served_model", None),
                    "finish_reason": getattr(result, "finish_reason", None),
                }, indent=2, sort_keys=True, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception as exc:
            (target / f"echo-{idx:04d}.DUMPFAIL").write_text(repr(exc), encoding="utf-8")
        return result

    LiteLLMProvider.acomplete = dumping_acomplete

    # ...and the ACTUAL wire body. The layer above records what the ENGINE passes; litellm then
    # builds the request, and everything it adds, renames or drops is invisible there. That gap
    # is not theoretical: a replay reconstructed from the engine-level dump reproduced 5/5 with
    # itself and matched NEITHER run (3,757 chars against the real call's 5,085), so it was
    # measuring a request zakcode never sends -- while looking like a clean result. Dumping the
    # body litellm is handed is the only payload a replay can honestly claim to re-send.
    import litellm as _litellm  # noqa: PLC0415

    original_acompletion = _litellm.acompletion
    # The wire files count on their OWN counter. They used to be named by the buffered-call
    # counter above, which only `acomplete` bumps -- and the streaming main loop never calls
    # `acomplete`, so under the stream driver every request of a turn overwrote the same
    # `wire-<n>.json` until the next buffered call (the facade classifier) moved n. Measured
    # 2026-09-25, campaign c2, 01-wordfreq run-1: eight turns, three wire files -- and every
    # consumer of these dumps globs `wire-*.json` expecting one file per request, so each read a
    # fraction of the run and reported it as the whole. Under the buffered driver every request
    # passes through `acomplete`, so the two counters agree and `call-N` pairs with `wire-N`
    # (campaign c1b: calls = wires = 11 per run); any second litellm call inside one `acomplete`
    # now leaves its own wire file instead of overwriting the first.
    wires = {"n": 0}

    async def dumping_acompletion(**call_kwargs):
        wires["n"] += 1
        idx = wires["n"]
        try:
            (target / f"wire-{idx:04d}.json").write_text(
                json.dumps({k: v for k, v in sorted(call_kwargs.items()) if k != "api_key"},
                           indent=2, sort_keys=True, ensure_ascii=False, default=repr),
                encoding="utf-8",
            )
        except Exception as exc:
            (target / f"wire-{idx:04d}.DUMPFAIL").write_text(repr(exc), encoding="utf-8")
        return await original_acompletion(**call_kwargs)

    _litellm.acompletion = dumping_acompletion
    print(f"[bench] dumping provider requests to {target}", file=sys.stderr)


def _build_agent(workspace: Path, spec: dict):
    """Mirror the CLI's canonical construction, adapted for headless reproducible runs."""
    from zakcode import Agent
    from zakcode.config import load_settings

    # Make `python`/`pytest` resolve to this runner's (pytest-capable) interpreter for the
    # agent's subprocess verification, mirroring an activated project venv (see the helper).
    _ensure_interpreter_on_path()
    # load_settings() (cwd = repo root) loads the repo .env into os.environ, where litellm reads
    # the provider keys. zakpick's built-in defaults are Anthropic models: they need
    # ANTHROPIC_API_KEY, unless ZAKCODE_ZAKPICK_MODELS assigns others.
    base = load_settings()
    update = {
        # A Path, NOT str(workspace): the `base.model_copy(update=...)` below does NOT
        # re-validate, so a str here defeats the `workspace_root: Path` annotation on
        # Settings and survives all the way to load_settings_permissions(), which does
        # `workspace_root / ".claude"` and dies with TypeError: unsupported operand
        # type(s) for /: 'str' and 'str' — before a single model call. Every test passes
        # a real tmp_path, so the suite stays green while every bench task crashes.
        "workspace_root": workspace,
        "default_model": "zakpick",        # per-category routing
        "permission_mode": "autonomous",   # headless: never prompts, dangerous=hard-DENY
        "max_cost_usd": _cost_ceiling(spec),   # None = uncapped (self-hosted, unpriced models)
        # Settings has no such field, so this value reaches the preflight report and nothing
        # else. The loop's own cap is the Agent(max_iterations=...) argument, not passed below.
        "max_iterations": spec.get("max_iterations", 50),
        "api_base": None,                  # belt-and-suspenders: never a local base
    }
    # Model-comparison override (Lane D): ZBENCH_DEEP_MODEL swaps the deep_code category's
    # model so the same tasks can be benchmarked across candidates (against the category's default
    # in routing.DEFAULT_CATEGORY_MODELS). tool_calling_mode flows from ZAKCODE_TOOL_CALLING_MODE
    # via base settings (text|native|auto) — no override needed here.
    deep_model = os.environ.get("ZBENCH_DEEP_MODEL")
    if deep_model:
        from zakcode.providers.routing import ZakpickModel

        # ZBENCH_DEEP_SOURCE picks the provider/runtime: "openai" (default), "gemini",
        # "deepseek", "fireworks_ai", "together_ai", "local"/"ollama", etc. ("groq" was the
        # default until that provider was retired — g-369-295.)
        # The litellm string is "<source>/<model>" so any litellm-supported supplier
        # can be benchmarked for the deep_code category by config alone.
        deep_source = os.environ.get("ZBENCH_DEEP_SOURCE", "openai")
        existing = dict(getattr(base, "zakpick_models", None) or {})
        existing["deep_code"] = ZakpickModel(model=deep_model, source=deep_source)
        existing["delegate"] = ZakpickModel(model=deep_model, source=deep_source)
        update["zakpick_models"] = existing
    # Rules arm (g-016-91). By default this runner builds with enable_rules=False AND a temp
    # workspace holding no rules — so a ZAKCODE_LEAN_RULES A/B is structurally incapable of
    # varying its own variable: both arms render the empty string. Measured 2026-07-29 at
    # 8e59d49: rules_discovered=0, full=0 chars, index=0 chars, sha1-identical. That matters
    # because the lean_rules decision rule is "flip the default if NO regression" — a dead
    # instrument returns exactly the null result that authorizes the flip.
    #
    # Opt in with ZBENCH_RULES_ROOT=<mind-repo>, which seeds that mind's .claude/rules into the
    # temp workspace (a path `default_rule_dirs` searches) and turns rule injection on. Mirrors
    # the ZBENCH_DEEP_MODEL / ZBENCH_DEEP_SOURCE override pattern above. Unset — the default —
    # reproduces the previous behaviour byte-for-byte.
    #
    # Fails LOUD on a bad root rather than degrading to zero rules: a silent fallback would
    # recreate the very dead-instrument failure this flag exists to remove.
    rules_root = os.environ.get("ZBENCH_RULES_ROOT")
    enable_rules = False
    if rules_root:
        src_rules = Path(rules_root) / ".claude" / "rules"
        if not src_rules.is_dir():
            raise SystemExit(f"ZBENCH_RULES_ROOT={rules_root!r}: no .claude/rules directory")
        dst_rules = workspace / ".claude" / "rules"
        dst_rules.mkdir(parents=True, exist_ok=True)
        seeded = 0
        for rule_file in sorted(src_rules.glob("*.md")):
            shutil.copy2(rule_file, dst_rules / rule_file.name)
            seeded += 1
        if seeded == 0:
            raise SystemExit(f"ZBENCH_RULES_ROOT={rules_root!r}: .claude/rules holds no *.md files")
        enable_rules = True
        lean = os.environ.get("ZAKCODE_LEAN_RULES", "false")
        print(
            f"[bench] rules arm ON: seeded {seeded} rule(s) from {src_rules} "
            f"(ZAKCODE_LEAN_RULES={lean})",
            file=sys.stderr,
        )
    # ZBENCH_SKILLS_ROOT seeds a mind's .claude/skills into the workspace and turns skill support
    # on. It exists because of a MEASURED coverage gap, not a guess: censusing coach's trace store
    # against the bench's results corpus (ADR-0154) found production reaching 13 distinct
    # intervention kinds in SIXTEEN turns against the bench's 11 across its whole history, agreeing
    # on five -- and SEVEN of the eight production-only kinds are gated behind `enable_skills`
    # (`plan` via `_adopt_implied_skill`, plus the whole skill_* paging family and
    # `user_only_skill`). `plan` alone leads production's census at 13 of 64 and has never fired
    # here once. One flag, seven paths.
    #
    # Mirrors ZBENCH_RULES_ROOT exactly, including its failure posture: LOUD on a bad root rather
    # than degrading to zero skills, because a silent fallback would manufacture precisely the dead
    # instrument this arm exists to remove -- a run that reports "skills arm" while exercising none.
    skills_root = os.environ.get("ZBENCH_SKILLS_ROOT")
    enable_skills = False
    if skills_root:
        src_skills = Path(skills_root) / ".claude" / "skills"
        if not src_skills.is_dir():
            raise SystemExit(f"ZBENCH_SKILLS_ROOT={skills_root!r}: no .claude/skills directory")
        dst_skills = workspace / ".claude" / "skills"
        dst_skills.mkdir(parents=True, exist_ok=True)
        seeded_skills = 0
        for skill_dir in sorted(p for p in src_skills.iterdir() if (p / "SKILL.md").is_file()):
            shutil.copytree(skill_dir, dst_skills / skill_dir.name, dirs_exist_ok=True)
            seeded_skills += 1
        if seeded_skills == 0:
            raise SystemExit(
                f"ZBENCH_SKILLS_ROOT={skills_root!r}: .claude/skills holds no */SKILL.md"
            )
        enable_skills = True
        print(f"[bench] skills arm ON: seeded {seeded_skills} skill(s) from {src_skills}",
              file=sys.stderr)
    settings = base.model_copy(update=update)
    agent = Agent(
        settings=settings,
        enable_compaction=True,   # needed so long tasks survive the context window
        enable_rules=enable_rules,  # default OFF; ZBENCH_RULES_ROOT turns it on (see above)
        enable_skills=enable_skills,  # default OFF; ZBENCH_SKILLS_ROOT turns it on (above)
        enable_subagents=False,   # OFF: keep the baseline single-agent (enable later for a "full" run)
        enable_mcp=False,
        enable_plugins=False,
    )
    # ZBENCH_PIN_IDENTITY=1 makes two runs of one task receive a BYTE-IDENTICAL system prompt.
    # Measured with ZBENCH_DUMP_REQUESTS: two runs at pinned temperature 0 diverge on the SECOND
    # provider call, and the diff is exactly two fields of the Environment block --
    #   `Workspace root (cwd): /tmp/zbench-m05-...-7ivyx7rq` vs `...-t69j5nfx`   (mkdtemp suffix)
    #   `Session id: 0be668f9...` vs `531dc5ca...`                               (uuid4 hex, ADR-0072)
    # -- after which the assistant text itself differs ("reading both files" vs "reading the
    # relevant files"). So the two runs were never given the same input, and the provider, which
    # reproduces 4,000 greedy tokens byte-for-byte five times on identical input
    # (bench/probe_provider_determinism.py), was behaving correctly.
    # This matters beyond the bench: EVERY zakcode run injects a fresh uuid4 into its system
    # prompt, so byte-identical reproduction is impossible by construction for any user, whatever
    # they do with temperature. Both values are deliberate (the workspace path is load-bearing;
    # ADR-0072 put the session id there so the model can answer "which session are you?"), so this
    # knob is a MEASUREMENT instrument and not a proposed default.
    if os.environ.get("ZBENCH_PIN_IDENTITY") not in (None, "", "workspace"):
        agent.session.id = "0" * 32
        print(f"[bench] pinned session id: {agent.session.id}", file=sys.stderr)
    # ZBENCH_COMPACT_FRACTION moves the compaction THRESHOLD without touching anything else.
    # The obvious way to force compaction -- declare a smaller context_window -- is CONFOUNDED:
    # _window() feeds three consumers, so shrinking it also cuts the seam clamp in
    # _clamp_result (window * 0.25 * 3 chars: 98,304 -> 24,576, every tool result 4x smaller)
    # and changes _refuse_oversized_body. A task failing under that arm could be lost grep/read
    # output rather than compaction, and the failure would be unattributable -- the same
    # confound that wrecked two prior attempts to separate engine behaviour from model
    # behaviour. Moving threshold_fraction on the FULL window changes ONE variable.
    # Unset (the default) leaves the shipped threshold byte-unchanged.
    # ZBENCH_TOOL_DENY narrows the ADVERTISED tool surface via the registry's own
    # set_exposure_filter -- documented least-privilege, already shipped, operator-set. Measured
    # across 22 recorded runs: the agent called EIGHT distinct tools; the other 17 cost 3,907 tok
    # (58% of the tool surface, 44% of the 8,956-token fixed floor) and were never called once.
    # That floor is 6.8% of a 131,072 window and 27.3% of a 32,768 one, so it scales badly toward
    # exactly the models this bench exists to compare.
    deny = os.environ.get("ZBENCH_TOOL_DENY")
    if deny:
        agent.registry.set_exposure_filter(deny=[x.strip() for x in deny.split(",") if x.strip()])
        print(f"[bench] tool deny filter: {deny}", file=sys.stderr)
    frac = os.environ.get("ZBENCH_COMPACT_FRACTION")
    if frac and agent.compactor is not None:
        agent.compactor.config.threshold_fraction = float(frac)
        print(f"[bench] compaction threshold_fraction={frac}", file=sys.stderr)
    # ZBENCH_MAX_TOKENS lowers the per-completion output cap, which is the ONLY way this bench can
    # reach ADR-0056's reasoning-overflow path. That mechanism was built from a real field incident
    # (a thinking model consumed all 8,192 completion tokens on `reasoning_content` and emitted
    # empty `content`, which the loop read as silence and ended `gave_up`), and it had NEVER fired
    # in any recorded bench run -- one of the 45 intervention kinds the suite has never exercised.
    # `bench/probe_provider_determinism.py` confirmed the trigger shape is one knob away on this
    # pod: at max_tokens=16 the model returns `content: ""` with `reasoning_content` populated.
    # Single-consumer, so this is one variable and not the ADR-0146 window confound:
    # `_MAX_COMPLETION_TOKENS` is declared once in litellm_provider and read at exactly one call
    # site. Patched on the MODULE (the name is resolved per call), so it reaches every provider
    # instance including ones built later by routing.
    dump_dir = os.environ.get("ZBENCH_DUMP_REQUESTS")
    if dump_dir:
        _install_request_dumps(Path(dump_dir))
    mt = os.environ.get("ZBENCH_MAX_TOKENS")
    if mt:
        from zakcode.providers import litellm_provider as _lp

        _lp._MAX_COMPLETION_TOKENS = int(mt)
        print(f"[bench] max_completion_tokens={_lp._MAX_COMPLETION_TOKENS}", file=sys.stderr)
    return agent


def _effective_max_completion_tokens() -> int | None:
    """The cap that actually took effect, read back from the provider module.

    Never the env string: a knob that silently failed to apply and a knob that was never set
    both leave ``ZBENCH_MAX_TOKENS`` looking the same in a report, and ADR-0150's temperature arm
    already lost one pass to exactly that ambiguity.
    """
    try:
        from zakcode.providers import litellm_provider as _lp

        return int(_lp._MAX_COMPLETION_TOKENS)
    except Exception:
        return None


def _usage_snapshot(agent) -> dict:
    sess = agent.session.cumulative_usage()
    per_model = {
        m: {
            "cost_usd": round(u.cost_usd, 6),
            "prompt_tokens": u.prompt_tokens,
            "completion_tokens": u.completion_tokens,
            "total_tokens": u.total_tokens,
        }
        for m, u in agent.session.usage_by_model().items()
    }
    return {
        "session_cost_usd": round(sess.cost_usd, 6),
        "session_prompt_tokens": sess.prompt_tokens,
        "session_completion_tokens": sess.completion_tokens,
        "session_total_tokens": sess.total_tokens,
        "cache_read_tokens": sess.cache_read_tokens,
        "per_model": per_model,
    }


def preflight(task_dir: Path) -> int:
    """Construct the agent and exercise the cost/permission API with NO LLM call."""
    spec = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    ws = Path(tempfile.mkdtemp(prefix=f"zbench-pf-{spec['id']}-"))
    try:
        agent = _build_agent(ws, spec)
        snap = _usage_snapshot(agent)  # must work on a fresh session -> all zero
        perm = agent.settings.permission_mode
        print(
            json.dumps(
                {
                    "preflight": "ok",
                    "permission_mode": str(perm),
                    "default_model": agent.settings.default_model,
                    "max_cost_usd": agent.settings.max_cost_usd,
                    "max_iterations": agent.settings.max_iterations,
                    "fresh_session_cost_usd": snap["session_cost_usd"],
                    "has_run_turn": hasattr(agent, "run_turn"),
                },
                indent=2,
            )
        )
        return 0
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def _drive_turn(agent: Any, prompt: str) -> Any:
    """Run one turn through the driver ``ZBENCH_DRIVER`` names.

    ``buffered`` (default) is ``run_turn`` -- the driver every bench number before 2026-09-12 came
    from. ``stream`` is ``astream_turn`` -- the driver the CLI, the server and the client run, i.e.
    production. The stream's terminal ``AgentDone`` mirrors ``TurnResult`` except for
    ``assistant_messages`` / ``tool_results``, which are recovered from the session messages the
    turn appended, so the report reads the same fields either way. Pre-registered as ARM D
    (``bench/results/driver-parity-preregistration.log``): the question is whether the numbers the
    buffered driver produced transfer to the driver production runs.
    """
    driver = os.environ.get("ZBENCH_DRIVER", "buffered")
    if driver == "buffered":
        return agent.run_turn(prompt)
    if driver != "stream":
        raise SystemExit(f"ZBENCH_DRIVER must be 'buffered' or 'stream', got {driver!r}")
    before = len(agent.session.messages)

    async def _go() -> Any:
        done = None
        async for ev in agent.astream_turn(prompt):
            if getattr(ev, "event", None) == "done":
                done = ev
        if done is None:
            raise RuntimeError("stream driver ended without an AgentDone event")
        return done

    done = asyncio.run(_go())
    new = agent.session.messages[before:]
    return types.SimpleNamespace(
        stop_reason=done.stop_reason,
        iterations=done.iterations,
        routed_category=done.routed_category,
        routed_escalated=done.routed_escalated,
        degraded=done.degraded,
        error=done.error,
        usage=done.usage,
        trace=done.trace,
        open_steps=done.open_steps,
        assistant_messages=[m for m in new if m.role == "assistant"],
        tool_results=[
            b for m in new for b in m.blocks if getattr(b, "type", None) == "tool_result"
        ],
    )



def _workspace(spec: dict) -> Path:
    """The run's workspace directory.

    ``ZBENCH_WORKSPACE`` names a directory the CALLER made and owns (bench/determinism_arm.py
    hands one down per run): the caller then knows where the run wrote even when it has to
    kill the run at its wall cap, which is exactly when this process prints no report. It
    must be an existing absolute path -- a relative one would resolve against this process's
    cwd, not the caller's, and a silent mkdtemp fallback would re-create the leak it closes.
    """
    caller_ws = os.environ.get("ZBENCH_WORKSPACE", "").strip()
    if caller_ws:
        ws = Path(caller_ws)
        if not ws.is_absolute() or not ws.is_dir():
            raise SystemExit(
                f"ZBENCH_WORKSPACE must name an existing absolute directory: {caller_ws!r}"
            )
        return ws
    if os.environ.get("ZBENCH_PIN_IDENTITY") == "session":
        # session-only: pin the uuid4 (in _build_agent), leave the workspace path varying.
        return Path(tempfile.mkdtemp(prefix=f"zbench-{spec['id']}-"))
    if os.environ.get("ZBENCH_PIN_IDENTITY"):
        # A constant NAME with fresh CONTENT: reusing the directory as-is would carry the previous
        # run's files into this one, which is a far worse confound than the one being removed.
        # Serial execution only -- two parallel tasks would collide on the fixed path.
        ws = Path(tempfile.gettempdir()) / f"zbench-pinned-{spec['id']}"
        shutil.rmtree(ws, ignore_errors=True)
        ws.mkdir(parents=True)
        return ws
    return Path(tempfile.mkdtemp(prefix=f"zbench-{spec['id']}-"))


def run(task_dir: Path) -> int:
    spec = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    ws = _workspace(spec)
    seed = task_dir / "workspace"
    if seed.is_dir():
        shutil.copytree(seed, ws, dirs_exist_ok=True)

    # Armed BEFORE the agent is built: the probe patches Compactor.should_compact at class
    # level, and the Agent's compactor is constructed inside _build_agent.
    compaction = _instrument_compaction()
    agent = _build_agent(ws, spec)
    # The surface the model was ACTUALLY offered. Without this a deny filter that silently failed
    # to apply is indistinguishable from one that applied and changed nothing -- the same
    # "instrument that stopped measuring" shape this bench keeps finding (ADR-0145).
    _defs = agent.registry.definitions()
    tool_surface = {"exposed": len(_defs), "schema_chars": sum(len(json.dumps(x)) for x in _defs)}
    # EVERY EXPERIMENTAL KNOB RECORDS ITS VALUE HERE, because an arm LABEL kept outside the
    # artifact is an assumption about which env var was set when this process started. Measured
    # 2026-09-12: a 6-pass temperature experiment lost every pass to a filename error, and the one
    # surviving file could only be assigned to an arm by MTIME ORDERING -- the data itself did not
    # say. compaction records threshold_tokens and the tool filter records tool_surface.exposed,
    # and both of those let an inert knob be told apart from a genuine null result; temperature had
    # no such field. `temperature` is read off the RESOLVED Settings (what actually took effect),
    # not off the env string (what was requested).
    knobs = {
        "temperature": getattr(getattr(agent, "settings", None), "temperature", None),
        "compact_fraction": os.environ.get("ZBENCH_COMPACT_FRACTION"),
        "tool_deny": os.environ.get("ZBENCH_TOOL_DENY"),
        "rules_root": os.environ.get("ZBENCH_RULES_ROOT"),
        "skills_root": os.environ.get("ZBENCH_SKILLS_ROOT"),
        "max_completion_tokens": _effective_max_completion_tokens(),
        "pin_identity": bool(os.environ.get("ZBENCH_PIN_IDENTITY")),
        "session_id": getattr(getattr(agent, "session", None), "id", None),
        "workspace": str(ws),
    }

    err = None
    stop_reason = iterations = routed_category = routed_escalated = degraded = None
    turn_error = None
    turn_cost = turn_tokens = 0
    tool_calls: dict = {}
    tool_errors = 0
    trace_events: dict = {}
    trace_interventions: dict = {}
    t0 = time.perf_counter()
    try:
        result = _drive_turn(agent, spec["prompt"])
        stop_reason = result.stop_reason
        iterations = result.iterations
        routed_category = result.routed_category
        routed_escalated = result.routed_escalated
        degraded = result.degraded
        turn_error = result.error  # TurnResult.error: the provider/loop error detail behind stop_reason
        turn_cost = result.usage.cost_usd
        turn_tokens = result.usage.total_tokens
        # TurnResult already carries three signals this bench used to throw away: WHICH tools
        # were called (assistant_messages -> ToolUseBlock.name), which RESULTS errored, and the
        # engine's own decision trace (every gate/recovery intervention it fired, empty on a
        # clean turn). Recording what the engine already reports beats bolting on more probes,
        # and it makes "which robustness paths actually ran?" answerable natively rather than
        # by monkeypatch. Tool-name counts also answer whether the 25-tool / 6,735-token schema
        # surface is earning its place on a small model -- nothing measured that before.
        counts: collections.Counter = collections.Counter()
        for msg in result.assistant_messages:
            for blk in msg.blocks:
                if getattr(blk, "type", None) == "tool_use":
                    counts[blk.name] += 1
        tool_calls = dict(counts.most_common())
        tool_errors = sum(1 for r in result.tool_results if r.is_error)
        trace_events = dict(collections.Counter(e.kind for e in result.trace.events).most_common())
        # An "intervention" event's IDENTITY lives in its payload, not its kind: TurnTrace.note
        # is `note("intervention", "...", kind="doom_loop")`, where the leading positional is the
        # EVENT kind and the keyword `kind` lands in `data`. Counting only e.kind therefore
        # reports `intervention: 5` while saying nothing about WHICH five gates fired -- and
        # "which robustness paths ran?" is the entire question this recording exists to answer.
        # Measured 2026-09-11 on 04-todo-cli: intervention=5 beside compaction fired=3, leaving
        # two interventions unidentifiable at exactly the moment a failure needed explaining.
        trace_interventions = dict(
            collections.Counter(
                (e.data or {}).get("kind") or (e.detail or "?")[:40]
                for e in result.trace.events
                if e.kind == "intervention"
            ).most_common()
        )
    except Exception as e:  # noqa: BLE001 - a crash is a result (a bug to file), not a runner failure
        err = f"{type(e).__name__}: {e}"
    elapsed = time.perf_counter() - t0

    snap = _usage_snapshot(agent)

    verify_rc = None
    verify_out = ""
    vf = task_dir / "verify.py"
    if vf.is_file() and err is None:
        try:
            proc = subprocess.run(
                [sys.executable, str(vf)],
                cwd=ws,
                capture_output=True,
                text=True,
                timeout=spec.get("verify_timeout_s", 120),
            )
            verify_rc = proc.returncode
            verify_out = (proc.stdout + proc.stderr).strip()[-800:]
        except subprocess.TimeoutExpired:
            verify_rc = 124
            verify_out = "verify timed out"

    success = verify_rc == 0
    report = {
        "id": spec["id"],
        "title": spec.get("title", ""),
        "success": success,
        "driver": os.environ.get("ZBENCH_DRIVER", "buffered"),
        "stop_reason": stop_reason,
        "iterations": iterations,
        "routed_category": routed_category,
        "routed_escalated": routed_escalated,
        "degraded": degraded,
        "turn_error": turn_error,
        "elapsed_s": round(elapsed, 1),
        "tok_per_s": round((snap["session_completion_tokens"] / elapsed), 1) if elapsed > 0 else None,
        "turn_cost_usd": round(turn_cost, 6),
        "turn_tokens": turn_tokens,
        **snap,
        "compaction": compaction,
        "tool_surface": tool_surface,
        "knobs": knobs,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "trace_events": trace_events,
        "trace_interventions": trace_interventions,
        "verify_rc": verify_rc,
        "verify_out": verify_out,
        "error": err,
        "workspace": str(ws) if (not success or os.environ.get("ZBENCH_KEEP_WORKSPACE")) else "(cleaned)",
    }
    print(json.dumps(report, indent=2))

    # Keep the workspace for inspection on failure/crash; clean it on success.
    # ZBENCH_KEEP_WORKSPACE=1 suppresses the success-cleanup so a CALLER can inspect what the
    # agent actually produced. Needed by bench/determinism_arm.py, which digests the finished
    # workspace: without it the workspace is gone by the time the caller looks, and a digest of
    # a deleted directory is an EMPTY SET that compares equal to any other empty set -- a
    # silently vacuous "identical" verdict (measured 2026-09-12).
    if success and not os.environ.get("ZBENCH_KEEP_WORKSPACE"):
        shutil.rmtree(ws, ignore_errors=True)
    return 0


def _instrument_compaction() -> dict:
    """Record what the compactor SAW on every check, so a threshold that NEVER TRIPS is visible.

    ``enable_compaction=True`` is set honestly, a ``Compactor`` is attached honestly, and
    ``_maybe_compact()`` runs before every provider call honestly -- and none of that is
    evidence the compaction path ever EXECUTED. ``should_compact`` fired at
    ``threshold_fraction`` (0.8) of the window when these passes ran, and every ``_podenv*.sh``
    slot declares ``context_window: 131072``, so the threshold was 104,857 tokens on all three
    pod variants (baseline 3.6-35b, weak 3.8-27b, older 3.5-35b alike); since ADR-0240 it is
    117,964. The hardest task in this suite
    (``05-ledger``) peaks near 52k -- HALF the threshold. So every pass measured so far
    returned False on every call, and a compaction path that never runs reports
    byte-identically to one that works perfectly.

    Peak figures are from ``weak-pass-{1,2}.json`` -- 2 passes x 10 tasks on
    ``zds-qwen3.8-27b`` -- derived by fitting ``input(i) = floor + k*i`` to the per-task
    billed prompt totals, NOT read off a per-call record (the bench persists no transcript,
    so no per-call context size exists for any prior run; that is what this probe adds).

    That matters most for exactly the models this bench exists to compare. The threshold is a
    FRACTION of the window, so a 32,768-window model with a 4,096-token answer reserve compacts
    at 27,034 (26,214 before ADR-0240) -- which
    ``04-todo-cli`` (23-33k) and ``05-ledger`` (32-52k) both cross. ``trim_tail``, ``_split_index``,
    ``_adopt_compacted`` and the summarizer call would first execute on the smallest models,
    having never been exercised by a single benchmark run.

    Reports ``peak_context_tokens`` beside ``fired``: the peak alone cannot say whether the
    mechanism is healthy or dead, and ``fired: 0`` alone cannot say whether the context stayed
    small or the check is broken. The pair is readable; either number alone is not.

    Calls the ORIGINAL for the verdict rather than re-deriving ``n > threshold`` here -- a
    duplicated predicate would drift from the engine's and report a confident wrong "never
    fired". ``count_tokens`` is litellm's local token counter (no API call), so counting a second
    time for the peak costs only time.
    """
    from zakcode.agent.compact import Compactor

    stats: dict = {
        "checks": 0,
        "fired": 0,
        "peak_context_tokens": 0,
        "threshold_tokens": None,
        "context_window": None,
    }
    original = Compactor.should_compact

    def probe(self, messages, *, context_window, count_tokens, answer_room=0):
        verdict = original(
            self,
            messages,
            context_window=context_window,
            count_tokens=count_tokens,
            answer_room=answer_room,
        )
        stats["checks"] += 1
        stats["context_window"] = context_window
        if context_window:
            # The engine's own threshold (ADR-0240), never a re-derived copy of its formula.
            stats["threshold_tokens"] = self.threshold(context_window, answer_room=answer_room)
        stats["peak_context_tokens"] = max(stats["peak_context_tokens"], count_tokens(messages))
        if verdict:
            stats["fired"] += 1
        return verdict

    Compactor.should_compact = probe
    return stats


def _enable_engine_warnings() -> None:
    """Route the engine's WARNING log records to stderr, so the bench can SEE them.

    ``zakcode/__init__`` installs a ``NullHandler`` on the package logger -- correct library
    hygiene, and it also means ``logging.lastResort`` never fires, because lastResort only
    engages when NO handler is found anywhere in the chain. A NullHandler counts as one. So
    ``loop.py``'s ``logger.warning("provider rejected a malformed tool call; retrying ...")``
    -- and its rate-limit and timeout siblings -- were emitted correctly and went NOWHERE in
    every bench run this file has ever driven.

    Measured 2026-09-11: a bare ``logger.warning`` on a fresh interpreter DOES reach stderr
    via lastResort; the same call after ``import zakcode`` does not. The package logger
    propagates (``propagate=True``), so a root handler receives the record past the
    NullHandler -- which is what this installs.

    Why it matters: those warnings are the ONLY signal that a provider retry, a malformed
    tool call, or a rate limit occurred. None of them reach ``TurnResult`` -- a successful
    retry ends the turn ``completed`` with ``degraded=False`` and ``error=""`` -- so with the
    log swallowed, a run that fought through three malformed tool calls is byte-identical to
    a clean one in the report. That is the hazard the suite exists to detect, in the suite.
    """
    import logging

    logging.basicConfig(
        level=logging.WARNING,
        format="[engine] %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def main(argv: list[str]) -> int:
    _enable_engine_warnings()
    args = [a for a in argv if a != "--preflight"]
    if not args:
        print("usage: run_task.py [--preflight] <task_dir>", file=sys.stderr)
        return 2
    task_dir = Path(args[0]).resolve()
    if "--preflight" in argv:
        return preflight(task_dir)
    return run(task_dir)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
