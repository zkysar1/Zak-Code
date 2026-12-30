#!/usr/bin/env python
"""Bench experiment: does N-small fan-out beat one big call? (the quality engine's central bet)

For ONE task this runs **N attempts with a SMALL model** (diverse via temperature) and **one attempt
with a BIG model**, and grades every attempt with the held-out oracle (`verify.py`). It then picks one
small attempt twice: JUDGE-ONLY (:func:`zakcode.quality.best_of`, a pairwise tournament that reads the
candidates' source and does not run them) and HYBRID (:func:`zakcode.quality.select_best`: only the
attempts that pass the oracle, ranked by the judge). So we can separate three things:

* **generation ceiling** — did *any* of the N small attempts pass? (best the fan-out could do)
* **best-of-N result** — did the HYBRID-selected small attempt pass? (the real product outcome)
* **judge quality** — when a passing attempt existed, did the judge alone pick one? (selection skill)

…and compare all of that, on pass-rate / $ / wall-clock, against the single big-model run. That is
the falsifiable test: if the selected small solution passes where (or as often as) the big one
does, at less cost, the bet holds; if not, we just saved ourselves from gearing the loop toward a
loss.

Config (env, all optional):
    ZBENCH_SMALL_MODEL   default groq/qwen/qwen3-32b      the cheap fan-out model
    ZBENCH_BIG_MODEL     default openai/gpt-4o-mini       the single-shot capable model
    ZBENCH_JUDGE_MODEL   default = ZBENCH_SMALL_MODEL      the selector (default: all-small pipeline)
    ZBENCH_N             default 3                         attempts in the fan-out
    ZBENCH_SMALL_TEMP    default 0.7                       sampling temperature for diversity
    ZBENCH_VOTES         default 1                         judge votes per pairwise comparison

Usage (from the repo root, with the repo venv):
    ./.venv/Scripts/python.exe bench/run_bestof.py bench/tasks/04-todo-cli
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_task  # noqa: E402 — sibling bench script; reuse its interpreter-PATH + usage helpers

SMALL_MODEL = os.environ.get("ZBENCH_SMALL_MODEL", "groq/qwen/qwen3-32b")
BIG_MODEL = os.environ.get("ZBENCH_BIG_MODEL", "openai/gpt-4o-mini")
JUDGE_MODEL = os.environ.get("ZBENCH_JUDGE_MODEL", SMALL_MODEL)
N = int(os.environ.get("ZBENCH_N", "3"))
SMALL_TEMP = float(os.environ.get("ZBENCH_SMALL_TEMP", "0.7"))
VOTES = int(os.environ.get("ZBENCH_VOTES", "1"))  # pairwise panel size per judge comparison

#: Source extensions serialized as a "solution" for the judge to read (it can't run the code).
_SRC_EXTS = {".py", ".js", ".ts", ".sh", ".rb", ".go", ".rs", ".java", ".txt", ".md", ".json", ".toml"}


def _progress(msg: str) -> None:
    """A flushed stderr line, so a KILLED run still shows how far it got.

    Everything else this script emits lands in one ``json.dumps`` at the very end,
    so a ``timeout`` kill leaves a ZERO-BYTE log -- indistinguishable from a run that
    never started. Measured 2026-09-11: an 1800s cap on ``05-ledger`` (4 sequential
    attempts at ~480s each, plus two judging tournaments) produced exactly that, and
    only an ``echo $?`` in the calling shell revealed the rc=124. A partial result is
    worth far more than a clean-looking nothing.
    """
    print(f"[bestof] {time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def _build_agent_for(workspace: Path, spec: dict, model: str, temperature: float):
    """An autonomous headless agent pinned to ONE model (not zakpick) at ``temperature``.

    Pinning ``default_model`` to a concrete litellm string makes the whole attempt run on that one
    model — a clean single-model candidate, no per-category routing or escalation.
    """
    from zakcode import Agent
    from zakcode.config import load_settings

    run_task._ensure_interpreter_on_path()
    base = load_settings()  # loads the repo .env -> provider keys into os.environ for litellm
    settings = base.model_copy(
        update={
            # A Path, NOT str(): model_copy does NOT re-validate, so a str defeats the
            # `workspace_root: Path` annotation and dies in load_settings_permissions
            # before any model call (the same trap run_task.py documents at length).
            "workspace_root": workspace,
            "default_model": model,
            "temperature": temperature,
            "permission_mode": "autonomous",
            "max_cost_usd": spec.get("max_cost_usd", 1.0),
            "max_iterations": spec.get("max_iterations", 50),
            "api_base": None,
        }
    )
    return Agent(
        settings=settings,
        enable_compaction=True,
        enable_rules=False,
        enable_skills=False,
        enable_subagents=False,
        enable_mcp=False,
        enable_plugins=False,
    )


def _serialize_solution(workspace: Path, *, max_per_file: int = 3000, max_total: int = 12000) -> str:
    """Concatenate the workspace's source files (capped) — the artifact the judge reads."""
    parts: list[str] = []
    total = 0
    for f in sorted(workspace.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in _SRC_EXTS or ".git" in f.parts:
            continue
        try:
            content = f.read_text(encoding="utf-8", errors="replace")[:max_per_file]
        except OSError:
            continue
        chunk = f"--- {f.relative_to(workspace)} ---\n{content}\n\n"
        if total + len(chunk) > max_total:
            break
        parts.append(chunk)
        total += len(chunk)
    return "".join(parts) or "(no source files produced)"


def _grade(task_dir: Path, workspace: Path, spec: dict) -> bool:
    """Run the held-out oracle (verify.py) against ``workspace``; True iff it exits 0."""
    import subprocess

    vf = task_dir / "verify.py"
    if not vf.is_file():
        return False
    try:
        proc = subprocess.run(
            [sys.executable, str(vf)],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=spec.get("verify_timeout_s", 120),
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def _run_attempt(task_dir: Path, spec: dict, model: str, temperature: float, tag: str) -> dict:
    """One agent attempt in a fresh seeded workspace: run, grade, serialize. Never raises."""
    _progress(f"attempt {tag} starting ({model})")
    ws = Path(tempfile.mkdtemp(prefix=f"zbof-{spec['id']}-{tag}-"))
    seed = task_dir / "workspace"
    if seed.is_dir():
        shutil.copytree(seed, ws, dirs_exist_ok=True)
    agent = _build_agent_for(ws, spec, model, temperature)
    stop_reason = None
    crashed = None
    t0 = time.perf_counter()
    try:
        result = agent.run_turn(spec["prompt"])
        stop_reason = result.stop_reason
    except Exception as e:  # noqa: BLE001 — a crash is a (failed) result, not a runner error
        crashed = f"{type(e).__name__}: {e}"
    elapsed = time.perf_counter() - t0
    snap = run_task._usage_snapshot(agent)
    passed = _grade(task_dir, ws, spec) if crashed is None else False
    _progress(f"attempt {tag} done passed={passed} elapsed={elapsed:.0f}s crashed={crashed}")
    return {
        "tag": tag,
        "model": model,
        "passed": passed,
        "stop_reason": stop_reason,
        "crashed": crashed,
        "cost_usd": round(snap["session_cost_usd"], 6),
        "elapsed_s": round(elapsed, 1),
        "solution": _serialize_solution(ws),
        "_ws": ws,
    }


def run_experiment(task_dir: Path) -> dict:
    spec = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))

    # N small attempts (diverse), one big attempt. Run sequentially for rate-limit safety; record
    # per-attempt time so both the sequential (sum) and the parallelizable (max) wall-clock are known.
    small = [_run_attempt(task_dir, spec, SMALL_MODEL, SMALL_TEMP, f"small{i}") for i in range(N)]
    big = _run_attempt(task_dir, spec, BIG_MODEL, 0.0, "big")

    # Two selectors, to show the measured fix. JUDGE-ONLY (the LLM reads each candidate's source and
    # ranks pairwise) is what FAILED on 04 -- it can pick a failing attempt over a passing one. The
    # HYBRID (select_best) first FILTERS to the attempts that actually pass (the oracle -- here the
    # per-attempt verify grade already computed, so it is free), then judge-RANKS the survivors.
    # Oracle for "works", judge for "good".
    judge_ws = Path(tempfile.mkdtemp(prefix="zbof-judge-"))
    judge_provider = _build_agent_for(judge_ws, spec, JUDGE_MODEL, 0.0).provider
    from zakcode.quality import best_of, select_best

    texts = [a["solution"] for a in small]
    _progress(f"judging: best_of (judge-only) over {len(texts)} candidates")
    judge_only_index, judge_usage = asyncio.run(
        best_of(judge_provider, criteria=spec["prompt"], candidates=texts, votes=VOTES)
    )

    async def _oracle(i: int) -> bool:
        return small[i]["passed"]

    _progress("judging: select_best (hybrid, oracle-first)")
    hybrid_index, hybrid_usage = asyncio.run(
        select_best(
            judge_provider, criteria=spec["prompt"], candidates=texts, oracle=_oracle, votes=VOTES
        )
    )

    any_small_passed = any(a["passed"] for a in small)
    judge_only_passed = small[judge_only_index]["passed"]
    hybrid_passed = small[hybrid_index]["passed"]
    small_cost = sum(a["cost_usd"] for a in small)
    hybrid_judge_cost = round(hybrid_usage.cost_usd, 6)
    bestof_cost = round(small_cost + hybrid_judge_cost, 6)  # product path = the hybrid selector

    shutil.rmtree(judge_ws, ignore_errors=True)  # the judge agent's throwaway workspace
    for a in (*small, big):  # tidy temp workspaces; the report has the data
        shutil.rmtree(a.pop("_ws"), ignore_errors=True)
        a.pop("solution")  # drop the (large) serialized source from the report

    return {
        "task": spec["id"],
        "config": {
            "small_model": SMALL_MODEL,
            "big_model": BIG_MODEL,
            "judge_model": JUDGE_MODEL,
            "n": N,
            "small_temp": SMALL_TEMP,
            "votes": VOTES,
        },
        "small_attempts": small,
        "big": big,
        "result": {
            "any_small_passed": any_small_passed,  # the fan-out's generation ceiling
            # judge-ONLY selection (reads source) — the gap measured on 04
            "judge_only_index": judge_only_index,
            "judge_only_passed": judge_only_passed,
            "judge_only_optimal": (judge_only_passed if any_small_passed else None),
            # HYBRID selection (oracle filters "works", judge ranks "good") — the fix
            "hybrid_index": hybrid_index,
            "hybrid_passed": hybrid_passed,
            "oracle_rescued_a_win": hybrid_passed and not judge_only_passed,
            "big_passed": big["passed"],
            "bestof_cost_usd": bestof_cost,
            "bestof_judge_cost_usd": hybrid_judge_cost,
            "bestof_time_sequential_s": round(sum(a["elapsed_s"] for a in small), 1),
            "bestof_time_parallel_est_s": round(max(a["elapsed_s"] for a in small), 1),
            "big_cost_usd": big["cost_usd"],
            "big_time_s": big["elapsed_s"],
            # The headline: the HYBRID best-of-N (the product path) vs big.
            "bestof_won_where_big_lost": hybrid_passed and not big["passed"],
            "bestof_lost_where_big_won": big["passed"] and not hybrid_passed,
            "bestof_cheaper_than_big": bestof_cost < big["cost_usd"],
        },
    }


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: run_bestof.py <task_dir>", file=sys.stderr)
        return 2
    report = run_experiment(Path(argv[0]).resolve())
    print(json.dumps(report, indent=2))
    r = report["result"]
    print(
        f"\n[{report['task']}] best-of-{N}({SMALL_MODEL}) hybrid_passed={r['hybrid_passed']} "
        f"(judge-only={r['judge_only_passed']}, ceiling={r['any_small_passed']}) "
        f"${r['bestof_cost_usd']:.4f}  vs  big({BIG_MODEL}) passed={r['big_passed']} "
        f"${r['big_cost_usd']:.4f}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
