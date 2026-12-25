#!/usr/bin/env python
"""Bench experiment: does the quality gate earn its tokens? — the activation evidence (increment 6e).

The answer to *"when does flipping the engine on win?"*. For ONE task it runs the agent several times
per condition on a SMALL model — gate **OFF** (the default) vs gate **ON** (seam A, the quality
engine) — grades every run with the held-out ``verify.py``, and reports the delta: pass-rate, $/run,
wall-clock. Run it across the suite and the pattern shows where quality-on raises pass-rate per dollar
— i.e. *when an operator should flip it on*.

Config (env, optional):
    ZBENCH_SMALL_MODEL        default groq/qwen/qwen3-32b   the model under test (the bet: small)
    ZBENCH_QUALITY_THRESHOLD  default 0.8                   the gate's ship threshold
    ZBENCH_RUNS               default 3                     runs per condition

Usage (from the repo root, with the repo venv):
    ./.venv/Scripts/python.exe bench/run_quality.py bench/tasks/04-todo-cli
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_task  # noqa: E402 — sibling bench script; reuse its interpreter-PATH + usage helpers

SMALL_MODEL = os.environ.get("ZBENCH_SMALL_MODEL", "groq/qwen/qwen3-32b")
THRESHOLD = float(os.environ.get("ZBENCH_QUALITY_THRESHOLD", "0.8"))
RUNS = int(os.environ.get("ZBENCH_RUNS", "3"))  # runs per condition — one sample is too noisy


def _build_agent(workspace: Path, spec: dict, *, quality_gate: bool):
    """An autonomous headless agent on the small model, with the quality gate ON or OFF."""
    from zakcode import Agent
    from zakcode.config import load_settings

    run_task._ensure_interpreter_on_path()
    base = load_settings()
    settings = base.model_copy(
        update={
            # A Path, NOT str(): model_copy does NOT re-validate, so a str defeats the
            # `workspace_root: Path` annotation and dies in load_settings_permissions
            # before any model call (the same trap run_task.py documents at length).
            "workspace_root": workspace,
            "default_model": SMALL_MODEL,
            "permission_mode": "autonomous",
            "max_cost_usd": spec.get("max_cost_usd", 1.0),
            "max_iterations": spec.get("max_iterations", 50),
            "api_base": None,
            "quality_gate": quality_gate,  # the only difference between the two runs
            "quality_gate_threshold": THRESHOLD,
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


def _grade(task_dir: Path, workspace: Path, spec: dict) -> bool:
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


def _run(task_dir: Path, spec: dict, *, quality_gate: bool) -> dict:
    """One agent attempt in a fresh seeded workspace with the gate on/off; run + grade. Never raises."""
    tag = "on" if quality_gate else "off"
    ws = Path(tempfile.mkdtemp(prefix=f"zq-{spec['id']}-{tag}-"))
    seed = task_dir / "workspace"
    if seed.is_dir():
        shutil.copytree(seed, ws, dirs_exist_ok=True)
    agent = _build_agent(ws, spec, quality_gate=quality_gate)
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
    shutil.rmtree(ws, ignore_errors=True)
    return {
        "quality_gate": quality_gate,
        "passed": passed,
        "stop_reason": stop_reason,
        "crashed": crashed,
        "cost_usd": round(snap["session_cost_usd"], 6),
        "elapsed_s": round(elapsed, 1),
    }


def _summarize(runs: list[dict]) -> dict:
    """Aggregate N runs of one condition into a pass-RATE + means (one run is too noisy — a single
    provider_error or unlucky sample says nothing)."""
    n = len(runs)
    passed = sum(1 for r in runs if r["passed"])
    return {
        "runs": n,
        "passed": passed,
        "pass_rate": round(passed / n, 3) if n else 0.0,
        "mean_cost_usd": round(sum(r["cost_usd"] for r in runs) / n, 6) if n else 0.0,
        "mean_time_s": round(sum(r["elapsed_s"] for r in runs) / n, 1) if n else 0.0,
        # Stop reasons surface noise (e.g. provider_error) so a flukey run is visible, not hidden.
        "stop_reasons": [r["crashed"] or r["stop_reason"] for r in runs],
    }


def run_experiment(task_dir: Path) -> dict:
    spec = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    off = _summarize([_run(task_dir, spec, quality_gate=False) for _ in range(RUNS)])
    on = _summarize([_run(task_dir, spec, quality_gate=True) for _ in range(RUNS)])
    return {
        "task": spec["id"],
        "model": SMALL_MODEL,
        "threshold": THRESHOLD,
        "runs_per_condition": RUNS,
        "gate_off": off,
        "gate_on": on,
        "result": {
            "off_pass_rate": off["pass_rate"],
            "on_pass_rate": on["pass_rate"],
            "pass_rate_delta": round(on["pass_rate"] - off["pass_rate"], 3),  # headline (+ = win)
            "mean_extra_cost_usd": round(on["mean_cost_usd"] - off["mean_cost_usd"], 6),
            "mean_extra_time_s": round(on["mean_time_s"] - off["mean_time_s"], 1),
        },
    }


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: run_quality.py <task_dir>", file=sys.stderr)
        return 2
    report = run_experiment(Path(argv[0]).resolve())
    print(json.dumps(report, indent=2))
    r = report["result"]
    print(
        f"\n[{report['task']}] {RUNS}x: gate OFF pass-rate={r['off_pass_rate']} -> ON "
        f"{r['on_pass_rate']} (delta={r['pass_rate_delta']:+}, +${r['mean_extra_cost_usd']:.4f}/run, "
        f"+{r['mean_extra_time_s']}s/run) on {SMALL_MODEL}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
