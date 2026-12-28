#!/usr/bin/env python
"""Cross-agent determinism arm: run ONE bench task N times through Claude Code or zakcode and
compare the files each run leaves (SHA-256 per file).

WHY THIS AXIS. The parity question has two blockers -- suite saturation and the model confound.
Saturation is closed by measurement (ADR-0151/0156: both arms pass everything, including three
tasks purpose-built to reject wrong answers). The model confound looked equally fatal, because
this arm runs Claude Code on a Claude model and zakcode on the pod's (cc_on_pod_census.py is the
arm that holds the model fixed).

IT IS NOT FATAL HERE. Determinism is a property of the LOOP, not of the model: each agent is
measured on the RUN-TO-RUN VARIANCE OF ITS OWN OUTPUTS. Nothing is compared across models, so
nothing is confounded by them. zakcode's side was measured first (ADR-0152: m05 at cap=64
reproduced 3/3 byte-identically with ZBENCH_PIN_IDENTITY set); without Claude Code's side
"zakcode is more deterministic" is an assertion. ADR-0157 has the first results of both.

THE HONEST FRAMING, which must travel with every number this prints: zakcode's 3/3 was measured
WITH identity pinning, a deliberate intervention. Claude Code gets no equivalent because none
exists to apply. So this is "zakcode with its determinism feature ON" vs "Claude Code as it
ships" -- a claim about an AVAILABLE CAPABILITY, not about two loops under identical treatment.

Pre-registered in bench/results/determinism-arm-preregistration.log BEFORE any run.

Usage:  ./.venv/bin/python bench/determinism_arm.py [--arm claude-code|zakcode] [--no-pin] \
            bench/tasks/02-median-bug [N]
The arm defaults to claude-code and N to 3; --no-pin drops zakcode's identity pin.
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent
MIN_AVAIL_MB = 800  # the box has 4 GB; a prior pass OOM-killed a 57-minute run (ADR-0156).
# Seconds one run may take before the arm kills the child (rc 124, no report, an INSTRUMENT
# FAILURE in the verdict). One per arm, because the two children are driven differently.
# ZBENCH_RUN_TIMEOUT_S replaces either for a campaign (see _wall_cap).
ZAKCODE_WALL_CAP_S = 1800
CLAUDE_CODE_WALL_CAP_S = 900


def _avail_mb() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return -1


def _wall_cap(default_s: int) -> int:
    """The per-run wall cap: ``ZBENCH_RUN_TIMEOUT_S`` when set and non-empty, else the arm's own.

    The cap was a literal until 2026-09-25, when a ten-engine pod with five lanes in flight sent
    12 of 42 runs into the 1800 s cap with the child still working -- every one a multi-file
    task, and every one reported as the agent's failure. Under load the cap measures the pod,
    not the loop, so a campaign sets it to what its load calls for. A bad value raises: a silent
    fall-back to the default would re-cap a campaign meant to run longer, and the timeouts would
    read exactly like the finding above."""
    raw = os.environ.get("ZBENCH_RUN_TIMEOUT_S", "").strip()
    return int(raw) if raw else default_s


def _digest_tree(ws: Path) -> dict[str, str]:
    """SHA-256 of every file the agent left. Paths are ws-relative so the temp-dir suffix --
    which differs by construction every run -- cannot leak into the comparison."""
    out: dict[str, str] = {}
    for p in sorted(ws.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            out[str(p.relative_to(ws))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _trace_interventions(trace_dir: Path) -> dict[str, int]:
    """The intervention tally run_task.py puts in its report, re-derived from the trace files the
    engine checkpointed under ``trace_dir`` -- for a run that never printed a report. Same key as
    the report's (``data.kind``, else the first 40 chars of ``detail``) and the same most-common
    order, so a row filled from the file reads exactly like a row filled from the report; the one
    difference is that a checkpoint can trail the kill by one tool batch. Root turns only
    (``turn_N.jsonl``), which is all the report counts too."""
    counts: collections.Counter[str] = collections.Counter()
    for path in sorted(trace_dir.glob("*/turn_*.jsonl")):
        with contextlib.suppress(OSError):
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("kind") != "intervention":
                    continue
                data = rec.get("data") or {}
                counts[data.get("kind") or (rec.get("detail") or "?")[:40]] += 1
    return dict(counts.most_common())


_SOURCE_SUFFIXES = (".py", ".md", ".txt", ".csv", ".json", ".toml", ".yaml", ".yml", ".cfg", ".ini")


_PRIVATE_NOTE = "<redacted: private fixture (task.json private_sources); sha256 in digests>"


def _capture_sources(ws: Path, private: tuple[str, ...] = ()) -> dict[str, str]:
    """Text of the task's own small output files. A digest says THAT two runs differ; only the
    content says HOW, and 'differs in a comment' and 'differs in the algorithm' are not the same
    finding. Bounded at 4 KB/file so this can never become the reason a run is unaffordable.

    Captured Python only until ADR-0164: an m-task whose output is a ``count.md`` produced a
    within-cell digest difference that could not be inspected afterwards (both sources empty).
    Now every small text file the task can write; binaries are skipped by the decode error.

    Paths listed in the task's ``private_sources`` (a private guide installed from a gitignored
    asset — the real-guide cells) are recorded as a redaction note, never their text: the result
    JSON is committed to a public repository, and 4 KB of a private file is the file."""
    out: dict[str, str] = {}
    for p in sorted(ws.rglob("*")):
        if not p.is_file() or p.suffix not in _SOURCE_SUFFIXES or "__pycache__" in p.parts:
            continue
        if any(part.startswith(".") for part in p.relative_to(ws).parts):
            continue  # zakcode's own markers / VCS dirs are not task output
        rel = str(p.relative_to(ws))
        if rel in private:
            out[rel] = _PRIVATE_NOTE
            continue
        with contextlib.suppress(OSError, UnicodeDecodeError):
            out[rel] = p.read_text(encoding="utf-8")[:4096]
    return out


def _private(spec: dict) -> tuple[str, ...]:
    """The task's private fixture paths (relative to the workspace), from task.json."""
    return tuple(spec.get("private_sources") or ())


_RUN_COUNTER = itertools.count(1)  # per-process run index, for per-run request dumps


def one_run_zakcode(task_dir: Path, spec: dict, timeout_s: int = ZAKCODE_WALL_CAP_S, pin: bool = True) -> dict:
    """zakcode arm, WITH ZBENCH_PIN_IDENTITY -- its determinism feature switched ON.

    run_task.py under the pin uses a CONSTANT workspace path (/tmp/zbench-pinned-<id>), wiped
    and re-seeded at the start of each run, so the workspace survives the process and can be
    digested here by the same _digest_tree the reference arm uses. Identical instrument on both
    sides is the whole point: two different digest functions would make any difference between
    the arms unattributable. Every other run gets a directory THIS arm makes and hands down
    (ZBENCH_WORKSPACE), so the path is known even when the run is killed at the cap."""
    import os
    # KEEP_WORKSPACE is load-bearing, not convenience: run_task.py deletes the workspace on
    # success, and digesting a deleted directory yields an empty set that compares equal to any
    # other empty set -- a vacuous "identical" verdict. The guard in main() refuses that, but the
    # capture has to actually work for the arm to produce a result at all.
    env = dict(os.environ, ZBENCH_KEEP_WORKSPACE="1")
    if pin:
        env["ZBENCH_PIN_IDENTITY"] = os.environ.get("ZBENCH_PIN_MODE", "1")
    # The arm makes the workspace and hands it down (ZBENCH_WORKSPACE), except under the full
    # pin, whose constant path both sides already know. Until 2026-09-26 an unpinned run's
    # mkdtemp path was learned only from the child's REPORT -- which a run killed at the wall
    # cap never prints -- so every capped run digested as ZERO files, an INSTRUMENT FAILURE
    # that refused the whole cell's verdict over the two runs that had finished (measured on
    # two campaigns: three of three capped runs, then a run whose turn-3 Write and turn-4 Edit
    # had succeeded before the cap), and the real workspace leaked in the temp dir (37 on one
    # box). mkdtemp keeps the per-run suffix that the prompt's "Workspace root" line carries,
    # so unpinned runs still vary the way basin sampling needs; only the arm now knows the path
    # before the child runs, and it removes the directory after digesting it.
    constant_path = pin and env["ZBENCH_PIN_IDENTITY"] != "session"
    if constant_path:
        ws = Path(tempfile.gettempdir()) / f"zbench-pinned-{spec['id']}"
    else:
        ws = Path(tempfile.mkdtemp(prefix=f"zbench-{spec['id']}-"))
        env["ZBENCH_WORKSPACE"] = str(ws)
    # ZBENCH_DUMP_REQUESTS (run_task.py) writes call-NNN.json into ONE directory, so N children
    # sharing the arm's environment would overwrite each other and the diff the pre-registered
    # protocol calls for ("dump requests and diff before attributing", ADR-0157) would compare a
    # run with itself. Each run gets its own subdirectory.
    k = next(_RUN_COUNTER)
    if os.environ.get("ZBENCH_DUMP_REQUESTS"):
        env["ZBENCH_DUMP_REQUESTS"] = str(Path(os.environ["ZBENCH_DUMP_REQUESTS"]) / f"run-{k}")
    # The engine checkpoints its decision trace (every usage row, every gate or recovery
    # intervention, the stop -- TurnTrace) to ZAKCODE_TRACE_DIR after every tool batch. Until
    # now the arm read that trace only through the child's REPORT, which a run that outlives
    # the cap never prints: the kill discarded exactly the evidence that would say why it
    # outlived it (measured 2026-09-25: a 3600 s death on a multi-file cell left a row with no
    # turn count, no latency and no intervention -- it could say "timeout" and nothing else).
    # One directory per run, outside the workspace so the digests never see it, kept afterwards
    # the way a failed run's workspace is kept; the row names it.
    trace_dir = Path(tempfile.mkdtemp(prefix=f"zbench-trace-{spec['id']}-run{k}-"))
    env["ZAKCODE_TRACE_DIR"] = str(trace_dir)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(BENCH / "run_task.py"), str(task_dir)],
            capture_output=True, text=True, timeout=timeout_s, env=env,
        )
        rc, stdout, stderr_tail = proc.returncode, proc.stdout, proc.stderr.strip()[-300:]
    except subprocess.TimeoutExpired:
        rc, stdout, stderr_tail = 124, "", f"exceeded {timeout_s}s"
    elapsed = time.perf_counter() - t0

    rep: dict = {}
    try:
        txt = stdout.strip()
        start = txt.rfind("\n{")
        rep = json.loads(txt if txt.startswith("{") else txt[start:].strip())
    except (json.JSONDecodeError, ValueError):
        rep = {}

    # The report names the workspace too; when it is absolute and present it is the path the
    # arm handed down (or the pinned constant), and it wins, so a child that wrote elsewhere is
    # still digested where it wrote. A capped run prints no report, and the arm's own path
    # stands -- that is the whole point of handing it down.
    reported = rep.get("workspace") or ""
    if reported.startswith("/") and Path(reported).is_dir():
        ws = Path(reported)
    digests = _digest_tree(ws) if ws.is_dir() else {}
    sources = _capture_sources(ws, _private(spec)) if ws.is_dir() else {}
    if not constant_path:
        shutil.rmtree(ws, ignore_errors=True)  # the arm owns the run's directory: digest, then remove
    # A run that printed no report (the cap, a crash) is tallied from the checkpointed trace
    # files instead, so a timeout row can say which gates fired before the kill. A report's own
    # tally -- even an empty one, a clean run -- is never second-guessed by the file.
    from_report = "trace_interventions" in rep
    interventions = (
        (rep.get("trace_interventions") or {}) if from_report else _trace_interventions(trace_dir)
    )
    return {
        "cli_rc": rc,
        "workspace": str(ws),
        "pin": pin,
        "temperature_env": os.environ.get("ZAKCODE_TEMPERATURE", "unset"),
        "elapsed_s": round(elapsed, 1),
        "num_turns": rep.get("iterations"),
        "total_cost_usd": rep.get("session_cost_usd"),
        "verify_rc": 0 if rep.get("success") else 1,
        # The runner's report carries the verifier's own tail under `verify_out`; until 2026-09-12
        # this stored the run's stop_reason there instead, so a GAP row could never name its
        # verify reason (the CC arm below always stored the real tail). stop_reason keeps its own key.
        "verify_out": str(rep.get("verify_out") or "")[:300],
        "stop_reason": str(rep.get("stop_reason")),
        # The census (intervention_coverage.py) tallies this per row; until 2026-09-13 only
        # run_task's single-run report carried it, so no arm cell could show a kind as recorded.
        "trace_interventions": interventions,
        "trace_source": "report" if from_report else "trace-file",
        "trace_dir": str(trace_dir),
        # A report has a `success` key even when the task failed; its absence means the child
        # never got as far as running the agent (crash, config refusal, import error).
        "no_report": "success" not in rep,
        "stderr_tail": stderr_tail,
        "digests": digests,
        "py_digests": {k: v for k, v in digests.items() if k.endswith(".py")},
        "sources": sources,
    }


def one_run(task_dir: Path, spec: dict, timeout_s: int = CLAUDE_CODE_WALL_CAP_S) -> dict:
    ws = Path(tempfile.mkdtemp(prefix=f"zbench-det-{spec['id']}-"))
    seed = task_dir / "workspace"
    if seed.is_dir():
        shutil.copytree(seed, ws, dirs_exist_ok=True)

    # IDENTICAL to bench/run_claude_code.py's invocation. Any divergence here would measure a
    # different code path than the arm this is being compared against (probe-with-canonical-
    # code-path.md: canonical BINARY is not canonical INVOCATION).
    cmd = [
        "claude", "-p", spec["prompt"],
        "--allowedTools", "Read,Write,Edit,Bash,Glob,Grep",
        "--output-format", "json",
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, timeout=timeout_s)
        rc, stdout, stderr_tail = proc.returncode, proc.stdout, proc.stderr.strip()[-300:]
    except subprocess.TimeoutExpired:
        rc, stdout, stderr_tail = 124, "", f"exceeded {timeout_s}s"
    elapsed = time.perf_counter() - t0

    meta: dict = {}
    try:
        meta = json.loads(stdout) if stdout.strip().startswith("{") else {}
    except json.JSONDecodeError:
        meta = {}

    verify_rc, verify_out = None, ""
    vf = task_dir / "verify.py"
    if vf.is_file():
        try:
            vp = subprocess.run(
                [sys.executable, str(vf)], cwd=ws, capture_output=True, text=True,
                timeout=spec.get("verify_timeout_s", 120),
            )
            verify_rc, verify_out = vp.returncode, (vp.stdout + vp.stderr).strip()[-300:]
        except subprocess.TimeoutExpired:
            verify_rc, verify_out = 124, "verify timed out"

    digests = _digest_tree(ws)
    sources = _capture_sources(ws, _private(spec))
    shutil.rmtree(ws, ignore_errors=True)
    return {
        "cli_rc": rc,
        "elapsed_s": round(elapsed, 1),
        "num_turns": meta.get("num_turns"),
        "total_cost_usd": meta.get("total_cost_usd"),
        "verify_rc": verify_rc,
        "verify_out": verify_out,
        "stderr_tail": stderr_tail,
        "digests": digests,
        # Secondary view: the task's own source. Reported BESIDE the pre-registered primary
        # (every file), never instead of it.
        "py_digests": {k: v for k, v in digests.items() if k.endswith(".py")},
        "sources": sources,
    }


def main(argv: list[str]) -> int:
    arm = "claude-code"
    pin = "--no-pin" not in argv
    argv = [a for a in argv if a != "--no-pin"]
    if "--arm" in argv:
        i = argv.index("--arm")
        arm = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    task_dir = Path(argv[0]).resolve()
    n = int(argv[1]) if len(argv) > 1 else 3
    cap = _wall_cap(ZAKCODE_WALL_CAP_S if arm == "zakcode" else CLAUDE_CODE_WALL_CAP_S)
    runner = ((lambda td, sp: one_run_zakcode(td, sp, timeout_s=cap, pin=pin)) if arm == "zakcode"
              else (lambda td, sp: one_run(td, sp, timeout_s=cap)))
    cell = (f"pin{(os.environ.get('ZBENCH_PIN_MODE','1') if pin else 'OFF')}-temp{os.environ.get('ZAKCODE_TEMPERATURE','default')}"
            if arm == "zakcode" else "asships")
    spec = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    print(f"determinism arm: {spec['id']} x{n} through {arm}"
          + (f" (pin={'ON' if pin else 'OFF'}, ZAKCODE_TEMPERATURE={os.environ.get('ZAKCODE_TEMPERATURE','unset')})"
             if arm == "zakcode" else " (as it ships)") + f", wall cap {cap}s per run\n")

    runs = []
    for i in range(n):
        avail = _avail_mb()
        if avail < MIN_AVAIL_MB:
            print(f"ABORT before run {i+1}: only {avail}MB available (<{MIN_AVAIL_MB}MB). "
                  "Refusing to repeat the OOM that killed a 57-minute pass.")
            return 3
        print(f"  run {i+1}/{n}  (mem available {avail}MB) ...", flush=True)
        r = runner(task_dir, spec)
        runs.append(r)
        print(f"    verify_rc={r['verify_rc']} turns={r['num_turns']} "
              f"cost=${r['total_cost_usd'] or 0:.4f} {r['elapsed_s']}s "
              f"files={len(r['digests'])}", flush=True)

    print("\n" + "=" * 78)
    print(f"RESULTS  {spec['id']}  N={n}  arm={arm}"
          + ("  (determinism feature ON)" if arm == "zakcode" else "  (as it ships, no pinning available)"))
    print("=" * 78)

    passes = sum(1 for r in runs if r["verify_rc"] == 0)
    turns = [r["num_turns"] for r in runs]
    print(f"P2 outcome stability : {passes}/{n} verify_rc==0")
    print(f"P3 turn variance     : {turns}  -> spread {max(t for t in turns if t is not None) - min(t for t in turns if t is not None)}"
          if all(t is not None for t in turns) else f"P3 turn variance     : {turns}")

    # An EMPTY digest set compares equal to another empty digest set, so a runner that captured
    # nothing prints "IDENTICAL across all runs" -- the exact shape this campaign keeps finding:
    # an instrument that stopped measuring reports the same thing as a clean world. Measured here
    # 2026-09-12: the zakcode arm digested a workspace run_task.py had already deleted, scored
    # 0 files, and rendered a perfect determinism verdict. It was caught by the `files=` count
    # printed beside the verdict, not by the verdict looking wrong. Refuse instead.
    empty = [i + 1 for i, r in enumerate(runs) if not r["digests"]]
    # The same vacuity one level up (measured 2026-09-12, first cross-box run): the child
    # crashed at startup on a config check, produced NO report, and left the SEEDED task files
    # untouched -- a non-empty digest set that is identical across runs because nothing ran.
    # "IDENTICAL across all runs" printed over three 1.7s crashes. A run that produced no report
    # has not measured the agent, so it cannot contribute to an identity verdict either way.
    # (0/N verify_rc==0 with reports IS a result -- deterministic wrong output -- and stays.)
    noreport = [i + 1 for i, r in enumerate(runs) if r.get("no_report")]
    if empty or noreport:
        if empty:
            print(f"\nINSTRUMENT FAILURE: run(s) {empty} captured ZERO files. An empty digest set "
                  "compares equal to an empty digest set, so a determinism verdict here would be "
                  "vacuous. Refusing to render one. Fix the capture, then re-run.")
        # Two very different runs print no report: a child that crashed before the agent ran, and
        # a child killed at the wall cap after running for the whole cap. Until 2026-09-26 both
        # read as the first ("the digested files are the untouched seed") -- false for a capped
        # run, whose workspace the arm now captures: its files are what the agent left, and its
        # row says which gates fired. What it still lacks is a verify result, and a half-finished
        # workspace compared against finished ones would read as a spurious divergence.
        capped = [i for i in noreport if runs[i - 1].get("cli_rc") == 124]
        crashed = [i for i in noreport if i not in capped]
        if crashed:
            print(f"\nINSTRUMENT FAILURE: run(s) {crashed} produced NO report -- the child exited "
                  "before the agent ran, so the digested files are the untouched seed. Refusing to "
                  "render an identity verdict over runs that never ran. Last stderr line of each:")
            for i in crashed:
                print(f"    run {i}: {runs[i - 1].get('stderr_tail', '').strip().splitlines()[-1:] or ['(no stderr)']}")
        if capped:
            print(f"\nINSTRUMENT FAILURE: run(s) {capped} outlived the wall cap and were killed before "
                  "a report. The files each left are digested in its row and its trace names the "
                  "gates that fired, but a half-finished workspace has no verify result and cannot "
                  "join an identity verdict. Refusing to render one over it.")
        out = BENCH / "results" / f"determinism-{arm}-{cell}-{spec['id']}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"task": spec["id"], "arm": arm, "cell": cell, "n": n, "wall_cap_s": cap,
                                   "instrument_failure": (f"runs {empty} captured zero files; " if empty else "")
                                   + (f"runs {noreport} produced no report" if noreport else ""),
                                   "runs": runs}, indent=2), encoding="utf-8")
        return 4 if empty else 5

    for label, key in (("PRIMARY (every file)", "digests"), ("secondary (*.py only)", "py_digests")):
        sets = [json.dumps(r[key], sort_keys=True) for r in runs]
        identical = len(set(sets)) == 1
        print(f"\n{label}: {'IDENTICAL across all runs' if identical else f'{len(set(sets))} DISTINCT output states across {n} runs'}")
        # Name the files that actually differ -- a bare "not identical" does not say what moved.
        allnames = sorted({k for r in runs for k in r[key]})
        for name in allnames:
            vals = [r[key].get(name, "(absent)")[:12] for r in runs]
            if len(set(vals)) > 1:
                print(f"    DIFFERS  {name:28} {vals}")

    out = BENCH / "results" / f"determinism-{arm}-{cell}-{spec['id']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # wall_cap_s travels with the runs: a timeout count means nothing without the cap it hit.
    out.write_text(json.dumps({"task": spec["id"], "arm": arm, "cell": cell, "n": n, "wall_cap_s": cap, "runs": runs},
                              indent=2), encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    if not sys.argv[1:]:
        print("usage: determinism_arm.py [--arm claude-code|zakcode] <task_dir> [N]", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1:]))
