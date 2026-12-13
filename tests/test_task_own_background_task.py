"""ADR-0397: the ``task`` tool refuses a delegation that names a still-running background task of
THIS session. A sub-agent has its own task table, so it cannot wait on, read the status of or stop
that task; the parent waits with ``TaskOutput`` itself, in one call.

What was measured is recorded in ADR-0397.

ADR-0428: a delegation that names a FINISHED background task of this session is sent with that
task's facts (status, exit code, command, output file), which the child cannot look up.

Driven by a fake spawner and a real :class:`BackgroundTasks` over records whose status is derived as
in production (a live pid and no exit file is ``running``; an exit file is ``completed``).
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

from zakcode.agent.subagent import SubAgentResult
from zakcode.background import BackgroundTask, BackgroundTasks
from zakcode.tools.base import ToolContext
from zakcode.tools.builtins.task import TaskTool
from zakcode.usage import Usage

TASK_ID = "d8be08327"


class _Spawner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def spawn(self, *, type_name: str, prompt: str) -> SubAgentResult:
        self.calls.append((type_name, prompt))
        return SubAgentResult(name=type_name, summary="done", usage=Usage(total_tokens=1))

    def available_types(self) -> list[str]:
        return ["general-purpose"]

    def default_type(self) -> str:
        return "general-purpose"


def _record(tmp_path: Path, task_id: str = TASK_ID, *, exited: bool = False) -> BackgroundTask:
    out = tmp_path / f"{task_id}.out"
    out.write_text("SELECTWALK_RC=0\n", encoding="utf-8")
    exit_file = tmp_path / f"{task_id}.exit"
    if exited:
        exit_file.write_text("0\n", encoding="utf-8")
    return BackgroundTask(
        id=task_id,
        command="py -3 core/scripts/worker_execute.py select-walk --top 10",
        cwd=str(tmp_path),
        output_file=str(out),
        exit_file=str(exit_file),
        pid=os.getpid(),  # alive for the whole test, so no exit file reads as running
        started_at="2026-11-19T18:44:47Z",
    )


def _ctx(tmp_path: Path, spawner: _Spawner, records: list[BackgroundTask] | None) -> ToolContext:
    if records is None:
        return ToolContext(workspace_root=tmp_path, spawner=spawner)
    tasks = BackgroundTasks(SimpleNamespace(background_tasks=records), tasks_dir=tmp_path)
    return ToolContext(workspace_root=tmp_path, spawner=spawner, background_tasks=tasks)


async def test_a_running_task_named_by_id_is_refused_before_any_child(tmp_path: Path) -> None:
    rec = _record(tmp_path)
    tasks = BackgroundTasks(SimpleNamespace(background_tasks=[rec]), tasks_dir=tmp_path)
    assert tasks.status(rec)[0] == "running"  # control: the fixture is the live case
    spawner = _Spawner()
    prompt = f"Wait for background task {TASK_ID} to finish and report which goal it selected."
    result = await TaskTool().execute(
        {"tasks": [{"prompt": prompt}]}, _ctx(tmp_path, spawner, [rec])
    )
    assert result.is_error
    assert spawner.calls == [], "no sub-agent may start on a refused delegation"
    assert f'TaskOutput(task_id="{TASK_ID}", timeout=600000)' in result.output
    assert rec.output_file in result.output
    assert result.data == {"refused": "names_own_running_background_task", "task_id": TASK_ID}


async def test_a_running_task_named_by_its_output_file_is_refused(tmp_path: Path) -> None:
    rec = _record(tmp_path)
    spawner = _Spawner()
    prompt = f"Read {rec.output_file} once it is complete and summarise the candidates."
    result = await TaskTool().execute(
        {"tasks": [{"prompt": prompt}]}, _ctx(tmp_path, spawner, [rec])
    )
    assert result.is_error and spawner.calls == []


async def test_the_single_delegation_shape_is_refused_too(tmp_path: Path) -> None:
    rec = _record(tmp_path)
    spawner = _Spawner()
    args = {"description": "wait", "prompt": f"TaskOutput {TASK_ID} and report it."}
    result = await TaskTool().execute(args, _ctx(tmp_path, spawner, [rec]))
    assert result.is_error and spawner.calls == []


async def test_a_batch_is_refused_whole_and_names_the_subtask(tmp_path: Path) -> None:
    rec = _record(tmp_path)
    spawner = _Spawner()
    tasks = [{"prompt": "survey the tests"}, {"prompt": f"poll task {TASK_ID} until it exits"}]
    result = await TaskTool().execute({"tasks": tasks}, _ctx(tmp_path, spawner, [rec]))
    assert result.is_error
    assert result.output.startswith("task[1] names background task")
    assert spawner.calls == [], "the innocent sibling does not start either"


async def test_a_finished_task_may_be_delegated(tmp_path: Path) -> None:
    rec = _record(tmp_path, exited=True)
    spawner = _Spawner()
    prompt = f"Summarise the output of task {TASK_ID} in {rec.output_file}."
    result = await TaskTool().execute(
        {"tasks": [{"prompt": prompt}]}, _ctx(tmp_path, spawner, [rec])
    )
    assert not result.is_error
    assert len(spawner.calls) == 1
    type_name, sent = spawner.calls[0]
    assert type_name == "general-purpose" and sent.startswith(prompt)  # facts follow (ADR-0428)


async def test_an_id_inside_a_longer_token_is_not_a_match(tmp_path: Path) -> None:
    rec = _record(tmp_path)
    spawner = _Spawner()
    for prompt in (f"commit {TASK_ID}1 broke it", f"see x{TASK_ID} in the log", f"{TASK_ID}-old"):
        result = await TaskTool().execute(
            {"tasks": [{"prompt": prompt}]}, _ctx(tmp_path, spawner, [rec])
        )
        assert not result.is_error, prompt
    assert len(spawner.calls) == 3


async def test_a_prompt_naming_no_task_spawns_as_before(tmp_path: Path) -> None:
    spawner = _Spawner()
    rec = _record(tmp_path)
    result = await TaskTool().execute(
        {"tasks": [{"prompt": "find every caller of goal-selector"}]},
        _ctx(tmp_path, spawner, [rec]),
    )
    assert not result.is_error and len(spawner.calls) == 1


async def test_no_task_table_on_the_context_spawns_as_before(tmp_path: Path) -> None:
    spawner = _Spawner()
    result = await TaskTool().execute(
        {"tasks": [{"prompt": f"wait for {TASK_ID}"}]}, _ctx(tmp_path, spawner, None)
    )
    assert not result.is_error and len(spawner.calls) == 1


# --- ADR-0428: a prompt naming a FINISHED task of this session is sent with that task's facts ---

DONE_ID = "06efdd5f9"


def _finished(
    tmp_path: Path,
    task_id: str = DONE_ID,
    *,
    code: int | None = 0,
    command: str = "uv run pytest -q\necho suite-done",
    output_name: str | None = None,
) -> BackgroundTask:
    """A task of this session that has exited, its exit file holding ``code``. ``code=None`` is
    one gone without a recorded exit (``lost``): no exit file and no live process."""
    out = tmp_path / (output_name or f"{task_id}.out")
    out.write_text("12 passed\n", encoding="utf-8")
    exit_file = tmp_path / f"{task_id}.exit"
    if code is not None:
        exit_file.write_text(f"{code}\n", encoding="utf-8")
    return BackgroundTask(
        id=task_id,
        command=command,
        cwd=str(tmp_path),
        output_file=str(out),
        exit_file=str(exit_file),
        pid=os.getpid() if code is not None else 0,  # pid 0 names no live process
        started_at="2026-11-28T18:13:00Z",
    )


def _ctx_seen(tmp_path: Path, spawner: _Spawner, records: list[BackgroundTask]) -> ToolContext:
    """A turn whose conversation still holds every earlier result (ADR-0382's pointer applies)."""
    tasks = BackgroundTasks(SimpleNamespace(background_tasks=records), tasks_dir=tmp_path)
    return ToolContext(
        workspace_root=tmp_path, spawner=spawner, background_tasks=tasks, in_context=lambda _: True
    )


async def test_a_finished_task_named_by_id_sends_its_facts_to_that_child_only(
    tmp_path: Path,
) -> None:
    rec = _finished(tmp_path)
    spawner = _Spawner()
    prompt = f"Background task {DONE_ID} ran the suite. Say which tests failed."
    tasks = [{"prompt": "survey the tests"}, {"prompt": prompt}]
    result = await TaskTool().execute({"tasks": tasks}, _ctx(tmp_path, spawner, [rec]))
    assert not result.is_error
    facts = (
        f"\n\n[added by the task tool] Background task {DONE_ID} belongs to the session that "
        "delegated this work: status completed, exit code 0; command `uv run pytest -q`; output "
        f"file `{rec.output_file}`. A sub-agent has its own task table, so TaskOutput cannot read "
        "this task; read the output file instead."
    )
    assert spawner.calls == [
        ("general-purpose", "survey the tests"),
        ("general-purpose", prompt + facts),
    ]


async def test_a_finished_task_named_only_by_its_output_file_sends_its_facts(
    tmp_path: Path,
) -> None:
    rec = _finished(tmp_path, code=2, output_name="suite-log.txt")
    spawner = _Spawner()
    prompt = f"Read {rec.output_file} and list the failing tests."
    assert DONE_ID not in prompt  # control: only the path names the task
    result = await TaskTool().execute(
        {"tasks": [{"prompt": prompt}]}, _ctx(tmp_path, spawner, [rec])
    )
    assert not result.is_error
    ((_type, sent),) = spawner.calls
    assert sent.startswith(
        f"{prompt}\n\n[added by the task tool] Background task {DONE_ID} belongs to the session "
        "that delegated this work: status completed, exit code 2; command `uv run pytest -q`;"
    )


async def test_two_finished_tasks_in_one_prompt_ride_one_paragraph(tmp_path: Path) -> None:
    failed = _finished(tmp_path, "0a1b2c3d4", code=1, command="uv run mypy")
    lost = _finished(tmp_path, "5e6f7a8b9", code=None, command="uv run pytest -x")
    spawner = _Spawner()
    prompt = "Compare the runs 0a1b2c3d4 and 5e6f7a8b9."
    await TaskTool().execute(
        {"tasks": [{"prompt": prompt}]}, _ctx(tmp_path, spawner, [failed, lost])
    )
    ((_type, sent),) = spawner.calls
    facts = sent[len(prompt) :]
    assert facts.count("[added by the task tool]") == 1
    assert (
        "Background task 0a1b2c3d4 belongs to the session that delegated this work: status "
        "completed, exit code 1; command `uv run mypy`;"
    ) in facts
    assert (
        "Background task 5e6f7a8b9 belongs to the session that delegated this work: status "
        "lost, no exit code recorded; command `uv run pytest -x`;"
    ) in facts
    assert facts.endswith(
        "A sub-agent has its own task table, so TaskOutput cannot read these tasks; read their "
        "output files instead."
    )


async def test_a_running_task_is_still_refused_beside_a_finished_one(tmp_path: Path) -> None:
    done, live = _finished(tmp_path), _record(tmp_path)
    spawner = _Spawner()
    for tasks in (
        [{"prompt": f"summarise {DONE_ID}"}, {"prompt": f"then wait for {TASK_ID}"}],
        [{"prompt": f"summarise {DONE_ID}, then wait for {TASK_ID}"}],
    ):
        result = await TaskTool().execute({"tasks": tasks}, _ctx(tmp_path, spawner, [done, live]))
        assert result.is_error
        assert result.output.startswith(f"task[{len(tasks) - 1}] names background task {TASK_ID}")
        assert "[added by the task tool]" not in result.output
        assert result.data == {"refused": "names_own_running_background_task", "task_id": TASK_ID}
    assert spawner.calls == [], "no child starts on a refused delegation"


async def test_a_prompt_that_names_no_finished_task_is_sent_as_written(tmp_path: Path) -> None:
    rec = _finished(tmp_path)
    spawner = _Spawner()
    prompts = [
        "find every caller of the selector",
        f"commit {DONE_ID}1 broke it",
        f"see x{DONE_ID} in the log",
    ]
    for prompt in prompts:
        result = await TaskTool().execute(
            {"tasks": [{"prompt": prompt}]}, _ctx(tmp_path, spawner, [rec])
        )
        assert not result.is_error, prompt
    assert spawner.calls == [("general-purpose", p) for p in prompts]


async def test_an_identical_batch_over_a_finished_task_still_gets_the_pointer(
    tmp_path: Path,
) -> None:
    rec = _finished(tmp_path)
    spawner = _Spawner()
    ctx = _ctx_seen(tmp_path, spawner, [rec])
    batch = {"tasks": [{"prompt": f"Say which tests task {DONE_ID} failed."}]}
    first = await TaskTool().execute(batch, ctx)
    again = await TaskTool().execute(batch, ctx)
    assert len(spawner.calls) == 1, "the facts hold no time, so the repeat is the same batch"
    assert not first.is_error
    assert again.output.startswith("[already run this turn] ")


async def test_the_facts_are_inside_the_batch_key(tmp_path: Path) -> None:
    """The child is sent the facts, so the key holds them: a task that reads otherwise at the
    second ask (here an exit file that landed after its process was gone) runs the batch again,
    where a pointer would claim an unchanged result for a child that was told something else."""
    rec = _finished(tmp_path, code=None)
    spawner = _Spawner()
    ctx = _ctx_seen(tmp_path, spawner, [rec])
    assert ctx.background_tasks is not None
    assert ctx.background_tasks.status(rec) == ("lost", None)  # control: the first reading
    batch = {"tasks": [{"prompt": f"Say how task {DONE_ID} ended."}]}
    await TaskTool().execute(batch, ctx)
    Path(rec.exit_file).write_text("0\n", encoding="utf-8")
    assert ctx.background_tasks.status(rec) == ("completed", 0)
    again = await TaskTool().execute(batch, ctx)
    assert len(spawner.calls) == 2
    assert "status lost, no exit code recorded" in spawner.calls[0][1]
    assert "status completed, exit code 0" in spawner.calls[1][1]
    assert not again.output.startswith("[already run this turn]")
