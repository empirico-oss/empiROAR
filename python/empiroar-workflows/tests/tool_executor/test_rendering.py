"""Progress prints and failed-step lines.

Progress is silent unless requested. A print failure while reporting a
failed step cancels and reaps the other active handles.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import pytest

import empiroar.workflows.executors as executors_module
from empiroar.workflows.model import (
    InvocationResult,
    InvocationStatus,
    ToolRunStatus,
)
from .support import (
    SINGLE_STEP_KEY,
    BackendProbe,
    FAILED_EXIT_7,
    FakeInvoker,
    ScriptedStep,
    convert_config,
    keyed_steps,
    run_executor,
    session_for,
    step_scripts,
)

# ---------------------------------------------------------------------------
# progress reporting
# ---------------------------------------------------------------------------


def test_progress_prints_immediate_interval_and_final_summaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sleeps: list[float] = []
    clock = itertools.count(0)
    monkeypatch.setattr(
        executors_module, "_sleep", lambda seconds: sleeps.append(seconds)
    )
    monkeypatch.setattr(
        executors_module, "_monotonic", lambda: 61.0 if next(clock) > 0 else 0.0
    )
    keys = ["k0", "k1"]
    run, _ = run_executor(
        tmp_path,
        keyed_steps(*keys),
        step_scripts(**{key: True for key in keys}),
        max_concurrency=1,
        print_progress=True,
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    captured = capsys.readouterr().out
    summaries = [
        line
        for line in captured.splitlines()
        if "complete |" in line and " queued" in line
    ]
    assert len(summaries) == 3  # immediate, one interval tick, final
    assert (
        summaries[0]
        == f"[{run.run_id}] CONVERT: 0/2 complete | 0 succeeded | 0 running | "
        "0 failed | 2 queued"
    )
    assert (
        summaries[1]
        == f"[{run.run_id}] CONVERT: 1/2 complete | 1 succeeded | 0 running | "
        "0 failed | 1 queued"
    )
    assert (
        summaries[2]
        == f"[{run.run_id}] CONVERT: 2/2 complete | 2 succeeded | 0 running | "
        "0 failed | 0 queued"
    )
    assert sleeps  # the poll cadence slept between observations


def test_progress_is_silent_unless_requested(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys = ["k0", "k1"]
    run, _ = run_executor(
        tmp_path,
        keyed_steps(*keys),
        step_scripts(**{key: True for key in keys}),
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    assert capsys.readouterr().out == ""


def test_failed_step_print_failure_cancels_and_reaps_other_active_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    keys = ["k0", "k1"]
    scripts = {
        "k0": ScriptedStep(
            poll_sequence=(InvocationStatus.FAILED,), result=FAILED_EXIT_7
        ),
        "k1": ScriptedStep(poll_sequence=(InvocationStatus.RUNNING,), result=None),
    }
    invoker = FakeInvoker(scripts)
    ctx = session_for(invoker, BackendProbe())
    printed = 0
    original_print = builtins.print

    def fail_second_print(*args: Any, **kwargs: Any) -> None:
        nonlocal printed
        printed += 1
        if printed == 2:
            raise BrokenPipeError("progress consumer closed")
        original_print(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", fail_second_print)
    with pytest.raises(RuntimeError, match="progress reporting") as raised:
        ctx.tools.convert.run(
            keyed_steps(*keys),
            max_concurrency=2,
            print_progress=True,
        )

    assert isinstance(raised.value.__cause__, BrokenPipeError)
    assert invoker.cancel_calls == {"k1": [False]}


def test_failed_step_prints_one_concise_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run, _ = run_executor(
        tmp_path,
        keyed_steps("k0"),
        step_scripts(**{"k0": FAILED_EXIT_7}),
        print_progress=True,
    )
    assert run.status is ToolRunStatus.FAILED
    captured = capsys.readouterr().out
    failure_lines = [line for line in captured.splitlines() if "step k0 failed" in line]
    assert len(failure_lines) == 1
    line = failure_lines[0]
    assert "exit code 7" in line
    assert "/data/logs/err.log" in line


def test_failed_step_line_covers_signal_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    signal_result = InvocationResult(
        status=InvocationStatus.FAILED,
        exit_code=None,
        termination_signal=15,
        stdout_location=None,
        stderr_location=None,
    )
    run, _ = run_executor(
        tmp_path,
        convert_config(),
        step_scripts(**{SINGLE_STEP_KEY: signal_result}),
        print_progress=True,
    )
    assert run.status is ToolRunStatus.FAILED
    captured = capsys.readouterr().out
    line = [
        entry
        for entry in captured.splitlines()
        if f"step {SINGLE_STEP_KEY} failed" in entry
    ][0]
    assert "signal 15" in line
