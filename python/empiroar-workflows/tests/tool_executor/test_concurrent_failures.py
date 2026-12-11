"""One concurrent run's failure never settles the other.

A native failure, a backend cancellation, a name-selected start failure, a
waiter timeout, and a waiter interrupt each stay confined to their own run.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from empiroar.workflows.model import InvocationResult, InvocationStatus, ToolRunStatus
from empiroar.workflows.session import SessionContext
from empiroar.workflows.state import InMemoryRunStateBackend, JsonRunStateBackend
from .fakes import (
    ConcurrentGatedInvoker,
    FailureGatedInvoker,
    _NameSelectedStartFailure,
    _start_in_thread,
)
from .support import (
    SINGLE_STEP_KEY,
    FAILED_EXIT_7,
    ScriptedStep,
    convert_config,
    session_for,
    step_scripts,
)


def test_failing_invocation_reaches_failed_without_touching_the_other_run(
    tmp_path: Path,
) -> None:
    """One run's native invocation failure never reaches the other's success.

    Two concurrent ``submit`` runs share one session handle and one
    invoker with the identical single-step plan. Alpha's step is scripted
    to fail natively (exit code 7, stderr evidence) while beta's
    identical step succeeds. Alpha's coordinator is parked at its first
    poll while beta's whole successful trajectory -- submission, poll,
    terminal result collection, persistence -- plays out, and alpha's
    failure then settles in private: beta's steps, handle ownership, and
    durable state are never mutated and nothing anywhere is cancelled.
    """
    invoker = FailureGatedInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    invoker.hold_submits = True
    ctx = session_for(invoker, JsonRunStateBackend(str(tmp_path)))
    runs: dict[str, Any] = {}
    errors: list[BaseException] = []
    thread_alpha = _start_in_thread(
        ctx.tools.convert,
        convert_config(output="/data/out/fail-alpha"),
        "alpha",
        runs,
        errors,
    )
    thread_beta = _start_in_thread(
        ctx.tools.convert,
        convert_config(output="/data/out/fail-beta"),
        "beta",
        runs,
        errors,
    )
    thread_alpha.join(timeout=15)
    thread_beta.join(timeout=15)
    assert errors == []
    assert not thread_alpha.is_alive()
    assert not thread_beta.is_alive()
    alpha = runs["alpha"]
    beta = runs["beta"]
    assert alpha.run_id != beta.run_id
    alpha_state = tmp_path / alpha.run_id
    beta_state = tmp_path / beta.run_id
    invoker.set_run_script(
        alpha.run_id,
        ScriptedStep(
            poll_sequence=(InvocationStatus.RUNNING, InvocationStatus.FAILED),
            result=FAILED_EXIT_7,
        ),
    )

    invoker.await_submit_entered(alpha.run_id)
    invoker.await_submit_entered(beta.run_id)
    invoker.hold_polls_for(alpha.run_id)
    invoker.allow_submit(alpha.run_id)
    invoker.await_poll_entered(alpha.run_id)

    mid_alpha = alpha.get_status()
    assert mid_alpha["status"] == "running"
    assert mid_alpha["step_counts"]["submitted"] == 1
    assert mid_alpha["step_counts"]["failed"] == 0

    # alpha is parked with its failure still in flight; beta completes its
    # whole successful trajectory untouched and uncancelled.
    invoker.allow_submit(beta.run_id)
    returned_beta = beta.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned_beta is beta
    assert beta.status is ToolRunStatus.SUCCEEDED
    assert invoker.cancel_calls == {}
    assert alpha.get_status()["status"] == "running"

    invoker.release_polls_for(alpha.run_id)
    returned_alpha = alpha.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned_alpha is alpha
    assert alpha.status is ToolRunStatus.FAILED
    assert alpha.steps[0].status is InvocationStatus.FAILED
    assert alpha.steps[0].exit_code == 7

    alpha_handle = invoker.handle_for(alpha.run_id, SINGLE_STEP_KEY)
    beta_handle = invoker.handle_for(beta.run_id, SINGLE_STEP_KEY)
    assert [op for op, _, _ in alpha_handle.touches] == [
        "submit",
        "poll",
        "poll",
        "result",
    ]
    assert [op for op, _, _ in beta_handle.touches] == ["submit", "poll", "result"]
    # the successful handle was never cancelled, and each handle was touched
    # by exactly one owning coordinator, never shared across the two runs
    alpha_idents = {ident for _, ident, _ in alpha_handle.touches}
    beta_idents = {ident for _, ident, _ in beta_handle.touches}
    assert len(alpha_idents) == 1 and len(beta_idents) == 1
    assert not (alpha_idents & beta_idents)
    for handle, run_id in ((alpha_handle, alpha.run_id), (beta_handle, beta.run_id)):
        for _op, _ident, name in handle.touches:
            assert name.startswith("empiroar-convert-")
            assert run_id in name
    assert invoker.cancel_calls == {}

    # the failed run's evidence ended only in its own state directory; the
    # successful run's step evidence carries none of the failure's.
    alpha_record = json.loads(
        (alpha_state / "steps" / f"{SINGLE_STEP_KEY}.json").read_text(encoding="utf-8")
    )
    beta_record = json.loads(
        (beta_state / "steps" / f"{SINGLE_STEP_KEY}.json").read_text(encoding="utf-8")
    )
    assert alpha_record["run_id"] == alpha.run_id
    assert beta_record["run_id"] == beta.run_id
    assert alpha_record["run_id"] != beta_record["run_id"]
    assert alpha_record["status"] == "failed"
    assert alpha_record["exit_code"] == 7
    assert beta_record["status"] == "succeeded"
    assert beta_record["exit_code"] == 0
    assert beta_record["stderr_location"] is None
    assert beta.steps[0].status is InvocationStatus.SUCCEEDED
    assert beta.steps[0].process_id == beta_handle.process_id
    assert alpha.steps[0].process_id != beta.steps[0].process_id


def test_cancelled_invocation_settles_cancelled_without_cancelling_the_other(
    tmp_path: Path,
) -> None:
    """A backend-cancelled invocation settles its own run, mutating nothing.

    Alpha's step is cancelled by the backend (a terminal ``CANCELLED`` poll
    with signal evidence for the result) while beta's identical step
    succeeds concurrently. The coordinator must record alpha's cancellation
    as alpha's own terminal state -- and must NOT react by cancelling
    beta's handle or rewriting beta's durable evidence.
    """
    invoker = FailureGatedInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    invoker.hold_submits = True
    ctx = session_for(invoker, JsonRunStateBackend(str(tmp_path)))
    runs: dict[str, Any] = {}
    errors: list[BaseException] = []
    thread_alpha = _start_in_thread(
        ctx.tools.convert,
        convert_config(output="/data/out/cancel-alpha"),
        "alpha",
        runs,
        errors,
    )
    thread_beta = _start_in_thread(
        ctx.tools.convert,
        convert_config(output="/data/out/cancel-beta"),
        "beta",
        runs,
        errors,
    )
    thread_alpha.join(timeout=15)
    thread_beta.join(timeout=15)
    assert errors == []
    alpha = runs["alpha"]
    beta = runs["beta"]
    assert alpha.run_id != beta.run_id
    alpha_state = tmp_path / alpha.run_id
    beta_state = tmp_path / beta.run_id
    invoker.set_run_script(
        alpha.run_id,
        ScriptedStep(
            poll_sequence=(InvocationStatus.RUNNING, InvocationStatus.CANCELLED),
            result=InvocationResult(
                status=InvocationStatus.CANCELLED, termination_signal=9
            ),
        ),
    )

    invoker.await_submit_entered(alpha.run_id)
    invoker.await_submit_entered(beta.run_id)
    invoker.hold_polls_for(alpha.run_id)
    invoker.allow_submit(alpha.run_id)
    invoker.await_poll_entered(alpha.run_id)

    invoker.allow_submit(beta.run_id)
    returned_beta = beta.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned_beta is beta
    assert beta.status is ToolRunStatus.SUCCEEDED
    assert invoker.cancel_calls == {}
    assert alpha.get_status()["status"] == "running"
    assert alpha.get_status()["step_counts"]["cancelled"] == 0

    invoker.release_polls_for(alpha.run_id)
    returned_alpha = alpha.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned_alpha is alpha
    assert alpha.status is ToolRunStatus.CANCELLED
    assert alpha.steps[0].status is InvocationStatus.CANCELLED
    assert alpha.steps[0].termination_signal == 9

    # beta's successful trajectory carries no cancel anywhere; its handle
    # and durable evidence never noticed alpha's cancellation.
    beta_handle = invoker.handle_for(beta.run_id, SINGLE_STEP_KEY)
    assert [op for op, _, _ in beta_handle.touches] == ["submit", "poll", "result"]
    assert invoker.cancel_calls == {}
    assert beta.steps[0].status is InvocationStatus.SUCCEEDED
    beta_record = json.loads(
        (beta_state / "steps" / f"{SINGLE_STEP_KEY}.json").read_text(encoding="utf-8")
    )
    alpha_record = json.loads(
        (alpha_state / "steps" / f"{SINGLE_STEP_KEY}.json").read_text(encoding="utf-8")
    )
    assert alpha_record["status"] == "cancelled"
    assert alpha_record["termination_signal"] == 9
    assert beta_record["status"] == "succeeded"
    assert beta_record["termination_signal"] is None
    assert beta_record["run_id"] == beta.run_id
    assert alpha_record["run_id"] == alpha.run_id


def test_name_selected_start_failure_leaves_only_that_run_queued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A selected coordinator start failure stays confined to its own run.

    Two concurrent ``start()`` calls construct two coordinator threads with
    run-scoped names (``empiroar-convert-<run_id>-coordinator``). The thread
    stand-in fails at ``start()`` for exactly the construction whose
    prepared plan targets the doomed run's output root -- selected through
    the generated name/run identity, never by disabling both concurrent
    starts -- while every other construction (including the survivor's
    coordinator and the caller threads) remains a real thread. Only the
    doomed run is left queued: the survivor proceeds to a full success, the
    doomed run's durable steps stay queued with nothing ever submitted on
    its behalf, and nothing anywhere is cancelled.
    """
    doomed_output = "/data/out/thread-doomed"
    constructions: list[tuple[str, str]] = []
    failed_starts: list[_NameSelectedStartFailure] = []
    original_thread = threading.Thread

    def thread_factory(*args: Any, **kwargs: Any) -> Any:
        name = kwargs.get("name") or ""
        prepared_args = kwargs.get("args") or ()
        prepared = prepared_args[0] if prepared_args else None
        if (
            isinstance(name, str)
            and name.startswith("empiroar-")
            and prepared is not None
        ):
            output = prepared.context.plan.output_path
            constructions.append((name, output))
            if output == doomed_output:
                stand_in = _NameSelectedStartFailure(name)
                failed_starts.append(stand_in)
                return stand_in
        return original_thread(*args, **kwargs)

    monkeypatch.setattr(threading, "Thread", thread_factory)
    invoker = ConcurrentGatedInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    ctx = session_for(invoker, JsonRunStateBackend(str(tmp_path)))
    runs: dict[str, Any] = {}
    errors: list[BaseException] = []
    thread_doomed = _start_in_thread(
        ctx.tools.convert,
        convert_config(output=doomed_output),
        "doomed",
        runs,
        errors,
    )
    thread_survivor = _start_in_thread(
        ctx.tools.convert,
        convert_config(output="/data/out/thread-survivor"),
        "survivor",
        runs,
        errors,
    )
    thread_doomed.join(timeout=15)
    thread_survivor.join(timeout=15)
    assert not thread_doomed.is_alive()
    assert not thread_survivor.is_alive()

    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert str(errors[0]) == "thread start failed"
    assert "doomed" not in runs
    assert len(failed_starts) == 1
    assert failed_starts[0].start_calls == 1

    survivor = runs["survivor"]
    returned = survivor.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned is survivor
    assert survivor.status is ToolRunStatus.SUCCEEDED
    assert survivor.steps[0].status is InvocationStatus.SUCCEEDED
    assert invoker.cancel_calls == {}

    doomed_run_id = failed_starts[0].name.removeprefix("empiroar-convert-")
    doomed_run_id = doomed_run_id.removesuffix("-coordinator")
    doomed_state = tmp_path / doomed_run_id
    surviving_state = tmp_path / survivor.run_id
    doomed_record = json.loads((doomed_state / "run.json").read_text(encoding="utf-8"))
    survivor_record = json.loads(
        (surviving_state / "run.json").read_text(encoding="utf-8")
    )
    assert doomed_record["steps"][0]["step_key"] == SINGLE_STEP_KEY
    assert doomed_record["run_id"] != survivor_record["run_id"]

    # the doomed run's initialized durable state is untouched: every step
    # still queued, and no submission ever happened on its behalf
    doomed_opened = SessionContext(
        state_backend=JsonRunStateBackend(str(tmp_path))
    ).get_run(doomed_run_id)
    assert doomed_opened.run_id == doomed_record["run_id"]
    assert doomed_opened.get_status()["status"] == "queued"
    assert doomed_opened.steps[0].status is InvocationStatus.QUEUED
    assert doomed_opened.steps[0].step_key == SINGLE_STEP_KEY

    # exactly one coordinator construction per start call, each named after
    # its own run id; the failed construction is the doomed run's alone
    assert len(constructions) == 2
    assert len({name for name, _output in constructions}) == 2
    doomed_constructions = [
        name for name, output in constructions if output == doomed_output
    ]
    assert len(doomed_constructions) == 1
    assert doomed_constructions[0] == (
        f"empiroar-convert-{doomed_record['run_id']}-coordinator"
    )
    assert any(
        name == f"empiroar-convert-{survivor.run_id}-coordinator"
        for name, output in constructions
        if output != doomed_output
    )

    # only the surviving run ever reached the backend
    assert [command.step_key for command in invoker.submissions] == [SINGLE_STEP_KEY]
    assert len(invoker.invocation_contexts) == 1
    assert invoker.invocation_contexts[0].run_id == survivor.run_id
    assert invoker.cancel_calls == {}


def test_waiter_timeout_settles_nothing_and_cancels_neither_coordinator(
    tmp_path: Path,
) -> None:
    """A timing-out waiter settles nothing and cancels neither coordinator.

    Both concurrent runs park at the shared invoker's submit gate. Alpha's
    waiter times out and raises; the timeout settles nothing: alpha stays
    queued with no submission and no cancellation while beta then completes
    its whole successful trajectory. Releasing alpha afterwards lets it
    finish successfully too, and the invoker's cancel history stays empty
    throughout.
    """
    invoker = ConcurrentGatedInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    invoker.hold_submits = True
    ctx = session_for(invoker, InMemoryRunStateBackend())
    alpha = ctx.tools.convert.submit(
        convert_config(output="/data/out/wait-alpha"),
        max_concurrency=1,
    )
    beta = ctx.tools.convert.submit(
        convert_config(output="/data/out/wait-beta"),
        max_concurrency=1,
    )
    invoker.await_submit_entered(alpha.run_id)
    invoker.await_submit_entered(beta.run_id)

    with pytest.raises(TimeoutError):
        alpha.poll_for_completion(timeout=0.2, poll_interval=0.02)
    assert invoker.cancel_calls == {}
    assert alpha.get_status()["status"] == "queued"

    invoker.allow_submit(beta.run_id)
    returned_beta = beta.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned_beta is beta
    assert beta.status is ToolRunStatus.SUCCEEDED
    assert [command.step_key for command in invoker.submissions] == [SINGLE_STEP_KEY]
    assert invoker.invocation_contexts[0].run_id == beta.run_id
    beta_handle = invoker.handle_for(beta.run_id, SINGLE_STEP_KEY)
    assert "cancel" not in [op for op, _, _ in beta_handle.touches]

    # the timed-out waiter never settled alpha: it is still parked at the
    # submit gate with nothing accepted and nothing submitted
    mid_alpha = alpha.get_status()
    assert mid_alpha["status"] == "queued"
    assert mid_alpha["step_counts"]["queued"] == 1
    assert invoker.cancel_calls == {}

    invoker.allow_submit(alpha.run_id)
    returned_alpha = alpha.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned_alpha is alpha
    assert alpha.status is ToolRunStatus.SUCCEEDED
    # beta's success is untouched by alpha's waiter from start to finish
    assert beta.status is ToolRunStatus.SUCCEEDED
    assert invoker.cancel_calls == {}
    assert [command.step_key for command in invoker.submissions] == [
        SINGLE_STEP_KEY,
        SINGLE_STEP_KEY,
    ]


def test_waiter_keyboard_interrupt_settles_nothing_and_cancels_neither(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interrupting one run's waiter leaves both coordinators fully alive.

    The main-thread waiter for alpha is interrupted while alpha sits parked
    at the submit gate. The interrupt settles nothing: alpha stays queued
    with nothing submitted and no cancellation recorded, and beta -- the
    other concurrent run -- completes its whole successful trajectory while
    alpha remains parked. Once released, alpha finishes successfully too,
    and the invoker's cancel history stays empty throughout.
    """
    invoker = ConcurrentGatedInvoker(step_scripts(**{SINGLE_STEP_KEY: True}))
    invoker.hold_submits = True
    ctx = session_for(invoker, InMemoryRunStateBackend())
    alpha = ctx.tools.convert.submit(
        convert_config(output="/data/out/interrupt-alpha"),
        max_concurrency=1,
    )
    beta = ctx.tools.convert.submit(
        convert_config(output="/data/out/interrupt-beta"),
        max_concurrency=1,
    )
    invoker.await_submit_entered(alpha.run_id)
    invoker.await_submit_entered(beta.run_id)

    wait_entered = threading.Event()
    completion = alpha._completion
    assert completion is not None
    original_result = completion.result
    interrupt_once = True

    def interrupting_result(timeout: float | None = None) -> Any:
        nonlocal interrupt_once
        wait_entered.set()
        if interrupt_once:
            interrupt_once = False
            raise KeyboardInterrupt
        return original_result(timeout=timeout)

    monkeypatch.setattr(completion, "result", interrupting_result)
    with pytest.raises(KeyboardInterrupt):
        alpha.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert wait_entered.is_set()
    assert invoker.cancel_calls == {}
    assert alpha.get_status()["status"] == "queued"

    invoker.allow_submit(beta.run_id)
    returned_beta = beta.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned_beta is beta
    assert beta.status is ToolRunStatus.SUCCEEDED
    assert invoker.invocation_contexts[0].run_id == beta.run_id
    assert invoker.cancel_calls == {}

    invoker.allow_submit(alpha.run_id)
    returned_alpha = alpha.poll_for_completion(timeout=10.0, poll_interval=0.02)
    assert returned_alpha is alpha
    assert alpha.status is ToolRunStatus.SUCCEEDED
    assert beta.status is ToolRunStatus.SUCCEEDED
    assert invoker.cancel_calls == {}
    assert [command.step_key for command in invoker.submissions] == [
        SINGLE_STEP_KEY,
        SINGLE_STEP_KEY,
    ]
