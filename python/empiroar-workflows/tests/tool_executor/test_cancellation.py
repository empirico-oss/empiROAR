"""Interrupt, remote interrupt, abort, and force reap.

A first interrupt cancels queued work and gracefully cancels the active
handle. A second interrupt, a cancel fault, or a remote monitoring failure
escalates to a forced reap. Remote jobs keep their backend identity.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from google.cloud.batch_v1.types import JobStatus

import empiroar.workflows.context as workflows_context
import empiroar.workflows.executors as executors_module
from empiroar.workflows.invokers.gcp.constants import (
    GCP_BATCH_CANCELLATION_TIMEOUT_ERROR_TYPE,
)
from empiroar.workflows.invokers.interfaces import InvocationHandle
from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker
from empiroar.workflows.model import (
    TERMINAL_INVOCATION_STATUSES,
    TERMINAL_TOOL_RUN_STATUSES,
    InvocationContext,
    InvocationResult,
    InvocationStatus,
    StepTransition,
    ToolCommand,
    ToolRunStatus,
)
from .support import (
    SUCCEEDED,
    BackendProbe,
    FakeHandle,
    FakeInvoker,
    RemoteJob,
    ScriptedMonotonicClock,
    ScriptedRemoteClient,
    ScriptedStep,
    _CHROMOSOMES,
    convert_config,
    keyed_steps,
    make_remote_invoker,
    run_executor,
    session_for,
    step_scripts,
)

# ---------------------------------------------------------------------------
# interruption and cancellation
# ---------------------------------------------------------------------------


def test_first_interrupt_cancels_queued_and_gracefully_cancels_active(
    tmp_path: Path,
) -> None:
    keys = ["k0", "k1", "k2", "k3"]
    scripts = step_scripts(**{"k1": True, "k2": True, "k3": True})
    scripts["k0"] = ScriptedStep(
        poll_sequence=(InvocationStatus.RUNNING, KeyboardInterrupt()),
        result=InvocationResult(status=InvocationStatus.FAILED, termination_signal=15),
    )
    invoker = FakeInvoker(scripts)
    ctx = session_for(invoker, BackendProbe())
    run = ctx.tools.convert.run(
        keyed_steps(*keys),
        max_concurrency=1,
    )
    assert run.status is ToolRunStatus.CANCELLED
    # the active handle was gracefully cancelled (no escalation) ...
    assert invoker.cancel_calls.get("k0") == [False]
    # ... none of the queued work was ever submitted ...
    assert [command.step_key for command in invoker.submissions] == ["k0"]
    # ... and the unsubmitted steps are recorded cancelled while still queued
    for step in run.steps[1:]:
        assert step.status is InvocationStatus.CANCELLED
        assert step.submitted_at is None
        assert step.cancelled_at is not None


def test_real_single_step_interrupt_returns_a_cancelled_run(tmp_path: Path) -> None:
    """A real local child is gracefully cancelled on the first interrupt.

    The coordinator always renders the config's own generated CLI,
    which cannot be a long sleep, so this test's invoker substitutes one
    real long-running child at the ``submit`` seam: what is pinned here is
    the real first-interrupt path -- graceful SIGTERM, the bounded grace
    period, the reap, and the terminal signal evidence -- all of which are
    argv-agnostic.
    """

    class InterruptingSubprocessInvoker(SubprocessInvoker):
        handle: InvocationHandle | None = None

        def submit(self, command: ToolCommand, context: InvocationContext) -> Any:
            sleep_command = ToolCommand(
                step_key=command.step_key,
                argv=(sys.executable, "-c", "import time; time.sleep(120)"),
                env={},
            )
            # The base class's concrete handle type is the invoker's private
            # concern; the coordinator only ever sees the protocol surface.
            self.handle: Any = super().submit(sleep_command, context)
            return self.handle

        def poll(self, handle: InvocationHandle) -> InvocationStatus:
            self.handle = handle
            raise KeyboardInterrupt

    invoker = InterruptingSubprocessInvoker(
        empiroar_binary=sys.executable, grace_seconds=0.2, workspace_dir=tmp_path
    )
    ctx = session_for(invoker, BackendProbe())
    try:
        run = ctx.tools.convert.run(
            convert_config(),
        )
        assert run.status is ToolRunStatus.CANCELLED
        assert run.steps[0].status is InvocationStatus.CANCELLED
        assert run.steps[0].termination_signal is not None
    finally:
        if invoker.handle is not None:
            invoker.cancel(invoker.handle, force=True)


def test_second_interrupt_escalates_to_forced_cancellation(tmp_path: Path) -> None:
    keys = ["k0", "k1"]
    scripts: dict[str, ScriptedStep] = {}
    scripts["k0"] = ScriptedStep(
        poll_sequence=(InvocationStatus.RUNNING, KeyboardInterrupt()),
        result=InvocationResult(status=InvocationStatus.FAILED, termination_signal=9),
        cancel_errors=[KeyboardInterrupt()],
    )
    scripts["k1"] = ScriptedStep(
        poll_sequence=(InvocationStatus.RUNNING,),
        result=None,
    )
    invoker = FakeInvoker(scripts)
    ctx = session_for(invoker, BackendProbe())
    run = ctx.tools.convert.run(
        keyed_steps(*keys),
        max_concurrency=2,
    )
    # k0's graceful cancel was interrupted by the second KeyboardInterrupt,
    # then forced; every later cancellation inherits the escalation
    assert invoker.cancel_calls["k0"] == [False, True]
    assert invoker.cancel_calls["k1"] == [True]
    # k1's outcome could not be established: recorded unknown
    assert run.steps[1].status is InvocationStatus.UNKNOWN
    assert run.status is ToolRunStatus.UNKNOWN


def test_log_interrupt_after_terminal_persist_retry_replays_the_same_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A KeyboardInterrupt escaping the post-persistence INFO emission must not
    turn the shutdown retry into a changed repeat: the retry carries no explicit
    timestamp, so it must replay exactly.
    """
    keys = ["k0", "k1"]
    scripts = step_scripts(**{"k1": True})
    backend_finish = datetime(2026, 9, 16, 12, 0, 5, tzinfo=timezone.utc)
    scripts["k0"] = ScriptedStep(
        poll_sequence=(InvocationStatus.RUNNING, KeyboardInterrupt()),
        result=InvocationResult(
            status=InvocationStatus.SUCCEEDED,
            exit_code=0,
            finished_at=backend_finish,
        ),
    )
    invoker = FakeInvoker(scripts)
    original_info = workflows_context._logger.info
    interrupted = {"done": False}

    def interrupting_info(message: str, *args: Any, **kwargs: Any) -> None:
        if (
            not interrupted["done"]
            and str(message).startswith("step ")
            and args
            and args[0] == "k0"
            and args[1] == "succeeded"
        ):
            interrupted["done"] = True
            raise KeyboardInterrupt("log handler interrupted")
        original_info(message, *args, **kwargs)

    monkeypatch.setattr(workflows_context._logger, "info", interrupting_info)
    probe = BackendProbe()
    ctx = session_for(invoker, probe)
    run = ctx.tools.convert.run(keyed_steps(*keys), max_concurrency=1)

    assert run.status is ToolRunStatus.CANCELLED
    k0 = run.steps[0]
    assert k0.status is InvocationStatus.SUCCEEDED
    assert k0.exit_code == 0
    assert k0.backend_finished_at == backend_finish
    assert run.steps[1].status is InvocationStatus.CANCELLED
    assert invoker.cancel_calls["k0"] == [False, True]
    accepted = [
        transition
        for step_key, transition in probe.repositories[0].transitions
        if step_key == "k0"
    ]
    assert [transition.status for transition in accepted] == [
        InvocationStatus.SUBMITTED,
        InvocationStatus.RUNNING,
        InvocationStatus.SUCCEEDED,
        InvocationStatus.SUCCEEDED,
    ]
    # The replay re-passed the identical raw transition (same timestamp).
    assert accepted[2].timestamp == accepted[3].timestamp
    assert k0.succeeded_at == accepted[2].timestamp


def test_shutdown_force_reaps_current_and_later_handles_after_cancel_fault(
    tmp_path: Path,
) -> None:
    scripts = {
        "k0": ScriptedStep(
            poll_sequence=(KeyboardInterrupt(),),
            result=None,
            cancel_errors=[OSError("graceful cancel broken")],
        ),
        "k1": ScriptedStep(poll_sequence=(InvocationStatus.RUNNING,), result=None),
    }
    invoker = FakeInvoker(scripts)
    ctx = session_for(invoker, BackendProbe())

    with pytest.raises(RuntimeError, match="remaining owned processes"):
        ctx.tools.convert.run(
            keyed_steps("k0", "k1"),
            max_concurrency=2,
        )

    assert invoker.cancel_calls == {"k0": [False, True], "k1": [True]}


def test_interrupt_during_queued_cancellation_force_reaps_active_before_retry(
    tmp_path: Path,
) -> None:
    keys = ["k0", "k1", "k2", "k3"]
    scripts = step_scripts(**{"k1": True, "k2": True, "k3": True})
    scripts["k0"] = ScriptedStep(
        poll_sequence=(InvocationStatus.RUNNING, KeyboardInterrupt()),
        result=InvocationResult(status=InvocationStatus.FAILED, termination_signal=9),
    )
    events: list[str] = []
    cancelled_attempts: dict[str, int] = {}

    def interrupt_first_queued_cancellation(
        step_key: str, transition: StepTransition
    ) -> BaseException | None:
        if transition.status is not InvocationStatus.CANCELLED:
            return None
        events.append(f"queued:{step_key}")
        cancelled_attempts[step_key] = cancelled_attempts.get(step_key, 0) + 1
        if step_key == "k1" and cancelled_attempts[step_key] == 1:
            return KeyboardInterrupt()
        return None

    invoker = FakeInvoker(scripts)
    original_cancel = invoker.cancel

    def record_cancel(handle: InvocationHandle, *, force: bool = False) -> None:
        assert isinstance(handle, FakeHandle)
        events.append(f"active:{handle.key}:{force}")
        original_cancel(handle, force=force)

    invoker.cancel = record_cancel  # type: ignore[method-assign]
    ctx = session_for(
        invoker,
        BackendProbe(fail_on_transition=interrupt_first_queued_cancellation),
    )
    run = ctx.tools.convert.run(
        keyed_steps(*keys),
        max_concurrency=1,
    )

    assert events[:3] == ["queued:k1", "active:k0:True", "queued:k1"]
    assert invoker.cancel_calls["k0"] == [True]
    assert all(step.status in TERMINAL_INVOCATION_STATUSES for step in run.steps)
    assert run.status in TERMINAL_TOOL_RUN_STATUSES


def test_cancellation_race_to_success_keeps_actual_evidence(tmp_path: Path) -> None:
    keys = ["k0", "k1"]
    scripts = step_scripts(**{"k1": True})
    scripts["k0"] = ScriptedStep(
        poll_sequence=(InvocationStatus.RUNNING, KeyboardInterrupt()),
        result=SUCCEEDED,  # the child finished successfully before the signal
    )
    run, invoker = run_executor(
        tmp_path, keyed_steps(*keys), scripts, max_concurrency=1
    )
    assert run.steps[0].status is InvocationStatus.SUCCEEDED
    assert run.steps[0].exit_code == 0
    assert invoker.cancel_calls.get("k0") == [False]
    # queued work cancelled while the raced step succeeded: aggregate cancelled
    assert run.status is ToolRunStatus.CANCELLED


# ---------------------------------------------------------------------------
# GCP Batch backend: multiple active remote jobs through the real invoker
# ---------------------------------------------------------------------------


def test_remote_interrupt_cancels_every_handle_with_terminal_or_unknown_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First-interrupt shutdown drives the batch invoker for three remote jobs.

    Poll order and shutdown order are both deterministic (k0, k1, k2), so the
    scripted client sequence mirrors the exact coordinator traffic: k0 is
    observed running, k1 and k2 stay submitted, and the interrupt arrives from
    k0's second poll. The batch invoker's synchronous cancellation then waits
    each handle out: k0 reaches CANCELLED, k1 races to SUCCEEDED, and k2 never
    reaches terminal evidence, so its accepted cancellation times out into
    UNKNOWN -- never CANCELLED -- on the injected clock. Every accepted job
    retains its full backend identity alongside terminal or unknown evidence.
    """
    monkeypatch.setattr(executors_module, "_sleep", lambda seconds: None)
    # A complete, disjoint three-way partition of the requested chromosomes:
    # one per step, all sharing the run's one output root.
    steps = keyed_steps(
        "k0",
        "k1",
        "k2",
        patches={
            key: {"chromosomes": [chromosome]}
            for key, chromosome in zip(("k0", "k1", "k2"), _CHROMOSOMES, strict=True)
        },
    )
    client = ScriptedRemoteClient()
    client.job_sequence = [
        RemoteJob(state=JobStatus.State.RUNNING),  # k0 poll 1
        RemoteJob(state=JobStatus.State.QUEUED),  # k1 poll 1
        RemoteJob(state=JobStatus.State.SCHEDULED),  # k2 poll 1
        KeyboardInterrupt(),  # k0 poll 2: first interrupt
        RemoteJob(state=JobStatus.State.CANCELLED),  # k0 cancellation wait
        RemoteJob(state=JobStatus.State.SUCCEEDED),  # k1 cancellation wait race
        RemoteJob(state=JobStatus.State.CANCELLATION_IN_PROGRESS),  # k2 never terminal
    ]
    clock = ScriptedMonotonicClock([100.0] * 6 + [1000.0])
    invoker = make_remote_invoker(
        monkeypatch, client, clock=clock, sleeper=lambda _: None
    )
    probe = BackendProbe()
    ctx = session_for(invoker, probe)
    run = ctx.tools.convert.run(
        steps,
        max_concurrency=3,
    )

    # Submission (3 clocks) and the three cancellation deadlines (3 clocks)
    # plus one post-wait deadline check that crossed into the timeout.
    assert clock.calls == 7
    assert [step.status for step in run.steps] == [
        InvocationStatus.CANCELLED,
        InvocationStatus.SUCCEEDED,
        InvocationStatus.UNKNOWN,
    ]
    assert run.status is ToolRunStatus.UNKNOWN
    full_names = [client.full_name_for(index) for index in range(3)]
    assert client.cancel_calls == full_names
    assert client.get_job_calls == 7
    # Every accepted job retained its backend identity on the terminal or
    # unknown transition, and the timeout evidence is operator-actionable.
    transitions_by_key: dict[str, list[StepTransition]] = {}
    for key, transition in probe.repositories[0].transitions:
        transitions_by_key.setdefault(key, []).append(transition)
    assert [
        (key, transition.status)
        for key, transition in probe.repositories[0].transitions
    ] == [
        ("k0", InvocationStatus.SUBMITTED),
        ("k1", InvocationStatus.SUBMITTED),
        ("k2", InvocationStatus.SUBMITTED),
        ("k0", InvocationStatus.RUNNING),
        ("k0", InvocationStatus.CANCELLED),
        ("k1", InvocationStatus.SUCCEEDED),
        ("k2", InvocationStatus.UNKNOWN),
    ]
    assert transitions_by_key["k0"][0].backend_id == full_names[0]
    assert transitions_by_key["k0"][2].backend_id == full_names[0]
    assert transitions_by_key["k1"][0].backend_id == full_names[1]
    assert transitions_by_key["k1"][1].backend_id == full_names[1]
    assert transitions_by_key["k2"][0].backend_id == full_names[2]
    unknown = transitions_by_key["k2"][1]
    assert unknown.backend_id == full_names[2]
    assert unknown.error is not None
    assert unknown.error.type_name == GCP_BATCH_CANCELLATION_TIMEOUT_ERROR_TYPE
    assert full_names[2] in unknown.error.message
    for step, full_name in zip(run.steps, full_names, strict=True):
        assert step.backend_id == full_name


def test_remote_poll_infrastructure_failure_cancels_all_accepted_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A poll transport error aborts the whole active remote set.

    Both jobs were observed running; when k0's next get_job raises the
    transport error, ``_abort_active`` cancels every accepted handle through
    the batch invoker's synchronous cancellation, and both reach CANCELLED
    with their full backend identities retained before the infrastructure
    error is raised.
    """
    monkeypatch.setattr(executors_module, "_sleep", lambda seconds: None)
    keys = ["k0", "k1"]
    client = ScriptedRemoteClient()
    client.job_sequence = [
        RemoteJob(state=JobStatus.State.RUNNING),  # k0 poll 1
        RemoteJob(state=JobStatus.State.RUNNING),  # k1 poll 1
        RuntimeError("transport reset"),  # k0 poll 2: infrastructure failure
        RemoteJob(state=JobStatus.State.CANCELLED),  # k0 cancellation wait
        RemoteJob(state=JobStatus.State.CANCELLED),  # k1 cancellation wait
    ]
    clock = ScriptedMonotonicClock([100.0] * 4)
    invoker = make_remote_invoker(
        monkeypatch, client, clock=clock, sleeper=lambda _: None
    )
    probe = BackendProbe()
    ctx = session_for(invoker, probe)

    with pytest.raises(RuntimeError, match="polling infrastructure failed") as raised:
        ctx.tools.convert.run(
            keyed_steps(*keys),
            max_concurrency=2,
        )

    assert isinstance(raised.value.__cause__, RuntimeError)
    assert str(raised.value.__cause__) == "transport reset"
    full_names = [client.full_name_for(index) for index in range(2)]
    assert client.cancel_calls == full_names
    recorded: dict[str, list[StepTransition]] = {}
    for key, transition in probe.repositories[0].transitions:
        recorded.setdefault(key, []).append(transition)
    assert [
        (key, transition.status)
        for key, transition in probe.repositories[0].transitions
    ] == [
        ("k0", InvocationStatus.SUBMITTED),
        ("k1", InvocationStatus.SUBMITTED),
        ("k0", InvocationStatus.RUNNING),
        ("k1", InvocationStatus.RUNNING),
        ("k0", InvocationStatus.CANCELLED),
        ("k1", InvocationStatus.CANCELLED),
    ]
    # Both accepted jobs keep their backend identity on the terminal record.
    assert recorded["k0"][2].backend_id == full_names[0]
    assert recorded["k1"][2].backend_id == full_names[1]


def test_remote_submission_infrastructure_failure_reaps_accepted_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A create_job rejection aborts the one remote job already accepted.

    k0 is accepted and stays submitted without a poll observation before k1's
    create_job raises the quota error; the coordinator cancels and reaps k0
    through the batch invoker's synchronous cancellation, records its
    CANCELLED evidence with the backend identity, and raises the submission
    infrastructure error. k1 was never accepted, so nothing is reaped for it.
    """
    keys = ["k0", "k1"]
    client = ScriptedRemoteClient()
    client.job_sequence = [RemoteJob(state=JobStatus.State.CANCELLED)]
    client.fail_create_on_call = 2
    clock = ScriptedMonotonicClock([100.0, 100.0])
    invoker = make_remote_invoker(
        monkeypatch, client, clock=clock, sleeper=lambda _: None
    )
    probe = BackendProbe()
    ctx = session_for(invoker, probe)

    with pytest.raises(
        RuntimeError, match="submission infrastructure failed"
    ) as raised:
        ctx.tools.convert.run(
            keyed_steps(*keys),
            max_concurrency=2,
        )

    assert isinstance(raised.value.__cause__, RuntimeError)
    assert str(raised.value.__cause__) == "quota exhausted"
    # k0 submitted, then cancelled with its accepted full identity retained.
    assert [
        (key, transition.status)
        for key, transition in probe.repositories[0].transitions
    ] == [
        ("k0", InvocationStatus.SUBMITTED),
        ("k0", InvocationStatus.CANCELLED),
    ]
    full_k0 = client.full_name_for(0)
    assert client.cancel_calls == [full_k0]
    transitions = probe.repositories[0].transitions
    assert transitions[0][1].backend_id == full_k0
    assert transitions[1][1].backend_id == full_k0


def test_remote_cancellation_monitoring_failure_records_forced_retry_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forced retry evidence is persisted before the transport error propagates."""
    monkeypatch.setattr(executors_module, "_sleep", lambda seconds: None)
    client = ScriptedRemoteClient()
    client.job_sequence = [
        KeyboardInterrupt(),  # coordinator enters interrupt shutdown
        RuntimeError("cancellation transport reset"),  # graceful monitoring
        RemoteJob(state=JobStatus.State.CANCELLED),  # forced retry evidence
    ]
    clock = ScriptedMonotonicClock([100.0, 100.0, 100.0])
    invoker = make_remote_invoker(
        monkeypatch, client, clock=clock, sleeper=lambda _: None
    )
    probe = BackendProbe()
    ctx = session_for(invoker, probe)

    with pytest.raises(
        RuntimeError, match="owned processes were cancelled and reaped"
    ) as raised:
        ctx.tools.convert.run(
            convert_config(),
        )

    assert isinstance(raised.value.__cause__, RuntimeError)
    assert str(raised.value.__cause__) == "cancellation transport reset"
    full_name = client.full_name_for(0)
    assert client.cancel_calls == [full_name, full_name]
    assert [
        transition.status for _, transition in probe.repositories[0].transitions
    ] == [InvocationStatus.SUBMITTED, InvocationStatus.CANCELLED]
    assert probe.repositories[0].transitions[-1][1].backend_id == full_name
