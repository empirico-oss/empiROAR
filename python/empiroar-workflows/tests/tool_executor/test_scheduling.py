"""Repository routing and ordinary scheduling.

The recorder sees one initialization and every transition. Submitted work
holds a concurrency slot, ordinary failures refill in plan order, and a
poll or persistence fault aborts owned handles through the shared boundary.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

import empiroar.workflows.executors as executors_module
from empiroar.workflows.context import ToolRunContext
from empiroar.workflows.model import (
    InvocationStatus,
    RunSnapshot,
    StepTransition,
    ToolRunStatus,
)
from .support import (
    SINGLE_STEP_KEY,
    BackendProbe,
    FAILED_EXIT_7,
    FakeInvoker,
    ScriptedStep,
    SUCCEEDED,
    convert_config,
    keyed_steps,
    patch_convert_reader,
    run_executor,
    session_for,
    step_scripts,
)

# ---------------------------------------------------------------------------
# repository/context seam and scheduling behavior
# ---------------------------------------------------------------------------


def test_repository_initialized_once_and_mutations_route_through_the_recorder(
    tmp_path: Path,
) -> None:
    probe = BackendProbe()
    run, _ = run_executor(
        tmp_path,
        convert_config(),
        step_scripts(**{SINGLE_STEP_KEY: True}),
        backend=probe,
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    assert probe.calls == 1
    repository = probe.repositories[0]
    assert repository.initialize_calls == 1
    assert [(key, transition.status) for key, transition in repository.transitions] == [
        (SINGLE_STEP_KEY, InvocationStatus.SUBMITTED),
        (SINGLE_STEP_KEY, InvocationStatus.SUCCEEDED),
    ]
    # the step never acquired a synthetic running transition: it succeeded
    # straight from its first poll observation while still submitted
    assert run.steps[0].running_at is None
    # the submitted transition carries the backend-provided process identity
    submitted = repository.transitions[0][1]
    assert submitted.process_id is not None
    # the read model obtained exactly one reader facade from the recorder's
    # read-only context
    assert repository.reader_calls == 1


def test_submitted_remains_submitted_across_polls_then_running_then_terminal(
    tmp_path: Path,
) -> None:
    """Each persisted timestamp is recorded exactly once, in observed order.

    A queued remote job stays ``submitted`` across any number of polls; the
    running transition arrives only with backend running evidence and never
    repeats for later running answers.
    """
    scripts = {
        SINGLE_STEP_KEY: ScriptedStep(
            poll_sequence=(
                InvocationStatus.SUBMITTED,
                InvocationStatus.SUBMITTED,
                InvocationStatus.RUNNING,
                InvocationStatus.RUNNING,
                InvocationStatus.SUCCEEDED,
            ),
            result=SUCCEEDED,
        )
    }
    probe = BackendProbe()
    run, _ = run_executor(tmp_path, convert_config(), scripts, backend=probe)
    assert run.status is ToolRunStatus.SUCCEEDED
    step = run.steps[0]
    assert step.submitted_at is not None
    assert step.running_at is not None
    assert step.succeeded_at is not None
    assert step.submitted_at < step.running_at < step.succeeded_at
    assert [
        (key, transition.status)
        for key, transition in probe.repositories[0].transitions
    ] == [
        (SINGLE_STEP_KEY, InvocationStatus.SUBMITTED),
        (SINGLE_STEP_KEY, InvocationStatus.RUNNING),
        (SINGLE_STEP_KEY, InvocationStatus.SUCCEEDED),
    ]


def test_submitted_may_complete_without_a_running_transition(
    tmp_path: Path,
) -> None:
    """A step observed terminal while still submitted skips running entirely."""
    probe = BackendProbe()
    run, _ = run_executor(
        tmp_path,
        convert_config(),
        step_scripts(**{SINGLE_STEP_KEY: True}),
        backend=probe,
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    step = run.steps[0]
    assert step.submitted_at is not None
    assert step.running_at is None
    assert step.succeeded_at is not None
    assert [
        (key, transition.status)
        for key, transition in probe.repositories[0].transitions
    ] == [
        (SINGLE_STEP_KEY, InvocationStatus.SUBMITTED),
        (SINGLE_STEP_KEY, InvocationStatus.SUCCEEDED),
    ]


def test_a_submitted_job_occupies_a_concurrency_slot(tmp_path: Path) -> None:
    """Queued remote work consumes the active budget while still submitted."""
    keys = ["k0", "k1"]
    scripts = {
        "k0": ScriptedStep(
            poll_sequence=(
                InvocationStatus.SUBMITTED,
                InvocationStatus.SUBMITTED,
                InvocationStatus.SUCCEEDED,
            ),
            result=SUCCEEDED,
        ),
        "k1": ScriptedStep(
            poll_sequence=(InvocationStatus.SUCCEEDED,), result=SUCCEEDED
        ),
    }
    run, invoker = run_executor(
        tmp_path,
        keyed_steps(*keys),
        scripts,
        max_concurrency=1,
    )
    assert run.status is ToolRunStatus.SUCCEEDED
    # k0 stayed submitted through two poll observations, holding the only
    # slot, so k1 could not be accepted until k0 reached terminal evidence
    assert [command.step_key for command in invoker.submissions] == keys
    assert invoker.max_active == 1
    k0 = run.steps[0]
    assert k0.submitted_at is not None
    assert k0.running_at is None
    assert k0.succeeded_at is not None


def test_refill_is_deterministic_and_continues_after_an_ordinary_failure(
    tmp_path: Path,
) -> None:
    keys = [f"k{i}" for i in range(4)]
    scripts = step_scripts(
        **{
            "k0": FAILED_EXIT_7,
            "k1": True,
            "k2": True,
            "k3": True,
        }
    )
    run, invoker = run_executor(
        tmp_path, keyed_steps(*keys), scripts, max_concurrency=1
    )
    assert run.status is ToolRunStatus.FAILED
    # every step submitted exactly once, in plan order, despite the failure
    assert [command.step_key for command in invoker.submissions] == keys
    assert [step.status for step in run.steps] == [
        InvocationStatus.FAILED,
        InvocationStatus.SUCCEEDED,
        InvocationStatus.SUCCEEDED,
        InvocationStatus.SUCCEEDED,
    ]
    assert invoker.max_active == 1


def test_ordinary_native_failure_returns_a_failed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recording = patch_convert_reader(monkeypatch, "failed-but-readable")
    config = convert_config()
    run, _ = run_executor(
        tmp_path,
        config,
        step_scripts(**{SINGLE_STEP_KEY: FAILED_EXIT_7}),
    )
    assert run.status is ToolRunStatus.FAILED
    step = run.steps[0]
    assert step.status is InvocationStatus.FAILED
    assert step.exit_code == 7
    assert step.stderr_location == "/data/logs/err.log"
    # results open regardless of the failed completion status, through the
    # tool-bound reader, with the plan's output path
    assert run.get_results() == "failed-but-readable"
    assert recording.calls == [config.output]


def test_spawn_failure_becomes_a_failed_step_without_blocking_later_steps(
    tmp_path: Path,
) -> None:
    keys = ["k0", "k1", "k2", "k3"]
    scripts = step_scripts(**{"k0": True, "k2": True, "k3": True})
    scripts["k1"] = ScriptedStep(submit_error=OSError("no such executable"))
    run, invoker = run_executor(
        tmp_path, keyed_steps(*keys), scripts, max_concurrency=1
    )
    assert run.status is ToolRunStatus.FAILED
    # every step was visited exactly once in plan order: k1's submission was
    # attempted (and failed to spawn), and the later steps still ran
    assert [command.step_key for command in invoker.submissions] == keys
    failed = run.steps[1]
    assert failed.status is InvocationStatus.FAILED
    assert failed.submitted_at is None  # queued -> failed, never submitted
    assert failed.exit_code is None
    assert failed.error is not None
    assert failed.error.type_name == "OSError"
    assert run.steps[0].status is InvocationStatus.SUCCEEDED
    assert run.steps[2].status is InvocationStatus.SUCCEEDED
    assert run.steps[3].status is InvocationStatus.SUCCEEDED


def test_failure_persisting_a_spawn_error_aborts_owned_work() -> None:
    state_error = OSError("could not write state")

    def fail_spawn_transition(
        step_key: str, transition: StepTransition
    ) -> BaseException | None:
        if step_key == "k1" and transition.status is InvocationStatus.FAILED:
            return state_error
        return None

    invoker = FakeInvoker(
        {
            "k0": ScriptedStep(poll_sequence=(InvocationStatus.RUNNING,), result=None),
            "k1": ScriptedStep(submit_error=OSError("could not spawn")),
        }
    )
    probe = BackendProbe(fail_on_transition=fail_spawn_transition)
    ctx = session_for(invoker, probe)

    with pytest.raises(
        RuntimeError, match="while submitting or recording the spawn outcome"
    ) as raised:
        ctx.tools.convert.run(keyed_steps("k0", "k1"), max_concurrency=2)

    assert raised.value.__cause__ is state_error
    assert invoker.cancel_calls == {"k0": [False]}
    assert probe.repositories[0].get_step("k0").status is InvocationStatus.UNKNOWN


def test_poll_failure_cancels_submitted_and_running_handles() -> None:
    """Infrastructure cleanup covers every accepted handle, running or not.

    k1 is still persisted as submitted (its backend never reported running)
    when k0's poll breaks; both handles must be cancelled and reaped before
    the infrastructure error raises.
    """
    scripts = {
        "k0": ScriptedStep(
            poll_sequence=(InvocationStatus.RUNNING, OSError("poll broken")),
            result=SUCCEEDED,
        ),
        "k1": ScriptedStep(
            poll_sequence=(InvocationStatus.SUBMITTED,),
            result=None,
        ),
    }
    invoker = FakeInvoker(scripts)
    probe = BackendProbe()
    ctx = session_for(invoker, probe)
    with pytest.raises(RuntimeError, match="cancelled and reaped") as raised:
        ctx.tools.convert.run(
            keyed_steps("k0", "k1"),
            max_concurrency=2,
        )
    assert isinstance(raised.value.__cause__, OSError)
    assert invoker.cancel_calls == {"k0": [False], "k1": [False]}
    # k0 acquired running from its first observation; k1 was still recorded
    # submitted when the failure cancelled and reaped both
    assert [
        (key, transition.status)
        for key, transition in probe.repositories[0].transitions
    ] == [
        ("k0", InvocationStatus.SUBMITTED),
        ("k1", InvocationStatus.SUBMITTED),
        ("k0", InvocationStatus.RUNNING),
        ("k0", InvocationStatus.SUCCEEDED),
        ("k1", InvocationStatus.UNKNOWN),
    ]


def test_abort_force_retries_a_faulting_cancel_and_every_later_handle(
    tmp_path: Path,
) -> None:
    scripts = {
        "k0": ScriptedStep(
            poll_sequence=(OSError("poll broken"),),
            result=None,
            cancel_errors=[OSError("graceful cancel broken")],
        ),
        "k1": ScriptedStep(poll_sequence=(InvocationStatus.RUNNING,), result=None),
    }
    invoker = FakeInvoker(scripts)
    ctx = session_for(invoker, BackendProbe())

    with pytest.raises(RuntimeError, match="cancelled and reaped"):
        ctx.tools.convert.run(
            keyed_steps("k0", "k1"),
            max_concurrency=2,
        )

    assert invoker.cancel_calls == {"k0": [False, True], "k1": [True]}


@pytest.mark.parametrize(
    ("seam", "message"),
    [
        ("result", "could not retrieve terminal evidence"),
        ("step", "could not read the current state"),
        ("mark_running", "could not record the running transition"),
        ("snapshot", "progress reporting infrastructure failed"),
    ],
)
def test_coordinator_faults_reach_the_shared_abort_boundary(
    monkeypatch: pytest.MonkeyPatch, seam: str, message: str
) -> None:
    fault = OSError(f"{seam} unavailable")
    poll_sequence = (InvocationStatus.RUNNING, InvocationStatus.UNKNOWN)
    invoker = FakeInvoker(
        {
            "k0": ScriptedStep(
                poll_sequence=(InvocationStatus.SUCCEEDED,)
                if seam == "result"
                else poll_sequence,
                result=fault if seam == "result" else None,
            ),
            "k1": ScriptedStep(poll_sequence=poll_sequence, result=None),
        }
    )
    probe = BackendProbe()
    if seam == "step":

        def fail_step_read(_context: ToolRunContext, _step_key: str) -> None:
            raise fault

        monkeypatch.setattr(ToolRunContext, "step", fail_step_read)
    elif seam == "mark_running":
        probe = BackendProbe(
            fail_on_transition=lambda _key, transition: (
                fault if transition.status is InvocationStatus.RUNNING else None
            )
        )
    elif seam == "snapshot":
        snapshot = ToolRunContext.snapshot

        def fail_periodic_snapshot(context: ToolRunContext) -> RunSnapshot:
            if invoker.handles:
                raise fault
            return snapshot(context)

        # The first summary reads normally; make the next summary due while
        # both steps are still active.
        clock = itertools.chain(
            [0.0], itertools.repeat(executors_module._PROGRESS_INTERVAL_SECONDS + 1)
        )
        monkeypatch.setattr(executors_module, "_monotonic", lambda: next(clock))
        monkeypatch.setattr(ToolRunContext, "snapshot", fail_periodic_snapshot)

    ctx = session_for(invoker, probe)
    with pytest.raises(RuntimeError, match=message) as raised:
        ctx.tools.convert.run(
            keyed_steps("k0", "k1"),
            max_concurrency=2,
            print_progress=seam == "snapshot",
        )

    assert raised.value.__cause__ is fault
    assert invoker.cancel_calls == {"k0": [False], "k1": [False]}
    assert [step.status for step in probe.repositories[0].snapshot().steps] == [
        InvocationStatus.UNKNOWN,
        InvocationStatus.UNKNOWN,
    ]


def test_terminal_but_evidence_free_handle_is_recorded_unknown(
    tmp_path: Path,
) -> None:
    keys = ["k0", "k1"]
    scripts = step_scripts(**{"k1": True})
    scripts["k0"] = ScriptedStep(poll_sequence=(InvocationStatus.UNKNOWN,), result=None)
    run, _ = run_executor(tmp_path, keyed_steps(*keys), scripts, max_concurrency=2)
    assert run.steps[0].status is InvocationStatus.UNKNOWN
    assert run.steps[1].status is InvocationStatus.SUCCEEDED
    assert run.status is ToolRunStatus.UNKNOWN
