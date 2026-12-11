"""The three public cancellation behaviors of ``ToolRun.cancel``.

These tests pin the complete cooperative-cancellation contract through the
public session surface only:

1. the in-process case: a background ``submit`` coordinator receives the
   local wake-up, stops submitting, marks the queued step cancelled in
   place, and drives the active handle through the graceful
   cancellation/evidence path, so the run ends ``CANCELLED`` with
   exactly one cancel call on the active handle;
2. the cross-process case: a separately constructed JSON-backed session
   -- with the in-process live-coordinator lookup disabled, simulating
   another process -- emits the honest orphan ``RuntimeWarning``, leaves
   every step status unchanged at that moment, and the original
   coordinator still honors the persisted request and ends the run
   ``CANCELLED``;
3. the terminal case: cancelling a completed run records no request and
   changes no status.

The fake invoker is deliberately small and local to this module (test
modules must not import one another): it is the scripted subset the
cancellation cases need -- per-step poll scripts, scripted terminal
evidence, and a per-handle cancel history. Scheduler behavior beyond
cancellation stays pinned in ``tests/tool_executor/test_cancellation.py``.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from empiroar.core import ConvertConfig

import empiroar.workflows.executors as executors_module
from empiroar.workflows.invokers.interfaces import InvocationHandle
from empiroar.workflows.model import (
    InvocationContext,
    InvocationResult,
    InvocationStatus,
    ToolCommand,
    ToolRunStatus,
)
from empiroar.workflows.session import SessionContext
from empiroar.workflows.state import InMemoryRunStateBackend, JsonRunStateBackend

#: Complete settings for one PLINK-to-ROAR convert, the smallest complete
#: generated config; every step of one run shares the one output path.
_CONVERT_SETTINGS: dict[str, Any] = {
    "output": "/data/out/roar",
    "bed": "/data/cohort.bed",
    "bim": "/data/cohort.bim",
    "fam": "/data/cohort.fam",
    "threads": 1,
}

#: The raw two-config input normalizes to these positional index keys.
_FIRST_STEP_KEY = "convert-00000"
_SECOND_STEP_KEY = "convert-00001"

#: Terminal evidence a cancelled active handle reports: the invoker's own
#: observation, recorded through the existing cancel-and-record path.
_CANCELLED_EVIDENCE = InvocationResult(
    status=InvocationStatus.CANCELLED, termination_signal=15
)

_SUCCEEDED_EVIDENCE = InvocationResult(status=InvocationStatus.SUCCEEDED, exit_code=0)


def _convert_configs(count: int) -> list[ConvertConfig]:
    """``count`` complete convert configs sharing one output path."""
    return [ConvertConfig(**_CONVERT_SETTINGS) for _ in range(count)]


def _await(condition: Callable[[], bool], *, message: str) -> None:
    """Block until one predicate holds, on a bounded deadline.

    The cancellation cases coordinate with one background thread; a
    readiness gate (not a timing assertion) is the established pattern
    for waiting for a specific coordinator state before acting.
    """
    deadline = time.monotonic() + 15.0
    while not condition():
        if time.monotonic() >= deadline:
            raise AssertionError(message)
        time.sleep(0.01)


@dataclass(frozen=True)
class _StepScript:
    """One step's scripted answers for the local fake invoker.

    ``polls`` is consumed one status per poll and repeats its last entry,
    so a single ``RUNNING`` entry answers running forever.
    """

    polls: tuple[InvocationStatus, ...] = (InvocationStatus.RUNNING,)
    result: InvocationResult | None = _CANCELLED_EVIDENCE


class _FakeHandle:
    """Fake-invoker handle exposing only the executor-facing identity."""

    __slots__ = ("key",)

    def __init__(self, key: str) -> None:
        self.key = key

    @property
    def backend_id(self) -> str | None:
        return None

    @property
    def process_id(self) -> int | None:
        return None


class _ScriptedInvoker:
    """Minimal scripted invoker for the three cancellation cases.

    A local counterpart of the scheduler suite's ``FakeInvoker``: every
    submitted step must carry a script, terminal evidence comes from each
    step's scripted ``result``, and the cancel history records each
    handle's ``force`` flags in call order. Submissions are recorded so a
    test can prove a queued step was never submitted.
    """

    def __init__(
        self,
        scripts: Mapping[str, _StepScript],
        *,
        empiroar_binary: str = "fake-empiroar",
    ) -> None:
        self._binary = empiroar_binary
        self._scripts = dict(scripts)
        self._poll_index: dict[str, int] = {}
        self.submissions: list[str] = []
        self.cancel_calls: dict[str, list[bool]] = {}

    @property
    def executable(self) -> str:
        """The fake's configured executable, for command building."""
        return self._binary

    def submit(self, command: ToolCommand, context: InvocationContext) -> _FakeHandle:
        if command.step_key not in self._scripts:
            raise KeyError(command.step_key)
        self.submissions.append(command.step_key)
        return _FakeHandle(command.step_key)

    def poll(self, handle: InvocationHandle) -> InvocationStatus:
        key = self._require_handle(handle).key
        script = self._scripts[key]
        index = self._poll_index.get(key, 0)
        polls = script.polls
        answer = polls[index] if index < len(polls) else polls[-1]
        self._poll_index[key] = index + 1
        return answer

    def result(self, handle: InvocationHandle) -> InvocationResult | None:
        return self._scripts[self._require_handle(handle).key].result

    def cancel(self, handle: InvocationHandle, *, force: bool = False) -> None:
        self.cancel_calls.setdefault(self._require_handle(handle).key, []).append(force)

    def to_config(self) -> Mapping[str, Any]:
        return {"empiroar_binary": self._binary}

    def _require_handle(self, handle: InvocationHandle) -> _FakeHandle:
        if not isinstance(handle, _FakeHandle):
            raise ValueError("handle is not owned by this fake invoker")
        return handle


# ---------------------------------------------------------------------------
# case 1: in-process cancellation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("force", "expected_force"), [(False, False), (True, True)])
def test_local_cancel_stops_queued_steps_and_cancels_the_active_handle(
    force: bool, expected_force: bool
) -> None:
    """Case 1: a live coordinator honors an in-process cancel promptly.

    ``submit`` runs two steps with one slot: the first polls running
    forever, the second stays queued. ``run.cancel()`` durably records the
    request and wakes the local controller; the coordinator stops
    submitting, marks the queued step cancelled in place, and drives the
    active handle through the existing graceful cancellation/evidence
    path, so polling ends at the ``CANCELLED`` aggregate with exactly one
    cancel call carrying the public request's force choice.

    Args:
        force: Whether the public cancellation request skips graceful cleanup.
        expected_force: The force value the active invoker must receive.
    """
    ctx = SessionContext(state_backend=InMemoryRunStateBackend())
    invoker = _ScriptedInvoker(
        {_FIRST_STEP_KEY: _StepScript(), _SECOND_STEP_KEY: _StepScript()}
    )
    run = ctx.tools.convert.submit(
        _convert_configs(2), invoker=invoker, max_concurrency=1
    )

    _await(
        lambda: invoker.submissions == [_FIRST_STEP_KEY],
        message="the coordinator never submitted the active step",
    )
    run.cancel(force=force)
    run.poll_for_completion(timeout=15.0, poll_interval=0.05)

    assert run.status is ToolRunStatus.CANCELLED
    active, queued = run.steps
    assert active.status is InvocationStatus.CANCELLED
    # The active step carries the handle's own terminal evidence, not a
    # coordinator-guessed cancelled status.
    assert active.termination_signal == 15
    assert queued.status is InvocationStatus.CANCELLED
    # The queued suffix was cancelled in place: never submitted, never
    # given a launch timestamp, and cancelled after queueing.
    assert queued.submitted_at is None
    assert queued.cancelled_at is not None
    assert invoker.cancel_calls == {_FIRST_STEP_KEY: [expected_force]}
    assert invoker.submissions == [_FIRST_STEP_KEY]


# ---------------------------------------------------------------------------
# case 2: cancellation across a process boundary
# ---------------------------------------------------------------------------


def test_foreign_cancel_persists_a_request_the_live_coordinator_honors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case 2: a cancel from another process is durable, warned, and honored.

    The run is coordinated on one JSON-backed session. A separately
    constructed session over the same state root -- with the in-process
    live-coordinator lookup disabled, simulating another process --
    loads the run and cancels it: the honest orphan ``RuntimeWarning``
    fires, and no step status changes at that moment (a request alone
    never mutates state). Released, the original coordinator observes
    the persisted request on its next control poll and ends the run
    ``CANCELLED``.
    """
    state_dir = str(tmp_path / "state")
    ctx = SessionContext(state_backend=JsonRunStateBackend(state_dir=state_dir))
    invoker = _ScriptedInvoker(
        {_FIRST_STEP_KEY: _StepScript(), _SECOND_STEP_KEY: _StepScript()}
    )
    # Park the coordinator deterministically: its between-pass wait paces
    # through the module ``_sleep`` seam, so a gate there freezes the loop
    # after its first poll pass -- the foreign cancel then provably changes
    # no step state, and releasing the gate lets the next control poll
    # observe the persisted request.
    park = threading.Event()
    sleep_calls: list[float] = []

    def parked_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)
        park.wait(timeout=15.0)

    monkeypatch.setattr(executors_module, "_sleep", parked_sleep)
    run = ctx.tools.convert.submit(
        _convert_configs(2), invoker=invoker, max_concurrency=1
    )
    _await(
        lambda: invoker.submissions == [_FIRST_STEP_KEY],
        message="the coordinator never submitted the active step",
    )
    _await(lambda: bool(sleep_calls), message="the coordinator never parked")

    foreign = SessionContext(state_backend=JsonRunStateBackend(state_dir=state_dir))
    monkeypatch.setattr(
        executors_module,
        "_find_live_controller",
        lambda state_backend, run_id: None,
    )
    run.refresh()
    before = [step.status for step in run.steps]
    assert before == [InvocationStatus.RUNNING, InvocationStatus.QUEUED]

    with pytest.warns(RuntimeWarning, match=run.run_id):
        foreign.get_run(run.run_id).cancel()

    # The request is durable control metadata only: the same statuses are
    # still projected immediately after the foreign cancel.
    run.refresh()
    assert [step.status for step in run.steps] == before
    assert run.status is ToolRunStatus.RUNNING

    park.set()
    run.poll_for_completion(timeout=15.0, poll_interval=0.05)

    assert run.status is ToolRunStatus.CANCELLED
    assert invoker.cancel_calls == {_FIRST_STEP_KEY: [False]}
    assert invoker.submissions == [_FIRST_STEP_KEY]


# ---------------------------------------------------------------------------
# case 3: terminal no-op
# ---------------------------------------------------------------------------


def test_terminal_cancel_records_no_request_and_changes_no_status(
    recwarn: pytest.WarningsRecorder,
) -> None:
    """Case 3: cancelling a completed run is a terminal no-op.

    The run finished synchronously; ``cancel()`` refreshes, observes the
    terminal aggregate status, and returns without recording a request,
    changing any step status, or warning about a missing coordinator.
    """
    backend = InMemoryRunStateBackend()
    ctx = SessionContext(state_backend=backend)
    invoker = _ScriptedInvoker(
        {
            _FIRST_STEP_KEY: _StepScript(
                polls=(InvocationStatus.SUCCEEDED,), result=_SUCCEEDED_EVIDENCE
            )
        }
    )
    run = ctx.tools.convert.run(_convert_configs(1), invoker=invoker)
    assert run.status is ToolRunStatus.SUCCEEDED
    before = [step.status for step in run.steps]

    recwarn.clear()
    run.cancel()

    assert run.status is ToolRunStatus.SUCCEEDED
    assert [step.status for step in run.steps] == before
    assert backend.get_cancel_request(run.run_id) is None
    assert not [
        warning
        for warning in recwarn.list
        if issubclass(warning.category, RuntimeWarning)
    ]
