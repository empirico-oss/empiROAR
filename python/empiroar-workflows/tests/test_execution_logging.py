"""Caplog tests pinning the imperative execution path's logging contract.

The prototype emits stdlib ``logging`` records with module loggers and no
global logging configuration. Every execution-path test here drives the
session's convert handle -- the internal coordinator logs through
``empiroar.workflows.executors`` -- over one generated ``ConvertConfig``
whose input paths look secret, so the no-leak assertions exercise real
config and argv material.

The suite also pins ownership through the logging path: a handle returned by
``Invoker.submit`` joins the active set before the submission record or the
handle identity is read, reads the identity at most once, and remains
cancellable/reapable when logging or identity extraction fails -- including
through the first-interrupt graceful shutdown.

No record may carry argv, environment, or config material.
"""

from __future__ import annotations

import json
import logging
import signal
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from empiroar.core import ConvertConfig

import empiroar.workflows.executors as executors_module
import empiroar.workflows.state as workflows_state
from empiroar.workflows import context as workflows_context
from empiroar.workflows.context import (
    ToolExecutionStateRecorder,
    create_tool_execution_state,
)
from empiroar.workflows.model import (
    InvocationResult,
    InvocationStatus,
    PlannedStep,
    ToolCommand,
    ToolExecutionPlan,
)
from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker
from empiroar.workflows.session import SessionContext
from empiroar.workflows.state import InMemoryRunStateBackend, InMemoryRunStateRepository

EXECUTORS_LOGGER = "empiroar.workflows.executors"
CONTEXT_LOGGER = "empiroar.workflows.context"

TOOL_SUCCEEDED = InvocationResult(status=InvocationStatus.SUCCEEDED, exit_code=0)
TOOL_FAILED = InvocationResult(status=InvocationStatus.FAILED, exit_code=3)

T0 = datetime(2026, 9, 17, 10, 0, 0, tzinfo=timezone.utc)

SINGLE_STEP_KEY = "convert-00000"


@pytest.fixture(autouse=True)
def _instant_between_pass_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Collapse the coordinator's between-pass poll waits to zero time.

    The module default is a five-second interval between coordinator poll
    passes; the logging contract under test is unrelated to that pacing,
    so the module ``_sleep`` seam is neutralized to keep the suite fast.
    """
    monkeypatch.setattr(executors_module, "_sleep", lambda seconds: None)


# The logging contract is pinned over the smallest complete generated config.
# Its input paths deliberately look secret (``/secret/...``) so every leak
# assertion exercises real config and argv material that no record may carry.
_SECRET_INPUTS: dict[str, Any] = {
    "output": "/data/out/roar",
    "bed": "/secret/inputs/cohort.bed",
    "bim": "/secret/inputs/cohort.bim",
    "fam": "/secret/inputs/cohort.fam",
    "threads": 1,
}


def secret_convert_config() -> ConvertConfig:
    """One complete ``ConvertConfig`` whose inputs carry secret-looking paths."""
    return ConvertConfig(**_SECRET_INPUTS)


class KilledChildInvoker(SubprocessInvoker):
    """SubprocessInvoker substituting one real self-killing child per step.

    The generic executor renders each step's argv from the config's own
    generated tokens, which cannot be a self-kill payload, so this invoker
    substitutes the real child at the ``submit`` seam: what is pinned is the
    coordinator's SIGKILL handling -- a failed step with signal evidence and
    no exit code -- which is argv-agnostic.
    """

    def submit(self, command: ToolCommand, context: Any) -> Any:
        kill_command = ToolCommand(
            step_key=command.step_key,
            argv=(
                sys.executable,
                "-c",
                "import os, signal; os.kill(os.getpid(), signal.SIGKILL)",
            ),
            env={},
        )
        # The base class's concrete handle type is the invoker's private
        # concern; the executor only ever sees the protocol surface.
        return super().submit(kill_command, context)


class _InvocationHandle:
    """Handle exposing only backend/process identity, like a real backend.

    ``backend_error`` makes the ``backend_id`` read raise (an ordinary
    exception or a ``KeyboardInterrupt``), and ``accesses`` counts every
    identity-property read so tests can pin single-read behavior.
    """

    def __init__(
        self,
        key: str,
        backend_id: str,
        process_id: int,
        result: InvocationResult,
        *,
        backend_error: BaseException | None = None,
        accesses: dict[str, int] | None = None,
    ) -> None:
        self.key = key
        self._backend_id = backend_id
        self._process_id = process_id
        self._result = result
        self._backend_error = backend_error
        self._accesses = accesses

    @property
    def backend_id(self) -> str | None:
        if self._accesses is not None:
            self._accesses["backend_id"] = self._accesses.get("backend_id", 0) + 1
        if self._backend_error is not None:
            raise self._backend_error
        return self._backend_id

    @property
    def process_id(self) -> int | None:
        if self._accesses is not None:
            self._accesses["process_id"] = self._accesses.get("process_id", 0) + 1
        return self._process_id


class _ScriptedInvoker:
    """Deterministic single-outcome invoker retaining every interaction.

    ``gate_polls`` parks each ``poll`` on ``release_poll`` so a test can
    observe the background coordinator mid-flight; the first poll after
    release raises ``poll_raise_after_release`` when set, modelling an
    escaped coordinator infrastructure failure without relying on timing.
    """

    def __init__(
        self,
        result: InvocationResult = TOOL_SUCCEEDED,
        *,
        submit_error: BaseException | None = None,
        backend_error: BaseException | None = None,
        accesses: dict[str, int] | None = None,
        gate_polls: bool = False,
    ) -> None:
        self._result = result
        self._submit_error = submit_error
        self._backend_error = backend_error
        self._accesses = accesses
        self.submitted_keys: list[str] = []
        self.cancel_calls: dict[str, list[bool]] = {}
        self.result_calls: dict[str, int] = {}
        self.submit_thread_names: list[str] = []
        self.poll_thread_names: list[str] = []
        self.gate_polls = gate_polls
        self.poll_entered = threading.Event()
        self.release_poll = threading.Event()
        self.poll_raise_after_release: BaseException | None = None

    def submit(self, command: ToolCommand, context: Any) -> _InvocationHandle:
        self.submit_thread_names.append(threading.current_thread().name)
        if self._submit_error is not None:
            raise self._submit_error
        self.submitted_keys.append(command.step_key)
        return _InvocationHandle(
            command.step_key,
            "job-1",
            4242,
            self._result,
            backend_error=self._backend_error,
            accesses=self._accesses,
        )

    def poll(self, handle: Any) -> InvocationStatus:
        self.poll_thread_names.append(threading.current_thread().name)
        if self.gate_polls:
            self.poll_entered.set()
            if not self.release_poll.wait(timeout=15):
                raise AssertionError("test never released the background poll")
            if self.poll_raise_after_release is not None:
                raise self.poll_raise_after_release
        return self._result.status

    def result(self, handle: Any) -> InvocationResult | None:
        self.result_calls[handle.key] = self.result_calls.get(handle.key, 0) + 1
        return self._result

    def cancel(self, handle: Any, *, force: bool = False) -> None:
        self.cancel_calls.setdefault(handle.key, []).append(force)

    def to_config(self) -> Mapping[str, Any]:
        return {"backend": "scripted"}

    @property
    def executable(self) -> str:
        """Scripted invoker's configured executable, outside ``to_config``."""
        return "scripted-empiroar"


def _convert_session(invoker: Any) -> SessionContext:
    """One in-memory session with ``invoker`` installed as its default.

    Every run is registered in memory only and no filesystem state is
    created; the fake/scripted invoker becomes the session default so
    ``run``/``submit`` resolve it exactly like a configured backend.
    """
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    context.set_default_invoker(invoker)
    return context


def _run_convert(
    tmp_path: Path,
    *,
    result: InvocationResult = TOOL_SUCCEEDED,
    submit_error: BaseException | None = None,
    invoker: Any = None,
) -> Any:
    """Execute one convert run synchronously and return the run."""
    if invoker is None:
        invoker = _ScriptedInvoker(result, submit_error=submit_error)
    return _convert_session(invoker).tools.convert.run(
        secret_convert_config(),
        max_concurrency=1,
    )


def _run_convert_started(
    tmp_path: Path,
    *,
    result: InvocationResult = TOOL_SUCCEEDED,
    invoker: Any = None,
) -> Any:
    """Start one convert run in the background and return the live run."""
    if invoker is None:
        invoker = _ScriptedInvoker(result)
    return _convert_session(invoker).tools.convert.submit(
        secret_convert_config(),
        max_concurrency=1,
    )


def _wait_until(predicate: Callable[[], bool], timeout: float = 10.0) -> None:
    """Block until the predicate holds, failing the test on the timeout."""
    import time as _time

    end = _time.monotonic() + timeout
    while not predicate():
        if _time.monotonic() >= end:
            raise AssertionError("condition not reached before timeout")
        _time.sleep(0.01)


def _plan() -> ToolExecutionPlan:
    """One valid single-step plan whose identity the tests assert against."""
    return ToolExecutionPlan(
        run_id="run-1",
        tool_name="stub",
        output_path="/data/stub-out",
        provenance={},
        invoker_type="scripted",
        invoker_config={"backend": "scripted"},
        steps=(
            PlannedStep(
                step_key="stub-single",
                tool_config={"tool_input": "/secret/path"},
                command=ToolCommand(
                    step_key="stub-single",
                    argv=("echo", "--secret-token", "stub"),
                    env={"API_TOKEN": "secret-token-123"},
                ),
            ),
        ),
    )


def _recorder(
    tmp_path: Path,
) -> tuple[ToolExecutionStateRecorder, InMemoryRunStateRepository]:
    """One recorder over an initialized path-free in-memory repository."""
    repository = InMemoryRunStateRepository()
    repository.initialize(_plan())
    return (
        ToolExecutionStateRecorder(repository=repository, run_id="run-1"),
        repository,
    )


def _raising_info(error: BaseException) -> Callable[..., None]:
    """A ``logger.info`` stand-in raising ``error`` on every call."""

    def raise_(message: str, *args: Any, **kwargs: Any) -> None:
        raise error

    return raise_


def _records(caplog: Any, logger_name: str) -> list[Any]:
    """caplog records of one logger, in emission order."""
    return [record for record in caplog.records if record.name == logger_name]


def _serialized(record: Any) -> str:
    """Everything a record can carry, for secret-leak inspections."""
    fields = {
        key: value
        for key, value in record.__dict__.items()
        if key not in ("exc_info", "exc_text", "stack_info")
    }
    return json.dumps(fields, sort_keys=True, default=str)


def _escaped_records(caplog: Any) -> str:
    """All captured record material concatenated for secret-leak checks."""
    return " ".join(_serialized(record) for record in caplog.records)


class TestExecutionStartLog:
    """``tool_execution_started`` (logger ``empiroar.workflows.executors``)
    is emitted after one tool execution's state is initialized and immediately
    before coordination starts, carrying tool/run identity and the planned
    step count.
    """

    def test_start_event_is_info_with_tool_and_run_identity(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        run = _run_convert(tmp_path)
        starts = _records(caplog, EXECUTORS_LOGGER)
        start_events = [r for r in starts if r.event == "tool_execution_started"]
        assert len(start_events) == 1
        record = start_events[0]
        assert record.levelno == logging.INFO
        assert (
            record.getMessage() == "tool execution initialized; starting coordination"
        )
        assert record.tool_name == "convert"
        assert record.run_id == run.run_id
        assert record.step_count == 1

    def test_start_event_precedes_submission_and_transition_events(
        self, caplog, tmp_path
    ):
        caplog.set_level(logging.INFO)
        _run_convert(tmp_path)
        tool_records = _records(caplog, EXECUTORS_LOGGER)
        context_records = _records(caplog, CONTEXT_LOGGER)
        start_index = next(
            i for i, r in enumerate(tool_records) if r.event == "tool_execution_started"
        )
        submit_index = next(
            i for i, r in enumerate(tool_records) if r.event == "invocation_submitted"
        )
        assert tool_records[start_index].event == "tool_execution_started"
        assert start_index < submit_index
        assert tool_records and context_records
        # Emitted immediately before coordination: no step_transition may
        # precede the start event.
        assert not any(r.event == "step_transition" for r in tool_records[:start_index])


class TestInvocationSubmittedLog:
    """``invocation_submitted`` (logger ``empiroar.workflows.executors``)
    is emitted only after ``Invoker.submit`` returns a handle for one step,
    carrying the step and run identity plus the handle's backend/process
    evidence. A spawn failure never logs a submission as successful.
    """

    def test_submission_event_carries_step_and_backend_identity(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        run = _run_convert(tmp_path)
        submissions = [
            r
            for r in _records(caplog, EXECUTORS_LOGGER)
            if r.event == "invocation_submitted"
        ]
        assert len(submissions) == 1
        record = submissions[0]
        assert record.levelno == logging.INFO
        assert record.getMessage() == "invocation submitted for step convert-00000"
        assert record.run_id == run.run_id
        assert record.step_key == SINGLE_STEP_KEY
        assert record.invoker_type == "_ScriptedInvoker"
        assert record.backend_id == "job-1"
        assert record.process_id == 4242

    def test_spawn_failure_logs_no_submission_event(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        run = _run_convert(tmp_path, submit_error=OSError("spawn failed for convert"))
        assert "spawn failed for convert" not in _escaped_records(caplog)
        submitted = [
            record
            for record in _records(caplog, EXECUTORS_LOGGER)
            if record.event == "invocation_submitted"
        ]
        assert submitted == []
        assert run.status.value == "failed"

    def test_submission_infrastructure_failure_logs_no_submission_event(
        self, caplog, tmp_path
    ):
        caplog.set_level(logging.INFO)
        with pytest.raises(RuntimeError, match="submission infrastructure failed"):
            _run_convert(tmp_path, submit_error=RuntimeError("backend exploded"))
        assert [
            record
            for record in _records(caplog, EXECUTORS_LOGGER)
            if record.event == "invocation_submitted"
        ] == []


class TestInvocationDebugLog:
    """``invocation_started``, ``invocation_polled``, and ``invocation_exited``
    (logger ``empiroar.workflows.executors``) are DEBUG diagnostics
    carrying process identity at launch, each backend status observed by the
    coordinator, and terminal exit-code or signal evidence before persistence.
    """

    def test_debug_events_report_pid_poll_status_and_exit_code(self, caplog, tmp_path):
        caplog.set_level(logging.DEBUG, logger=EXECUTORS_LOGGER)
        _run_convert(tmp_path, result=TOOL_FAILED)

        records = _records(caplog, EXECUTORS_LOGGER)
        submitted = next(r for r in records if r.event == "invocation_submitted")
        started = next(r for r in records if r.event == "invocation_started")
        polled = next(r for r in records if r.event == "invocation_polled")
        exited = next(r for r in records if r.event == "invocation_exited")

        assert submitted.process_id == 4242
        assert started.levelno == logging.DEBUG
        assert started.step_key == SINGLE_STEP_KEY
        assert started.process_id == 4242
        assert polled.levelno == logging.DEBUG
        assert polled.step_key == SINGLE_STEP_KEY
        assert polled.status == "failed"
        assert exited.levelno == logging.DEBUG
        assert exited.step_key == SINGLE_STEP_KEY
        assert exited.status == "failed"
        assert exited.exit_code == 3
        assert exited.termination_signal is None

    def test_debug_events_report_signal_exit_evidence(self, caplog, tmp_path):
        caplog.set_level(logging.DEBUG, logger=EXECUTORS_LOGGER)
        result = InvocationResult(
            status=InvocationStatus.FAILED,
            termination_signal=9,
        )
        _run_convert(tmp_path, result=result)

        exited = next(
            r
            for r in _records(caplog, EXECUTORS_LOGGER)
            if r.event == "invocation_exited"
        )
        assert exited.exit_code is None
        assert exited.termination_signal == 9

    def test_coordinator_returns_when_real_child_is_killed(self, tmp_path):
        invoker = KilledChildInvoker(
            empiroar_binary=sys.executable,
            workspace_dir=str(tmp_path / "workspace"),
        )
        run = _convert_session(invoker).tools.convert.run(
            secret_convert_config(),
            max_concurrency=1,
        )

        assert run.status.value == "failed"
        assert run.steps[0].status is InvocationStatus.FAILED
        assert run.steps[0].exit_code is None
        assert run.steps[0].termination_signal == signal.SIGKILL


class TestRecorderTransitionLog:
    """``step_transition`` (logger ``empiroar.workflows.context``) is emitted
    after every successful ``ToolExecutionStateRecorder`` transition, carrying
    the destination status and the evidence the transition supplied. A
    rejected or failed repository transition is never logged, and no
    repository read is added merely to learn the source state.
    """

    def test_submitted_transition_logged_after_success(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        recorder, _ = _recorder(tmp_path)
        recorder.mark_submitted("stub-single", backend_id="job-1", process_id=4242)
        [record] = _records(caplog, CONTEXT_LOGGER)
        assert record.levelno == logging.INFO
        assert record.getMessage() == "step stub-single transitioned to submitted"
        assert record.event == "step_transition"
        assert record.step_key == "stub-single"
        assert record.status == "submitted"
        assert record.backend_id == "job-1"
        assert record.process_id == 4242
        assert not hasattr(record, "exit_code")

    def test_running_transition_logged_after_success(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        recorder, _ = _recorder(tmp_path)
        recorder.mark_submitted("stub-single", backend_id="job-1", process_id=4242)
        recorder.mark_running("stub-single", backend_id="job-1", process_id=4242)
        record = _records(caplog, CONTEXT_LOGGER)[-1]
        assert record.getMessage() == "step stub-single transitioned to running"
        assert record.status == "running"

    @pytest.mark.parametrize(
        ("result", "status", "evidence"),
        [
            (TOOL_SUCCEEDED, "succeeded", {"exit_code": 0}),
            (TOOL_FAILED, "failed", {"exit_code": 3}),
        ],
        ids=["succeeded", "failed"],
    )
    def test_terminal_result_transition_logs_status_and_evidence(
        self, caplog, tmp_path, result, status, evidence
    ):
        caplog.set_level(logging.INFO)
        recorder, _ = _recorder(tmp_path)
        recorder.mark_submitted("stub-single", backend_id="job-1", process_id=4242)
        recorder.record_result("stub-single", result)
        record = _records(caplog, CONTEXT_LOGGER)[-1]
        assert record.getMessage() == f"step stub-single transitioned to {status}"
        assert record.event == "step_transition"
        assert record.status == status
        assert record.exit_code == evidence["exit_code"]

    def test_cancelled_transition_logged_with_termination_signal(
        self, caplog, tmp_path
    ):
        caplog.set_level(logging.INFO)
        recorder, _ = _recorder(tmp_path)
        recorder.mark_cancelled("stub-single", termination_signal=15)
        [record] = _records(caplog, CONTEXT_LOGGER)
        assert record.getMessage() == "step stub-single transitioned to cancelled"
        assert record.status == "cancelled"
        assert record.termination_signal == 15

    def test_unknown_transition_logged(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        recorder, _ = _recorder(tmp_path)
        recorder.mark_unknown("stub-single")
        [record] = _records(caplog, CONTEXT_LOGGER)
        assert record.getMessage() == "step stub-single transitioned to unknown"
        assert record.status == "unknown"

    def test_rejected_transitions_are_never_logged(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        recorder, _ = _recorder(tmp_path)
        with pytest.raises(ValueError, match="unknown step key"):
            recorder.mark_submitted("ghost")
        # queued -> running is not an allowed edge.
        with pytest.raises(ValueError, match="illegal transition"):
            recorder.mark_running("stub-single")
        assert _records(caplog, CONTEXT_LOGGER) == []

    def test_transition_logging_makes_no_source_state_read(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        repository = _ReadFreezingRepository()
        repository.initialize(_plan())
        recorder = ToolExecutionStateRecorder(repository=repository, run_id="run-1")
        recorder.mark_submitted("stub-single", backend_id="job-1", process_id=4242)
        [record] = _records(caplog, CONTEXT_LOGGER)
        assert record.status == "submitted"
        assert record.backend_id == "job-1"
        assert record.process_id == 4242

    def test_backend_built_recorder_logs_run_identity(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        plan = replace(_plan(), run_id="a1" * 16)
        context, recorder = create_tool_execution_state(
            plan=plan,
            state_backend=InMemoryRunStateBackend(),
        )
        assert context.run_id == plan.run_id
        recorder.mark_submitted("stub-single", backend_id="job-1", process_id=4242)
        [record] = _records(caplog, CONTEXT_LOGGER)
        assert record.run_id == plan.run_id


class _ReadFreezingRepository(InMemoryRunStateRepository):
    """In-memory repository whose public read surface raises when consulted."""

    def refresh(self) -> None:
        raise AssertionError("repository reads must not be consulted")

    def snapshot(self) -> Any:  # type: ignore[override]
        raise AssertionError("repository reads must not be consulted")

    def get_step(self, step_key: str) -> Any:  # type: ignore[override]
        raise AssertionError("repository reads must not be consulted")


class TestExpectedEventSequence:
    def test_successful_run_emits_expected_events_in_order(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        _run_convert(tmp_path)
        observed = [
            (record.event, getattr(record, "status", None))
            for record in caplog.records
            if record.name in (EXECUTORS_LOGGER, CONTEXT_LOGGER)
        ]
        assert observed == [
            ("tool_execution_started", None),
            ("invocation_submitted", None),
            ("step_transition", "submitted"),
            ("step_transition", "succeeded"),
        ]

    def test_logs_carry_no_argv_env_or_config_material(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        _run_convert(tmp_path)
        escaped = _escaped_records(caplog)
        # The run's real command is the resolved executable plus the
        # config's own generated tokens over ``/secret/inputs`` paths, so
        # none of that argv/config material may surface in any record.
        assert "/secret/inputs" not in escaped
        assert "--bed" not in escaped
        assert "--fam" not in escaped


class TestOwnedHandleCleanup:
    """An accepted handle stays owned through logging and identity extraction.

    Once ``Invoker.submit`` returns, the backend work exists; it must be
    cancellable and reapable even when the submission record or the handle's
    identity read fails.
    """

    def test_identity_access_failure_cancels_and_reaps_the_accepted_handle(
        self, caplog, tmp_path
    ):
        caplog.set_level(logging.INFO)
        invoker = _ScriptedInvoker(
            TOOL_FAILED, backend_error=RuntimeError("identity read failed")
        )
        with pytest.raises(RuntimeError, match="could not record launch state"):
            _run_convert(tmp_path, invoker=invoker)
        # The accepted handle was routed through the existing cleanup: the
        # invoker held it in the active set, so cancel and result were both
        # invoked for the owned step.
        assert invoker.cancel_calls.get(SINGLE_STEP_KEY) == [False]
        assert SINGLE_STEP_KEY in invoker.result_calls

    def test_interrupt_during_identity_extraction_still_cancels_the_owned_handle(
        self, caplog, tmp_path
    ):
        caplog.set_level(logging.INFO)
        invoker = _ScriptedInvoker(TOOL_FAILED, backend_error=KeyboardInterrupt())
        # The first interrupt takes the graceful shutdown path: it must
        # return a terminal run, not escape and not orphan backend work.
        run = _run_convert(tmp_path, invoker=invoker)
        assert run.status.value == "failed"
        assert invoker.cancel_calls.get(SINGLE_STEP_KEY) == [False]
        assert SINGLE_STEP_KEY in invoker.result_calls

    def test_handle_identity_is_read_once_per_run(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        accesses: dict[str, int] = {}
        invoker = _ScriptedInvoker(TOOL_SUCCEEDED, accesses=accesses)
        _run_convert(tmp_path, invoker=invoker)
        assert accesses == {"backend_id": 1, "process_id": 1}


class TestIdempotentReplayLogging:
    """An exact replay of a transition the recorder already applied is an
    idempotent no-op that emits no second event.
    """

    def test_exact_replay_emits_no_second_transition_event(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        recorder, _ = _recorder(tmp_path)
        now = datetime.now(timezone.utc)
        recorder.mark_submitted(
            "stub-single", backend_id="job-1", process_id=4242, timestamp=now
        )
        recorder.mark_submitted(
            "stub-single", backend_id="job-1", process_id=4242, timestamp=now
        )
        records = _records(caplog, CONTEXT_LOGGER)
        assert len(records) == 1
        assert records[0].status == "submitted"

    def test_replay_then_fresh_transition_logs_both_events(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        recorder, _ = _recorder(tmp_path)
        now = datetime.now(timezone.utc)
        recorder.mark_submitted(
            "stub-single", backend_id="job-1", process_id=4242, timestamp=now
        )
        recorder.mark_submitted(
            "stub-single", backend_id="job-1", process_id=4242, timestamp=now
        )
        recorder.mark_running(
            "stub-single", backend_id="job-1", process_id=4242, timestamp=now
        )
        records = _records(caplog, CONTEXT_LOGGER)
        assert [record.status for record in records] == ["submitted", "running"]

    def test_exact_replay_without_timestamp_emits_no_second_event_and_reads_no_clock(
        self, caplog, monkeypatch, tmp_path
    ):
        """The interrupt-shutdown retry shape: replay through the applied mirror;
        a fresh clock read would be rejected as a changed repeat.
        """
        monkeypatch.setattr(
            workflows_state, "_utc_now", lambda: T0 - timedelta(hours=2)
        )
        reads = {"count": 0}

        def advancing_clock(self: ToolExecutionStateRecorder) -> datetime:
            reads["count"] += 1
            return T0 + timedelta(seconds=100 * reads["count"])

        monkeypatch.setattr(ToolExecutionStateRecorder, "_now", advancing_clock)
        recorder, repository = _recorder(tmp_path)
        recorder.mark_submitted("stub-single", timestamp=T0)
        result = InvocationResult(
            status=InvocationStatus.SUCCEEDED,
            exit_code=0,
            finished_at=T0 + timedelta(seconds=50),
        )
        caplog.set_level(logging.INFO)
        recorder.record_result("stub-single", result)
        recorder.record_result("stub-single", result)
        # One clock read total: the replay consulted no clock.
        assert reads["count"] == 1
        transitions = [
            record
            for record in _records(caplog, CONTEXT_LOGGER)
            if record.event == "step_transition"
        ]
        assert [record.status for record in transitions] == ["submitted", "succeeded"]
        assert repository.get_step("stub-single").succeeded_at == T0 + timedelta(
            seconds=100
        )


class TestRecorderRequiresRunIdentity:
    """Every step_transition record must carry the run id: it is mandatory."""

    def test_recorder_requires_run_id_at_construction(self, tmp_path):
        repository = InMemoryRunStateRepository()
        repository.initialize(_plan())
        with pytest.raises(TypeError):
            ToolExecutionStateRecorder(repository=repository)  # type: ignore[call-arg]


class TestTimestampDiagnosticsLogging:
    """Timestamp diagnostics are bounded structured WARNINGs emitted only after
    persistence; replays emit no second event or warning, and ordinary logging
    faults never change execution or persisted state.
    """

    _QUEUED_EPOCH = T0 - timedelta(hours=2)

    @pytest.fixture(autouse=True)
    def pinned_diagnostics_clock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(workflows_state, "_utc_now", lambda: self._QUEUED_EPOCH)

    def test_normalization_warning_carries_bounded_structured_fields(
        self, caplog, tmp_path
    ):
        recorder, repository = _recorder(tmp_path)
        recorder.mark_submitted("stub-single", timestamp=T0 + timedelta(seconds=1))
        recorder.mark_running("stub-single", timestamp=T0 + timedelta(seconds=2))
        caplog.set_level(logging.WARNING)
        recorder.record_result(
            "stub-single",
            InvocationResult(status=InvocationStatus.SUCCEEDED, exit_code=0),
            timestamp=T0,
        )
        step = repository.get_step("stub-single")
        assert step.status is InvocationStatus.SUCCEEDED
        assert step.succeeded_at == T0 + timedelta(seconds=2)

        warnings = [
            record
            for record in _records(caplog, CONTEXT_LOGGER)
            if record.event == "observation_timestamp_normalized"
        ]
        assert len(warnings) == 1
        record = warnings[0]
        assert record.levelno == logging.WARNING
        assert record.run_id == "run-1"
        assert record.step_key == "stub-single"
        assert record.status == "succeeded"
        assert record.field == "succeeded_at"
        assert record.proposed == T0.isoformat()
        assert record.effective == (T0 + timedelta(seconds=2)).isoformat()
        assert float(record.discrepancy_seconds) == pytest.approx(2.0)
        assert "/secret" not in _escaped_records(caplog)

    def test_exact_replay_after_normalization_emits_no_second_event_or_warning(
        self, caplog, tmp_path
    ):
        recorder, repository = _recorder(tmp_path)
        recorder.mark_submitted("stub-single", timestamp=T0 + timedelta(seconds=1))
        recorder.mark_running("stub-single", timestamp=T0 + timedelta(seconds=2))
        result = InvocationResult(status=InvocationStatus.SUCCEEDED, exit_code=0)
        # T0 predates running_at (T0+2s), so the first call is genuinely normalized;
        # the repeat replays the raw transition.
        caplog.set_level(logging.INFO)
        recorder.record_result("stub-single", result, timestamp=T0)
        recorder.record_result("stub-single", result, timestamp=T0)
        normalizations = [
            record
            for record in _records(caplog, CONTEXT_LOGGER)
            if record.event == "observation_timestamp_normalized"
        ]
        assert len(normalizations) == 1
        assert normalizations[0].proposed == T0.isoformat()
        assert normalizations[0].effective == (T0 + timedelta(seconds=2)).isoformat()
        transitions = [
            record
            for record in _records(caplog, CONTEXT_LOGGER)
            if record.event == "step_transition"
        ]
        assert [record.status for record in transitions] == [
            "submitted",
            "running",
            "succeeded",
        ]
        # The normalized value persisted; the replay never rewrote it.
        assert repository.get_step("stub-single").succeeded_at == T0 + timedelta(
            seconds=2
        )

    def test_backend_timing_invalid_warning_carries_bounded_fields(
        self, caplog, tmp_path
    ):
        recorder, repository = _recorder(tmp_path)
        recorder.mark_submitted("stub-single", timestamp=T0 + timedelta(seconds=1))
        caplog.set_level(logging.WARNING)
        recorder.record_result(
            "stub-single",
            InvocationResult(
                status=InvocationStatus.SUCCEEDED,
                exit_code=0,
                finished_at=datetime(2026, 9, 17, 10, 0, 0),
            ),
            timestamp=T0 + timedelta(seconds=2),
        )
        step = repository.get_step("stub-single")
        assert step.status is InvocationStatus.SUCCEEDED
        assert step.backend_finished_at is None

        warnings = [
            record
            for record in _records(caplog, CONTEXT_LOGGER)
            if record.event == "backend_timing_invalid"
        ]
        assert len(warnings) == 1
        record = warnings[0]
        assert record.levelno == logging.WARNING
        assert record.run_id == "run-1"
        assert record.step_key == "stub-single"
        assert record.field == "backend_finished_at"
        assert record.reason == "unusable backend timing omitted"
        assert record.proposed == "2026-09-17T10:00:00"
        assert "/secret" not in _escaped_records(caplog)

    def test_reversed_backend_interval_warning_carries_both_bounds(
        self, caplog, tmp_path
    ):
        recorder, repository = _recorder(tmp_path)
        recorder.mark_submitted("stub-single", timestamp=T0 + timedelta(seconds=1))
        caplog.set_level(logging.WARNING)
        recorder.record_result(
            "stub-single",
            InvocationResult(
                status=InvocationStatus.SUCCEEDED,
                exit_code=0,
                started_at=T0 + timedelta(seconds=60),
                finished_at=T0 + timedelta(seconds=10),
            ),
            timestamp=T0 + timedelta(seconds=2),
        )
        step = repository.get_step("stub-single")
        assert step.duration_seconds is None
        warnings = [
            record
            for record in _records(caplog, CONTEXT_LOGGER)
            if record.event == "backend_timing_invalid"
        ]
        assert len(warnings) == 1
        record = warnings[0]
        assert (
            record.reason
            == "backend finish precedes backend start; duration unavailable"
        )
        assert record.backend_started_at == (T0 + timedelta(seconds=60)).isoformat()
        assert record.backend_finished_at == (T0 + timedelta(seconds=10)).isoformat()

    def test_raising_warning_emission_does_not_change_the_outcome(
        self, caplog, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(
            workflows_context._logger,
            "warning",
            _raising_info(RuntimeError("logging failed")),
        )
        observations = iter((T0 + timedelta(seconds=5), T0 + timedelta(seconds=4)))
        monkeypatch.setattr(
            ToolExecutionStateRecorder, "_now", lambda self: next(observations)
        )
        caplog.set_level(logging.INFO)
        run = _run_convert(tmp_path)
        # The observation-clock normalization still applied and persisted;
        # only the warning emission failed (and was swallowed).
        assert run.status.value == "succeeded"
        step = run.steps[0]
        assert step.status.value == "succeeded"
        assert step.succeeded_at == T0 + timedelta(seconds=5)
        transitions = [
            record
            for record in _records(caplog, CONTEXT_LOGGER)
            if record.event == "step_transition"
        ]
        assert [record.status for record in transitions] == ["submitted", "succeeded"]

    def test_raising_filter_on_warning_path_does_not_change_the_outcome(
        self, caplog, monkeypatch, tmp_path
    ):
        original_filter = workflows_context._logger.filter

        def raising_filter(record: Any) -> bool:
            if record.levelno >= logging.WARNING:
                raise RuntimeError("filter failed")
            return original_filter(record)  # type: ignore[call-arg]

        monkeypatch.setattr(workflows_context._logger, "filter", raising_filter)
        recorder, repository = _recorder(tmp_path)
        recorder.mark_submitted("stub-single", timestamp=T0 + timedelta(seconds=1))
        recorder.record_result(
            "stub-single",
            InvocationResult(
                status=InvocationStatus.SUCCEEDED,
                exit_code=0,
                finished_at=datetime(2026, 9, 17, 10, 0, 0),
            ),
            timestamp=T0 + timedelta(seconds=2),
        )
        assert repository.get_step("stub-single").status is InvocationStatus.SUCCEEDED

    def test_keyboard_interrupt_from_warning_emission_is_never_swallowed(
        self, caplog, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(
            workflows_context._logger,
            "warning",
            _raising_info(KeyboardInterrupt("logging failed")),
        )
        recorder, repository = _recorder(tmp_path)
        recorder.mark_submitted("stub-single", timestamp=T0 + timedelta(seconds=1))
        with pytest.raises(KeyboardInterrupt):
            recorder.record_result(
                "stub-single",
                InvocationResult(status=InvocationStatus.SUCCEEDED, exit_code=0),
                timestamp=T0,
            )
        # The transition persisted before the interrupt propagated.
        assert repository.get_step("stub-single").status is InvocationStatus.SUCCEEDED


class TestLoggingFailureIsolation:
    """Logging is best-effort, but interrupts propagate untouched."""

    def test_logging_failure_does_not_change_execution_or_persistence(
        self, caplog, monkeypatch, tmp_path
    ):
        events: list[str] = []

        def broken_filter(record: logging.LogRecord) -> bool:
            events.append(record.__dict__["event"])
            raise RuntimeError("logging failed")

        for logger in (executors_module._logger, workflows_context._logger):
            caplog.set_level(logging.DEBUG, logger=logger.name)
            monkeypatch.setattr(logger, "filters", [broken_filter])
        invoker = _ScriptedInvoker(TOOL_SUCCEEDED)
        run = _run_convert(tmp_path, invoker=invoker)

        assert invoker.cancel_calls == {}
        assert run.status.value == "succeeded"
        step = run.steps[0]
        assert step.status.value == "succeeded"
        assert step.succeeded_at is not None
        assert {
            "tool_execution_started",
            "invocation_submitted",
            "invocation_polled",
            "step_transition",
        } <= set(events)
        assert _records(caplog, EXECUTORS_LOGGER) == []
        assert _records(caplog, CONTEXT_LOGGER) == []

    def test_keyboard_interrupt_from_logging_is_never_swallowed(
        self, caplog, monkeypatch, tmp_path
    ):
        caplog.set_level(logging.INFO)
        recorder, repository = _recorder(tmp_path)
        monkeypatch.setattr(
            workflows_context._logger,
            "info",
            _raising_info(KeyboardInterrupt("logging failed")),
        )
        with pytest.raises(KeyboardInterrupt):
            recorder.mark_submitted("stub-single", backend_id="job-1", process_id=4242)
        # The transition was persisted before the interrupt propagated.
        assert repository.get_step("stub-single").status is InvocationStatus.SUBMITTED


class TestBackgroundExecutionLog:
    """Background ``start()`` keeps the logging contract and adds one ERROR.

    The coordinator thread itself emits the existing ``tool_execution_started``
    INFO record before the first submission, and every record stays on that
    one thread. ``tool_execution_failed`` (logger
    ``empiroar.workflows.executors``) is the single best-effort ERROR
    record emitted when a background coordinator catches an escaped
    ``BaseException``, carrying only ``tool_name``, ``run_id``,
    ``exception_type``, and ``exc_info`` -- never argv, environment, or
    config material. An ordinary synchronous ``execute()`` failure emits no
    background-failure record at all.
    """

    def test_start_event_comes_from_the_coordinator_thread_before_submission(
        self, caplog, tmp_path
    ):
        caplog.set_level(logging.INFO)
        running = _run_convert_started(tmp_path)
        returned = running.poll_for_completion(timeout=10.0, poll_interval=0.02)
        assert returned is running

        records = _records(caplog, EXECUTORS_LOGGER)
        starts = [r for r in records if r.event == "tool_execution_started"]
        submissions = [r for r in records if r.event == "invocation_submitted"]
        failures = [r for r in records if r.event == "tool_execution_failed"]
        assert len(starts) == 1
        assert len(submissions) == 1
        assert failures == []
        start, submission = starts[0], submissions[0]
        assert start.levelno == logging.INFO
        assert start.tool_name == "convert"
        assert start.run_id == running.run_id
        assert start.step_count == 1
        # The start record was emitted by the named non-daemon coordinator
        # thread, never the caller.
        assert start.threadName.startswith("empiroar-convert-")
        assert start.threadName != "MainThread"
        assert running.run_id in start.threadName
        # The same single coordinator thread performed the submission, and
        # only after the start event had been emitted.
        assert submission.thread == start.thread
        assert records.index(start) < records.index(submission)

    def test_coordinator_failure_emits_one_safe_error_record(self, caplog, tmp_path):
        caplog.set_level(logging.INFO)
        invoker = _ScriptedInvoker(TOOL_SUCCEEDED, gate_polls=True)
        invoker.poll_raise_after_release = RuntimeError("resource quota exceeded")
        running = _run_convert_started(tmp_path, invoker=invoker)
        _wait_until(lambda: invoker.poll_entered.is_set())
        invoker.release_poll.set()

        with pytest.raises(RuntimeError, match="polling infrastructure failed"):
            running.poll_for_completion(timeout=10.0, poll_interval=0.02)
        # The future settled before the best-effort ERROR record, so it may
        # land just after the caller observed the exception.
        _wait_until(
            lambda: any(
                r.event == "tool_execution_failed"
                for r in _records(caplog, EXECUTORS_LOGGER)
            )
        )

        error_records = [
            r
            for r in _records(caplog, EXECUTORS_LOGGER)
            if r.event == "tool_execution_failed"
        ]
        assert len(error_records) == 1
        record = error_records[0]
        assert record.levelno == logging.ERROR
        assert record.tool_name == "convert"
        assert record.run_id == running.run_id
        assert record.exception_type == "RuntimeError"
        assert record.exc_info is not None
        assert record.exc_info[1] is not None
        assert isinstance(record.exc_info[1], RuntimeError)
        # Neither the record nor anything else captured carries argv,
        # environment, or config material.
        assert "/secret/inputs" not in _escaped_records(caplog)
        assert "--bed" not in _escaped_records(caplog)
        assert "--fam" not in _escaped_records(caplog)
        # The accepted handle stayed owned through the failure: it was
        # cancelled (gracefully) and an attempt to reap it was made.
        assert invoker.cancel_calls == {SINGLE_STEP_KEY: [False]}
        assert SINGLE_STEP_KEY in invoker.result_calls
        # Repeated waits re-observe the same retained failure.
        with pytest.raises(RuntimeError, match="polling infrastructure failed"):
            running.poll_for_completion(timeout=10.0, poll_interval=0.02)

    def test_synchronous_execute_failure_emits_no_background_failure(
        self, caplog, tmp_path
    ):
        caplog.set_level(logging.INFO)
        invoker = _ScriptedInvoker(
            TOOL_SUCCEEDED, submit_error=RuntimeError("submission infrastructure error")
        )
        with pytest.raises(RuntimeError, match="submission infrastructure failed"):
            _run_convert(tmp_path, invoker=invoker)
        records = _records(caplog, EXECUTORS_LOGGER)
        # Synchronous execute() still emits its start event, but a caller-side
        # raise is never misreported as a background failure.
        assert [r.event for r in records if r.event == "tool_execution_started"]
        assert [r for r in records if r.event == "tool_execution_failed"] == []
