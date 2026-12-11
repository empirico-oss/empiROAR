"""GcpBatchInvoker cancellation waiting tests.

Ownership plus the cached-terminal fast path, accepted ``cancel_job``
attribution, waiting through non-terminal states with the patched
monotonic clock and sleep seams, success/failure race preservation,
``CANCELLED`` recognition, GCP ``NotFound`` during the wait, bounded
timeout ``UNKNOWN`` evidence with the full backend identity, and explicit
``force`` semantics. Every test patches the module-level client factory
seam (usually via ``_make_invoker``), so no test resolves Application
Default Credentials or reaches the network.
"""

from __future__ import annotations

import logging

import pytest
from empiroar.workflows.invokers.gcp.constants import (
    GCP_BATCH_ANOMALOUS_CANCELLATION_ERROR_TYPE,
    GCP_BATCH_CANCELLATION_TIMEOUT_ERROR_TYPE,
    GCP_BATCH_JOB_FAILED_ERROR_TYPE,
    GCP_BATCH_JOB_NOT_FOUND_ERROR_TYPE,
    GCP_BATCH_MAX_ERROR_MESSAGE_CHARS,
)
from empiroar.workflows.invokers.gcp.batch import GcpBatchExecutionConfig
from empiroar.workflows.model import InvocationStatus
from google.api_core.exceptions import NotFound
from google.cloud.batch_v1.types import JobStatus

from .support import (
    UPDATE_TIME,
    FakeJob,
    RecordingFactory,
    ScriptedMonotonicClock,
    _expected_full_name,
    _make_invoker,
    _script_state,
    _submit,
)


class TestCancellationOwnership:
    """Foreign handles are refused before any cancellation API call."""

    def test_foreign_handles_are_rejected_before_any_cancellation_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        with pytest.raises(ValueError, match="owned"):
            invoker.cancel(object())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="owned"):
            invoker.cancel(object(), force=True)  # type: ignore[arg-type]
        assert factory.calls == 0
        assert factory.client.cancel_calls == []
        assert factory.client.get_job_calls == 0

    def test_handles_from_another_invoker_instance_are_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        own_factory = RecordingFactory()
        foreign_factory = RecordingFactory()
        # Own's handle is submitted (building own's client through the seam)
        # before the seam is re-pointed at the foreign factory.
        own = _make_invoker(monkeypatch, own_factory)
        handle = _submit(own)
        foreign = _make_invoker(monkeypatch, foreign_factory)
        with pytest.raises(ValueError, match="owned"):
            foreign.cancel(handle, force=True)
        assert foreign_factory.client.cancel_calls == []
        assert handle.was_cancel_requested() is False


class TestCancellationTerminalFastPath:
    def test_already_terminal_cancellation_performs_no_api_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _script_state(factory, JobStatus.State.SUCCEEDED, update_time=UPDATE_TIME)
        assert invoker.poll(handle) is InvocationStatus.SUCCEEDED
        terminal = invoker.result(handle)
        assert terminal is not None
        calls_before = factory.client.get_job_calls

        invoker.cancel(handle)
        invoker.cancel(handle, force=True)

        assert factory.client.get_job_calls == calls_before
        assert factory.client.cancel_calls == []
        assert invoker.result(handle) is terminal


class TestCancellationWaiting:
    """The synchronous cancellation algorithm: attribute, wait, or bound."""

    def test_cancellation_requests_the_full_name_then_waits_for_cancelled(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch, factory, clock=lambda: 100.0, sleeper=lambda _: None
        )
        handle = _submit(invoker)
        factory.client.job_sequence = [
            FakeJob(
                _expected_full_name(),
                state=JobStatus.State.CANCELLATION_IN_PROGRESS,
            ),
            FakeJob(
                _expected_full_name(),
                state=JobStatus.State.CANCELLATION_IN_PROGRESS,
            ),
            FakeJob(
                _expected_full_name(),
                state=JobStatus.State.CANCELLED,
                update_time=UPDATE_TIME,
            ),
        ]

        invoker.cancel(handle)

        assert factory.client.cancel_calls == [handle.full_resource_name]
        assert factory.client.get_job_names == [handle.short_job_name] * 3
        assert factory.client.get_job_calls == 3
        assert handle.current().was_cancel_requested() is True
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.CANCELLED
        assert result.backend_id == _expected_full_name()
        assert result.started_at is None
        assert result.finished_at is None
        assert result.updated_at == UPDATE_TIME
        assert result.error is None
        # Cached terminal evidence ends all later cancellation activity.
        invoker.cancel(handle, force=True)
        assert factory.client.cancel_calls == [handle.full_resource_name]
        assert factory.client.get_job_calls == 3

    def test_cancellation_waits_through_every_nonterminal_state(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch, factory, clock=lambda: 100.0, sleeper=lambda _: None
        )
        handle = _submit(invoker)
        factory.client.job_sequence = [
            FakeJob(_expected_full_name(), state=JobStatus.State.QUEUED),
            FakeJob(_expected_full_name(), state=JobStatus.State.SCHEDULED),
            FakeJob(_expected_full_name(), state=JobStatus.State.RUNNING),
            FakeJob(_expected_full_name(), state=JobStatus.State.DELETION_IN_PROGRESS),
            FakeJob(
                _expected_full_name(), state=JobStatus.State.CANCELLATION_IN_PROGRESS
            ),
            FakeJob(_expected_full_name(), state=42),
            FakeJob(
                _expected_full_name(),
                state=JobStatus.State.CANCELLED,
                update_time=UPDATE_TIME,
            ),
        ]

        with caplog.at_level(
            logging.WARNING, logger="empiroar.workflows.invokers.gcp.batch"
        ):
            invoker.cancel(handle)

        # Queued, scheduled, running, deletion progress, cancellation
        # progress, and the synthetic future state all waited; the unknown
        # value (42) produced one bounded diagnostic.
        assert factory.client.get_job_calls == 7
        assert "<unknown:42>" in caplog.text
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.CANCELLED
        assert result.backend_id == _expected_full_name()

    def test_success_racing_with_cancellation_is_preserved(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch, factory, clock=lambda: 100.0, sleeper=lambda _: None
        )
        handle = _submit(invoker)
        factory.client.job_sequence = [
            FakeJob(
                _expected_full_name(),
                state=JobStatus.State.SUCCEEDED,
                update_time=UPDATE_TIME,
            )
        ]

        invoker.cancel(handle)

        assert factory.client.cancel_calls == [handle.full_resource_name]
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.SUCCEEDED
        assert result.exit_code == 0
        assert result.error is None

    def test_failure_racing_with_cancellation_keeps_failed_evidence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch, factory, clock=lambda: 100.0, sleeper=lambda _: None
        )
        handle = _submit(invoker)
        factory.client.job_sequence = [
            FakeJob(
                _expected_full_name(),
                state=JobStatus.State.FAILED,
                update_time=UPDATE_TIME,
            )
        ]
        factory.client.failure_message = "unexpected: instance disk failed"

        invoker.cancel(handle)

        result = invoker.result(handle)
        assert result is not None
        # Completion won the race: ordinary failure is never relabelled as
        # cancellation even though the request was accepted.
        assert result.status is InvocationStatus.FAILED
        assert handle.current().was_cancel_requested() is True
        assert result.error is not None
        assert result.error.type_name == GCP_BATCH_JOB_FAILED_ERROR_TYPE
        assert result.backend_id == _expected_full_name()

    def test_rejected_cancel_request_never_sets_attribution(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch, factory, clock=lambda: 100.0, sleeper=lambda _: None
        )
        handle = _submit(invoker)
        factory.client.cancel_error = RuntimeError("quota exhausted")

        with pytest.raises(RuntimeError, match="quota"):
            invoker.cancel(handle)

        assert factory.client.cancel_calls == [handle.full_resource_name]
        assert handle.was_cancel_requested() is False
        assert invoker.result(handle) is None
        # A later CANCELLED observation is therefore an anomaly, not the
        # rejected request's doing.
        factory.client.cancel_error = None
        _script_state(factory, JobStatus.State.CANCELLED, update_time=UPDATE_TIME)
        assert invoker.poll(handle) is InvocationStatus.UNKNOWN
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.UNKNOWN
        assert result.error is not None
        assert result.error.type_name == GCP_BATCH_ANOMALOUS_CANCELLATION_ERROR_TYPE

    def test_not_found_during_cancellation_wait_caches_unknown_evidence(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch, factory, clock=lambda: 100.0, sleeper=lambda _: None
        )
        handle = _submit(invoker)
        factory.client.job_error = NotFound("job deleted after acceptance")

        invoker.cancel(handle)

        assert factory.client.cancel_calls == [handle.full_resource_name]
        assert factory.client.get_job_calls == 1
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.UNKNOWN
        assert result.backend_id == _expected_full_name()
        assert result.error is not None
        assert result.error.type_name == GCP_BATCH_JOB_NOT_FOUND_ERROR_TYPE

    def test_cancellation_timeout_caches_unknown_with_full_identity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        clock = ScriptedMonotonicClock([100.0, 100.0, 1000.0])
        sleeps: list[float] = []
        invoker = _make_invoker(
            monkeypatch,
            factory,
            execution_config=GcpBatchExecutionConfig(
                cancellation_timeout_seconds=5.0,
                poll_interval_seconds=0.5,
            ),
            clock=clock,
            sleeper=sleeps.append,
        )
        handle = _submit(invoker)
        factory.client.job_sequence = [
            FakeJob(
                _expected_full_name(), state=JobStatus.State.CANCELLATION_IN_PROGRESS
            )
        ]

        invoker.cancel(handle)

        assert factory.client.cancel_calls == [handle.full_resource_name]
        assert sleeps == []
        assert clock.calls == 3  # submission, deadline, deadline check
        assert factory.client.get_job_calls == 1
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.UNKNOWN
        assert result.backend_id == _expected_full_name()
        assert result.error is not None
        assert result.error.type_name == GCP_BATCH_CANCELLATION_TIMEOUT_ERROR_TYPE
        assert _expected_full_name() in result.error.message
        assert result.error.errno is None
        assert len(result.error.message) <= GCP_BATCH_MAX_ERROR_MESSAGE_CHARS
        # The cached unknown evidence makes every later operation a fast path.
        assert invoker.poll(handle) is InvocationStatus.UNKNOWN
        invoker.cancel(handle, force=True)
        assert factory.client.get_job_calls == 1
        assert factory.client.cancel_calls == [handle.full_resource_name]

    def test_second_graceful_cancel_waits_without_reissuing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch, factory, clock=lambda: 100.0, sleeper=lambda _: None
        )
        handle = _submit(invoker)
        factory.client.job_error = KeyboardInterrupt()

        with pytest.raises(KeyboardInterrupt):
            invoker.cancel(handle)
        assert factory.client.cancel_calls == [handle.full_resource_name]
        assert handle.current().was_cancel_requested() is True

        factory.client.job_error = None
        factory.client.job_sequence = [
            FakeJob(
                _expected_full_name(),
                state=JobStatus.State.CANCELLED,
                update_time=UPDATE_TIME,
            )
        ]
        invoker.cancel(handle)  # force defaults to False

        # The accepted request is not reissued; the wait simply continues.
        assert factory.client.cancel_calls == [handle.full_resource_name]
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.CANCELLED

    def test_poll_interval_larger_than_timeout_sleeps_only_until_deadline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        clock = ScriptedMonotonicClock([100.0, 100.0, 100.0, 105.0])
        sleeps: list[float] = []
        invoker = _make_invoker(
            monkeypatch,
            factory,
            execution_config=GcpBatchExecutionConfig(
                cancellation_timeout_seconds=5.0,
                poll_interval_seconds=30.0,
            ),
            clock=clock,
            sleeper=sleeps.append,
        )
        handle = _submit(invoker)
        factory.client.job_sequence = [
            FakeJob(_expected_full_name(), state=JobStatus.State.RUNNING)
        ]

        invoker.cancel(handle)

        assert sleeps == [5.0]
        assert factory.client.get_job_calls == 2
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.UNKNOWN

    def test_get_job_advancing_clock_past_deadline_times_out_without_sleep(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        factory = RecordingFactory()
        clock = ScriptedMonotonicClock([100.0, 100.0, 106.0])
        sleeps: list[float] = []
        invoker = _make_invoker(
            monkeypatch,
            factory,
            execution_config=GcpBatchExecutionConfig(
                cancellation_timeout_seconds=5.0,
                poll_interval_seconds=1.0,
            ),
            clock=clock,
            sleeper=sleeps.append,
        )
        handle = _submit(invoker)
        factory.client.job_sequence = [
            FakeJob(_expected_full_name(), state=JobStatus.State.RUNNING)
        ]

        invoker.cancel(handle)

        assert sleeps == []
        assert factory.client.get_job_calls == 1
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.UNKNOWN

    def test_force_reissues_an_accepted_cancellation_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch, factory, clock=lambda: 100.0, sleeper=lambda _: None
        )
        handle = _submit(invoker)
        factory.client.job_error = KeyboardInterrupt()

        with pytest.raises(KeyboardInterrupt):
            invoker.cancel(handle)
        assert factory.client.cancel_calls == [handle.full_resource_name]

        factory.client.job_error = None
        factory.client.job_sequence = [
            FakeJob(
                _expected_full_name(),
                state=JobStatus.State.CANCELLED,
                update_time=UPDATE_TIME,
            )
        ]
        invoker.cancel(handle, force=True)

        # force=True may reissue the accepted request -- and did -- but it
        # never promises stronger remote semantics than cancel_job itself.
        assert factory.client.cancel_calls == [
            handle.full_resource_name,
            handle.full_resource_name,
        ]
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.CANCELLED

    def test_forced_cancellation_timeout_stays_unknown_and_bounded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        clock = ScriptedMonotonicClock([100.0, 100.0, 1000.0])
        invoker = _make_invoker(
            monkeypatch,
            factory,
            execution_config=GcpBatchExecutionConfig(
                cancellation_timeout_seconds=5.0,
                poll_interval_seconds=0.5,
            ),
            clock=clock,
            sleeper=lambda _: None,
        )
        handle = _submit(invoker)
        factory.client.job_sequence = [
            FakeJob(
                _expected_full_name(), state=JobStatus.State.CANCELLATION_IN_PROGRESS
            )
        ]

        invoker.cancel(handle, force=True)

        assert factory.client.cancel_calls == [handle.full_resource_name]
        result = invoker.result(handle)
        assert result is not None
        # force=True skips no part of the deadline bound and can never turn a
        # timeout into CANCELLED evidence.
        assert result.status is InvocationStatus.UNKNOWN
        assert result.error is not None
        assert result.error.type_name == GCP_BATCH_CANCELLATION_TIMEOUT_ERROR_TYPE
        assert result.backend_id == _expected_full_name()
        # Even a forced re-request against cached evidence is a no-op.
        invoker.cancel(handle, force=True)
        assert factory.client.cancel_calls == [handle.full_resource_name]
        assert factory.client.get_job_calls == 1
