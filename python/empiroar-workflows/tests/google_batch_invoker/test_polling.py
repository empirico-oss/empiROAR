"""GcpBatchInvoker polling, evidence, and persistence tests.

The explicit per-state GCP mapping (including unspecified and synthetic
future states and GCP ``NotFound`` handling), terminal result construction
with bounded sanitized failure evidence, cached terminal result identity,
Cloud Logging / GCS prefix log projections, and JSON-backed run persistence
and reopen coverage. Every test patches the module-level client factory
seam (usually via ``_make_invoker``), so no test resolves Application
Default Credentials or reaches the network.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from empiroar.workflows.context import create_tool_execution_state
from empiroar.workflows.invokers.gcp.constants import (
    GCP_BATCH_ANOMALOUS_CANCELLATION_ERROR_TYPE,
    GCP_BATCH_JOB_FAILED_ERROR_TYPE,
    GCP_BATCH_JOB_NOT_FOUND_ERROR_TYPE,
    GCP_BATCH_MAX_ERROR_MESSAGE_CHARS,
)
from empiroar.workflows.model import (
    InvocationStatus,
    PlannedStep,
    ToolExecutionPlan,
)
from empiroar.workflows.state import (
    JsonRunStateBackend,
    JsonRunStateReader,
    normalize_location,
)
from google.api_core.exceptions import NotFound
from google.cloud.batch_v1.types import JobStatus

from .support import (
    RUN_ID,
    UPDATE_TIME,
    FakeJob,
    RecordingFactory,
    _cloud_url,
    _command,
    _context,
    _expected_full_name,
    _make_invoker,
    _poll,
    _script_state,
    _submit,
)


class TestPollingStateMapping:
    """Every known GCP Batch state maps explicitly and is covered row by row."""

    @pytest.mark.parametrize(
        "state",
        [
            JobStatus.State.QUEUED,
            JobStatus.State.SCHEDULED,
            JobStatus.State.CANCELLATION_IN_PROGRESS,
            JobStatus.State.DELETION_IN_PROGRESS,
        ],
        ids=["queued", "scheduled", "cancellation-in-progress", "deletion-in-progress"],
    )
    def test_pending_and_progress_states_keep_the_job_submitted(
        self, monkeypatch: pytest.MonkeyPatch, state: Any
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _script_state(factory, state)

        assert invoker.poll(handle) is InvocationStatus.SUBMITTED
        assert invoker.result(handle) is None
        assert factory.client.get_job_calls == 1
        assert factory.client.get_job_names == [handle.short_job_name]

        # No terminal evidence was cached, so the next poll queries again.
        assert invoker.poll(handle) is InvocationStatus.SUBMITTED
        assert factory.client.get_job_calls == 2

    def test_running_reports_running_without_terminal_evidence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _script_state(factory, JobStatus.State.RUNNING)

        assert invoker.poll(handle) is InvocationStatus.RUNNING
        assert invoker.result(handle) is None
        # Running observations are not terminal and are never cached.
        assert invoker.poll(handle) is InvocationStatus.RUNNING
        assert factory.client.get_job_calls == 2

    @pytest.mark.parametrize(
        "state",
        [JobStatus.State.STATE_UNSPECIFIED, 42],
        ids=["state-unspecified", "synthetic-future"],
    )
    def test_unrecognized_states_are_diagnosed_and_polled_again(
        self,
        monkeypatch: pytest.MonkeyPatch,
        state: Any,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _script_state(factory, state)

        with caplog.at_level(
            logging.WARNING, logger="empiroar.workflows.invokers.gcp.batch"
        ):
            assert invoker.poll(handle) is InvocationStatus.SUBMITTED
        assert handle.short_job_name in caplog.text
        assert invoker.result(handle) is None
        assert invoker.poll(handle) is InvocationStatus.SUBMITTED
        assert factory.client.get_job_calls == 2

    def test_succeeded_caches_immutable_success_evidence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _script_state(factory, JobStatus.State.SUCCEEDED, update_time=UPDATE_TIME)

        assert invoker.poll(handle) is InvocationStatus.SUCCEEDED
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.SUCCEEDED
        assert result.exit_code == 0
        assert result.termination_signal is None
        assert result.error is None
        assert result.backend_id == _expected_full_name()
        assert result.started_at is None
        assert result.finished_at is None
        assert result.updated_at == UPDATE_TIME
        assert result.stdout_location == _cloud_url()
        assert result.stderr_location == _cloud_url("ERROR")
        assert [call[1] for call in factory.client.url_calls] == ["DEFAULT", "ERROR"]

    def test_succeeded_without_update_time_leaves_update_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _script_state(factory, JobStatus.State.SUCCEEDED)  # no update_time attr

        assert invoker.poll(handle) is InvocationStatus.SUCCEEDED
        result = invoker.result(handle)
        assert result is not None
        assert result.updated_at is None
        assert result.finished_at is None
        assert result.started_at is None

    def test_failed_caches_typed_failure_evidence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _script_state(factory, JobStatus.State.FAILED, update_time=UPDATE_TIME)
        factory.client.failure_message = "quota exhausted in zone us-central1-a"

        assert invoker.poll(handle) is InvocationStatus.FAILED
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.FAILED
        assert result.exit_code is None
        assert result.termination_signal is None
        assert result.error is not None
        assert result.error.type_name == GCP_BATCH_JOB_FAILED_ERROR_TYPE
        assert result.error.message == "quota exhausted in zone us-central1-a"
        assert result.error.errno is None
        assert result.backend_id == _expected_full_name()
        assert result.started_at is None
        assert result.finished_at is None
        assert result.updated_at == UPDATE_TIME
        assert factory.client.failure_message_calls == 1

    @pytest.mark.parametrize(
        "attributed",
        [False, True],
        ids=["unattributed", "attributed"],
    )
    def test_cancelled_state_distinguishes_accepted_attribution(
        self, monkeypatch: pytest.MonkeyPatch, attributed: bool
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        if attributed:
            handle = handle.mark_cancel_requested()
        _script_state(factory, JobStatus.State.CANCELLED, update_time=UPDATE_TIME)

        if attributed:
            assert invoker.poll(handle) is InvocationStatus.CANCELLED
            result = invoker.result(handle)
            assert result is not None
            assert result.status is InvocationStatus.CANCELLED
            assert result.error is None
            assert result.exit_code is None
        else:
            # A CANCELLED job this handle never requested cancellation for is
            # an anomaly, never relabeled as an accepted cancellation.
            assert invoker.poll(handle) is InvocationStatus.UNKNOWN
            result = invoker.result(handle)
            assert result is not None
            assert result.status is InvocationStatus.UNKNOWN
            assert result.error is not None
            assert result.error.type_name == GCP_BATCH_ANOMALOUS_CANCELLATION_ERROR_TYPE
            assert handle.short_job_name in result.error.message
        assert result.backend_id == _expected_full_name()
        assert result.started_at is None
        assert result.finished_at is None
        assert result.updated_at == UPDATE_TIME


class TestMissingAndMalformedStatus:
    @pytest.mark.parametrize(
        "job",
        [
            None,
            FakeJob(_expected_full_name()),
            FakeJob(_expected_full_name(), state=None),
            FakeJob(_expected_full_name(), state="RUNNING"),
        ],
        ids=["job-is-none", "status-missing", "state-none", "state-string"],
    )
    def test_unreadable_status_is_diagnosed_and_kept_submitted(
        self,
        monkeypatch: pytest.MonkeyPatch,
        job: Any,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        factory.client.job_sequence = [job]

        with caplog.at_level(
            logging.WARNING, logger="empiroar.workflows.invokers.gcp.batch"
        ):
            assert invoker.poll(handle) is InvocationStatus.SUBMITTED
        assert handle.short_job_name in caplog.text
        assert invoker.result(handle) is None


class TestNotFoundEvidence:
    def test_gcp_not_found_caches_unknown_identity_and_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        factory.client.job_error = NotFound("job was deleted after acceptance")

        assert invoker.poll(handle) is InvocationStatus.UNKNOWN
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.UNKNOWN
        assert result.backend_id == _expected_full_name()
        assert result.exit_code is None
        assert result.termination_signal is None
        assert result.stdout_location is None
        assert result.stderr_location is None
        assert result.error is not None
        assert result.error.type_name == GCP_BATCH_JOB_NOT_FOUND_ERROR_TYPE
        assert result.error.message == "404 job was deleted after acceptance"
        assert factory.client.get_job_calls == 1
        # The cached unknown evidence ends polling: result() adds no calls.
        assert invoker.result(handle) is result
        assert factory.client.get_job_calls == 1

    def test_not_found_message_is_bounded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        factory.client.job_error = NotFound(
            "x" * (GCP_BATCH_MAX_ERROR_MESSAGE_CHARS + 5000)
        )

        assert invoker.poll(handle) is InvocationStatus.UNKNOWN
        result = invoker.result(handle)
        assert result is not None
        assert result.error is not None
        assert len(result.error.message) <= GCP_BATCH_MAX_ERROR_MESSAGE_CHARS
        assert result.error.message.endswith("…(truncated)")


class TestPollingErrorPropagation:
    @pytest.mark.parametrize(
        "error",
        [RuntimeError("transport reset"), PermissionError("not authorized")],
        ids=["unexpected-api-error", "permission"],
    )
    def test_unexpected_api_errors_propagate_uncached(
        self, monkeypatch: pytest.MonkeyPatch, error: BaseException
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        factory.client.job_error = error

        with pytest.raises(type(error)):
            invoker.poll(handle)
        assert factory.client.get_job_calls == 1
        assert invoker.result(handle) is None
        # An infrastructure error does not poison the handle: a later poll of
        # the same handle queries again and can still reach a terminal state.
        factory.client.job_error = None
        _script_state(factory, JobStatus.State.SUCCEEDED, update_time=UPDATE_TIME)
        assert invoker.poll(handle) is InvocationStatus.SUCCEEDED
        assert factory.client.get_job_calls == 2


class TestTerminalResultCaching:
    def test_terminal_result_identity_is_cached_without_further_api_calls(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _script_state(factory, JobStatus.State.FAILED, update_time=UPDATE_TIME)
        factory.client.failure_message = "boom"

        status, handle = _poll(invoker, handle)
        assert status is InvocationStatus.FAILED
        first = invoker.result(handle)
        assert first is not None
        assert invoker.result(handle) is first
        assert invoker.result(handle) is first
        assert invoker.poll(handle) is InvocationStatus.FAILED
        assert factory.client.get_job_calls == 1
        assert factory.client.failure_message_calls == 1
        assert len(factory.client.url_calls) == 2

    def test_result_never_polls_before_terminal_evidence(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _script_state(factory, JobStatus.State.QUEUED)

        assert invoker.result(handle) is None
        assert factory.client.get_job_calls == 0
        assert invoker.poll(handle) is InvocationStatus.SUBMITTED
        assert invoker.result(handle) is None
        assert factory.client.get_job_calls == 1


class TestLogLocationProjections:
    def test_cloud_logging_projects_console_urls_per_stream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _script_state(factory, JobStatus.State.FAILED, update_time=UPDATE_TIME)
        factory.client.failure_message = "boom"

        assert invoker.poll(handle) is InvocationStatus.FAILED
        result = invoker.result(handle)
        assert result is not None
        assert result.stdout_location == _cloud_url()
        assert result.stderr_location == _cloud_url("ERROR")
        assert [call[0].name for call in factory.client.url_calls] == [
            _expected_full_name(),
            _expected_full_name(),
        ]

    def test_logs_bucket_projects_one_gcs_prefix(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory, logs_bucket="analysis-logs/batch")
        handle = _submit(invoker)
        _script_state(factory, JobStatus.State.SUCCEEDED, update_time=UPDATE_TIME)

        assert invoker.poll(handle) is InvocationStatus.SUCCEEDED
        result = invoker.result(handle)
        short = handle.short_job_name
        assert result is not None
        assert result.stdout_location == f"gs://analysis-logs/batch/{short}/"
        assert result.stderr_location == f"gs://analysis-logs/batch/{short}/"
        # With a logs bucket, the PATH destination replaces Cloud Logging, so
        # no Cloud Logging URL helper is consulted.
        assert factory.client.url_calls == []

    def test_remote_log_locations_never_claim_a_local_step_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        local_step_dir = "/var/lib/empiroar/runs/state/logs/step"
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _script_state(factory, JobStatus.State.SUCCEEDED)
        assert invoker.poll(handle) is InvocationStatus.SUCCEEDED
        cloud_result = invoker.result(handle)
        assert cloud_result is not None
        assert cloud_result.stdout_location is not None
        assert local_step_dir not in cloud_result.stdout_location
        assert not cloud_result.stdout_location.startswith("/")
        assert cloud_result.stderr_location is not None
        assert not cloud_result.stderr_location.startswith("/")

        prefix_factory = RecordingFactory()
        prefix_invoker = _make_invoker(
            monkeypatch, prefix_factory, logs_bucket="bucket/logs"
        )
        prefix_handle = _submit(prefix_invoker)
        _script_state(prefix_factory, JobStatus.State.SUCCEEDED)
        assert prefix_invoker.poll(prefix_handle) is InvocationStatus.SUCCEEDED
        prefix_result = prefix_invoker.result(prefix_handle)
        assert prefix_result is not None
        assert prefix_result.stdout_location is not None
        assert not prefix_result.stdout_location.startswith("/")
        assert prefix_result.stderr_location is not None
        assert not prefix_result.stderr_location.startswith("/")


class TestBoundedFailureMessages:
    def test_failed_message_is_sanitized_and_bounded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _script_state(factory, JobStatus.State.FAILED, update_time=UPDATE_TIME)
        factory.client.failure_message = "boom\x00\x01" + "x" * 3000 + "\ntail"

        assert invoker.poll(handle) is InvocationStatus.FAILED
        result = invoker.result(handle)
        assert result is not None
        assert result.error is not None
        message = result.error.message
        assert "\x00" not in message
        assert "\x01" not in message
        assert message.startswith("boom")
        assert len(message) <= GCP_BATCH_MAX_ERROR_MESSAGE_CHARS
        assert message.endswith("…(truncated)")

    def test_short_failed_messages_pass_through_verbatim(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _script_state(factory, JobStatus.State.FAILED)
        factory.client.failure_message = "preempted"

        assert invoker.poll(handle) is InvocationStatus.FAILED
        result = invoker.result(handle)
        assert result is not None
        assert result.error is not None
        assert result.error.message == "preempted"


class TestJsonPersistenceReopen:
    def test_failed_run_reopens_with_config_identity_timestamps_and_errors(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory, environment={"A": "1"})
        plan = ToolExecutionPlan(
            run_id=RUN_ID,
            tool_name="gwas",
            output_path=str(tmp_path / "results"),
            provenance={"strategy": "gwas", "options": {"chroms_per_batch": 1}},
            invoker_type="GcpBatchInvoker",
            invoker_config=dict(invoker.to_config()),
            steps=(
                PlannedStep(
                    step_key="cell-1",
                    tool_config={"k": "v"},
                    command=_command("cell-1"),
                ),
            ),
        )
        context, recorder = create_tool_execution_state(
            plan=plan,
            state_backend=JsonRunStateBackend(str(tmp_path)),
        )
        handle = invoker.submit(_command("cell-1"), _context())
        recorder.mark_submitted("cell-1", backend_id=handle.backend_id)
        recorder.mark_running("cell-1")

        # A fixed historical UTC update_time: the batch job's resource-update
        # evidence legitimately precedes the locally recorded running
        # observation, and the terminal observation comes from the recorder
        # clock, never from the job's update_time.
        _script_state(factory, JobStatus.State.FAILED, update_time=UPDATE_TIME)
        factory.client.failure_message = "instance was preempted"
        assert invoker.poll(handle) is InvocationStatus.FAILED
        result = invoker.result(handle)
        assert result is not None
        recorder.record_result("cell-1", result)

        reopened = JsonRunStateReader(str(tmp_path / RUN_ID))
        snapshot = reopened.snapshot()
        step = reopened.get_step("cell-1")
        assert snapshot.plan.invoker_type == "GcpBatchInvoker"
        assert dict(snapshot.plan.invoker_config) == dict(invoker.to_config())
        assert step.status is InvocationStatus.FAILED
        assert step.backend_id == handle.backend_id
        assert step.backend_id == _expected_full_name()
        assert step.process_id is None
        assert step.failed_at is not None
        assert step.backend_updated_at == UPDATE_TIME
        assert step.backend_started_at is None
        assert step.backend_finished_at is None
        assert step.timestamp_semantics == "observation"
        assert step.exit_code is None
        assert step.duration_seconds is None
        assert step.error == result.error
        assert step.stdout_location == normalize_location(result.stdout_location)
        assert step.stderr_location == normalize_location(result.stderr_location)
