"""GcpBatchInvoker on-demand fallback and preemption-restart tests.

Spot-walk exhaustion, the on-demand fallback pass, landed placement, and
preemption restart through the invoker and the executor. Every test
patches the module-level client factory seam (usually via
``_make_invoker``), so no test resolves Application Default Credentials
or reaches the network.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import empiroar.workflows.executors as executors_module
import empiroar.workflows.invokers.gcp.batch_submit as batch_submit_module
import pytest
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.executors import _Executor
from empiroar.workflows.invokers.gcp.placement import DefaultPoolStrategy
from empiroar.workflows.invokers.gcp.constants import (
    GCP_BATCH_JOB_FAILED_ERROR_TYPE,
    GCP_BATCH_PLACEMENT_EXHAUSTED_ERROR_TYPE,
)
from empiroar.workflows.invokers.gcp.batch import (
    GcpBatchInvoker,
    GcpBatchPreemptionRestart,
)
from empiroar.workflows.model import InvocationStatus
from empiroar.workflows.state import InMemoryRunStateBackend
from gc_batch.constants import BatchProvisioningModel
from google.api_core.exceptions import RetryError, ServiceUnavailable
from google.auth.exceptions import DefaultCredentialsError
from google.cloud.batch_v1.types import JobStatus

from .support import (
    RUN_ID,
    FakeBatchClient,
    FakeJob,
    FakeStatusEvent,
    RecordingFactory,
    _MutableClock,
    _abandon_scheduled,
    _command,
    _context,
    _gwas_config,
    _make_invoker,
    _patch_first_index_rng,
    _spot_pool,
    _stage,
    _submit,
)


class TestOnDemandFallbackAndPasses:
    def _invoker(
        self,
        monkeypatch: pytest.MonkeyPatch,
        factory: RecordingFactory,
        clock: _MutableClock,
        *machines: str,
        **kwargs: Any,
    ) -> GcpBatchInvoker:
        _patch_first_index_rng(monkeypatch)
        options: dict[str, Any] = {
            "machine_type": _spot_pool(*machines) if machines else "n2-standard-8",
            "provisioning_model": "SPOT",
            "clock": clock,
            "sleeper": lambda _seconds: None,
        }
        options.update(kwargs)
        return _make_invoker(monkeypatch, factory, **options)

    @pytest.mark.parametrize("model", [None, "STANDARD"])
    def test_fallback_requires_a_spot_or_preemptible_model(
        self, monkeypatch: pytest.MonkeyPatch, model: str | None
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="fallback_to_on_demand"):
            _make_invoker(
                monkeypatch,
                RecordingFactory(),
                provisioning_model=model,
                fallback_to_on_demand=True,
            )

    def test_exhausted_spot_walk_tries_the_drawn_machine_on_demand_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = self._invoker(
            monkeypatch,
            factory,
            clock,
            "n2-standard-8",
            "n2-standard-4",
            fallback_to_on_demand=True,
        )
        handle = _submit(invoker)
        handle = _abandon_scheduled(invoker, factory, handle, clock)
        handle = _abandon_scheduled(invoker, factory, handle, clock)
        requests = factory.client.requests
        assert [r.config.machine_type for r in requests] == [
            "n2-standard-8",
            "n2-standard-4",
            "n2-standard-8",
        ]
        assert [r.config.provisioning_model for r in requests] == [
            BatchProvisioningModel.SPOT,
            BatchProvisioningModel.SPOT,
            BatchProvisioningModel.STANDARD,
        ]
        assert requests[2].command == requests[0].command
        assert requests[2].args == requests[0].args

    def test_on_demand_attempt_that_is_also_exhausted_fails_without_another_submit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory, clock, fallback_to_on_demand=True)
        handle = _submit(invoker)
        handle = _abandon_scheduled(invoker, factory, handle, clock)
        handle = _abandon_scheduled(invoker, factory, handle, clock)
        assert invoker.poll(handle) is InvocationStatus.FAILED
        result = invoker.result(handle)
        assert result is not None and result.error is not None
        assert result.error.type_name == GCP_BATCH_PLACEMENT_EXHAUSTED_ERROR_TYPE
        assert len(factory.client.requests) == 2

    def test_without_fallback_the_spot_walk_exhausts_as_before(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory, clock)
        handle = _submit(invoker)
        handle = _abandon_scheduled(invoker, factory, handle, clock)
        assert invoker.poll(handle) is InvocationStatus.FAILED
        assert len(factory.client.requests) == 1

    def test_passes_repeat_the_pool_before_the_on_demand_attempt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = self._invoker(
            monkeypatch,
            factory,
            clock,
            "n2-standard-8",
            "n2-standard-4",
            fallback_to_on_demand=True,
            max_walk_passes=2,
        )
        handle = _submit(invoker)
        for _ in range(4):
            handle = _abandon_scheduled(invoker, factory, handle, clock)
        requests = factory.client.requests
        assert [r.config.machine_type for r in requests] == [
            "n2-standard-8",
            "n2-standard-4",
            "n2-standard-8",
            "n2-standard-4",
            "n2-standard-8",
        ]
        assert [r.config.provisioning_model.value for r in requests] == [
            "SPOT",
            "SPOT",
            "SPOT",
            "SPOT",
            "STANDARD",
        ]

    def test_single_machine_walk_retries_when_passes_allow(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory, clock, max_walk_passes=3)
        handle = _submit(invoker)
        assert handle.recorded_backend_id is None
        for _ in range(3):
            handle = _abandon_scheduled(invoker, factory, handle, clock)
        assert len(factory.client.requests) == 3
        assert invoker.poll(handle) is InvocationStatus.FAILED

    def test_none_passes_keeps_retrying_until_a_job_lands(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory, clock, max_walk_passes=None)
        handle = _submit(invoker)
        for _ in range(7):
            handle = _abandon_scheduled(invoker, factory, handle, clock)
        assert len(factory.client.requests) == 8
        _stage(factory, handle.backend_id, JobStatus.State.RUNNING)
        assert invoker.poll(handle) is InvocationStatus.RUNNING

    @pytest.mark.parametrize("passes", [0, -1, True, 1.5, "2"])
    def test_invalid_pass_counts_are_rejected(
        self, monkeypatch: pytest.MonkeyPatch, passes: Any
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="max_walk_passes"):
            _make_invoker(monkeypatch, RecordingFactory(), max_walk_passes=passes)

    def test_fallback_with_unbounded_passes_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="max_walk_passes"):
            _make_invoker(
                monkeypatch,
                RecordingFactory(),
                provisioning_model="SPOT",
                fallback_to_on_demand=True,
                max_walk_passes=None,
            )


class TestLandedPlacement:
    def _pool_invoker(
        self,
        monkeypatch: pytest.MonkeyPatch,
        factory: RecordingFactory,
        clock: _MutableClock,
    ) -> GcpBatchInvoker:
        _patch_first_index_rng(monkeypatch)
        return _make_invoker(
            monkeypatch,
            factory,
            machine_type=_spot_pool("n2-standard-8", "n2-standard-4"),
            clock=clock,
            sleeper=lambda _seconds: None,
        )

    def test_unknown_step_and_pre_landing_return_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = self._pool_invoker(monkeypatch, factory, clock)
        assert invoker.landed_placement(RUN_ID, "cell-1") is None
        _submit(invoker)
        assert invoker.landed_placement(RUN_ID, "cell-1") is None
        assert invoker.landed_placement(RUN_ID, "other-step") is None

    def test_reports_the_last_landed_machine_command_and_metadata(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = self._pool_invoker(monkeypatch, factory, clock)
        handle = _submit(invoker)
        handle = _abandon_scheduled(invoker, factory, handle, clock)
        assert invoker.landed_placement(RUN_ID, "cell-1") is None
        _stage(factory, handle.backend_id, JobStatus.State.RUNNING)
        assert invoker.poll(handle) is InvocationStatus.RUNNING
        placed = invoker.landed_placement(RUN_ID, "cell-1")
        assert placed is not None
        assert placed.candidate.instance.machine_type == "n2-standard-4"
        assert placed.candidate.command.argv == _command().argv
        assert placed.job_name == handle.backend_id
        assert placed.provisioning_model is None
        assert placed.restart_count == 0

    def test_is_keyed_by_run_and_step(self, monkeypatch: pytest.MonkeyPatch) -> None:
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = self._pool_invoker(monkeypatch, factory, clock)
        other_run = "f" * 32
        first = _submit(invoker)
        second = _submit(invoker, context=_context(other_run))
        _stage(factory, first.backend_id, JobStatus.State.RUNNING)
        invoker.poll(first)
        assert invoker.landed_placement(RUN_ID, "cell-1") is not None
        assert invoker.landed_placement(other_run, "cell-1") is None
        assert second.backend_id != first.backend_id

    def test_remains_after_the_job_finishes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = self._pool_invoker(monkeypatch, factory, clock)
        handle = _submit(invoker)
        _stage(factory, handle.backend_id, JobStatus.State.SUCCEEDED)
        assert invoker.poll(handle) is InvocationStatus.SUCCEEDED
        placed = invoker.landed_placement(RUN_ID, "cell-1")
        assert placed is not None
        assert placed.candidate.instance.machine_type == "n2-standard-8"

    def test_a_job_failing_in_place_still_reports_its_machine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = self._pool_invoker(monkeypatch, factory, clock)
        handle = _submit(invoker)
        _stage(factory, handle.backend_id, JobStatus.State.FAILED)
        assert invoker.poll(handle) is InvocationStatus.FAILED
        placed = invoker.landed_placement(RUN_ID, "cell-1")
        assert placed is not None
        assert placed.candidate.instance.machine_type == "n2-standard-8"

    def test_reports_the_effective_provisioning_model_of_an_on_demand_landing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        _patch_first_index_rng(monkeypatch)
        invoker = _make_invoker(
            monkeypatch,
            factory,
            provisioning_model="SPOT",
            fallback_to_on_demand=True,
            clock=clock,
            sleeper=lambda _seconds: None,
        )
        handle = _submit(invoker)
        handle = _abandon_scheduled(invoker, factory, handle, clock)
        _stage(factory, handle.backend_id, JobStatus.State.RUNNING)
        invoker.poll(handle)
        placed = invoker.landed_placement(RUN_ID, "cell-1")
        assert placed is not None
        assert placed.provisioning_model == "STANDARD"


class TestPreemptionRestart:
    _PREEMPTED = (
        "Task state is updated from RUNNING to FAILED on zones/us-central1-a/"
        "instances/1 due to Spot Preemption with exit code 50001."
    )

    def _invoker(
        self,
        monkeypatch: pytest.MonkeyPatch,
        factory: RecordingFactory,
        **kwargs: Any,
    ) -> GcpBatchInvoker:
        options: dict[str, Any] = {
            "provisioning_model": "SPOT",
            "preemption_restart": GcpBatchPreemptionRestart(),
            "clock": _MutableClock(0.0),
            "sleeper": lambda _seconds: None,
        }
        options.update(kwargs)
        return _make_invoker(monkeypatch, factory, **options)

    def _land(self, invoker: GcpBatchInvoker, factory: RecordingFactory) -> Any:
        handle = _submit(invoker)
        _stage(factory, handle.backend_id, JobStatus.State.RUNNING)
        assert invoker.poll(handle) is InvocationStatus.RUNNING
        return handle

    def test_preempted_spot_job_is_restarted_on_demand(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory)
        handle = self._land(invoker, factory)
        first_job = handle.backend_id
        _stage(factory, first_job, JobStatus.State.FAILED, self._PREEMPTED)
        assert invoker.poll(handle) is InvocationStatus.SUBMITTED
        handle = handle.current()
        assert handle.backend_id != first_job
        assert invoker.result(handle) is None
        first, restarted = factory.client.requests
        assert first.config.provisioning_model is BatchProvisioningModel.SPOT
        assert restarted.config.provisioning_model is BatchProvisioningModel.STANDARD
        assert restarted.config.machine_type == first.config.machine_type
        assert (restarted.command, restarted.args) == (first.command, first.args)
        assert factory.client.cancel_calls == []
        placed = invoker.landed_placement(RUN_ID, "cell-1")
        assert placed is not None
        assert placed.job_name == handle.backend_id
        assert placed.restart_count == 1
        assert placed.candidate.provisioning_model == "STANDARD"

    def test_restarted_job_results_keep_the_identity_the_coordinator_recorded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory)
        handle = self._land(invoker, factory)
        first_job = handle.backend_id
        _stage(factory, handle.backend_id, JobStatus.State.FAILED, self._PREEMPTED)
        invoker.poll(handle)
        handle = handle.current()
        _stage(factory, handle.backend_id, JobStatus.State.RUNNING)
        assert invoker.poll(handle) is InvocationStatus.RUNNING
        _stage(factory, handle.backend_id, JobStatus.State.SUCCEEDED)
        assert invoker.poll(handle) is InvocationStatus.SUCCEEDED
        result = invoker.result(handle)
        assert result is not None
        assert result.backend_id == first_job
        assert handle.backend_id != first_job
        placed = invoker.landed_placement(RUN_ID, "cell-1")
        assert placed is not None
        assert placed.restart_count == 1
        assert placed.provisioning_model == "STANDARD"
        assert placed.job_name == handle.backend_id

    def test_exit_code_text_alone_triggers_a_restart(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory)
        handle = self._land(invoker, factory)
        _stage(
            factory,
            handle.backend_id,
            JobStatus.State.FAILED,
            "Task failed with exit code 50001",
        )
        assert invoker.poll(handle) is InvocationStatus.SUBMITTED

    def test_restart_does_not_depend_on_having_polled_running(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory)
        handle = _submit(invoker)
        _stage(factory, handle.backend_id, JobStatus.State.SCHEDULED)
        invoker.poll(handle)
        _stage(factory, handle.backend_id, JobStatus.State.FAILED, self._PREEMPTED)
        assert invoker.poll(handle) is InvocationStatus.SUBMITTED
        assert len(factory.client.requests) == 2

    @pytest.mark.parametrize(
        "events",
        [
            (),
            ("Task state is updated from RUNNING to FAILED with exit code 137",),
            ("Task state is updated from RUNNING to FAILED with exit code 1",),
        ],
        ids=["no-events", "oom-137", "user-error"],
    )
    def test_other_failures_are_not_restarted(
        self, monkeypatch: pytest.MonkeyPatch, events: tuple[str, ...]
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory)
        handle = self._land(invoker, factory)
        _stage(factory, handle.backend_id, JobStatus.State.FAILED, *events)
        assert invoker.poll(handle) is InvocationStatus.FAILED
        assert len(factory.client.requests) == 1

    def test_failure_is_not_cached_before_the_restart_decision(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory)
        handle = self._land(invoker, factory)
        _stage(factory, handle.backend_id, JobStatus.State.FAILED, self._PREEMPTED)
        invoker.poll(handle)
        assert handle.cached_result() is None
        assert handle.current().cached_result() is None

    def test_restart_limit_is_honored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(
            monkeypatch,
            factory,
            preemption_restart=GcpBatchPreemptionRestart(
                limit=2, provisioning_model="SPOT"
            ),
        )
        handle = self._land(invoker, factory)
        for expected in (InvocationStatus.SUBMITTED, InvocationStatus.SUBMITTED):
            _stage(factory, handle.backend_id, JobStatus.State.FAILED, self._PREEMPTED)
            assert invoker.poll(handle) is expected
            handle = handle.current()
        _stage(factory, handle.backend_id, JobStatus.State.FAILED, self._PREEMPTED)
        assert invoker.poll(handle) is InvocationStatus.FAILED
        assert len(factory.client.requests) == 3

    def test_a_restarted_on_demand_job_is_not_restarted_again(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(
            monkeypatch,
            factory,
            preemption_restart=GcpBatchPreemptionRestart(limit=5),
        )
        handle = self._land(invoker, factory)
        _stage(factory, handle.backend_id, JobStatus.State.FAILED, self._PREEMPTED)
        invoker.poll(handle)
        handle = handle.current()
        _stage(factory, handle.backend_id, JobStatus.State.FAILED, self._PREEMPTED)
        assert invoker.poll(handle) is InvocationStatus.FAILED
        assert len(factory.client.requests) == 2

    def test_a_job_that_landed_via_the_on_demand_fallback_is_not_restarted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = self._invoker(
            monkeypatch,
            factory,
            clock=clock,
            fallback_to_on_demand=True,
            preemption_restart=GcpBatchPreemptionRestart(limit=5),
        )
        handle = _submit(invoker)
        handle = _abandon_scheduled(invoker, factory, handle, clock)
        _stage(factory, handle.backend_id, JobStatus.State.RUNNING)
        assert invoker.poll(handle) is InvocationStatus.RUNNING
        _stage(factory, handle.backend_id, JobStatus.State.FAILED, self._PREEMPTED)
        assert invoker.poll(handle) is InvocationStatus.FAILED
        assert len(factory.client.requests) == 2

    def test_a_restart_submit_failure_reports_the_original_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory)
        handle = self._land(invoker, factory)
        _stage(factory, handle.backend_id, JobStatus.State.FAILED, self._PREEMPTED)
        factory.client.error = ServiceUnavailable("batch is down")
        assert invoker.poll(handle) is InvocationStatus.FAILED
        result = invoker.result(handle)
        assert result is not None and result.error is not None
        assert result.error.type_name == GCP_BATCH_JOB_FAILED_ERROR_TYPE
        placed = invoker.landed_placement(RUN_ID, "cell-1")
        assert placed is not None and placed.restart_count == 0

    def test_a_retry_error_on_restart_submit_reports_the_original_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory)
        handle = self._land(invoker, factory)
        _stage(factory, handle.backend_id, JobStatus.State.FAILED, self._PREEMPTED)
        factory.client.error = RetryError("deadline exceeded", None)
        assert invoker.poll(handle) is InvocationStatus.FAILED

    def test_auth_errors_on_restart_submit_still_propagate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory)
        handle = self._land(invoker, factory)
        _stage(factory, handle.backend_id, JobStatus.State.FAILED, self._PREEMPTED)
        factory.client.error = DefaultCredentialsError("no credentials")
        with pytest.raises(DefaultCredentialsError):
            invoker.poll(handle)

    def test_cancel_after_a_restart_targets_the_restarted_job(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory)
        handle = self._land(invoker, factory)
        preempted_job = handle.backend_id
        _stage(factory, preempted_job, JobStatus.State.FAILED, self._PREEMPTED)
        invoker.poll(handle)
        handle = handle.current()
        restarted_job = handle.backend_id
        assert restarted_job != preempted_job
        _stage(factory, restarted_job, JobStatus.State.CANCELLED)
        invoker.cancel(handle)
        assert factory.client.cancel_calls == [restarted_job]
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.CANCELLED

    def test_a_failure_after_an_accepted_cancellation_is_not_restarted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory)
        handle = self._land(invoker, factory)
        handle.mark_cancel_requested()
        _stage(factory, handle.backend_id, JobStatus.State.FAILED, self._PREEMPTED)
        assert invoker.poll(handle) is InvocationStatus.FAILED
        assert len(factory.client.requests) == 1

    def test_a_cancelled_job_is_reported_cancelled_without_a_restart(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory)
        handle = self._land(invoker, factory)
        _stage(factory, handle.backend_id, JobStatus.State.CANCELLED)
        invoker.cancel(handle)
        assert len(factory.client.requests) == 1
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.CANCELLED

    def test_unset_policy_leaves_preemption_as_a_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = self._invoker(monkeypatch, factory, preemption_restart=None)
        handle = self._land(invoker, factory)
        _stage(factory, handle.backend_id, JobStatus.State.FAILED, self._PREEMPTED)
        assert invoker.poll(handle) is InvocationStatus.FAILED

    @pytest.mark.parametrize("model", [None, "STANDARD"])
    def test_policy_requires_a_spot_or_preemptible_model(
        self, monkeypatch: pytest.MonkeyPatch, model: str | None
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="preemption_restart"):
            _make_invoker(
                monkeypatch,
                RecordingFactory(),
                provisioning_model=model,
                preemption_restart=GcpBatchPreemptionRestart(),
            )

    @pytest.mark.parametrize("limit", [0, -1])
    def test_limit_must_be_positive(self, limit: int) -> None:
        with pytest.raises(InvalidConfigurationError, match="limit"):
            GcpBatchPreemptionRestart(limit=limit)


class TestPreemptionRestartThroughExecutor:
    """The coordinator persists the restarted job's identity and result."""

    def test_restarted_step_succeeds_and_records_the_new_backend_id(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(executors_module, "_sleep", lambda _seconds: None)
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            provisioning_model="SPOT",
            preemption_restart=GcpBatchPreemptionRestart(),
        )
        config = _gwas_config(
            str(tmp_path / "out"),
            phenotype="trait",
            sample_path=str(tmp_path / "samples"),
        )
        stable = factory.client
        terminal_time = datetime.now(timezone.utc) + timedelta(minutes=5)
        preempted = "due to Spot Preemption with exit code 50001"
        scripts: dict[str, list[tuple[Any, tuple[str, ...]]]] = {}
        seen: dict[str, int] = {}

        def scripted_get_job(_self: FakeBatchClient, job_name: str) -> FakeJob:
            states = scripts.setdefault(
                job_name,
                (
                    [
                        (JobStatus.State.RUNNING, ()),
                        (JobStatus.State.FAILED, (preempted,)),
                    ]
                    if not scripts
                    else [
                        (JobStatus.State.RUNNING, ()),
                        (JobStatus.State.SUCCEEDED, ()),
                    ]
                ),
            )
            index = seen.get(job_name, 0)
            seen[job_name] = index + 1
            state, events = states[min(index, len(states) - 1)]
            return FakeJob(
                stable.jobs_by_name[job_name].name,
                state=state,
                status_events=[FakeStatusEvent(text) for text in events],
                update_time=terminal_time,
            )

        def stable_factory(_config: Any) -> FakeBatchClient:
            factory.calls += 1
            return stable

        monkeypatch.setattr(
            batch_submit_module, "_default_client_factory", stable_factory
        )
        monkeypatch.setattr(
            stable, "get_job", scripted_get_job.__get__(stable, FakeBatchClient)
        )
        executor = _Executor(
            invoker=invoker,
            state_backend=InMemoryRunStateBackend(),
            placement_strategy=DefaultPoolStrategy(),
        )
        run = executor.start(config, poll_interval_seconds=0.01)
        run.poll_for_completion(timeout=20.0, poll_interval=0.02)

        first, restarted = stable.requests
        assert restarted.config.provisioning_model is BatchProvisioningModel.STANDARD
        step = run.steps[0]
        assert step.status is InvocationStatus.SUCCEEDED
        first_full = (
            "projects/analysis-project/locations/us-central1/jobs/"
            f"empiroar-{first.job_name}-1780000000"
        )
        restarted_full = (
            "projects/analysis-project/locations/us-central1/jobs/"
            f"empiroar-{restarted.job_name}-1780000001"
        )
        # The coordinator persists one backend id per step, the one it saw
        # running first; the live job is only on the landed placement.
        assert step.backend_id == first_full
        placed = invoker.landed_placement(run.run_id, step.step_key)
        assert placed is not None
        assert placed.restart_count == 1
        assert placed.job_name == restarted_full
        assert placed.candidate.command == step.command
        assert first.command == restarted.command


def test_on_demand_fallback_carries_the_complete_gwas_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from empiroar.workflows.invokers.gcp.instance_selector import ResolvedInstance
    from empiroar.workflows.tools.gwas.sizing import GwasPhenotypeStrategy

    invoker = _make_invoker(
        monkeypatch,
        RecordingFactory(),
        provisioning_model="SPOT",
        fallback_to_on_demand=True,
    )
    phenotypes = ",".join(f"p{index}" for index in range(1, 9))
    command = _command(
        argv=(
            "empiroar",
            "gwas",
            "--phenotypes",
            phenotypes,
            "--target-chromosomes",
            "22",
        )
    )
    drawn = ResolvedInstance(
        machine_type="c4-highcpu-16", disk_type="pd-balanced", weight=1
    )
    strategy = GwasPhenotypeStrategy(phenotypes_per_core=1, min_phenotype_batch_size=1)
    first = strategy.candidates(command, (drawn,))[0]
    fallback = invoker._on_demand_candidate(first)
    assert fallback is not None
    assert fallback.provisioning_model == "STANDARD"
    argv = fallback.command.argv
    assert argv[argv.index("--phenotypes") + 1] == phenotypes
    assert fallback.metadata == {}
