"""GcpBatchInvoker placement-pool and walk tests.

Pool construction, zone-exhaustion walks, and the ordered ranker. Every
test patches the module-level client factory seam (usually via
``_make_invoker``), so no test resolves Application Default Credentials
or reaches the network.
"""

from __future__ import annotations

import logging
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import empiroar.workflows.executors as executors_module
import empiroar.workflows.invokers.gcp.batch_submit as batch_submit_module
import pytest
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.executors import _Executor
from empiroar.workflows.invokers.gcp.instance_selector import InstanceChoice
from empiroar.workflows.invokers.gcp.placement import DefaultPoolStrategy
from empiroar.workflows.invokers.gcp.constants import (
    GCP_BATCH_JOB_FAILED_ERROR_TYPE,
    GCP_BATCH_PLACEMENT_EXHAUSTED_ERROR_TYPE,
)
from empiroar.workflows.invokers.gcp.batch import (
    GcpBatchInvoker,
    GcpBatchPlacement,
)
from empiroar.workflows.model import InvocationStatus
from empiroar.workflows.state import InMemoryRunStateBackend
from google.cloud.batch_v1.types import JobStatus
from pydantic import ValidationError

from .support import (
    BASIC_KWARGS,
    RUN_ID,
    UPDATE_TIME,
    FakeBatchClient,
    FakeJob,
    FakeStatusEvent,
    RecordingFactory,
    ScriptedMonotonicClock,
    _MutableClock,
    _command,
    _context,
    _gwas_config,
    _make_invoker,
    _patch_advice_obtainability,
    _patch_first_index_rng,
    _placement,
    _poll,
    _stage,
    _submit,
    _wait_until_step_running,
)


class TestPlacementPoolAndWalk:
    def test_policy_off_is_one_create_job_for_gwas_wgr_and_convert(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        commands = (
            ("empiroar", "gwas", "--output", "gs://out/gwas"),
            ("empiroar", "wgr", "--output", "gs://out/wgr"),
            ("empiroar", "convert", "--output", "gs://out/roar"),
        )
        for argv in commands:
            factory = RecordingFactory()
            invoker = _make_invoker(monkeypatch, factory)
            handle = _submit(invoker, command=_command(argv=argv))
            assert len(factory.client.requests) == 1
            assert factory.client.requests[0].config.machine_type == "n2-standard-8"
            assert handle.recorded_backend_id == handle.backend_id

    def test_weighted_pool_draws_first_and_walks_on_zone_exhaustion(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.INFO)
        _patch_first_index_rng(monkeypatch)
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            machine_type=_placement(
                InstanceChoice(machine_type="n2-standard-8", weight=1),
                InstanceChoice(machine_type="n2-standard-4", weight=1),
            ),
            placement_grace_seconds=600,
            clock=clock,
            sleeper=lambda _seconds: None,
        )
        handle = _submit(invoker)
        assert handle.recorded_backend_id is None
        assert handle.backend_id is not None
        first_job = handle.backend_id
        first_short = first_job.split("/")[-1]
        factory.client.jobs_by_name[first_short] = FakeJob(
            first_job,
            state=JobStatus.State.SCHEDULED,
            status_events=[FakeStatusEvent("ZONE_RESOURCE_POOL_EXHAUSTED")],
        )
        status, handle = _poll(invoker, handle)
        assert status is InvocationStatus.SUBMITTED
        clock.value = 600.0
        status, handle = _poll(invoker, handle)
        assert status is InvocationStatus.SUBMITTED
        assert factory.client.cancel_calls == [first_job]
        assert not handle.was_cancel_requested()
        assert len(factory.client.requests) == 2
        assert factory.client.requests[0].config.machine_type == "n2-standard-8"
        assert factory.client.requests[1].config.machine_type == "n2-standard-4"
        assert factory.client.requests[0].command == factory.client.requests[1].command
        assert handle.backend_id != first_job
        second_job = handle.backend_id
        assert second_job is not None
        factory.client.jobs_by_name[second_job.split("/")[-1]] = FakeJob(
            second_job, state=JobStatus.State.RUNNING
        )
        status, handle = _poll(invoker, handle)
        assert status is InvocationStatus.RUNNING
        events = [
            record.__dict__.get("event")
            for record in caplog.records
            if record.__dict__.get("event")
            in {
                "placement_pool_ranked",
                "placement_attempt_started",
                "placement_attempt_abandoned",
                "placement_landed",
            }
        ]
        assert events == [
            "placement_pool_ranked",
            "placement_attempt_started",
            "placement_attempt_abandoned",
            "placement_attempt_started",
            "placement_landed",
        ]
        for record in caplog.records:
            if record.__dict__.get("event") in {
                "placement_pool_ranked",
                "placement_attempt_started",
                "placement_attempt_abandoned",
                "placement_landed",
            }:
                assert record.__dict__.get("run_id") == RUN_ID
                assert record.__dict__.get("step_key") == "cell-1"

    def test_running_during_cancel_keeps_the_job(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_first_index_rng(monkeypatch)
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            machine_type=_placement(
                InstanceChoice(machine_type="n2-standard-8", weight=1),
                InstanceChoice(machine_type="n2-standard-4", weight=1),
            ),
            clock=clock,
            sleeper=lambda _seconds: None,
        )
        handle = _submit(invoker)
        first_job = handle.backend_id
        assert first_job is not None
        factory.client.jobs_by_name[first_job.split("/")[-1]] = FakeJob(
            first_job,
            state=JobStatus.State.SCHEDULED,
            status_events=[FakeStatusEvent("RESOURCE_POOL_EXHAUSTED")],
        )
        _, handle = _poll(invoker, handle)
        clock.value = 600.0

        def cancel_and_promote(job_name: str) -> None:
            factory.client.cancel_calls.append(job_name)
            factory.client.jobs_by_name[job_name.split("/")[-1]] = FakeJob(
                job_name, state=JobStatus.State.RUNNING
            )

        factory.client.cancel_job = cancel_and_promote  # type: ignore[method-assign]
        status, handle = _poll(invoker, handle)
        assert status is InvocationStatus.RUNNING
        assert handle.backend_id == first_job
        assert len(factory.client.requests) == 1

    def test_mid_walk_failed_does_not_submit_the_next_machine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_first_index_rng(monkeypatch)
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            machine_type=_placement(
                InstanceChoice(machine_type="n2-standard-8", weight=1),
                InstanceChoice(machine_type="n2-standard-4", weight=1),
            ),
        )
        handle = _submit(invoker)
        first_job = handle.backend_id
        assert first_job is not None
        factory.client.failure_message = "instance was preempted"
        factory.client.jobs_by_name[first_job.split("/")[-1]] = FakeJob(
            first_job, state=JobStatus.State.FAILED, update_time=UPDATE_TIME
        )
        assert invoker.poll(handle) is InvocationStatus.FAILED
        assert len(factory.client.requests) == 1
        assert factory.client.cancel_calls == []
        result = invoker.result(handle)
        assert result is not None
        assert result.error is not None
        assert result.error.type_name == GCP_BATCH_JOB_FAILED_ERROR_TYPE
        assert result.error.type_name != GCP_BATCH_PLACEMENT_EXHAUSTED_ERROR_TYPE

    def test_abandon_reget_failed_does_not_walk(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_first_index_rng(monkeypatch)
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            machine_type=_placement(
                InstanceChoice(machine_type="n2-standard-8", weight=1),
                InstanceChoice(machine_type="n2-standard-4", weight=1),
            ),
            clock=clock,
            sleeper=lambda _seconds: None,
        )
        handle = _submit(invoker)
        first_job = handle.backend_id
        assert first_job is not None
        factory.client.jobs_by_name[first_job.split("/")[-1]] = FakeJob(
            first_job,
            state=JobStatus.State.SCHEDULED,
            status_events=[FakeStatusEvent("RESOURCE_POOL_EXHAUSTED")],
        )
        status, handle = _poll(invoker, handle)
        assert status is InvocationStatus.SUBMITTED
        clock.value = 600.0
        factory.client.failure_message = "instance was preempted"

        def cancel_and_fail(job_name: str) -> None:
            factory.client.cancel_calls.append(job_name)
            factory.client.jobs_by_name[job_name.split("/")[-1]] = FakeJob(
                job_name, state=JobStatus.State.FAILED, update_time=UPDATE_TIME
            )

        factory.client.cancel_job = cancel_and_fail  # type: ignore[method-assign]
        status, handle = _poll(invoker, handle)
        assert status is InvocationStatus.FAILED
        assert factory.client.cancel_calls == [first_job]
        assert len(factory.client.requests) == 1
        result = invoker.result(handle)
        assert result is not None
        assert result.error is not None
        assert result.error.type_name == GCP_BATCH_JOB_FAILED_ERROR_TYPE
        assert "no machine placed" not in result.error.message

    def test_exhaust_fails_and_names_every_attempt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_first_index_rng(monkeypatch)
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            machine_type=_placement(
                InstanceChoice(machine_type="n2-standard-8", weight=1),
                InstanceChoice(machine_type="n2-standard-4", weight=1),
            ),
            clock=clock,
            sleeper=lambda _seconds: None,
            placement_grace_seconds=10,
        )
        handle = _submit(invoker)

        attempts = []
        for _ in range(2):
            attempts.append(handle.backend_id)
            _stage(
                factory,
                handle.backend_id,
                JobStatus.State.SCHEDULED,
                "RESOURCE_POOL_EXHAUSTED",
            )
            invoker.poll(handle)
            clock.value += 10.0
            status, handle = _poll(invoker, handle)
        assert status is InvocationStatus.FAILED
        result = invoker.result(handle)
        assert result is not None
        assert result.error is not None
        assert result.error.type_name == GCP_BATCH_PLACEMENT_EXHAUSTED_ERROR_TYPE
        assert "n2-standard-8" in result.error.message
        assert "n2-standard-4" in result.error.message
        assert len(set(attempts)) == 2
        assert all(name and name in result.error.message for name in attempts)
        assert "cancelled" not in result.error.message.lower()
        assert not handle.was_cancel_requested()

    def test_spot_flag_rejects_non_spot_and_wrong_pool_size(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pool = (
            InstanceChoice(machine_type="n2-standard-8", weight=1),
            InstanceChoice(machine_type="n2-standard-4", weight=1),
        )
        with pytest.raises(InvalidConfigurationError, match="SPOT or PREEMPTIBLE"):
            _make_invoker(
                monkeypatch,
                RecordingFactory(),
                machine_type=_placement(*pool, use_spot_placement_score=True),
            )
        too_many = pool + tuple(
            InstanceChoice(machine_type=f"n2-standard-{n}", weight=1)
            for n in (2, 16, 32, 64)
        )
        with pytest.raises(InvalidConfigurationError, match="2 to 5"):
            _make_invoker(
                monkeypatch,
                RecordingFactory(),
                machine_type=_placement(*too_many, use_spot_placement_score=True),
                provisioning_model="SPOT",
            )

    def test_advice_failure_submits_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()

        def boom(machine_types: object) -> Mapping[str, float]:
            raise OSError("quota")

        _patch_advice_obtainability(monkeypatch, boom)
        invoker = _make_invoker(
            monkeypatch,
            factory,
            machine_type=_placement(
                InstanceChoice(machine_type="n2-standard-8", weight=1),
                InstanceChoice(machine_type="n2-standard-4", weight=1),
                use_spot_placement_score=True,
            ),
            provisioning_model="SPOT",
        )
        with pytest.raises(RuntimeError, match="advice failed"):
            _submit(invoker)
        assert factory.client.requests == []

    def test_zero_score_submits_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        factory = RecordingFactory()
        _patch_advice_obtainability(
            monkeypatch, {"n2-standard-8": 0.0, "n2-standard-4": 0.0}
        )
        invoker = _make_invoker(
            monkeypatch,
            factory,
            machine_type=_placement(
                InstanceChoice(machine_type="n2-standard-8", weight=1),
                InstanceChoice(machine_type="n2-standard-4", weight=1),
                use_spot_placement_score=True,
            ),
            provisioning_model="SPOT",
        )
        with pytest.raises(RuntimeError, match="zero obtainability"):
            _submit(invoker)
        assert factory.client.requests == []

    def test_pool_disk_mismatch_is_rejected_at_construction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="hyperdisk-balanced"):
            _make_invoker(
                monkeypatch,
                RecordingFactory(),
                machine_type=_placement(
                    InstanceChoice(
                        machine_type="n2-standard-8",
                        disk_type="hyperdisk-balanced",
                        weight=1,
                    ),
                ),
            )

    def test_legacy_custom_pool_member_accepts_persistent_disk(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        invoker = _make_invoker(
            monkeypatch,
            RecordingFactory(),
            machine_type=_placement(
                InstanceChoice(
                    machine_type="custom-8-32768", disk_type="pd-balanced", weight=1
                ),
            ),
        )
        stored = invoker.to_config()["instance_selector"]
        assert stored == [
            {
                "machine_type": "custom-8-32768",
                "disk_type": "pd-balanced",
                "weight": 1,
            }
        ]

    def test_empty_placement_pool_is_rejected(self) -> None:
        with pytest.raises(InvalidConfigurationError, match="at least one choice"):
            GcpBatchPlacement(instance_selector=())

    def test_placement_grace_zero_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(InvalidConfigurationError, match="placement_grace_seconds"):
            _make_invoker(monkeypatch, RecordingFactory(), placement_grace_seconds=0)

    def test_from_config_rejects_documents_missing_new_keys(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = dict(_make_invoker(monkeypatch, RecordingFactory()).to_config())
        config.pop("instance_selector")
        with pytest.raises(InvalidConfigurationError, match="missing required fields"):
            GcpBatchInvoker.from_config(config)

    def test_construction_does_not_import_google_cloud_compute(self) -> None:
        before = {
            name for name in sys.modules if name.startswith("google.cloud.compute")
        }
        GcpBatchInvoker(**BASIC_KWARGS)
        after = {
            name for name in sys.modules if name.startswith("google.cloud.compute")
        }
        assert after == before

    def test_one_candidate_records_backend_id_at_submit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        assert handle.recorded_backend_id == handle.backend_id
        assert handle.placement_progress_text() is None

    def test_multi_candidate_records_none_at_submit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_first_index_rng(monkeypatch)
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            machine_type=_placement(
                InstanceChoice(machine_type="n2-standard-8", weight=1),
                InstanceChoice(machine_type="n2-standard-4", weight=1),
            ),
        )
        handle = _submit(invoker)
        assert handle.recorded_backend_id is None
        assert handle.backend_id is not None
        assert (
            "placing attempt 1/2 on n2-standard-8" == handle.placement_progress_text()
        )

    def test_public_cancel_still_attributes_user_cancel(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        factory = RecordingFactory()
        clock = ScriptedMonotonicClock([0.0, 0.0, 0.1])
        invoker = _make_invoker(
            monkeypatch,
            factory,
            clock=clock,
            sleeper=lambda _seconds: None,
        )
        handle = _submit(invoker)
        factory.client.job_sequence = [
            FakeJob(handle.backend_id or "", state=JobStatus.State.CANCELLED)
        ]
        invoker.cancel(handle)
        result = invoker.result(handle)
        assert result is not None
        assert result.status is InvocationStatus.CANCELLED
        assert handle.current().was_cancel_requested()

    def test_poll_of_stale_view_raises_and_current_sees_the_new_job(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_first_index_rng(monkeypatch)
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            machine_type=_placement(
                InstanceChoice(machine_type="n2-standard-8", weight=1),
                InstanceChoice(machine_type="n2-standard-4", weight=1),
            ),
            clock=clock,
            sleeper=lambda _seconds: None,
        )
        stale = _submit(invoker)
        first_job = stale.backend_id
        assert first_job is not None
        factory.client.jobs_by_name[first_job.split("/")[-1]] = FakeJob(
            first_job,
            state=JobStatus.State.SCHEDULED,
            status_events=[FakeStatusEvent("RESOURCE_POOL_EXHAUSTED")],
        )
        assert invoker.poll(stale) is InvocationStatus.SUBMITTED
        clock.value = 600.0
        assert invoker.poll(stale) is InvocationStatus.SUBMITTED
        current = stale.current()
        assert current is not stale
        assert current.backend_id != first_job
        with pytest.raises(ValueError, match="stale"):
            invoker.poll(stale)
        factory.client.jobs_by_name[current.backend_id.split("/")[-1]] = FakeJob(
            current.backend_id or "", state=JobStatus.State.RUNNING
        )
        assert invoker.poll(current) is InvocationStatus.RUNNING

    def test_coordinator_writes_landed_job_on_mark_running(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(executors_module, "_sleep", lambda _seconds: None)
        _patch_first_index_rng(monkeypatch)
        clock = _MutableClock(0.0)
        factory = RecordingFactory()
        invoker = _make_invoker(
            monkeypatch,
            factory,
            machine_type=_placement(
                InstanceChoice(machine_type="n2-standard-8", weight=1),
                InstanceChoice(machine_type="n2-standard-4", weight=1),
            ),
            clock=clock,
            sleeper=lambda _seconds: None,
            placement_grace_seconds=1,
        )
        config = _gwas_config(
            str(tmp_path / "out"), phenotype="trait", sample_path=str(tmp_path / "s")
        )
        polls = {"n": 0}
        running_observed = threading.Event()
        allow_success = threading.Event()
        stable = factory.client

        def scripted_get_job(_self: FakeBatchClient, job_name: str) -> FakeJob:
            client = stable
            full = client.jobs_by_name.get(job_name)
            name = full.name if full is not None else job_name
            # The first create is the abandoned attempt. Count every poll of
            # it before returning a cached answer, or the grace clock never
            # advances and the walk never publishes the second job.
            if len(client.requests) == 1:
                polls["n"] += 1
                if polls["n"] >= 2:
                    clock.value = 2.0
                if (
                    full is not None
                    and getattr(full, "status", None) is not None
                    and not allow_success.is_set()
                ):
                    return full
                job = FakeJob(
                    name,
                    state=JobStatus.State.SCHEDULED,
                    status_events=[FakeStatusEvent("RESOURCE_POOL_EXHAUSTED")],
                )
                client.jobs_by_name[job_name] = job
                return job
            running_observed.set()
            # A terminal stamp must follow the repository's queued_at, which
            # is wall-clock now. UPDATE_TIME is a fixed January stamp and
            # fails that check.
            terminal_time = datetime.now(timezone.utc) + timedelta(seconds=5)
            if not allow_success.is_set():
                job = FakeJob(
                    name, state=JobStatus.State.RUNNING, update_time=terminal_time
                )
            else:
                job = FakeJob(
                    name, state=JobStatus.State.SUCCEEDED, update_time=terminal_time
                )
            client.jobs_by_name[job_name] = job
            return job

        # RecordingFactory replaces its client on every construction, and
        # assigning ``__call__`` on the instance does not change the call.
        # Submit happens inside the coordinator, so the module factory must
        # hand back the client this test already armed.
        def stable_factory(config: Any) -> FakeBatchClient:
            factory.calls += 1
            factory.configs.append(config)
            return stable

        monkeypatch.setattr(
            batch_submit_module, "_default_client_factory", stable_factory
        )
        monkeypatch.setattr(
            stable, "get_job", scripted_get_job.__get__(stable, FakeBatchClient)
        )
        state_backend = InMemoryRunStateBackend()
        executor = _Executor(
            invoker=invoker,
            state_backend=state_backend,
            placement_strategy=DefaultPoolStrategy(),
        )
        run = executor.start(config, poll_interval_seconds=0.01)
        assert running_observed.wait(timeout=10.0)
        _wait_until_step_running(run)
        assert len(factory.client.requests) == 2
        second_full = (
            "projects/analysis-project/locations/us-central1/jobs/"
            f"empiroar-{factory.client.requests[1].job_name}-1780000001"
        )
        assert run.steps[0].backend_id == second_full
        allow_success.set()
        run.poll_for_completion(timeout=10.0, poll_interval=0.02)
        assert run.steps[0].backend_id == second_full
        assert factory.client.requests[1].config.machine_type == "n2-standard-4"

    def test_one_candidate_mark_running_echoes_submit_backend_id(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(executors_module, "_sleep", lambda _seconds: None)
        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        config = _gwas_config(
            str(tmp_path / "out-one"),
            phenotype="trait",
            sample_path=str(tmp_path / "s-one"),
        )
        running_observed = threading.Event()
        allow_success = threading.Event()
        stable = factory.client

        def scripted_get_job(_self: FakeBatchClient, job_name: str) -> FakeJob:
            client = stable
            full = client.jobs_by_name.get(job_name)
            name = full.name if full is not None else job_name
            if (
                full is not None
                and getattr(full, "status", None) is not None
                and not allow_success.is_set()
            ):
                return full
            running_observed.set()
            # A terminal stamp must follow the repository's queued_at, which
            # is wall-clock now. UPDATE_TIME is a fixed January stamp and
            # fails that check.
            terminal_time = datetime.now(timezone.utc) + timedelta(seconds=5)
            if not allow_success.is_set():
                job = FakeJob(
                    name, state=JobStatus.State.RUNNING, update_time=terminal_time
                )
            else:
                job = FakeJob(
                    name, state=JobStatus.State.SUCCEEDED, update_time=terminal_time
                )
            client.jobs_by_name[job_name] = job
            return job

        # RecordingFactory replaces its client on every construction, and
        # assigning ``__call__`` on the instance does not change the call.
        # The module factory must hand back the client this test armed.
        def stable_factory(config: Any) -> FakeBatchClient:
            factory.calls += 1
            factory.configs.append(config)
            return stable

        monkeypatch.setattr(
            batch_submit_module, "_default_client_factory", stable_factory
        )
        monkeypatch.setattr(
            stable, "get_job", scripted_get_job.__get__(stable, FakeBatchClient)
        )
        state_backend = InMemoryRunStateBackend()
        executor = _Executor(
            invoker=invoker,
            state_backend=state_backend,
            placement_strategy=DefaultPoolStrategy(),
        )
        run = executor.start(config, poll_interval_seconds=0.01)
        assert running_observed.wait(timeout=10.0)
        _wait_until_step_running(run)
        assert len(factory.client.requests) == 1
        landed = (
            "projects/analysis-project/locations/us-central1/jobs/"
            f"empiroar-{factory.client.requests[0].job_name}-1780000000"
        )
        assert run.steps[0].backend_id == landed
        allow_success.set()
        run.poll_for_completion(timeout=10.0, poll_interval=0.02)
        assert run.steps[0].backend_id == landed


class TestOrderedRankerPlacement:
    def _pool(self, **kwargs: Any) -> GcpBatchPlacement:
        return _placement(
            InstanceChoice(machine_type="n2-standard-4", weight=1),
            InstanceChoice(machine_type="n2-standard-8", weight=50),
            InstanceChoice(machine_type="n2-standard-16", weight=1),
            **kwargs,
        )

    def test_ordered_ranker_submits_the_first_configured_machine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for _ in range(10):
            factory = RecordingFactory()
            invoker = _make_invoker(
                monkeypatch, factory, machine_type=self._pool(ranker="ordered")
            )
            ranked = invoker.rank_pool(_command(), _context())
            assert [item.machine_type for item in ranked] == [
                "n2-standard-4",
                "n2-standard-8",
                "n2-standard-16",
            ]

    def test_ordered_with_spot_placement_score_is_rejected(self) -> None:
        with pytest.raises(InvalidConfigurationError, match="ordered"):
            self._pool(ranker="ordered", use_spot_placement_score=True)

    def test_unknown_ranker_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            self._pool(ranker="random")
