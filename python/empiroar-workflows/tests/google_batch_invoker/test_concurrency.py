"""Shared GCP batch client concurrency tests.

One invoker serializes client operations across submit, poll, and cancel,
and one session composes two configs over that shared client. Every test
patches the module-level client factory seam (usually via
``_make_invoker``), so no test resolves Application Default Credentials
or reaches the network.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import empiroar.workflows.invokers.gcp.batch_poll as batch_poll_module
import empiroar.workflows.invokers.gcp.batch_submit as batch_submit_module
import pytest
from empiroar.workflows.invokers.gcp.constants import (
    DEFAULT_POLL_INTERVAL_SECONDS,
    GCP_BATCH_JOB_FAILED_ERROR_TYPE,
)
from empiroar.workflows.model import InvocationStatus, ToolRunStatus
from empiroar.workflows.session import SessionContext
from empiroar.workflows.state import JsonRunStateBackend
from google.cloud.batch_v1.types import JobStatus

from .support import (
    UPDATE_TIME,
    FakeJob,
    RecordingFactory,
    ThreadSafeRecordingFactory,
    _command,
    _context,
    _full_name_for,
    _gwas_config,
    _make_invoker,
    _run_concurrently,
    _script_state,
    _submit,
)


class TestSharedClientConcurrency:
    """One shared GCP client driven by concurrent distinct-handle calls.

    The executor advances several steps at once through one invoker. These
    tests submit, poll, and cancel distinct handles from concurrent threads
    through one thread-safe fake and require exactly one client construction
    and serialized (never overlapping) client operations, with the invoker's
    serialization released around cancellation sleeps so one handle's wait
    never stalls another handle's calls.
    """

    def test_concurrent_client_calls_never_overlap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression: distinct-handle polls must not overlap in the client.

        The deterministic overlap window parks the first client call, so a
        second client call can only complete while the first is parked if the
        invoker fails to serialize client operations -- which is exactly the
        overlap this regression forbids.
        """
        factory = ThreadSafeRecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle_a = _submit(invoker, command=_command("cell-a"))
        handle_b = _submit(invoker, command=_command("cell-b"))

        class ContentionProbeLock:
            """Lock recording attempts before they block on mutual exclusion."""

            def __init__(self) -> None:
                self._lock = threading.Lock()
                self._condition = threading.Condition()
                self.attempts = 0
                self.acquisitions = 0
                self.finished_workers = 0

            def __enter__(self) -> None:
                with self._condition:
                    self.attempts += 1
                    self._condition.notify_all()
                self._lock.acquire()
                with self._condition:
                    self.acquisitions += 1
                    self._condition.notify_all()

            def __exit__(self, *_args: object) -> None:
                self._lock.release()

            def worker_finished(self) -> None:
                with self._condition:
                    self.finished_workers += 1
                    self._condition.notify_all()

            def wait_for_contention_or_completion(self) -> None:
                with self._condition:
                    observed = self._condition.wait_for(
                        lambda: self.attempts >= 2 or self.finished_workers == 2,
                        timeout=15.0,
                    )
                if not observed:
                    raise AssertionError(
                        "workers neither contended for the API lock nor completed"
                    )

        api_lock = ContentionProbeLock()
        invoker._api_lock = api_lock  # type: ignore[assignment]
        factory.client.job_sequences = {
            handle_a.short_job_name: [
                FakeJob(handle_a.backend_id, state=JobStatus.State.QUEUED)
            ],
            handle_b.short_job_name: [
                FakeJob(handle_b.backend_id, state=JobStatus.State.QUEUED)
            ],
        }
        factory.client.begin_overlap_window()

        statuses: dict[str, InvocationStatus | None] = {}

        def poll_worker(index: int) -> None:
            name, handle = ("a", handle_a) if index == 0 else ("b", handle_b)
            statuses[name] = invoker.poll(handle)

        barrier = threading.Barrier(3)
        errors: list[BaseException] = []

        def gated_poll(index: int) -> None:
            try:
                barrier.wait()
                poll_worker(index)
            except BaseException as error:
                errors.append(error)
            finally:
                api_lock.worker_finished()

        threads = [
            threading.Thread(target=gated_poll, args=(index,)) for index in range(2)
        ]
        for thread in threads:
            thread.start()
        barrier.wait()
        factory.client.await_coordinated_call()
        api_lock.wait_for_contention_or_completion()
        assert api_lock.attempts >= 2, (
            "the second worker completed without attempting the invoker API lock"
        )
        assert api_lock.acquisitions == 1, (
            "the second worker acquired the API lock while the first client call "
            "was parked"
        )
        assert factory.client.active_client_calls() == 1
        assert not factory.client.overlap_observed.is_set()
        factory.client.release_coordinated_call()
        for thread in threads:
            thread.join(timeout=15.0)
        assert not any(thread.is_alive() for thread in threads)

        assert errors == []
        assert statuses == {
            "a": InvocationStatus.SUBMITTED,
            "b": InvocationStatus.SUBMITTED,
        }
        assert not factory.client.overlap_observed.is_set(), (
            f"shared client calls overlapped {factory.client.overlap_count} "
            "time(s); every individual client operation must be serialized"
        )

    def test_api_lock_covers_only_direct_shared_client_calls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """State interpretation and result mutation happen outside the API lock."""

        class ObservableLock:
            def __init__(self) -> None:
                self._lock = threading.Lock()

            def __enter__(self) -> None:
                self._lock.acquire()

            def __exit__(self, *_args: object) -> None:
                self._lock.release()

            def locked(self) -> bool:
                return self._lock.locked()

        factory = RecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        handle = _submit(invoker)
        lock = ObservableLock()
        invoker._api_lock = lock  # type: ignore[assignment]
        _script_state(factory, JobStatus.State.FAILED, update_time=UPDATE_TIME)
        factory.client.failure_message = "boom"
        observations: list[tuple[str, bool]] = []

        original_get_job = factory.client.get_job
        original_failure = factory.client.get_failure_message
        original_url = factory.client.get_cloud_logging_url
        original_read_state = batch_submit_module._read_job_state
        original_terminal = batch_poll_module.terminal_result
        original_cache = type(handle).cache_result

        def get_job(job_name: str) -> Any:
            observations.append(("get_job", lock.locked()))
            return original_get_job(job_name)

        def failure_message(job: Any) -> str:
            observations.append(("get_failure_message", lock.locked()))
            return original_failure(job)

        def logging_url(job: Any, severity: str = "DEFAULT", **kwargs: Any) -> str:
            observations.append((f"logging_url:{severity}", lock.locked()))
            return original_url(job, severity=severity, **kwargs)

        def read_state(job: object) -> int | None:
            observations.append(("read_state", lock.locked()))
            return original_read_state(job)

        def terminal_result(*args: Any, **kwargs: Any) -> Any:
            observations.append(("terminal_result", lock.locked()))
            return original_terminal(*args, **kwargs)

        def cache_result(owned: Any, result: Any) -> None:
            observations.append(("cache_result", lock.locked()))
            original_cache(owned, result)

        monkeypatch.setattr(factory.client, "get_job", get_job)
        monkeypatch.setattr(factory.client, "get_failure_message", failure_message)
        monkeypatch.setattr(factory.client, "get_cloud_logging_url", logging_url)
        monkeypatch.setattr(batch_submit_module, "_read_job_state", read_state)
        monkeypatch.setattr(batch_poll_module, "terminal_result", terminal_result)
        monkeypatch.setattr(type(handle), "cache_result", cache_result)

        assert invoker.poll(handle) is InvocationStatus.FAILED
        assert observations == [
            ("get_job", True),
            ("read_state", False),
            ("terminal_result", False),
            ("logging_url:DEFAULT", True),
            ("logging_url:ERROR", True),
            ("get_failure_message", True),
            ("cache_result", False),
        ]

    def test_submit_poll_and_cancel_for_distinct_handles_share_one_client(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Concurrent distinct-handle lifecycle uses exactly one client.

        Four workers submit, then poll, then cancel four distinct handles
        through one invoker. Exactly one client is constructed for all of
        them; every submission produces its own request; every poll observes
        its own scripted job; and every cancellation reaches CANCELLED
        evidence for the right backend id -- with no overlapping client
        calls at any phase.
        """
        factory = ThreadSafeRecordingFactory()
        invoker = _make_invoker(
            monkeypatch, factory, clock=lambda: 100.0, sleeper=lambda _: None
        )
        handles: list[Any] = [None] * 4

        def submit_worker(index: int) -> None:
            handles[index] = invoker.submit(_command(f"cell-{index}"), _context())

        assert _run_concurrently(submit_worker, 4) == []
        assert all(handle is not None for handle in handles)
        assert factory.calls == 1
        assert len(factory.configs) == 1
        assert len(factory.client.requests) == 4
        assert len({handle.backend_id for handle in handles}) == 4

        for handle in handles:
            factory.client.job_sequences[handle.short_job_name] = [
                FakeJob(handle.backend_id, state=JobStatus.State.QUEUED)
            ]
        statuses: list[Any] = [None] * 4

        def poll_worker(index: int) -> None:
            statuses[index] = invoker.poll(handles[index])

        assert _run_concurrently(poll_worker, 4) == []
        assert statuses == [InvocationStatus.SUBMITTED] * 4

        for handle in handles:
            factory.client.job_sequences[handle.short_job_name] = [
                FakeJob(
                    handle.backend_id,
                    state=JobStatus.State.CANCELLATION_IN_PROGRESS,
                ),
                FakeJob(
                    handle.backend_id,
                    state=JobStatus.State.CANCELLED,
                    update_time=UPDATE_TIME,
                ),
            ]

        def cancel_worker(index: int) -> None:
            invoker.cancel(handles[index])

        assert _run_concurrently(cancel_worker, 4) == []
        expected_names = {handle.full_resource_name for handle in handles}
        assert set(factory.client.cancel_calls) == expected_names
        for handle in handles:
            assert handle.current().was_cancel_requested() is True
            result = invoker.result(handle)
            assert result is not None
            assert result.status is InvocationStatus.CANCELLED
            assert result.backend_id == handle.backend_id
        assert not factory.client.overlap_observed.is_set(), (
            f"shared client calls overlapped {factory.client.overlap_count} "
            "time(s); every individual client operation must be serialized"
        )

    def test_the_api_lock_is_never_held_across_cancellation_sleeps(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A sleeping cancellation must not stall another handle's poll.

        Handle A's cancel parks inside its first poll-interval sleep; while
        it sleeps, handle B's poll must complete immediately. A lock held
        across the sleep would leave B blocked until the sleep ends, so this
        test forces either prompt completion or a deterministic failure.
        """
        factory = ThreadSafeRecordingFactory()
        entered_sleep = threading.Event()
        continue_sleep = threading.Event()
        sleeps: list[float] = []

        def blocking_sleeper(seconds: float) -> None:
            sleeps.append(seconds)
            entered_sleep.set()
            continue_sleep.wait(timeout=30.0)

        invoker = _make_invoker(
            monkeypatch, factory, clock=lambda: 100.0, sleeper=blocking_sleeper
        )
        handle_a = _submit(invoker, command=_command("cell-a"))
        handle_b = _submit(invoker, command=_command("cell-b"))
        factory.client.job_sequences = {
            handle_a.short_job_name: [
                FakeJob(
                    handle_a.backend_id,
                    state=JobStatus.State.CANCELLATION_IN_PROGRESS,
                ),
                FakeJob(
                    handle_a.backend_id,
                    state=JobStatus.State.CANCELLED,
                    update_time=UPDATE_TIME,
                ),
            ],
            handle_b.short_job_name: [
                FakeJob(handle_b.backend_id, state=JobStatus.State.QUEUED)
            ],
        }

        errors: list[BaseException] = []

        def cancel_worker() -> None:
            try:
                invoker.cancel(handle_a)
            except BaseException as exc:  # surfaced by the errors assertion
                errors.append(exc)

        canceller = threading.Thread(target=cancel_worker)
        canceller.start()
        assert entered_sleep.wait(timeout=10.0) is True  # cancel reached a sleep

        poll_status: list[InvocationStatus | None] = [None]

        def poll_worker() -> None:
            poll_status[0] = invoker.poll(handle_b)

        poller = threading.Thread(target=poll_worker)
        poller.start()
        poller.join(timeout=10.0)
        assert not poller.is_alive(), (
            "a distinct handle's poll blocked while another handle's "
            "cancellation slept: the invoker API lock is held across "
            "cancellation sleeps"
        )
        assert poll_status[0] is InvocationStatus.SUBMITTED

        continue_sleep.set()
        canceller.join(timeout=10.0)
        assert not canceller.is_alive()
        assert errors == []
        assert sleeps == [DEFAULT_POLL_INTERVAL_SECONDS]
        assert factory.client.cancel_calls == [handle_a.full_resource_name]
        result = invoker.result(handle_a)
        assert result is not None
        assert result.status is InvocationStatus.CANCELLED


class TestSharedGCPSessionPath:
    """One session composes two configs over one shared GcpBatchInvoker.

    The closest public execution path for the google backend without
    credentials: the session installs one real
    :class:`GcpBatchInvoker` as its default invoker -- whose patched
    client factory returns a single thread-safe stand-in -- and two
    distinct configs run through the gwas handle concurrently from the
    public ``submit`` / ``poll_for_completion`` surface. The creation
    hold, armed before either run submits, parks each ``create_job``
    inside the invoker's serialized client window so the test scripts
    each job's own outcome deterministically while the other run provably
    sits at the backend boundary, then proves every handle, backend id,
    terminal result, and log projection stays attributed to the run that
    owns it.
    """

    def test_two_configs_isolate_handle_and_result_attribution(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        factory = ThreadSafeRecordingFactory()
        invoker = _make_invoker(monkeypatch, factory)
        ctx = SessionContext(state_backend=JsonRunStateBackend(str(tmp_path)))
        ctx.set_default_invoker(invoker)
        factory.client.arm_creation_hold()
        config_a = _gwas_config(
            "/data/out/gwas-a", phenotype="trait_a", sample_path="/data/a.samples"
        )
        config_b = _gwas_config(
            "/data/out/gwas-b", phenotype="trait_b", sample_path="/data/b.samples"
        )

        run_a = ctx.tools.gwas.submit(config_a, max_concurrency=1)
        run_b = ctx.tools.gwas.submit(config_b, max_concurrency=1)
        assert run_a.run_id != run_b.run_id

        # The first creation is parked with nothing accepted by the shared
        # client: its failure script is installed under its own label, and a
        # distinct failure message is attributed to it alone below.
        factory.client.await_creations(1)
        first_request = factory.client.parked_creations[0][0]
        assert len(factory.client.requests) == 0
        first_run_id = first_request.labels["empiroar-run-id"]
        failed_run = run_a if run_a.run_id == first_run_id else run_b
        succeeded_run = run_b if failed_run is run_a else run_a
        for run in (run_a, run_b):
            mid = run.get_status()
            assert mid["status"] == "queued"
            assert mid["step_counts"]["queued"] == 1
            assert mid["step_counts"]["submitted"] == 0
        first_full = _full_name_for(first_request)
        # Fixed historical update_time for both jobs: valid regardless of creation
        # order; terminal observations use the recorder clock.
        terminal_time = UPDATE_TIME
        factory.client.failure_message = "instance was preempted"
        factory.client.job_sequences[first_full.rsplit("/", 1)[-1]] = [
            FakeJob(
                first_full,
                state=JobStatus.State.FAILED,
                update_time=terminal_time,
            )
        ]
        factory.client.release_oldest_creation()

        # The second (other run's) creation parks next and is scripted to
        # succeed under the other run's own label.
        factory.client.await_creations(2)
        second_request = factory.client.parked_creations[1][0]
        assert second_request.labels["empiroar-run-id"] == succeeded_run.run_id
        second_full = _full_name_for(second_request)
        factory.client.job_sequences[second_full.rsplit("/", 1)[-1]] = [
            FakeJob(
                second_full,
                state=JobStatus.State.SUCCEEDED,
                update_time=terminal_time,
            )
        ]
        factory.client.release_oldest_creation()

        returned_a = run_a.poll_for_completion(timeout=30.0, poll_interval=0.02)
        returned_b = run_b.poll_for_completion(timeout=30.0, poll_interval=0.02)
        assert returned_a is run_a
        assert returned_b is run_b
        assert failed_run.status is ToolRunStatus.FAILED
        assert succeeded_run.status is ToolRunStatus.SUCCEEDED

        # Handle attribution: each run's single step carries the accepted
        # backend identity of its own job, and terminal results land only on
        # the run that owns them.
        failed_step = failed_run.steps[0]
        assert failed_step.status is InvocationStatus.FAILED
        assert failed_step.backend_id == first_full
        assert failed_run.run_id[:12] in failed_step.backend_id
        assert failed_step.exit_code is None
        assert failed_step.error is not None
        assert failed_step.error.type_name == GCP_BATCH_JOB_FAILED_ERROR_TYPE
        assert failed_step.error.message == "instance was preempted"

        succeeded_step = succeeded_run.steps[0]
        assert succeeded_step.status is InvocationStatus.SUCCEEDED
        assert succeeded_step.backend_id == second_full
        assert succeeded_run.run_id[:12] in succeeded_step.backend_id
        assert succeeded_step.exit_code == 0
        assert succeeded_step.error is None
        assert failed_step.backend_id != succeeded_step.backend_id

        # Exactly one shared client serviced both runs, one request per run
        # carrying that run's correlation label and name prefix, one get_job
        # per run against its own short name, and each run's two log
        # projections against its own job -- with no overlap and no
        # cancellation anywhere.
        assert factory.calls == 1
        assert len(factory.client.requests) == 2
        assert {
            request.labels["empiroar-run-id"] for request in factory.client.requests
        } == {
            run_a.run_id,
            run_b.run_id,
        }
        for request in factory.client.requests:
            assert request.job_name.startswith(request.labels["empiroar-run-id"][:12])
        assert sorted(factory.client.get_job_names) == sorted(
            [first_full.rsplit("/", 1)[-1], second_full.rsplit("/", 1)[-1]]
        )
        projected = [job.name for job, _severity in factory.client.url_calls]
        assert projected.count(first_full) == 2
        assert projected.count(second_full) == 2
        assert factory.client.cancel_calls == []
        assert not factory.client.overlap_observed.is_set()
        assert factory.client.overlap_count == 0

        # Each run persisted its own distinct plan into its own state dir.
        state_a = tmp_path / failed_run.run_id
        state_b = tmp_path / succeeded_run.run_id
        first_record = json.loads(
            (Path(state_a) / "run.json").read_text(encoding="utf-8")
        )
        second_record = json.loads(
            (Path(state_b) / "run.json").read_text(encoding="utf-8")
        )
        assert first_record["output_path"] == config_a.output
        assert second_record["output_path"] == config_b.output
        assert first_record["output_path"] != second_record["output_path"]
        assert first_record["steps"][0]["step_key"] == "gwas-00000"
        assert second_record["steps"][0]["step_key"] == "gwas-00000"
