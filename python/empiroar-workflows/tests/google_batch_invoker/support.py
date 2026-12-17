"""Shared fakes and helpers for the GCP batch invoker tests.

Test modules must not import one another, so the stand-in client, the
recording factory, and the helpers every stage uses live here. This module
is not named ``test_*.py`` and defines no test, so pytest does not collect
it. Every test still patches the module-level client factory seam, so no
test resolves Application Default Credentials or reaches the network.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import empiroar.workflows.invokers.gcp.batch_submit as batch_submit_module
import empiroar.workflows.invokers.gcp.placement as placement_module
import empiroar.workflows.invokers.gcp.instance_selector as selector_module
import pytest
from empiroar.core import GwasConfig
from empiroar.workflows.invokers.gcp.instance_selector import InstanceChoice
from empiroar.workflows.invokers.gcp.batch import (
    GcpBatchInvoker,
    GcpBatchOverrides,
    GcpBatchPlacement,
)
from empiroar.workflows.model import (
    InvocationContext,
    InvocationStatus,
    ToolCommand,
)
from gc_batch import utils as gc_batch_utils
from google.cloud.batch_v1.types import JobStatus

RUN_ID = "0123456789abcdef0123456789abcdef"

#: The container image the default test invoker runs.
DOCKER_IMAGE = (
    "us-central1-docker.pkg.dev/analysis-project/empiroar-repo/"
    "empiroar:sha-0123456789abcdef"
)

#: The exact constructor arguments every default test invoker uses.
BASIC_KWARGS: dict[str, Any] = {
    "overrides": GcpBatchOverrides(
        project_id="analysis-project",
        docker_image=DOCKER_IMAGE,
    ),
    "region": "us-central1",
    "machine_type": "n2-standard-8",
}


def _overrides(**fields: Any) -> GcpBatchOverrides:
    """One overrides model carrying the default project and image."""
    values: dict[str, Any] = {
        "project_id": "analysis-project",
        "docker_image": DOCKER_IMAGE,
    }
    values.update(fields)
    return GcpBatchOverrides(**values)


#: Sentinel marking a ``FakeJob`` field as absent, not merely ``None``.
_ABSENT = object()


class FakeJob:
    """Stand-in for the GCP ``Job`` proto read back from ``get_job``.

    ``status`` and ``update_time`` are real attributes unless their value is
    the module ``_ABSENT`` sentinel, which lets tests exercise the missing-
    surface rows of the defensive state reader; ``state`` values may be real
    ``JobStatus.State`` members, synthetic future ints, or malformed values.
    """

    def __init__(
        self,
        name: str,
        *,
        state: Any = _ABSENT,
        update_time: Any = _ABSENT,
        uid: str = "job-uid-123",
        status_events: Any = _ABSENT,
    ) -> None:
        self.name = name
        if state is not _ABSENT:
            events = None if status_events is _ABSENT else status_events
            self.status = FakeJobStatus(state, status_events=events)
        if update_time is not _ABSENT:
            self.update_time = update_time
        self.uid = uid

    def to_json(self, indent: int = 2) -> str:
        """Return the JSON-compatible surface used by submission logging."""
        return json.dumps({"name": self.name, "uid": self.uid}, indent=indent)


class FakeStatusEvent:
    """Stand-in for one Batch ``status_events`` entry."""

    def __init__(self, description: str) -> None:
        self.description = description


class FakeJobStatus:
    """Stand-in for ``JobStatus``; ``state`` may be absent or malformed.

    ``_pb`` mirrors the proto-plus wrapper surface the placement walk reads:
    the raw repeated ``status_events`` field, safe to iterate set or unset.
    """

    def __init__(self, state: Any, status_events: Any = None) -> None:
        self.state = state
        self._pb = SimpleNamespace(
            status_events=[] if status_events is None else list(status_events)
        )


class FakeBatchClient:
    """Stand-in for the ``GCBatchClient`` recording every request.

    ``get_job`` consumes the scripted ``job_sequence`` (repeating its last
    entry once exhausted) and can raise a staged ``job_error`` -- including a
    GCP ``NotFound``, whose handling is connived by the adapter. The
    failure-message and Cloud Logging URL helpers count their calls so tests
    can prove terminal evidence is computed once and cached. ``cancel_job``
    records every full resource name it receives and can raise a staged
    ``cancel_error`` so rejection paths leave no cancellation attribution.
    """

    def __init__(self) -> None:
        self.requests: list[Any] = []
        self.error: BaseException | None = None
        self.empty_name = False
        self.get_job_calls = 0
        self.get_job_names: list[str] = []
        self.job_sequence: list[Any] = []
        self.job_error: BaseException | None = None
        self.cancel_calls: list[str] = []
        self.cancel_error: BaseException | None = None
        self.failure_message: str | None = None
        self.failure_message_calls = 0
        self.url_calls: list[tuple[Any, str]] = []
        self.jobs_by_name: dict[str, Any] = {}
        self._create_count = 0

    def create_job(self, request: Any) -> FakeJob:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        if self.empty_name:
            return FakeJob("")
        self._create_count = getattr(self, "_create_count", 0) + 1
        suffix = 1780000000 + self._create_count - 1
        created = FakeJob(
            "projects/analysis-project/locations/us-central1/jobs/"
            f"empiroar-{request.job_name}-{suffix}"
        )
        self.jobs_by_name[created.name.split("/")[-1]] = created
        return created

    def cancel_job(self, job_name: str) -> None:
        self.cancel_calls.append(job_name)
        if self.cancel_error is not None:
            raise self.cancel_error

    def get_job(self, job_name: str) -> Any:
        self.get_job_calls += 1
        self.get_job_names.append(job_name)
        if self.job_error is not None:
            raise self.job_error
        if job_name in self.jobs_by_name and not self.job_sequence:
            return self.jobs_by_name[job_name]
        if self.get_job_calls <= len(self.job_sequence):
            return self.job_sequence[self.get_job_calls - 1]
        if self.job_sequence:
            return self.job_sequence[-1]
        if job_name in self.jobs_by_name:
            return self.jobs_by_name[job_name]
        raise AssertionError(f"no scripted job for {job_name!r}")

    def get_failure_message(self, job: Any) -> str:
        self.failure_message_calls += 1
        if self.failure_message is not None:
            return self.failure_message
        return f"Job failed with state: {job.status.state.name}"

    def get_cloud_logging_url(
        self,
        job: Any,
        severity: str = "DEFAULT",
        agent_logs: bool = False,
        custom_label_filters: dict[str, str] | None = None,
    ) -> str:
        self.url_calls.append((job, severity))
        return (
            "https://console.cloud.google.com/logs/query?project=analysis-project"
            f"&severity={severity}"
        )


class RecordingFactory:
    """Injected client factory recording construction and its config.

    ``calls`` counts factory invocations (i.e. real ``GCBatchClient``
    construction attempts); ``client`` always holds the most recently created
    stand-in so tests can inspect requests without None-narrowing. Presets
    apply to every future client so failures can be staged before submission.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.client = FakeBatchClient()
        self.configs: list[Any] = []
        self.preset_error: BaseException | None = None
        self.empty_name = False

    def __call__(self, config: Any) -> FakeBatchClient:
        self.calls += 1
        self.configs.append(config)
        self.client = FakeBatchClient()
        self.client.error = self.preset_error
        self.client.empty_name = self.empty_name
        return self.client


def _make_invoker(
    monkeypatch: pytest.MonkeyPatch,
    factory: RecordingFactory,
    **overrides: Any,
) -> GcpBatchInvoker:
    """Build one default test invoker with the module-level seams patched.

    ``_default_client_factory`` is always patched to the recording factory,
    so no test resolves Application Default Credentials or reaches the
    network. The remaining overrides map onto the defining module's private
    seams the same way: ``account_resolver`` patches ``_current_account``,
    ``project_resolver`` patches ``_gcloud_project``, ``region_resolver``
    patches both region detectors (defaulting to ``None`` to avoid ambient
    lookups), ``clock`` patches ``_monotonic`` on the submit module and the
    placement walk, and ``sleeper`` patches ``_sleep``. Every patch is
    undone automatically when the test's ``monkeypatch`` fixture is torn
    down.
    """
    monkeypatch.setattr(batch_submit_module, "_default_client_factory", factory)
    resolver = overrides.pop("account_resolver", None)
    if resolver is not None:
        monkeypatch.setattr(batch_submit_module, "_current_account", resolver)
    resolver = overrides.pop("project_resolver", None)
    if resolver is not None:
        monkeypatch.setattr(batch_submit_module, "_gcloud_project", resolver)
    region_resolver = overrides.pop("region_resolver", lambda: None)
    monkeypatch.setattr(batch_submit_module, "_get_gcloud_region", region_resolver)
    monkeypatch.setattr(gc_batch_utils, "get_current_region", region_resolver)
    clock = overrides.pop("clock", None)
    if clock is not None:
        monkeypatch.setattr(batch_submit_module, "_monotonic", clock)
        monkeypatch.setattr(placement_module, "_monotonic", clock)
    sleeper = overrides.pop("sleeper", None)
    if sleeper is not None:
        monkeypatch.setattr(batch_submit_module, "_sleep", sleeper)
    kwargs = dict(BASIC_KWARGS)
    kwargs.update(overrides)
    return GcpBatchInvoker(**kwargs)


def _placement(
    *choices: InstanceChoice,
    use_spot_placement_score: bool = False,
    spot_placement_algorithm: str = "max",
    ranker: str = "weighted",
) -> GcpBatchPlacement:
    return GcpBatchPlacement(
        instance_selector=choices,
        use_spot_placement_score=use_spot_placement_score,
        spot_placement_algorithm=spot_placement_algorithm,  # type: ignore[arg-type]
        ranker=ranker,  # type: ignore[arg-type]
    )


def _patch_first_index_rng(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(selector_module.random, "Random", _FirstIndexRandom)


def _patch_advice_obtainability(
    monkeypatch: pytest.MonkeyPatch,
    scores: Mapping[str, float] | Callable[..., Mapping[str, float]],
) -> None:
    def factory(
        _project_id: str, _location: str
    ) -> Callable[[Sequence[str], str], Mapping[str, float]]:
        def obtainability(
            machine_types: Sequence[str], _provisioning_model: str
        ) -> Mapping[str, float]:
            if callable(scores):
                return scores(machine_types)
            return scores

        return obtainability

    monkeypatch.setattr(batch_submit_module, "_default_advice_client_factory", factory)


def _command(
    step_key: str = "cell-1",
    argv: tuple[str, ...] | None = None,
    env: dict[str, str] | None = None,
) -> ToolCommand:
    return ToolCommand(
        step_key=step_key,
        argv=(
            argv
            if argv is not None
            else ("empiroar", "gwas", "--output", "gs://results/gwas")
        ),
        env=env or {},
    )


def _gwas_config(output: str, *, phenotype: str, sample_path: str) -> GwasConfig:
    """One minimal distinct generated GWAS config for the fake-backed path.

    The unchanged raw config plans one index-keyed step (``gwas-00000``)
    and the google backend never executes it, so the locations are plain
    non-cloud strings distinguishing the two configs.
    """
    return GwasConfig(
        genetic_data="/data/genetic.roar",
        phenotype_data="/data/phenotypes.parquet",
        output=output,
        phenotypes=[phenotype],
        sample_set={"cohort": sample_path},
        target_chromosomes=["chr1"],
        write_mode="error-if-exists",
    )


def _context(run_id: str = RUN_ID) -> InvocationContext:
    return InvocationContext(run_id=run_id)


def _submit(
    invoker: GcpBatchInvoker,
    command: ToolCommand | None = None,
    context: InvocationContext | None = None,
) -> Any:
    return invoker.submit(command or _command(), context or _context())


def _poll(invoker: GcpBatchInvoker, handle: Any) -> tuple[InvocationStatus, Any]:
    status = invoker.poll(handle)
    return status, handle.current()


def _digest(step_key: str) -> str:
    return hashlib.sha256(step_key.encode("utf-8")).hexdigest()


#: A fixed timezone-aware UTC update_time used across polling tests.
UPDATE_TIME = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


def _expected_full_name(step_key: str = "cell-1", run_id: str = RUN_ID) -> str:
    """The full resource name the default fake ``create_job`` accepts."""
    base = f"{run_id[:12]}-{_digest(step_key)[:10]}"
    return (
        "projects/analysis-project/locations/us-central1/jobs/"
        f"empiroar-{base}-1780000000"
    )


def _script_state(
    factory: RecordingFactory,
    state: Any,
    *,
    update_time: Any = _ABSENT,
) -> None:
    """Script one ``get_job`` observation on the already-created fake client."""
    factory.client.job_sequence = [
        FakeJob(_expected_full_name(), state=state, update_time=update_time)
    ]


def _cloud_url(severity: str = "DEFAULT") -> str:
    """The Cloud Logging URL the fake client returns for one severity."""
    return (
        "https://console.cloud.google.com/logs/query?project=analysis-project"
        f"&severity={severity}"
    )


class ScriptedMonotonicClock:
    """Deterministic monotonic stand-in returning scripted values in order.

    Once the scripted values are exhausted the clock keeps advancing beyond
    the last value, so a deadline-based wait loop can never stall on time
    that fails to pass; each call is counted so tests can pin exactly how
    often the patchable ``_monotonic`` seam is consulted.
    """

    def __init__(self, values: list[float]) -> None:
        self._values = values
        self._index = -1
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        self._index += 1
        if self._index < len(self._values):
            return self._values[self._index]
        return self._values[-1] + (self._index - len(self._values) + 1)


class ThreadSafeFakeBatchClient:
    """Thread-safe stand-in recording shared-client call overlap.

    ``job_sequences`` maps a short job name to the scripted observations its
    ``get_job`` calls consume in order (repeating the last entry once
    exhausted). Every client call enters and exits one shared active-call
    window; a second concurrent client call sets :attr:`overlap_observed` and
    increments :attr:`overlap_count`, so tests can prove the invoker
    serializes client operations without depending on scheduler timing.
    :meth:`begin_overlap_window` parks the first client call inside one
    window until a sibling call enters or the test explicitly releases it.
    That makes the overlap observation deterministic: a sibling that can
    enter the client proves overlap, while the serialized passing path uses
    the explicit release instead of waiting for a timeout.
    """

    _CREATION_HOLD_TIMEOUT_SECONDS = 15.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: list[Any] = []
        self.cancel_calls: list[str] = []
        self.get_job_names: list[str] = []
        self.job_sequences: dict[str, list[Any]] = {}
        self._name_call_counts: dict[str, int] = {}
        self.failure_message: str | None = None
        self.url_calls: list[tuple[Any, str]] = []
        self.overlap_count = 0
        self.overlap_observed = threading.Event()
        self._active_client_calls = 0
        self._coordinate_once = False
        self._coordinated_call_entered = threading.Event()
        self._rendezvous_release = threading.Event()
        self._creation_hold = False
        #: Every ``create_job`` parked by the creation hold: (request, release)
        #: in creation order. Guarded by ``_creation_condition``.
        self.parked_creations: list[tuple[Any, threading.Event]] = []
        self._creation_condition = threading.Condition(threading.Lock())

    def begin_overlap_window(self) -> None:
        """Arm the next client call with the deterministic overlap window."""
        self.overlap_count = 0
        self.overlap_observed.clear()
        with self._lock:
            self._active_client_calls = 0
            self._coordinate_once = True
        self._rendezvous_release.clear()
        self._coordinated_call_entered.clear()

    def await_coordinated_call(self) -> None:
        """Block until the armed first client call enters its overlap window."""
        if not self._coordinated_call_entered.wait(
            timeout=self._CREATION_HOLD_TIMEOUT_SECONDS
        ):
            raise AssertionError("no client call entered the overlap window")

    def release_coordinated_call(self) -> None:
        """Explicitly release the first client call from its overlap window."""
        self._rendezvous_release.set()

    def active_client_calls(self) -> int:
        """Return the number of client calls currently inside the fake."""
        with self._lock:
            return self._active_client_calls

    def arm_creation_hold(self) -> None:
        """Park every future ``create_job`` until explicitly released.

        Each parked creation records its request in
        :attr:`parked_creations` and blocks before any client-call window or
        record mutation, so a parked creation is provably absent from
        ``requests`` and from the overlap accounting. Because the invoker
        serializes ``create_job`` against its API lock, at most one creation
        is parked at a time; the hold releases creations one by one in
        arrival order via :meth:`release_oldest_creation`.
        """
        with self._creation_condition:
            self._creation_hold = True
            self.parked_creations.clear()

    def await_creations(self, count: int) -> None:
        """Block until at least ``count`` creations have parked in order."""
        with self._creation_condition:
            while len(self.parked_creations) < count:
                if not self._creation_condition.wait(
                    timeout=self._CREATION_HOLD_TIMEOUT_SECONDS
                ):
                    raise AssertionError(
                        f"only {len(self.parked_creations)} of {count} "
                        "creations ever parked"
                    )

    def release_oldest_creation(self) -> None:
        """Release the oldest parked ``create_job`` still waiting."""
        with self._creation_condition:
            for _request, release in self.parked_creations:
                if not release.is_set():
                    release.set()
                    return
        raise AssertionError("no parked creation remains to be released")

    def _park_creation_if_held(self, request: Any) -> None:
        if not self._creation_hold:
            return
        release = threading.Event()
        with self._creation_condition:
            self.parked_creations.append((request, release))
            self._creation_condition.notify_all()
        if not release.wait(timeout=self._CREATION_HOLD_TIMEOUT_SECONDS):
            raise AssertionError("the test never released a parked job creation")

    def _enter_client_call(self) -> None:
        rendezvous = False
        with self._lock:
            self._active_client_calls += 1
            if self._active_client_calls > 1:
                self.overlap_count += 1
                self.overlap_observed.set()
                self._rendezvous_release.set()
            elif self._coordinate_once:
                self._coordinate_once = False
                rendezvous = True
        if rendezvous:
            # Park inside this client call until the test explicitly releases
            # it. A sibling call still releases it if serialization regresses,
            # while the passing path never consumes a timeout as a delay.
            self._coordinated_call_entered.set()
            if not self._rendezvous_release.wait(
                timeout=self._CREATION_HOLD_TIMEOUT_SECONDS
            ):
                raise AssertionError("the test never released the client call")

    def _exit_client_call(self) -> None:
        with self._lock:
            self._active_client_calls -= 1

    def create_job(self, request: Any) -> FakeJob:
        self._park_creation_if_held(request)
        self._enter_client_call()
        try:
            with self._lock:
                self.requests.append(request)
            return FakeJob(
                "projects/analysis-project/locations/us-central1/jobs/"
                f"empiroar-{request.job_name}-1780000000"
            )
        finally:
            self._exit_client_call()

    def cancel_job(self, job_name: str) -> None:
        self._enter_client_call()
        try:
            with self._lock:
                self.cancel_calls.append(job_name)
        finally:
            self._exit_client_call()

    def get_job(self, job_name: str) -> Any:
        self._enter_client_call()
        try:
            with self._lock:
                self.get_job_names.append(job_name)
                sequence = self.job_sequences.get(job_name)
                if sequence is None:
                    raise RuntimeError(
                        f"no scripted get_job observations for {job_name!r}"
                    )
                index = self._name_call_counts.get(job_name, 0)
                self._name_call_counts[job_name] = index + 1
                if index < len(sequence):
                    return sequence[index]
                return sequence[-1]
        finally:
            self._exit_client_call()

    def get_failure_message(self, job: Any) -> str:
        self._enter_client_call()
        try:
            if self.failure_message is not None:
                return self.failure_message
            return f"Job failed with state: {job.status.state.name}"
        finally:
            self._exit_client_call()

    def get_cloud_logging_url(
        self,
        job: Any,
        severity: str = "DEFAULT",
        agent_logs: bool = False,
        custom_label_filters: dict[str, str] | None = None,
    ) -> str:
        self._enter_client_call()
        try:
            with self._lock:
                self.url_calls.append((job, severity))
            return (
                "https://console.cloud.google.com/logs/query?"
                f"project=analysis-project&severity={severity}"
            )
        finally:
            self._exit_client_call()


class ThreadSafeRecordingFactory:
    """Client factory constructing one shared thread-safe stand-in.

    ``calls`` counts constructions and ``configs`` records each construction
    argument; the one stand-in is returned every time, so every operation
    after the first submission shares -- and every overlap they produce is
    observed on -- a single client, exactly like the real ADC-resolving
    client the lazy construction seam installs once.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.configs: list[Any] = []
        self.client = ThreadSafeFakeBatchClient()

    def __call__(self, config: Any) -> ThreadSafeFakeBatchClient:
        self.calls += 1
        self.configs.append(config)
        return self.client


def _run_concurrently(worker: Callable[[int], None], count: int) -> list[BaseException]:
    """Run ``worker(i)`` for ``i`` in ``0..count-1`` from simultaneous threads.

    A barrier releases every worker at once so the phases genuinely overlap
    rather than merely interleave; results are collected by the workers
    themselves and only exceptions are returned.
    """
    barrier = threading.Barrier(count + 1)
    errors: list[BaseException] = []

    def run(index: int) -> None:
        try:
            barrier.wait()
            worker(index)
        except BaseException as exc:  # surfaced by the caller's assertions
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(index,)) for index in range(count)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=30.0)
    assert not any(thread.is_alive() for thread in threads), (
        "a concurrent worker never finished"
    )
    return errors


def _full_name_for(request: Any) -> str:
    """The accepted full resource name the fake ``create_job`` returns."""
    return (
        "projects/analysis-project/locations/us-central1/jobs/"
        f"empiroar-{request.job_name}-1780000000"
    )


class _FirstIndexRandom(random.Random):
    """Always draw the first population member so pool order is deterministic."""

    def choices(self, population, weights=None, *, cum_weights=None, k=1):  # type: ignore[no-untyped-def]
        first = list(population)[0]
        return [first] * k


def _wait_until_step_running(run: Any, *, timeout: float = 10.0) -> None:
    """Busy-refresh until the coordinator records running. Does not sleep.

    The scripted ``get_job`` signals before ``mark_running`` returns, so a
    fixed iteration count can finish before that write is visible.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run.refresh()
        if run.steps and run.steps[0].status is InvocationStatus.RUNNING:
            return
    raise AssertionError("step never reached running")


class _MutableClock:
    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


def _stage(
    factory: RecordingFactory,
    job_name: str,
    state: Any,
    *events: str,
    update_time: Any = _ABSENT,
) -> None:
    """Script what ``get_job`` returns for one created job."""
    factory.client.jobs_by_name[job_name.split("/")[-1]] = FakeJob(
        job_name,
        state=state,
        status_events=[FakeStatusEvent(text) for text in events],
        update_time=update_time,
    )


def _abandon_scheduled(
    invoker: GcpBatchInvoker,
    factory: RecordingFactory,
    handle: Any,
    clock: _MutableClock,
) -> Any:
    """Poll a zone-exhausted job past its grace window so the walk replaces it."""
    _stage(
        factory, handle.backend_id, JobStatus.State.SCHEDULED, "RESOURCE_POOL_EXHAUSTED"
    )
    invoker.poll(handle)
    clock.value += 600.0
    invoker.poll(handle)
    return handle.current()


def _spot_pool(*machines: str) -> GcpBatchPlacement:
    return _placement(*(InstanceChoice(machine_type=m, weight=1) for m in machines))
