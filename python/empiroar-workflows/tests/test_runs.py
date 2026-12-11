"""Read-only ToolRun/StepRun/RunGroup projection and tool-identity reader dispatch.

The run read model is the inspection surface of the workflows prototype: a
:class:`~empiroar.workflows.runs.ToolRun` over one read-only
:class:`~empiroar.workflows.context.ToolRunContext`, per-step
:class:`~empiroar.workflows.runs.StepRun` projections over immutable
snapshots, and a closed dispatch from a plan's validated persisted
``tool_name`` through :func:`empiroar.core.tool_by_name` and
:func:`empiroar.results.open_results`: the recorded tool identity selects
the typed reader bound to that tool (``gwas`` reopens with
``GwasResults.from_path``, ``wgr`` with ``WgrResults.from_path``,
``convert`` with ``RoarDataset.from_path``), reader-less tools reopen
normally and yield ``None`` from ``get_results``, and a run recording an
unknown tool name -- loaded through session discovery -- stays inspectable
while its ``get_results`` raises. Identity-loaded views are untyped
(``ToolRun[Any]``) by design: the tool identity arrives from persisted run
state. :class:`~empiroar.workflows.runs.RunGroup` wraps one eager immutable
tuple of such views in backend order, with typed filtering and membership
preservation across refresh.

Repositories stay real (in-memory and JSON are exercised unmodified); only
the expensive reader boundary is mocked -- patched at the reader-table
entries ``open_results`` consults -- plus small synthetic readers used
solely to manufacture incoherent snapshots no real repository can produce.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

import pytest

from empiroar.core import ConvertConfig
from empiroar.results.results import _TOOL_READERS

from empiroar.workflows import runs as runs_module
from empiroar.workflows import state as workflows_state
from empiroar.workflows.context import ToolRunContext
from empiroar.workflows.model import (
    InvocationError,
    InvocationStatus,
    JSONValue,
    PlannedStep,
    RunSnapshot,
    StepSnapshot,
    StepTransition,
    ToolCommand,
    ToolExecutionPlan,
    ToolRunStatus,
)
from empiroar.workflows.runs import RunGroup, StepRun, ToolRun
from empiroar.workflows.session import SessionContext
from empiroar.workflows.state import (
    InMemoryRunStateBackend,
    InMemoryRunStateRepository,
    JsonRunStateBackend,
    JsonRunStateRepository,
    RunStateReader,
)

T0 = datetime(2026, 9, 16, 14, 0, 0, tzinfo=timezone.utc)

#: One executor-shaped run identity (32 lowercase hex characters) for the
#: tests that load published runs through a session over a backend root.
_RUN_ID = "a" * 32


@pytest.fixture(autouse=True)
def pinned_initialization_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Freeze the repository clock one minute before T0.

    Transitions below run at T0 or later, keeping every status timestamp at
    or after the repositories' queued timestamp as the shared monotone
    validator requires.
    """
    monkeypatch.setattr(workflows_state, "_utc_now", lambda: T0 - timedelta(minutes=1))


def test_retired_results_factory_mapping_is_gone() -> None:
    """The closed results-factory mapping does not exist.

    ``_RESULTS_FACTORIES`` (a dispatch keyed by ``results_kind``) must not
    exist: read paths resolve the reader from the recorded tool identity
    through ``tool_by_name`` + ``open_results``, and a retained mapping would
    be a second, drifting reader authority.
    """
    assert not hasattr(runs_module, "_RESULTS_FACTORIES")


def make_plan(
    steps: tuple[str, ...] = ("step-a", "step-b"),
    *,
    output_path: str = "/data/results",
    tool_name: str = "gwas",
    run_id: str = "run-1",
    provenance: Mapping[str, JSONValue] | None = None,
) -> ToolExecutionPlan:
    """Build one small v2 plan with deterministic content.

    ``tool_name`` selects the closed reopen dispatch (the same identity the
    persisted manifest records) and ``provenance`` defaults to a GWAS-facade
    step-derivation record; pass ``{}`` for a raw-config plan. ``run_id``
    defaults to the legacy free-form identity the repository layer still
    accepts; tests that load the run through a session pass an
    executor-shaped 32-hex identity instead.
    """
    return ToolExecutionPlan(
        run_id=run_id,
        tool_name=tool_name,
        output_path=output_path,
        provenance=provenance
        if provenance is not None
        else cast(
            Mapping[str, JSONValue],
            {"strategy": "gwas", "options": {"chroms_per_batch": 1}},
        ),
        invoker_type="subprocess",
        invoker_config=cast(Mapping[str, JSONValue], {"executable": "empiroar"}),
        steps=tuple(
            PlannedStep(
                step_key=key,
                tool_config=cast(Mapping[str, JSONValue], {"input": f"/data/{key}"}),
                command=ToolCommand(
                    step_key=key,
                    argv=("empiroar", "gwas", f"--input=/data/{key}"),
                    env=cast(Mapping[str, str], {"EMPIROAR_LOG_LEVEL": "INFO"}),
                ),
            )
            for key in steps
        ),
    )


def make_memory_repo(
    plan: ToolExecutionPlan | None = None,
) -> InMemoryRunStateRepository:
    """Initialize one real in-memory repository over the supplied plan.

    The in-memory repository is path-free, so no state directory is
    accepted, normalized, or touched; every caller factories exactly the
    plan it wants to project.
    """
    repository = InMemoryRunStateRepository()
    repository.initialize(plan or make_plan())
    return repository


def make_json_repo(
    directory: Path,
    plan: ToolExecutionPlan | None = None,
) -> JsonRunStateRepository:
    """Initialize one real JSON repository in an empty directory."""
    repository = JsonRunStateRepository(str(directory))
    repository.initialize(plan or make_plan())
    return repository


def identity_plan(
    run_id: str,
    step_configs: tuple[Mapping[str, JSONValue], ...],
) -> ToolExecutionPlan:
    """Build one plan whose steps carry explicit owned tool configs.

    ``make_plan`` fixes every step's config to ``{"input": ...}``; the
    identity-threading and lineage tests need the durable keys the
    executor actually persists -- a per-step ``run_id``, and for chained
    configs an ``input_provenance`` record -- so this helper factories
    those exact shapes over a minimal otherwise-default plan. Step keys
    follow the plan's own ``step-a``/``step-b`` convention.
    """
    # A one-config call needs the trailing comma to stay a tuple; without
    # it ``({"input": ...})`` is a bare dict whose enumeration would
    # silently become one step per key. Fail loudly instead of letting
    # the plan validator report the confusion downstream.
    assert all(isinstance(config, Mapping) for config in step_configs), (
        "step configs must be a tuple of mappings"
    )
    return ToolExecutionPlan(
        run_id=run_id,
        tool_name="gwas",
        output_path="/data/results",
        provenance={},
        invoker_type="subprocess",
        invoker_config=cast(Mapping[str, JSONValue], {"executable": "empiroar"}),
        steps=tuple(
            PlannedStep(
                step_key=f"step-{chr(ord('a') + index)}",
                tool_config=config,
                command=ToolCommand(
                    step_key=f"step-{chr(ord('a') + index)}",
                    argv=(
                        "empiroar",
                        "gwas",
                        f"--input=/data/step-{chr(ord('a') + index)}",
                    ),
                    env=cast(Mapping[str, str], {"EMPIROAR_LOG_LEVEL": "INFO"}),
                ),
            )
            for index, config in enumerate(step_configs)
        ),
    )


class RecordingResultsFactory:
    """Records every requested open and returns one stable sentinel.

    ``calls`` keeps every output path as before; ``identities`` records
    the ``(run_id, workflow_run_id)`` pair each call received, so
    identity-threading tests can pin exactly what
    ``ToolRun.get_results`` passes without opening a real reader. The
    keyword parameters default, so the same double still serves the
    reader table (whose entries are called with the output path alone)
    through ``patch_reader``.
    """

    def __init__(self, sentinel: Any = "RESULTS") -> None:
        self.sentinel = sentinel
        self.calls: list[str] = []
        self.identities: list[tuple[str | None, str | None]] = []

    def __call__(
        self,
        output_path: str,
        /,
        *,
        run_id: str | None = None,
        workflow_run_id: str | None = None,
    ) -> Any:
        self.calls.append(output_path)
        self.identities.append((run_id, workflow_run_id))
        return self.sentinel


def patch_reader(
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
    sentinel: Any = "RESULTS",
) -> RecordingResultsFactory:
    """Patch one reader-table binding with a recording factory.

    Identity-loaded run views (session ``get_run``/``list_runs``) resolve
    their reader through ``tool_by_name`` and ``open_results``, and
    ``open_results`` consults the closed name-to-reader table in
    ``empiroar.results.results`` at call time -- so the table entry itself is
    the seam a recording factory patches, never the reader class's
    classmethod. The literal entry must already exist, so this helper fails
    before a test silently invents its own dispatch.
    """
    recording = RecordingResultsFactory(sentinel)
    assert tool_name in _TOOL_READERS, (
        f"the reader table must contain the {tool_name!r} binding this test patches"
    )
    monkeypatch.setitem(_TOOL_READERS, tool_name, recording)
    return recording


class CountingReader:
    """Delegates to a real reader facade and counts protocol reads.

    The delegate is the repository's own facade, so state behavior stays
    real; only the number of snapshot reads is observed, pinning that one
    refresh obtains exactly one snapshot.
    """

    def __init__(self, delegate: RunStateReader) -> None:
        self._delegate = delegate
        self.refresh_calls = 0
        self.snapshot_calls = 0

    def refresh(self) -> None:
        self.refresh_calls += 1
        self._delegate.refresh()

    def snapshot(self) -> RunSnapshot:
        self.snapshot_calls += 1
        return self._delegate.snapshot()

    def get_step(self, step_key: str) -> StepSnapshot:
        return self._delegate.get_step(step_key)


class SeededReader:
    """A synchronous protocol reader over one externally seeded snapshot.

    Real repositories structurally cannot produce the incoherent snapshots
    (mismatched identities, output paths, or step order) the read model
    must reject, so this double seeds them directly; no repository behavior
    is faked anywhere else.
    """

    def __init__(self, snapshot: RunSnapshot) -> None:
        self.current = snapshot

    def refresh(self) -> None:
        pass

    def snapshot(self) -> RunSnapshot:
        return self.current

    def get_step(self, step_key: str) -> StepSnapshot:
        for step in self.current.steps:
            if step.step_key == step_key:
                return step
        raise KeyError(step_key)


class ObservingReader(CountingReader):
    """Delegates to a real reader facade and records poll observations.

    Every ``refresh`` records the aggregate status the delegate projected
    and sets ``refreshed``, letting a helper thread react deterministically
    to the polling loop's observation passes without faking repository
    behavior.
    """

    def __init__(self, delegate: RunStateReader) -> None:
        super().__init__(delegate)
        self.delegate = delegate
        self.observed_statuses: list[ToolRunStatus] = []
        self.refreshed = threading.Event()

    def refresh(self) -> None:
        super().refresh()
        self.observed_statuses.append(self.delegate.snapshot().status)
        self.refreshed.set()


class SteppingClock:
    """Deterministic monotonic clock seam: a fixed step per observation."""

    def __init__(self, start: float = 0.0, step: float = 1.0) -> None:
        self.current = start
        self.step = step

    def __call__(self) -> float:
        value = self.current
        self.current += self.step
        return value


class InterruptingResultFuture(Future[None]):
    """A deterministic caller-side interruption of a local completion wait.

    ``poll_for_completion`` waits between observations on the future's
    timed ``result``, so overriding it to raise models the
    ``KeyboardInterrupt`` a waiting caller thread can receive without
    relying on signals. The future is never settled, proving interruption
    neither completes nor cancels it.
    """

    def result(self, timeout: float | None = None) -> None:
        raise KeyboardInterrupt


class ExceptionalOnSecondDoneFuture(Future[None]):
    """Settle exceptionally during the final completion check."""

    def __init__(self, failure: BaseException) -> None:
        super().__init__()
        self._failure = failure
        self._done_calls = 0

    def done(self) -> bool:
        self._done_calls += 1
        if self._done_calls == 2:
            self.set_exception(self._failure)
        return super().done()


def make_run(
    repository: InMemoryRunStateRepository,
    factory: RecordingResultsFactory | None = None,
    *,
    completion: Future[None] | None = None,
) -> ToolRun[Any]:
    """Wrap one in-memory repository's reader facade in a read model.

    A supplied completion future is forwarded by private keyword only, so
    locally started (future-backed) runs are pollable while the default
    construction remains observer-free.
    """
    results_factory = factory or RecordingResultsFactory()
    context = ToolRunContext(reader=repository.reader())
    return ToolRun(
        context=context,
        results_factory=results_factory,
        _completion=completion,
    )


def drive_run_status(
    repository: InMemoryRunStateRepository | JsonRunStateRepository,
    scenario: str,
) -> ToolRunStatus:
    """Drive one repository to a projected run status for one scenario.

    ``active`` leaves step-a submitted, ``succeeded`` completes both steps,
    and ``failed`` fails step-a while step-b succeeds.
    """
    if scenario == "active":
        repository.transition(
            "step-a",
            StepTransition(
                status=InvocationStatus.SUBMITTED,
                timestamp=T0,
                backend_id="backend-7",
                process_id=1234,
            ),
        )
        return ToolRunStatus.RUNNING
    if scenario == "succeeded":
        for key in ("step-a", "step-b"):
            repository.transition(
                key,
                StepTransition(
                    status=InvocationStatus.SUBMITTED,
                    timestamp=T0,
                ),
            )
            repository.transition(
                key,
                StepTransition(
                    status=InvocationStatus.SUCCEEDED,
                    timestamp=T0 + timedelta(seconds=1),
                    exit_code=0,
                ),
            )
        return ToolRunStatus.SUCCEEDED
    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.FAILED,
            timestamp=T0,
            exit_code=3,
        ),
    )
    repository.transition(
        "step-b",
        StepTransition(status=InvocationStatus.SUBMITTED, timestamp=T0),
    )
    repository.transition(
        "step-b",
        StepTransition(
            status=InvocationStatus.SUCCEEDED,
            timestamp=T0 + timedelta(seconds=1),
            exit_code=0,
        ),
    )
    return ToolRunStatus.FAILED


# ---------------------------------------------------------------------------
# Projection: plan metadata, status, steps, and the step property surface
# ---------------------------------------------------------------------------


def test_tool_run_projects_plan_metadata_and_queued_status() -> None:
    """The initial run projects every plan-level field and a queued status.

    Pins direct construction from an in-memory reader facade plus run-level
    output, config, and invoker visibility.
    """
    plan = make_plan()
    repository = make_memory_repo(plan)
    run = make_run(repository)
    assert run.status is ToolRunStatus.QUEUED
    assert run.run_id == plan.run_id
    assert run.tool_name == plan.tool_name
    assert run.output_path == plan.output_path
    assert dict(run.provenance) == dict(plan.provenance)
    assert run.invoker_type == plan.invoker_type
    assert dict(run.invoker_config) == dict(plan.invoker_config)


def test_steps_are_read_only_views_in_plan_order() -> None:
    """Deterministic plan-order steps: steps project in plan order as
    immutable views.
    """
    plan = make_plan(("zeta", "alpha", "middle"))
    repository = make_memory_repo(plan)
    run = make_run(repository)
    steps = run.steps
    assert isinstance(steps, tuple)
    assert all(isinstance(step, StepRun) for step in steps)
    assert [step.step_key for step in steps] == ["zeta", "alpha", "middle"]
    assert [step.step_key for step in run.steps] == ["zeta", "alpha", "middle"]
    # Projected config is an owned read-only container, not a mutable alias.
    with pytest.raises(TypeError):
        run.provenance["strategy"] = "other"  # type: ignore[index]


def test_step_run_projects_the_full_succeeded_lifecycle() -> None:
    """Every typed step property of a succeeded step projects from one
    snapshot.
    """
    plan = make_plan()
    repository = make_memory_repo(plan)
    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.SUBMITTED,
            timestamp=T0,
            backend_id="backend-7",
            process_id=1234,
        ),
    )
    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.RUNNING,
            timestamp=T0 + timedelta(seconds=1),
            backend_id="backend-7",
            process_id=1234,
        ),
    )
    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.SUCCEEDED,
            timestamp=T0 + timedelta(seconds=5),
            exit_code=0,
            duration_seconds=4.5,
            stdout_location="/logs/step-a-out.log",
            stderr_location="/logs/step-a-err.log",
        ),
    )
    run = make_run(repository)
    assert run.status is ToolRunStatus.RUNNING  # step-b still queued
    step = run.steps[0]
    assert step.step_key == "step-a"
    assert step.status is InvocationStatus.SUCCEEDED
    assert step.tool_name == "gwas"
    assert step.output_path == "/data/results"
    assert dict(step.tool_config) == dict(plan.steps[0].tool_config)
    assert step.command == plan.steps[0].command
    assert step.command.argv == ("empiroar", "gwas", "--input=/data/step-a")
    assert dict(step.command.env) == {"EMPIROAR_LOG_LEVEL": "INFO"}
    assert step.backend_id == "backend-7"
    assert step.process_id == 1234
    assert step.exit_code == 0
    assert step.termination_signal is None
    assert step.duration_seconds == 4.5
    assert step.stdout_location == "/logs/step-a-out.log"
    assert step.stderr_location == "/logs/step-a-err.log"
    assert step.error is None
    assert step.queued_at == T0 - timedelta(minutes=1)
    assert step.submitted_at == T0
    assert step.running_at == T0 + timedelta(seconds=1)
    assert step.succeeded_at == T0 + timedelta(seconds=5)
    assert step.failed_at is None
    assert step.cancelled_at is None
    assert step.unknown_at is None


def test_failed_step_exposes_exit_code_and_error() -> None:
    """A failed step projects its exit code, error, and failed timestamp."""
    repository = make_memory_repo()
    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.FAILED,
            timestamp=T0,
            exit_code=3,
            duration_seconds=1.0,
            error=InvocationError("ToolError", "native failure", errno=13),
        ),
    )
    step = make_run(repository).steps[0]
    assert step.status is InvocationStatus.FAILED
    assert step.exit_code == 3
    assert step.termination_signal is None
    assert step.duration_seconds == 1.0
    assert step.error == InvocationError("ToolError", "native failure", errno=13)
    assert step.error is not None and step.error.type_name == "ToolError"
    assert step.failed_at == T0
    assert step.submitted_at is None
    assert step.succeeded_at is None


def test_cancelled_step_exposes_termination_signal() -> None:
    """A cancelled step projects its signal evidence and timestamp."""
    repository = make_memory_repo()
    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.CANCELLED,
            timestamp=T0,
            termination_signal=15,
        ),
    )
    step = make_run(repository).steps[0]
    assert step.status is InvocationStatus.CANCELLED
    assert step.termination_signal == 15
    assert step.exit_code is None
    assert step.error is None
    assert step.cancelled_at == T0
    assert step.failed_at is None


def test_unknown_step_exposes_only_its_timestamp() -> None:
    """An unknown step projects no terminal evidence beyond its timestamp."""
    repository = make_memory_repo()
    repository.transition(
        "step-a",
        StepTransition(status=InvocationStatus.UNKNOWN, timestamp=T0),
    )
    step = make_run(repository).steps[0]
    assert step.status is InvocationStatus.UNKNOWN
    assert step.exit_code is None
    assert step.termination_signal is None
    assert step.duration_seconds is None
    assert step.stdout_location is None
    assert step.stderr_location is None
    assert step.error is None
    assert step.unknown_at == T0


def test_step_run_projects_backend_timing_and_observation_semantics() -> None:
    """Backend timing and timestamp semantics project from one snapshot.

    A step recorded with the current schema reports observation semantics and
    its backend timing independently of the observation timestamps, which
    backend evidence can precede without affecting them.
    """
    backend_start = T0 - timedelta(seconds=500)
    backend_finish = T0 - timedelta(seconds=450)
    backend_update = T0 - timedelta(seconds=400)
    repository = make_memory_repo()
    repository.transition(
        "step-a",
        StepTransition(status=InvocationStatus.SUBMITTED, timestamp=T0),
    )
    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.SUCCEEDED,
            timestamp=T0,
            exit_code=0,
            duration_seconds=50.0,
            backend_started_at=backend_start,
            backend_finished_at=backend_finish,
            backend_updated_at=backend_update,
        ),
    )
    step = make_run(repository).steps[0]
    assert step.status is InvocationStatus.SUCCEEDED
    assert step.succeeded_at == T0
    assert step.backend_started_at == backend_start
    assert step.backend_finished_at == backend_finish
    assert step.backend_updated_at == backend_update
    assert step.timestamp_semantics == "observation"


def test_step_run_without_backend_timing_projects_none_evidence() -> None:
    """Members absent at construction project as ``None`` backend timing."""
    repository = make_memory_repo()
    repository.transition(
        "step-a",
        StepTransition(status=InvocationStatus.SUBMITTED, timestamp=T0),
    )
    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.SUCCEEDED,
            timestamp=T0,
            exit_code=0,
        ),
    )
    step = make_run(repository).steps[0]
    assert step.backend_started_at is None
    assert step.backend_finished_at is None
    assert step.backend_updated_at is None
    assert step.timestamp_semantics == "observation"


def test_reopened_json_step_run_projects_backend_timing_and_semantics(
    tmp_path: Path,
) -> None:
    """A v3 family reopens with observation semantics and persisted backend evidence;
    rewritten to v2, it reopens legacy_mixed with historical values preserved.
    """
    plan = make_plan(run_id=_RUN_ID)
    backend = JsonRunStateBackend(str(tmp_path / "state"))
    repository = backend.initialize(plan)
    repository.transition(
        "step-a",
        StepTransition(status=InvocationStatus.SUBMITTED, timestamp=T0),
    )
    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.SUCCEEDED,
            timestamp=T0 + timedelta(seconds=1),
            exit_code=0,
            backend_started_at=T0 - timedelta(seconds=500),
            backend_finished_at=T0 - timedelta(seconds=450),
            backend_updated_at=T0 - timedelta(seconds=400),
        ),
    )
    run = ToolRun(
        context=ToolRunContext(reader=backend.get_reader(_RUN_ID)),
        results_factory=RecordingResultsFactory(),
    )
    step = run.steps[0]
    assert step.status is InvocationStatus.SUCCEEDED
    assert step.succeeded_at == T0 + timedelta(seconds=1)
    assert step.backend_started_at == T0 - timedelta(seconds=500)
    assert step.backend_finished_at == T0 - timedelta(seconds=450)
    assert step.backend_updated_at == T0 - timedelta(seconds=400)
    assert step.timestamp_semantics == "observation"

    # Rewrite the whole family to version 2, as historical state would be.
    run_dir = tmp_path / "state" / _RUN_ID
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    manifest["schema_version"] = 2
    (run_dir / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
    for path in (run_dir / "steps").glob("*.json"):
        document = json.loads(path.read_text(encoding="utf-8"))
        document["schema_version"] = 2
        for field in (
            "backend_started_at",
            "backend_finished_at",
            "backend_updated_at",
        ):
            document.pop(field, None)
        path.write_text(json.dumps(document), encoding="utf-8")

    legacy = ToolRun(
        context=ToolRunContext(
            reader=JsonRunStateBackend(str(tmp_path / "state")).get_reader(_RUN_ID)
        ),
        results_factory=RecordingResultsFactory(),
    )
    legacy_step = legacy.steps[0]
    assert legacy_step.status is InvocationStatus.SUCCEEDED
    assert legacy_step.succeeded_at == T0 + timedelta(seconds=1)
    assert legacy_step.backend_started_at is None
    assert legacy_step.backend_finished_at is None
    assert legacy_step.backend_updated_at is None
    assert legacy_step.timestamp_semantics == "legacy_mixed"


def test_runs_and_steps_expose_no_repository_mutation_capabilities() -> None:
    """Neither run nor step exposes repository transitions or the reader: a
    read surface with no repository mutation capabilities anywhere.
    """
    repository = make_memory_repo()
    run = make_run(repository)
    step = run.steps[0]
    for name in ("initialize", "transition"):
        assert not hasattr(run, name)
        assert not hasattr(step, name)
    assert not hasattr(run, "reader")
    with pytest.raises(AttributeError):
        run.status = ToolRunStatus.FAILED  # type: ignore[misc]
    with pytest.raises(AttributeError):
        step.status = InvocationStatus.FAILED  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Refresh semantics
# ---------------------------------------------------------------------------


def test_one_refresh_reads_one_coherent_snapshot_for_all_properties() -> None:
    """One coherent snapshot per refresh backs every subsequent property.

    Refresh replaces the cache with exactly one validated snapshot read.
    Construction performs exactly two reads on the underlying reader -- one
    when the context captures the plan, one fresh context snapshot for the
    initial ToolRun observation -- and every later refresh performs exactly
    one refresh plus one snapshot through the context.
    """
    repository = make_memory_repo()
    reader = CountingReader(repository.reader())
    run = ToolRun(
        context=ToolRunContext(reader=reader),
        results_factory=RecordingResultsFactory(),
    )
    assert reader.snapshot_calls == 2  # context plan capture + initial view

    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.SUBMITTED,
            timestamp=T0,
            backend_id="backend-7",
            process_id=1234,
        ),
    )
    # Without a refresh every property still projects the cached snapshot.
    assert run.status is ToolRunStatus.QUEUED
    assert run.steps[0].status is InvocationStatus.QUEUED
    assert reader.snapshot_calls == 2

    run.refresh()
    assert reader.refresh_calls == 2  # initial view + one explicit refresh
    assert reader.snapshot_calls == 3
    # Every subsequent property comes from the refreshed snapshot with no
    # further reads.
    assert run.status is ToolRunStatus.RUNNING
    assert run.steps[0].status is InvocationStatus.SUBMITTED
    assert run.steps[0].process_id == 1234
    assert run.steps[1].status is InvocationStatus.QUEUED
    assert run.output_path == "/data/results"
    assert reader.snapshot_calls == 3

    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.SUCCEEDED,
            timestamp=T0 + timedelta(seconds=1),
            exit_code=0,
        ),
    )
    assert run.status is ToolRunStatus.RUNNING  # still the coherent cache
    run.refresh()
    assert reader.snapshot_calls == 4
    assert run.status is ToolRunStatus.RUNNING  # succeeded plus queued
    assert run.steps[0].status is InvocationStatus.SUCCEEDED


# ---------------------------------------------------------------------------
# Status projection
# ---------------------------------------------------------------------------


def test_shared_context_reads_do_not_perturb_either_cached_view() -> None:
    """Two runs over one context project stably and independently.

    Property access on either run performs no I/O, and one run's explicit
    refresh reads exactly once through the shared context; the peer run's
    cached projection is untouched until its own refresh.
    """
    repository = make_memory_repo()
    reader = CountingReader(repository.reader())
    context = ToolRunContext(reader=reader)
    first = ToolRun(context=context, results_factory=RecordingResultsFactory())
    second = ToolRun(context=context, results_factory=RecordingResultsFactory())
    assert reader.snapshot_calls == 3  # context plan capture + two views

    repository.transition(
        "step-a",
        StepTransition(status=InvocationStatus.SUBMITTED, timestamp=T0),
    )
    assert first.status is ToolRunStatus.QUEUED
    assert second.status is ToolRunStatus.QUEUED
    assert reader.snapshot_calls == 3  # property access never reads

    first.refresh()
    assert reader.snapshot_calls == 4  # exactly one explicit fresh read
    assert first.status is ToolRunStatus.RUNNING
    assert second.status is ToolRunStatus.QUEUED
    assert reader.snapshot_calls == 4


def test_get_status_refreshes_once_and_projects_the_exact_json_schema() -> None:
    """get_status() emits the stable status document from one fresh snapshot:
    a JSON-serializable document with the exact zero-inclusive
    ``step_counts`` schema, refreshed once before every projection.
    """
    repository = make_memory_repo()
    reader = CountingReader(repository.reader())
    run = ToolRun(
        context=ToolRunContext(reader=reader),
        results_factory=RecordingResultsFactory(),
    )
    assert reader.snapshot_calls == 2  # construction: plan + initial view

    document = run.get_status()
    assert reader.refresh_calls == 2
    assert reader.snapshot_calls == 3
    assert document == {
        "run_id": "run-1",
        "tool_name": "gwas",
        "status": "queued",
        "step_counts": {
            "queued": 2,
            "submitted": 0,
            "running": 0,
            "succeeded": 0,
            "failed": 0,
            "cancelled": 0,
            "unknown": 0,
        },
    }
    assert isinstance(document["status"], str)
    assert not isinstance(document["status"], ToolRunStatus)
    step_counts = document["step_counts"]
    # Narrow the JSON value union to a mapping so key order and counts can
    # be inspected; every real status document carries a dict here.
    assert isinstance(step_counts, Mapping)
    # Every InvocationStatus key exists, in enum declaration order, as an int.
    assert tuple(step_counts) == tuple(status.value for status in InvocationStatus)
    assert all(isinstance(count, int) for count in step_counts.values())
    # The whole document is plain JSON: strings, integers, and nested dicts.
    assert json.loads(json.dumps(document)) == document


def test_get_status_observes_latest_state_on_every_call() -> None:
    """Each projection refreshes first, so transitions are always visible."""
    repository = make_memory_repo()
    reader = CountingReader(repository.reader())
    run = ToolRun(
        context=ToolRunContext(reader=reader),
        results_factory=RecordingResultsFactory(),
    )
    assert run.get_status()["status"] == ToolRunStatus.QUEUED.value
    assert reader.refresh_calls == 2

    repository.transition(
        "step-a",
        StepTransition(status=InvocationStatus.SUBMITTED, timestamp=T0),
    )
    document = run.get_status()
    assert reader.refresh_calls == 3
    assert document["status"] == ToolRunStatus.RUNNING.value
    assert document["step_counts"] == {
        "queued": 1,
        "submitted": 1,
        "running": 0,
        "succeeded": 0,
        "failed": 0,
        "cancelled": 0,
        "unknown": 0,
    }

    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.SUCCEEDED,
            timestamp=T0 + timedelta(seconds=1),
            exit_code=0,
        ),
    )
    repository.transition(
        "step-b",
        StepTransition(status=InvocationStatus.SUBMITTED, timestamp=T0),
    )
    repository.transition(
        "step-b",
        StepTransition(
            status=InvocationStatus.SUCCEEDED,
            timestamp=T0 + timedelta(seconds=1),
            exit_code=0,
        ),
    )
    document = run.get_status()
    assert reader.refresh_calls == 4
    assert document["status"] == ToolRunStatus.SUCCEEDED.value
    assert document["step_counts"] == {
        "queued": 0,
        "submitted": 0,
        "running": 0,
        "succeeded": 2,
        "failed": 0,
        "cancelled": 0,
        "unknown": 0,
    }


# ---------------------------------------------------------------------------
# Results dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", ["active", "succeeded", "failed"])
def test_get_results_delegates_regardless_of_non_corrupt_status(
    scenario: str,
) -> None:
    """Results construct during active, succeeded, and failed states alike,
    without treating results construction as a completeness check.
    """
    repository = make_memory_repo()
    expected_status = drive_run_status(repository, scenario)
    factory = RecordingResultsFactory()
    run = make_run(repository, factory)
    assert run.status is expected_status
    assert run.get_results() is factory.sentinel
    assert factory.calls == ["/data/results"]
    assert run.get_results() is factory.sentinel
    assert factory.calls == ["/data/results", "/data/results"]


@pytest.mark.parametrize(
    ("native", "expected"),
    [("b" * 32, "b" * 32), (None, None)],
    ids=["recorded", "absent"],
)
def test_get_results_threads_single_step_identity_into_the_factory(
    native: str | None,
    expected: str | None,
) -> None:
    """A single-step run's reader carries both of the run's identities.

    ``get_results`` is the one place a view can tell its reader where it
    came from: the workflow run id always rides along, and a one-step
    plan attributes the step's durable ``run_id`` (the executor's
    per-step identity, persisted in ``tool_config``) as the native id.
    With no recorded id the factory receives ``None`` rather than an
    invented one, so a chained config records truthful lineage either
    way.
    """
    factory = RecordingResultsFactory()
    config: dict[str, JSONValue] = {"input": "/data/step-a"}
    if native is not None:
        config["run_id"] = native
    run = make_run(make_memory_repo(identity_plan(_RUN_ID, (config,))), factory)
    assert run.get_results() is factory.sentinel
    assert factory.calls == ["/data/results"]
    assert factory.identities == [(expected, _RUN_ID)]


def test_get_results_passes_no_native_identity_for_multi_step_plans() -> None:
    """A multi-step run's reader is identified by the workflow id alone.

    Steps of one run share a single output root, so no single native id
    identifies the reader; the factory receives ``run_id=None`` while
    each step's own durable id stays readable through
    ``StepRun.tool_config``.
    """
    factory = RecordingResultsFactory()
    plan = identity_plan(_RUN_ID, ({"run_id": "b" * 32}, {"run_id": "c" * 32}))
    run = make_run(make_memory_repo(plan), factory)
    assert [step.tool_config["run_id"] for step in run.steps] == ["b" * 32, "c" * 32]
    assert run.get_results() is factory.sentinel
    assert factory.identities == [(None, _RUN_ID)]


def test_step_run_input_provenance_projects_the_persisted_lineage() -> None:
    """``StepRun.input_provenance`` reads the chained-lineage record.

    A config constructed from a results reader records the input
    reference it stood in for under ``input_provenance``; the executor
    persists that record through the step's ``tool_config``, and this
    read model projects exactly that mapping. A step whose config took
    plain path strings records no lineage and reads as ``{}``.
    """
    lineage: dict[str, JSONValue] = {
        "genetic_data": {
            "kind": "RoarDataset",
            "path": "/data/raw",
            "tool": "convert",
            "run_id": "b" * 32,
            "workflow_run_id": "c" * 32,
        }
    }
    plan = identity_plan(
        _RUN_ID, ({"input": "/data/raw", "input_provenance": lineage},)
    )
    run = make_run(make_memory_repo(plan))
    (step,) = run.steps
    assert step.input_provenance == lineage
    # The same view over a plain two-step plan without lineage records.
    plain = make_run(make_memory_repo())
    assert all(step.input_provenance == {} for step in plain.steps)


def test_get_run_resolves_the_reader_through_the_recorded_tool_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    published_run_factory: Any,
) -> None:
    """Each persisted tool name loads through its bound reader, per call.

    One session-loaded run per tool identity -- gwas, wgr, convert, and the
    run-rooted pairwise-MR binding -- proves a selector-less ``get_run``
    resolves the reader through ``tool_by_name`` plus the reader table
    ``open_results`` consults, at results-construction time rather than
    import time, and that the dispatched factory receives exactly the
    plan's output location.
    """
    for tool_name, sentinel in (
        ("gwas", "gwased"),
        ("wgr", "wgred"),
        ("convert", "converted"),
        ("mr", "mred"),
    ):
        recording = patch_reader(monkeypatch, tool_name, sentinel)
        harness = published_run_factory(tmp_path / f"json-run-{tool_name}")
        harness.publish(make_plan(tool_name=tool_name, run_id=_RUN_ID, provenance={}))
        run = harness.open(_RUN_ID)
        assert run.tool_name == tool_name
        assert run.get_results() == sentinel
        assert recording.calls == ["/data/results"]


#: Recorded-config overrides that mark a persisted Convert run as an export.
#: ``{"to": "roar", "to_plink": True}`` is the shape written by runs that used
#: the removed ``--to-plink`` flag: ``to`` kept its ROAR default while the flag
#: carried the export decision. New configs cannot produce it, so it is
#: built as a raw recorded dictionary, never through ``ConvertConfig``.
_PERSISTED_EXPORT_OVERRIDES = [
    pytest.param({"to": "plink"}, id="explicit-format"),
    pytest.param({"to": "roar", "to_plink": True}, id="historical-to-plink-flag"),
]


@pytest.mark.parametrize("scenario", ["active", "succeeded", "failed"])
@pytest.mark.parametrize("export_overrides", _PERSISTED_EXPORT_OVERRIDES)
def test_get_run_rejects_persisted_convert_export_reader_regardless_of_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    published_run_factory: Any,
    scenario: str,
    export_overrides: Mapping[str, JSONValue],
) -> None:
    """Loaded v2 export plans fail clearly without invoking the ROAR reader.

    The export decision comes from each persisted step config, not transient
    executor state, so another process observes the same contract. Active,
    succeeded, and failed runs all reject identically because reader opening
    remains independent of completion status. The historical
    ``to_plink: true`` record stays classified as an export and its raw keys
    stay readable even though no constructor can write them anymore.
    """
    recorded = {
        **ConvertConfig(output="/data/results", input="/data/genetic.roar").to_dict(),
        **export_overrides,
    }
    base_plan = make_plan(tool_name="convert", run_id=_RUN_ID, provenance={})
    plan = replace(
        base_plan,
        steps=tuple(
            replace(
                step,
                tool_config=cast(Mapping[str, JSONValue], recorded),
            )
            for step in base_plan.steps
        ),
    )
    harness = published_run_factory(tmp_path / f"json-export-{scenario}")
    repository = harness.publish(plan)
    expected_status = drive_run_status(repository, scenario)
    recording = patch_reader(monkeypatch, "convert", "not-a-roar-dataset")

    run = harness.open(_RUN_ID)
    assert run.status is expected_status
    for key, value in export_overrides.items():
        assert run.steps[0].tool_config[key] == value
    with pytest.raises(ValueError, match="Convert export runs have no typed reader"):
        run.get_results()
    assert recording.calls == []


# ---------------------------------------------------------------------------
# RunGroup: eager immutable snapshots with typed filtering
# ---------------------------------------------------------------------------


def make_run_group(
    repositories: Sequence[InMemoryRunStateRepository],
) -> RunGroup[Any]:
    """Build one eager group of one view per repository, reloading by ID.

    The retained loader mirrors the session's: it rebuilds each view from
    its own repository, so a refresh observes state written after the group
    was constructed, and it reloads exactly the requested IDs -- a
    repository that appears later can never be discovered through it.
    """

    def load(run_ids: tuple[str, ...]) -> tuple[ToolRun[Any], ...]:
        by_id = {repo.snapshot().plan.run_id: repo for repo in repositories}
        return tuple(make_run(by_id[run_id]) for run_id in run_ids)

    return RunGroup(
        runs=load(tuple(repo.snapshot().plan.run_id for repo in repositories)),
        loader=load,
    )


def test_run_group_for_tool_selects_members_by_recorded_tool_identity() -> None:
    """``for_tool`` keeps exactly the runs of the selected tool.

    A string selector matches the recorded ``tool_name`` (untyped); a
    handle selector selects by its own tool's identity, which is the same
    value a run's plan records.
    """
    gwas_repo = make_memory_repo(make_plan(tool_name="gwas", run_id="run-1"))
    convert_repo = make_memory_repo(make_plan(tool_name="convert", run_id="run-2"))
    second_gwas_repo = make_memory_repo(make_plan(tool_name="gwas", run_id="run-3"))
    group = make_run_group([gwas_repo, convert_repo, second_gwas_repo])

    selected = group.for_tool("gwas")
    assert selected.get("run-1").tool_name == "gwas"
    assert selected.get("run-3").tool_name == "gwas"
    with pytest.raises(KeyError):
        selected.get("run-2")

    # A handle selector picks by its tool's identity; the session is only
    # the handle's home here, no run executes through it.
    context = SessionContext(state_backend=InMemoryRunStateBackend())
    typed = group.for_tool(context.tools.convert)
    assert typed.get("run-2").tool_name == "convert"
    with pytest.raises(KeyError):
        typed.get("run-1")


def test_run_group_filter_returns_new_groups_from_the_cached_snapshot() -> None:
    """``filter`` selects by each cached view's status, leaving the original.

    The selection reads the cached snapshots, never the repositories, and
    the original group keeps every member.
    """
    succeeded_repo = make_memory_repo(make_plan(run_id="run-1"))
    failed_repo = make_memory_repo(make_plan(run_id="run-2"))
    drive_run_status(succeeded_repo, "succeeded")
    drive_run_status(failed_repo, "failed")
    group = make_run_group([succeeded_repo, failed_repo])

    selected = group.filter(status=ToolRunStatus.SUCCEEDED)
    assert selected.get("run-1").status is ToolRunStatus.SUCCEEDED
    with pytest.raises(KeyError):
        selected.get("run-2")

    assert group.get("run-2").status is ToolRunStatus.FAILED


def test_run_group_get_returns_the_member_or_raises_key_error() -> None:
    """``get`` addresses one member by its run ID and names a miss."""
    repository = make_memory_repo(make_plan(run_id="run-1"))
    group = make_run_group([repository])

    assert group.get("run-1").run_id == "run-1"
    with pytest.raises(KeyError, match="run-2"):
        group.get("run-2")


def test_run_group_refresh_reloads_membership_and_leaves_the_original_untouched() -> (
    None
):
    """``refresh`` reloads exactly the same run IDs through the loader.

    The refreshed group observes state written after the original snapshot,
    the original group's cached views stay untouched, and refresh never
    discovers a run created after the group was built -- only a fresh
    discovery call does.
    """
    repository = make_memory_repo(make_plan(run_id="run-1"))
    group = make_run_group([repository])
    assert group.get("run-1").status is ToolRunStatus.QUEUED

    drive_run_status(repository, "succeeded")

    refreshed = group.refresh()
    assert refreshed is not group
    assert refreshed.get("run-1").status is ToolRunStatus.SUCCEEDED
    assert group.get("run-1").status is ToolRunStatus.QUEUED

    # A repository that appears later is absent from every refresh: the
    # loader reloads the group's own membership only.
    make_memory_repo(make_plan(run_id="run-2"))
    reloaded = refreshed.refresh()
    assert reloaded.get("run-1").status is ToolRunStatus.SUCCEEDED
    with pytest.raises(KeyError):
        reloaded.get("run-2")


# ---------------------------------------------------------------------------
# Durable-only polling: session-loaded JSON runs
# ---------------------------------------------------------------------------


def test_loaded_run_refreshes_state_written_by_the_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    published_run_factory: Any,
) -> None:
    """A session-loaded JSON run observes cross-process transitions and
    constructs results.
    """
    harness = published_run_factory(tmp_path / "state")
    repository = harness.publish(make_plan(run_id=_RUN_ID))
    recording = patch_reader(monkeypatch, "gwas", "gwased")
    run = harness.open(_RUN_ID)
    assert run.status is ToolRunStatus.QUEUED

    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.SUBMITTED,
            timestamp=T0,
            backend_id="backend-7",
            process_id=1234,
        ),
    )
    run.refresh()
    assert run.status is ToolRunStatus.RUNNING
    assert run.steps[0].status is InvocationStatus.SUBMITTED
    assert run.steps[0].process_id == 1234

    # Results construct while the run is active in "another process".
    assert run.get_results() == "gwased"
    assert recording.calls == ["/data/results"]

    repository.transition(
        "step-a",
        StepTransition(
            status=InvocationStatus.SUCCEEDED,
            timestamp=T0 + timedelta(seconds=1),
            exit_code=0,
        ),
    )
    repository.transition(
        "step-b",
        StepTransition(
            status=InvocationStatus.FAILED,
            timestamp=T0,
            exit_code=3,
        ),
    )
    run.refresh()
    assert run.status is ToolRunStatus.FAILED
    assert run.steps[0].status is InvocationStatus.SUCCEEDED
    assert run.steps[1].status is InvocationStatus.FAILED
    assert run.get_results() == "gwased"
    assert recording.calls == ["/data/results", "/data/results"]


def test_reopened_run_poll_returns_self_when_writer_reaches_terminal_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    published_run_factory: Any,
) -> None:
    """A reopened durable-only run needs no local completion primitive, only
    terminal state.
    """
    harness = published_run_factory(tmp_path / "state")
    repository = harness.publish(make_plan(run_id=_RUN_ID))
    run = harness.open(_RUN_ID)
    assert run.status is ToolRunStatus.QUEUED

    waiting = threading.Event()
    written = threading.Event()
    slept: list[float] = []

    def writer() -> None:
        """The atomic JSON writer starts once the poller is waiting, then finishes."""
        try:
            if not waiting.wait(timeout=10):
                return
            drive_run_status(repository, "succeeded")
        finally:
            written.set()

    def contingent_sleep(seconds: float) -> None:
        slept.append(seconds)
        waiting.set()
        if not written.wait(timeout=10):
            raise RuntimeError("poll_for_completion did not converge")

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    monkeypatch.setattr(runs_module, "_sleep", contingent_sleep, raising=False)
    result = run.poll_for_completion(poll_interval=1.0)
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert result is run
    assert slept == [1.0]
    assert run.status is ToolRunStatus.SUCCEEDED
    assert all(step.status is InvocationStatus.SUCCEEDED for step in run.steps)


def test_reopened_run_poll_timeout_is_monotonic_and_never_mutates_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    published_run_factory: Any,
) -> None:
    """A writer that stops in a nonterminal state produces bounded
    TimeoutErrors: the monotonic timeout bounds every wait and never mutates
    state.
    """
    harness = published_run_factory(tmp_path / "state")
    repository = harness.publish(make_plan(run_id=_RUN_ID))
    run = harness.open(_RUN_ID)

    clock = SteppingClock(start=0.0, step=1.0)
    slept: list[float] = []
    monkeypatch.setattr(runs_module, "_monotonic", clock, raising=False)
    monkeypatch.setattr(
        runs_module, "_sleep", lambda seconds: slept.append(seconds), raising=False
    )

    with pytest.raises(TimeoutError):
        run.poll_for_completion(timeout=2.5, poll_interval=1.0)
    # One monotonic deadline; every wait is bounded by the remaining time.
    assert slept == [1.0, 0.5]
    # Repeated waits stay deterministic and still mutate nothing.
    with pytest.raises(TimeoutError):
        run.poll_for_completion(timeout=2.5, poll_interval=1.0)
    assert slept == [1.0, 0.5, 1.0, 0.5]
    snapshot = repository.snapshot()
    assert snapshot.status is ToolRunStatus.QUEUED
    assert all(step.status is InvocationStatus.QUEUED for step in snapshot.steps)


# ---------------------------------------------------------------------------
# Local completion polling: future-backed runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("coordinator persistence failed"),
        KeyboardInterrupt(),
        SystemExit(7),
    ],
    ids=["runtime-error", "keyboard-interrupt", "system-exit"],
)
def test_local_poll_reraises_the_exact_coordinator_exception_before_any_wait(
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException,
) -> None:
    """An exceptional future surfaces identically even with queued steps
    left: coordinator ``BaseException`` identity is preserved across repeated
    waits.
    """
    repository = make_memory_repo()
    completion = Future[None]()
    completion.set_exception(failure)
    run = make_run(repository, completion=completion)

    slept: list[float] = []
    monkeypatch.setattr(
        runs_module, "_sleep", lambda seconds: slept.append(seconds), raising=False
    )

    with pytest.raises(type(failure)) as first:
        run.poll_for_completion(poll_interval=1.0)
    assert first.value is failure
    with pytest.raises(type(failure)) as second:
        run.poll_for_completion(poll_interval=1.0)
    assert second.value is failure
    assert slept == []
    assert completion.done() and not completion.cancelled()
    assert all(
        step.status is InvocationStatus.QUEUED for step in repository.snapshot().steps
    )


def test_local_poll_observes_exception_set_during_final_completion_check() -> None:
    """A completion race cannot turn an exceptional outcome into success."""
    repository = make_memory_repo()
    drive_run_status(repository, "succeeded")
    failure = RuntimeError("coordinator failed after its first observation")
    completion = ExceptionalOnSecondDoneFuture(failure)
    run = make_run(repository, completion=completion)

    with pytest.raises(RuntimeError) as raised:
        run.poll_for_completion(timeout=0.0)

    assert raised.value is failure


def test_completed_future_does_not_return_until_durable_state_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Completion-ordering race: future success alone never returns; a
    refreshed terminal snapshot must follow.

    The worker may settle the future before the caller observes the run;
    polling continues until every durable step is terminal.
    """
    repository = make_memory_repo()
    completion = Future[None]()
    completion.set_result(None)
    reader = ObservingReader(repository.reader())
    run = ToolRun(
        context=ToolRunContext(reader=reader),
        results_factory=RecordingResultsFactory(),
        _completion=completion,
    )

    writer_finished = threading.Event()

    def writer() -> None:
        try:
            if not reader.refreshed.wait(timeout=10):
                return
            drive_run_status(repository, "succeeded")
        finally:
            writer_finished.set()

    slept: list[float] = []
    monkeypatch.setattr(
        runs_module, "_sleep", lambda seconds: slept.append(seconds), raising=False
    )
    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    try:
        result = run.poll_for_completion(poll_interval=1.0)
    finally:
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert result is run
    # The writer cannot transition until refresh has observed queued state,
    # proving successful future completion alone did not permit an early return.
    assert ToolRunStatus.QUEUED in reader.observed_statuses
    # ToolRun's post-refresh cache is authoritative. ObservingReader's extra
    # snapshot read can race a writer transition after refresh returns.
    assert run.status is ToolRunStatus.SUCCEEDED
    assert slept == []


def test_terminal_durable_state_does_not_return_until_the_future_completes() -> None:
    """The other future-backed completion-ordering race: terminal steps alone
    never return a local run; the future must settle.

    This also proves the wait wakes and re-observes after completion: the
    return requires exactly the second refreshed pass.
    """
    repository = make_memory_repo()
    drive_run_status(repository, "succeeded")
    completion = Future[None]()
    reader = ObservingReader(repository.reader())
    run = ToolRun(
        context=ToolRunContext(reader=reader),
        results_factory=RecordingResultsFactory(),
        _completion=completion,
    )
    # Construction refreshed once; clear the event so the completer reacts
    # to the polling loop's own observation passes, not the construction
    # read, keeping the "second refreshed pass" invariant deterministic.
    reader.refreshed.clear()

    def completer() -> None:
        reader.refreshed.wait(timeout=10)
        completion.set_result(None)

    thread = threading.Thread(target=completer, daemon=True)
    thread.start()
    try:
        result = run.poll_for_completion(poll_interval=10.0)
    finally:
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert completion.done() and not completion.cancelled()
    assert result is run
    assert reader.refresh_calls == 3  # construction + two poll passes
    assert reader.observed_statuses == [
        ToolRunStatus.SUCCEEDED,
        ToolRunStatus.SUCCEEDED,
        ToolRunStatus.SUCCEEDED,
    ]


def test_completed_local_run_returns_itself_on_repeated_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retained successful completion makes every later wait deterministic."""
    repository = make_memory_repo()
    drive_run_status(repository, "succeeded")
    completion = Future[None]()
    completion.set_result(None)
    reader = CountingReader(repository.reader())
    run = ToolRun(
        context=ToolRunContext(reader=reader),
        results_factory=RecordingResultsFactory(),
        _completion=completion,
    )

    slept: list[float] = []
    monkeypatch.setattr(
        runs_module, "_sleep", lambda seconds: slept.append(seconds), raising=False
    )

    assert run.poll_for_completion(poll_interval=1.0) is run
    assert run.poll_for_completion(poll_interval=1.0) is run
    assert reader.refresh_calls == 3  # construction + one per completed wait
    assert slept == []


# ---------------------------------------------------------------------------
# Polling timeouts, validation, and interruption
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backing", ["reopened", "local"])
def test_zero_timeout_allows_an_already_completed_run_to_return(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    published_run_factory: Any,
    backing: str,
) -> None:
    """Zero-timeout observation: with the deadline at zero, the observed
    terminal state still returns.
    """
    reader: CountingReader | None = None
    if backing == "reopened":
        harness = published_run_factory(tmp_path / "state")
        repository = harness.publish(make_plan(run_id=_RUN_ID))
        run = harness.open(_RUN_ID)
    else:
        repository = make_memory_repo()
        completion = Future[None]()
        completion.set_result(None)
        reader = CountingReader(repository.reader())
        run = ToolRun(
            context=ToolRunContext(reader=reader),
            results_factory=RecordingResultsFactory(),
            _completion=completion,
        )
    drive_run_status(repository, "succeeded")

    slept: list[float] = []
    monkeypatch.setattr(
        runs_module, "_sleep", lambda seconds: slept.append(seconds), raising=False
    )

    assert run.poll_for_completion(timeout=0.0, poll_interval=1.0) is run
    assert slept == []
    if reader is not None:
        assert reader.refresh_calls == 2  # construction + one observation


def test_zero_timeout_refreshes_cached_json_state_before_local_success(
    tmp_path: Path,
) -> None:
    """A local JSON run projects a terminal refresh before its zero deadline."""
    directory = tmp_path / "json-run"
    repository = make_json_repo(directory)
    reader = repository.reader()
    completion = Future[None]()
    run = ToolRun(
        context=ToolRunContext(reader=reader),
        results_factory=RecordingResultsFactory(),
        _completion=completion,
    )
    assert run.status is ToolRunStatus.QUEUED

    drive_run_status(repository, "succeeded")
    completion.set_result(None)

    assert run.poll_for_completion(timeout=0.0) is run
    assert run.status is ToolRunStatus.SUCCEEDED
    assert all(step.status is InvocationStatus.SUCCEEDED for step in run.steps)


@pytest.mark.parametrize("backing", ["reopened", "local"])
def test_zero_timeout_observes_once_then_raises_without_waiting_or_mutating(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    published_run_factory: Any,
    backing: str,
) -> None:
    """Zero-timeout observation: an incomplete run with a zero timeout makes
    one observation and raises.
    """
    reader: CountingReader | None = None
    completion: Future[None] | None = None
    if backing == "reopened":
        harness = published_run_factory(tmp_path / "state")
        repository = harness.publish(make_plan(run_id=_RUN_ID))
        run = harness.open(_RUN_ID)
    else:
        repository = make_memory_repo()
        completion = Future[None]()
        reader = CountingReader(repository.reader())
        run = ToolRun(
            context=ToolRunContext(reader=reader),
            results_factory=RecordingResultsFactory(),
            _completion=completion,
        )

    slept: list[float] = []
    monkeypatch.setattr(
        runs_module, "_sleep", lambda seconds: slept.append(seconds), raising=False
    )

    with pytest.raises(TimeoutError):
        run.poll_for_completion(timeout=0.0, poll_interval=1.0)
    assert slept == []
    if reader is not None:
        assert reader.refresh_calls == 2  # construction + one observation
    if completion is not None:
        assert not completion.done()
        assert not completion.cancelled()
    snapshot = repository.snapshot()
    assert snapshot.status is ToolRunStatus.QUEUED
    assert all(step.status is InvocationStatus.QUEUED for step in snapshot.steps)


@pytest.mark.parametrize(
    "invalid_timeout",
    [True, "5.0", math.nan, math.inf, -math.inf, -0.5],
)
def test_poll_rejects_invalid_timeouts_before_any_observation(
    invalid_timeout: object,
) -> None:
    """Input validation first: booleans, strings, non-finite, and negative
    timeouts fail validation before any observation.
    """
    repository = make_memory_repo()
    reader = CountingReader(repository.reader())
    run = ToolRun(
        context=ToolRunContext(reader=reader),
        results_factory=RecordingResultsFactory(),
    )
    with pytest.raises(ValueError):
        run.poll_for_completion(timeout=cast(Any, invalid_timeout), poll_interval=1.0)
    assert reader.refresh_calls == 1  # construction only; no poll observation


@pytest.mark.parametrize(
    "invalid_interval",
    [True, "1.0", math.nan, math.inf, -math.inf, 0, 0.0, -0.05],
)
def test_poll_rejects_invalid_intervals_before_any_observation(
    invalid_interval: object,
) -> None:
    """Input validation first: intervals must be finite numbers greater than
    zero.
    """
    repository = make_memory_repo()
    reader = CountingReader(repository.reader())
    run = ToolRun(
        context=ToolRunContext(reader=reader),
        results_factory=RecordingResultsFactory(),
    )
    with pytest.raises(ValueError):
        run.poll_for_completion(poll_interval=cast(Any, invalid_interval))
    assert reader.refresh_calls == 1  # construction only; no poll observation


def test_reopened_run_wait_interrupt_propagates_without_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    published_run_factory: Any,
) -> None:
    """Caller interruption never cancels, completes, or mutates anything: a
    caller KeyboardInterrupt at the sleep boundary leaves durable state alone.
    """
    harness = published_run_factory(tmp_path / "state")
    repository = harness.publish(make_plan(run_id=_RUN_ID))
    run = harness.open(_RUN_ID)

    slept: list[float] = []

    def interrupting_sleep(seconds: float) -> None:
        slept.append(seconds)
        raise KeyboardInterrupt

    monkeypatch.setattr(runs_module, "_sleep", interrupting_sleep, raising=False)
    with pytest.raises(KeyboardInterrupt):
        run.poll_for_completion(poll_interval=1.0)
    assert slept == [1.0]
    snapshot = repository.snapshot()
    assert snapshot.status is ToolRunStatus.QUEUED
    assert all(step.status is InvocationStatus.QUEUED for step in snapshot.steps)


def test_local_run_wait_interrupt_propagates_without_settling_the_future(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Caller interruption never cancels, completes, or mutates anything:
    interrupting a local wait never settles the completion future.
    """
    repository = make_memory_repo()
    completion = InterruptingResultFuture()
    run = make_run(repository, completion=completion)

    slept: list[float] = []
    monkeypatch.setattr(
        runs_module, "_sleep", lambda seconds: slept.append(seconds), raising=False
    )

    with pytest.raises(KeyboardInterrupt):
        run.poll_for_completion(poll_interval=1.0)
    assert slept == []
    assert not completion.done()
    assert not completion.cancelled()
    snapshot = repository.snapshot()
    assert snapshot.status is ToolRunStatus.QUEUED
    assert all(step.status is InvocationStatus.QUEUED for step in snapshot.steps)


# ---------------------------------------------------------------------------
# Incoherent state rejection
# ---------------------------------------------------------------------------


def test_tool_run_rejects_step_output_paths_inconsistent_with_the_plan() -> None:
    """A step whose output disagrees with the plan is corrupt state:
    incoherent planned output paths are rejected before any results
    construction.
    """
    repository = make_memory_repo()
    coherent = repository.snapshot()
    mismatched = RunSnapshot(
        plan=coherent.plan,
        status=coherent.status,
        steps=(
            replace(coherent.steps[0], output_path="/somewhere/else"),
            coherent.steps[1],
        ),
    )
    factory = RecordingResultsFactory()
    with pytest.raises(RuntimeError, match="output"):
        ToolRun(
            context=ToolRunContext(reader=SeededReader(mismatched)),
            results_factory=factory,
        )
    assert factory.calls == []


def test_tool_run_rejects_identity_and_order_tampering() -> None:
    """Reordered steps and foreign run identities are corrupt state."""
    repository = make_memory_repo()
    coherent = repository.snapshot()
    reordered = RunSnapshot(
        plan=coherent.plan,
        status=coherent.status,
        steps=tuple(reversed(coherent.steps)),
    )
    with pytest.raises(RuntimeError, match="plan"):
        ToolRun(
            context=ToolRunContext(reader=SeededReader(reordered)),
            results_factory=RecordingResultsFactory(),
        )
    foreign_run_id = RunSnapshot(
        plan=coherent.plan,
        status=coherent.status,
        steps=(replace(coherent.steps[0], run_id="run-2"), coherent.steps[1]),
    )
    with pytest.raises(RuntimeError, match="run_id"):
        ToolRun(
            context=ToolRunContext(reader=SeededReader(foreign_run_id)),
            results_factory=RecordingResultsFactory(),
        )


def test_failed_refresh_keeps_the_previous_coherent_snapshot() -> None:
    """A refresh that fails validation replaces nothing."""
    repository = make_memory_repo()
    seeded = SeededReader(repository.snapshot())
    run = ToolRun(
        context=ToolRunContext(reader=seeded),
        results_factory=RecordingResultsFactory(),
    )
    assert run.status is ToolRunStatus.QUEUED
    coherent = repository.snapshot()
    seeded.current = RunSnapshot(
        plan=coherent.plan,
        status=coherent.status,
        steps=(
            replace(coherent.steps[0], output_path="/somewhere/else"),
            coherent.steps[1],
        ),
    )
    with pytest.raises(RuntimeError, match="output"):
        run.refresh()
    assert run.status is ToolRunStatus.QUEUED
    assert [step.step_key for step in run.steps] == ["step-a", "step-b"]
