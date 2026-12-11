"""Shared transition rules and backend-specific run-state contracts."""

from __future__ import annotations

import itertools
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from itertools import product
from pathlib import Path
from typing import Any, cast

import pytest

from empiroar.workflows import state as workflows_state
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.model import (
    InvocationError,
    InvocationStatus,
    JSONValue,
    PlannedStep,
    StepTransition,
    TERMINAL_INVOCATION_STATUSES,
    ToolCommand,
    ToolExecutionPlan,
    ToolRunStatus,
)
from empiroar.workflows.state import (
    InMemoryRunStateBackend,
    InMemoryRunStateRepository,
    JsonRunStateBackend,
    JsonRunStateRepository,
    RunStateBackend,
    RunStateRepository,
    prepare_transition,
)


def _memory_repository(state_dir: str) -> RunStateRepository:
    """Construct one path-free in-memory repository.

    The suite hands every factory one unused directory; the in-memory
    repository deliberately ignores it because it has no filesystem state.
    """
    return InMemoryRunStateRepository()


REPOSITORY_FACTORIES: dict[str, Callable[[str], RunStateRepository]] = {
    "memory": _memory_repository,
    "json": JsonRunStateRepository,
}

T0 = datetime(2026, 9, 16, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def pinned_repository_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Freeze the repository clock just before T0.

    The contract suite drives transitions at T0 and later; pinning the
    initialization clock keeps every transition timestamp at or after the
    queued timestamp, which the JSON implementation's coherent-timeline
    validation requires (transitions timestamped before initialization
    would be genuinely incoherent state).
    """
    monkeypatch.setattr(workflows_state, "_utc_now", lambda: T0 - timedelta(minutes=1))


ALL_STATUSES = tuple(InvocationStatus)

ALLOWED_EDGES: frozenset[tuple[InvocationStatus, InvocationStatus]] = frozenset(
    {
        (InvocationStatus.QUEUED, InvocationStatus.SUBMITTED),
        (InvocationStatus.QUEUED, InvocationStatus.FAILED),
        (InvocationStatus.QUEUED, InvocationStatus.CANCELLED),
        (InvocationStatus.QUEUED, InvocationStatus.UNKNOWN),
        (InvocationStatus.SUBMITTED, InvocationStatus.RUNNING),
        (InvocationStatus.SUBMITTED, InvocationStatus.SUCCEEDED),
        (InvocationStatus.SUBMITTED, InvocationStatus.FAILED),
        (InvocationStatus.SUBMITTED, InvocationStatus.CANCELLED),
        (InvocationStatus.SUBMITTED, InvocationStatus.UNKNOWN),
        (InvocationStatus.RUNNING, InvocationStatus.SUCCEEDED),
        (InvocationStatus.RUNNING, InvocationStatus.FAILED),
        (InvocationStatus.RUNNING, InvocationStatus.CANCELLED),
        (InvocationStatus.RUNNING, InvocationStatus.UNKNOWN),
    }
)

# Deterministic, single-source case lists for class-level parameterization:
# the ids are derived from the same concrete list as the parameters, so no
# fixture pair can ever collect out of step with its test id.
ALLOWED_EDGE_CASES: list[tuple[InvocationStatus, InvocationStatus]] = sorted(
    ALLOWED_EDGES, key=lambda edge: (edge[0].value, edge[1].value)
)

# Every (source, target) pair not listed as allowed must be rejected.
FORBIDDEN_EDGE_CASES: list[tuple[InvocationStatus, InvocationStatus]] = sorted(
    (source, target)
    for source, target in product(ALL_STATUSES, ALL_STATUSES)
    if (source, target) not in ALLOWED_EDGES
)


# Valid evidence for one destination status; incompatible evidence is
# rejected by the shared validator.
def evidence_for(status: InvocationStatus, index: int = 1) -> dict[str, Any]:
    if status is InvocationStatus.SUBMITTED:
        return {"backend_id": "backend-p", "process_id": 5500}
    if status is InvocationStatus.RUNNING:
        return {"backend_id": "backend-p", "process_id": 5500}
    if status is InvocationStatus.SUCCEEDED:
        return {"exit_code": 0, "duration_seconds": index + 1.0}
    if status is InvocationStatus.FAILED:
        return {"exit_code": index + 1, "duration_seconds": index + 1.0}
    if status is InvocationStatus.CANCELLED:
        return {"termination_signal": 15}
    if status is InvocationStatus.UNKNOWN:
        return {"error": InvocationError("TestBackendError", "state is ambiguous")}
    if status is InvocationStatus.QUEUED:
        return {}
    raise AssertionError(f"no evidence defined for {status}")


# Shortest allowed path that drives one step from its queued initial state to
# each status. Every step below goes through repository transitions, so every
# forbidden-edge, precedence, and projection scenario exercises repository
# code rather than failing inside the fixture helpers.
SHORTEST_PATHS: dict[InvocationStatus, tuple[InvocationStatus, ...]] = {
    InvocationStatus.QUEUED: (),
    InvocationStatus.SUBMITTED: (InvocationStatus.SUBMITTED,),
    InvocationStatus.RUNNING: (
        InvocationStatus.SUBMITTED,
        InvocationStatus.RUNNING,
    ),
    InvocationStatus.SUCCEEDED: (
        InvocationStatus.SUBMITTED,
        InvocationStatus.SUCCEEDED,
    ),
    InvocationStatus.FAILED: (InvocationStatus.FAILED,),
    InvocationStatus.CANCELLED: (InvocationStatus.CANCELLED,),
    InvocationStatus.UNKNOWN: (InvocationStatus.UNKNOWN,),
}

# Evidence carried by the *destination* transition in projection and exact
# repeat tests. The values deliberately differ from evidence_for so those
# tests pin the transitioning call's own payload and retained prior evidence.
PROJECTION_EVIDENCE: dict[InvocationStatus, dict[str, Any]] = {
    InvocationStatus.SUBMITTED: {"backend_id": "backend-p", "process_id": 5500},
    InvocationStatus.RUNNING: {"backend_id": "backend-p", "process_id": 5500},
    InvocationStatus.SUCCEEDED: {
        "exit_code": 0,
        "duration_seconds": 1.25,
        "stdout_location": "/logs/success-out.log",
        "stderr_location": "/logs/success-err.log",
    },
    InvocationStatus.FAILED: {
        "exit_code": 3,
        "duration_seconds": 2.5,
        "stdout_location": "/logs/fail-out.log",
        "stderr_location": "/logs/fail-err.log",
        "error": InvocationError("NativeFailure", "step failed"),
    },
    InvocationStatus.CANCELLED: {
        "termination_signal": 15,
        "stderr_location": "/logs/cancel-err.log",
        "error": InvocationError("Cancelled", "cancelled by operator"),
    },
    InvocationStatus.UNKNOWN: {
        "error": InvocationError("StateLoss", "outcome unknown")
    },
}

# (destination, pre-chain) cases shared by idempotency and projection tests.
PROJECTION_CASES: list[tuple[InvocationStatus, tuple[InvocationStatus, ...]]] = [
    (InvocationStatus.SUBMITTED, ()),
    (InvocationStatus.RUNNING, (InvocationStatus.SUBMITTED,)),
    (
        InvocationStatus.SUCCEEDED,
        (InvocationStatus.SUBMITTED, InvocationStatus.RUNNING),
    ),
    (
        InvocationStatus.FAILED,
        (InvocationStatus.SUBMITTED, InvocationStatus.RUNNING),
    ),
    (
        InvocationStatus.CANCELLED,
        (InvocationStatus.SUBMITTED, InvocationStatus.RUNNING),
    ),
    (
        InvocationStatus.UNKNOWN,
        (InvocationStatus.SUBMITTED, InvocationStatus.RUNNING),
    ),
]

_TIMESTAMP_FIELD_BY_STATUS: dict[InvocationStatus, str] = {
    InvocationStatus.QUEUED: "queued_at",
    InvocationStatus.SUBMITTED: "submitted_at",
    InvocationStatus.RUNNING: "running_at",
    InvocationStatus.SUCCEEDED: "succeeded_at",
    InvocationStatus.FAILED: "failed_at",
    InvocationStatus.CANCELLED: "cancelled_at",
    InvocationStatus.UNKNOWN: "unknown_at",
}

_EVIDENCE_FIELD_NAMES: tuple[str, ...] = (
    "backend_id",
    "process_id",
    "exit_code",
    "termination_signal",
    "duration_seconds",
    "stdout_location",
    "stderr_location",
    "error",
)


def make_command(
    step_key: str,
    argv: Sequence[str] | None = None,
    env: dict[str, str] | None = None,
) -> ToolCommand:
    return ToolCommand(
        step_key=step_key,
        argv=tuple(argv or (f"tool-{step_key}",)),
        env=env or {"X": "y"},
    )


def make_step(
    step_key: str,
    tool_config: Mapping[str, JSONValue] | None = None,
    argv: Sequence[str] | None = None,
) -> PlannedStep:
    return PlannedStep(
        step_key=step_key,
        tool_config=tool_config or {"input": f"/data/{step_key}"},
        command=make_command(step_key, argv=argv),
    )


def make_plan(
    steps: Sequence[str] = ("step-a", "step-b", "step-c"),
    run_id: str = "run-1",
) -> ToolExecutionPlan:
    return ToolExecutionPlan(
        run_id=run_id,
        tool_name="gwas",
        output_path="/data/results",
        provenance={"strategy": "gwas", "options": {"batch_size": 1}},
        invoker_type="subprocess",
        invoker_config={"executable": "empiroar"},
        steps=tuple(make_step(key) for key in steps),
    )


def make_deep_plan() -> ToolExecutionPlan:
    """A plan whose config containers nest mutable dicts and lists several
    levels deep, built fresh so detachment tests can mutate the sources."""
    return ToolExecutionPlan(
        run_id="run-1",
        tool_name="gwas",
        output_path="/data/results",
        provenance={
            "strategy": "gwas",
            "options": {
                "axes": ["sample_set"],
                "chunks": {"odd": [3, 5]},
                "tiers": {"high": {"flags": ["a", "b"], "count": 2}},
            },
        },
        invoker_type="subprocess",
        invoker_config={"executable": "empiroar", "tuning": {"retries": [0, 1]}},
        steps=tuple(
            PlannedStep(
                step_key=key,
                tool_config={"input": f"/data/{key}", "nested": {"items": [[1], 2]}},
                command=ToolCommand(
                    step_key=key,
                    argv=cast(tuple[str, ...], [f"tool-{key}", "gwas"]),
                    env={"FLAG": "x"},
                ),
            )
            for key in ("step-a", "step-b")
        ),
    )


def make_transition(
    status: InvocationStatus,
    timestamp: datetime = T0,
    **evidence: Any,
) -> StepTransition:
    return StepTransition(status=status, timestamp=timestamp, **evidence)


def reach_status(
    repo: RunStateRepository, step_key: str, status: InvocationStatus
) -> None:
    """Drive one step from its queued initial state to ``status``.

    Every status is reachable from queued through the shortest allowed chain
    (``SHORTEST_PATHS``); each hop is a real repository transition so the
    repository, not the fixture helper, rejects any illegal hop.
    """
    for offset, path_status in enumerate(SHORTEST_PATHS[status]):
        repo.transition(
            step_key,
            make_transition(
                path_status,
                T0 + timedelta(seconds=offset),
                **evidence_for(path_status, index=offset),
            ),
        )


@pytest.fixture
def repository_factory(
    request: pytest.FixtureRequest,
) -> Callable[[str], RunStateRepository]:
    # Both repositories call prepare_transition; exercise its matrices only
    # in memory. Opt into both kinds for contracts implemented separately by
    # each repository, such as snapshot construction and reader isolation.
    return REPOSITORY_FACTORIES[getattr(request, "param", "memory")]


both_repositories = pytest.mark.parametrize(
    "repository_factory", tuple(REPOSITORY_FACTORIES), indirect=True
)


@pytest.fixture()
def repository_builder(
    repository_factory: Callable[[str], RunStateRepository], tmp_path
) -> Callable[[], RunStateRepository]:
    """Build one fresh, uninitialized repository in an unused directory."""
    counter = itertools.count()

    def build() -> RunStateRepository:
        directory = tmp_path / f"state-{next(counter)}"
        return repository_factory(str(directory))

    return build


@both_repositories
class TestInitialization:
    """``initialize`` publishes one immutable queued snapshot per planned step."""

    def test_initialization_creates_one_queued_snapshot_per_step(
        self,
        repository_builder: Callable[[], RunStateRepository],
    ) -> None:
        plan = make_plan()
        repo = repository_builder()
        repo.initialize(plan)

        snapshot = repo.snapshot()
        assert snapshot.status is ToolRunStatus.QUEUED
        assert [step.step_key for step in snapshot.steps] == [
            step.step_key for step in plan.steps
        ]
        for step, planned in zip(snapshot.steps, plan.steps):
            assert step.run_id == plan.run_id
            assert step.tool_name == plan.tool_name
            assert step.output_path == plan.output_path
            assert step.status is InvocationStatus.QUEUED
            assert dict(step.tool_config) == dict(planned.tool_config)
            assert step.command == planned.command
            assert step.queued_at is not None
            assert step.submitted_at is None
            assert step.running_at is None
            assert step.succeeded_at is None
            assert step.failed_at is None
            assert step.cancelled_at is None
            assert step.unknown_at is None
            assert step.backend_id is None
            assert step.process_id is None
            assert step.exit_code is None
            assert step.termination_signal is None
            assert step.duration_seconds is None
            assert step.stdout_location is None
            assert step.stderr_location is None
            assert step.error is None

    def test_initialization_uses_timezone_aware_utc_queued_timestamp(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        for step in repo.snapshot().steps:
            assert step.queued_at.tzinfo is not None
            assert step.queued_at.utcoffset() == timedelta(0)


@pytest.mark.parametrize(
    "source,target",
    ALLOWED_EDGE_CASES,
    ids=[f"{s.value}-to-{t.value}" for s, t in ALLOWED_EDGE_CASES],
)
class TestAllowedEdges:
    """Only the exact allowed status edges transition."""

    def test_allowed_edge_transitions(
        self,
        repository_builder: Callable[[], RunStateRepository],
        source: InvocationStatus,
        target: InvocationStatus,
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        reach_status(repo, "step-a", source)
        repo.transition(
            "step-a",
            make_transition(target, T0 + timedelta(seconds=2), **evidence_for(target)),
        )
        assert repo.get_step("step-a").status is target


# Every (source, target) pair not listed as allowed must be rejected. The
# cases and their ids come from one deterministic sorted list, so collection
# can never pair a case with a different case's id.


@pytest.mark.parametrize(
    "source,target",
    FORBIDDEN_EDGE_CASES,
    ids=[f"{s.value}-to-{t.value}" for s, t in FORBIDDEN_EDGE_CASES],
)
class TestForbiddenEdges:
    """All status edges other than the exact allowed ones are rejected."""

    def test_forbidden_or_self_edge_rejected(
        self,
        repository_builder: Callable[[], RunStateRepository],
        source: InvocationStatus,
        target: InvocationStatus,
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        reach_status(repo, "step-a", source)
        before = repo.snapshot()
        with pytest.raises(ValueError):
            repo.transition(
                "step-a",
                make_transition(
                    target, T0 + timedelta(seconds=2), **evidence_for(target)
                ),
            )
        assert repo.snapshot() == before


class TestChangedRepeatEvidence:
    @pytest.mark.parametrize(
        "changed_kwargs",
        [
            {"backend_id": "other-backend"},
            {"process_id": 42},
            {"exit_code": 7},
            {"termination_signal": 9},
            {"duration_seconds": 3.0},
            {"stdout_location": "/logs/other-out.log"},
            {"stderr_location": "/logs/other-err.log"},
            {"stdout_location": None},
            {"stderr_location": None},
            {"duration_seconds": None},
            {"error": InvocationError("OtherError", "different")},
            {"error": None},
        ],
        ids=lambda kwargs: repr(kwargs),
    )
    def test_repeating_transition_with_changed_evidence_rejected(
        self,
        repository_builder: Callable[[], RunStateRepository],
        changed_kwargs: dict[str, object],
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.FAILED,
                T0,
                exit_code=1,
                duration_seconds=2.0,
                backend_id="b1",
                process_id=11,
                stdout_location="/logs/out.log",
                stderr_location="/logs/err.log",
                error=InvocationError("TypeA", "first"),
            ),
        )
        evidence = {
            "exit_code": 1,
            "duration_seconds": 2.0,
            "backend_id": "b1",
            "process_id": 11,
            "stdout_location": "/logs/out.log",
            "stderr_location": "/logs/err.log",
            "error": InvocationError("TypeA", "first"),
        }
        evidence.update(changed_kwargs)
        before = repo.snapshot()
        with pytest.raises(ValueError):
            repo.transition(
                "step-a", make_transition(InvocationStatus.FAILED, T0, **evidence)
            )
        assert repo.snapshot() == before


@pytest.mark.parametrize(
    "destination,pre_chain",
    PROJECTION_CASES,
    ids=[f"exact-repeat-{dest.value}" for dest, _ in PROJECTION_CASES],
)
class TestExactRepeatIdempotency:
    """An exact repeat is a no-op for every legal transition destination."""

    def test_only_exact_repeat_is_idempotent(
        self,
        repository_builder: Callable[[], RunStateRepository],
        destination: InvocationStatus,
        pre_chain: tuple[InvocationStatus, ...],
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        for offset, status in enumerate(pre_chain):
            repo.transition(
                "step-a",
                make_transition(
                    status,
                    T0 + timedelta(seconds=offset),
                    **evidence_for(status, index=offset),
                ),
            )
        transition = make_transition(
            destination,
            T0 + timedelta(seconds=len(pre_chain)),
            **PROJECTION_EVIDENCE[destination],
        )
        repo.transition("step-a", transition)
        once = repo.snapshot()
        repo.transition("step-a", transition)
        assert repo.snapshot() == once
        assert repo.get_step("step-a").status is destination

        with pytest.raises(ValueError):
            repo.transition(
                "step-a",
                make_transition(
                    destination,
                    transition.timestamp + timedelta(seconds=5),
                    **PROJECTION_EVIDENCE[destination],
                ),
            )
        assert repo.snapshot() == once


@pytest.mark.parametrize(
    "destination,pre_chain",
    PROJECTION_CASES,
    ids=[f"projection-{dest.value}" for dest, _ in PROJECTION_CASES],
)
class TestTransitionProjection:
    """A transition sets exactly its destination timestamp and evidence; and
    terminal timestamps are mutually exclusive."""

    def test_destination_sets_only_its_timestamp_and_evidence(
        self,
        repository_builder: Callable[[], RunStateRepository],
        destination: InvocationStatus,
        pre_chain: tuple[InvocationStatus, ...],
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        expected_evidence: dict[str, object] = {}
        for offset, status in enumerate(pre_chain):
            chain_evidence = evidence_for(status, index=offset)
            expected_evidence.update(chain_evidence)
            repo.transition(
                "step-a",
                make_transition(
                    status,
                    T0 + timedelta(seconds=offset),
                    **chain_evidence,
                ),
            )
        destination_timestamp = T0 + timedelta(seconds=len(pre_chain))
        destination_evidence = PROJECTION_EVIDENCE[destination]
        expected_evidence.update(destination_evidence)
        repo.transition(
            "step-a",
            make_transition(destination, destination_timestamp, **destination_evidence),
        )
        step = repo.get_step("step-a")
        assert step.status is destination
        # Only the destination timestamp is appended; earlier timestamps are
        # retained verbatim and every unrelated timestamp stays unset.
        for status in ALL_STATUSES:
            field = _TIMESTAMP_FIELD_BY_STATUS[status]
            timestamp = getattr(step, field)
            if status is InvocationStatus.QUEUED:
                assert timestamp is not None  # constructor-owned
            elif status is destination:
                assert timestamp == destination_timestamp
            elif status in pre_chain:
                assert timestamp == T0 + timedelta(seconds=pre_chain.index(status))
            else:
                assert timestamp is None
        # The transition's evidence lands, earlier evidence is retained, and
        # every evidence field no transition carried remains unset.
        for name in _EVIDENCE_FIELD_NAMES:
            assert getattr(step, name) == expected_evidence.get(name)


@pytest.mark.parametrize(
    "target,evidence",
    [
        (InvocationStatus.SUBMITTED, {"exit_code": 3}),
        (InvocationStatus.SUBMITTED, {"termination_signal": 9}),
        (InvocationStatus.SUBMITTED, {"duration_seconds": 1.0}),
        (InvocationStatus.SUBMITTED, {"error": InvocationError("E", "m")}),
        (InvocationStatus.RUNNING, {"exit_code": 3}),
        (InvocationStatus.RUNNING, {"termination_signal": 9}),
        (InvocationStatus.RUNNING, {"duration_seconds": 1.0}),
        (InvocationStatus.RUNNING, {"error": InvocationError("E", "m")}),
    ],
    ids=[
        "submitted-exit-code",
        "submitted-signal",
        "submitted-duration",
        "submitted-error",
        "running-exit-code",
        "running-signal",
        "running-duration",
        "running-error",
    ],
)
class TestEvidenceCompatibility:
    def test_non_terminal_transition_rejects_terminal_evidence(
        self,
        repository_builder: Callable[[], RunStateRepository],
        target: InvocationStatus,
        evidence: dict[str, Any],
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        source = (
            InvocationStatus.SUBMITTED
            if target is InvocationStatus.RUNNING
            else InvocationStatus.QUEUED
        )
        reach_status(repo, "step-a", source)
        with pytest.raises(ValueError, match="non-terminal transitions"):
            repo.transition(
                "step-a",
                make_transition(target, T0 + timedelta(seconds=1), **evidence),
            )
        assert repo.get_step("step-a").status is source


class TestEvidenceRules:
    @pytest.mark.parametrize("field", ["backend_id", "process_id"])
    def test_recorded_invocation_identity_cannot_change(
        self,
        repository_builder: Callable[[], RunStateRepository],
        field: str,
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.SUBMITTED,
                T0,
                backend_id="backend-1",
                process_id=101,
            ),
        )
        evidence = {"backend_id": "backend-1", "process_id": 101}
        evidence[field] = "backend-2" if field == "backend_id" else 202
        before = repo.snapshot()
        with pytest.raises(ValueError, match=field):
            repo.transition(
                "step-a",
                make_transition(
                    InvocationStatus.RUNNING,
                    T0 + timedelta(seconds=1),
                    **evidence,
                ),
            )
        assert repo.snapshot() == before

    def test_recorded_invocation_identity_is_preserved_when_omitted(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.SUBMITTED,
                T0,
                backend_id="backend-1",
                process_id=101,
            ),
        )
        repo.transition(
            "step-a",
            make_transition(InvocationStatus.RUNNING, T0 + timedelta(seconds=1)),
        )
        step = repo.get_step("step-a")
        assert step.backend_id == "backend-1"
        assert step.process_id == 101

    @pytest.mark.parametrize(
        "status,evidence",
        [
            (InvocationStatus.SUCCEEDED, {"exit_code": 3}),
            (InvocationStatus.SUCCEEDED, {"termination_signal": 9}),
            (
                InvocationStatus.SUCCEEDED,
                {"error": InvocationError("Unexpected", "success with error")},
            ),
            (InvocationStatus.FAILED, {"exit_code": 0}),
        ],
        ids=[
            "succeeded-nonzero-exit",
            "succeeded-signal",
            "succeeded-error",
            "failed-zero-exit",
        ],
    )
    def test_terminal_status_rejects_contradictory_evidence(
        self,
        repository_builder: Callable[[], RunStateRepository],
        status: InvocationStatus,
        evidence: dict[str, Any],
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        source = (
            InvocationStatus.SUBMITTED
            if status is InvocationStatus.SUCCEEDED
            else InvocationStatus.QUEUED
        )
        reach_status(repo, "step-a", source)
        with pytest.raises(ValueError, match=f"{status.value} status"):
            repo.transition(
                "step-a",
                make_transition(status, T0 + timedelta(seconds=1), **evidence),
            )
        assert repo.get_step("step-a").status is source

    def test_failed_startup_error_without_exit_evidence_is_valid(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        error = InvocationError("FileNotFoundError", "executable missing", errno=2)
        repo.transition(
            "step-a",
            make_transition(InvocationStatus.FAILED, T0, error=error),
        )
        step = repo.get_step("step-a")
        assert step.status is InvocationStatus.FAILED
        assert step.exit_code is None
        assert step.error == error

    def test_exit_code_and_signal_are_mutually_exclusive(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        with pytest.raises(ValueError):
            repo.transition(
                "step-a",
                make_transition(
                    InvocationStatus.FAILED, T0, exit_code=1, termination_signal=9
                ),
            )
        assert repo.get_step("step-a").status is InvocationStatus.QUEUED

    @pytest.mark.parametrize(
        "evidence",
        [
            {"exit_code": True},
            {"exit_code": "3"},
            {"termination_signal": 0},
            {"termination_signal": -1},
            {"duration_seconds": -0.5},
            {"duration_seconds": True},
            {"duration_seconds": float("nan")},
            {"duration_seconds": float("inf")},
            {"duration_seconds": float("-inf")},
            {"process_id": 0},
            {"process_id": "7"},
            {"backend_id": ""},
            {"backend_id": 3},
            {"stdout_location": 4},
        ],
        ids=lambda kwargs: repr(kwargs),
    )
    def test_malformed_evidence_rejected(
        self,
        repository_builder: Callable[[], RunStateRepository],
        evidence: dict[str, object],
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        with pytest.raises(ValueError):
            repo.transition(
                "step-a",
                make_transition(InvocationStatus.FAILED, T0, **evidence),
            )
        assert repo.get_step("step-a").status is InvocationStatus.QUEUED


class TestTimestampRules:
    """Timestamps are timezone-aware UTC, set exactly one per transition."""

    @pytest.mark.parametrize(
        "timestamp",
        [
            datetime(2026, 9, 16, 12, 0, 0),
            datetime(2026, 9, 16, 12, 0, 0, tzinfo=timezone(timedelta(hours=2))),
        ],
        ids=["naive", "non-utc"],
    )
    def test_transition_timestamp_must_be_timezone_aware_utc(
        self,
        repository_builder: Callable[[], RunStateRepository],
        timestamp: datetime,
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        with pytest.raises(ValueError):
            repo.transition(
                "step-a",
                make_transition(InvocationStatus.FAILED, timestamp, exit_code=1),
            )
        assert repo.get_step("step-a").status is InvocationStatus.QUEUED

    def test_transitions_preserve_earlier_timestamps(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.SUBMITTED,
                T0,
                **evidence_for(InvocationStatus.SUBMITTED),
            ),
        )
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.RUNNING,
                T0 + timedelta(seconds=1),
                **evidence_for(InvocationStatus.RUNNING),
            ),
        )
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.FAILED,
                T0 + timedelta(seconds=2),
                **evidence_for(InvocationStatus.FAILED),
            ),
        )
        step = repo.get_step("step-a")
        assert step.queued_at is not None
        assert step.submitted_at == T0
        assert step.running_at == T0 + timedelta(seconds=1)
        assert step.failed_at == T0 + timedelta(seconds=2)
        assert step.succeeded_at is None
        assert step.cancelled_at is None
        assert step.unknown_at is None


class TestTransitionTimestampNormalization:
    """Backward observation proposals normalize onto the latest recorded observation
    (queued_at included); evidence stays intact, backend timing never participates,
    and exact replays stay idempotent no-ops.
    """

    def test_transition_before_queued_at_is_normalized_to_queued_at(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        normalization = repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.FAILED,
                T0 - timedelta(minutes=2),
                exit_code=3,
            ),
        )
        step = repo.get_step("step-a")
        assert step.status is InvocationStatus.FAILED
        assert step.queued_at == T0 - timedelta(minutes=1)
        assert step.failed_at == step.queued_at
        assert normalization is not None
        assert normalization.proposed_timestamp == T0 - timedelta(minutes=2)
        assert normalization.effective_timestamp == step.queued_at
        assert normalization.affected_field == "failed_at"
        assert normalization.discrepancy_seconds == 60.0

    def test_transition_before_submitted_at_is_normalized_to_submitted_at(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.SUBMITTED,
                T0,
                **evidence_for(InvocationStatus.SUBMITTED),
            ),
        )
        normalization = repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.RUNNING,
                T0 - timedelta(seconds=30),
                **evidence_for(InvocationStatus.RUNNING),
            ),
        )
        step = repo.get_step("step-a")
        assert step.status is InvocationStatus.RUNNING
        assert step.running_at == step.submitted_at == T0
        assert normalization is not None
        assert normalization.affected_field == "running_at"

    def test_transition_before_running_at_is_normalized_to_running_at(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.SUBMITTED,
                T0,
                **evidence_for(InvocationStatus.SUBMITTED),
            ),
        )
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.RUNNING,
                T0 + timedelta(seconds=1),
                **evidence_for(InvocationStatus.RUNNING),
            ),
        )
        normalization = repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.FAILED,
                T0,
                **evidence_for(InvocationStatus.FAILED),
            ),
        )
        step = repo.get_step("step-a")
        assert step.status is InvocationStatus.FAILED
        assert step.failed_at == step.running_at == T0 + timedelta(seconds=1)
        assert step.queued_at == T0 - timedelta(minutes=1)
        assert normalization is not None
        assert normalization.proposed_timestamp == T0
        assert normalization.effective_timestamp == T0 + timedelta(seconds=1)
        assert normalization.discrepancy_seconds == 1.0

    def test_verbatim_forward_transition_reports_no_normalization(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        outcome = repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.FAILED,
                T0 + timedelta(seconds=5),
                **evidence_for(InvocationStatus.FAILED),
            ),
        )
        assert outcome is None
        assert repo.get_step("step-a").failed_at == T0 + timedelta(seconds=5)

    def test_exact_replay_after_normalization_is_idempotent_without_metadata(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.SUBMITTED,
                T0,
                **evidence_for(InvocationStatus.SUBMITTED),
            ),
        )
        raw = make_transition(
            InvocationStatus.RUNNING,
            T0 - timedelta(seconds=30),
            **evidence_for(InvocationStatus.RUNNING),
        )
        normalization = repo.transition("step-a", raw)
        assert normalization is not None
        once = repo.snapshot()
        # Replay the raw caller transition: repository returns no metadata,
        # state is untouched, and the normalized timestamp is not rewritten.
        assert repo.transition("step-a", raw) is None
        assert repo.snapshot() == once
        assert repo.get_step("step-a").running_at == T0

    def test_changed_repeat_after_normalization_stays_rejected(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.SUBMITTED,
                T0,
                **evidence_for(InvocationStatus.SUBMITTED),
            ),
        )
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.RUNNING,
                T0 - timedelta(seconds=30),
                **evidence_for(InvocationStatus.RUNNING),
            ),
        )
        before = repo.snapshot()
        with pytest.raises(ValueError, match="repeating a transition requires"):
            repo.transition(
                "step-a",
                make_transition(
                    InvocationStatus.RUNNING,
                    T0 - timedelta(seconds=20),
                    **evidence_for(InvocationStatus.RUNNING),
                ),
            )
        assert repo.snapshot() == before

    def test_backend_timing_never_supplies_or_constrains_the_timeline(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        backend_finish = T0 - timedelta(minutes=5)  # before queued at T0-60s
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.FAILED,
                T0,
                exit_code=3,
                backend_started_at=T0 - timedelta(seconds=50),
                backend_finished_at=backend_finish,
            ),
        )
        step = repo.get_step("step-a")
        assert step.status is InvocationStatus.FAILED
        assert step.failed_at == T0
        assert step.backend_started_at == T0 - timedelta(seconds=50)
        assert step.backend_finished_at == backend_finish

    @pytest.mark.parametrize(
        "field",
        ["backend_started_at", "backend_finished_at", "backend_updated_at"],
        ids=["started", "finished", "updated"],
    )
    def test_naive_backend_timing_rejected_without_mutation(
        self,
        repository_builder: Callable[[], RunStateRepository],
        field: str,
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        before = repo.snapshot()
        with pytest.raises(ValueError, match="timezone-aware UTC"):
            repo.transition(
                "step-a",
                make_transition(
                    InvocationStatus.FAILED,
                    T0,
                    exit_code=3,
                    **{field: datetime(2026, 9, 16, 12, 0, 0)},
                ),
            )
        assert repo.snapshot() == before

    def test_monotone_timestamps_progress_through_the_chain(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.SUBMITTED,
                T0,
                **evidence_for(InvocationStatus.SUBMITTED),
            ),
        )
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.RUNNING,
                T0 + timedelta(seconds=1),
                **evidence_for(InvocationStatus.RUNNING),
            ),
        )
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.FAILED,
                T0 + timedelta(seconds=2),
                **evidence_for(InvocationStatus.FAILED),
            ),
        )
        step = repo.get_step("step-a")
        assert step.status is InvocationStatus.FAILED
        assert step.failed_at == T0 + timedelta(seconds=2)

    @pytest.mark.parametrize(
        "destination",
        [
            InvocationStatus.SUCCEEDED,
            InvocationStatus.FAILED,
            InvocationStatus.CANCELLED,
            InvocationStatus.UNKNOWN,
        ],
        ids=["succeeded", "failed", "cancelled", "unknown"],
    )
    def test_every_terminal_destination_normalizes_onto_the_running_observation(
        self,
        repository_builder: Callable[[], RunStateRepository],
        destination: InvocationStatus,
    ) -> None:
        """A backward terminal proposal is normalized for every terminal
        destination, never only the ones earlier tests happened to cover."""
        repo = repository_builder()
        repo.initialize(make_plan())
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.SUBMITTED,
                T0,
                **evidence_for(InvocationStatus.SUBMITTED),
            ),
        )
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.RUNNING,
                T0 + timedelta(seconds=1),
                **evidence_for(InvocationStatus.RUNNING),
            ),
        )
        normalization = repo.transition(
            "step-a",
            make_transition(
                destination,
                T0,
                **evidence_for(destination),
            ),
        )
        step = repo.get_step("step-a")
        assert step.status is destination
        assert normalization is not None
        assert normalization.affected_field == _TIMESTAMP_FIELD_BY_STATUS[destination]
        assert normalization.effective_timestamp == T0 + timedelta(seconds=1)
        terminal_at = getattr(step, _TIMESTAMP_FIELD_BY_STATUS[destination])
        assert terminal_at == step.running_at == T0 + timedelta(seconds=1)

    @pytest.mark.parametrize(
        "destination",
        [
            InvocationStatus.FAILED,
            InvocationStatus.CANCELLED,
            InvocationStatus.UNKNOWN,
        ],
        ids=["failed", "cancelled", "unknown"],
    )
    def test_queued_step_terminal_destination_normalizes_onto_queued_at(
        self,
        repository_builder: Callable[[], RunStateRepository],
        destination: InvocationStatus,
    ) -> None:
        """The queued timestamp is the floor for a queued step's terminal
        transition, for every destination reachable from queued (a queued
        step can never transition directly to succeeded)."""
        repo = repository_builder()
        repo.initialize(make_plan())
        normalization = repo.transition(
            "step-a",
            make_transition(
                destination,
                T0 - timedelta(minutes=2),
                **evidence_for(destination),
            ),
        )
        step = repo.get_step("step-a")
        assert step.status is destination
        assert step.queued_at == T0 - timedelta(minutes=1)
        assert getattr(step, _TIMESTAMP_FIELD_BY_STATUS[destination]) == step.queued_at
        assert normalization is not None
        assert normalization.effective_timestamp == step.queued_at
        assert normalization.affected_field == _TIMESTAMP_FIELD_BY_STATUS[destination]


class TestPrepareTransitionOutcome:
    """``prepare_transition`` reports the replay outcome it already computes.

    The shared prepare path is the single place replay and normalization are
    decided; its callers must consume that verdict explicitly rather than
    re-deriving it from incidental signals (an unchanged transition object
    plus absent normalization), which an edge change or a new repository
    implementation could silently break.
    """

    def test_exact_repeat_reports_replayed_outcome(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        raw = make_transition(InvocationStatus.FAILED, T0, exit_code=3)
        repo.transition("step-a", raw)
        outcome = prepare_transition(
            repo.get_step("step-a"), raw, previously_applied=raw
        )
        assert outcome.replayed is True
        assert outcome.effective is raw
        assert outcome.normalization is None

    def test_new_verbatim_transition_reports_applied_outcome(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        outcome = prepare_transition(
            repo.get_step("step-a"),
            make_transition(InvocationStatus.FAILED, T0, exit_code=3),
            previously_applied=None,
        )
        assert outcome.replayed is False
        assert outcome.normalization is None
        assert outcome.effective.status is InvocationStatus.FAILED

    def test_backward_proposal_reports_normalized_outcome(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        outcome = prepare_transition(
            repo.get_step("step-a"),
            make_transition(
                InvocationStatus.FAILED, T0 - timedelta(minutes=2), exit_code=3
            ),
            previously_applied=None,
        )
        assert outcome.replayed is False
        assert outcome.normalization is not None
        assert outcome.normalization.effective_timestamp == T0 - timedelta(minutes=1)
        assert outcome.effective.timestamp == outcome.normalization.effective_timestamp

    def test_changed_repeat_reports_no_replay_and_stays_rejected(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        repo.transition(
            "step-a", make_transition(InvocationStatus.FAILED, T0, exit_code=3)
        )
        with pytest.raises(ValueError, match="repeating a transition requires"):
            prepare_transition(
                repo.get_step("step-a"),
                make_transition(InvocationStatus.FAILED, T0, exit_code=7),
                previously_applied=make_transition(
                    InvocationStatus.FAILED, T0, exit_code=3
                ),
            )


class TestPlanValidation:
    def test_plan_with_no_steps_rejected(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        plan = make_plan(steps=())
        with pytest.raises(ValueError):
            repo.initialize(plan)

    @pytest.mark.parametrize(
        "steps",
        [
            ("", "step-b"),
            ("step-a", "step-a"),
        ],
        ids=["empty-key", "duplicate-key"],
    )
    def test_plan_with_empty_or_duplicate_step_keys_rejected(
        self,
        repository_builder: Callable[[], RunStateRepository],
        steps: tuple[str, ...],
    ) -> None:
        repo = repository_builder()
        plan = make_plan(steps=steps)
        with pytest.raises(ValueError):
            repo.initialize(plan)

    def test_unknown_step_key_rejected_without_mutation(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        """Unknown step keys fail before any mutation."""
        repo = repository_builder()
        repo.initialize(make_plan())
        before = repo.snapshot()
        with pytest.raises(ValueError):
            repo.transition(
                "not-a-step",
                make_transition(
                    InvocationStatus.SUBMITTED,
                    T0,
                    **evidence_for(InvocationStatus.SUBMITTED),
                ),
            )
        assert repo.snapshot() == before


# Each scenario maps three step keys to terminal-or-active statuses and the
# expected aggregate run status.
STATUS_SCENARIOS: list[tuple[tuple[InvocationStatus, ...], ToolRunStatus]] = [
    (
        (InvocationStatus.QUEUED, InvocationStatus.QUEUED, InvocationStatus.QUEUED),
        ToolRunStatus.QUEUED,
    ),
    (
        (InvocationStatus.SUBMITTED, InvocationStatus.QUEUED, InvocationStatus.QUEUED),
        ToolRunStatus.RUNNING,
    ),
    (
        (InvocationStatus.RUNNING, InvocationStatus.QUEUED, InvocationStatus.QUEUED),
        ToolRunStatus.RUNNING,
    ),
    (
        (
            InvocationStatus.SUCCEEDED,
            InvocationStatus.SUCCEEDED,
            InvocationStatus.SUCCEEDED,
        ),
        ToolRunStatus.SUCCEEDED,
    ),
    (
        (
            InvocationStatus.FAILED,
            InvocationStatus.SUCCEEDED,
            InvocationStatus.SUCCEEDED,
        ),
        ToolRunStatus.FAILED,
    ),
    (
        (
            InvocationStatus.CANCELLED,
            InvocationStatus.FAILED,
            InvocationStatus.SUCCEEDED,
        ),
        ToolRunStatus.CANCELLED,
    ),
    (
        (
            InvocationStatus.UNKNOWN,
            InvocationStatus.CANCELLED,
            InvocationStatus.SUCCEEDED,
        ),
        ToolRunStatus.UNKNOWN,
    ),
    (
        (
            InvocationStatus.SUCCEEDED,
            InvocationStatus.CANCELLED,
            InvocationStatus.FAILED,
        ),
        ToolRunStatus.CANCELLED,
    ),
    (
        (InvocationStatus.SUCCEEDED, InvocationStatus.FAILED, InvocationStatus.UNKNOWN),
        ToolRunStatus.UNKNOWN,
    ),
    (
        (InvocationStatus.SUCCEEDED, InvocationStatus.QUEUED, InvocationStatus.QUEUED),
        ToolRunStatus.RUNNING,
    ),
]


@pytest.mark.parametrize(
    "statuses,expected",
    STATUS_SCENARIOS,
    ids=[f"{'-'.join(s.value for s in statuses)}" for statuses, _ in STATUS_SCENARIOS],
)
class TestRunStatusDerivation:
    """Aggregate run status derives from step snapshots with the documented
    precedence."""

    def test_aggregate_status(
        self,
        repository_builder: Callable[[], RunStateRepository],
        statuses: tuple[InvocationStatus, ...],
        expected: ToolRunStatus,
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan(steps=("step-0", "step-1", "step-2")))
        for key, status in zip(("step-0", "step-1", "step-2"), statuses):
            reach_status(repo, key, status)
        assert repo.snapshot().status is expected


@both_repositories
class TestSnapshotsAreDetached:
    """Snapshots handed out are immutable, detached value objects."""

    def test_snapshot_objects_are_frozen(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        snapshot = repo.snapshot()
        with pytest.raises(AttributeError):
            snapshot.status = ToolRunStatus.FAILED  # type: ignore[misc]
        with pytest.raises(AttributeError):
            snapshot.steps[0].status = InvocationStatus.FAILED  # type: ignore[misc]

    def test_snapshot_nested_mappings_are_read_only(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        snapshot = repo.snapshot()
        with pytest.raises(TypeError):
            snapshot.steps[0].tool_config["extra"] = "value"  # type: ignore[index]
        with pytest.raises(TypeError):
            snapshot.plan.provenance["extra"] = "value"  # type: ignore[index]

    def test_later_transitions_do_not_mutate_retained_snapshots(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        before = repo.snapshot()
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.FAILED, T0, **evidence_for(InvocationStatus.FAILED)
            ),
        )
        assert before.steps[0].status is InvocationStatus.QUEUED
        assert before.status is ToolRunStatus.QUEUED

    def test_snapshot_is_deeply_detached_from_initialization_sources(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        plan = make_deep_plan()
        repo = repository_builder()
        repo.initialize(plan)
        snapshot = repo.snapshot()
        # The snapshot's plan is a different object graph, not a view of the
        # source plan or its nested containers.
        assert snapshot.plan is not plan
        assert snapshot.plan.steps[0] is not plan.steps[0]
        assert snapshot.plan.steps[0].command is not plan.steps[0].command
        assert isinstance(snapshot.plan.steps[0].command.argv, tuple)
        # Mutate every nested source container after initialization.
        cast(Any, plan.provenance)["options"]["tiers"]["high"]["flags"].append("/spy")
        cast(Any, plan.provenance)["options"]["chunks"]["odd"].append(9)
        cast(Any, plan.invoker_config)["tuning"]["retries"].append(7)
        cast(Any, plan.steps[0].tool_config)["nested"]["items"][0].append(99)
        cast(Any, plan.steps[0].command.argv).append("--injected")
        # The retained snapshot still holds the original nested values.
        owned = snapshot.plan
        options = cast(Any, owned.provenance)["options"]
        assert "/spy" not in options["tiers"]["high"]["flags"]
        assert options["chunks"]["odd"] == (3, 5)
        assert cast(Any, owned.invoker_config)["tuning"]["retries"] == (0, 1)
        assert cast(Any, owned.steps[0].tool_config)["nested"]["items"] == ((1,), 2)
        assert "--injected" not in owned.steps[0].command.argv

    def test_deeply_nested_snapshot_containers_reject_mutation(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_deep_plan())
        step = repo.get_step("step-a")
        # Lists deep inside tool_config became tuples inside read-only
        # mappings: mutation through the enclosing container fails.
        with pytest.raises(TypeError):
            cast(Any, step.tool_config)["nested"]["items"] = ()
        with pytest.raises(TypeError):
            cast(Any, step.tool_config)["input"] = "/spy"
        # Deeply nested plan containers are equally immutable.
        snapshot = repo.snapshot()
        with pytest.raises(TypeError):
            cast(Any, snapshot.plan.provenance)["options"]["axes"] = ()
        with pytest.raises(TypeError):
            cast(Any, snapshot.plan.invoker_config)["tuning"]["retries"] = ()


@both_repositories
class TestFreshRepositoryRequirements:
    """A repository is single-use per run."""

    @pytest.mark.parametrize(
        "method",
        ["snapshot", "get_step", "refresh", "transition"],
        ids=["snapshot", "get_step", "refresh", "transition"],
    )
    def test_use_before_initialize_raises(
        self,
        repository_builder: Callable[[], RunStateRepository],
        method: str,
    ) -> None:
        repo = repository_builder()
        with pytest.raises(RuntimeError):
            if method == "get_step":
                repo.get_step("step-a")
            elif method == "refresh":
                repo.refresh()
            elif method == "snapshot":
                repo.snapshot()
            else:
                repo.transition(
                    "step-a",
                    make_transition(
                        InvocationStatus.SUBMITTED,
                        T0,
                        **evidence_for(InvocationStatus.SUBMITTED),
                    ),
                )

    def test_second_initialize_rejected_without_mutation(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan(run_id="first-run"))
        before = repo.snapshot()
        with pytest.raises(RuntimeError):
            repo.initialize(make_plan(run_id="second-run"))
        after = repo.snapshot()
        assert after == before
        assert after.plan.run_id == "first-run"


@both_repositories
class TestReaderFacade:
    """``reader()`` returns a facade exposing only the three read methods."""

    def test_reader_exposes_only_read_methods(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        reader = repo.reader()
        assert reader is not repo
        assert hasattr(reader, "refresh")
        assert hasattr(reader, "snapshot")
        assert hasattr(reader, "get_step")
        assert not hasattr(reader, "initialize")
        assert not hasattr(reader, "transition")
        assert not hasattr(reader, "reader")

    def test_reader_observes_transitions(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        reader = repo.reader()
        assert reader.snapshot().status is ToolRunStatus.QUEUED
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.FAILED, T0, **evidence_for(InvocationStatus.FAILED)
            ),
        )
        reader.refresh()
        assert reader.get_step("step-a").status is InvocationStatus.FAILED


def facade_private_bindings(facade: object, max_depth: int = 6) -> dict[str, object]:
    """Collect private attribute bindings reachable from one facade object.

    The walk visits private (single-underscore) attributes and recurses into
    container values and workflow-owned objects so the facade isolation test
    proves no binding reaches the writable repository or exposes a mutator.
    Recursion is bounded; snapshot/plan value objects are only shallowly
    inspected because their fields are public.
    """
    bindings: dict[str, object] = {}
    visited: set[int] = set()

    def explore(current: object, depth: int) -> None:
        if depth <= 0 or id(current) in visited:
            return
        visited.add(id(current))
        for name in dir(current):
            if not name.startswith("_") or name.startswith("__"):
                continue
            value = getattr(current, name)
            if callable(value):
                continue
            bindings[f"{type(current).__name__}.{name}"] = value
            if isinstance(value, (dict, list, tuple)):
                explore(value, depth - 1)
            elif type(value).__module__.startswith("empiroar"):
                explore(value, depth - 1)

    explore(facade, max_depth)
    return bindings


@both_repositories
class TestReaderFacadeIsolation:
    def test_reader_is_one_unique_facade_object(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        facade = repo.reader()
        assert repo.reader() is facade
        assert repo.reader() is facade

    def test_facade_holds_no_repository_and_no_mutators(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        repo.initialize(make_plan())
        facade = repo.reader()
        # The facade itself carries no repository-valued or mutator attribute.
        assert not hasattr(facade, "_repository")
        bindings = facade_private_bindings(facade)
        assert bindings, "facade isolation walk found no state to inspect"
        for path, value in bindings.items():
            assert value is not repo, (
                f"facade attribute {path} reaches the writable repository"
            )
            assert not callable(getattr(value, "initialize", None)), (
                f"facade attribute {path} exposes initialize"
            )
            assert not callable(getattr(value, "transition", None)), (
                f"facade attribute {path} exposes transition"
            )


@both_repositories
class TestConcurrency:
    def test_concurrent_transitions_never_expose_partial_snapshots(
        self, repository_builder: Callable[[], RunStateRepository]
    ) -> None:
        repo = repository_builder()
        step_keys = tuple(f"step-{index}" for index in range(8))
        destinations = (
            InvocationStatus.SUCCEEDED,
            InvocationStatus.FAILED,
            InvocationStatus.CANCELLED,
            InvocationStatus.UNKNOWN,
            InvocationStatus.SUCCEEDED,
            InvocationStatus.FAILED,
            InvocationStatus.CANCELLED,
            InvocationStatus.UNKNOWN,
        )
        repo.initialize(make_plan(steps=step_keys))
        errors: list[BaseException] = []
        barrier = threading.Barrier(len(step_keys) + 2)
        writer_threads: list[threading.Thread] = []

        def writer(key: str, index: int) -> None:
            # Each thread drives exactly one fresh queued -> submitted ->
            # running -> terminal chain on its own step. No thread ever
            # revisits a step, so no terminal-to-active transition is
            # attempted by this test's own choreography.
            try:
                barrier.wait()
                offset = timedelta(seconds=index * 3)
                repo.transition(
                    key,
                    make_transition(
                        InvocationStatus.SUBMITTED,
                        T0 + offset,
                        backend_id=f"backend-{index}",
                        process_id=index + 1000,
                    ),
                )
                repo.transition(
                    key,
                    make_transition(
                        InvocationStatus.RUNNING,
                        T0 + offset + timedelta(seconds=1),
                        backend_id=f"backend-{index}",
                        process_id=index + 1000,
                    ),
                )
                repo.transition(
                    key,
                    make_transition(
                        destinations[index],
                        T0 + offset + timedelta(seconds=2),
                        **evidence_for(destinations[index], index=index),
                    ),
                )
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        def read_invariants() -> None:
            try:
                barrier.wait()
                while any(thread.is_alive() for thread in writer_threads):
                    snapshot = repo.snapshot()
                    assert len(snapshot.steps) == len(step_keys)
                    terminal = 0
                    for step in snapshot.steps:
                        terminal_timestamps = (
                            step.succeeded_at,
                            step.failed_at,
                            step.cancelled_at,
                            step.unknown_at,
                        )
                        assert sum(ts is not None for ts in terminal_timestamps) <= 1
                        if step.running_at is not None:
                            assert step.submitted_at is not None
                        if step.status in TERMINAL_INVOCATION_STATUSES:
                            terminal += 1
                        elif step.status in (
                            InvocationStatus.SUBMITTED,
                            InvocationStatus.RUNNING,
                        ):
                            pass
                        else:
                            assert step.status is InvocationStatus.QUEUED
                    if terminal < len(step_keys):
                        assert snapshot.status in (
                            ToolRunStatus.QUEUED,
                            ToolRunStatus.RUNNING,
                        )
                    else:
                        assert snapshot.status in (
                            ToolRunStatus.SUCCEEDED,
                            ToolRunStatus.FAILED,
                            ToolRunStatus.CANCELLED,
                            ToolRunStatus.UNKNOWN,
                        )
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        writer_threads = [
            threading.Thread(target=writer, args=(key, index))
            for index, key in enumerate(step_keys)
        ]
        reader = threading.Thread(target=read_invariants)
        for thread in [*writer_threads, reader]:
            thread.start()
        barrier.wait()
        for thread in [*writer_threads, reader]:
            thread.join()
        assert errors == []
        for key, destination in zip(step_keys, destinations):
            assert repo.get_step(key).status is destination
        # unknown takes precedence over every other terminal category.
        assert repo.snapshot().status is ToolRunStatus.UNKNOWN


class TestMemoryRepositoryWritesNothing:
    def test_no_state_files_under_state_dir(
        self, repository_factory: Callable[[str], RunStateRepository], tmp_path
    ) -> None:
        directory = tmp_path / "memory-nowhere"
        repo = repository_factory(str(directory))
        repo.initialize(make_plan())
        assert not directory.exists()
        repo.transition(
            "step-a",
            make_transition(
                InvocationStatus.FAILED, T0, **evidence_for(InvocationStatus.FAILED)
            ),
        )
        assert not directory.exists()

    def test_repository_is_path_free(self, tmp_path: Path) -> None:
        """The in-memory repository accepts no path, stores none, and touches
        no filesystem location."""
        repository = InMemoryRunStateRepository()
        repository.initialize(make_plan())
        assert not hasattr(repository, "state_dir")
        assert repository.snapshot().plan.run_id == "run-1"
        assert list(tmp_path.iterdir()) == []

    def test_repository_rejects_the_legacy_factory_argument(
        self, tmp_path: Path
    ) -> None:
        """The path-free repository does not accept a one-argument factory form."""
        with pytest.raises(TypeError):
            InMemoryRunStateRepository(str(tmp_path / "unused"))
        assert not (tmp_path / "unused").exists()


# ---------------------------------------------------------------------------
# Shared run-state backend contract
#
# One behavioral contract over both backend kinds: memory and JSON. Each test
# requests a fresh backend of its kind via ``backend_builder``; where the two
# storages intentionally diverge (failed-initialization lookup errors,
# in-memory instance locality) the divergence is asserted per kind.
# ---------------------------------------------------------------------------


BACKEND_KINDS: tuple[str, ...] = ("memory", "json")

FAILED_INIT_LOOKUP_ERRORS: dict[str, type[FileNotFoundError] | type[RuntimeError]] = {
    # A failed in-memory initialization releases its reservation, so lookup
    # reports the ID as absent.
    "memory": FileNotFoundError,
    # A failed JSON initialization preserves its reserved directory, so the
    # unpublished residue fails closed as corrupt rather than absent.
    "json": RuntimeError,
}


def make_backend_run_id(index: int) -> str:
    """One deterministic, strictly valid 32-lowercase-hex run identity."""
    return f"{index:032x}"


@pytest.fixture(params=BACKEND_KINDS, ids=BACKEND_KINDS)
def backend_kind(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture()
def backend_builder(backend_kind: str, tmp_path: Path) -> Callable[[], RunStateBackend]:
    """One callable constructing a fresh backend of the parameterized kind.

    The JSON backend shares one root per test (``backend-root`` under the
    test's temporary directory); the in-memory backend needs no root at all.
    """
    if backend_kind == "memory":
        return InMemoryRunStateBackend

    def build_json() -> RunStateBackend:
        return JsonRunStateBackend(str(tmp_path / "backend-root"))

    return build_json


class TestRunStateBackendContract:
    """The reusable backend contract both implementations must honor."""

    def test_initialize_returns_one_fresh_repository_per_run(
        self, backend_builder: Callable[[], RunStateBackend]
    ) -> None:
        backend = backend_builder()
        first = backend.initialize(make_plan(run_id=make_backend_run_id(0)))
        second = backend.initialize(make_plan(run_id=make_backend_run_id(1)))
        assert first is not second
        assert first.snapshot().plan.run_id == make_backend_run_id(0)
        assert second.snapshot().plan.run_id == make_backend_run_id(1)
        assert first.snapshot().status is ToolRunStatus.QUEUED

    def test_duplicate_run_id_is_rejected_as_file_exists(
        self, backend_builder: Callable[[], RunStateBackend]
    ) -> None:
        backend = backend_builder()
        run_id = make_backend_run_id(0)
        repository = backend.initialize(make_plan(run_id=run_id))
        with pytest.raises(FileExistsError):
            backend.initialize(make_plan(run_id=run_id))
        # The winner is untouched by the losing reservation attempt.
        assert repository.snapshot().plan.run_id == run_id

    def test_get_reader_is_read_only_and_never_the_repository(
        self, backend_builder: Callable[[], RunStateBackend]
    ) -> None:
        backend = backend_builder()
        run_id = make_backend_run_id(0)
        repository = backend.initialize(make_plan(run_id=run_id))
        reader = backend.get_reader(run_id)
        assert reader is not repository
        assert not hasattr(reader, "initialize")
        assert not hasattr(reader, "transition")
        assert not hasattr(reader, "reader")
        bindings = facade_private_bindings(reader)
        assert bindings, "reader isolation walk found no state to inspect"
        for path, value in bindings.items():
            assert value is not repository, (
                f"reader attribute {path} reaches the writable repository"
            )
            assert not callable(getattr(value, "initialize", None)), (
                f"reader attribute {path} exposes initialize"
            )
            assert not callable(getattr(value, "transition", None)), (
                f"reader attribute {path} exposes transition"
            )

    def test_get_reader_returns_the_published_run(
        self, backend_builder: Callable[[], RunStateBackend]
    ) -> None:
        backend = backend_builder()
        run_id = make_backend_run_id(0)
        backend.initialize(make_plan(run_id=run_id))
        snapshot = backend.get_reader(run_id).snapshot()
        assert snapshot.plan.run_id == run_id
        assert snapshot.status is ToolRunStatus.QUEUED
        assert [step.step_key for step in snapshot.steps] == [
            "step-a",
            "step-b",
            "step-c",
        ]

    def test_get_reader_unknown_run_id_raises_file_not_found(
        self, backend_builder: Callable[[], RunStateBackend]
    ) -> None:
        backend = backend_builder()
        with pytest.raises(FileNotFoundError):
            backend.get_reader(make_backend_run_id(99))

    def test_runs_are_isolated(
        self, backend_builder: Callable[[], RunStateBackend]
    ) -> None:
        backend = backend_builder()
        run_a = make_backend_run_id(0)
        run_b = make_backend_run_id(1)
        repository_a = backend.initialize(make_plan(run_id=run_a))
        backend.initialize(make_plan(run_id=run_b))
        repository_a.transition(
            "step-a",
            make_transition(
                InvocationStatus.FAILED,
                T0,
                **evidence_for(InvocationStatus.FAILED),
            ),
        )
        reader_b = backend.get_reader(run_b)
        assert reader_b.get_step("step-a").status is InvocationStatus.QUEUED
        reader_a = backend.get_reader(run_a)
        assert reader_a.get_step("step-a").status is InvocationStatus.FAILED

    def test_initialize_rejects_non_executor_run_ids(
        self, backend_builder: Callable[[], RunStateBackend]
    ) -> None:
        backend = backend_builder()
        with pytest.raises(InvalidConfigurationError, match="run_id"):
            backend.initialize(make_plan(run_id="legacy-run-1"))
        # Nothing was published under the rejected identity's namespace.
        with pytest.raises(FileNotFoundError):
            backend.get_reader(make_backend_run_id(0))

    @pytest.mark.parametrize(
        "malformed",
        ["short", "A" * 32, "g" * 32, "../escape", "", "0" * 31, 42, None],
        ids=lambda value: repr(value),
    )
    def test_get_reader_rejects_malformed_run_ids(
        self,
        backend_builder: Callable[[], RunStateBackend],
        malformed: object,
    ) -> None:
        backend = backend_builder()
        with pytest.raises(InvalidConfigurationError, match="run_id"):
            backend.get_reader(malformed)

    def test_concurrent_distinct_run_ids_all_publish(
        self, backend_builder: Callable[[], RunStateBackend]
    ) -> None:
        backend = backend_builder()
        run_ids = tuple(make_backend_run_id(index) for index in range(4))
        errors: list[BaseException] = []
        repositories: dict[str, RunStateRepository] = {}
        barrier = threading.Barrier(len(run_ids))

        def initializer(run_id: str) -> None:
            try:
                barrier.wait(timeout=10)
                repositories[run_id] = backend.initialize(make_plan(run_id=run_id))
            except BaseException as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [
            threading.Thread(target=initializer, args=(run_id,)) for run_id in run_ids
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
            assert not thread.is_alive(), "backend initialization deadlocked"
        assert errors == []
        assert set(repositories) == set(run_ids)
        for run_id, repository in repositories.items():
            assert repository.snapshot().plan.run_id == run_id
            assert backend.get_reader(run_id).snapshot().plan.run_id == run_id

    def test_concurrent_same_run_id_has_exactly_one_winner(
        self, backend_builder: Callable[[], RunStateBackend]
    ) -> None:
        backend = backend_builder()
        run_id = make_backend_run_id(0)
        winners: list[RunStateRepository] = []
        errors: list[BaseException] = []
        barrier = threading.Barrier(2)

        def attempt() -> None:
            try:
                barrier.wait(timeout=10)
                winners.append(backend.initialize(make_plan(run_id=run_id)))
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=attempt) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
            assert not thread.is_alive(), "backend initialization deadlocked"
        assert len(winners) == 1
        assert len(errors) == 1
        assert isinstance(errors[0], FileExistsError)
        assert winners[0].snapshot().plan.run_id == run_id
        assert backend.get_reader(run_id).snapshot().plan.run_id == run_id

    def test_failed_initialization_is_not_published(
        self,
        backend_kind: str,
        backend_builder: Callable[[], RunStateBackend],
    ) -> None:
        backend = backend_builder()
        run_id = make_backend_run_id(0)
        with pytest.raises(ValueError):
            backend.initialize(make_plan(run_id=run_id, steps=("dup", "dup")))
        # A failed initialization is never readable: the in-memory backend
        # reports the ID as absent, the JSON backend fails closed over the
        # preserved (empty) reservation.
        with pytest.raises(FAILED_INIT_LOOKUP_ERRORS[backend_kind]):
            backend.get_reader(run_id)

    def test_list_run_ids_reports_published_runs_only(
        self,
        backend_kind: str,
        backend_builder: Callable[[], RunStateBackend],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Listing carries fully published runs and omits unpublished ones.

        The unpublished state differs by kind, matching each storage's own
        reservation lifecycle: the JSON backend durably preserves the empty
        directory a failed initialization reserved, while the in-memory
        backend holds a reservation only while its repository is still
        initializing (a parked initialization is the one state where a
        reserved ID is neither published nor rolled back). Both must be
        absent from discovery, and the completed publication must appear.
        """
        backend = backend_builder()
        published = make_backend_run_id(0)
        reserved = make_backend_run_id(1)
        backend.initialize(make_plan(run_id=published))
        if backend_kind == "json":
            # The failed initialization's preserved empty directory is
            # exactly the residue a crashed initializer would leave.
            with pytest.raises(ValueError):
                backend.initialize(make_plan(run_id=reserved, steps=("dup", "dup")))
        else:
            released = threading.Event()
            parked = threading.Event()

            class ParkingRepository(InMemoryRunStateRepository):
                """Repository held inside ``initialize`` until released."""

                def initialize(self, plan: ToolExecutionPlan) -> None:
                    parked.set()
                    released.wait(timeout=10)
                    super().initialize(plan)

            monkeypatch.setattr(
                workflows_state, "InMemoryRunStateRepository", ParkingRepository
            )
            initializer = threading.Thread(
                target=backend.initialize, args=(make_plan(run_id=reserved),)
            )
            initializer.start()
            assert parked.wait(timeout=10), "parked initialization never started"
        try:
            assert backend.list_run_ids() == (published,)
        finally:
            if backend_kind == "memory":
                released.set()
                initializer.join(timeout=10)
        # The parked reservation is listed once it completes publication;
        # the JSON kind's failed reservation stays permanently omitted.
        if backend_kind == "memory":
            assert set(backend.list_run_ids()) == {published, reserved}

    def test_cancellation_requests_are_visible_idempotent_and_monotonic(
        self, backend_builder: Callable[[], RunStateBackend]
    ) -> None:
        """The durable cancellation request is monotonic control metadata.

        No request is recorded before one is made. The first request
        stamps the repository clock's timezone-aware UTC time and stays
        durably visible; ``force`` must be an exact boolean; repeats are
        idempotent; a ``force=True`` repeat escalates the record while
        preserving the original request time; and a later
        ``force=False`` never weakens the escalation.
        """
        backend = backend_builder()
        run_id = make_backend_run_id(0)
        backend.initialize(make_plan(run_id=run_id))

        # Before any request, none is recorded.
        assert backend.get_cancel_request(run_id) is None

        # The first request stamps the pinned repository clock and is
        # durably visible through the backend.
        first = backend.request_cancel(run_id)
        assert first.requested_at == T0 - timedelta(minutes=1)
        assert first.requested_at.utcoffset() == timedelta(0)
        assert first.force is False
        assert backend.get_cancel_request(run_id) == first

        # The force flag must be an exact boolean.
        with pytest.raises(InvalidConfigurationError, match="force"):
            backend.request_cancel(run_id, force=1)  # type: ignore[arg-type]

        # An identical repeat is idempotent: nothing changes.
        assert backend.request_cancel(run_id) == first
        assert backend.get_cancel_request(run_id) == first

        # A forced repeat escalates the record without rewriting its time.
        escalated = backend.request_cancel(run_id, force=True)
        assert escalated.force is True
        assert escalated.requested_at == first.requested_at
        assert backend.get_cancel_request(run_id) == escalated

        # A later non-forced repeat never weakens the escalation.
        assert backend.request_cancel(run_id) == escalated
        assert backend.get_cancel_request(run_id) == escalated


class TestInMemoryBackendStorage:
    """In-memory-specific backend guarantees."""

    def test_backend_performs_no_filesystem_state_operation(
        self, tmp_path: Path
    ) -> None:
        backend = InMemoryRunStateBackend()
        run_id = make_backend_run_id(0)
        backend.initialize(make_plan(run_id=run_id))
        backend.get_reader(run_id).snapshot()
        assert list(tmp_path.iterdir()) == []

    def test_lookup_is_instance_local(self) -> None:
        run_id = make_backend_run_id(0)
        owner = InMemoryRunStateBackend()
        foreign = InMemoryRunStateBackend()
        owner.initialize(make_plan(run_id=run_id))
        with pytest.raises(FileNotFoundError):
            foreign.get_reader(run_id)
        assert owner.get_reader(run_id).snapshot().plan.run_id == run_id

    def test_failed_reservation_is_released_and_reusable(self) -> None:
        backend = InMemoryRunStateBackend()
        run_id = make_backend_run_id(0)
        with pytest.raises(ValueError):
            backend.initialize(make_plan(run_id=run_id, steps=("dup", "dup")))
        # The rolled-back ID is neither published nor consumed.
        repository = backend.initialize(make_plan(run_id=run_id))
        assert repository.snapshot().plan.run_id == run_id
        assert backend.get_reader(run_id).snapshot().plan.run_id == run_id
