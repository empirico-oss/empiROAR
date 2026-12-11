"""Run-state reader, repository, and backend protocols and implementations.

The mutable repository surface is intentionally separate from the read-only
reader: repositories return a reader facade whose runtime object exposes no
mutation methods. state.py imports only
:mod:`empiroar.workflows.model`; the shared transition validation, aggregate
status derivation, path normalization, versioned JSON codecs, atomic
persistence, and both repository implementations live here so every
repository honors one storage-independent contract. Reusable JSON and
in-memory :class:`RunStateBackend` implementations reserve and publish runs
above those run-scoped repositories: backends are reusable, repositories
remain single-run. Backends additionally own each run's durable
cancellation-request control record (``cancel.json`` for the JSON kind),
which is adjacent run metadata rather than part of the persisted plan.
"""

from __future__ import annotations

import errno
import json
import math
import os
import secrets
import stat
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Any, Final, Protocol, cast

from upath import UPath

from empiroar.workflows.constants import DEFAULT_ROOT_DIR
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.model import (
    CancellationRequest,
    InvocationError,
    InvocationStatus,
    JSONValue,
    PlannedStep,
    RunSnapshot,
    StepSnapshot,
    StepTransition,
    TERMINAL_INVOCATION_STATUSES,
    TIMESTAMP_SEMANTICS_LEGACY_MIXED,
    TIMESTAMP_SEMANTICS_OBSERVATION,
    ToolCommand,
    ToolExecutionPlan,
    ToolRunStatus,
    validate_execution_plan,
    validate_run_id,
)
from empiroar.workflows.utils import decode_step_key, encode_step_key

DEFAULT_STATE_DIR: Final[str] = f"{DEFAULT_ROOT_DIR}/run-state"

# ---------------------------------------------------------------------------
# Protocol surfaces
# ---------------------------------------------------------------------------


class RunStateReader(Protocol):
    """Read-only view of one run's state."""

    def refresh(self) -> None:
        """Reload state from the backing store (a no-op for in-memory state)."""
        ...

    def snapshot(self) -> RunSnapshot:
        """Return one immutable snapshot of the current state."""
        ...

    def get_step(self, step_key: str) -> StepSnapshot:
        """Return the current snapshot for one planned step."""
        ...


class RunStateRepository(RunStateReader, Protocol):
    """Writable run-state store bound by the shared validation contract."""

    def initialize(self, plan: ToolExecutionPlan) -> None:
        """Initialize the store with one immutable execution plan."""
        ...

    def transition(
        self, step_key: str, transition: StepTransition
    ) -> TransitionNormalization | None:
        """Apply one validated, normalized state transition to one step.

        Returns normalization metadata when a backward-proposed observation
        timestamp was raised to the step's latest recorded observation time;
        ``None`` for an exact replay or an unmodified apply.

        Args:
            step_key: Planned step to transition.
            transition: Proposed status, observation time, and evidence.
        """
        ...

    def reader(self) -> RunStateReader:
        """Return an independent read-only facade over this store."""
        ...


class RunStateBackend(Protocol):
    """Reusable executor-owned run-state backend contract.

    One backend reserves and publishes any number of runs. ``initialize`` is
    the only entry point that constructs a repository: a successful call
    returns one fresh, run-scoped repository whose sole write capability the
    caller splits into the recorder, while ``get_reader`` returns a read-only
    reader for one previously published run and never exposes mutation.
    Implementations must be safe for concurrent ``initialize``,
    ``get_reader``, ``list_run_ids``, and cancellation-request calls. The
    cancellation controls record cooperative intent only: a request is
    durable control metadata that the coordinator of a run observes and
    translates into terminal step evidence, never a step-status mutation in
    its own right. A run ID that is already
    reserved or published fails with :class:`FileExistsError`; a
    well-formed but absent run ID fails with :class:`FileNotFoundError`;
    published but corrupt or incomplete state retains each storage's
    fail-closed reader errors.
    """

    def initialize(self, plan: ToolExecutionPlan) -> RunStateRepository:
        """Reserve ``plan.run_id``, initialize, and return one fresh repository."""
        ...

    def get_reader(self, run_id: str) -> RunStateReader:
        """Return a read-only reader for one previously published run."""
        ...

    def list_run_ids(self) -> tuple[str, ...]:
        """Return the run IDs published on this backend, in backend order.

        Discovery reports only fully published runs: empty and partially
        initialized reservations are silently omitted, as are entries that
        are not runs at all (stray files, malformed names, symlinks).
        Published-but-corrupt state is listed — its publication marker
        exists — and must remain distinguishable from absence through
        ``get_reader``'s fail-closed errors, so listing never decodes
        state content. Order is backend-native, deliberately not sorted,
        and must not be relied on by callers.

        Returns:
            The run IDs published on this backend at the time of the call.
        """
        ...

    def request_cancel(
        self, run_id: str, *, force: bool = False
    ) -> CancellationRequest:
        """Durably record one cooperative cancellation request for a run.

        The record is monotonic control metadata. The first request stamps
        the backend clock's timezone-aware UTC time and the requested
        ``force``; later requests are idempotent, a ``force=True`` repeat
        escalates the recorded request while preserving its original
        ``requested_at``, and a later ``force=False`` never weakens a
        recorded escalation. Recording a request never changes any step
        status, plan document, or aggregate status by itself: only the
        coordinator that observes the request may write terminal step
        evidence.

        Args:
            run_id: The executor-shape run identity to request
                cancellation for.
            force: Whether the requester asks for forced cancellation;
                must be an exact boolean.

        Returns:
            The durable request now in effect for the run: the first
            request, an escalated merge, or the unchanged existing one.

        Raises:
            InvalidConfigurationError: If ``run_id`` is not exactly 32
                lowercase hexadecimal characters, or ``force`` is not a
                boolean.
            FileNotFoundError: If no run state is recorded for the ID on
                this backend.
        """
        ...

    def get_cancel_request(self, run_id: str) -> CancellationRequest | None:
        """Return the cancellation request recorded for a run, if any.

        The read is the coordinator's control poll: it observes the
        request a caller durably recorded without loading or validating
        the run's full published state, and returns ``None`` while no
        request exists. A present but corrupt control record fails
        closed with the storage's own error.

        Args:
            run_id: The executor-shape run identity to read the recorded
                cancellation request for.

        Returns:
            The durable request in effect for the run, or ``None`` when
            no request has been recorded.

        Raises:
            InvalidConfigurationError: If ``run_id`` is not exactly 32
                lowercase hexadecimal characters.
            FileNotFoundError: If no run state is recorded for the ID on
                this backend.
        """
        ...


# ---------------------------------------------------------------------------
# Shared localization, validation, and derivation
# ---------------------------------------------------------------------------


def _local_os_path(path: UPath) -> str:
    """The scheme-free local path string of a validated local ``UPath``.

    ``universal-pathlib`` exposes the plain path through ``.path``; using it
    here (rather than :func:`os.fspath`) keeps every conversion statically
    visible to type checkers across upath versions.
    """
    return cast(str, getattr(path, "path"))


def normalize_state_dir(state_dir: str) -> str:
    """Normalize one public state-directory location to a local absolute path.

    The prototype repositories are local-only; remote locations are rejected
    rather than silently misused. The returned value is the normalized
    string form handed to repository constructors.

    Args:
        state_dir: The directory to normalize

    Returns:
        The normalized state directory path.
    """
    path = UPath(state_dir)
    if path.protocol not in ("", "file"):
        raise InvalidConfigurationError(
            "state_dir must be a local filesystem path for prototype run "
            f"state, but got {state_dir!r}"
        )
    return os.path.normpath(os.path.abspath(os.path.expanduser(_local_os_path(path))))


def normalize_location(value: str | None) -> str | None:
    """Normalize one public location string through ``UPath`` and back.

    Local paths come back canonical (duplicate separators collapsed, no
    trailing relative noise) and non-local URIs are validated and preserved
    protocol-aware, so ``s3://bucket/logs`` survives unchanged while an
    unsupported or malformed scheme raises :class:`ValueError` instead of
    being silently persisted. ``None`` passes through untouched.
    """
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError("locations must be non-empty strings")
    return str(UPath(value))


def validate_plan(plan: ToolExecutionPlan) -> None:
    """Validate one execution plan before initialization.

    Delegates to the model layer's single construction-time validator so
    repositories enforce the same structure and value rules the planning
    layer enforces.
    """
    validate_execution_plan(plan)


# The transition carriers of one StepSnapshot, in declaration order.
_EVIDENCE_FIELDS: tuple[str, ...] = (
    "backend_id",
    "process_id",
    "exit_code",
    "termination_signal",
    "duration_seconds",
    "stdout_location",
    "stderr_location",
    "error",
)

# Backend-supplied timing evidence: overlaid like other evidence (set only when
# carried), never part of transition ordering validation.
_BACKEND_TIMING_FIELDS: tuple[str, ...] = (
    "backend_started_at",
    "backend_finished_at",
    "backend_updated_at",
)

_STATUS_TIMESTAMP_FIELDS: dict[InvocationStatus, str] = {
    InvocationStatus.QUEUED: "queued_at",
    InvocationStatus.SUBMITTED: "submitted_at",
    InvocationStatus.RUNNING: "running_at",
    InvocationStatus.SUCCEEDED: "succeeded_at",
    InvocationStatus.FAILED: "failed_at",
    InvocationStatus.CANCELLED: "cancelled_at",
    InvocationStatus.UNKNOWN: "unknown_at",
}

_ALLOWED_EDGES: frozenset[tuple[InvocationStatus, InvocationStatus]] = frozenset(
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


def _utc_now() -> datetime:
    """Current timezone-aware UTC timestamp (isolated for test injection)."""
    return datetime.now(timezone.utc)


def _validate_force(force: object) -> bool:
    """Require an exact boolean for the cancellation force flag.

    The flag steers how a coordinator cancels active work, so a truthy
    non-boolean (for example ``1`` or ``"yes"``) must fail loudly rather
    than be coerced into a different escalation level than the caller
    intended. Mirrors the executor's exact-boolean ``dry_run`` rule.
    """
    if not isinstance(force, bool):
        raise InvalidConfigurationError("force must be a boolean")
    return force


def _merge_cancel_request(
    existing: CancellationRequest | None, force: bool
) -> CancellationRequest:
    """Merge one cancellation request into any already recorded request.

    Both backends share this merge so the control record is monotonic in
    one place: the first request stamps the state clock's UTC time, a
    later ``force=True`` escalates the record while preserving the
    original ``requested_at``, and any other repeat returns the recorded
    request unchanged — so a request can never be weakened or have its
    history rewritten. The identity of the returned value tells the
    caller whether anything changed and therefore whether a durable
    write is needed.
    """
    if existing is None:
        return CancellationRequest(requested_at=_utc_now(), force=force)
    if force and not existing.force:
        return replace(existing, force=True)
    return existing


def _validate_backend_timing(transition: StepTransition) -> None:
    """Require backend timing evidence to be timezone-aware UTC or absent.

    The recorder normalizes aware backend timestamps to UTC at ingestion; the
    repository is the strict boundary that prevents a raw caller-supplied
    value (a naive datetime would later serialize without an offset and fail
    decode) from entering state in any other form.
    """
    for field in _BACKEND_TIMING_FIELDS:
        value = getattr(transition, field)
        if value is None:
            continue
        if (
            not isinstance(value, datetime)
            or value.tzinfo is None
            or value.utcoffset() != timedelta(0)
        ):
            raise ValueError(f"{field} must be a timezone-aware UTC datetime or None")


def _validate_evidence(transition: StepTransition) -> None:
    """Validate that one transition's evidence matches its destination status."""
    terminal = transition.status in TERMINAL_INVOCATION_STATUSES
    exit_code = transition.exit_code
    signal = transition.termination_signal
    duration = transition.duration_seconds
    error = transition.error

    if exit_code is not None and (
        isinstance(exit_code, bool) or not isinstance(exit_code, int)
    ):
        raise ValueError("exit_code must be an integer")
    if signal is not None and (
        isinstance(signal, bool) or not isinstance(signal, int) or signal <= 0
    ):
        raise ValueError("termination_signal must be a positive integer")
    if exit_code is not None and signal is not None:
        raise ValueError("exit_code and termination_signal are mutually exclusive")
    if duration is not None and (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or not math.isfinite(duration)
        or duration < 0
    ):
        raise ValueError("duration_seconds must be a finite, non-negative number")
    if error is not None and not isinstance(error, InvocationError):
        raise ValueError("error must be an InvocationError")
    if not terminal and (
        exit_code is not None
        or signal is not None
        or duration is not None
        or error is not None
    ):
        raise ValueError(
            "non-terminal transitions must not carry terminal evidence "
            "(exit_code, termination_signal, duration, or error)"
        )
    _validate_backend_timing(transition)
    _validate_status_evidence(
        transition.status,
        exit_code=exit_code,
        termination_signal=signal,
        error=error,
        error_type=ValueError,
    )
    if transition.backend_id is not None and (
        not isinstance(transition.backend_id, str) or not transition.backend_id
    ):
        raise ValueError("backend_id must be a non-empty string")
    if transition.process_id is not None and (
        isinstance(transition.process_id, bool)
        or not isinstance(transition.process_id, int)
        or transition.process_id <= 0
    ):
        raise ValueError("process_id must be a positive integer")
    if transition.stdout_location is not None and not isinstance(
        transition.stdout_location, str
    ):
        raise ValueError("stdout_location must be a string")
    if transition.stderr_location is not None and not isinstance(
        transition.stderr_location, str
    ):
        raise ValueError("stderr_location must be a string")


def _validate_status_evidence(
    status: InvocationStatus,
    *,
    exit_code: int | None,
    termination_signal: int | None,
    error: InvocationError | None,
    error_type: type[ValueError] | type[RuntimeError],
) -> None:
    """Enforce one terminal-evidence contract for writes and JSON reads."""
    if status is InvocationStatus.SUCCEEDED:
        if exit_code not in (None, 0):
            raise error_type("succeeded status permits only exit_code 0 or null")
        if termination_signal is not None:
            raise error_type("succeeded status must not carry a termination signal")
        if error is not None:
            raise error_type("succeeded status must not carry an error")
    if status is InvocationStatus.FAILED and exit_code == 0:
        raise error_type("failed status must not carry exit_code 0")


@dataclass(frozen=True, slots=True)
class TransitionNormalization:
    """Metadata describing one applied transition's observation normalization.

    Produced by the shared normalization path when a proposed observation
    timestamp was earlier than the step's authoritative latest recorded
    observation time (a non-monotonic local clock read). The repository
    persists the ``effective_timestamp`` while retaining the caller's raw
    transition for exact-replay identity; the recorder turns this metadata
    into one post-persistence diagnostic.
    """

    proposed_timestamp: datetime
    effective_timestamp: datetime
    affected_field: str
    discrepancy_seconds: float


@dataclass(frozen=True, slots=True)
class PreparedTransition:
    """Shared prepare outcome: ``effective`` is the transition to persist.

    It is raw or normalized per ``normalization``; ``replayed`` is the explicit
    exact-replay verdict from the raw-identity pass, which repositories branch on.
    """

    effective: StepTransition
    normalization: TransitionNormalization | None
    replayed: bool


def _latest_recorded_observation(current: StepSnapshot) -> datetime | None:
    """The step's latest recorded observation time.

    Includes ``queued_at`` so the floor also covers the first transition and
    queued-step terminal observations. Ties keep the first populated field in
    ``_STATUS_TIMESTAMP_FIELDS`` declaration order.
    """
    latest: datetime | None = None
    for field in _STATUS_TIMESTAMP_FIELDS.values():
        value = getattr(current, field)
        if value is not None and (latest is None or value > latest):
            latest = value
    return latest


def normalize_transition(
    current: StepSnapshot, transition: StepTransition
) -> tuple[StepTransition, TransitionNormalization | None]:
    """Rewrite one proposed observation time onto the step's non-decreasing floor.

    Local UTC wall-clock reads are not monotonic; the persisted observation
    timeline stays non-decreasing by raising the proposed timestamp to the
    step's latest recorded observation time. The returned transition is the
    caller's object unchanged when no adjustment is needed.
    Pure: no clock reads or I/O, so results are stable across replays of unchanged state.
    """
    latest = _latest_recorded_observation(current)
    if latest is None or transition.timestamp >= latest:
        return transition, None
    effective_timestamp = latest
    normalized = replace(transition, timestamp=effective_timestamp)
    normalization = TransitionNormalization(
        proposed_timestamp=transition.timestamp,
        effective_timestamp=effective_timestamp,
        affected_field=_STATUS_TIMESTAMP_FIELDS[transition.status],
        discrepancy_seconds=(
            effective_timestamp - transition.timestamp
        ).total_seconds(),
    )
    return normalized, normalization


def validate_transition(
    current: StepSnapshot,
    transition: StepTransition,
    previously_applied: StepTransition | None,
) -> bool:
    """Validate one transition against its step and this repository's history.

    Returns ``True`` when the transition is an exact repeat of the transition
    this repository already applied (an idempotent no-op). Raises
    :class:`ValueError` for illegal edges, invalid timestamps, incompatible
    evidence, or a repeat that differs from the applied transition.
    """
    return _validate_transition(
        current, transition, previously_applied, with_timeline=True
    )


def _validate_transition(
    current: StepSnapshot,
    transition: StepTransition,
    previously_applied: StepTransition | None,
    *,
    with_timeline: bool,
) -> bool:
    """Validate one transition, optionally enforcing the observation timeline.

    The ``with_timeline=False`` pass is the raw-identity check the shared
    normalization path runs before rewriting a backward observation: exact
    replays must be recognized on the caller's raw transition, and changed
    repeats must stay rejected, before any normalization can make them look
    different or identical.
    """
    if not isinstance(transition, StepTransition):
        raise ValueError("transition must be a StepTransition")
    if not isinstance(transition.status, InvocationStatus):
        raise ValueError("transition status must be an InvocationStatus")
    if transition.status is InvocationStatus.QUEUED:
        raise ValueError("queued is an initial state, not a transition destination")
    timestamp = transition.timestamp
    if (
        not isinstance(timestamp, datetime)
        or timestamp.tzinfo is None
        or timestamp.utcoffset() != timedelta(0)
    ):
        raise ValueError("transition timestamps must be timezone-aware UTC values")

    if current.status is transition.status:
        # A transition back into the step's current status is only ever an
        # idempotent repeat, and only when it exactly matches the transition
        # this repository applied. Any deviation is rejected rather than
        # silently accepted, applied, or reinterpreted.
        if previously_applied is not None and previously_applied == transition:
            return True
        raise ValueError(
            "repeating a transition requires the identical timestamp and "
            "evidence, or the transition must move the step to a new status"
        )

    if current.status in TERMINAL_INVOCATION_STATUSES:
        raise ValueError(
            f"step is terminal ({current.status.value}); no outgoing transitions exist"
        )
    if (current.status, transition.status) not in _ALLOWED_EDGES:
        raise ValueError(
            f"illegal transition {current.status.value} -> {transition.status.value}"
        )
    for field in ("backend_id", "process_id"):
        recorded = getattr(current, field)
        proposed = getattr(transition, field)
        if recorded is not None and proposed is not None and proposed != recorded:
            raise ValueError(
                f"transition {field} {proposed!r} conflicts with recorded {recorded!r}"
            )
    if with_timeline:
        # The step's timeline is monotone: a transition can never rewind
        # queued_at or any earlier status timestamp the step has recorded.
        for field in (
            "queued_at",
            "submitted_at",
            "running_at",
            "succeeded_at",
            "failed_at",
            "cancelled_at",
            "unknown_at",
        ):
            populated = getattr(current, field)
            if populated is not None and timestamp < populated:
                raise ValueError(
                    "transition timestamps must not precede the step's "
                    f"{field} timestamp"
                )
    _validate_evidence(transition)
    return False


def prepare_transition(
    current: StepSnapshot,
    transition: StepTransition,
    previously_applied: StepTransition | None,
) -> PreparedTransition:
    """Validate the raw transition strictly, then normalize its observation.

    The single shared prepare-normalize path both repositories call under
    their existing single-writer lock, against the authoritative current
    snapshot. Ordering is invariant:

    1. exactly replay detection and every structural/edge/identity/evidence
       gate run on the *raw* caller-supplied transition (backward observation
       is ignored at this stage);
    2. the proposed observation is raised to the latest recorded observation;
    3. the timeline gate enforces the normalized transition, which cannot
       violate it by construction.

    Returns one :class:`PreparedTransition` carrying the effective transition,
    metadata describing any normalization, and the explicit replay verdict the
    raw-identity pass computed. Raises :class:`ValueError` exactly
    as the strict direct validator does; an exact replay returns the caller's
    transition with no normalization metadata.
    """
    replayed = _validate_transition(
        current, transition, previously_applied, with_timeline=False
    )
    if replayed:
        return PreparedTransition(
            effective=transition, normalization=None, replayed=True
        )
    effective, normalization = normalize_transition(current, transition)
    _validate_transition(current, effective, previously_applied, with_timeline=True)
    return PreparedTransition(
        effective=effective, normalization=normalization, replayed=False
    )


def apply_transition(current: StepSnapshot, transition: StepTransition) -> StepSnapshot:
    """Project one validated transition onto a step snapshot.

    Sets exactly the destination status timestamp and overlays only the
    evidence the transition carries; evidence accumulated by earlier
    transitions is retained. Backend timing fields overlay exactly like the
    other evidence fields.
    """
    updates: dict[str, object] = {
        _STATUS_TIMESTAMP_FIELDS[transition.status]: transition.timestamp
    }
    for field in _EVIDENCE_FIELDS + _BACKEND_TIMING_FIELDS:
        value = getattr(transition, field)
        if value is not None:
            updates[field] = value
    return replace(current, status=transition.status, **updates)


def derive_run_status(steps: Sequence[StepSnapshot]) -> ToolRunStatus:
    """Derive the aggregate run status from current step snapshots.

    Terminal categories take precedence in the order ``unknown``,
    ``cancelled``, ``failed``, ``succeeded``; any active or mixed
    terminal/queued set is ``running``; all queued is ``queued``.
    """
    if not steps:
        return ToolRunStatus.QUEUED  # unreachable: plan validation forbids it
    if not all(step.status in TERMINAL_INVOCATION_STATUSES for step in steps):
        has_active = any(
            step.status in (InvocationStatus.SUBMITTED, InvocationStatus.RUNNING)
            for step in steps
        )
        has_terminal = any(
            step.status in TERMINAL_INVOCATION_STATUSES for step in steps
        )
        if has_active or has_terminal:
            return ToolRunStatus.RUNNING
        return ToolRunStatus.QUEUED
    statuses = {step.status for step in steps}
    if InvocationStatus.UNKNOWN in statuses:
        return ToolRunStatus.UNKNOWN
    if InvocationStatus.CANCELLED in statuses:
        return ToolRunStatus.CANCELLED
    if InvocationStatus.FAILED in statuses:
        return ToolRunStatus.FAILED
    return ToolRunStatus.SUCCEEDED


# ---------------------------------------------------------------------------
# Owned value freezing
#
# Repository snapshots must be detached, immutable values: frozen dataclasses
# alone do not freeze nested mappings. The owned in-memory form uses
# MappingProxyType/tuples; JSON codecs thaw them back to plain objects.
# ---------------------------------------------------------------------------


def _freeze_json(value: object) -> Any:
    """Deep-copy one JSON-compatible value into a read-only in-memory form.

    The owned form replaces dicts/lists with MappingProxyType/tuples, which
    are JSON-equivalent containers but intentionally widen ``JSONValue``, so
    this internal boundary returns ``Any``; callers cast back to the
    ``Mapping[str, JSONValue]`` fields they target.
    """
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: _freeze_json(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _freeze_command(command: ToolCommand) -> ToolCommand:
    return ToolCommand(
        step_key=command.step_key,
        argv=tuple(command.argv),
        env=cast(Mapping[str, str], _freeze_json(cast(JSONValue, command.env))),
    )


def _owned_plan(plan: ToolExecutionPlan) -> ToolExecutionPlan:
    """Return a detached copy of one plan whose nested values are frozen."""
    return ToolExecutionPlan(
        run_id=plan.run_id,
        tool_name=plan.tool_name,
        output_path=plan.output_path,
        provenance=cast(Mapping[str, JSONValue], _freeze_json(plan.provenance)),
        invoker_type=plan.invoker_type,
        invoker_config=cast(Mapping[str, JSONValue], _freeze_json(plan.invoker_config)),
        steps=tuple(
            PlannedStep(
                step_key=step.step_key,
                tool_config=cast(
                    Mapping[str, JSONValue], _freeze_json(step.tool_config)
                ),
                command=_freeze_command(step.command),
            )
            for step in plan.steps
        ),
    )


# ---------------------------------------------------------------------------
# In-memory implementation
# ---------------------------------------------------------------------------


class _InMemoryBackingState:
    """Shared private read capability over one in-memory repository.

    This object owns the lock and the current plan/step containers and
    exposes only reads. The repository and its reader facade both reference
    this same backing state: the facade can therefore observe live state
    without ever holding or discovering the writable repository, because no
    attribute anywhere on the facade's object graph refers to it.
    """

    __slots__ = ("_lock", "_plan", "_steps")

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._plan: ToolExecutionPlan | None = None
        self._steps: dict[str, StepSnapshot] = {}

    def _require_initialized(self) -> None:
        if self._plan is None:
            raise RuntimeError("repository has not been initialized")

    def refresh(self) -> None:
        with self._lock:
            self._require_initialized()

    def snapshot(self) -> RunSnapshot:
        with self._lock:
            self._require_initialized()
            plan = cast(ToolExecutionPlan, self._plan)
            steps = tuple(self._steps[step.step_key] for step in plan.steps)
            return RunSnapshot(plan=plan, status=derive_run_status(steps), steps=steps)

    def get_step(self, step_key: str) -> StepSnapshot:
        with self._lock:
            self._require_initialized()
            if step_key not in self._steps:
                raise KeyError(f"unknown step key {step_key!r}")
            return self._steps[step_key]


class _InMemoryRunStateReader:
    """Read-only facade over one in-memory repository's backing state.

    Only the three reader methods exist on this object's runtime surface;
    its single private attribute is the shared read-only backing state, and
    the writable repository is never reachable through it.
    """

    __slots__ = ("_backing",)

    def __init__(self, backing: _InMemoryBackingState) -> None:
        self._backing = backing

    def refresh(self) -> None:
        self._backing.refresh()

    def snapshot(self) -> RunSnapshot:
        return self._backing.snapshot()

    def get_step(self, step_key: str) -> StepSnapshot:
        return self._backing.get_step(step_key)


class InMemoryRunStateRepository:
    """One locked, non-durable, path-free run-state repository.

    Initialization stores a detached, frozen plan and one queued snapshot per
    step. Transitions are validated through the shared validator and applied
    by replacement so retained snapshots never mutate. No directory is
    normalized, stored, or touched and nothing is persisted: in-memory run
    state has no filesystem location. ``reader()`` returns one stable facade
    over the shared backing read state; the facade never references this
    repository.
    """

    def __init__(self) -> None:
        self._state = _InMemoryBackingState()
        self._applied: dict[str, StepTransition] = {}
        self._reader_facade: _InMemoryRunStateReader | None = None

    # -- lifecycle ----------------------------------------------------------

    def _require_initialized(self) -> None:
        self._state._require_initialized()

    def initialize(self, plan: ToolExecutionPlan) -> None:
        with self._state._lock:
            if self._state._plan is not None:
                raise RuntimeError(
                    "repository is already initialized; one run per repository"
                )
            validate_plan(plan)
            owned = _owned_plan(plan)
            queued_at = _utc_now()
            snapshots: dict[str, StepSnapshot] = {}
            for step in owned.steps:
                key = step.step_key
                snapshots[key] = StepSnapshot(
                    run_id=owned.run_id,
                    step_key=key,
                    tool_name=owned.tool_name,
                    status=InvocationStatus.QUEUED,
                    tool_config=step.tool_config,
                    command=step.command,
                    output_path=owned.output_path,
                    queued_at=queued_at,
                )
            self._state._plan = owned
            self._state._steps = snapshots
            self._applied = {}

    # -- mutation -----------------------------------------------------------

    def transition(
        self, step_key: str, transition: StepTransition
    ) -> TransitionNormalization | None:
        with self._state._lock:
            self._require_initialized()
            current = self._state._steps.get(step_key)
            if current is None:
                raise ValueError(f"unknown step key {step_key!r}")
            outcome = prepare_transition(
                current, transition, self._applied.get(step_key)
            )
            if outcome.replayed:
                # Exact replay: idempotent no-op.
                return None
            self._state._steps[step_key] = apply_transition(current, outcome.effective)
            # Replay identity is the caller's raw transition; the normalized
            # projection is what gets persisted.
            self._applied[step_key] = transition
            return outcome.normalization

    # -- reads --------------------------------------------------------------

    def refresh(self) -> None:
        self._state.refresh()

    def snapshot(self) -> RunSnapshot:
        return self._state.snapshot()

    def get_step(self, step_key: str) -> StepSnapshot:
        return self._state.get_step(step_key)

    def reader(self) -> RunStateReader:
        with self._state._lock:
            self._require_initialized()
            if self._reader_facade is None:
                self._reader_facade = _InMemoryRunStateReader(self._state)
            return self._reader_facade


class InMemoryRunStateBackend:
    """Process-local, path-free run-state backend.

    State lives only in memory for this process's lifetime: there is no
    state directory, no filesystem operation, and no cross-instance
    visibility — a run is reachable only through the same backend instance
    that initialized it, and automatic eviction is out of scope.

    ``_lock`` serializes the reservation registry. ``_initializing`` is the
    reservation set consulted before publication, and ``_readers`` maps
    published run IDs to their read-only reader facades. ``initialize``
    reserves the ID under the lock, initializes a fresh repository outside
    it, then atomically replaces the reservation with the repository's
    reader; a failed initialization releases the reservation so the ID is
    neither published nor permanently consumed. The writable repository is
    returned only to the caller and is never stored in the lookup registry,
    so ``get_reader`` can only ever expose readers.

    ``_cancel_requests`` holds the per-run cancellation control records.
    Both control operations require the run to be published and merge
    under the same registry lock, so a request targets a real run of this
    backend and escalates monotonically even under concurrent callers.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initializing: set[str] = set()
        self._readers: dict[str, RunStateReader] = {}
        self._cancel_requests: dict[str, CancellationRequest] = {}

    def initialize(self, plan: ToolExecutionPlan) -> InMemoryRunStateRepository:
        """Reserve ``plan.run_id`` and initialize one fresh repository.

        Args:
            plan: The fully validated execution plan to own. Its ``run_id``
                must match the shared executor identity rule; a malformed ID
                raises :class:`InvalidConfigurationError` before anything is
                reserved.

        Returns:
            One fresh, initialized, path-free repository. The backend retains
            only its reader facade, never the writable object.

        Raises:
            FileExistsError: If ``plan.run_id`` is already reserved by a
                concurrent initializer or already published on this backend.
        """
        run_id = validate_run_id(plan.run_id)
        with self._lock:
            if run_id in self._initializing or run_id in self._readers:
                raise FileExistsError(
                    errno.EEXIST,
                    f"run {run_id!r} is already reserved on this backend; "
                    "refusing to resume or overwrite",
                )
            self._initializing.add(run_id)
        try:
            repository = InMemoryRunStateRepository()
            repository.initialize(plan)
        except BaseException:
            # A failed initialization must never publish a reader; releasing
            # the reservation keeps the ID reusable for a later attempt.
            with self._lock:
                self._initializing.discard(run_id)
            raise
        reader = repository.reader()
        with self._lock:
            self._initializing.discard(run_id)
            self._readers[run_id] = reader
        return repository

    def get_reader(self, run_id: str) -> RunStateReader:
        """Return the read-only reader for one published run.

        Args:
            run_id: The executor-shape run identity to look up.

        Returns:
            The registered reader facade; never a writable repository.

        Raises:
            InvalidConfigurationError: If ``run_id`` is not exactly 32
                lowercase hexadecimal characters.
            FileNotFoundError: If no run with this ID has been published on
                this backend instance.
        """
        run_id = validate_run_id(run_id)
        with self._lock:
            reader = self._readers[run_id] if run_id in self._readers else None
        if reader is None:
            raise FileNotFoundError(
                errno.ENOENT,
                f"no in-memory run state recorded for {run_id!r}",
            )
        return reader

    def list_run_ids(self) -> tuple[str, ...]:
        """Return the run IDs published on this backend, in publication order.

        The snapshot is taken under the registry lock, so a concurrent
        ``initialize`` has either published its reader before the scan
        (the run is listed) or not (the reserved ID is absent) — an
        in-progress reservation is never listed, matching the JSON
        backend's omission of unpublished directories. Order is the
        registry's insertion order, deliberately unspecified for callers.

        Returns:
            The run IDs published on this backend instance so far.
        """
        with self._lock:
            return tuple(self._readers)

    def request_cancel(
        self, run_id: str, *, force: bool = False
    ) -> CancellationRequest:
        """Record one cancellation request for a published run of this backend.

        Both the publication check and the request merge run under the
        registry lock, so a request can only target a run this backend
        actually published and concurrent requests still merge
        monotonically.

        Args:
            run_id: The executor-shape run identity to request
                cancellation for.
            force: Whether the requester asks for forced cancellation;
                must be an exact boolean.

        Returns:
            The durable request now in effect for the run: the first
            request, an escalated merge, or the unchanged existing one.

        Raises:
            InvalidConfigurationError: If ``run_id`` is not exactly 32
                lowercase hexadecimal characters, or ``force`` is not a
                boolean.
            FileNotFoundError: If no run with this ID has been published
                on this backend instance.
        """
        run_id = validate_run_id(run_id)
        force = _validate_force(force)
        with self._lock:
            if run_id not in self._readers:
                raise FileNotFoundError(
                    errno.ENOENT,
                    f"no in-memory run state recorded for {run_id!r}",
                )
            existing = self._cancel_requests.get(run_id)
            recorded = _merge_cancel_request(existing, force)
            if recorded is not existing:
                self._cancel_requests[run_id] = recorded
            return recorded

    def get_cancel_request(self, run_id: str) -> CancellationRequest | None:
        """Return the cancellation request recorded for a published run.

        The control read shares the registry lock with the request write,
        so it observes either the request before the merge or the one
        after it, never a partial record.

        Args:
            run_id: The executor-shape run identity to read the recorded
                cancellation request for.

        Returns:
            The durable request in effect for the run, or ``None`` when
            no request has been recorded.

        Raises:
            InvalidConfigurationError: If ``run_id`` is not exactly 32
                lowercase hexadecimal characters.
            FileNotFoundError: If no run with this ID has been published
                on this backend instance.
        """
        run_id = validate_run_id(run_id)
        with self._lock:
            if run_id not in self._readers:
                raise FileNotFoundError(
                    errno.ENOENT,
                    f"no in-memory run state recorded for {run_id!r}",
                )
            return self._cancel_requests.get(run_id)


# ---------------------------------------------------------------------------
# JSON durability: versioned codecs, atomic replacement, and readers
# ---------------------------------------------------------------------------

#: Schema version written by this package (v3: adds three nullable backend timing
#: fields to step documents). Valid v2 families remain readable (legacy_mixed
#: semantics); v1 and anything else is rejected.
SCHEMA_VERSION: Final[int] = 3

#: Schema versions this package decodes for run-state (manifest and step)
#: documents. Reads are version-aware with per-version exact key sets;
#: anything else -- including v1 -- fails closed by name.
_SUPPORTED_VERSIONS: tuple[int, ...] = (2, 3)

_MANIFEST_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "run_id",
        "tool_name",
        "output_path",
        "provenance",
        "invoker_type",
        "invoker_config",
        "steps",
    }
)

#: Exact step-document key set for version-2 step documents: the status
#: observation timestamps plus accumulated evidence, without backend timing.
_STEP_DOCUMENT_KEYS_V2: frozenset[str] = frozenset(
    {
        "schema_version",
        "run_id",
        "step_key",
        "status",
        "queued_at",
        "submitted_at",
        "running_at",
        "succeeded_at",
        "failed_at",
        "cancelled_at",
        "unknown_at",
        "backend_id",
        "process_id",
        "exit_code",
        "termination_signal",
        "duration_seconds",
        "stdout_location",
        "stderr_location",
        "error",
    }
)

#: Exact step-document key set for version-3 step documents: the version-2
#: set plus the three nullable backend timing evidence fields, always present.
_STEP_DOCUMENT_KEYS_V3: frozenset[str] = _STEP_DOCUMENT_KEYS_V2 | frozenset(
    {
        "backend_started_at",
        "backend_finished_at",
        "backend_updated_at",
    }
)

_STEP_DOCUMENT_KEYS_BY_VERSION: Final[dict[int, frozenset[str]]] = {
    2: _STEP_DOCUMENT_KEYS_V2,
    3: _STEP_DOCUMENT_KEYS_V3,
}

_STATUS_BY_NAME: dict[str, InvocationStatus] = {
    member.value: member for member in InvocationStatus
}

_TIMESTAMP_FIELDS: tuple[str, ...] = (
    "queued_at",
    "submitted_at",
    "running_at",
    "succeeded_at",
    "failed_at",
    "cancelled_at",
    "unknown_at",
)


def _thaw_json(value: Any) -> JSONValue:
    """Deep-copy a frozen in-memory JSON value back to plain JSON containers."""
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_json(item) for item in value]
    return value


def _json_text(document: Mapping[str, Any]) -> str:
    """Deterministically encode one document with sorted keys plus a newline.

    ``allow_nan=False`` keeps the emitted JSON strict: a non-finite float
    (NaN or an infinity) anywhere in the document raises :class:`ValueError`
    instead of writing a non-standard ``NaN``/``Infinity`` literal.
    """
    return (
        json.dumps(
            document, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
        )
        + "\n"
    )


def _require_field(
    document: Mapping[str, Any],
    name: str,
    expected: type[Any] | tuple[type[Any], ...],
) -> Any:
    value = document[name]
    if (
        isinstance(value, bool)
        and expected is not bool
        and (
            (isinstance(expected, tuple) and bool in expected)
            or expected in (int, float)
        )
    ):
        # bool is a subclass of int; JSON documents never encode booleans as
        # numbers, so a bool in a numeric field is always corrupt.
        raise RuntimeError(f"field {name!r} has invalid type {type(value).__name__}")
    if not isinstance(value, expected):
        raise RuntimeError(f"field {name!r} has invalid type {type(value).__name__}")
    return value


def _required_str(document: Mapping[str, Any], name: str) -> str:
    value = _require_field(document, name, str)
    if not value:
        raise RuntimeError(f"field {name!r} must be non-empty")
    return value


def encode_plan_document(plan: ToolExecutionPlan) -> dict[str, Any]:
    """Versioned persisted-plan DTO for ``run.json``.

    Provenance is always emitted -- ``{}`` for raw configs, the facade record
    otherwise -- so the on-disk key set is identical for every run regardless
    of schema version.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": plan.run_id,
        "tool_name": plan.tool_name,
        "output_path": plan.output_path,
        "provenance": _thaw_json(plan.provenance),
        "invoker_type": plan.invoker_type,
        "invoker_config": _thaw_json(plan.invoker_config),
        "steps": [
            {
                "step_key": step.step_key,
                "tool_config": _thaw_json(step.tool_config),
                "command": {
                    "argv": list(step.command.argv),
                    "env": dict(step.command.env),
                },
            }
            for step in plan.steps
        ],
    }


def _validate_json_nested(value: Any, field: str, active: set[int]) -> None:
    """Recursively require one value to be strict, cycle-free JSON data.

    ``json.loads`` can never produce them, but a direct Python caller can
    hand ``decode_plan_document`` a mapping whose config containers hold
    arbitrary objects, non-string keys, non-finite numbers, or reference
    cycles. Each is rejected as :class:`RuntimeError` here so the frozen
    containers a plan owns are always plain JSON.
    """
    if isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError(f"field {field!r} contains a non-finite number")
    if value is None or isinstance(value, (str, bool, int, float)):
        return
    if isinstance(value, (list, tuple, Mapping)):
        identity = id(value)
        if identity in active:
            raise RuntimeError(f"field {field!r} contains a reference cycle")
        active.add(identity)
        try:
            if isinstance(value, Mapping):
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise RuntimeError(
                            f"field {field!r} contains non-string key {key!r}"
                        )
                    _validate_json_nested(item, field, active)
            else:
                for item in value:
                    _validate_json_nested(item, field, active)
        finally:
            active.discard(identity)
        return
    raise RuntimeError(
        f"field {field!r} contains a non-JSON value of type {type(value).__name__}"
    )


def decode_plan_document(document: Any) -> ToolExecutionPlan:
    """Decode one ``run.json`` document into a frozen execution plan.

    Fail-closed against unknown schema versions (including every version-1
    manifest, whose key set also differs), unknown fields, malformed types,
    non-JSON config values, and duplicate or empty step keys. Version-2 and
    version-3 manifests decode identically; the reader threads the
    manifest version into the per-step decoder to enforce family agreement.
    No named class recorded in the document is ever imported or instantiated.
    """
    if not isinstance(document, Mapping):
        raise RuntimeError("run document must be a JSON object")
    # The version is checked before the exact-key set so a version-1 manifest
    # -- which also carries a different key set -- is rejected by name as an
    # unsupported schema version instead of surfacing as an ambiguously
    # malformed document. A document without any version is equally invalid.
    version = document.get("schema_version")
    if version not in _SUPPORTED_VERSIONS:
        raise RuntimeError(f"unsupported run-state schema version {version!r}")
    if set(document) != _MANIFEST_KEYS:
        raise RuntimeError("run document has unknown or missing fields")
    # Strict type re-validation after the key-set gate: equality alone would
    # admit values that compare equal to SCHEMA_VERSION but are not the JSON
    # integer the encoder writes (for example the float 2.0).
    _require_field(document, "schema_version", int)
    run_id = _required_str(document, "run_id")
    tool_name = _required_str(document, "tool_name")
    output_path = _required_str(document, "output_path")
    invoker_type = _required_str(document, "invoker_type")
    for name in ("provenance", "invoker_config"):
        if not isinstance(document[name], Mapping):
            raise RuntimeError(f"field {name!r} must be a JSON object")
        _validate_json_nested(document[name], name, set())
    steps = document["steps"]
    if not isinstance(steps, list) or not steps:
        raise RuntimeError("field 'steps' must be a non-empty JSON array")
    planned_steps: list[PlannedStep] = []
    seen_keys: set[str] = set()
    for entry in steps:
        if not isinstance(entry, Mapping) or set(entry) != {
            "step_key",
            "tool_config",
            "command",
        }:
            raise RuntimeError(
                "each step entry must have exactly step_key, tool_config, command"
            )
        step_key = _required_str(entry, "step_key")
        if step_key in seen_keys:
            raise RuntimeError(f"duplicate step key {step_key!r}")
        seen_keys.add(step_key)
        tool_config = entry["tool_config"]
        if not isinstance(tool_config, Mapping):
            raise RuntimeError("step tool_config must be a JSON object")
        _validate_json_nested(tool_config, f"step {step_key!r} tool_config", set())
        command = entry["command"]
        if not isinstance(command, Mapping) or set(command) != {"argv", "env"}:
            raise RuntimeError("step command must have exactly argv and env")
        argv = command["argv"]
        if (
            not isinstance(argv, list)
            or not argv
            or not all(isinstance(token, str) for token in argv)
        ):
            raise RuntimeError(
                "step command argv must be a non-empty JSON array of strings"
            )
        env = command["env"]
        if not isinstance(env, Mapping) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in env.items()
        ):
            raise RuntimeError("step command env must be a JSON object of string pairs")
        planned_steps.append(
            PlannedStep(
                step_key=step_key,
                tool_config=cast(Mapping[str, JSONValue], _freeze_json(tool_config)),
                command=ToolCommand(
                    step_key=step_key,
                    argv=tuple(argv),
                    env=cast(Mapping[str, str], _freeze_json(env)),
                ),
            )
        )
    return ToolExecutionPlan(
        run_id=run_id,
        tool_name=tool_name,
        output_path=output_path,
        provenance=cast(Mapping[str, JSONValue], _freeze_json(document["provenance"])),
        invoker_type=invoker_type,
        invoker_config=cast(
            Mapping[str, JSONValue], _freeze_json(document["invoker_config"])
        ),
        steps=tuple(planned_steps),
    )


def _parse_timestamp(value: Any, field: str) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise RuntimeError(f"field {field!r} must be an ISO 8601 string or null")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise RuntimeError(f"field {field!r} is not an ISO 8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise RuntimeError(f"field {field!r} must be timezone-aware UTC")
    return parsed


def _progress_evidence(
    document: Mapping[str, Any], snapshot_fields: dict[str, Any]
) -> dict[str, Any]:
    """Validate and collect one document's evidence fields into snapshot kwargs."""
    backend_id = document["backend_id"]
    if backend_id is not None and (not isinstance(backend_id, str) or not backend_id):
        raise RuntimeError("backend_id must be a non-empty string or null")
    snapshot_fields["backend_id"] = backend_id

    process_id = document["process_id"]
    if process_id is not None and (
        isinstance(process_id, bool)
        or not isinstance(process_id, int)
        or process_id <= 0
    ):
        raise RuntimeError("process_id must be a positive integer or null")
    snapshot_fields["process_id"] = process_id

    exit_code = document["exit_code"]
    if exit_code is not None and (
        isinstance(exit_code, bool) or not isinstance(exit_code, int)
    ):
        raise RuntimeError("exit_code must be an integer or null")
    snapshot_fields["exit_code"] = exit_code

    signal = document["termination_signal"]
    if signal is not None and (
        isinstance(signal, bool) or not isinstance(signal, int) or signal <= 0
    ):
        raise RuntimeError("termination_signal must be a positive integer or null")
    snapshot_fields["termination_signal"] = signal
    if exit_code is not None and signal is not None:
        raise RuntimeError("exit_code and termination_signal are mutually exclusive")

    duration = document["duration_seconds"]
    if duration is not None and (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or not math.isfinite(duration)
        or duration < 0
    ):
        raise RuntimeError(
            "duration_seconds must be a finite, non-negative number or null"
        )
    snapshot_fields["duration_seconds"] = duration

    for name in ("stdout_location", "stderr_location"):
        value = document[name]
        if value is not None and not isinstance(value, str):
            raise RuntimeError(f"{name} must be a string or null")
        snapshot_fields[name] = value

    error = document["error"]
    if error is not None:
        if (
            not isinstance(error, Mapping)
            or set(error) != {"type_name", "message", "errno"}
            or not isinstance(error["type_name"], str)
            or not isinstance(error["message"], str)
        ):
            raise RuntimeError("error must carry type_name, message, and errno")
        errno_value = error["errno"]
        if errno_value is not None and (
            isinstance(errno_value, bool) or not isinstance(errno_value, int)
        ):
            raise RuntimeError("error errno must be an integer or null")
        snapshot_fields["error"] = InvocationError(
            type_name=error["type_name"],
            message=error["message"],
            errno=errno_value,
        )
    return snapshot_fields


def encode_step_document(snapshot: StepSnapshot) -> dict[str, Any]:
    """Version-3 step DTO: status, timestamps, and accumulated evidence only.

    Backend timing fields are always emitted (nullable) so the on-disk key
    set is fixed for every v3 step document. ``timestamp_semantics`` is
    deliberately excluded: it is derived from the schema version at read
    time, never persisted.
    """
    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": snapshot.run_id,
        "step_key": snapshot.step_key,
        "status": snapshot.status.value,
    }
    for field in _TIMESTAMP_FIELDS:
        value = getattr(snapshot, field)
        document[field] = value.isoformat() if value is not None else None
    for field in _BACKEND_TIMING_FIELDS:
        value = getattr(snapshot, field)
        document[field] = value.isoformat() if value is not None else None
    document["backend_id"] = snapshot.backend_id
    document["process_id"] = snapshot.process_id
    document["exit_code"] = snapshot.exit_code
    document["termination_signal"] = snapshot.termination_signal
    document["duration_seconds"] = snapshot.duration_seconds
    document["stdout_location"] = snapshot.stdout_location
    document["stderr_location"] = snapshot.stderr_location
    document["error"] = (
        {
            "type_name": snapshot.error.type_name,
            "message": snapshot.error.message,
            "errno": snapshot.error.errno,
        }
        if snapshot.error is not None
        else None
    )
    return document


_TERMINAL_TIMESTAMP_FIELDS: dict[InvocationStatus, str] = {
    InvocationStatus.SUCCEEDED: "succeeded_at",
    InvocationStatus.FAILED: "failed_at",
    InvocationStatus.CANCELLED: "cancelled_at",
    InvocationStatus.UNKNOWN: "unknown_at",
}

_TERMINAL_TIMESTAMP_NAMES: tuple[str, ...] = (
    "succeeded_at",
    "failed_at",
    "cancelled_at",
    "unknown_at",
)


def _validate_snapshot_timeline(
    status: InvocationStatus, fields: dict[str, Any]
) -> None:
    """Validate one document's status timestamps as one coherent timeline.

    Every document carries a queued timestamp; a step's own status timestamp
    must be present; timestamps for statuses the step has not reached must be
    absent; at most one terminal timestamp may exist and it must belong to
    the current status; and the timeline from queued through the current
    status must be non-decreasing.
    """
    queued_at = fields["queued_at"]
    if queued_at is None:
        raise RuntimeError("step documents must carry a queued_at timestamp")
    set_terminals = [
        name for name in _TERMINAL_TIMESTAMP_NAMES if fields[name] is not None
    ]
    if len(set_terminals) > 1:
        raise RuntimeError("step documents must carry at most one terminal timestamp")
    if status is InvocationStatus.QUEUED:
        later = ("submitted_at", "running_at") + _TERMINAL_TIMESTAMP_NAMES
        if any(fields[name] is not None for name in later):
            raise RuntimeError(
                "queued step documents must not carry later status timestamps"
            )
    elif status is InvocationStatus.SUBMITTED:
        if fields["submitted_at"] is None:
            raise RuntimeError("submitted step documents must carry submitted_at")
        if fields["running_at"] is not None or set_terminals:
            raise RuntimeError(
                "submitted step documents must not carry later status timestamps"
            )
    elif status is InvocationStatus.RUNNING:
        if fields["submitted_at"] is None:
            raise RuntimeError("running step documents must carry submitted_at")
        if fields["running_at"] is None:
            raise RuntimeError("running step documents must carry running_at")
        if set_terminals:
            raise RuntimeError(
                "running step documents must not carry terminal timestamps"
            )
    else:
        own = _TERMINAL_TIMESTAMP_FIELDS[status]
        if fields[own] is None:
            raise RuntimeError(f"{status.value} step documents must carry {own}")
        if any(name != own for name in set_terminals):
            raise RuntimeError(
                "step documents must not carry an unrelated terminal timestamp"
            )
    if fields["running_at"] is not None and fields["submitted_at"] is None:
        raise RuntimeError(
            "step documents must not set running_at without submitted_at"
        )
    previous = cast(datetime, queued_at)
    for name in ("submitted_at", "running_at"):
        value = fields[name]
        if value is None:
            continue
        if value < previous:
            raise RuntimeError(f"step document timeline is incoherent at {name}")
        previous = value
    if set_terminals and cast(datetime, fields[set_terminals[0]]) < previous:
        raise RuntimeError("step document terminal timestamp precedes earlier progress")


def decode_step_snapshot(
    document: Any, plan: ToolExecutionPlan, *, plan_version: int | None = None
) -> StepSnapshot:
    """Decode one step document against its plan into a snapshot.

    Version-aware and fail-closed: version 3 documents decode with the three
    backend timing fields (strict timezone-aware UTC or null), version 2
    documents decode with the backend fields set to ``None`` and
    ``legacy_mixed`` timestamp semantics, and any other version is rejected by
    name. Unknown fields against the version's exact key set, invalid
    statuses, malformed timestamps/evidence, identity mismatches with the
    plan, and any step the plan does not name all fail closed. When
    ``plan_version`` is provided (the manifest version a reader already
    decoded), the step's own version must agree with it, so a mixed-version
    run family fails closed. Config, command, name, and
    output metadata come from the plan, never from the step document.
    """
    if not isinstance(document, Mapping):
        raise RuntimeError("step document must be a JSON object")
    # Reject unsupported versions by name before the per-version key-set gate
    # (same ordering as the manifest decoder).
    version = document.get("schema_version")
    if version not in _SUPPORTED_VERSIONS:
        raise RuntimeError(f"unsupported run-state schema version {version!r}")
    version = _require_field(document, "schema_version", int)
    if plan_version is not None and version != plan_version:
        raise RuntimeError(
            f"step document schema version {version} does not match the "
            f"plan's version {plan_version}"
        )
    if set(document) != _STEP_DOCUMENT_KEYS_BY_VERSION[version]:
        raise RuntimeError("step document has unknown or missing fields")
    if document["run_id"] != plan.run_id:
        raise RuntimeError("step document run_id does not match the plan")
    step_key = _required_str(document, "step_key")
    planned = next((step for step in plan.steps if step.step_key == step_key), None)
    if planned is None:
        raise RuntimeError(f"step document names an unplanned step {step_key!r}")

    status_value = document["status"]
    if not isinstance(status_value, str) or status_value not in _STATUS_BY_NAME:
        raise RuntimeError(f"unknown step status {status_value!r}")
    status = _STATUS_BY_NAME[status_value]

    snapshot_fields: dict[str, Any] = {}
    for field in _TIMESTAMP_FIELDS:
        snapshot_fields[field] = _parse_timestamp(document[field], field)
    if version == 3:
        # Backend timing: typed strictly (UTC-or-null) but never ordered against
        # the observation timeline.
        for field in _BACKEND_TIMING_FIELDS:
            snapshot_fields[field] = _parse_timestamp(document[field], field)
        snapshot_fields["timestamp_semantics"] = TIMESTAMP_SEMANTICS_OBSERVATION
    else:
        # v2 carried no backend evidence; its terminal timestamps may be backend
        # times (hence legacy_mixed).
        for field in _BACKEND_TIMING_FIELDS:
            snapshot_fields[field] = None
        snapshot_fields["timestamp_semantics"] = TIMESTAMP_SEMANTICS_LEGACY_MIXED

    _validate_snapshot_timeline(status, snapshot_fields)
    _progress_evidence(document, snapshot_fields)

    terminal_evidence = any(
        name in snapshot_fields and snapshot_fields[name] is not None
        for name in ("exit_code", "termination_signal", "duration_seconds", "error")
    )
    if status not in TERMINAL_INVOCATION_STATUSES and terminal_evidence:
        raise RuntimeError("non-terminal step document carries terminal evidence")
    _validate_status_evidence(
        status,
        exit_code=snapshot_fields.get("exit_code"),
        termination_signal=snapshot_fields.get("termination_signal"),
        error=snapshot_fields.get("error"),
        error_type=RuntimeError,
    )

    return StepSnapshot(
        run_id=plan.run_id,
        step_key=step_key,
        tool_name=plan.tool_name,
        status=status,
        tool_config=planned.tool_config,
        command=planned.command,
        output_path=plan.output_path,
        **snapshot_fields,
    )


#: The durable per-run cancellation-request control document. Adjacent
#: backend metadata rather than a run-state schema migration: ``cancel.json``
#: carries its own schema version, deliberately independent of the
#: versioned ``run.json``/step-document family, so adding control records
#: never forces a plan-schema bump or a reader change.
_CANCEL_REQUEST_FILE: Final[str] = "cancel.json"

_CANCEL_REQUEST_SCHEMA_VERSION: Final[int] = 1

_CANCEL_REQUEST_DOCUMENT_KEYS: frozenset[str] = frozenset(
    {"schema_version", "requested_at", "force"}
)


def encode_cancel_request_document(request: CancellationRequest) -> dict[str, Any]:
    """Version-1 control DTO for ``cancel.json``.

    The timestamp is encoded as timezone-aware UTC ISO 8601 so the
    original request instant round-trips exactly through backend
    reconstruction.
    """
    return {
        "schema_version": _CANCEL_REQUEST_SCHEMA_VERSION,
        "requested_at": request.requested_at.isoformat(),
        "force": request.force,
    }


def decode_cancel_request_document(document: Any) -> CancellationRequest:
    """Decode one ``cancel.json`` document into a frozen request.

    Fail-closed exactly like the run-state codecs: the key set, schema
    version, timestamp shape (timezone-aware UTC), and boolean force are
    each validated strictly, and no extra or missing field is tolerated.
    A corrupt control record surfaces as :class:`RuntimeError` so a
    coordinator can distinguish it from "no request recorded".
    """
    if not isinstance(document, Mapping):
        raise RuntimeError("cancel request document must be a JSON object")
    if set(document) != _CANCEL_REQUEST_DOCUMENT_KEYS:
        raise RuntimeError("cancel request document has unknown or missing fields")
    version = _require_field(document, "schema_version", int)
    if version != _CANCEL_REQUEST_SCHEMA_VERSION:
        raise RuntimeError(f"unsupported cancel request schema version {version!r}")
    requested_at = document["requested_at"]
    if not isinstance(requested_at, str):
        raise RuntimeError("field 'requested_at' must be an ISO 8601 string")
    force = _require_field(document, "force", bool)
    # The parser's null branch serves the nullable step-document
    # timestamps; the strict str gate above already rejected a JSON null,
    # so the result is always a parsed instant here.
    parsed_at = cast(datetime, _parse_timestamp(requested_at, "requested_at"))
    return CancellationRequest(
        requested_at=parsed_at,
        force=force,
    )


# Symlink containment: every state directory is opened without following a
# symlink and every document is read relative to its opened directory
# descriptor, so a symlinked document, a swapped steps directory, or an
# escaped location can never be read or written as state. Where the platform
# lacks O_NOFOLLOW/O_DIRECTORY the flags degrade to a plain open, but macOS
# and Linux (the supported hosts) provide both.
_O_NOFOLLOW: int = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY: int = getattr(os, "O_DIRECTORY", 0)
_O_CLOEXEC: int = getattr(os, "O_CLOEXEC", 0)


def _require_resolved_within(anchor: str, value: str) -> None:
    """Require ``value``, fully resolved, to stay inside resolved ``anchor``.

    ``realpath`` resolves any remaining symlink so an escaped location is
    detected before any descriptor-relative access, even when the swap uses
    a regular directory rendezvous rather than a symlink; the no-follow
    descriptor open rejects the symlink form itself.
    """
    resolved_anchor = os.path.realpath(anchor)
    resolved_value = os.path.realpath(value)
    try:
        contained = (
            os.path.commonpath([resolved_anchor, resolved_value]) == resolved_anchor
        )
    except ValueError:
        contained = False
    if not contained:
        raise RuntimeError(
            f"{value!r} resolves outside the state root {resolved_anchor!r}"
        )


def _open_state_directory_no_follow(path: str, what: str) -> int:
    """Open one state directory descriptor without following a symlink.

    Any failure — a symlinked or swapped component, a missing directory, or
    an unexpected file — fails closed as :class:`RuntimeError` rather than
    being quietly resolved elsewhere.
    """

    try:
        return os.open(path, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC)
    except OSError as exc:
        raise RuntimeError(
            f"{what} must be a real local directory, not a symlink or "
            f"missing path: {path!r}"
        ) from exc


def _parse_json_document(path: UPath, text: str) -> Any:
    """Parse one document body, wrapping malformed content as corrupt state.

    Non-standard JSON literals (``NaN``/``Infinity``) are rejected as
    corrupt rather than loaded as non-finite floats.
    """

    def reject_nonfinite(constant: str) -> None:
        raise RuntimeError(
            f"state document {path} contains the non-finite JSON literal {constant!r}"
        )

    try:
        return json.loads(text, parse_constant=reject_nonfinite)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"state document {path} is malformed JSON") from exc


def _read_document_no_follow(directory_fd: int, name: str, path: UPath) -> Any:
    """Read one document relative to a directory descriptor.

    The open is dir_fd-relative and no-follow on the final component, so a
    symlinked step document is rejected rather than read through, and the
    walk never leaves the opened directory (symlink or not).
    """
    try:
        descriptor = os.open(
            name, os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC, dir_fd=directory_fd
        )
    except OSError as exc:
        raise RuntimeError(f"unable to read state document {path}") from exc
    try:
        with os.fdopen(descriptor, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        raise RuntimeError(f"unable to read state document {path}") from exc
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"state document {path} is malformed JSON") from exc
    return _parse_json_document(path, text)


def _load_run_state(root_fd: int, root: UPath) -> RunSnapshot:
    """Load one complete, coherent snapshot from a JSON state root.

    A snapshot is swapped in only after the manifest and exactly its named
    step documents have all decoded; missing, extra, malformed, mismatched,
    or duplicate documents fail closed with :class:`RuntimeError`. Every
    directory is opened without following symlinks and every document is
    read relative to its opened directory descriptor.
    """
    root_path = _local_os_path(root)
    manifest_document = _read_document_no_follow(
        root_fd, "run.json", UPath(os.path.join(root_path, "run.json"))
    )
    plan = decode_plan_document(manifest_document)
    # Thread the manifest version down so every step document must agree
    # (mixed families fail closed).
    manifest_version = _require_field(manifest_document, "schema_version", int)
    expected = {step.step_key: step for step in plan.steps}
    snapshots: dict[str, StepSnapshot] = {}
    steps_path = os.path.join(root_path, "steps")
    steps_fd = _open_child_directory(root_fd, "steps", "steps directory")
    try:
        with os.scandir(steps_fd) as scanner:
            entries = sorted(scanner, key=lambda entry: entry.name)
            for entry in entries:
                if entry.is_symlink():
                    raise RuntimeError(
                        f"symlinked entry rejected in the steps directory: "
                        f"{entry.name!r}"
                    )
                if not entry.name.endswith(".json") or not entry.is_file(
                    follow_symlinks=False
                ):
                    raise RuntimeError(
                        f"unexpected entry in the steps directory: {entry.name!r}"
                    )
                stem = entry.name[: -len(".json")]
                try:
                    key = decode_step_key(stem)
                except ValueError as exc:
                    raise RuntimeError(
                        f"invalid step document name {entry.name!r}"
                    ) from exc
                if key not in expected:
                    raise RuntimeError(f"unexpected step document {entry.name!r}")
                snapshot = decode_step_snapshot(
                    _read_document_no_follow(
                        steps_fd,
                        entry.name,
                        UPath(os.path.join(steps_path, entry.name)),
                    ),
                    plan,
                    plan_version=manifest_version,
                )
                if snapshot.step_key != key:
                    raise RuntimeError(
                        f"step document {entry.name!r} mismatches its file identity"
                    )
                snapshots[key] = snapshot
    finally:
        os.close(steps_fd)
    ordered: list[StepSnapshot] = []
    for planned in plan.steps:
        if planned.step_key not in snapshots:
            raise RuntimeError(
                f"missing step document for planned step {planned.step_key!r}"
            )
        ordered.append(snapshots[planned.step_key])
    return RunSnapshot(
        plan=plan,
        status=derive_run_status(ordered),
        steps=tuple(ordered),
    )


def _validate_refresh_identity(previous: RunSnapshot, refreshed: RunSnapshot) -> None:
    """Reject a refresh that changes invocation identity already observed."""
    refreshed_by_key = {step.step_key: step for step in refreshed.steps}
    for old_step in previous.steps:
        new_step = refreshed_by_key[old_step.step_key]
        for field in ("backend_id", "process_id"):
            recorded = getattr(old_step, field)
            if recorded is not None and getattr(new_step, field) != recorded:
                raise RuntimeError(
                    f"refreshed step {old_step.step_key!r} {field} conflicts with "
                    f"the previously recorded identity"
                )


# Directory-descriptor open/fsync errors that mean "directories cannot be
# synchronized here at all" rather than an operational failure: platforms and
# filesystems without directory synchronization, plus the documented EINVAL
# from fsync on a directory fd that does not support it. Only these are
# suppressed; any other open or fsync error is operational and propagates.
_FSYNC_UNSUPPORTED_ERRNOS: frozenset[int] = frozenset(
    {
        errno.EINVAL,
        getattr(errno, "ENOSYS", 0),
        getattr(errno, "ENOTSUP", 0),
        getattr(errno, "EOPNOTSUPP", 0),
    }
    - {0}
)


def _create_directory_chain(path: str) -> list[str]:
    """Create one absent directory (and any absent ancestors) top-down.

    Returns the directories actually created, outermost first, so the caller
    can durably publish each new entry by syncing its parent. A symlink
    encountered as a not-yet-existing component is refused rather than
    followed: the resolved root's remaining components must be real.
    """
    missing: list[str] = []
    probe = path
    while True:
        if os.path.isdir(probe):
            break
        if os.path.islink(probe):
            raise OSError(
                errno.ELOOP,
                f"refusing to create the state directory through symlink {probe!r}",
            )
        missing.append(probe)
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    created: list[str] = []
    for directory in reversed(missing):
        os.mkdir(directory)
        created.append(directory)
    return created


def _open_directory_chain(path: str, *, create: bool) -> tuple[int, list[str]]:
    """Walk an absolute directory path descriptor-relative without symlinks."""
    absolute = os.path.abspath(path)
    components = [component for component in absolute.split(os.sep) if component]
    descriptor = _open_state_directory_no_follow(os.sep, "filesystem root")
    current = os.sep
    created: list[str] = []
    try:
        for component in components:
            next_path = os.path.join(current, component)
            try:
                next_descriptor = os.open(
                    component,
                    os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                    dir_fd=descriptor,
                )
            except FileNotFoundError:
                if not create:
                    raise RuntimeError(
                        f"state directory component is missing: {next_path!r}"
                    ) from None
                try:
                    os.mkdir(component, dir_fd=descriptor)
                except FileExistsError:
                    # Lost the mkdir race to a concurrent creator of the same
                    # component (a sibling state root sharing this parent).
                    # Fall through to the no-follow reopen below, which
                    # validates the component as a real, non-symlink
                    # directory, without claiming creation ownership.
                    pass
                except OSError as exc:
                    raise RuntimeError(
                        f"unable to create state directory component {next_path!r}"
                    ) from exc
                else:
                    _fsync_descriptor(descriptor)
                    created.append(next_path)
                try:
                    next_descriptor = os.open(
                        component,
                        os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                        dir_fd=descriptor,
                    )
                except OSError as exc:
                    raise RuntimeError(
                        f"new state directory component is unsafe: {next_path!r}"
                    ) from exc
            except OSError as exc:
                raise RuntimeError(
                    f"state directory component must be a real directory, not a "
                    f"symlink: {next_path!r}"
                ) from exc
            os.close(descriptor)
            descriptor = next_descriptor
            current = next_path
        return descriptor, created
    except BaseException:
        os.close(descriptor)
        raise


def _open_child_directory(parent_fd: int, name: str, what: str) -> int:
    """Open a named child directory relative to one verified parent."""
    try:
        return os.open(
            name,
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_fd,
        )
    except OSError as exc:
        raise RuntimeError(f"{what} must be a real directory, not a symlink") from exc


def _create_child_directory(parent_fd: int, name: str, what: str) -> int:
    """Create and open one child relative to a verified parent descriptor."""
    try:
        os.mkdir(name, dir_fd=parent_fd)
    except OSError as exc:
        raise RuntimeError(f"unable to create {what}") from exc
    return _open_child_directory(parent_fd, name, what)


def _open_or_create_child_directory(parent_fd: int, name: str, what: str) -> int:
    """Open one child directory, creating it first only when absent.

    The backend-level cancel writer needs the run directory's reserved
    ``.tmp`` sibling: every published run already owns it (the repository
    creates it before publishing ``run.json``), but a reservation whose
    initializer crashed earlier can legitimately lack one. Creation is
    idempotent across concurrent writers — the mkdir race loser reopens
    and revalidates the winner's directory — and a symlinked child is
    refused on every path exactly like every other state directory.
    """
    try:
        return _open_child_directory(parent_fd, name, what)
    except RuntimeError:
        pass
    try:
        os.mkdir(name, dir_fd=parent_fd)
    except FileExistsError:
        # Lost the create race to a concurrent writer of the same child;
        # reopen so the winner's real, non-symlink directory is used.
        return _open_child_directory(parent_fd, name, what)
    except OSError as exc:
        raise RuntimeError(f"unable to create {what}") from exc
    return _open_child_directory(parent_fd, name, what)


def _fsync_descriptor(descriptor: int) -> None:
    """Sync one open directory descriptor where the platform supports it.

    The only failures treated as "not supported" are the recognized cases in
    ``_FSYNC_UNSUPPORTED_ERRNOS``; every other fsync error is an operational
    failure after a replacement may already be visible, so it propagates.
    """
    try:
        os.fsync(descriptor)
    except OSError as exc:
        if exc.errno is None or exc.errno not in _FSYNC_UNSUPPORTED_ERRNOS:
            raise


def _fsync_directory(directory: UPath) -> None:
    """Sync one local directory descriptor where the platform supports it.

    Synchronizing the destination directory makes a preceding atomic
    ``os.replace`` crash-durable on macOS/Linux filesystems. The only
    failures treated as "not supported" are the recognized cases in
    ``_FSYNC_UNSUPPORTED_ERRNOS`` (and Windows' EACCES on directory open,
    where opening directories as descriptors is unsupported); every other
    open or fsync error is an operational failure after a replacement may
    already be visible, so it propagates to be surfaced as potentially
    committed.
    """
    path = _local_os_path(directory)
    flags = os.O_RDONLY | _O_CLOEXEC
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        if exc.errno is None or exc.errno not in _FSYNC_UNSUPPORTED_ERRNOS:
            if not (os.name == "nt" and exc.errno == errno.EACCES):
                raise
        return
    try:
        _fsync_descriptor(descriptor)
    finally:
        os.close(descriptor)


class _PotentiallyCommittedError(OSError):
    """A replacement landed but its durability sync failed.

    The update may or may not be durable after a crash; callers must treat it
    as committed enough to stop issuing new work, never silently retry with
    changed evidence.
    """

    def __init__(self, destination: UPath) -> None:
        super().__init__(
            errno.EIO,
            f"durability sync failed for {destination.name!r}; "
            "the update is treated as potentially committed",
        )


def _best_effort_unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _atomic_write_json(
    destination: UPath,
    document: Mapping[str, Any],
    tmp_dir: UPath,
    *,
    sync_directory: bool = True,
    destination_dir_fd: int | None = None,
    tmp_dir_fd: int | None = None,
) -> None:
    """Write one document through the reserved temp directory and replace.

    The temporary file is flushed and fsynced, atomically renamed over the
    destination, and the destination directory is then synced where
    supported (unless ``sync_directory`` asks the caller to collect several
    replacements under one directory sync). When ``destination_dir_fd`` is
    provided the rename is anchored to that already-opened, verified
    directory descriptor, so the destination's parent directory cannot be
    swapped for a symlink between verification and replacement; in that mode
    the same descriptor is what gets synced. Pre-replace failures propagate
    as ordinary :class:`OSError`; a post-replace sync failure is surfaced as
    :class:`_PotentiallyCommittedError`.
    """
    if tmp_dir_fd is None:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        descriptor, tmp_name = tempfile.mkstemp(
            prefix=f"{destination.name}-",
            suffix=".json",
            dir=_local_os_path(tmp_dir),
        )
        tmp_basename = os.path.basename(tmp_name)
    else:
        tmp_basename = f"{destination.name}-{secrets.token_hex(16)}.json"
        descriptor = os.open(
            tmp_basename,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC,
            0o600,
            dir_fd=tmp_dir_fd,
        )
        tmp_name = tmp_basename
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(_json_text(document))
            handle.flush()
            os.fsync(handle.fileno())
        if destination_dir_fd is not None and tmp_dir_fd is not None:
            os.replace(
                tmp_basename,
                destination.name,
                src_dir_fd=tmp_dir_fd,
                dst_dir_fd=destination_dir_fd,
            )
        elif destination_dir_fd is not None:
            os.replace(tmp_name, destination.name, dst_dir_fd=destination_dir_fd)
        else:
            os.replace(tmp_name, _local_os_path(destination))
    except BaseException:
        if tmp_dir_fd is not None:
            try:
                os.unlink(tmp_basename, dir_fd=tmp_dir_fd)
            except OSError:
                pass
        else:
            _best_effort_unlink(tmp_name)
        raise
    if sync_directory:
        try:
            if destination_dir_fd is not None:
                _fsync_descriptor(destination_dir_fd)
            else:
                _fsync_directory(destination.parent)
        except OSError as exc:
            raise _PotentiallyCommittedError(destination) from exc


class JsonRunStateReader:
    """Reopenable, read-only view of one JSON run-state root.

    Construction validates the published ``run.json`` and loads one coherent
    snapshot; ``refresh()`` re-reads every document and swaps in a new
    snapshot only after all of them decode. No mutation surface exists.
    """

    def __init__(self, state_dir: str, *, _root_fd: int | None = None) -> None:
        self.state_dir = normalize_state_dir(state_dir)
        self._lock = threading.RLock()
        self._root = UPath(self.state_dir)
        if _root_fd is None:
            self._root_fd, _ = _open_directory_chain(self.state_dir, create=False)
        else:
            self._root_fd = _root_fd
        self._plan: ToolExecutionPlan | None = None
        self._snapshot: RunSnapshot | None = None
        try:
            self.refresh()
        except BaseException:
            os.close(self._root_fd)
            self._root_fd = -1
            raise

    def __del__(self) -> None:
        descriptor = getattr(self, "_root_fd", -1)
        if descriptor >= 0:
            try:
                os.close(descriptor)
            except OSError:
                pass
            self._root_fd = -1

    def refresh(self) -> None:
        with self._lock:
            snapshot = _load_run_state(self._root_fd, self._root)
            if self._plan is not None and snapshot.plan != self._plan:
                raise RuntimeError(
                    "refreshed run plan differs from the reader's initially owned plan"
                )
            if self._snapshot is not None:
                _validate_refresh_identity(self._snapshot, snapshot)
            if self._plan is None:
                self._plan = snapshot.plan
            self._snapshot = snapshot

    def snapshot(self) -> RunSnapshot:
        with self._lock:
            if self._snapshot is None:
                raise RuntimeError("reader has not loaded any run state")
            return self._snapshot

    def get_step(self, step_key: str) -> StepSnapshot:
        with self._lock:
            if self._snapshot is None:
                raise RuntimeError("reader has not loaded any run state")
            for step in self._snapshot.steps:
                if step.step_key == step_key:
                    return step
            raise KeyError(f"unknown step key {step_key!r}")


class JsonRunStateRepository:
    """Durable, atomic, deterministic JSON run-state repository.

    ``state_dir`` is local-only and represents exactly one run. Initialization
    writes every queued step document first and publishes ``run.json`` last
    (its presence is the initialization marker); transitions atomically
    replace one step document and sync the destination directory. A
    post-replace sync failure is surfaced as potentially committed and every
    later write is refused. The repository owns only ``run.json`` plus the
    reserved ``steps`` and ``.tmp`` children; the root-relative run layout is
    the :class:`JsonRunStateBackend`'s responsibility.
    """

    def __init__(self, state_dir: str = DEFAULT_STATE_DIR) -> None:
        self.state_dir = normalize_state_dir(state_dir)
        self._lock = threading.RLock()
        self._root = UPath(self.state_dir)
        self._root_fd: int | None = None
        self._steps_fd: int | None = None
        self._tmp_fd: int | None = None
        self._initialized = False
        self._commit_uncertain = False
        self._plan: ToolExecutionPlan | None = None
        self._steps: dict[str, StepSnapshot] = {}
        self._applied: dict[str, StepTransition] = {}
        self._reader_facade: JsonRunStateReader | None = None

    def __del__(self) -> None:
        for name in ("_tmp_fd", "_steps_fd", "_root_fd"):
            descriptor = getattr(self, name, None)
            if descriptor is not None:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
                setattr(self, name, None)

    @property
    def _steps_dir(self) -> UPath:
        return self._root / "steps"

    @property
    def _tmp_dir(self) -> UPath:
        return self._root / ".tmp"

    def _require_initialized(self) -> None:
        if (
            not self._initialized
            or self._plan is None
            or self._root_fd is None
            or self._steps_fd is None
            or self._tmp_fd is None
        ):
            raise RuntimeError("repository has not been initialized")

    def _verify_bound_directories(self) -> None:
        """Reject replacement or symlinking of any retained repository directory."""
        self._require_initialized()
        root_fd = cast(int, self._root_fd)
        steps_fd = cast(int, self._steps_fd)
        tmp_fd = cast(int, self._tmp_fd)
        probe_root, _ = _open_directory_chain(self.state_dir, create=False)
        try:
            if os.fstat(probe_root) != os.fstat(root_fd):
                raise RuntimeError("state directory was replaced after initialization")
            probe_steps = _open_child_directory(probe_root, "steps", "steps directory")
            try:
                if os.fstat(probe_steps) != os.fstat(steps_fd):
                    raise RuntimeError(
                        "steps directory was replaced after initialization"
                    )
            finally:
                os.close(probe_steps)
            probe_tmp = _open_child_directory(probe_root, ".tmp", "temp directory")
            try:
                if os.fstat(probe_tmp) != os.fstat(tmp_fd):
                    raise RuntimeError(
                        "temp directory was replaced after initialization"
                    )
            finally:
                os.close(probe_tmp)
        finally:
            os.close(probe_root)

    def initialize(self, plan: ToolExecutionPlan) -> None:
        with self._lock:
            if self._initialized:
                raise RuntimeError(
                    "repository is already initialized; one run per repository"
                )
            if self._commit_uncertain:
                raise RuntimeError(
                    "repository's commit state is uncertain; refusing further writes"
                )
            validate_plan(plan)
            root = self._root
            steps_dir = self._steps_dir
            owned = _owned_plan(plan)
            queued_at = _utc_now()
            snapshots: dict[str, StepSnapshot] = {}
            root_fd: int | None = None
            steps_fd: int | None = None
            tmp_fd: int | None = None
            try:
                try:
                    root_fd, _ = _open_directory_chain(self.state_dir, create=True)
                except OSError as exc:
                    raise _PotentiallyCommittedError(root) from exc
                with os.scandir(root_fd) as scanner:
                    if next(scanner, None) is not None:
                        raise ValueError(
                            "state_dir is not empty; refusing to resume or overwrite: "
                            f"{self.state_dir}"
                        )
                steps_fd = _create_child_directory(root_fd, "steps", "steps directory")
                tmp_fd = _create_child_directory(root_fd, ".tmp", "temp directory")
                _fsync_descriptor(root_fd)

                for step in owned.steps:
                    snapshot = StepSnapshot(
                        run_id=owned.run_id,
                        step_key=step.step_key,
                        tool_name=owned.tool_name,
                        status=InvocationStatus.QUEUED,
                        tool_config=step.tool_config,
                        command=step.command,
                        output_path=owned.output_path,
                        queued_at=queued_at,
                    )
                    snapshots[step.step_key] = snapshot
                    _atomic_write_json(
                        steps_dir / f"{encode_step_key(step.step_key)}.json",
                        encode_step_document(snapshot),
                        self._tmp_dir,
                        sync_directory=False,
                        destination_dir_fd=steps_fd,
                        tmp_dir_fd=tmp_fd,
                    )
                # One directory sync makes every step replacement durable
                # before the initialization marker is published.
                try:
                    _fsync_descriptor(steps_fd)
                except OSError as exc:
                    raise _PotentiallyCommittedError(steps_dir) from exc
                _atomic_write_json(
                    root / "run.json",
                    encode_plan_document(owned),
                    self._tmp_dir,
                    sync_directory=False,
                    destination_dir_fd=root_fd,
                    tmp_dir_fd=tmp_fd,
                )
                try:
                    _fsync_descriptor(root_fd)
                except OSError as exc:
                    raise _PotentiallyCommittedError(root) from exc
            except _PotentiallyCommittedError:
                self._commit_uncertain = True
                for descriptor in (tmp_fd, steps_fd, root_fd):
                    if descriptor is not None:
                        os.close(descriptor)
                raise
            except BaseException:
                for descriptor in (tmp_fd, steps_fd, root_fd):
                    if descriptor is not None:
                        os.close(descriptor)
                raise
            self._root_fd = root_fd
            self._steps_fd = steps_fd
            self._tmp_fd = tmp_fd
            self._plan = owned
            self._steps = snapshots
            self._applied = {}
            self._initialized = True

    def transition(
        self, step_key: str, transition: StepTransition
    ) -> TransitionNormalization | None:
        with self._lock:
            self._require_initialized()
            if self._commit_uncertain:
                raise RuntimeError(
                    "repository's commit state is uncertain; refusing further writes"
                )
            self._verify_bound_directories()
            current = self._steps.get(step_key)
            if current is None:
                raise ValueError(f"unknown step key {step_key!r}")
            outcome = prepare_transition(
                current, transition, self._applied.get(step_key)
            )
            if outcome.replayed:
                # Exact replay: no write, no history advance.
                return None
            updated = apply_transition(current, outcome.effective)
            destination = self._steps_dir / f"{encode_step_key(step_key)}.json"
            try:
                _atomic_write_json(
                    destination,
                    encode_step_document(updated),
                    self._tmp_dir,
                    destination_dir_fd=cast(int, self._steps_fd),
                    tmp_dir_fd=cast(int, self._tmp_fd),
                )
            except _PotentiallyCommittedError:
                self._commit_uncertain = True
                raise
            self._steps[step_key] = updated
            # Failed writes never advance replay history: the applied mirror
            # records the raw caller transition only after a durable replace.
            self._applied[step_key] = transition
            return outcome.normalization

    # -- reads --------------------------------------------------------------

    def refresh(self) -> None:
        with self._lock:
            self._require_initialized()
            snapshot = _load_run_state(cast(int, self._root_fd), self._root)
            if snapshot.plan != self._plan:
                raise RuntimeError(
                    "refreshed run plan differs from the repository's initially owned plan"
                )
            current = self.snapshot()
            _validate_refresh_identity(current, snapshot)
            self._steps = {step.step_key: step for step in snapshot.steps}

    def snapshot(self) -> RunSnapshot:
        with self._lock:
            self._require_initialized()
            plan = cast(ToolExecutionPlan, self._plan)
            steps = tuple(self._steps[step.step_key] for step in plan.steps)
            return RunSnapshot(plan=plan, status=derive_run_status(steps), steps=steps)

    def get_step(self, step_key: str) -> StepSnapshot:
        with self._lock:
            self._require_initialized()
            if step_key not in self._steps:
                raise KeyError(f"unknown step key {step_key!r}")
            return self._steps[step_key]

    def reader(self) -> RunStateReader:
        with self._lock:
            self._require_initialized()
            if self._reader_facade is None:
                self._reader_facade = JsonRunStateReader(
                    self.state_dir, _root_fd=os.dup(cast(int, self._root_fd))
                )
            return self._reader_facade


def _is_published_run_directory(root_fd: int, name: str) -> bool:
    """Whether one state-root entry is a real, fully published run directory.

    This is the JSON backend's discovery predicate. A candidate is a run
    only when its name is a valid executor run ID, the entry opens as a
    real directory relative to the scanned root (never through a symlink
    or a stray file), and it carries a real regular ``run.json``
    publication marker. Empty and partial reservations — the deliberate
    residue of failed or crashed initializations, which are never deleted —
    are silently omitted, as are unreadable or swapped entries. The
    marker's content is never decoded here, so corrupt published state
    stays discoverable and remains distinguishable from absence through
    ``get_reader``'s fail-closed errors.

    Args:
        root_fd: Descriptor of the verified state root being scanned.
        name: The candidate entry name relative to that root.

    Returns:
        Whether the entry is a published run directory.
    """
    try:
        validate_run_id(name)
    except InvalidConfigurationError:
        return False
    try:
        entry_fd = os.open(
            name, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC, dir_fd=root_fd
        )
    except OSError:
        # Not a real directory (a stray file or symlink), or unreadable
        # after the scan began: an unsafe entry is skipped, never traversed.
        return False
    try:
        try:
            marker = os.stat("run.json", dir_fd=entry_fd, follow_symlinks=False)
        except OSError:
            # No publication marker yet: an empty or partially initialized
            # reservation is not a published run.
            return False
    finally:
        os.close(entry_fd)
    return stat.S_ISREG(marker.st_mode)


@dataclass(frozen=True, slots=True)
class JsonRunStateBackend:
    """Durable JSON run-state backend over one normalized local root.

    The backend is reusable: ``state_dir`` is the shared root under which
    every run owns exactly ``<state_dir>/<run_id>``. ``initialize`` validates
    the executor-shape run ID, prepares the root, and atomically reserves the
    run directory with ``os.mkdir``; that atomic creation is the reservation
    point, so concurrent initializers of one run ID agree about the winner
    even across processes sharing the root. After reservation the backend
    constructs a fresh :class:`JsonRunStateRepository` bound to that exact
    directory, which enforces the existing emptiness, publication-order, and
    durability rules. A reservation is never deleted: a failed initialization
    leaves the reserved directory behind (empty or partial, and therefore
    poison for later initialization), because cleanup could destroy evidence
    whose commit status is uncertain.

    ``get_reader`` derives the same contained path and constructs one
    :class:`JsonRunStateReader`. A fresh backend over the same root reopens
    published runs because the filesystem, not an in-process registry, is
    authoritative. The root is normalized exactly once, at construction (the
    backend is frozen), and the validated run ID is the only caller-derived
    path component, so lookup and reservation can never escape the root.

    The cancellation controls store each run's request as a strict
    versioned ``cancel.json`` inside the run directory, written through
    the same descriptor-anchored atomic replacement the repositories
    use. The record is adjacent control metadata: it never alters
    ``run.json``, the step documents, or the run-state schema family, and
    a fresh backend over the same root reobserves it — the property a
    coordinator in another process depends on.

    Usage::

        backend = JsonRunStateBackend("/data/empiroar/state")
        repository = backend.initialize(plan)          # reserve + publish
        reader = backend.get_reader(plan.run_id)       # read-only reopen
        run_ids = backend.list_run_ids()               # published runs only
        request = backend.request_cancel(plan.run_id)  # durable control record
    """

    state_dir: str = DEFAULT_STATE_DIR

    def __post_init__(self) -> None:
        # Frozen and slotted: normalization can only run once and can only
        # write through the parent-class setattr escape hatch.
        object.__setattr__(self, "state_dir", normalize_state_dir(self.state_dir))

    def initialize(self, plan: ToolExecutionPlan) -> JsonRunStateRepository:
        """Reserve ``plan.run_id`` under the root and initialize one repository.

        Args:
            plan: The execution plan to own. Its ``run_id`` must match the
                shared executor identity rule (32 lowercase hex characters);
                a malformed ID raises :class:`InvalidConfigurationError`
                before any filesystem effect.

        Returns:
            One fresh repository bound to the reserved ``<root>/<run_id>``
            directory and initialized through the existing publication order.

        Raises:
            InvalidConfigurationError: If ``plan.run_id`` is not a valid
                executor run ID.
            FileExistsError: If the run directory already exists — empty,
                partial, published, or occupied by a non-directory — because
                existing state is never deleted or reused.
        """
        run_id = validate_run_id(plan.run_id)
        state_root = self.state_dir
        root_fd, _ = _open_directory_chain(state_root, create=True)
        try:
            try:
                os.mkdir(run_id, dir_fd=root_fd)
            except FileExistsError as exc:
                raise FileExistsError(
                    errno.EEXIST,
                    f"run {run_id!r} is already reserved under "
                    f"{state_root!r}; refusing to resume or overwrite",
                    os.path.join(state_root, run_id),
                ) from exc
            except OSError as exc:
                raise RuntimeError(
                    f"unable to reserve the run directory for {run_id!r} "
                    f"under {state_root!r}"
                ) from exc
            # Publish the reservation before any document can land inside it:
            # a crash can then only leave an empty, durably visible directory.
            _fsync_descriptor(root_fd)
        finally:
            os.close(root_fd)
        repository = JsonRunStateRepository(os.path.join(state_root, run_id))
        repository.initialize(plan)
        return repository

    def get_reader(self, run_id: str) -> RunStateReader:
        """Return a read-only reader for one previously published run.

        Args:
            run_id: The executor-shape run identity to look up.

        Returns:
            A :class:`JsonRunStateReader` over ``<root>/<run_id>`` whose
            loaded plan identity matches the requested ID; never a writable
            repository.

        Raises:
            InvalidConfigurationError: If ``run_id`` is not exactly 32
                lowercase hexadecimal characters.
            FileNotFoundError: If no entry of any kind exists at the run path
                -- the reserved signal for a truly absent run, kept distinct
                from corrupt state.
            RuntimeError: If an existing entry at the run path is not a
                directory (regular file, dangling symlink, or a symlink to a
                non-directory), or if the published state is corrupt or
                partial, or if the loaded plan's ``run_id`` does not match the
                requested ID.
        """
        run_id = validate_run_id(run_id)
        run_state_dir = os.path.join(self.state_dir, run_id)
        # Classification (absent versus occupied-but-invalid) is shared
        # with the cancellation controls through _require_run_directory;
        # the comment there documents the fail-closed rules.
        self._require_run_directory(run_id, run_state_dir)
        reader = JsonRunStateReader(run_state_dir)
        snapshot = reader.snapshot()
        if snapshot.plan.run_id != run_id:
            raise RuntimeError(
                f"run state at {run_state_dir!r} records run_id "
                f"{snapshot.plan.run_id!r}, which does not match the "
                f"requested {run_id!r}"
            )
        return reader

    def _require_run_directory(self, run_id: str, run_state_dir: str) -> None:
        """Classify the run path exactly as ``get_reader`` does.

        Classification is no-follow and descriptor-based rather than
        ``os.path.isdir``: an occupied but invalid entry (existing regular
        file, dangling symlink, or non-directory symlink) must fail closed
        as unsafe state, and only a missing entry may raise
        :class:`FileNotFoundError`, which the backend contract reserves for
        a truly absent run.
        """
        try:
            entry_mode = os.lstat(run_state_dir).st_mode
        except FileNotFoundError:
            raise FileNotFoundError(
                errno.ENOENT,
                f"no run state recorded for {run_id!r} under {self.state_dir!r}",
                run_state_dir,
            ) from None
        if not stat.S_ISDIR(entry_mode):
            raise RuntimeError(
                f"run state path {run_state_dir!r} for {run_id!r} exists but "
                "is not a directory; refusing to open unsafe state"
            )

    def _read_cancel_request(
        self, run_fd: int, run_state_dir: str
    ) -> CancellationRequest | None:
        """Read the run's ``cancel.json``, or ``None`` when none is recorded.

        The read is no-follow and relative to the verified run-directory
        descriptor, so a swapped or symlinked control record is rejected
        rather than read through. A present but non-regular record fails
        closed, as does a present but corrupt document: corrupt control
        state must stay distinguishable from "no request recorded" for the
        coordinator's poll.
        """
        path = os.path.join(run_state_dir, _CANCEL_REQUEST_FILE)
        try:
            marker = os.stat(_CANCEL_REQUEST_FILE, dir_fd=run_fd, follow_symlinks=False)
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(marker.st_mode):
            raise RuntimeError(f"cancel request record {path!r} is not a regular file")
        return decode_cancel_request_document(
            _read_document_no_follow(run_fd, _CANCEL_REQUEST_FILE, UPath(path))
        )

    def _write_cancel_request(
        self, run_fd: int, run_state_dir: str, request: CancellationRequest
    ) -> None:
        """Atomically replace the run's ``cancel.json`` control record.

        The temporary document is created exclusively inside the run
        directory's reserved ``.tmp`` sibling and renamed over the
        destination anchored to the verified run-directory descriptor —
        the same atomic writer infrastructure the repositories use — so
        a crash can only leave the previous complete record or the new
        one, never a partial document, and a swapped or symlinked run
        directory cannot be written through. ``.tmp`` is created when a
        crashed reservation never got one; the writer's post-replace
        directory sync also durably publishes that creation.
        """
        tmp_fd = _open_or_create_child_directory(run_fd, ".tmp", "temp directory")
        try:
            _atomic_write_json(
                UPath(os.path.join(run_state_dir, _CANCEL_REQUEST_FILE)),
                encode_cancel_request_document(request),
                UPath(os.path.join(run_state_dir, ".tmp")),
                destination_dir_fd=run_fd,
                tmp_dir_fd=tmp_fd,
            )
        finally:
            os.close(tmp_fd)

    def request_cancel(
        self, run_id: str, *, force: bool = False
    ) -> CancellationRequest:
        """Durably record one cancellation request in ``cancel.json``.

        The request merges with any record already on disk: the first
        request stamps the UTC clock, a ``force=True`` repeat escalates
        the record while preserving its original ``requested_at``, and a
        later ``force=False`` never weakens an escalation. A repeat that
        changes nothing rewrites nothing. Concurrent writers race only
        on that merge, and the worst outcome is a lost force upgrade the
        next ``request_cancel(force=True)`` corrects.

        Args:
            run_id: The executor-shape run identity to request
                cancellation for.
            force: Whether the requester asks for forced cancellation;
                must be an exact boolean.

        Returns:
            The durable request now in effect for the run: the first
            request, an escalated merge, or the unchanged existing one.

        Raises:
            InvalidConfigurationError: If ``run_id`` is not exactly 32
                lowercase hexadecimal characters, or ``force`` is not a
                boolean.
            FileNotFoundError: If no entry of any kind exists at the run
                path under the root.
            RuntimeError: If the run path exists but is not a real
                directory, if the run directory cannot be opened safely,
                or if an existing control record is corrupt. A durability
                sync failure after the replacement landed surfaces as
                :class:`OSError` instead.
        """
        run_id = validate_run_id(run_id)
        force = _validate_force(force)
        run_state_dir = os.path.join(self.state_dir, run_id)
        self._require_run_directory(run_id, run_state_dir)
        run_fd, _ = _open_directory_chain(run_state_dir, create=False)
        try:
            existing = self._read_cancel_request(run_fd, run_state_dir)
            recorded = _merge_cancel_request(existing, force)
            if recorded is not existing:
                self._write_cancel_request(run_fd, run_state_dir, recorded)
            return recorded
        finally:
            os.close(run_fd)

    def get_cancel_request(self, run_id: str) -> CancellationRequest | None:
        """Return the cancellation request recorded in ``cancel.json``.

        The control read observes the durable record without loading or
        validating the run's full published state, so a coordinator can
        poll it cheaply every pass; ``None`` means no request has been
        recorded yet.

        Args:
            run_id: The executor-shape run identity to read the recorded
                cancellation request for.

        Returns:
            The durable request in effect for the run, or ``None`` when
            no request has been recorded.

        Raises:
            InvalidConfigurationError: If ``run_id`` is not exactly 32
                lowercase hexadecimal characters.
            FileNotFoundError: If no entry of any kind exists at the run
                path under the root.
            RuntimeError: If the run path exists but is not a real
                directory, if the run directory cannot be opened safely,
                or if a present control record is corrupt.
        """
        run_id = validate_run_id(run_id)
        run_state_dir = os.path.join(self.state_dir, run_id)
        self._require_run_directory(run_id, run_state_dir)
        run_fd, _ = _open_directory_chain(run_state_dir, create=False)
        try:
            return self._read_cancel_request(run_fd, run_state_dir)
        finally:
            os.close(run_fd)

    def list_run_ids(self) -> tuple[str, ...]:
        """Return the run IDs published under the root, in scan order.

        Discovery scans only the immediate children of the normalized root
        and reports exactly the published runs: directories whose name is
        a valid executor run ID and that carry a real regular ``run.json``
        publication marker. Empty and partial reservations, stray files,
        malformed names, and symlinks are silently omitted;
        published-but-corrupt state is listed and stays distinguishable
        through :meth:`get_reader`'s fail-closed errors.

        A root that does not yet exist lists nothing and is never created:
        discovery is read-only and leaves an unused state location
        untouched. Order is the filesystem's native iteration order,
        deliberately not sorted and unspecified for callers.

        Returns:
            The published run IDs under ``state_dir``.

        Raises:
            RuntimeError: If the state root exists but is not a real,
                non-symlink directory (the same fail-closed rule every
                other root access applies).
        """
        state_root = self.state_dir
        try:
            os.lstat(state_root)
        except FileNotFoundError:
            # An absent root holds no runs and must not be created by a
            # read-only discovery scan.
            return ()
        root_fd, _ = _open_directory_chain(state_root, create=False)
        try:
            with os.scandir(root_fd) as scanner:
                # Filesystem iteration order is preserved on purpose: the
                # caller-facing contract deliberately promises no ordering.
                return tuple(
                    entry.name
                    for entry in scanner
                    if _is_published_run_directory(root_fd, entry.name)
                )
        finally:
            os.close(root_fd)
