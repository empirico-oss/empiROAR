"""Peer read and write capabilities for one tool execution.

The split of read / write capabilities separates executor-only run-state
mutation from the user-facing, read-only execution context.
:class:`ToolExecutionStateRecorder` owns one privately retained
initialized :class:`RunStateRepository` and expresses the domain
transitions through it. It does not expose the writable repository.
:class:`ToolRunContext` is the peer read capability handed to scheduling
surfaces: it derives the owned immutable plan and its cached metadata from
one :class:`RunStateReader` -- the context's single authoritative source of
plan data -- and adds snapshot/step reads over that reader. It stores only a
:class:`RunStateReader`, exposes no transition methods, no state path, and
no creation path, and cannot reach the writable repository through its
object graph.
:func:`create_tool_execution_state` owns and normalizes one plan, asks the
configured :class:`RunStateBackend` to reserve the run and initialize one
fresh repository, and assembles both capabilities without making either own
the other. :func:`load_tool_execution_context` reopens one published run
read-only through the same abstraction: it assembles only a reader-backed
context and never initializes a repository, reserves a run ID, creates a
recorder, submits work, or attaches an in-process completion observer. This
module imports neither batching nor subprocess implementation details.

Observability: the recorder emits one ``logging`` INFO record per successful
transition through its module logger (``empiroar.workflows.context``). The
record carries ``event="step_transition"`` plus ``run_id``, ``step_key``, the
destination ``status``, and the transition's non-null evidence fields; it is
emitted only after the repository call returns, so a rejected or failed
transition is never logged as a success, and no repository read is performed
merely to learn the source state. An exact repeat of a transition the
recorder already applied is the repository's idempotent no-op and emits no
second event, reads the clock not at all, and writes nothing. After a
successful apply, two further structured WARNING events may follow -- both
best-effort, bounded, and never carrying command, configuration, or error
text:

- ``observation_timestamp_normalized``: backward clock read, with
  ``proposed``/``effective`` ISO times and discrepancy seconds.
- ``backend_timing_invalid``: unusable backend timing, with field, reason,
  and bounded offending values.

Emission of every record is best-effort: an ordinary ``Exception`` raised by
a caller-installed handler, filter, or ``LogRecordFactory`` is swallowed
without ever altering execution or persisted state, and the failure itself
is never logged.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

from empiroar.core.logs import get_logger
from empiroar.workflows.logs import emit_info, emit_warning
from empiroar.workflows.model import (
    InvocationError,
    InvocationResult,
    InvocationStatus,
    RunSnapshot,
    StepSnapshot,
    StepTransition,
    TERMINAL_INVOCATION_STATUSES,
    ToolExecutionPlan,
    own_plan,
)
from empiroar.workflows.state import (
    InMemoryRunStateRepository,
    RunStateBackend,
    RunStateReader,
    RunStateRepository,
    normalize_location,
)

_logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class _BackendTimingWarning:
    """One bounded description of sanitized backend timing evidence.

    Built at result ingestion and carried alongside the transition so the
    ``backend_timing_invalid`` warning is emitted only after the repository
    persisted the outcome. ``proposed`` holds a short ISO rendering of an
    omitted unusable value when it was a datetime; an inconsistent interval
    carries both ISO bounds instead.
    """

    field: str
    reason: str
    proposed: str | None = None
    interval_start: str | None = None
    interval_finish: str | None = None


def _normalize_backend_datetime(
    value: object, field: str
) -> tuple[datetime | None, _BackendTimingWarning | None]:
    """Normalize one backend datetime to UTC, or drop it with a warning.

    Never guessed or replaced by observation time. Naive includes ``tzinfo``
    whose ``utcoffset()`` returns ``None``: it carries no instant, and
    ``astimezone`` would silently reinterpret it as host-local time.
    """
    if value is None:
        return None, None
    if not isinstance(value, datetime) or value.utcoffset() is None:
        warning = _BackendTimingWarning(
            field=field,
            reason="unusable backend timing omitted",
            proposed=value.isoformat() if isinstance(value, datetime) else None,
        )
        return None, warning
    if value.utcoffset() != timedelta(0):
        return value.astimezone(timezone.utc), None
    return value, None


_TIMING_FIELDS: tuple[tuple[str, str], ...] = (
    ("started_at", "backend_started_at"),
    ("finished_at", "backend_finished_at"),
    ("updated_at", "backend_updated_at"),
)


def _prepare_backend_evidence(
    result: InvocationResult,
) -> tuple[
    dict[str, datetime | None],
    tuple[_BackendTimingWarning, ...],
    float | None,
]:
    """Normalize result timing into ``backend_*_at`` evidence and unusable-value warnings.

    Duration uses only a usable non-negative start/finish pair; a reversed pair
    warns and leaves duration unset.
    """
    warnings: list[_BackendTimingWarning] = []
    fields: dict[str, datetime | None] = {}
    for source, target in _TIMING_FIELDS:
        normalized, warning = _normalize_backend_datetime(
            getattr(result, source), target
        )
        fields[target] = normalized
        if warning is not None:
            warnings.append(warning)

    duration: float | None = None
    started = fields["backend_started_at"]
    finished = fields["backend_finished_at"]
    if started is not None and finished is not None:
        delta = (finished - started).total_seconds()
        if delta >= 0:
            duration = delta
        else:
            warnings.append(
                _BackendTimingWarning(
                    field="backend_finished_at",
                    reason="backend finish precedes backend start; duration unavailable",
                    interval_start=started.isoformat(),
                    interval_finish=finished.isoformat(),
                )
            )
    return fields, tuple(warnings), duration


class ToolRunContext:
    """Read-only run-scoped facade over the immutable plan and run state.

    The context holds only read capability: a :class:`RunStateReader` plus the
    immutable plan and its cached metadata, all derived from that reader. It
    exposes snapshots and per-step reads, and none of the domain transition
    methods; the writable repository is never part of this object graph.

    The backing reader must already represent an initialized or opened run,
    and it must not change its run or immutable plan across refreshes: the
    context is bound to that one execution and never rebinds itself to a
    different one. Storage enforces that contract -- the JSON reader rejects
    a refreshed plan that differs from its initially owned plan, and the
    in-memory reader's backing state cannot be re-initialized while it is
    shared -- so the context adds no redundant plan-identity validation.
    """

    __slots__ = (
        "__reader",
        "_plan",
        "_run_id",
        "_tool_name",
    )

    def __init__(
        self,
        *,
        reader: RunStateReader,
    ) -> None:
        """Build the run-scoped read facade over the reader for one execution.

        The context is path-free: state location is the configured backend's
        concern, never part of this read capability.

        The supplied reader is the single authoritative source of plan data:
        the immutable plan, run identity, tool identity, and every cached
        metadata property are captured from the reader's *current* snapshot
        -- no refresh is performed, so the reader must already represent an
        initialized or opened run. :meth:`snapshot` and :meth:`step` later
        re-read through the reader with each call, observing recorder writes
        through those distinct freshness semantics.

        Args:
            reader: The repository's independent read-only facade for one
                initialized or opened execution; the only backing store the
                context ever holds.
        """
        self._plan = reader.snapshot().plan
        self._run_id = self._plan.run_id
        self._tool_name = self._plan.tool_name
        self.__reader = reader

    @property
    def run_id(self) -> str:
        """Immutable run identity shared with the repository plan."""
        return self._run_id

    @property
    def tool_name(self) -> str:
        """Immutable tool identity shared with the repository plan."""
        return self._tool_name

    @property
    def plan(self) -> ToolExecutionPlan:
        """The complete immutable plan initialized in the repository."""
        return self._plan

    @property
    def provenance(self):
        """The step-derivation provenance recorded in the immutable plan.

        ``{}`` records raw caller configs; a facade record names the batching
        strategy and its options. Required on disk, so always present here.
        """
        return self.plan.provenance

    @property
    def invoker_config(self):
        """The invoker config recorded in the immutable plan."""
        return self.plan.invoker_config

    # -- read surface -------------------------------------------------------

    def snapshot(self) -> RunSnapshot:
        """Refresh the reader and return its current immutable snapshot.

        The reader is refreshed before each read so the context observes the
        recorder's synchronized writes: the in-memory facade reads shared
        live state, and the JSON facade re-reads the atomically replaced
        documents.
        """
        self.__reader.refresh()
        return self.__reader.snapshot()

    def step(self, step_key: str) -> StepSnapshot:
        """Refresh the reader and return its current snapshot for one step.

        Args:
            step_key: Step key identifying the planned step.
        """
        self.__reader.refresh()
        return self.__reader.get_step(step_key)


class ToolExecutionStateRecorder:
    """Coordinator-owned run-state recorder over one writable repository.

    The recorder privately retains an initialized
    :class:`RunStateRepository` and expresses every domain transition through
    it. It has no reference to the peer :class:`ToolRunContext`; the
    writable repository itself is never returned or reachable through a
    public attribute.
    """

    __slots__ = ("__repository", "__run_id", "__applied")

    def __init__(
        self,
        *,
        repository: RunStateRepository,
        run_id: str,
    ) -> None:
        """Build the recorder over one initialized repository.

        Args:
            repository: The initialized run-state repository, retained
                privately and never exposed.
            run_id: The run identity recorded on every step-transition log
                record; :func:`create_tool_execution_state` supplies the
                owned plan's run id. Required so every transition event is
                traceable to one run.
        """
        self.__repository = repository
        self.__run_id = run_id
        # The last transition this recorder applied per step. In fresh-run
        # semantics the recorder is the repository's only writer, so this
        # mirrors the repository's own applied-transition history and lets an
        # accepted exact repeat be recognized as the idempotent no-op it is.
        self.__applied: dict[str, StepTransition] = {}

    # -- domain transitions -------------------------------------------------

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _transition(
        self,
        step_key: str,
        transition: StepTransition,
        timing_warnings: tuple[_BackendTimingWarning, ...] = (),
    ) -> None:
        """Apply one transition and emit its records only after success.

        The transition INFO record and any post-persistence warnings are
        emitted after the repository call returns, so a transition the
        repository rejects or fails to apply is never observed as a success.
        No read precedes the write: the record carries the destination status
        and the evidence the transition supplied, never a source-state
        lookup, and never command, configuration, or error text. An exact
        repeat of a transition this recorder already applied is the
        repository's idempotent no-op -- within the allowed edge graph a step
        can never re-enter a status -- so it emits no second event.
        """
        previously_applied = self.__applied.get(step_key)
        normalization = self.__repository.transition(step_key, transition)
        if previously_applied == transition:
            # The repository accepted this call only as an idempotent replay:
            # an identical status/timestamp/evidence value it already holds.
            # Treating it as a fresh transition would double-report state.
            return
        self.__applied[step_key] = transition
        extra: dict[str, object] = {
            "event": "step_transition",
            "run_id": self.__run_id,
            "step_key": step_key,
            "status": transition.status.value,
        }
        for field in ("backend_id", "process_id", "exit_code", "termination_signal"):
            value = getattr(transition, field)
            if value is not None:
                extra[field] = value
        emit_info(
            _logger,
            "step %s transitioned to %s",
            step_key,
            transition.status.value,
            extra=extra,
        )
        if normalization is not None:
            emit_warning(
                _logger,
                "observation timestamp for step %s normalized to the recorded timeline",
                step_key,
                extra={
                    "event": "observation_timestamp_normalized",
                    "run_id": self.__run_id,
                    "step_key": step_key,
                    "status": transition.status.value,
                    "field": normalization.affected_field,
                    "proposed": normalization.proposed_timestamp.isoformat(),
                    "effective": normalization.effective_timestamp.isoformat(),
                    "discrepancy_seconds": normalization.discrepancy_seconds,
                },
            )
        for warning in timing_warnings:
            warn_extra: dict[str, object] = {
                "event": "backend_timing_invalid",
                "run_id": self.__run_id,
                "step_key": step_key,
                "field": warning.field,
                "reason": warning.reason,
            }
            if warning.proposed is not None:
                warn_extra["proposed"] = warning.proposed
            if warning.interval_start is not None:
                warn_extra["backend_started_at"] = warning.interval_start
                warn_extra["backend_finished_at"] = warning.interval_finish
            emit_warning(
                _logger,
                "backend timing evidence for step %s was sanitized",
                step_key,
                extra=warn_extra,
            )

    def _apply(
        self,
        step_key: str,
        build: Callable[[datetime], StepTransition],
        *,
        timestamp: datetime | None = None,
        timing_warnings: tuple[_BackendTimingWarning, ...] = (),
    ) -> None:
        """Resolve one observation timestamp and apply the built transition.

        An explicit ``timestamp`` wins. Otherwise, build at the applied mirror's
        timestamp first: an identical repeat re-passes that transition verbatim
        (no clock read, rewrite, or second event). A new status, changed evidence,
        or absent prior transition reads ``_now`` once.

        Args:
            step_key: Step key identifying the step to transition.
            build: Constructs the transition for one observation timestamp;
                called at most twice (once as the replay probe, once for the
                applied timestamp).
            timing_warnings: Post-persistence backend-timing diagnostics to
                emit once the repository applies a fresh transition.
        """
        if timestamp is None:
            previous = self.__applied.get(step_key)
            if previous is not None and build(previous.timestamp) == previous:
                self._transition(step_key, previous, timing_warnings=timing_warnings)
                return
            timestamp = self._now()
        self._transition(step_key, build(timestamp), timing_warnings=timing_warnings)

    def mark_submitted(
        self,
        step_key: str,
        *,
        backend_id: str | None = None,
        process_id: int | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        """Record the submitted transition for one step.

        Args:
            step_key: Step key identifying the step to transition.
            backend_id: Optional identity of the remote attempt, supplied by
                the executor.
            process_id: Optional local process id of the submitted command.
            timestamp: Observation time; defaults to the current UTC time.
        """

        def build(observation: datetime) -> StepTransition:
            return StepTransition(
                status=InvocationStatus.SUBMITTED,
                timestamp=observation,
                backend_id=backend_id,
                process_id=process_id,
            )

        self._apply(step_key, build, timestamp=timestamp)

    def mark_running(
        self,
        step_key: str,
        *,
        backend_id: str | None = None,
        process_id: int | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        """Record the running transition for one step.

        Args:
            step_key: Step key identifying the step to transition.
            backend_id: Optional identity of the remote attempt, supplied by
                the executor.
            process_id: Optional local process id of the running command.
            timestamp: Observation time; defaults to the current UTC time.
        """

        def build(observation: datetime) -> StepTransition:
            return StepTransition(
                status=InvocationStatus.RUNNING,
                timestamp=observation,
                backend_id=backend_id,
                process_id=process_id,
            )

        self._apply(step_key, build, timestamp=timestamp)

    def record_result(
        self,
        step_key: str,
        result: InvocationResult,
        *,
        timestamp: datetime | None = None,
    ) -> None:
        """Record one terminal invocation result as a typed transition.

        The result must be a terminal :class:`InvocationResult`; queued,
        submitted, and running results are rejected before any repository
        call, so a non-terminal result can never be transcribed as a
        spurious submission or progress observation.

        An explicit ``timestamp`` wins, else the recorder clock; an identical
        no-timestamp repeat re-passes the applied transition (see :meth:`_apply`).
        ``result.started_at``/``finished_at``/``updated_at`` become ``backend_*_at``
        evidence, UTC-normalized; unusable values are dropped with a
        ``backend_timing_invalid`` warning and never supply the observation time.
        Duration derives only from a usable non-negative start/finish pair;
        log locations are normalized through ``UPath``.

        Args:
            step_key: Step key identifying the step to transition.
            result: Terminal invocation result transcribed as a transition.
            timestamp: Observation time; defaults to the current UTC time
                when absent.
        """
        if not isinstance(result, InvocationResult):
            raise ValueError("record_result requires an InvocationResult")
        if not isinstance(result.status, InvocationStatus):
            raise ValueError("result status must be an InvocationStatus")
        if result.status not in TERMINAL_INVOCATION_STATUSES:
            raise ValueError(
                "record_result requires a terminal result status "
                f"(succeeded, failed, cancelled, or unknown), got "
                f"{result.status!r}"
            )
        timing_fields, timing_warnings, duration = _prepare_backend_evidence(result)

        def build(observation: datetime) -> StepTransition:
            return StepTransition(
                status=result.status,
                timestamp=observation,
                backend_id=result.backend_id,
                exit_code=result.exit_code,
                termination_signal=result.termination_signal,
                duration_seconds=duration,
                stdout_location=normalize_location(result.stdout_location),
                stderr_location=normalize_location(result.stderr_location),
                error=result.error,
                backend_started_at=timing_fields["backend_started_at"],
                backend_finished_at=timing_fields["backend_finished_at"],
                backend_updated_at=timing_fields["backend_updated_at"],
            )

        self._apply(
            step_key, build, timestamp=timestamp, timing_warnings=timing_warnings
        )

    def mark_cancelled(
        self,
        step_key: str,
        *,
        backend_id: str | None = None,
        process_id: int | None = None,
        termination_signal: int | None = None,
        stdout_location: str | None = None,
        stderr_location: str | None = None,
        error: InvocationError | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        """Record the cancelled transition for one step.

        Args:
            step_key: Step key identifying the step to transition.
            backend_id: Optional identity of the remote attempt, supplied by
                the executor.
            process_id: Optional local process id of the cancelled command.
            termination_signal: Optional signal number that terminated the
                command.
            stdout_location: Optional captured stdout location, normalized
                through ``UPath``.
            stderr_location: Optional captured stderr location, normalized
                through ``UPath``.
            error: Optional structured invocation error details.
            timestamp: Observation time; defaults to the current UTC time.
        """

        def build(observation: datetime) -> StepTransition:
            return StepTransition(
                status=InvocationStatus.CANCELLED,
                timestamp=observation,
                backend_id=backend_id,
                process_id=process_id,
                termination_signal=termination_signal,
                stdout_location=normalize_location(stdout_location),
                stderr_location=normalize_location(stderr_location),
                error=error,
            )

        self._apply(step_key, build, timestamp=timestamp)

    def mark_unknown(
        self,
        step_key: str,
        *,
        backend_id: str | None = None,
        process_id: int | None = None,
        stdout_location: str | None = None,
        stderr_location: str | None = None,
        error: InvocationError | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        """Record the unknown transition for one step.

        This should not happen in ordinary circumstances, but is provided in
        order to handle all cases so jobs can still complete.

        Args:
            step_key: Step key identifying the step to transition.
            backend_id: Optional identity of the remote attempt, supplied by
                the executor.
            process_id: Optional local process id recorded for the attempt.
            stdout_location: Optional captured stdout location, normalized
                through ``UPath``.
            stderr_location: Optional captured stderr location, normalized
                through ``UPath``.
            error: Optional structured invocation error details.
            timestamp: Observation time; defaults to the current UTC time.
        """

        def build(observation: datetime) -> StepTransition:
            return StepTransition(
                status=InvocationStatus.UNKNOWN,
                timestamp=observation,
                backend_id=backend_id,
                process_id=process_id,
                stdout_location=normalize_location(stdout_location),
                stderr_location=normalize_location(stderr_location),
                error=error,
            )

        self._apply(step_key, build, timestamp=timestamp)


def _assemble_peer_capabilities(
    repository: RunStateRepository,
) -> tuple[ToolRunContext, ToolExecutionStateRecorder]:
    """Assemble the peer read/write capabilities over one initialized repository.

    This is the single assembly point shared by the registered backend path
    (:func:`create_tool_execution_state`) and the executor's private dry-run
    path, so both split a fresh repository into exactly one reader-carrying
    context and one writable-repository-carrying recorder. The context
    derives its plan from the repository's initialized reader, which is
    therefore the single authoritative source of plan data; the recorder's
    run identity comes from that authoritative context.

    Args:
        repository: The initialized run-state repository whose sole write
            capability the returned recorder retains privately.
    """
    context = ToolRunContext(reader=repository.reader())
    recorder = ToolExecutionStateRecorder(repository=repository, run_id=context.run_id)
    return context, recorder


def create_tool_execution_state(
    *,
    plan: ToolExecutionPlan,
    state_backend: RunStateBackend,
) -> tuple[ToolRunContext, ToolExecutionStateRecorder]:
    """Initialize one run through a backend and return its peer capabilities.

    Plan ownership and output normalization happen before the configured
    backend reserves the run ID and initializes a repository. The resulting
    context retains only that repository's independent reader facade, while
    the recorder privately retains the writable repository. No state path is
    accepted or exposed: storage location is the backend's private concern.

    Args:
        plan: The plan to own and initialize.
        state_backend: The reusable backend that reserves ``plan.run_id``,
            initializes one fresh repository, and returns it.
    """
    owned = own_plan(plan)
    owned = replace(owned, output_path=normalize_location(owned.output_path) or "")
    repository = state_backend.initialize(owned)
    return _assemble_peer_capabilities(repository)


def create_dry_run_execution_state(
    *,
    plan: ToolExecutionPlan,
) -> tuple[ToolRunContext, ToolExecutionStateRecorder]:
    """Assemble peer capabilities over one unregistered in-memory repository.

    The dry-run path deliberately consults no configured backend: nothing is
    reserved, registered, or published, and the returned capabilities are
    observable only through the objects handed back to the caller. The same
    plan ownership, output normalization, and capability split as
    :func:`create_tool_execution_state` apply.

    Args:
        plan: The plan to own and initialize in an unregistered repository.
    """
    owned = own_plan(plan)
    owned = replace(owned, output_path=normalize_location(owned.output_path) or "")
    repository = InMemoryRunStateRepository()
    repository.initialize(owned)
    return _assemble_peer_capabilities(repository)


def load_tool_execution_context(
    *,
    state_backend: RunStateBackend,
    run_id: str,
) -> ToolRunContext:
    """Load one published run through a backend as a read-only context.

    Loading assembles only read capability: the backend's ``get_reader``
    facade for one previously published run, wrapped in a
    :class:`ToolRunContext`. No initialization, reservation,
    transition, or scheduling happens here, and no recorder or in-process
    completion observer exists. Tool-specific identity policy is checked by
    the caller (for example
    :meth:`~empiroar.workflows.session.SessionContext.get_run`) using the
    loaded context's authoritative plan; this helper hides reader assembly
    only.

    Args:
        state_backend: The reusable backend that owns the run's publication.
        run_id: The run identity to look up.

    Returns:
        A read-only context over the published run.

    Raises:
        FileNotFoundError: If no state is recorded for ``run_id``.
        RuntimeError: If the published state is missing or corrupt.
    """
    return ToolRunContext(reader=state_backend.get_reader(run_id))
