"""Read-only run and step projections with a tool-identity reader dispatch.

``runs`` is the inspection layer of the workflows prototype. A
:class:`ToolRun` stores exactly three things: the run's read-only
:class:`~empiroar.workflows.context.ToolRunContext`, one cached
immutable :class:`~empiroar.workflows.model.RunSnapshot`, and a callable
results factory. Every projected property -- status, plan-order steps,
output, plan/provenance/invoker config, and each step's command, evidence,
and status timestamps -- comes from that single cached snapshot, which
:meth:`ToolRun.refresh` atomically replaces only once a fully validated new
snapshot exists. The context encapsulates the backing
:class:`~empiroar.workflows.state.RunStateReader` and its
refresh-then-snapshot sequence: ``ToolRun`` never calls reader methods or
reaches through the context to obtain its backing capability. The read
model therefore holds no repository, exposes no step-state mutation, and
can never write run state itself: its one control method,
:meth:`ToolRun.cancel`, records a cooperative cancellation *request*
through a private callback and never mutates steps or the aggregate
status -- only a coordinator that observes the request may translate it
into terminal step evidence.

Session run discovery loads published runs through
:meth:`~empiroar.workflows.session.SessionContext.get_run` and
:meth:`~empiroar.workflows.session.SessionContext.list_runs`. The plan's
recorded ``tool_name`` is resolved through the closed
:func:`~empiroar.core.tool_by_name` lookup -- no recorded locator is ever
imported -- and the typed reader is dispatched through
:func:`~empiroar.results.open_results` from the tool-to-reader table bound
to that identity: ``gwas`` reopens with ``GwasResults.from_path``, any of
the four roar-writing tools with ``RoarDataset.from_path``, ``ld-prune``
with ``LdPruneResults.from_path``, and a reader-less tool (``pca``, ...)
reopens normally with ``get_results`` returning ``None`` -- its own ``R``
binding. An unknown
recorded tool name still yields a fully inspectable view whose
``get_results`` raises ``ValueError`` naming the recorded identity, because
discovery must not hide a run just because its tool is not generated. The
identity-loaded view is deliberately untyped (``ToolRun[Any]``): the tool
identity arrives from persisted run state. A Convert export remains
statically bound to ``RoarDataset``, but ``get_results`` detects ``to !=
"roar"`` or a historical (pre-0.3.0) ``to_plink: true`` key in the persisted
step configs and raises before opening that inapplicable reader. Otherwise
``get_results`` remains a convenience constructor, not a completeness check:
it delegates to the retained factory with the plan's output path regardless
of the run's non-corrupt status.

Monitoring: :meth:`ToolRun.get_status` refreshes once and projects a
stable JSON-compatible status document --
``run_id``/``tool_name``/aggregate ``status`` plus a zero-inclusive
``step_counts`` mapping over every :class:`InvocationStatus` -- and
:meth:`ToolRun.poll_for_completion` waits monotonic-bounded for a
terminal refreshed snapshot without ever mutating durable state.
Console viewing is one shared engine (``_RunConsoleViewer``):
:meth:`ToolRun.print_logs` renders fairly interleaved step logs,
:meth:`ToolRun.follow_logs` yields the same lines as an iterator until
the run is terminal and drained, and the tailed
:meth:`ToolRun.poll_for_completion` layers log viewing over the wait
without ever masking the execution outcome.

Cancellation: :meth:`ToolRun.cancel` requests cooperative cancellation
of a run through the private callback every public run source attaches
(executor ``run``/``submit`` returns, session ``get_run``/``list_runs``,
and ``RunGroup.refresh``). The request is durable intent, never terminal
proof: the method returns once the request is recorded and any live
in-process coordinator has been signalled, terminal runs are a no-op,
and a run whose coordinator is not registered in this process is warned
about honestly rather than falsely claimed cancelled.

A :class:`ToolRun` may optionally carry a private in-process completion
future (``_completion``). Only the executor's background ``start()`` path
supplies it, so a locally started run's ``poll_for_completion()`` requires
both a terminal durable snapshot and a successful future outcome, and
re-raises the coordinator's exact exception before any wait. Runs loaded
through session discovery have no such observer: their polling is
durable-state-only and must time out if the writing process dies before
reaching a terminal state. The future is never persisted, never given
repository mutation capability, and never exposed as a property. A run
may likewise carry a private cancellation callable (``_cancellation``):
it is the narrow control capability behind :meth:`cancel`, built by the
execution layer over the run's state backend, and like the future it is
never persisted and never exposed as a property.

Log observation: every run view also carries a private
per-view log capability (``_logs``, a
:class:`~empiroar.workflows.logs.RunLogAccess`) attached at every
construction site, exactly like ``_cancellation``. It is read-only -- it
resolves each step's durable log identity through the native location rules
and reads fresh step state, never execution handles -- and backs each
:class:`StepRun`'s ``get_logs``/``follow_logs``/``get_log_status`` surface
plus the ``with_log_location`` override, so a submitted and a reopened run
expose identical reading behavior without reattaching execution.

:class:`RunGroup` wraps one eager immutable tuple of loaded runs in the
backend's own discovery order: filtering and identity selection build new
groups from the cached snapshots, and :meth:`RunGroup.refresh` reloads
exactly the same run IDs through a retained private loader -- a fresh
discovery call, not a refresh, is what observes newly published runs.

This module sits in the read-model layer of the import graph: it imports
``model``, the read boundary of ``context``, and the public
``empiroar.core`` / ``empiroar.results`` surfaces at module scope, and never
touches tool scheduling or Rivers.
"""

from __future__ import annotations

import math
import os
import time
import warnings
from pathlib import Path
from uuid import uuid4
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Protocol,
    TextIO,
    TypeVar,
    cast,
    overload,
)

from empiroar.core import LogExportIncompleteWarning, tool_by_name
from empiroar.core.logs import get_logger
from empiroar.results import (
    LogAvailability,
    LogStatus,
    LogsUnavailableError,
    RunLogLocation,
    RunLogReader,
    open_results,
)

from empiroar.workflows.logs import RunLogAccess, _LogTarget, emit_debug
from empiroar.workflows.context import ToolRunContext
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.model import (
    InvocationError,
    InvocationStatus,
    JSONValue,
    RunSnapshot,
    StepSnapshot,
    TERMINAL_INVOCATION_STATUSES,
    TERMINAL_TOOL_RUN_STATUSES,
    ToolCommand,
    ToolExecutionPlan,
    ToolRunStatus,
)

if TYPE_CHECKING:
    from empiroar.workflows.tools.registry import ToolHandle

ResultsT = TypeVar("ResultsT")

#: Covariant counterpart of ``ResultsT`` for the read-only results-factory
#: protocol below: a factory that opens ``RoarDataset`` readers is usable
#: anywhere a factory of any ``ToolRun`` reader supertype is expected.
ResultsT_co = TypeVar("ResultsT_co", covariant=True)

#: The results type a ``RunGroup.for_tool`` handle selector supplies; a
#: fresh TypeVar (not the group's own element type) so selecting on any
#: group preserves exactly the handle's results binding.
T = TypeVar("T")


class ResultsFactory(Protocol[ResultsT_co]):
    """Open a run's typed reader, told the run identity it came from.

    A results factory is the single seam through which a
    :class:`ToolRun` view opens results: the executor binds one over the
    run's tool descriptor, session lookup binds one over the recorded
    tool identity, and tests substitute recording doubles. Besides the
    planned output path, the call receives the identity the opened
    reader must carry on its input reference (see
    ``empiroar.core.inputs``): the native run id when the view can
    attribute exactly one, and always the enclosing workflow run id, so
    a reader chained into a downstream config records truthful upstream
    lineage through ``__empiroar_input__``.
    """

    def __call__(
        self,
        output_path: str,
        /,
        *,
        run_id: str | None,
        workflow_run_id: str | None,
    ) -> ResultsT_co: ...


# Clocks are module callables so tests replace them deterministically; the
# production values are plain ``time`` functions (same convention as
# ``executors``).
_sleep = time.sleep
_monotonic = time.monotonic


def _validate_wait_duration(value: object, *, name: str, positive: bool) -> float:
    """Require one exact real-number duration for a wait parameter.

    Booleans and non-numeric values are rejected before any observation.
    Every accepted value must be a finite ``int`` or ``float``; ``positive``
    additionally rejects zero so poll intervals must exceed it while
    timeouts may equal it. The validated magnitude is returned as a float.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an exact number of seconds")
    magnitude = float(value)
    if not math.isfinite(magnitude):
        raise ValueError(f"{name} must be a finite number of seconds")
    constraint = "positive" if positive else "non-negative"
    if magnitude < 0 or (positive and magnitude == 0):
        raise ValueError(f"{name} must be a {constraint} finite number of seconds")
    return magnitude


def _validate_log_tail(value: int | None) -> int | None:
    """Require ``None`` or a positive integer for a log tail line count.

    A bool is rejected before any integer interpretation, so ``True`` can
    never silently act as ``1`` (``poll_for_completion``'s ``True``-means-100
    convention is its own keyword rule elsewhere). Zero and negatives raise:
    a tail names the number of lines to keep.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("tail must be None or a positive integer number of lines")
    if value <= 0:
        raise ValueError("tail must be a positive integer number of lines")
    return value


def _validate_coherent_snapshot(snapshot: RunSnapshot) -> None:
    """Require one snapshot to project consistently onto its plan.

    Steps must be exactly the plan's steps, in plan order, and every step's
    run and output identity must agree with the plan. An incoherent
    (corrupt) snapshot is rejected with :class:`RuntimeError` before any
    property projection or results construction.
    """
    plan = snapshot.plan
    if len(snapshot.steps) != len(plan.steps):
        raise RuntimeError(
            "run snapshot is incoherent: the projected steps do not match "
            "the plan's step count"
        )
    for planned, step in zip(plan.steps, snapshot.steps):
        if step.step_key != planned.step_key:
            raise RuntimeError(
                "run snapshot is incoherent: step keys do not match the "
                "plan's step sequence"
            )
        if step.run_id != plan.run_id:
            raise RuntimeError(
                f"run snapshot is incoherent: step {step.step_key!r} records "
                f"run_id {step.run_id!r}, not the plan's {plan.run_id!r}"
            )
        if step.output_path != plan.output_path:
            raise RuntimeError(
                f"run snapshot is incoherent: step {step.step_key!r} records "
                f"output path {step.output_path!r}, not the plan's "
                f"{plan.output_path!r}"
            )


def _resolvable_console_steps(
    steps: Sequence[StepRun],
    file: TextIO | None,
    step_terminal: Callable[[str], bool],
) -> list[Any]:
    """Console inputs for the steps whose log identity resolved.

    A step that is ``DISABLED`` (``no_log``) or ``IDENTITY_UNAVAILABLE``
    (a legacy plan) has no readable log. A whole-run viewer applies the
    one-notice rule -- print once and keep watching the
    resolvable steps -- so one legacy or muted step cannot make an entire
    run's viewing or tailed wait unusable. Single-step explicit reads
    (``StepRun.print_logs`` and the other step surfaces) still raise
    :class:`LogsUnavailableError`.

    Args:
        steps: the run's step views, in plan order.
        file: the output stream the notices are printed to (default
            ``sys.stdout``, matching the viewers).
        step_terminal: the shared per-step terminal check (one durable
            snapshot per pass) the console steps read.

    Returns:
        The resolvable steps as ``ConsoleStep`` inputs, in plan order.
    """
    from empiroar.workflows.logs import ConsoleStep

    if file is None:
        import sys

        file = sys.stdout
    console_steps: list[Any] = []
    for step in steps:
        target = step._log_target()
        if target.location is None:
            assert target.availability is not None
            if target.availability is LogAvailability.DISABLED:
                reason = target.detail or "logging is disabled for this step (no_log)"
            else:
                reason = (
                    target.detail
                    or "no run id was recorded for this step; use "
                    "with_log_location(uri) to address one explicitly"
                )
            print(
                f"[{step.step_key}] log unavailable "
                f"({target.availability.value}): {reason}",
                file=file,
                flush=True,
            )
            continue
        console_steps.append(
            ConsoleStep(
                step_key=step.step_key,
                location=target.location,
                is_terminal=lambda key=step.step_key: step_terminal(key),
            )
        )
    return console_steps


class _RunConsoleViewer:
    """Shared engine for the run-level console log viewers.

    :meth:`ToolRun.print_logs`, :meth:`ToolRun.follow_logs`, and the tailed
    :meth:`ToolRun.poll_for_completion` all run the same observation
    contract: one refresh-then-project durable read per pass, whose snapshot
    decides both the run-level stop signal and every per-step console check,
    so no step's terminal-ness is ever re-read per step. This class owns
    that state plus the stream wiring -- output defaulting, step resolution,
    and the clock/sleep seams -- so the viewers cannot drift apart.

    The run-level stop predicate stays at the call sites: ``print_logs`` and
    ``follow_logs`` observe then read the aggregate status (the generator
    owns the pass loop), while the tailed wait must not observe inside its
    signal because the caller's loop refreshes at controlled points and
    also weighs the completion future.
    """

    def __init__(self, run: ToolRun[Any], *, file: TextIO | None = None) -> None:
        self._run = run
        if file is None:
            import sys

            self.file: TextIO = sys.stdout
        else:
            self.file = file
        self._step_terminal_flags: dict[str, bool] = {}

    def observe(self) -> None:
        """One durable snapshot per pass, shared by every terminal check.

        The refresh-then-project read happens once per pass here; the
        caller's run-level signal and the stream's per-step checks both
        consult this same observation instead of re-reading durable state
        per step.
        """
        self._run.refresh()
        for step in self._run._snapshot.steps:
            self._step_terminal_flags[step.step_key] = (
                step.status in TERMINAL_INVOCATION_STATUSES
            )

    def step_terminal(self, key: str) -> bool:
        """Whether ``key`` was terminal in the current pass.

        A step first observed mid-pass triggers the pass's one durable read
        so a late-constructed check stays inside the same observation.
        """
        if key not in self._step_terminal_flags:
            self.observe()
        return self._step_terminal_flags[key]

    def stream(
        self,
        *,
        terminal: Callable[[], bool],
        final_reason: Callable[[str | None], str],
        tail: int | None,
        follow: bool,
        timeout: float | None,
        poll_interval: float,
    ) -> Iterator[tuple[str | None, list[str]]]:
        """Build the fair round-robin console stream over the resolvable steps."""
        from empiroar.workflows.logs import console_log_lines

        return console_log_lines(
            _resolvable_console_steps(self._run.steps, self.file, self.step_terminal),
            terminal=terminal,
            final_reason=final_reason,
            tail=tail,
            follow=follow,
            timeout=timeout,
            poll_interval=poll_interval,
            file=self.file,
            # The generator owns the idle-pass nap; forward this module's
            # seams so tests (and embedders) stay deterministic.
            clock=_monotonic,
            sleep=_sleep,
        )

    def print_batch(self, lines: list[str]) -> None:
        """Render one stream batch, flushed per line."""
        for line in lines:
            print(line, file=self.file, flush=True)


def _is_convert_export(plan: ToolExecutionPlan) -> bool:
    """Return whether persisted Convert steps write a non-ROAR export.

    Convert's static result binding remains ``RoarDataset`` for type safety,
    but that reader cannot represent export artifacts. Inspecting the owned
    step configs keeps this decision durable across newly created and reopened
    v2 runs instead of relying on executor-only state. Missing keys use the
    generated config defaults so valid ROAR plans are not rejected.
    """
    if plan.tool_name != "convert":
        return False
    return any(
        step.tool_config.get("to", "roar") != "roar"
        or step.tool_config.get("to_plink", False) is True
        for step in plan.steps
    )


class StepRun:
    """Read-only projection of one step's immutable state snapshot.

    A :class:`StepRun` holds nothing but its frozen
    :class:`~empiroar.workflows.model.StepSnapshot` and exposes it through
    typed properties: identity, status, effective config, command, output,
    status timestamps, backend timing evidence, timestamp semantics,
    progress/terminal evidence, and error detail. It also
    carries the run's private log capability and an optional location
    override, which together back the log-reading surface:
    ``get_logs``, ``follow_logs``, ``get_log_status`` and
    ``with_log_location``.
    """

    __slots__ = ("_logs", "_location_override", "_snapshot")

    def __init__(
        self,
        snapshot: StepSnapshot,
        *,
        _logs: RunLogAccess | None = None,
        _location_override: RunLogLocation | None = None,
    ) -> None:
        """Store the frozen snapshot and the private log-reading capability.

        Args:
            snapshot: the step's immutable state snapshot.
            _logs: the run's private log capability; application code never
                supplies this (``ToolRun`` attaches its own view's accessor).
            _location_override: an explicit final-log URI location from
                :meth:`with_log_location`, or ``None`` for the resolved one.
        """
        self._snapshot = snapshot
        self._logs = _logs
        self._location_override = _location_override

    @property
    def step_key(self) -> str:
        """The planned step identity."""
        return self._snapshot.step_key

    @property
    def status(self) -> InvocationStatus:
        """The step's current invocation status."""
        return self._snapshot.status

    @property
    def tool_name(self) -> str:
        """The tool identity shared with the run's plan."""
        return self._snapshot.tool_name

    @property
    def tool_config(self) -> Mapping[str, JSONValue]:
        """The step's effective owned tool config."""
        return self._snapshot.tool_config

    @property
    def input_provenance(self) -> Mapping[str, Mapping[str, JSONValue]]:
        """The upstream reader references this step's config recorded.

        Each entry maps one annotated config field to the input
        reference (``InputRef`` shape, see ``empiroar.core.inputs``)
        the caller supplied in its place: ``{"kind": ..., "path": ...,
        "tool": ..., "run_id": ..., "workflow_run_id": ...}``. The
        executor persists this through the step's ``tool_config``
        (the generated configs' ``to_dict()`` carries it), so lineage
        survives reopen without a state-schema change. A step whose
        config took plain path strings records ``{}``.
        """
        recorded = self._snapshot.tool_config.get("input_provenance", {})
        # The durable shape is validated JSON (an object of objects); a
        # missing, or hand-corrupted non-mapping, entry reads as an
        # empty lineage view instead of an attribute error, so one bad
        # field never hides the rest of the step.
        if not isinstance(recorded, Mapping):
            return {}
        return cast(Mapping[str, Mapping[str, JSONValue]], recorded)

    @property
    def command(self) -> ToolCommand:
        """The exact owned command the step was or will be submitted with."""
        return self._snapshot.command

    @property
    def output_path(self) -> str:
        """The shared output location recorded in the plan."""
        return self._snapshot.output_path

    @property
    def backend_id(self) -> str | None:
        """Backend-assigned identity, when the backend recorded one."""
        return self._snapshot.backend_id

    @property
    def process_id(self) -> int | None:
        """Local OS process id, when the backend recorded one."""
        return self._snapshot.process_id

    @property
    def exit_code(self) -> int | None:
        """Terminal exit code evidence."""
        return self._snapshot.exit_code

    @property
    def termination_signal(self) -> int | None:
        """Terminal signal evidence, recorded as a positive signal number."""
        return self._snapshot.termination_signal

    @property
    def duration_seconds(self) -> float | None:
        """Measured invocation duration, when the backend recorded it."""
        return self._snapshot.duration_seconds

    @property
    def stdout_location(self) -> str | None:
        """Backend-interpreted stdout location, when recorded."""
        return self._snapshot.stdout_location

    @property
    def stderr_location(self) -> str | None:
        """Backend-interpreted stderr location, when recorded."""
        return self._snapshot.stderr_location

    @property
    def error(self) -> InvocationError | None:
        """Ordinary backend failure description, when one was recorded."""
        return self._snapshot.error

    @property
    def queued_at(self) -> datetime:
        """UTC timestamp at which the step entered the queued state."""
        return self._snapshot.queued_at

    @property
    def submitted_at(self) -> datetime | None:
        """UTC timestamp of the submitted transition, when reached."""
        return self._snapshot.submitted_at

    @property
    def running_at(self) -> datetime | None:
        """UTC timestamp of the running transition, when reached."""
        return self._snapshot.running_at

    @property
    def succeeded_at(self) -> datetime | None:
        """UTC timestamp of the succeeded transition, when reached."""
        return self._snapshot.succeeded_at

    @property
    def failed_at(self) -> datetime | None:
        """UTC timestamp of the failed transition, when reached."""
        return self._snapshot.failed_at

    @property
    def cancelled_at(self) -> datetime | None:
        """UTC timestamp of the cancelled transition, when reached."""
        return self._snapshot.cancelled_at

    @property
    def unknown_at(self) -> datetime | None:
        """UTC timestamp of the unknown transition, when reached."""
        return self._snapshot.unknown_at

    @property
    def backend_started_at(self) -> datetime | None:
        """Backend execution-start evidence, UTC-normalized, when supplied."""
        return self._snapshot.backend_started_at

    @property
    def backend_finished_at(self) -> datetime | None:
        """Backend execution-finish evidence, UTC-normalized, when supplied."""
        return self._snapshot.backend_finished_at

    @property
    def backend_updated_at(self) -> datetime | None:
        """Backend resource-update evidence, UTC-normalized (GCP Batch ``update_time``).

        Not an execution finish time.
        """
        return self._snapshot.backend_updated_at

    @property
    def timestamp_semantics(self) -> str:
        """Status timestamp meaning: ``"observation"`` or ``"legacy_mixed"``.

        See :mod:`empiroar.workflows.model`.
        """
        return self._snapshot.timestamp_semantics

    # -- log reading -----------------------------------------------------------

    def _log_target(self) -> _LogTarget:
        """This step's resolved log target: an override wins, then the capability.

        A location override (:meth:`with_log_location`) addresses an explicit
        final-log URI for any step; otherwise the per-view capability resolves
        the durable identity from the persisted config. A view built without
        the capability reports ``IDENTITY_UNAVAILABLE``, never a silent
        invention.
        """
        if self._location_override is not None:
            return _LogTarget(location=self._location_override)
        if self._logs is None:
            return _LogTarget(
                availability=LogAvailability.IDENTITY_UNAVAILABLE,
                detail="this run view carries no log-reading capability",
            )
        return self._logs.target(self.step_key)

    def _require_log_location(self) -> RunLogLocation:
        """The location to read, or the unavailable error."""
        target = self._log_target()
        if target.location is not None:
            return target.location
        assert target.availability is not None
        if target.availability is LogAvailability.DISABLED:
            reason = target.detail or "logging is disabled for this step (no_log)"
        else:
            reason = (
                target.detail
                or "no run id was recorded for this step; use with_log_location(uri)"
            )
        raise LogsUnavailableError(target.availability, reason)

    def _open_reader(self, location: RunLogLocation) -> RunLogReader:
        """One shared reader for an accepted location (capability when present)."""
        if self._logs is None:
            return RunLogReader(location)
        return self._logs.open_reader(location)

    def _fresh_status(self) -> tuple[str, bool]:
        """The step's fresh durable status value and its terminal-ness."""
        if self._logs is None:
            status = self._snapshot.status
            return status.value, status in TERMINAL_INVOCATION_STATUSES
        status = self._logs.step_status(self.step_key)
        return status, self._logs.is_step_terminal(self.step_key)

    def _is_step_terminal(self) -> bool:
        """Whether the step's fresh durable status is terminal.

        Capability-less views (hand-constructed in tests) fall back to their
        cached snapshot; every public run source attaches the capability, whose
        status reads refresh against the durable backend each call.
        """
        if self._logs is None:
            return self._snapshot.status in TERMINAL_INVOCATION_STATUSES
        return self._logs.is_step_terminal(self.step_key)

    def get_logs(self, *, tail: int | None = None) -> Iterator[str]:
        """Snapshot this step's run log as lines, frozen at iteration start.

        The read bounds are captured when iteration begins, so
        later writes are not included; the unterminated trailing fragment is
        emitted once. ``WAITING`` and ``NOT_PRODUCED`` succeed with no lines
        (check :meth:`get_log_status` for the reason); ``DISABLED`` and
        ``IDENTITY_UNAVAILABLE`` raise
        :class:`~empiroar.results.exceptions.LogsUnavailableError`.

        Usage:
            >>> for line in step.get_logs():
            ...     print(line)

        Args:
            tail: optional last-N line selection; ``None`` reads all
                available history. Must be a positive integer when set.

        Returns:
            An independent iterator of lines (each owns its own cursor).

        Raises:
            ValueError: if ``tail`` is not ``None`` or a positive integer.
            LogsUnavailableError: if the step's log is disabled or its
                identity is unavailable.
            LogRetrievalError: on a transport or permission failure.
        """
        tail = _validate_log_tail(tail)
        location = self._require_log_location()
        return self._open_reader(location).snapshot(tail=tail)

    def follow_logs(
        self,
        *,
        tail: int | None = None,
        timeout: float | None = None,
        poll_interval: float = 5.0,
    ) -> Iterator[str]:
        """Follow this step's run log until the step is terminal and drained.

        Ends normally once fresh durable state is terminal and the stream is
        drained; a ``timeout`` raises ``TimeoutError`` after what was read is
        flushed, and never cancels or changes the execution.

        Usage:
            >>> for line in step.follow_logs(timeout=3600):
            ...     print(line)

        Args:
            tail: optional last-N line selection before following.
            timeout: optional wall-clock seconds for following; must be a
                finite non-negative number when set.
            poll_interval: requested floor between refreshes; the transport's
                internal minimum (5 s cloud, 1 s local) still applies.

        Returns:
            An independent line iterator following the step's log.

        Raises:
            ValueError: if ``tail`` or the durations are invalid.
            LogsUnavailableError: if the step's log is disabled or its
                identity is unavailable.
            LogRetrievalError: on a transport or permission failure.
            TimeoutError: when the caller's budget expires (execution is
                never cancelled).
        """
        tail = _validate_log_tail(tail)
        if timeout is not None:
            timeout = _validate_wait_duration(timeout, name="timeout", positive=False)
        poll_interval = _validate_wait_duration(
            poll_interval, name="poll_interval", positive=True
        )
        location = self._require_log_location()
        is_terminal = self._is_step_terminal
        return self._open_reader(location).follow(
            is_terminal=is_terminal,
            tail=tail,
            timeout=timeout,
            poll_interval=poll_interval,
        )

    def get_log_status(self) -> LogStatus:
        """The step's current log state, from one bounded probe.

        Reports distinct :class:`~empiroar.results.LogAvailability` states
        through a frozen :class:`~empiroar.results.LogStatus`: ``DISABLED``
        and ``IDENTITY_UNAVAILABLE`` come from the recorded plan,
        ``WAITING``/``STREAMING``/``COMPLETE``/``PARTS_ONLY``/
        ``NOT_PRODUCED`` from one bounded storage probe plus the fresh
        durable step status.

        Usage:
            >>> print(step.get_log_status().availability)

        Returns:
            The frozen status value: availability, final URI (when an
            identity resolved), bytes available, the fresh durable step
            status string, and an optional detail (e.g. a missing part).

        Raises:
            LogRetrievalError: on a transport or permission failure.
        """
        status_value, terminal = self._fresh_status()
        target = self._log_target()
        if target.location is not None:
            return self._open_reader(target.location).status(
                step_terminal=terminal, step_status=status_value
            )
        assert target.availability is not None
        return LogStatus(
            availability=target.availability,
            uri=None,
            bytes_available=0,
            step_status=status_value,
            detail=target.detail,
        )

    def with_log_location(self, uri: str) -> StepRun:
        """A new step view reading one explicit final-log URI.

        Works for any step, not only legacy ones: the override replaces the
        resolved identity, with the segmented parts prefix ``uri + ".d/"``.
        Local paths are allowed. The original view is unchanged.

        Usage:
            >>> step.with_log_location("gs://bucket/logs/gwas_run__x.log")

        Args:
            uri: an explicit final-log URI; must end in ``.log``.

        Returns:
            A new :class:`StepRun` over the same snapshot whose log surface
            addresses ``uri``.

        Raises:
            ValueError: if ``uri`` does not end in ``.log``.
        """
        return StepRun(
            self._snapshot,
            _logs=self._logs,
            _location_override=RunLogLocation.from_uri(uri),
        )

    # -- console viewing -------------------------------------------------------

    def print_logs(
        self,
        *,
        tail: int | None = None,
        follow: bool = False,
        timeout: float | None = None,
        poll_interval: float = 5.0,
        file: TextIO | None = None,
    ) -> None:
        """Print this step's run log to the console, prefixed per line.

        The per-step sibling of :meth:`ToolRun.print_logs`. Lines are emitted
        ``[step_key] <line>`` through ``file`` (default ``sys.stdout``),
        flushed per batch. ``follow=False`` renders the snapshot available
        now; ``follow=True`` keeps rendering until the step is terminal and
        drained or the optional ``timeout`` expires (``TimeoutError`` is then
        raised after what was read is flushed; execution is never cancelled).

        Usage:
            >>> step.print_logs(tail=200)

        Args:
            tail: optional initial last-N history; must be ``None`` or a
                positive integer.
            follow: whether to keep rendering after the initial history.
            timeout: optional wall-clock viewer budget (following only); a
                finite non-negative number.
            poll_interval: requested floor between log refreshes.
            file: output text stream; defaults to ``sys.stdout``.

        Raises:
            ValueError: if ``tail`` or a duration is invalid.
            LogsUnavailableError: if the step's log is disabled or its
                identity is unavailable.
            LogRetrievalError: on a transport or permission failure.
            TimeoutError: when following exhausts the budget.
        """
        tail = _validate_log_tail(tail)
        if timeout is not None:
            timeout = _validate_wait_duration(timeout, name="timeout", positive=False)
        poll_interval = _validate_wait_duration(
            poll_interval, name="poll_interval", positive=True
        )
        location = self._require_log_location()
        reader = self._open_reader(location)
        from empiroar.workflows.logs import ConsoleStep, console_log_lines

        if file is None:
            import sys

            file = sys.stdout
        terminal = (lambda: False) if not follow else (lambda: self._is_step_terminal())
        stream = console_log_lines(
            [
                ConsoleStep(
                    step_key=self.step_key,
                    location=location,
                    is_terminal=lambda: self._is_step_terminal(),
                    store=reader._store,
                )
            ],
            terminal=terminal,
            final_reason=lambda _last: f"[{self.step_key}] end of log",
            tail=tail,
            follow=follow,
            timeout=timeout,
            poll_interval=poll_interval,
            file=file,
            # The generator owns the idle-pass nap; forward this module's
            # seams so tests (and embedders) stay deterministic.
            clock=_monotonic,
            sleep=_sleep,
        )
        for _key, lines in stream:
            for line in lines:
                print(line, file=file, flush=True)

    def download_logs(
        self, path: str | os.PathLike[str], *, overwrite: bool = False
    ) -> Path:
        """Export this step's log snapshot to a local file.

        The raw bytes available now are copied exactly -- the reader's
        snapshot is frozen at the start of the export, so later writes are
        not included -- and the file is published atomically (staged temp +
        ``os.replace`` for ``overwrite=True``, hard-link no-clobber for
        ``overwrite=False``). ``WAITING`` and ``NOT_PRODUCED`` write an
        empty file; ``DISABLED`` and ``IDENTITY_UNAVAILABLE`` raise
        :class:`~empiroar.results.exceptions.LogsUnavailableError`. When the
        read budget expires before the frozen end, the received prefix is
        written and :class:`~empiroar.core.LogExportIncompleteWarning`
        warns (the prefix is kept for a deadline; a failure raises
        ``LogRetrievalError`` instead and removes the temp).

        Args:
            path: the destination file path; the parent is created.
            overwrite: ``True`` replaces an existing file atomically;
                ``False`` refuses with ``FileExistsError`` without touching
                it.

        Returns:
            The written file path.

        Raises:
            ValueError: if ``overwrite`` is not a boolean.
            LogsUnavailableError: if the step's log is disabled or its
                identity is unavailable.
            FileExistsError: on a no-clobber conflict.
            LogExportError: if the destination cannot hard-link.
            LogRetrievalError: on a transport or permission failure.
        """
        if not isinstance(overwrite, bool):
            raise ValueError("overwrite must be a boolean")
        from empiroar.workflows.logs import _stage_file_copy, publish_file

        target = Path(path)
        location = self._require_log_location()
        reader = self._open_reader(location)
        target.parent.mkdir(parents=True, exist_ok=True)
        staged = target.parent / f".{target.name}.{uuid4().hex}.tmp"
        copy = _stage_file_copy(reader, staged)
        published = publish_file(staged, target, overwrite=overwrite)
        if copy.availability is LogAvailability.INCOMPLETE:
            warnings.warn(
                f"the exported log for step {self.step_key!r} is incomplete: "
                f"{copy.bytes} bytes were copied before the read budget "
                "expired; the log may have more",
                LogExportIncompleteWarning,
                stacklevel=2,
            )
        return published

    def display_logs(
        self,
        *,
        tail: int | None = 200,
        follow: bool = False,
        timeout: float | None = None,
        poll_interval: float = 5.0,
        max_lines: int = 1000,
    ) -> None:
        """Render this step's log into one bounded live notebook display.

        The soft-IPython viewer: one escaped ``<pre>`` with a
        per-step header and a final stop status, updated at most once per
        second plus a final update, bounded to ``max_lines`` lines (with a
        dropped-count banner). Without IPython a stderr note is written and
        :meth:`print_logs` is used with the same arguments.

        Args:
            tail: initial per-step history; ``None`` reads everything.
            follow: keep blocking until the step is terminal and drained.
            timeout: optional wall-clock budget (following only).
            poll_interval: requested refresh floor.
            max_lines: the bounded buffer size (positive integer).

        Raises:
            ValueError: if ``max_lines`` is not a positive integer.
            TimeoutError: when following exhausts the budget.
            KeyboardInterrupt: propagates; execution is never cancelled.
        """
        from empiroar.workflows.logs import display_logs as notebook_display

        notebook_display(
            [self],
            tail=tail,
            follow=follow,
            timeout=timeout,
            poll_interval=poll_interval,
            max_lines=max_lines,
        )


class ToolRun(Generic[ResultsT]):
    """Inspect a workflow run, monitor its progress, and open its results.

    Users should not need to create ToolRun instances directly. The `submit()` and `run()`
    methods of a tool will return a ToolRun instance. Users can also create a ToolRun instance
    through the session context for an existing run, using `ctx.get_run(run_id)`.

    Additional capabilities:
    - check status: `.get_status()`
    - wait for completion (blocks current process): `.poll_for_completion()`
    - open results: `.get_results()`
    - cancel run: `.cancel()`

    Usage:
        >>> from empiroar.workflows import get_session_context
        >>> ctx = get_session_context()
        >>> run = ctx.get_run("0123abcd" * 4)
        >>> run.poll_for_completion(timeout=3600, poll_interval=5)
        >>> print(run.status.value)
        >>> results = run.get_results()

    Args:
        context: Read-only execution context for the run. Normally supplied
            by the executor or by session run discovery.
        results_factory: Callable that opens results from the output path in
            the run plan, told the run identity to bind onto the reader
            (see :class:`ResultsFactory`). Normally selected by session run
            discovery or by the executor from the run's tool descriptor.
        _completion: Internal observer used for runs started in the
            background. Application code should use the executor's or the
            session's return value instead of setting this parameter.
        _cancellation: Internal cancellation callback attached by every
            public run source; it records the durable request and signals
            a live local coordinator. Application code should use
            :meth:`cancel` instead of setting this parameter.
        _logs: Internal per-view log-reading capability attached by every
            public run source; application code should use the step log
            methods instead of setting this parameter.

    Returns:
        A read-only view of the run.

    Raises:
        RuntimeError: If the context returns a snapshot inconsistent
            with the run plan.
    """

    __slots__ = (
        "_cancellation",
        "_completion",
        "_context",
        "_logs",
        "_results_factory",
        "_snapshot",
    )

    def __init__(
        self,
        *,
        context: ToolRunContext,
        results_factory: ResultsFactory[ResultsT],
        _completion: Future[None] | None = None,
        _cancellation: Callable[[bool], None] | None = None,
        _logs: RunLogAccess | None = None,
    ) -> None:
        """Create a read-only view from an execution context and results factory.

        Application code should normally load a saved run through a
        session (``get_run``/``list_runs``), or use the ``ToolRun`` an
        execution returns.

        Usage:
            ``run = ctx.get_run(run_id)``

        Args:
            context: Read-only context that supplies this run's persisted
                state and plan.
            results_factory: Callable that opens results from the planned
                output path, told the run identity to bind onto the
                opened reader (see :class:`ResultsFactory`).
            _completion: Internal background-completion observer. Leave unset
                in application code.
            _cancellation: Internal cancellation callback. Leave unset in
                application code; every public run source attaches one.
            _logs: Internal log-reading capability this view's steps share.
                Leave unset in application code; every public run source
                attaches one.

        Returns:
            None. The instance is initialized in place.

        Raises:
            OSError: If the latest state cannot be read.
            RuntimeError: If the initial run snapshot is inconsistent.
        """
        self._context = context
        snapshot = context.snapshot()
        _validate_coherent_snapshot(snapshot)
        self._snapshot = snapshot
        self._results_factory = results_factory
        self._completion = _completion
        self._cancellation = _cancellation
        self._logs = _logs

    def refresh(self) -> None:
        """Update this view with the latest saved run and step statuses.

        Usage:
            ``run.refresh()``

        Returns:
            None. Read the updated values from the run's properties.

        Raises:
            OSError: If the state cannot be read.
            RuntimeError: If the refreshed state is inconsistent with the plan.
        """
        snapshot = self._context.snapshot()
        _validate_coherent_snapshot(snapshot)
        self._snapshot = snapshot

    # -- projected plan metadata -------------------------------------------

    @property
    def run_id(self) -> str:
        """The immutable run identity recorded in the plan."""
        return self._snapshot.plan.run_id

    @property
    def tool_name(self) -> str:
        """The immutable tool identity recorded in the plan."""
        return self._snapshot.plan.tool_name

    @property
    def output_path(self) -> str:
        """The shared output location recorded in the plan."""
        return self._snapshot.plan.output_path

    @property
    def provenance(self) -> Mapping[str, JSONValue]:
        """The step-derivation provenance recorded in the plan.

        ``{}`` records raw caller configs; a facade record names the batching
        strategy and its options. The v2 schema persists this as a required
        mapping.
        """
        return self._snapshot.plan.provenance

    @property
    def invoker_type(self) -> str:
        """The backend type recorded in the plan."""
        return self._snapshot.plan.invoker_type

    @property
    def invoker_config(self) -> Mapping[str, JSONValue]:
        """The owned non-secret invoker config recorded in the plan."""
        return self._snapshot.plan.invoker_config

    # -- projected run state ------------------------------------------------

    @property
    def status(self) -> ToolRunStatus:
        """The aggregate run status of the cached snapshot."""
        return self._snapshot.status

    @property
    def steps(self) -> tuple[StepRun, ...]:
        """Read-only step views in deterministic plan order."""
        return tuple(StepRun(step, _logs=self._logs) for step in self._snapshot.steps)

    def get_results(self) -> ResultsT:
        """Open the results at the output path recorded for this run.

        Check ``status`` and the step statuses first if you need to ensure
        the run completed successfully; this method does not wait for
        completion or perform a status check.

        The opened reader carries this run's identity on its input
        reference (``__empiroar_input__``), so chaining it into a
        downstream config records truthful upstream lineage: the
        ``workflow_run_id`` is always this run's id, while the native
        ``run_id`` is attributed only when the plan holds exactly one
        step -- a multi-step run shares one output root across steps,
        so no single native id identifies the reader. Each step's own
        native id stays readable through ``StepRun.tool_config``.

        Usage:
            ``results = run.get_results()``

        Returns:
            The tool-specific results reader, such as ``GwasResults`` or
            ``WgrResults``, bound to this run's identity. Reader-less
            tools return ``None``.

        Raises:
            ValueError: If this is a Convert export run, whose non-ROAR
                artifacts have no typed results reader.
            Exception: If the results reader cannot open the recorded output.
        """
        if _is_convert_export(self._snapshot.plan):
            raise ValueError(
                "Convert export runs have no typed reader; get_results() only "
                "opens ROAR output. Read export artifacts directly from "
                "run.output_path."
            )
        steps = self._snapshot.plan.steps
        # Only a single-step plan can attribute its reader to exactly one
        # native run (the docstring records the multi-step rule); a
        # non-string recorded value is never invented as an identity.
        native = steps[0].tool_config.get("run_id") if len(steps) == 1 else None
        return self._results_factory(
            self.output_path,
            run_id=native if isinstance(native, str) else None,
            workflow_run_id=self.run_id,
        )

    # -- monitoring ---------------------------------------------------------

    def get_status(self) -> dict[str, JSONValue]:
        """Return a fresh JSON-compatible summary of the run's progress.

        Usage:
            ``status = run.get_status()``

        Returns:
            A mapping with ``run_id``, ``tool_name``, aggregate ``status``,
            and a ``step_counts`` mapping containing a count for each step
            status.

        Raises:
            OSError: If the latest state cannot be read.
            RuntimeError: If the refreshed state is inconsistent with the plan.
        """
        self.refresh()
        step_counts: dict[str, JSONValue] = {
            status.value: 0 for status in InvocationStatus
        }
        for step in self._snapshot.steps:
            key = step.status.value
            step_counts[key] = cast(int, step_counts[key]) + 1
        return {
            "run_id": self.run_id,
            "tool_name": self.tool_name,
            "status": self.status.value,
            "step_counts": step_counts,
        }

    def poll_for_completion(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 1.0,
        tail: bool | int = False,
        file: TextIO | None = None,
    ) -> ToolRun[ResultsT]:
        """Wait until the run finishes, or until this wait times out.

        A timeout ends only the wait; it does not cancel or change the run.
        Use ``get_status`` or ``refresh`` when you want progress updates
        without waiting.

        Usage:
            >>> try:
            ...     run.poll_for_completion(timeout=3600, poll_interval=5)
            ... except TimeoutError:
            ...     print(run.get_status())

        Args:
            timeout: Maximum wait in seconds, or ``None`` to wait without a
                deadline. Must be finite and non-negative.
            poll_interval: Seconds between status checks; must be finite and
                greater than zero. Defaults to 1 second.
            tail: console log tailing during the wait. ``False``
                keeps the original observation-only wait; ``True`` tails the
                last 100 lines per step; a positive integer tails exactly N
                lines per step. A bool is checked before an int, so ``True``
                never acts as 1.
            file: output text stream for the tailed log lines; defaults to
                ``sys.stdout``.

        Returns:
            This same ``ToolRun`` after it reaches a terminal status.

        Raises:
            ValueError: If ``timeout``, ``poll_interval`` or ``tail`` is
                invalid.
            TimeoutError: If the run has not completed before the deadline.
            BaseException: The original failure if background coordination
                ended with an exception.
        """
        if timeout is not None:
            timeout = _validate_wait_duration(timeout, name="timeout", positive=False)
        poll_interval = _validate_wait_duration(
            poll_interval, name="poll_interval", positive=True
        )
        tail_lines: int | None = None
        if tail:
            # A bool is checked before an int: True means 100, a positive int
            # overrides it. Zero and negatives are rejected. False means no
            # tailing at all (the original wait below).
            if isinstance(tail, bool):
                tail_lines = 100
            elif isinstance(tail, int) and tail > 0:
                tail_lines = tail
            else:
                raise ValueError(
                    "tail must be False, True, or a positive integer "
                    "number of lines per step"
                )
        deadline: float | None
        if timeout is None:
            deadline = None
        else:
            deadline = _monotonic() + timeout

        if tail_lines is None:
            while True:
                completion = self._completion
                if completion is not None and completion.done():
                    # Surface a settled coordinator outcome immediately so an
                    # exception is never hidden behind a durable-state wait.
                    completion.result()

                # Both local and reopened runs make one coherent
                # refresh-then-project observation per pass.
                self.refresh()
                terminal = self.status in TERMINAL_TOOL_RUN_STATUSES

                if terminal:
                    if completion is None:
                        return self
                    if completion.done():
                        # Completion may have become exceptional since the
                        # first check above. Observe the retained outcome
                        # immediately before every local successful return.
                        completion.result()
                        return self

                wait_seconds = poll_interval
                if deadline is not None:
                    now = _monotonic()
                    if now >= deadline:
                        raise TimeoutError(
                            f"run {self.run_id!r} did not reach a terminal status "
                            f"within {timeout} seconds"
                        )
                    wait_seconds = min(wait_seconds, deadline - now)

                if completion is None:
                    _sleep(wait_seconds)
                    continue
                try:
                    completion.result(timeout=wait_seconds)
                except FutureTimeoutError:
                    # Not settled within this bounded wait; loop and re-observe.
                    continue

        # Tailed waiting: each pass refreshes once (refreshing the shared
        # per-step terminal flags), makes one fair log round across the
        # steps, then checks the completion future; a terminal run drains
        # its remaining log bytes (bounded) before returning or re-raising,
        # so log viewing never masks the execution outcome and interruption
        # never cancels execution.
        viewer = _RunConsoleViewer(self, file=file)

        def terminal_signal() -> bool:
            # The caller-thread loop refreshes once per pass (below); the
            # generator's per-pass signal reads that same snapshot.
            return self.status in TERMINAL_TOOL_RUN_STATUSES or (
                self._completion is not None and self._completion.done()
            )

        stream = viewer.stream(
            terminal=terminal_signal,
            final_reason=lambda _last: "[run] end of log",
            tail=tail_lines,
            follow=True,
            timeout=timeout,
            poll_interval=poll_interval,
        )
        file = viewer.file
        stream_ended = False
        try:
            while True:
                completion = self._completion
                viewer.observe()
                if terminal_signal():
                    # The run is done: the final drain (bounded by the
                    # caller's remaining time) renders the last log bytes
                    # before this method returns or re-raises.
                    if not stream_ended:
                        while True:
                            try:
                                _key, lines = next(stream)
                            except StopIteration:
                                stream_ended = True
                                break
                            except TimeoutError:
                                # A suspended stream may reach its old timeout
                                # check after execution settled. End the drain,
                                # never replace the retained execution outcome.
                                stream_ended = True
                                break
                            viewer.print_batch(lines)
                            if deadline is not None and _monotonic() >= deadline:
                                break
                    if completion is not None:
                        # Mirror the tail=False contract: durable terminal
                        # state is not enough for a locally started run --
                        # the coordinator's future must settle (and surface
                        # its exception, if any) before this wait returns.
                        while True:
                            if completion.done():
                                completion.result()
                                return self
                            wait_seconds = poll_interval
                            if deadline is not None:
                                now = _monotonic()
                                if now >= deadline:
                                    raise TimeoutError(
                                        f"run {self.run_id!r} reached a "
                                        "terminal status but its completion "
                                        f"future did not settle within "
                                        f"{timeout} seconds"
                                    )
                                wait_seconds = min(wait_seconds, deadline - now)
                            try:
                                completion.result(timeout=wait_seconds)
                            except FutureTimeoutError:
                                continue
                    return self
                if not stream_ended:
                    try:
                        _key, lines = next(stream)
                    except StopIteration:
                        stream_ended = True
                    except TimeoutError:
                        stream_ended = True
                        viewer.observe()
                        if terminal_signal():
                            continue
                        print(
                            "timed out waiting for completion; execution continues",
                            file=file,
                            flush=True,
                        )
                        raise TimeoutError(
                            f"run {self.run_id!r} did not reach a terminal "
                            f"status within {timeout} seconds"
                        ) from None
                    else:
                        viewer.print_batch(lines)
                # A read or yielded batch can cross the deadline while execution
                # settles. Refresh before deciding timeout; terminal evidence
                # and a settled local Future take precedence over viewing.
                viewer.observe()
                if terminal_signal():
                    continue
                wait_seconds = poll_interval
                if deadline is not None:
                    now = _monotonic()
                    if now >= deadline:
                        print(
                            "timed out waiting for completion; execution continues",
                            file=file,
                            flush=True,
                        )
                        raise TimeoutError(
                            f"run {self.run_id!r} did not reach a terminal "
                            f"status within {timeout} seconds"
                        )
                    wait_seconds = min(wait_seconds, deadline - now)
                if completion is None:
                    _sleep(wait_seconds)
                    continue
                try:
                    # Wait without raising the coordinator's exception here:
                    # the next pass keeps its outcome and drains before result().
                    completion.exception(timeout=wait_seconds)
                except FutureTimeoutError:
                    continue
        except KeyboardInterrupt:
            print("interrupted; execution continues", file=file, flush=True)
            raise

    # -- cancellation --------------------------------------------------------

    def cancel(self, force: bool = False) -> None:
        """Request cooperative cancellation of this run.

        ``cancel`` is a *request*, never terminal proof: it records the
        request durably on the run's state backend, wakes a live
        coordinator for the run in this process when one is registered,
        and returns as soon as the request and the local signal are set
        -- without waiting for terminal status and without claiming the
        run was cancelled. Observe the outcome through
        :meth:`poll_for_completion` or :meth:`get_status`; a completion
        race may legitimately persist an active step's actual terminal
        evidence instead of a cancelled status. Cancelling a run that is
        already terminal is a no-op that records nothing.

        When no coordinator for the run is registered in this process,
        the durable request is still recorded and a ``RuntimeWarning``
        is emitted: a live coordinator in another process honors it on
        its next control poll, but v1 cannot distinguish that case from
        a coordinator that has died, so the request alone never claims
        the remote work was cancelled.

        Usage:
            ``run.cancel()``
            ``run.cancel(force=True)``

        Args:
            force: Whether to request forced cancellation of active
                work; must be an exact boolean.

        Returns:
            None. The method returns once the request is durably
            recorded and any live local coordinator has been signalled.

        Raises:
            InvalidConfigurationError: If ``force`` is not a boolean, or
                if this view carries no cancellation capability (only
                runs coordinated through a state backend -- never a dry
                run -- can be cancelled).
            OSError: If the refreshed state cannot be read.
            RuntimeError: If the refreshed state is inconsistent with
                the run plan.
        """
        if not isinstance(force, bool):
            raise InvalidConfigurationError("force must be a boolean")
        self.refresh()
        if self.status in TERMINAL_TOOL_RUN_STATUSES:
            # Terminal evidence is authoritative: a request can neither
            # change it nor needs recording.
            emit_debug(
                get_logger(),
                "Request to cancel terminal ignored; run is already in a terminal state",
                extra={"run_id": self.run_id, "status": self.status.value},
            )
            return
        if self._cancellation is None:
            raise InvalidConfigurationError(
                "this run view has no cancellation capability: only runs "
                "coordinated through a state backend can be cancelled"
            )
        self._cancellation(force)

    # -- console viewing -------------------------------------------------------

    def follow_logs(
        self,
        *,
        tail: int | None = None,
        timeout: float | None = None,
        poll_interval: float = 5.0,
    ) -> Iterator[str]:
        """Yield every step's run log lines until the run is terminal and drained.

        The run-level sibling of :meth:`StepRun.follow_logs`: an independent
        iterator of ``[step_key] ``-prefixed lines, fairly interleaved so a
        busy step cannot starve a quiet one. Iteration ends once fresh
        durable state is terminal and the remaining log bytes are drained --
        including anything written between the last yielded line and the
        terminal observation -- with each step's unterminated fragment
        emitted exactly once. A final ``[run] end of log (status ...)`` line
        ends the iterator. A ``timeout`` ends iteration with ``TimeoutError``
        after what was read is yielded; execution is never cancelled or
        changed, and no coordinator future is awaited -- use
        :meth:`poll_for_completion` when a locally started run's completion
        outcome must be observed alongside the logs.

        Disabled or identity-unavailable steps are skipped with one explicit
        notice; retrieval failures similarly retire only the affected step.
        Use the single-step methods when an unavailable log should raise.

        Usage:
            >>> for line in run.follow_logs(tail=100):
            ...     print(line)

        Args:
            tail: optional initial last-N history per step; must be ``None``
                or a positive integer.
            timeout: optional wall-clock seconds for following; must be a
                finite non-negative number when set.
            poll_interval: requested floor between log refreshes.

        Returns:
            An independent line iterator following the run's logs.

        Raises:
            ValueError: if ``tail`` or a duration is invalid.
            TimeoutError: when following exhausts the budget.
        """
        tail = _validate_log_tail(tail)
        if timeout is not None:
            timeout = _validate_wait_duration(timeout, name="timeout", positive=False)
        poll_interval = _validate_wait_duration(
            poll_interval, name="poll_interval", positive=True
        )
        viewer = _RunConsoleViewer(self)

        def terminal() -> bool:
            # The generator evaluates the run-level stop signal once per
            # pass; this refresh-then-project read is that pass's one
            # durable observation.
            viewer.observe()
            return self.status in TERMINAL_TOOL_RUN_STATUSES

        stream = viewer.stream(
            terminal=terminal,
            final_reason=lambda _last: f"[run] end of log (status {self.status.value})",
            tail=tail,
            follow=True,
            timeout=timeout,
            poll_interval=poll_interval,
        )
        for _key, lines in stream:
            yield from lines

    def print_logs(
        self,
        *,
        tail: int | None = None,
        follow: bool = False,
        timeout: float | None = None,
        poll_interval: float = 5.0,
        file: TextIO | None = None,
    ) -> None:
        """Print every step's run log to the console, fairly interleaved.

        Run-level console viewing: each line is emitted with its
        ``[step_key] `` prefix, per-step order is preserved, and the
        round-robin gives every step at most one bounded read per round so a
        busy step cannot starve a quiet one. ``follow=False`` renders the
        snapshots available now and returns; ``follow=True`` keeps rendering
        until the run is terminal and drained, or the optional ``timeout``
        expires (``TimeoutError`` is then raised after what was read is
        flushed; execution is never cancelled).

        Disabled or identity-unavailable steps are skipped with one explicit
        notice; retrieval failures similarly retire only the affected step.
        Use the single-step methods when an unavailable log should raise.

        Usage:
            >>> run.print_logs(tail=200, follow=True, timeout=600)

        Args:
            tail: optional initial last-N history per step; must be ``None``
                or a positive integer.
            follow: whether to keep rendering after the initial history.
            timeout: optional wall-clock viewer budget (following only); a
                finite non-negative number.
            poll_interval: requested floor between log refreshes.
            file: output text stream; defaults to ``sys.stdout``.

        Raises:
            ValueError: if ``tail`` or a duration is invalid.
            TimeoutError: when following exhausts the budget.
        """
        tail = _validate_log_tail(tail)
        if timeout is not None:
            timeout = _validate_wait_duration(timeout, name="timeout", positive=False)
        poll_interval = _validate_wait_duration(
            poll_interval, name="poll_interval", positive=True
        )
        viewer = _RunConsoleViewer(self, file=file)

        def terminal() -> bool:
            # Fresh durable aggregate status: after any step observation the
            # run may have gone terminal; viewing must observe it promptly.
            viewer.observe()
            return self.status in TERMINAL_TOOL_RUN_STATUSES

        stream = viewer.stream(
            terminal=terminal,
            final_reason=lambda _last: f"[run] end of log (status {self.status.value})",
            tail=tail,
            follow=follow,
            timeout=timeout,
            poll_interval=poll_interval,
        )
        for _key, lines in stream:
            viewer.print_batch(lines)

    def download_logs(
        self, directory: str | os.PathLike[str], *, overwrite: bool = False
    ) -> Path:
        """Export every step's log snapshot into one local directory with a
        certifying manifest.

        Layout: ``{encoded_step_key}.log`` per exported step plus
        ``manifest.json`` last. The manifest is the only certification: it
        records each file's bytes, streaming SHA-256, availability and step
        status, and an export is only ever certified once the manifest
        exists -- a failure mid-export leaves no manifest. ``overwrite``
        semantics follow the single-file rule: ``False`` preflights and
        no-clobbers every file, ``True`` de-certifies and replaces.

        Args:
            directory: destination directory; created when missing.
            overwrite: ``True`` replaces an existing export; ``False``
                refuses when any target or a manifest already exists.

        Returns:
            The export directory.

        Raises:
            ValueError: if ``overwrite`` is not a boolean.
            FileExistsError: on a preflight or no-clobber conflict.
            LogExportError: if the destination cannot hard-link.
            LogRetrievalError: on a transport or permission failure.
        """
        if not isinstance(overwrite, bool):
            raise ValueError("overwrite must be a boolean")
        from empiroar.workflows.logs import export_run_logs

        return export_run_logs(
            directory,
            overwrite=overwrite,
            run_id=self.run_id,
            tool_name=self.tool_name,
            steps=self.steps,
        )

    def display_logs(
        self,
        *,
        tail: int | None = 200,
        follow: bool = False,
        timeout: float | None = None,
        poll_interval: float = 5.0,
        max_lines: int = 1000,
    ) -> None:
        """Render every step's log into one bounded live notebook display.

        The shared notebook viewer over all steps: one display area, one
        ``<pre>`` of escaped lines with step prefixes and a per-step header,
        a bounded ``max_lines`` buffer with a dropped-count banner, updated
        at most once per second plus a final update, and a final stop
        status. Without IPython a stderr note is written and
        :meth:`print_logs` is used with the same arguments.

        Disabled and identity-unavailable steps remain visible in the headers,
        but do not prevent readable siblings from being displayed. Explicit
        single-step displays retain actionable unavailable-log errors.

        Args:
            tail: initial per-step history; ``None`` reads everything.
            follow: keep blocking until the run is terminal and drained.
            timeout: optional wall-clock budget (following only).
            poll_interval: requested refresh floor.
            max_lines: the bounded buffer size (positive integer).

        Raises:
            ValueError: if ``max_lines`` is not a positive integer.
            TimeoutError: when following exhausts the budget.
            KeyboardInterrupt: propagates; execution is never cancelled.
        """
        from empiroar.workflows.logs import display_logs as notebook_display

        notebook_display(
            list(self.steps),
            tail=tail,
            follow=follow,
            timeout=timeout,
            poll_interval=poll_interval,
            max_lines=max_lines,
            skip_unavailable=True,
        )


def _run_view_from_context(
    context: ToolRunContext,
    *,
    _cancellation: Callable[[bool], None] | None = None,
) -> ToolRun[Any]:
    """Construct one untyped run view over a loaded context.

    The read model behind selector-less session lookup: the recorded
    ``tool_name`` selects the results factory through the closed
    ``tool_by_name`` lookup and the reader table behind ``open_results``,
    exactly as the removed path-based reopening did. A known identity
    reopens with its bound reader (a reader-less tool's own binding is
    ``None``); an *unknown* identity still constructs a fully inspectable
    view whose ``get_results`` raises ``ValueError`` naming the recorded
    identity, because discovery must not hide a run just because its
    tool is not generated. No recorded locator is ever imported. The
    supplied cancellation callback is attached verbatim so a reopened run
    can request cooperative cancellation exactly like a run an
    execution returned.

    Args:
        context: The read-only context over one published run.
        _cancellation: The private cancellation callback the session
            built over the run's state backend, or ``None`` to construct
            the view with no cancellation capability.

    Returns:
        ``ToolRun[Any]`` -- untyped by design, because the tool identity
        arrives from persisted run state.

    Raises:
        OSError: If the context's latest state cannot be read.
        RuntimeError: If the initial run snapshot is inconsistent.
    """
    tool_name = context.tool_name
    try:
        tool = tool_by_name(tool_name)
    except ValueError:
        # Unknown recorded identity: the view stays inspectable (status,
        # steps, plan metadata, polling) and only results opening fails,
        # so one drifted or foreign run cannot break discovery.
        def unknown_results(
            output_path: str,
            /,
            *,
            run_id: str | None,
            workflow_run_id: str | None,
        ) -> Any:
            raise ValueError(
                f"no generated tool is registered for recorded tool_name {tool_name!r}"
            )

        return ToolRun(
            context=context,
            results_factory=unknown_results,
            _cancellation=_cancellation,
            _logs=RunLogAccess(context),
        )

    def open(
        output_path: str,
        /,
        *,
        run_id: str | None,
        workflow_run_id: str | None,
    ) -> Any:
        # The reader is a property of the recorded tool identity, never
        # of the caller: the closure delegates to the closed
        # name-to-reader table, which returns None for reader-less
        # tools -- their own R binding. The identity keywords bind the
        # run the reader was opened from, so a chained downstream
        # config records truthful upstream lineage.
        return open_results(
            tool, output_path, run_id=run_id, workflow_run_id=workflow_run_id
        )

    return ToolRun(
        context=context,
        results_factory=open,
        _cancellation=_cancellation,
        _logs=RunLogAccess(context),
    )


class RunGroup(Sequence[ToolRun[ResultsT]], Generic[ResultsT]):
    """One eager, immutable snapshot of the runs published on one backend.

    A group is a :class:`ToolRun` sequence in the backend's own discovery
    order -- deliberately not sorted or otherwise promised -- over exactly
    the run IDs one discovery observed. Membership never changes:
    :meth:`filter` and :meth:`for_tool` build new groups from the cached
    snapshots, and :meth:`refresh` reloads the same run IDs through the
    retained private loader. Discovering runs published later always
    requires a fresh ``SessionContext.list_runs`` call, never a refresh.

    Usage:
        >>> group = ctx.list_runs()
        >>> succeeded = group.filter(status=ToolRunStatus.SUCCEEDED)
        >>> run = succeeded.get(run_id)

    Args:
        runs: The eagerly loaded run views, in backend discovery order.
        loader: Private callable that reloads run views by ID for
            :meth:`refresh`. Callers normally receive a group from
            ``SessionContext.list_runs`` rather than constructing one
            directly.
    """

    __slots__ = ("_runs", "_loader")

    def __init__(
        self,
        *,
        runs: Sequence[ToolRun[ResultsT]],
        loader: Callable[[tuple[str, ...]], tuple[ToolRun[ResultsT], ...]],
    ) -> None:
        """Store the eager run tuple and the refresh loader verbatim.

        Args:
            runs: The group's members, frozen into a tuple in the given
                (backend discovery) order.
            loader: The retained reload callable used by :meth:`refresh`;
                it receives exactly the group's run IDs and must reload
                those IDs (never discover new ones).
        """
        self._runs = tuple(runs)
        self._loader = loader

    @overload
    def __getitem__(self, index: int) -> ToolRun[ResultsT]: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[ToolRun[ResultsT], ...]: ...

    def __getitem__(
        self, index: int | slice
    ) -> ToolRun[ResultsT] | tuple[ToolRun[ResultsT], ...]:
        """Project the backing tuple's element or slice.

        Args:
            index: The integer position or slice to project.

        Returns:
            One run view, or a plain tuple of views for a slice.
        """
        return self._runs[index]

    def __len__(self) -> int:
        """Return the number of runs in this snapshot."""
        return len(self._runs)

    @overload
    def for_tool(self, tool: str) -> RunGroup[Any]: ...

    @overload
    def for_tool(self, tool: ToolHandle[Any, Any, T]) -> RunGroup[T]: ...

    def for_tool(self, tool: str | ToolHandle[Any, Any, Any]) -> RunGroup[Any]:
        """Return a new group holding this group's runs of one tool.

        The selector's identity is compared against each member's recorded
        ``tool_name`` over the cached snapshots; runs of every other tool
        are dropped, never reordered. A string selector matches by name and
        stays untyped; a :class:`~empiroar.workflows.tools.registry.ToolHandle`
        selects by its own tool's identity and preserves that handle's
        results type.

        Usage:
            ``gwas_runs = group.for_tool(ctx.tools.gwas)``

        Args:
            tool: The tool name to select by, or a session handle whose
                tool identity selects the runs.

        Returns:
            A new group over the selected runs; empty when no run records
            that identity. This group is unchanged.
        """
        if isinstance(tool, str):
            tool_name = tool
        else:
            tool_name = tool.tool.name
        selected = tuple(run for run in self._runs if run.tool_name == tool_name)
        return RunGroup(runs=selected, loader=self._loader)

    def filter(self, *, status: ToolRunStatus) -> RunGroup[ResultsT]:
        """Return a new group holding the runs at one aggregate status.

        The selection reads each member's cached snapshot, never the
        backing state, so filtering is stable and side-effect free. The
        result keeps this group's element type.

        Usage:
            ``succeeded = group.filter(status=ToolRunStatus.SUCCEEDED)``

        Args:
            status: The aggregate run status to keep.

        Returns:
            A new group over the matching runs. This group is unchanged.
        """
        selected = tuple(run for run in self._runs if run.status is status)
        return RunGroup(runs=selected, loader=self._loader)

    def get(self, run_id: str) -> ToolRun[ResultsT]:
        """Return this group's member with the given run identity.

        Usage:
            ``run = group.get(run_id)``

        Args:
            run_id: The run identity to address.

        Returns:
            The unique member recording that identity.

        Raises:
            KeyError: If no member of this snapshot records ``run_id`` --
                including a filtered-out run or one published after the
                snapshot was taken.
        """
        for run in self._runs:
            if run.run_id == run_id:
                return run
        raise KeyError(run_id)

    def refresh(self) -> RunGroup[ResultsT]:
        """Return a new group with the same run IDs reloaded from state.

        Each member is rebuilt through the retained private loader, so the
        refreshed group observes state written since this snapshot --
        including a run that a writing process has driven to a terminal
        status -- while its membership is exactly this group's run IDs:
        no newly published run is discovered (call
        ``SessionContext.list_runs`` for a new discovery snapshot), the
        original group is never mutated, and no ordering is changed.

        Usage:
            ``current = group.refresh()``

        Returns:
            A new group over freshly loaded views of the same membership.

        Raises:
            OSError: If any member's latest state cannot be read.
            RuntimeError: If any member's reloaded state is corrupt or
                incoherent -- refresh reloads exact membership, so a run
                that became corrupt fails loudly instead of being dropped
                silently.
        """
        run_ids = tuple(run.run_id for run in self._runs)
        return RunGroup(runs=self._loader(run_ids), loader=self._loader)
