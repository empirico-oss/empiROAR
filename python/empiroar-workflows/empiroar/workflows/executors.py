"""Generic tool-agnostic coordination: the internal ``_Executor``.

``executors`` is the tool-agnostic coordinator at the top of the workflows
package. One
:class:`_Executor` composes an invoker and a reusable run-state backend and
runs *any* generated empiroar tool config: the tool identity, output
location, CLI tokens, and results reader all travel with the config itself
through the generated ``Config.tool()`` descriptor, so there is no per-tool
spec, factory, or command renderer here. The class is private and has no
factory here: :mod:`empiroar.workflows.session` is the only composer,
building one fresh coordinator per ``run``/``submit`` call from the
resolved invoker -- per-call, tool default, session default, or the lazy
local :class:`~empiroar.workflows.invokers.local.subprocess.SubprocessInvoker`
fallback -- and the caller's
:class:`~empiroar.workflows.state.RunStateBackend`, whose durable
:class:`~empiroar.workflows.state.JsonRunStateBackend` default the
session layer selects when the caller passes none.

Input contract: ``execute`` and
``start`` accept one bare generated config, one homogeneous sequence of
generated configs, or one facade-produced
:class:`~empiroar.workflows.batching.Steps` collection. A bare config is
normalized to a one-element run; every config in a sequence becomes its own
independently scheduled step under the positional index key
``{tool}-{index:05d}``; a facade's ``Steps`` keeps its own human-readable
batcher keys and its owned provenance record. One call accepts exactly one
config *type* (mixed lists are rejected at runtime even where a type checker
infers a union reader) and every step must write the one shared output path
the run records; the typed reader is a property of the tool, resolved
through :func:`empiroar.results.open_results`, so a run of convert configs
returns ``ToolRun[RoarDataset]``, a run of reader-less configs returns
``ToolRun[None]``, and each command is exactly
``(invoker.executable, *config.to_cli_tokens())``.

The coordinator owns the shared algorithm: complete preflight before any side
effect, one
:class:`ToolExecutionStateRecorder` as the only mutable-state seam with its
read-only :class:`ToolRunContext` handed to scheduling and progress
surfaces, and a single coordinator loop that fills slots in deterministic
plan order, polls each owned handle about once per second, synchronously
persists submitted and terminal transitions (acquiring the running
transition only on the first backend observation of running evidence, so
queued remote jobs stay submitted until their backend reports running), and
keeps submitting independent work after ordinary failures. The poll
frequency is the per-call ``poll_interval_seconds`` keyword, defaulting to
the module constant ``_POLL_INTERVAL_SECONDS``. Each private
coordinator is single-use, so preparation runs synchronously without a
coordinator-local lock; cross-call safety belongs to the backend's atomic
run reservation and the session's defaults lock. Ordinary native failures
-- nonzero exits, terminating signals, and
``OSError`` spawning failures -- become terminal failed steps that
``execute`` returns as a failed :class:`~empiroar.workflows.runs.ToolRun`;
poll, result, and persistence failures are infrastructure errors that
cancel and reap every owned handle before raising. A first
``KeyboardInterrupt`` stops new submissions, marks unsubmitted work
cancelled, and gracefully cancels active handles; a second interrupt
escalates immediately to forced cancellation, and a child that won the race
keeps its actual terminal evidence. Printed progress and summary lines
attribute the prepared context's tool name and run id, never
executor-instance state.

Preflight order (all synchronous and before any durable or backend side
effect): tuple-ize the input (a ``Steps`` passes through with
its validated keys; a string or bytes value is rejected rather than
exploded into characters; any other non-sequence is one bare config),
reject empty input, reject mixed exact config types, resolve
``type(first).tool()``, require every step's ``tool.output_path(config)``
to equal the first, validate ``max_concurrency``/``dry_run`` and the
``poll_interval_seconds`` pacing, read the
invoker's ``executable`` and ``to_config()``, assemble the validated
``Steps`` (raw input gets index keys and ``{}`` provenance through
``Steps.from_raw``), validate the complete plan, and only then initialize
state -- a dry run bypasses the configured backend entirely and assembles
an unregistered in-memory repository, while a non-dry run asks the
configured backend to reserve the generated run ID and initialize exactly
one fresh repository before any submission can happen. No per-tool
validation is retained as hidden special cases: every complete config
schema is assumed safe for multi-step runs into one output (the removed
GWAS secondary-output restriction is the documented example), and a config
shape without a typed reader (a convert export) executes fine while its
``get_results`` raises before opening the inapplicable ``RoarDataset`` reader
-- a documented limitation rather than a preflight rejection.

Reopening belongs to the session rather than the coordinator:
:meth:`~empiroar.workflows.session.SessionContext.get_run` uses the shared
module-level :func:`_lookup_run` path for typed handle selectors, while its
untyped lookup and ``list_runs`` resolve the recorded identity through
:func:`~empiroar.core.tool_by_name` and ``open_results`` (see
:mod:`empiroar.workflows.runs`). No lookup constructs or retains an
``_Executor``.

:meth:`_Executor.start` offers the same preflight and run-state
initialization synchronously in the caller thread, then transfers
coordination of that one run to a single dedicated, explicitly non-daemon
thread and immediately returns an inspectable
:class:`~empiroar.workflows.runs.ToolRun`. The returned run carries a
private in-process completion future and the private cancellation
callback -- never a repository, recorder, invoker, or thread -- so a
waiter observes the
exact ``BaseException`` a failed background coordinator caught through
``ToolRun.poll_for_completion``. Normal interpreter shutdown waits for
the non-daemon coordinator; there is no daemon, detach, resume, or
process-restart survival. Synchronous :meth:`execute` deliberately keeps
coordination in the caller thread so its existing first/second
``KeyboardInterrupt`` cancellation escalation is unchanged; post-start
invoker coordination for a started run is single-thread-owned, while all
planning, validation, and command construction complete synchronously
before the thread is created.

Cooperative cancellation: each coordination registers one process-local
controller -- keyed by backend location plus run ID, after state
initialization and before any coordination or thread exposure, and
released in a ``finally`` over every outcome -- so ``ToolRun.cancel`` can
wake a live coordinator in this process promptly. The scheduler loop
merges that local signal with the backend's durable cancellation request
at the top of every pass and again after each active poll pass; on a
request it reuses the interrupt shutdown flow -- queued steps are marked
cancelled in place and active handles go through the same graceful/forced
cancel-and-record evidence path, never marked cancelled before their
invoker reports terminal evidence -- without adding any status edge. A
request written from another process is honored on that coordinator's
next control poll; a cancel that finds no live controller in this process
persists the request and warns, because v1 cannot distinguish a live
remote coordinator from a dead one and never claims the remote work was
cancelled.

This module is tool- and backend-neutral: it imports no concrete execution
backend's request machinery -- backends stay behind the
:class:`~empiroar.workflows.invokers.interfaces.Invoker` protocol, the local
default being constructed only by the session layer's lazy fallback -- and
it imports
no generated config class, reading the tool surface structurally through
``type(config).tool()``, ``to_cli_tokens()``, and ``to_dict()``. Pacing
clocks are module-level ``_sleep``/``_monotonic`` callables tests replace
without waiting. One coordinator instance serves one call: the steps travel
as arguments rather than constructor state, and a wrong input value fails at
the very start of preparation, before any backend reservation or filesystem
mutation.

Observability: the executor emits two ``logging`` INFO records through its
module logger (``empiroar.workflows.executors``). ``event="tool_execution_started"``
fires after :func:`create_tool_execution_state` initializes the run and
immediately before :meth:`_coordinate` runs, carrying ``tool_name``,
``run_id``, and the planned ``step_count``; ``event="invocation_submitted"``
fires only after :meth:`~empiroar.workflows.invokers.interfaces.Invoker.submit` returns
a handle for one step, carrying ``run_id``, ``step_key``, ``invoker_type``,
and the handle's ``backend_id``/``process_id`` evidence. Neither record
carries argv, environment, or config material. At DEBUG, an
``invocation_started`` record repeats the process identity, each
``invocation_polled`` record reports the backend status observed by the
coordinator, and ``invocation_exited`` reports the terminal exit code or
signal before state persistence. A third record appears only from
background coordination: ``event="tool_execution_failed"`` fires once at
ERROR when the coordinator catches an escaped ``BaseException``, carrying
only ``tool_name``, ``run_id``, ``exception_type``, and the exception's own
traceback, never argv, environment, config, or command content. It is
emitted best-effort strictly after the failure has been recorded on the
run's private completion future, so a logging defect can never replace the
coordinator's own exception. Emission is best-effort: an ordinary
``Exception`` raised by a caller-installed handler, filter, or
``LogRecordFactory`` is swallowed without altering execution, ownership, or
persisted state; ``KeyboardInterrupt`` still propagates to the executor's
interrupt shutdown paths.
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
import time
import uuid
import warnings
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Final, Generic, Hashable, TypeVar, cast

from empiroar.core import Tool
from empiroar.core.logs import get_logger
from empiroar.results import (
    LogRetrievalError,
    RunLogLocation,
    RunLogReader,
    open_results,
)

from empiroar.workflows.logs import RunLogAccess, emit_debug, emit_info
from empiroar.workflows._validation import (
    _require_invoker_surface,
    _require_state_backend_surface,
)
from empiroar.workflows.batching import Steps
from empiroar.workflows.context import (
    ToolRunContext,
    ToolExecutionStateRecorder,
    create_dry_run_execution_state,
    create_tool_execution_state,
    load_tool_execution_context,
)
from empiroar.workflows.exceptions import (
    InternalError,
    InvalidConfigurationError,
    InvalidToolExecutionPlanError,
)
from empiroar.workflows.invokers.interfaces import InvocationHandle, Invoker
from empiroar.workflows.model import (
    CancellationRequest,
    InvocationContext,
    InvocationError,
    InvocationResult,
    InvocationStatus,
    JSONValue,
    PlannedStep,
    StepSnapshot,
    TERMINAL_INVOCATION_STATUSES,
    ToolCommand,
    ToolExecutionPlan,
    validate_execution_plan,
    validate_run_id,
)
from empiroar.workflows.runs import ResultsFactory, ToolRun
from empiroar.workflows.state import (
    JsonRunStateBackend,
    RunStateBackend,
)

if TYPE_CHECKING:
    # ``ToolConfig`` is the generated stub-only protocol describing the
    # config surface the executor accepts; it has no runtime counterpart
    # (the runtime contract is the structural ``tool()``/``to_cli_tokens()``
    # /``to_dict()`` members validated during preflight).
    from empiroar.core._empiroar import ToolConfig

    from empiroar.workflows.invokers.gcp.instance_selector import ResolvedInstance
    from empiroar.workflows.invokers.gcp.placement import PlacementStrategy
    from empiroar.workflows.specs import ToolHandleSteps

#: Results-reader type parameter solved from the input config's own
#: ``tool()`` descriptor: a run of ``GwasConfig`` returns ``ToolRun[GwasResults]``
#: and a run of the reader-less ``PcaConfig`` returns ``ToolRun[None]``.
R = TypeVar("R")

#: Local scheduling accepts at most this many concurrent invocations. The
#: bound exists so an accidental huge value becomes a loud planning error
#: instead of an accidental process storm.
_MAX_CONCURRENCY_CEILING: Final[int] = 128

#: Seconds between coordinator poll passes while work remains active.
#: This is the default; each ``execute``/``start`` call may override it
#: through the ``poll_interval_seconds`` keyword.
_POLL_INTERVAL_SECONDS: Final[float] = 5.0

#: Slice bound for the controller's wakeable between-pass wait. The wait
#: paces through the module ``_sleep`` seam in slices of this length and
#: checks the controller's signal between slices, so a local cancellation
#: is honored within one slice without replacing the test-facing pacing
#: clock with a blocking ``Event.wait`` call (tests replace ``_sleep`` to
#: keep coordination fast, and a blocking event wait would both stall
#: those tests for real poll intervals and bypass the pacing they
#: observe).
_WAKE_SLICE_SECONDS: Final[float] = 0.05

#: Seconds between progress summaries while work remains.
_PROGRESS_INTERVAL_SECONDS: Final[float] = 60.0

# Clocks are module callables so tests replace them without waiting; the
# production values are plain ``time`` functions.
_sleep = time.sleep
_monotonic = time.monotonic

_logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class _PreparedToolExecution(Generic[R]):
    """One fully prepared, not-yet-coordinated tool execution.

    Everything here exists only after the complete synchronous preflight
    succeeded, including repository initialization; nothing here makes
    scheduling or backend calls. Exactly one of :meth:`_Executor.execute` or
    :meth:`_Executor.start` consumes this value: the former coordinates over
    it in the caller thread, while the latter transfers it to one dedicated
    non-daemon coordinator thread. The session creates a fresh coordinator
    for each call, so preparation needs no instance-reuse synchronization.
    """

    context: ToolRunContext
    recorder: ToolExecutionStateRecorder
    max_concurrency: int
    print_progress: bool
    poll_interval_seconds: float
    results_factory: ResultsFactory[R]


class _CancellationMonitoringFailure(Exception):
    """A cancellation request or terminal-evidence read failed."""


class _CancellationRecorderFailure(Exception):
    """Terminal cancellation evidence could not be persisted."""


# ---------------------------------------------------------------------------
# Cooperative cancellation: live-controller registry and run callbacks
# ---------------------------------------------------------------------------


class _RunController:
    """Process-local wake-up and force signal for one live coordination.

    A controller exists only while one executor coordinates one run in
    this process: the coordinator registers it after state initialization
    and unregisters it in a ``finally`` over every coordination outcome,
    so a registered controller is exactly this process's proof that a
    coordinator for that run is live *here*. ``ToolRun.cancel`` signals
    it for a prompt in-process wake; the backend's durable cancellation
    request is what a coordinator in another process observes.

    The controller owns no executor, recorder, repository, or handle --
    it is a pure control channel, so a signal alone can never drive a
    state transition; only the coordinator that observes it may write
    terminal step evidence.
    """

    __slots__ = ("_force", "_requested_at", "_signal")

    def __init__(self) -> None:
        self._signal = threading.Event()
        self._force = False
        self._requested_at: datetime | None = None

    def signal(self, *, force: bool) -> None:
        """Record one local cancellation signal, escalating force monotonically.

        Args:
            force: Whether the requester asked for forced cancellation; a
                recorded ``True`` is never weakened by a later ``False``.
        """
        if force:
            self._force = True
        if self._requested_at is None:
            self._requested_at = datetime.now(timezone.utc)
        self._signal.set()

    def local_request(self) -> CancellationRequest | None:
        """Return the local signal as a request, or ``None`` when not signalled.

        The merged control check prefers a durable record's timestamp;
        this synthesized value stands in only when no durable request
        has been observed yet, so its timestamp is the controller's own
        first-signal time.
        """
        if not self._signal.is_set():
            return None
        requested_at = self._requested_at
        if requested_at is None:  # defensive: signal() stamps before setting
            requested_at = datetime.now(timezone.utc)
        return CancellationRequest(requested_at=requested_at, force=self._force)

    def wait(self, seconds: float) -> None:
        """Wait up to ``seconds``, ending early once locally signalled.

        The wait is paced in bounded slices through the module ``_sleep``
        seam rather than one ``Event.wait`` call: that clock is the
        established seam tests replace to keep coordination fast, and
        slicing it keeps the seam intact while a local cancellation is
        still honored within one slice.
        """
        remaining = seconds
        while remaining > 0.0 and not self._signal.is_set():
            paced = min(_WAKE_SLICE_SECONDS, remaining)
            _sleep(paced)
            remaining -= paced


def _backend_location_key(state_backend: RunStateBackend) -> Hashable:
    """Return one stable process-local identity for a backend's location.

    A durable JSON backend's normalized ``state_dir`` *is* its location:
    two separately constructed backends over one root address one store,
    so a coordinator and a canceller find each other even when they hold
    different backend objects. In-memory and custom backends have no
    location identity beyond the instance, so object identity keys them.
    """
    if isinstance(state_backend, JsonRunStateBackend):
        return state_backend.state_dir
    return id(state_backend)


class _LiveControllerRegistry:
    """Process-global registry of this process's live run coordinators.

    Keyed by backend location plus run ID. Within one process a run ID
    can be coordinated at most once -- backend reservation is exclusive
    -- so an overwrite, should an earlier coordination somehow have
    failed to unregister, is always the newer live coordination. The lock
    is held only for dict operations, never across backend or invoker
    calls.
    """

    __slots__ = ("_controllers", "_lock")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._controllers: dict[tuple[Hashable, str], _RunController] = {}

    def register(self, state_backend: RunStateBackend, run_id: str) -> _RunController:
        """Register one fresh controller for a run about to be coordinated.

        Args:
            state_backend: The backend the run initialized state
                through; its location plus ``run_id`` is the key.
            run_id: The run identity about to be coordinated.

        Returns:
            The controller the coordinator waits on and cancellers
            signal.
        """
        controller = _RunController()
        with self._lock:
            self._controllers[(_backend_location_key(state_backend), run_id)] = (
                controller
            )
        return controller

    def unregister(self, state_backend: RunStateBackend, run_id: str) -> None:
        """Remove one run's controller; an absent entry is ignored.

        Args:
            state_backend: The backend whose location keyed the entry.
            run_id: The run identity whose controller is released.
        """
        with self._lock:
            self._controllers.pop((_backend_location_key(state_backend), run_id), None)

    def find(
        self, state_backend: RunStateBackend, run_id: str
    ) -> _RunController | None:
        """Return the live controller for one run, if one is registered.

        Args:
            state_backend: The backend whose location keyed the entry.
            run_id: The run identity to look up.

        Returns:
            The live controller, or ``None`` when no coordinator for the
            run is registered in this process.
        """
        with self._lock:
            return self._controllers.get((_backend_location_key(state_backend), run_id))


#: The process-global registry of this process's live coordinators.
_LIVE_CONTROLLERS = _LiveControllerRegistry()


def _find_live_controller(
    state_backend: RunStateBackend, run_id: str
) -> _RunController | None:
    """Look up the live controller for one run on one backend, if any.

    Module-level rather than an inline registry call so the lookup is one
    named seam: the cross-process cancellation test disables it to
    simulate a canceller in another process, the one case whose
    observable behavior (a persisted request plus the honest orphan
    warning) cannot be produced through the public surface in-process.

    Args:
        state_backend: The backend whose location keys the registry entry.
        run_id: The run identity to look up.

    Returns:
        The live controller, or ``None`` when no coordinator for the run
        is registered in this process.
    """
    return _LIVE_CONTROLLERS.find(state_backend, run_id)


def _cancellation_callback(
    state_backend: RunStateBackend, run_id: str
) -> Callable[[bool], None]:
    """Build the private cancellation callable one ``ToolRun`` carries.

    The callable is the entire client side of cooperative cancellation:
    it durably records the request first -- the durable record is what a
    coordinator in any process observes -- then signals a matching live
    controller in this process for a prompt wake, and returns without
    waiting for terminal status. It never claims the run was cancelled:
    when no controller is registered in this process the request is still
    persisted and may be honored by a coordinator elsewhere, which v1
    cannot distinguish from a dead coordinator, so the callable warns and
    returns rather than raising after the successful persist or
    over-claiming.

    Args:
        state_backend: The backend the run's state is published on; the
            request is recorded here and the live-controller lookup is
            keyed by this backend's location.
        run_id: The run identity the request targets.

    Returns:
        A callable taking the exact-boolean ``force`` flag, performing
        the durable request and then the local signal or warning.
    """

    def request_cancellation(force: bool) -> None:
        state_backend.request_cancel(run_id, force=force)
        controller = _find_live_controller(state_backend, run_id)
        if controller is None:
            warnings.warn(
                f"no coordinator for run {run_id!r} is registered in this "
                "process; the cancellation request was durably recorded "
                "and is honored only by a coordinator that observes it, "
                "which v1 cannot distinguish from a dead coordinator",
                RuntimeWarning,
                stacklevel=3,
            )
            return
        controller.signal(force=force)

    return request_cancellation


def _validate_max_concurrency(value: object) -> int:
    """Require an exact positive integer below the local scheduling ceiling."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidConfigurationError("max_concurrency must be a positive integer")
    if value <= 0:
        raise InvalidConfigurationError("max_concurrency must be a positive integer")
    if value > _MAX_CONCURRENCY_CEILING:
        raise InvalidConfigurationError(
            f"max_concurrency {value} exceeds the local scheduling ceiling "
            f"of {_MAX_CONCURRENCY_CEILING}"
        )
    return value


def _validate_poll_interval(value: object) -> float:
    """Require a finite positive real number of seconds between poll passes.

    An ``int`` is accepted and normalized to ``float`` so both
    ``poll_interval_seconds=10`` and ``poll_interval_seconds=10.0`` pace
    identically. A boolean is rejected explicitly (it is an ``int``
    subclass but never a duration), and zero, negatives, ``nan``, and
    infinities are rejected rather than stalling or spinning the
    coordinator loop.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidConfigurationError(
            "poll_interval_seconds must be a positive number of seconds"
        )
    interval = float(value)
    if not math.isfinite(interval) or interval <= 0.0:
        raise InvalidConfigurationError(
            "poll_interval_seconds must be a positive number of seconds"
        )
    return interval


def _validate_dry_run(value: object) -> bool:
    """Require an exact boolean for the execution-controlling dry-run flag."""
    if not isinstance(value, bool):
        raise InvalidConfigurationError("dry_run must be a boolean")
    return value


def _spawn_failure_result(error: OSError) -> InvocationResult:
    """Translate one ordinary per-step startup ``OSError`` into failed evidence."""
    return InvocationResult(
        status=InvocationStatus.FAILED,
        exit_code=None,
        termination_signal=None,
        error=InvocationError(
            type_name=type(error).__name__,
            message=str(error),
            errno=getattr(error, "errno", None),
        ),
    )


def _get_run_id() -> str:
    """Return a new run ID."""
    return uuid.uuid4().hex


def _tupleize_steps(steps: ToolHandleSteps[Any, Any]) -> tuple[Any, ...]:
    """Tuple-ize one accepted steps input into its ordered config sequence.

    A facade's :class:`~empiroar.workflows.batching.Steps` value exposes its
    owned configs; any other ordered sequence (never a string or bytes
    value, which is a character sequence rather than a config sequence) is
    copied into a tuple; every other value is exactly one bare config.
    This is the boundary that never misreads a bare config as a sequence of
    its fields.
    """
    if isinstance(steps, Steps):
        return steps.configs
    if isinstance(steps, (str, bytes)):
        raise InvalidConfigurationError(
            "steps must be a generated tool config, a sequence of them, or a "
            f"Steps collection; got a {type(steps).__name__} value"
        )
    if isinstance(steps, Sequence):
        return tuple(steps)
    return (steps,)


def _resolve_tool(configs: tuple[Any, ...]) -> Tool[Any, Any]:
    """Resolve the input's tool descriptor from its first config's class.

    The generated ``Config.tool()`` classmethod is the whole tool surface:
    it carries the name, config type, output-path reader, and (through
    :func:`empiroar.results.open_results`) the typed results binding. A
    value that is not a generated empiroar tool config -- or whose ``tool``
    does not return a ``Tool`` descriptor -- is rejected here with the
    offending type named, before any output, command, or state work.
    """
    first = configs[0]
    tool_method = getattr(type(first), "tool", None)
    if not callable(tool_method):
        raise InvalidConfigurationError(
            "steps must be generated empiroar tool configs; the first entry "
            f"has type {type(first).__name__!r} with no tool() classmethod"
        )
    tool = tool_method()
    if not isinstance(tool, Tool):
        raise InvalidConfigurationError(
            "steps must be generated empiroar tool configs; the first "
            f"entry's tool() returned {type(tool).__name__!r}, not an "
            "empiroar.core.Tool descriptor"
        )
    return tool


def _reject_mixed_exact_types(configs: tuple[Any, ...]) -> None:
    """Require every config in one run to share one exact config type."""
    first_type = type(configs[0])
    for position, config in enumerate(configs[1:], start=1):
        if type(config) is not first_type:
            raise InvalidConfigurationError(
                f"steps must share one exact config type; the entry at "
                f"position {position} is {type(config).__name__!r} after "
                f"{first_type.__name__!r}"
            )


def _shared_output_path(tool: Tool[Any, Any], configs: tuple[Any, ...]) -> str:
    """Require every step to write the one shared output path.

    The first config's output location is the run's recorded output; any
    later config writing elsewhere would split the run across readers, so
    the whole call is rejected before any command, state, or submission
    exists.
    """
    output_path = tool.output_path(configs[0])
    for position, config in enumerate(configs[1:], start=1):
        other = tool.output_path(config)
        if other != output_path:
            raise InvalidConfigurationError(
                f"every step in one run must write the same output path; the "
                f"entry at position {position} writes {other!r}, not "
                f"{output_path!r}"
            )
    return output_path


def _results_factory_for(tool: Tool[Any, R]) -> ResultsFactory[R]:
    """Bind one tool's typed reader into a :class:`ToolRun` results factory.

    ``open_results`` resolves the reader from the closed name-to-reader
    table at call time -- reader-less tools yield ``None``, which is their
    own ``R`` binding -- so the closure is always constructible during
    preflight and the (alignment-tested) table is the single reader
    authority for execution and session-based lookup alike. The identity
    keywords pass straight through, so a reader opened through this
    factory reports the run it came from on ``__empiroar_input__`` and
    a downstream config records truthful upstream lineage.
    """

    def open(
        output_path: str,
        /,
        *,
        run_id: str | None,
        workflow_run_id: str | None,
    ) -> R:
        return open_results(
            tool, output_path, run_id=run_id, workflow_run_id=workflow_run_id
        )

    return open


def _lookup_run(
    state_backend: RunStateBackend,
    run_id: str,
    tool: Tool[Any, R],
) -> ToolRun[R]:
    """Return one read-only typed view of a published run over a backend.

    This module-level helper is the authoritative typed path used by
    :meth:`~empiroar.workflows.session.SessionContext.get_run`. A lookup is
    read-only and never submits, so it must not construct an
    :class:`_Executor` or require an invoker; preserving that separation is
    what keeps session lookup usable on a machine without the ``empiroar``
    binary. Both the run id and the supplied tool descriptor are validated
    before the backend is consulted, and the recorded tool identity must
    match the descriptor exactly.

    Args:
        state_backend: The reusable backend that owns the run's
            publication.
        run_id: The run identity to look up; must be exactly 32 lowercase
            hexadecimal characters.
        tool: The tool descriptor carrying the results type the returned
            view's ``get_results`` opens.

    Returns:
        ``ToolRun[R]`` over the backend's reader facade, resolving
        results through the supplied tool's reader binding.

    Raises:
        InvalidConfigurationError: If ``run_id`` is not a well-formed
            executor run ID.
        TypeError: If ``tool`` is not an empiroar ``Tool`` descriptor.
        FileNotFoundError: If no state is recorded for a well-formed ID.
        ValueError: If the recorded ``tool_name`` does not equal the
            supplied tool's identity.
        RuntimeError: If the published state is corrupt or incoherent.
    """
    run_id = validate_run_id(run_id)
    if not isinstance(tool, Tool):
        raise TypeError(
            f"tool must be an empiroar.core.Tool descriptor, got "
            f"{type(tool).__name__!r}"
        )
    context = load_tool_execution_context(state_backend=state_backend, run_id=run_id)
    if context.tool_name != tool.name:
        raise ValueError(
            f"run {run_id!r} records tool_name {context.tool_name!r}, not this "
            f"tool's {tool.name!r}"
        )
    # The persisted tool identity matches the supplied descriptor exactly, so
    # the tool-bound reader can be selected and the concrete
    # return type is provable; no completion observer is attached
    # because lookup never coordinates and never resumes execution. The
    # backend cancellation callback is attached so a reopened run can
    # still request cooperative cancellation: it records a durable
    # request and, if a coordinator for the run is live in this process,
    # wakes it -- never a repository, recorder, or handle.
    return ToolRun(
        context=context,
        results_factory=_results_factory_for(tool),
        _cancellation=_cancellation_callback(state_backend, run_id),
        _logs=RunLogAccess(context),
    )


def _probe_log_identity(location: RunLogLocation) -> bool:
    """Whether any log objects already exist for one resolved location.

    The pre-reservation existence check: a caller-supplied
    explicit id whose final log or parts already exist is a collision. Cloud
    identities probe the dedicated bounded logs store (one final head plus
    one parts listing); local identities stat the final file, mirroring the
    writer's direct-write layout. A transport or permission failure surfaces
    as :class:`~empiroar.results.exceptions.LogRetrievalError`, so an
    identity that cannot be verified blocks submission instead of silently
    passing -- the documented best-effort reservation race stays (no atomic
    cross-process claim exists).

    Args:
        location: the resolved location whose final URI is probed.

    Returns:
        ``True`` when a final log or any part already exists.

    Raises:
        LogRetrievalError: on a transport/permission failure.
    """
    assert location.final_uri is not None, "an explicit id resolves a URI"
    if location.is_cloud:
        return RunLogReader.probe_exists(location)
    return os.path.exists(location.final_uri)


def _validate_log_identities(
    plan: ToolExecutionPlan, explicit_step_keys: frozenset[str]
) -> None:
    """Enforce unique canonical log identities and the explicit-id existence probe.

    It runs after :func:`validate_execution_plan` and before any
    state initialization or submission. Each step's persisted ``tool_config``
    is decoded through the same closed registry path as spec documents, and
    its location resolves through the native Rust rules (canonical trimming
    included), so two steps that canonicalize to one id -- for example a
    GWAS-batched config that inherited an explicit ``run_id`` -- are caught
    here and reported with their step keys. Caller-supplied ids additionally
    probe storage: an existing final log or parts, or an unverifiable probe,
    blocks the submission before anything is reserved.

    Args:
        plan: the complete validated plan about to be initialized.
        explicit_step_keys: the step keys that carried a caller-supplied
            ``run_id`` (transient planning input from :meth:`_build_plan`).

    Raises:
        InvalidConfigurationError: if two step identities canonicalize to one
            id, if an explicit id already has log objects, if its identity
            cannot be resolved, or if the existence probe fails.
    """
    # Imported here, not at module top: `tools.registry` imports
    # `_POLL_INTERVAL_SECONDS` from this module (its session default), so a
    # top-level import would close an import cycle. The lookup itself is the
    # same closed decode registry spec documents use.
    from empiroar.workflows.tools.registry import _decode_tool_binding

    binding = _decode_tool_binding(plan.tool_name)
    config_type = binding.tool.config_type
    identity_keys: dict[str, list[str]] = {}
    locations: dict[str, RunLogLocation] = {}
    for step in plan.steps:
        try:
            config = config_type(**dict(step.tool_config))
            location = RunLogLocation.from_config(config)
        except (TypeError, ValueError, InvalidConfigurationError) as error:
            raise InvalidConfigurationError(
                f"step {step.step_key!r}: cannot resolve a run-log identity "
                f"from its recorded config: {error}"
            ) from error
        locations[step.step_key] = location
        if location.run_id is not None:
            identity_keys.setdefault(location.run_id, []).append(step.step_key)
    for run_id, keys in identity_keys.items():
        if len(keys) > 1:
            raise InvalidConfigurationError(
                f"steps {sorted(keys)} share one run_id {run_id!r}; remove "
                "run_id from the shared config so every step receives a "
                "generated log identity"
            )
    for step_key in sorted(explicit_step_keys):
        location = locations[step_key]
        if location.final_uri is None:
            continue
        try:
            collides = _probe_log_identity(location)
        except LogRetrievalError as error:
            raise InvalidConfigurationError(
                f"step {step_key!r}: the run-log identity "
                f"{location.final_uri!r} could not be verified: {error}"
            ) from error
        if collides:
            raise InvalidConfigurationError(
                f"step {step_key!r}: the run-log identity "
                f"{location.final_uri!r} already exists; choose a different "
                "run_id"
            )


class _Executor:
    """Tool-agnostic coordinator with synchronous and background modes.

    One single-use :class:`_Executor` holds exactly two collaborators -- an
    :class:`~empiroar.workflows.invokers.interfaces.Invoker` and a reusable
    :class:`~empiroar.workflows.state.RunStateBackend` -- and runs any
    generated empiroar tool config supplied for that call. The tool surface
    (identity, output location, CLI tokens, typed reader) travels with the
    config through its generated ``tool()`` descriptor, so the executor
    needs no per-tool spec or constructor-held config state.
    Both entry points, :meth:`execute` (blocks in the caller thread) and
    :meth:`start` (returns immediately from one dedicated non-daemon
    coordinator thread), accept the same steps input and keyword surface
    and return a read-only :class:`~empiroar.workflows.runs.ToolRun` typed
    by the input tool's reader.

    Example:
        This class is internal: :mod:`empiroar.workflows.session` composes
        one coordinator per ``run``/``submit`` call with the resolved
        invoker and the caller's state backend, then dispatches the
        prepared steps through it, so callers reach this behavior through
        ``ctx.tools.<tool>.run(...)``/``submit(...)`` rather than by
        constructing one directly. The composition itself is exactly::

            from empiroar.core import ConvertConfig
            from empiroar.workflows.executors import _Executor

            executor = _Executor(invoker=resolved, state_backend=state_backend)

            # Block until every step is terminal ...
            run = executor.execute(
                [ConvertConfig(input=..., output=out, chromosomes=[c]) for c in chroms],
                max_concurrency=5,
            )                                     # ToolRun[RoarDataset]
            dataset = run.get_results()

            # ... or let one background coordinator thread run it, returning
            # immediately with an inspectable run.
            run = executor.start(one_convert_config)
            run.poll_for_completion()

        Default resolution is the session layer's job -- per-call invoker,
        tool default, session default, or the lazy local ``empiroar``
        executable fallback, with the durable JSON state root when no
        backend is passed -- and happens before one coordinator is built.
        A reader-less tool (for example a PCA run) returns a ``ToolRun``
        whose ``get_results()`` is ``None``.

    Args:
        invoker: Execution backend; validated structurally at composition
            so a missing executable or callable fails before any run
            exists.
        state_backend: Reusable run-state backend the coordinator initializes
            one fresh repository through for its non-dry run.
    """

    def __init__(
        self,
        *,
        invoker: Invoker,
        state_backend: RunStateBackend,
        placement_strategy: PlacementStrategy | None = None,
    ) -> None:
        """Validate and store the invoker and state-backend collaborators.

        The coordinator holds exactly one invoker and one reusable state
        backend -- never a config, never a steps collection, never a state
        path or overwrite policy -- and validates each collaborator's
        structural surface. The session constructs a fresh instance for each
        ``run``/``submit`` call, so the coordinator is deliberately
        single-use and needs no preparation lock. Cross-call safety comes
        from fresh run IDs, atomic backend reservation, and the session's
        separately locked defaults snapshot. All tool behavior travels with
        the configs themselves: the coordinator stores no config
        and keeps no subclass hooks, and command construction receives the
        invoker's resolved executable string rather than the invoker
        itself.

        ``state_backend`` reserves each non-dry run ID exactly once and
        initializes one fresh repository per call. The session layer
        selects the durable :class:`~empiroar.workflows.state.JsonRunStateBackend`
        default when the caller passes no backend; dry runs never consult it.
        """
        _require_invoker_surface(invoker)
        _require_state_backend_surface(state_backend)
        self._invoker = invoker
        self._state_backend = state_backend
        self._placement_strategy = placement_strategy

    # -- execution -------------------------------------------------------------

    def _prepare_execution(
        self,
        steps: ToolConfig[R] | Sequence[ToolConfig[R]],
        *,
        max_concurrency: int = 1,
        print_progress: bool = False,
        dry_run: bool = False,
        poll_interval_seconds: float = _POLL_INTERVAL_SECONDS,
    ) -> _PreparedToolExecution[R]:
        """Resolve, validate, and initialize one run without executing it.

        Every preflight below is synchronous and complete before any
        repository exists or any scheduling happens: tuple-ize the input,
        reject empty and mixed-exact-type input, resolve the tool from the
        first config's class, require every step to write the first
        config's output path, validate concurrency and the dry-run flag,
        read the invoker's settings, assemble the validated step
        collection (raw input gets index keys and ``{}`` provenance), build
        each step's command from the invoker's executable plus the step
        config's own generated tokens, accept the complete plan, and
        initialize the peer context/recorder pair. The returned value is
        frozen: neither entry point changes preparation before transfer.

        State initialization is deliberately last: a dry run bypasses the
        configured backend entirely and assembles an unregistered in-memory
        repository, while a non-dry run asks the configured backend to
        reserve the generated run ID and initialize exactly one fresh
        repository before any submission can happen.

        A coordinator is private and single-use, so preparation needs no
        per-instance lock. Independent calls use independent coordinators;
        fresh run IDs and backend reservation provide the cross-call safety
        boundary.
        """
        configs = _tupleize_steps(steps)
        if not configs:
            raise InvalidConfigurationError(
                "steps must contain at least one tool config; got an empty collection"
            )
        tool = _resolve_tool(configs)
        _reject_mixed_exact_types(configs)
        output_path = _shared_output_path(tool, configs)
        concurrency = _validate_max_concurrency(max_concurrency)
        dry_run = _validate_dry_run(dry_run)
        poll_interval = _validate_poll_interval(poll_interval_seconds)
        executable = self._invoker.executable
        invoker_config = self._invoker.to_config()
        # Validate keys and own the step collection: a facade's Steps passes
        # through with its construction-validated keys and provenance; raw
        # input receives positional keys and empty raw-input provenance.
        if isinstance(steps, Steps):
            prepared_steps = steps
        else:
            prepared_steps = Steps.from_raw(tool=tool.name, configs=configs)
        results_factory = _results_factory_for(tool)

        plan, explicit_step_keys = self._build_plan(
            tool=tool,
            steps=prepared_steps,
            output_path=output_path,
            executable=executable,
            invoker_config=invoker_config,
        )
        try:
            validate_execution_plan(plan)
        except InvalidToolExecutionPlanError as error:
            raise InternalError(
                "workflow produced an invalid tool execution plan"
            ) from error

        # Log-identity validation runs after plan validation and
        # before any state creation: a colliding or unverifiable explicit id
        # therefore reserves, writes, and submits nothing.
        _validate_log_identities(plan, explicit_step_keys)

        # Capability assembly is the final preparation step, after plan
        # validation, so unsupported plans never reach initialization. A dry
        # run bypasses the configured backend; a real run asks the backend to
        # reserve the run ID before any submission can happen.
        if dry_run:
            context, recorder = create_dry_run_execution_state(plan=plan)
        else:
            context, recorder = create_tool_execution_state(
                plan=plan,
                state_backend=self._state_backend,
            )
        return _PreparedToolExecution(
            context=context,
            recorder=recorder,
            max_concurrency=concurrency,
            print_progress=print_progress,
            poll_interval_seconds=poll_interval,
            results_factory=results_factory,
        )

    def _build_plan(
        self,
        *,
        tool: Tool[Any, Any],
        steps: Steps[Any],
        output_path: str,
        executable: str,
        invoker_config: Mapping[str, JSONValue],
    ) -> tuple[ToolExecutionPlan, frozenset[str]]:
        """Assemble the immutable v2 plan from the validated step collection.

        Every config was already tuple-ized, type-checked, and
        output-checked during preparation; each step's argv is the invoker's
        resolved executable followed by that step's own generated
        ``to_cli_tokens()`` -- no per-tool command code exists anywhere --
        and each step owns its complete ``tool_config`` through
        ``to_dict()``. The v2 schema has no plan-level base config or
        results kind: tool identity lives in ``tool_name`` and the reader
        dispatches on it.

        Durable log identities are assigned here, always before rendering:
        the workflow run id is generated once, ahead of the
        per-step loop, and every step whose config declares no ``run_id`` is
        rebuilt with ``{workflow_run_id}-{sha256(step_key).hexdigest()[:16]}``
        -- 49 characters, valid under the native id rules -- so the persisted
        ``tool_config`` and the rendered argv carry one identical, unique id
        per step. A caller-supplied id is trimmed to its canonical form the
        same way native validation normalizes it. The returned frozenset
        records which step keys carried a caller-supplied id: transient
        planning input for the existence check, never persisted.
        """
        run_id = _get_run_id()
        explicit_step_keys: set[str] = set()
        planned_steps: list[PlannedStep] = []
        for step_key, config in zip(steps.step_keys, steps.configs, strict=True):
            step_dict = dict(config.to_dict())
            declared = step_dict.get("run_id")
            if isinstance(declared, str) and declared.strip():
                # Caller-supplied: persist the trimmed canonical id so the
                # native dispatch and the durable plan agree on one identity.
                step_dict["run_id"] = declared.strip()
                explicit_step_keys.add(step_key)
            else:
                digest = hashlib.sha256(step_key.encode()).hexdigest()[:16]
                step_dict["run_id"] = f"{run_id}-{digest}"
            rebuilt = type(config)(**step_dict)
            planned_steps.append(
                PlannedStep(
                    step_key=step_key,
                    tool_config=dict(rebuilt.to_dict()),
                    command=ToolCommand(
                        step_key=step_key,
                        argv=(executable, *rebuilt.to_cli_tokens()),
                        env={},
                    ),
                )
            )
        return (
            ToolExecutionPlan(
                run_id=run_id,
                tool_name=tool.name,
                output_path=output_path,
                provenance=dict(steps.provenance),
                invoker_type=type(self._invoker).__name__,
                invoker_config=dict(invoker_config),
                steps=tuple(planned_steps),
            ),
            frozenset(explicit_step_keys),
        )

    def _emit_execution_started(self, prepared: _PreparedToolExecution[Any]) -> None:
        """Emit the init/start INFO record immediately before coordination."""
        context = prepared.context
        emit_info(
            _logger,
            "tool execution initialized; starting coordination",
            extra={
                "event": "tool_execution_started",
                "tool_name": context.tool_name,
                "run_id": context.run_id,
                "step_count": len(context.plan.steps),
            },
        )

    def execute(
        self,
        steps: ToolConfig[R] | Sequence[ToolConfig[R]],
        *,
        max_concurrency: int = 1,
        print_progress: bool = False,
        dry_run: bool = False,
        poll_interval_seconds: float = _POLL_INTERVAL_SECONDS,
    ) -> ToolRun[R]:
        """Execute a tool run synchronously, blocking until it is terminal.

        Usage:
            >>> from empiroar.core import ConvertConfig
            >>> from empiroar.workflows import get_session_context
            >>> ctx = get_session_context()
            >>> run = ctx.tools.convert.run(
            ...     [ConvertConfig(input=..., output=out, chromosomes=[c]) for c in chroms],
            ...     max_concurrency=5,
            ... )
            >>> print(run.status.value)
            >>> dataset = run.get_results()

        Args:
            steps: One bare generated tool config, one homogeneous sequence
                of configs of that same exact type (each becomes its own
                independently scheduled step under a positional index key),
                or one batching facade's ``Steps`` collection carrying its
                own keys and provenance. All steps share one output path.
            max_concurrency: The maximum number of invocations to execute
                in parallel.
            print_progress: Print progress messages to the console while
                polling execution status.
            dry_run: Return a ToolRun over the in-memory plan and results
                factory, without executing the tool or consulting the
                configured state backend.
            poll_interval_seconds: Seconds between coordinator poll passes
                while work remains active; must be a finite positive
                number. Defaults to ``_POLL_INTERVAL_SECONDS`` (5.0).

        Returns:
            A :class:`~empiroar.workflows.runs.ToolRun` typed by the input
            tool's reader, which can be used to monitor or inspect the
            tool execution.

        Raises:
            InvalidConfigurationError: If the steps input is empty, mixes
                config types, writes differing output paths, is not a
                generated tool config sequence, or a keyword setting is
                invalid -- always before any state creation or invoker
                submission.
        """
        prepared = self._prepare_execution(
            steps,
            max_concurrency=max_concurrency,
            print_progress=print_progress,
            dry_run=dry_run,
            poll_interval_seconds=poll_interval_seconds,
        )
        if dry_run:
            return ToolRun(
                context=prepared.context,
                results_factory=prepared.results_factory,
                _logs=RunLogAccess(prepared.context),
            )
        # Register after state initialization and before coordination:
        # until the finally below releases it, a caller's cancel() can
        # wake this coordination. The returned run is terminal by then
        # but still carries the callback, so cancelling it is a uniform
        # terminal no-op through the same public surface.
        controller = _LIVE_CONTROLLERS.register(
            self._state_backend, prepared.context.run_id
        )
        try:
            self._emit_execution_started(prepared)
            self._coordinate(
                prepared.context,
                prepared.recorder,
                prepared.max_concurrency,
                prepared.print_progress,
                controller,
                poll_interval_seconds=prepared.poll_interval_seconds,
            )
        finally:
            _LIVE_CONTROLLERS.unregister(self._state_backend, prepared.context.run_id)
        # The construction snapshot below opens on the final recorded state;
        # ToolRun obtains it through the context, so no separate reader
        # refresh is needed here.
        return ToolRun(
            context=prepared.context,
            results_factory=prepared.results_factory,
            _cancellation=_cancellation_callback(
                self._state_backend, prepared.context.run_id
            ),
            _logs=RunLogAccess(prepared.context),
        )

    def start(
        self,
        steps: ToolConfig[R] | Sequence[ToolConfig[R]],
        *,
        max_concurrency: int = 1,
        print_progress: bool = False,
        dry_run: bool = False,
        poll_interval_seconds: float = _POLL_INTERVAL_SECONDS,
    ) -> ToolRun[R]:
        """Run a tool asynchronously in a single background thread.

        Usage:
            >>> from empiroar.core import GwasConfig
            >>> from empiroar.workflows import get_session_context
            >>> ctx = get_session_context()
            >>> run = ctx.tools.gwas.submit(GwasConfig(...))
            >>> print(run.status.value)
            >>> run.poll_for_completion()
            >>> assert run.status.value == "succeeded"
            >>> results = run.get_results()

        Args:
            steps: The same input surface :meth:`execute` accepts: one bare
                generated config, a homogeneous sequence of them, or a
                facade's ``Steps`` collection.
            max_concurrency: The maximum number of steps to execute concurrently.
            print_progress: Whether to print progress to the console.
            dry_run: Whether to dry run the tool execution.
            poll_interval_seconds: Seconds between coordinator poll passes
                while work remains active; must be a finite positive
                number. Defaults to ``_POLL_INTERVAL_SECONDS`` (5.0).

        Returns:
            A :class:`~empiroar.workflows.runs.ToolRun` that can be used to
            monitor or inspect the tool execution, carrying a private
            completion observer whose wait re-raises any coordinator
            failure and the private cancellation callback
            ``ToolRun.cancel`` records its request through.

        Raises:
            InvalidConfigurationError: Under exactly the same conditions as
                :meth:`execute`, raised synchronously in the caller thread
                before any thread is created.
        """
        prepared = self._prepare_execution(
            steps,
            max_concurrency=max_concurrency,
            print_progress=print_progress,
            dry_run=dry_run,
            poll_interval_seconds=poll_interval_seconds,
        )
        if dry_run:
            return ToolRun(
                context=prepared.context,
                results_factory=prepared.results_factory,
                _logs=RunLogAccess(prepared.context),
            )
        completion = Future()
        # Register after state initialization and before the thread is
        # exposed: from this point a caller's cancel() can wake the
        # coordination, and the registration must never depend on the
        # coordinator thread having started.
        controller = _LIVE_CONTROLLERS.register(
            self._state_backend, prepared.context.run_id
        )
        run = ToolRun(
            context=prepared.context,
            results_factory=prepared.results_factory,
            _completion=completion,
            _cancellation=_cancellation_callback(
                self._state_backend, prepared.context.run_id
            ),
            _logs=RunLogAccess(prepared.context),
        )
        coordinator = threading.Thread(
            target=self._coordinate_in_background,
            args=(prepared, completion, controller),
            name=f"empiroar-{run.tool_name}-{run.run_id}-coordinator",
            daemon=False,
        )
        try:
            coordinator.start()
        except BaseException:
            # The thread never ran, so its own unregister cannot happen
            # either: release the registration here and leave the
            # already initialized queued state abandoned under the
            # existing semantics while the start failure propagates.
            _LIVE_CONTROLLERS.unregister(self._state_backend, prepared.context.run_id)
            raise
        # Construct the run before the start call and return immediately
        # after it succeeds: no refresh, join, or logging in the caller can
        # turn an already-started coordination into a new failure.
        return run

    # -- coordinator ------------------------------------------------------------

    def _coordinate_in_background(
        self,
        prepared: _PreparedToolExecution[Any],
        completion: Future[None],
        controller: _RunController,
    ) -> None:
        """Run one prepared execution's coordination on this (worker) thread.

        This wrapper owns the prepared context/recorder for the entire
        coordination call and settles ``completion`` exactly once.
        Normal completion records ``None``; any escaped ``BaseException``
        is recorded as that exact object before the best-effort ERROR
        record, so logging can never replace the coordinator's own
        failure, and the thread returns instead of letting
        ``threading.excepthook`` become the only notification path. The
        live-controller registration is released only after the future
        is settled: a waiter never observes a settled run whose
        controller is still discoverable, nor a discoverable controller
        for a run whose outcome is already settled.
        """
        try:
            self._emit_execution_started(prepared)
            self._coordinate(
                prepared.context,
                prepared.recorder,
                prepared.max_concurrency,
                prepared.print_progress,
                controller,
                poll_interval_seconds=prepared.poll_interval_seconds,
            )
        except BaseException as error:
            completion.set_exception(error)
            self._emit_execution_failed(prepared, error)
        else:
            completion.set_result(None)
        finally:
            _LIVE_CONTROLLERS.unregister(self._state_backend, prepared.context.run_id)

    def _emit_execution_failed(
        self,
        prepared: _PreparedToolExecution[Any],
        error: BaseException,
    ) -> None:
        """Emit one best-effort ERROR record for an escaped background failure.

        Carries only event/run/tool/exception identity and the exception's
        own traceback, never plan or command content. Emission follows
        future settlement: an ordinary ``Exception`` from a broken logging
        implementation is swallowed so the recorded coordinator exception
        stays authoritative.
        """
        try:
            _logger.error(
                "background tool execution failed; poll_for_completion "
                "re-raises the original exception",
                exc_info=(type(error), error, error.__traceback__),
                extra={
                    "event": "tool_execution_failed",
                    "tool_name": prepared.context.tool_name,
                    "run_id": prepared.context.run_id,
                    "exception_type": type(error).__name__,
                },
            )
        except Exception:
            return

    def _coordinate(
        self,
        context: ToolRunContext,
        recorder: ToolExecutionStateRecorder,
        max_concurrency: int,
        print_progress: bool,
        controller: _RunController,
        *,
        poll_interval_seconds: float = _POLL_INTERVAL_SECONDS,
    ) -> None:
        """Run the bounded polling scheduler until every step is terminal.

        The read-only context supplies plan/snapshot reads; every state
        transition goes through the recorder. Each pass first merges the
        controller's local cancellation signal with the backend's durable
        cancellation request -- and merges again after the active poll
        pass -- and the between-pass wait is wakeable by the local
        signal, so an in-process ``ToolRun.cancel`` is honored promptly
        while a request written by another process is honored on the next
        control poll. ``poll_interval_seconds`` paces that between-pass
        wait; the local wake signal is still honored within one
        ``_WAKE_SLICE_SECONDS`` slice.
        """
        queued = list(context.plan.steps)
        active: dict[str, InvocationHandle] = {}
        if print_progress:
            self._print_summary(context, active)
        next_summary = _monotonic() + _PROGRESS_INTERVAL_SECONDS
        try:
            while True:
                request = self._observe_cancel_request(
                    context, recorder, active, controller
                )
                if request is not None:
                    # A request stops submissions first: the queued suffix
                    # is cancelled in place and the active set goes through
                    # the shared shutdown flow with the requested force.
                    self._shutdown(recorder, queued, active, force=request.force)
                    break
                while len(active) < max_concurrency and queued:
                    self._submit_step(context, recorder, queued.pop(0), active)
                self._poll_active(context, recorder, active, print_progress)
                request = self._observe_cancel_request(
                    context, recorder, active, controller
                )
                if request is not None:
                    self._shutdown(recorder, queued, active, force=request.force)
                    break
                if print_progress and _monotonic() >= next_summary:
                    with self._abort_on_failure(
                        recorder,
                        active,
                        "progress reporting infrastructure failed",
                    ):
                        self._print_summary(context, active)
                    next_summary = _monotonic() + _PROGRESS_INTERVAL_SECONDS
                if not active and not queued:
                    break
                controller.wait(poll_interval_seconds)
        except KeyboardInterrupt:
            self._shutdown(recorder, queued, active)
        if print_progress:
            self._print_summary(context, active)

    def _observe_cancel_request(
        self,
        context: ToolRunContext,
        recorder: ToolExecutionStateRecorder,
        active: dict[str, InvocationHandle],
        controller: _RunController,
    ) -> CancellationRequest | None:
        """Merge the local wake-up signal with the durable cancel request.

        The durable record is authoritative for its timestamp; the local
        signal can only escalate ``force``. A control-read failure is an
        infrastructure error like a poll or persistence failure: owned
        work is cancelled and reaped before the error raises.

        Args:
            context: The run's read-only context, for the run identity.
            recorder: The recorder used to clean up owned work when the
                control read fails.
            active: The currently owned handles to reap on failure.
            controller: The live controller registered for this run.

        Returns:
            The merged request to honor, or ``None`` when no cancellation
            has been requested.

        Raises:
            RuntimeError: If the durable control read fails; owned
                processes were cancelled and reaped.
        """
        local = controller.local_request()
        with self._abort_on_failure(
            recorder,
            active,
            f"could not read the cancellation request for run {context.run_id!r}",
        ):
            request = self._state_backend.get_cancel_request(context.run_id)
        if request is None:
            return local
        if local is not None and local.force and not request.force:
            # A locally signalled force escalation the durable record has
            # not observed yet: honor the stronger intent immediately.
            return replace(request, force=True)
        return request

    def _submit_command(
        self, command: ToolCommand, invocation: InvocationContext
    ) -> InvocationHandle:
        """Submit through a placement walk when the invoker exposes one.

        ``rank_pool`` / ``submit_placement`` are detected with ``hasattr`` so
        this module never imports the GCP Batch invoker. Subprocess and
        test fakes stay on ``submit(command, context)``. The strategy is a
        real ``PlacementStrategy``, so its ``candidates`` needs no probe.
        """
        rank_pool = getattr(self._invoker, "rank_pool", None)
        submit_placement = getattr(self._invoker, "submit_placement", None)
        strategy = self._placement_strategy
        if strategy is not None and callable(rank_pool) and callable(submit_placement):
            ranked = cast("Sequence[ResolvedInstance]", rank_pool(command, invocation))
            # rank_pool and submit_placement are duck-typed so this module
            # never imports the GCP Batch invoker. The protocol is the
            # return contract those methods already satisfy.
            return cast(
                "InvocationHandle",
                submit_placement(strategy.candidates(command, ranked), invocation),
            )
        return self._invoker.submit(command, invocation)

    def _submit_step(
        self,
        context: ToolRunContext,
        recorder: ToolExecutionStateRecorder,
        step: PlannedStep,
        active: dict[str, InvocationHandle],
    ) -> None:
        """Submit one planned step and record its accepted transition.

        Spawning ``OSError`` is an ordinary per-step outcome recorded as
        queued -> failed; any other submission failure is infrastructure and
        cleans up owned work before raising. The handle joins the active set
        the moment ``submit`` returns and before any logging or identity
        read: the backend is committed the instant the handle exists, and
        every later failure path -- ordinary infrastructure errors and
        interrupts alike -- must be able to cancel and reap it. Only the
        submitted transition is recorded here; the poll loop acquires the
        running transition once the backend actually reports running.
        """
        command = step.command
        invocation = InvocationContext(run_id=context.plan.run_id)
        with self._abort_on_failure(
            recorder,
            active,
            f"submission infrastructure failed for step {step.step_key!r} "
            "while submitting or recording the spawn outcome",
        ):
            try:
                handle = self._submit_command(command, invocation)
            except OSError as error:
                recorder.record_result(step.step_key, _spawn_failure_result(error))
                return
        # Register the accepted handle before anything else can fail, so the
        # interrupt path (_coordinate -> _shutdown) and the infrastructure
        # cleanup below always find and reap it.
        active[step.step_key] = handle
        with self._abort_on_failure(
            recorder,
            active,
            f"could not record launch state for step {step.step_key!r} "
            "after the backend accepted it",
        ):
            # Read the handle's identity once and reuse it for the log and
            # both launch transitions, so a flaky accessor can neither change
            # the observed evidence between uses nor leak unowned work.
            backend_id = getattr(handle, "recorded_backend_id", handle.backend_id)
            process_id = handle.process_id
            # The backend returned a handle: the submission succeeded and is
            # recorded submitted; running is acquired later, from the first
            # backend poll that actually reports running. This record carries
            # only identity and evidence, never argv or config.
            emit_info(
                _logger,
                "invocation submitted for step %s",
                step.step_key,
                extra={
                    "event": "invocation_submitted",
                    "run_id": context.run_id,
                    "step_key": step.step_key,
                    "invoker_type": context.plan.invoker_type,
                    "backend_id": backend_id,
                    "process_id": process_id,
                },
            )
            emit_debug(
                _logger,
                "invocation started for step %s with process id %s",
                step.step_key,
                process_id,
                extra={
                    "event": "invocation_started",
                    "run_id": context.run_id,
                    "step_key": step.step_key,
                    "invoker_type": context.plan.invoker_type,
                    "backend_id": backend_id,
                    "process_id": process_id,
                },
            )
            # A successfully accepted step is recorded submitted with the
            # handle's identity evidence; a queued remote job stays submitted
            # until the poll loop observes running.
            recorder.mark_submitted(
                step.step_key,
                backend_id=backend_id,
                process_id=process_id,
            )

    def _poll_active(
        self,
        context: ToolRunContext,
        recorder: ToolExecutionStateRecorder,
        active: dict[str, InvocationHandle],
        print_progress: bool,
    ) -> None:
        """Poll every active handle once, deriving progress and terminal evidence.

        Backends report status without writing state, so this loop owns both
        progress observations: a running answer records the running transition
        at most once and only while the step is still persisted as submitted,
        and a terminal answer collects end-of-invocation evidence directly
        from either the submitted or the running state.
        """
        for step_key, handle in list(active.items()):
            # A walk replaces the job by publishing a new view on the same
            # cell. Poll the current view; a stale one raises, and treating
            # that as a still-active step spins the coordinator.
            current = getattr(handle, "current", lambda: handle)()
            active[step_key] = current
            with self._abort_on_failure(
                recorder, active, f"polling infrastructure failed for step {step_key!r}"
            ):
                status = self._invoker.poll(current)
            current = getattr(current, "current", lambda: current)()
            active[step_key] = current
            emit_debug(
                _logger,
                "Polling status for run ID %s, step %s: %s",
                context.run_id,
                step_key,
                status.value,
                extra={
                    "event": "invocation_polled",
                    "run_id": context.run_id,
                    "step_key": step_key,
                    "status": status.value,
                },
            )
            if status is InvocationStatus.RUNNING:
                self._record_running(context, recorder, step_key, active)
                continue
            if status not in TERMINAL_INVOCATION_STATUSES:
                continue
            self._collect_terminal(
                context, recorder, step_key, current, active, print_progress
            )

    def _record_running(
        self,
        context: ToolRunContext,
        recorder: ToolExecutionStateRecorder,
        step_key: str,
        active: dict[str, InvocationHandle],
    ) -> None:
        """Record running at most once, only after observed backend evidence.

        A backend may answer running any number of times, and the repository
        rejects a repeated running transition carrying a new timestamp. The
        current persisted snapshot is therefore inspected first: only a step
        still recorded submitted transitions to running, so a queued remote
        job stays submitted across any number of polls until the backend
        actually reports running.
        """
        with self._abort_on_failure(
            recorder, active, f"could not read the current state of step {step_key!r}"
        ):
            snapshot = context.step(step_key)
        if snapshot.status is not InvocationStatus.SUBMITTED:
            return
        with self._abort_on_failure(
            recorder,
            active,
            f"could not record the running transition for step {step_key!r}",
        ):
            handle = active[step_key]
            recorder.mark_running(step_key, backend_id=handle.backend_id)

    def _collect_terminal(
        self,
        context: ToolRunContext,
        recorder: ToolExecutionStateRecorder,
        step_key: str,
        handle: InvocationHandle,
        active: dict[str, InvocationHandle],
        print_progress: bool,
    ) -> None:
        """Record one handle's terminal evidence once polling observes it."""
        with self._abort_on_failure(
            recorder,
            active,
            f"could not retrieve terminal evidence for step {step_key!r}",
        ):
            result = self._invoker.result(handle)
        emit_debug(
            _logger,
            "invocation for step %s exited with status %s",
            step_key,
            result.status.value
            if result is not None
            else InvocationStatus.UNKNOWN.value,
            extra={
                "event": "invocation_exited",
                "run_id": context.run_id,
                "step_key": step_key,
                "status": (
                    result.status.value
                    if result is not None
                    else InvocationStatus.UNKNOWN.value
                ),
                "exit_code": result.exit_code if result is not None else None,
                "termination_signal": (
                    result.termination_signal if result is not None else None
                ),
            },
        )
        if result is None:
            # The backend reports terminal but can produce no evidence; the
            # status must not be guessed, so the step is recorded unknown.
            with self._abort_on_failure(
                recorder,
                active,
                f"could not record terminal state for step {step_key!r}",
            ):
                recorder.mark_unknown(step_key)
            del active[step_key]
            return
        self._record_terminal(
            context, recorder, step_key, result, active, print_progress
        )

    def _record_terminal(
        self,
        context: ToolRunContext,
        recorder: ToolExecutionStateRecorder,
        step_key: str,
        result: InvocationResult,
        active: dict[str, InvocationHandle],
        print_progress: bool,
    ) -> None:
        with self._abort_on_failure(
            recorder,
            active,
            f"could not persist the terminal state of step {step_key!r}",
        ):
            recorder.record_result(step_key, result)
        del active[step_key]
        if print_progress and result.status is InvocationStatus.FAILED:
            with self._abort_on_failure(
                recorder,
                active,
                "progress reporting infrastructure failed",
            ):
                print(self._render_failure_line(context, context.step(step_key)))

    # -- failure cleanup --------------------------------------------------------

    @contextmanager
    def _abort_on_failure(
        self,
        recorder: ToolExecutionStateRecorder,
        active: dict[str, InvocationHandle],
        detail: str,
    ) -> Iterator[None]:
        """Abort on infrastructure errors; let interrupts reach shutdown."""
        try:
            yield
        except Exception as error:
            self._abort_active(recorder, active)
            raise RuntimeError(
                f"{detail}; owned processes were cancelled and reaped"
            ) from error

    def _abort_active(
        self,
        recorder: ToolExecutionStateRecorder,
        active: dict[str, InvocationHandle],
    ) -> None:
        """Infrastructure-failure cleanup: cancel and reap every owned handle.

        Cancellation is best-effort per handle, escalating to forced
        cancellation if interrupted mid-cleanup; recording each handle's
        actual terminal evidence (or unknown) is attempted too, but reaping
        is the priority because the raise that follows reports the real
        failure, not a secondary persistence problem.
        """
        force = False
        for step_key, handle in list(active.items()):
            try:
                self._invoker.cancel(handle, force=force)
            except BaseException:
                # A cancellation fault is not evidence that the child was
                # reaped. Retry this handle forcibly, and force every later
                # handle too, while never letting one cleanup fault stop the
                # rest of the owned set from being visited.
                force = True
                try:
                    self._invoker.cancel(handle, force=True)
                except BaseException:
                    pass
            try:
                result = self._invoker.result(handle)
            except BaseException:
                result = None
            try:
                if result is None:
                    recorder.mark_unknown(step_key)
                else:
                    recorder.record_result(step_key, result)
            except BaseException:
                continue  # persistence may already be broken; reaping is prior

    # -- interrupt shutdown -------------------------------------------------------

    def _shutdown(
        self,
        recorder: ToolExecutionStateRecorder,
        queued: list[PlannedStep],
        active: dict[str, InvocationHandle],
        *,
        force: bool = False,
    ) -> None:
        """Shared queued/active cancellation flow for interrupts and requests.

        Marks every remaining queued step cancelled in place, then drives
        the active set through the graceful cancellation/evidence path.
        The initial ``force`` is the interrupt path's ``False`` or a
        cancellation request's recorded force flag; a second
        ``KeyboardInterrupt`` during the graceful cancellation escalates
        immediately to forced cancellation, and the coordinator still
        persists terminal states and the caller receives the terminal
        run.
        """
        while queued:
            step = queued[0]
            try:
                with self._abort_on_failure(
                    recorder,
                    active,
                    f"could not persist the cancellation of queued step "
                    f"{step.step_key!r} during interrupt shutdown",
                ):
                    recorder.mark_cancelled(step.step_key)
                    queued.pop(0)
            except KeyboardInterrupt:
                force = True
                self._cancel_active_for_shutdown(recorder, active, force=True)
        self._cancel_active_for_shutdown(recorder, active, force=force)

    def _cancel_active_for_shutdown(
        self,
        recorder: ToolExecutionStateRecorder,
        active: dict[str, InvocationHandle],
        *,
        force: bool,
    ) -> None:
        """Cancel active handles, escalating in place if cleanup is interrupted."""
        pending = list(active.items())
        index = 0
        while index < len(pending):
            step_key, handle = pending[index]
            try:
                self._cancel_and_record(recorder, step_key, handle, force=force)
                del active[step_key]
                index += 1
            except KeyboardInterrupt:
                force = True  # second interrupt: escalate immediately
            except _CancellationMonitoringFailure as error:
                original = error.__cause__ or error
                try:
                    self._cancel_and_record(recorder, step_key, handle, force=True)
                except KeyboardInterrupt:
                    force = True
                    continue
                except _CancellationRecorderFailure as recorder_error:
                    self._reap_remaining(pending[index + 1 :])
                    raise RuntimeError(
                        f"could not persist terminal state for step {step_key!r} "
                        "during interrupt shutdown; remaining owned processes "
                        "were cancelled and reaped"
                    ) from (recorder_error.__cause__ or recorder_error)
                except _CancellationMonitoringFailure:
                    self._reap_remaining(pending[index:])
                    raise RuntimeError(
                        f"cancellation monitoring infrastructure failed for step "
                        f"{step_key!r} during interrupt shutdown; remaining owned "
                        "processes were cancelled and reaped"
                    ) from original
                del active[step_key]
                self._reap_remaining(pending[index + 1 :])
                raise RuntimeError(
                    f"cancellation monitoring infrastructure failed for step "
                    f"{step_key!r} during interrupt shutdown; terminal evidence "
                    "from the forced retry was persisted and remaining owned "
                    "processes were cancelled and reaped"
                ) from original
            except _CancellationRecorderFailure as error:
                self._reap_remaining(pending[index:])
                raise RuntimeError(
                    f"could not persist terminal state for step {step_key!r} "
                    "during interrupt shutdown; remaining owned processes "
                    "were cancelled and reaped"
                ) from (error.__cause__ or error)

    def _cancel_and_record(
        self,
        recorder: ToolExecutionStateRecorder,
        step_key: str,
        handle: InvocationHandle,
        *,
        force: bool,
    ) -> None:
        """Gracefully (or forcibly) cancel one handle and record its evidence."""
        try:
            self._invoker.cancel(handle, force=force)
            result = self._invoker.result(handle)
        except KeyboardInterrupt:
            raise
        except Exception as error:
            raise _CancellationMonitoringFailure from error
        try:
            if result is None:
                recorder.mark_unknown(step_key)
            else:
                recorder.record_result(step_key, result)
        except KeyboardInterrupt:
            raise
        except Exception as error:
            raise _CancellationRecorderFailure from error

    def _reap_remaining(
        self, remaining: Sequence[tuple[str, InvocationHandle]]
    ) -> None:
        """Best-effort forced reap of every handle left after a shutdown error."""
        for _step_key, handle in remaining:
            try:
                self._invoker.cancel(handle, force=True)
            except BaseException:
                pass
            try:
                self._invoker.result(handle)
            except BaseException:
                pass

    # -- progress -------------------------------------------------------------------

    def _print_summary(
        self,
        context: ToolRunContext,
        active: Mapping[str, InvocationHandle] | None = None,
    ) -> None:
        """Render one aggregate summary line from the current snapshot.

        The line attributes the prepared context's run id and tool name, so
        concurrent runs of one or several executors stay distinguishable
        without consulting any executor-instance state. Walking steps stay
        ``submitted``; attempt text comes from the handle.
        """
        snapshot = context.snapshot()
        counts = Counter(step.status for step in snapshot.steps)
        terminal = sum(counts[status] for status in TERMINAL_INVOCATION_STATUSES)
        total = len(snapshot.steps)
        parts = [
            f"[{context.run_id}] {context.tool_name.upper()}: "
            f"{terminal}/{total} complete | "
            f"{counts[InvocationStatus.SUCCEEDED]} succeeded | "
            f"{counts[InvocationStatus.RUNNING]} running | "
            f"{counts[InvocationStatus.FAILED]} failed | "
            f"{counts[InvocationStatus.QUEUED]} queued"
        ]
        for status in (InvocationStatus.CANCELLED, InvocationStatus.UNKNOWN):
            if counts[status]:
                parts.append(f"{counts[status]} {status.value}")
        print(" | ".join(parts))
        if not active:
            return
        for step_key, handle in active.items():
            reader = getattr(handle, "placement_progress_text", None)
            fragment = reader() if callable(reader) else None
            if fragment:
                print(f"step {step_key} submitted, {fragment}")

    def _render_failure_line(self, context: ToolRunContext, step: StepSnapshot) -> str:
        """One concise line for a failed step: run, key, exit status, stderr."""
        if step.exit_code is not None:
            outcome = f"exit code {step.exit_code}"
        elif step.termination_signal is not None:
            outcome = f"signal {step.termination_signal}"
        else:
            outcome = "no exit evidence"
        stderr = step.stderr_location if step.stderr_location is not None else "none"
        return (
            f"[{context.run_id}] step {step.step_key} failed | {outcome} | "
            f"stderr: {stderr}"
        )
