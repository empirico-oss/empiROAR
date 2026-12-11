"""Session-scoped execution: contexts, the context cache, and defaults.

``session`` owns the composition and policy layer of the workflow
surface: one :class:`SessionContext` per run-state backend, the
factory-level backend cache behind :func:`get_session_context`, the
thread-safe invoker-defaults snapshots, and the one private execution
bridge every ``run``/``submit`` entry point dispatches through. It owns
no scheduling: each execution builds one fresh
:class:`~empiroar.workflows.executors._Executor` coordinator, so the
proven preflight, polling, failure, and interrupt behavior is reused
rather than duplicated.

The factory cache keys one context per backend *value* under a module
lock, using backend equality and hash: two separately constructed but
equal :class:`~empiroar.workflows.state.JsonRunStateBackend` roots share
one context (durable equality means "same storage location"), and the
cache holds strong references for the process lifetime. That lifetime is
why :func:`get_session_context` is for durable backends: an
:class:`~empiroar.workflows.state.InMemoryRunStateBackend` is each
instance's own isolated store, and caching one would keep its run state
alive forever -- in-memory users construct
``SessionContext(state_backend=InMemoryRunStateBackend())`` directly,
which always creates an isolated context.

Invoker defaults live in one immutable snapshot replaced under a lock:
setters copy-and-swap, getters and spec creation read exactly one
snapshot. Resolution order at execution time is the documented
precedence -- explicit argument, then the spec's captured invoker (all
specs in one call must carry the same object), then the tool default,
then the session default, then a lazily constructed
:class:`~empiroar.workflows.invokers.local.subprocess.SubprocessInvoker`. The
local fallback is constructed only when an execution actually needs it,
so a session is fully usable on a machine without the ``empiroar``
binary and the missing-binary error surfaces from the execution call
itself. A spec snapshots the resolved tool/session default and the state
backend once, at creation. Direct spec execution uses that snapshot (or the
local fallback when it is ``None``); handle execution treats a ``None`` spec
snapshot as no contributed invoker and continues through current defaults.

Run discovery is backend-driven and read-only: ``get_run`` loads one
published run through the backend's reader facade (a typed selector must
match the recorded tool identity), and ``list_runs`` lists the backend's
published run IDs and loads each one exactly like a selector-less
``get_run``. A published-but-corrupt run is skipped with one
``RuntimeWarning`` naming it rather than aborting the listing; a run
recording an unknown tool name stays inspectable and raises only from
``get_results``. The returned :class:`~empiroar.workflows.runs.RunGroup`
is an eager immutable snapshot in backend order -- deliberately unsorted
-- whose refresh reloads exactly its membership; there is no
session-local run tracking list, the backend state is the sole discovery
source.

Cancellation is attached at every public run source: the runs
``run``/``submit`` return already carry the executor's backend
cancellation callback, and every run loaded through ``get_run`` --
including each member of a ``list_runs`` discovery and every
``RunGroup.refresh`` reload, which flow through ``get_run`` -- receives
one too. The callback records the durable request first, then consults
the process-local live-coordinator registry so a coordinator in this
process is woken promptly; with no registered coordinator it warns about
the honest orphan ambiguity instead of claiming the remote work was
cancelled.

Config-first GWAS batching rides the same bridge: a batchable handle's
a batchable handle's callable form returns a spec carrying the real
``GwasBatching`` model
class, ``.batched(...)`` stores one validated options value on a new
frozen spec, and the normalizer recognizes a batched spec by its stored
options -- executing the model's own planned split when the spec runs
alone and rejecting every mixture before any state exists. An unbatched
GWAS spec carries no options and therefore mixes like any other
unbatched spec; directly split
:class:`~empiroar.workflows.batching.Steps` pass through unchanged.
"""

from __future__ import annotations

import threading
import warnings
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, overload

from empiroar.core import Tool

from empiroar.workflows._validation import _require_state_backend_surface
from empiroar.workflows.batching import Steps
from empiroar.workflows.context import load_tool_execution_context
from empiroar.workflows.exceptions import InternalError, InvalidConfigurationError
from empiroar.workflows.executors import (
    _Executor,
    _POLL_INTERVAL_SECONDS,
    _cancellation_callback,
    _lookup_run,
    _tupleize_steps,
)
from empiroar.workflows.invokers.gcp.placement import (
    DefaultPoolStrategy,
    PlacementStrategy,
)
from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker
from empiroar.workflows.model import validate_run_id
from empiroar.workflows.runs import RunGroup, ToolRun, _run_view_from_context
from empiroar.workflows.specs import (
    B,
    BP,
    C,
    R,
    BatchableToolRunSpec,
    ToolHandleSteps,
    ToolRunSpec,
    _stored_batching_options,
)
from empiroar.workflows.state import InMemoryRunStateBackend, JsonRunStateBackend
from empiroar.workflows.tools.registry import ToolHandle, ToolRegistry

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from empiroar.workflows.invokers.interfaces import Invoker
    from empiroar.workflows.state import RunStateBackend

#: Which coordinator entry point one execution dispatches to: the
#: synchronous blocking ``run`` or the background-thread ``submit``.
_ExecutionMode = Literal["run", "submit"]


@dataclass(frozen=True, slots=True)
class _InvokerDefaults:
    """One immutable snapshot of the session and per-tool invoker defaults.

    Setters never mutate this value: each replaces the session's whole
    snapshot under its lock (copy-on-write), so every reader observes
    exactly one coherent defaults state. The ``tools`` mapping is frozen
    into a read-only proxy and stores only non-``None`` values -- a
    cleared tool default is an absent key.
    """

    session: Invoker | None = None
    tools: Mapping[str, Invoker] = field(default_factory=dict)


class _SessionCache:
    """One cached :class:`SessionContext` per backend value, under one lock.

    Deliberately private and minimal: the only operation is the single
    atomic :meth:`get_or_create`, so a concurrent factory call for the
    same backend value either finds the cached context or exactly one
    caller constructs it. There is no remove, list, or clear API, and no
    singleton pattern -- the one module-level instance is the entire
    registry. Strong references are intentional: durable backend values
    are cheap paths, and a process-lifetime cache is exactly the sharing
    contract ``get_session_context`` documents.
    """

    __slots__ = ("_contexts", "_lock")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._contexts: dict[RunStateBackend, SessionContext] = {}

    def get_or_create(self, backend: RunStateBackend) -> SessionContext:
        """Return the cached context for ``backend``, constructing it once.

        The whole step -- cache read, construction, cache write -- runs
        under the lock, so concurrent calls for one equal backend value
        can never construct two contexts or observe a partially
        initialized one.

        Args:
            backend: The already-validated, hashable backend value to
                key on (backend equality and hash define "same value").

        Returns:
            The one context cached for this backend value.
        """
        with self._lock:
            context = self._contexts.get(backend)
            if context is None:
                context = SessionContext(state_backend=backend)
                self._contexts[backend] = context
            return context


#: The process-lifetime session cache behind ``get_session_context``.
_SESSIONS = _SessionCache()


class SessionContext:
    """One session-scoped execution surface over a single run-state backend.

    A context owns the backend every run through it persists state on,
    the invoker-defaults snapshot (session level and per tool), and the
    closed :attr:`tools` registry of one
    :class:`~empiroar.workflows.tools.registry.ToolHandle` per generated
    tool. It is not itself an executor: each ``run``/``submit`` builds
    one fresh coordinator with the resolved invoker and backend, which
    keeps scheduling behavior identical to the proven coordinator and
    makes every call's defaults resolution independent.

    Usage:
        >>> from empiroar.workflows.state import InMemoryRunStateBackend
        >>> ctx = SessionContext(state_backend=InMemoryRunStateBackend())
        >>> ctx.set_default_invoker(None)          # clear the session default
        >>> run = ctx.tools.convert.run(one_convert_config)  # ToolRun[RoarDataset]

        Durable users go through the factory so equal backends share one
        context and its defaults::

            ctx = get_session_context(
                state_backend=JsonRunStateBackend(state_dir="/data/state")
            )

    Args:
        state_backend: The run-state backend every run on this context
            initializes state through; validated structurally here (the
            same surface check the coordinator applies). In-memory users
            pass one dedicated ``InMemoryRunStateBackend`` instance;
            durable users normally arrive through
            :func:`get_session_context` instead.
    """

    __slots__ = ("_defaults", "_lock", "_state_backend", "tools")

    tools: ToolRegistry

    def __init__(self, *, state_backend: RunStateBackend) -> None:
        """Validate and store the backend, then build the tool registry.

        Args:
            state_backend: The reusable run-state backend for this
                context; must provide the callable ``initialize``,
                ``get_reader``, ``list_run_ids``, ``request_cancel``, and
                ``get_cancel_request`` surface.

        Raises:
            TypeError: If ``state_backend`` does not provide the state
                backend surface.
        """
        _require_state_backend_surface(state_backend)
        self._state_backend = state_backend
        self._lock = threading.Lock()
        self._defaults = _InvokerDefaults()
        self.tools = ToolRegistry(context=self)

    # -- invoker defaults ------------------------------------------------------

    def set_default_invoker(self, invoker: Invoker | None) -> None:
        """Set the session-level default invoker, or clear it with ``None``.

        The lowest of the three default levels: an explicit execution
        argument, a spec's captured invoker, and a tool default all beat
        it. Existing specs keep the default they captured at creation;
        only executions that resolve defaults after this call see the
        change.

        Usage:
            ``ctx.set_default_invoker(GcpBatchInvoker(...))``

        Args:
            invoker: The execution backend to make the session default,
                or ``None`` to clear it (leaving the lazy local fallback
                as the last level).
        """
        with self._lock:
            self._defaults = replace(self._defaults, session=invoker)

    def get_default_invoker(self) -> Invoker | None:
        """Return the session-level default invoker, or ``None`` if unset.

        The pure session-level getter: it does not include tool
        defaults, which are read through each tool handle's own getter.
        """
        with self._lock:
            return self._defaults.session

    def _set_tool_default_invoker(
        self, *, tool_name: str, invoker: Invoker | None
    ) -> None:
        """Replace the snapshot with one tool's default set (or cleared).

        Args:
            tool_name: The persisted tool identity the default is keyed
                by (``handle.tool.name``).
            invoker: The tool's default invoker, or ``None`` to clear
                the tool level (resolution falls to the session level).
        """
        with self._lock:
            tools = dict(self._defaults.tools)
            if invoker is None:
                tools.pop(tool_name, None)
            else:
                tools[tool_name] = invoker
            self._defaults = replace(self._defaults, tools=MappingProxyType(tools))

    def _get_tool_default_invoker(self, *, tool_name: str) -> Invoker | None:
        """Return one tool's default invoker, or ``None`` if none is set.

        Args:
            tool_name: The persisted tool identity to look up.
        """
        with self._lock:
            return self._defaults.tools.get(tool_name)

    # -- spec creation and execution -------------------------------------------

    @overload
    def _create_spec(self, *, tool: Tool[C, R], config: C) -> ToolRunSpec[C, R]: ...

    @overload
    def _create_spec(
        self,
        *,
        tool: Tool[C, R],
        config: C,
        batching: Callable[BP, B],
    ) -> BatchableToolRunSpec[C, R, BP, B]: ...

    def _create_spec(
        self,
        *,
        tool: Tool[Any, Any],
        config: Any,
        # Ellipsis, not Any, in the parameter position: the implementation
        # must accept every model constructor the overload advertises,
        # and only the gradual ``...`` form is assignable from a ParamSpec
        # callable for arbitrary BP.
        batching: Callable[..., Any] | None = None,
    ) -> Any:
        """Create one spec snapshotting this backend and the resolved default.

        The spec's captured invoker is the tool default if one is set,
        else the session default, else ``None`` -- resolved from exactly
        one defaults snapshot read under the lock, at creation time. A
        batchable handle additionally passes its batching-options model
        class, which is stored on the returned
        :class:`~empiroar.workflows.specs.BatchableToolRunSpec` (still
        unbatched until ``.batched`` is called); the plain handle passes
        nothing and receives the base
        :class:`~empiroar.workflows.specs.ToolRunSpec`.

        Args:
            tool: The exact generated tool descriptor that runs
                ``config``.
            config: The complete generated config the spec wraps.
            batching: The batching-options model class a batchable
                handle carries (``GwasBatching`` for GWAS), or ``None``
                for the plain spec.

        Returns:
            One frozen spec bound to this context's backend and the
            creation-time default invoker, plain or batchable per the
            handle.
        """
        with self._lock:
            defaults = self._defaults
        resolved = defaults.tools.get(tool.name)
        if resolved is None:
            resolved = defaults.session
        if batching is None:
            return ToolRunSpec(
                config=config,
                tool=tool,
                state_backend=self._state_backend,
                invoker=resolved,
            )
        return BatchableToolRunSpec(
            config=config,
            tool=tool,
            state_backend=self._state_backend,
            invoker=resolved,
            _batching=batching,
        )

    def _execute(
        self,
        *,
        tool: Tool[C, R],
        steps: ToolHandleSteps[Any, Any],
        invoker: Invoker | None,
        mode: _ExecutionMode,
        max_concurrency: int,
        print_progress: bool,
        dry_run: bool,
        poll_interval_seconds: float = _POLL_INTERVAL_SECONDS,
        placement_strategy: PlacementStrategy | None = None,
    ) -> ToolRun[R]:
        """Run one handle-level execution through the shared bridge.

        The handle-level path resolves tool and session defaults at call
        time from exactly one defaults snapshot. A spec with a non-``None``
        capture takes precedence, while a spec with a ``None`` capture
        contributes no invoker and therefore permits these call-time
        defaults. This context's backend is the execution backend.

        Args:
            tool: The executing handle's exact tool descriptor.
            steps: The handle's raw steps input (config, spec, sequence,
                or ``Steps``).
            invoker: The caller's explicit invoker override, or ``None``.
            mode: Which coordinator entry point to dispatch to.
            max_concurrency: Forwarded to the coordinator verbatim.
            print_progress: Forwarded to the coordinator verbatim.
            dry_run: Forwarded to the coordinator verbatim.
            poll_interval_seconds: Forwarded to the coordinator verbatim.

        Returns:
            The coordinator's run, typed by the tool's results binding.
        """
        with self._lock:
            defaults = self._defaults
        return _execute_tool(
            tool=tool,
            steps=steps,
            invoker=invoker,
            state_backend=self._state_backend,
            mode=mode,
            tool_default=defaults.tools.get(tool.name),
            session_default=defaults.session,
            max_concurrency=max_concurrency,
            print_progress=print_progress,
            dry_run=dry_run,
            poll_interval_seconds=poll_interval_seconds,
            placement_strategy=placement_strategy,
        )

    # -- typed run lookup ------------------------------------------------------

    @overload
    def get_run(self, run_id: str) -> ToolRun[Any]: ...

    @overload
    def get_run(self, run_id: str, *, tool: ToolHandle[Any, Any, R]) -> ToolRun[R]: ...

    def get_run(
        self,
        run_id: str,
        *,
        tool: ToolHandle[Any, Any, R] | None = None,
    ) -> ToolRun[Any]:
        """Return a read-only view of one published run on this backend.

        The lookup observes persisted state only -- it never coordinates,
        resumes, or constructs an execution backend -- so it works on a
        machine without the local ``empiroar`` binary and while a run is
        still being coordinated in this or another process. The run ID is
        validated before any backend access, and the returned view
        carries the backend's cancellation callback, so a reopened run
        can still request cooperative cancellation.

        With a selector, the loaded plan's recorded ``tool_name`` must
        equal the handle's tool identity and the view resolves results
        through that tool's reader binding. Without one, the tool identity
        arrives from the persisted run state: a known name resolves
        through the closed ``tool_by_name``/``open_results`` dispatch
        (reader-less tools yield ``None``), and an unknown name still
        constructs a fully inspectable view whose ``get_results`` raises
        ``ValueError`` naming the recorded identity.

        Usage:
            ``run = ctx.get_run(run_id, tool=ctx.tools.gwas)``

        Args:
            run_id: The run identity to look up; must be exactly 32
                lowercase hexadecimal characters.
            tool: Optional typed selector. A
                :class:`~empiroar.workflows.tools.registry.ToolHandle`
                supplies the exact tool descriptor and therefore the
                results type of the returned view.

        Returns:
            ``ToolRun[Any]`` without a selector (the tool identity
            arrives from persisted run state), or ``ToolRun[R]`` typed by
            the supplied handle's tool.

        Raises:
            InvalidConfigurationError: If ``run_id`` is not a
                well-formed run ID.
            TypeError: If a supplied handle's tool is not a ``Tool``
                descriptor.
            FileNotFoundError: If no state is recorded for a well-formed
                ID.
            ValueError: If the recorded ``tool_name`` does not equal the
                supplied handle's tool identity.
            RuntimeError: If the published state is corrupt or
            incoherent.
        """
        if tool is not None:
            # The typed path delegates to the module-level lookup helper:
            # validate, load once, compare identities, and construct while
            # attaching the backend cancellation callback. Run discovery is
            # intentionally independent of the per-call coordinator.
            return _lookup_run(self._state_backend, run_id, tool.tool)
        run_id = validate_run_id(run_id)
        context = load_tool_execution_context(
            state_backend=self._state_backend, run_id=run_id
        )
        # One load, one view: the recorded identity selects the reader at
        # results-construction time, so an unknown tool name stays
        # inspectable instead of failing the whole lookup. The backend
        # cancellation callback attaches exactly like on execution returns,
        # so cancel() behaves uniformly across run sources.
        return _run_view_from_context(
            context,
            _cancellation=_cancellation_callback(self._state_backend, run_id),
        )

    # -- run discovery --------------------------------------------------------

    @overload
    def list_runs(self) -> RunGroup[Any]: ...

    @overload
    def list_runs(self, *, tool: str) -> RunGroup[Any]: ...

    @overload
    def list_runs(self, *, tool: ToolHandle[Any, Any, R]) -> RunGroup[R]: ...

    def list_runs(
        self, *, tool: str | ToolHandle[Any, Any, Any] | None = None
    ) -> RunGroup[Any]:
        """Return one eager snapshot of the runs published on this backend.

        Discovery is backend-driven -- no session-local tracking list:
        the backend lists its published run IDs (empty and partial
        reservations are already absent from listing), and each listed ID
        is loaded exactly like a selector-less :meth:`get_run`. A run
        whose publication marker exists but whose state cannot be opened
        coherently is skipped with one ``RuntimeWarning`` carrying the run
        ID and the backend, never an error that aborts the whole listing;
        the run stays on disk and still fails loudly through
        :meth:`get_run`. A run recording an unknown tool name is listed
        and inspectable, raising only from its own ``get_results``.

        The returned group's order is the backend's own discovery order
        and is deliberately not sorted or otherwise promised. The group is
        an immutable snapshot: ``filter`` and ``for_tool`` build new groups
        from it, ``refresh`` reloads exactly its membership, and runs
        published later require a fresh ``list_runs`` call.

        Usage:
            >>> group = ctx.list_runs()
            >>> gwas_runs = ctx.list_runs(tool=ctx.tools.gwas)

        Args:
            tool: Optional selector applied to the discovered snapshot: a
                string filters by the recorded tool name (untyped), and a
                :class:`~empiroar.workflows.tools.registry.ToolHandle`
                filters by its tool identity, preserving that handle's
                results type.

        Returns:
            ``RunGroup[Any]`` without a handle selector, or
            ``RunGroup[R]`` typed by a supplied handle's tool.

        Raises:
            RuntimeError: If the backend's own discovery fails (for
                example a state root that cannot be opened). An error
                from loading one listed run never propagates here -- a
                corrupt published run is skipped with a
                ``RuntimeWarning`` instead; per-run reload errors from
                :meth:`RunGroup.refresh` do propagate unchanged.
        """
        runs: list[ToolRun[Any]] = []
        for run_id in self._state_backend.list_run_ids():
            try:
                runs.append(self.get_run(run_id))
            except (RuntimeError, OSError) as error:
                # Only the reader's fail-closed corruption/absence errors
                # are skipped-and-warned: a run listed because its marker
                # exists but whose state cannot be opened coherently. No
                # BaseException is ever caught, so interrupts and
                # programmer errors still propagate.
                warnings.warn(
                    f"skipping corrupt published run {run_id!r} on state "
                    f"backend {self._state_backend!r}: {error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        group = RunGroup(runs=tuple(runs), loader=self._reload_runs)
        if tool is None:
            return group
        return group.for_tool(tool)

    def _reload_runs(self, run_ids: tuple[str, ...]) -> tuple[ToolRun[Any], ...]:
        """Reload exactly the supplied run IDs through the untyped lookup.

        The retained loader behind every :meth:`RunGroup.refresh`: it
        reloads the group's own membership by ID, so refresh can never
        discover newly published runs and a run that became corrupt since
        discovery fails loudly instead of being silently dropped.

        Args:
            run_ids: The run identities to reload.

        Returns:
            One freshly loaded view per ID, in the given order.
        """
        return tuple(self.get_run(run_id) for run_id in run_ids)


def get_session_context(
    state_backend: RunStateBackend | None = None,
    *,
    invoker: Invoker | None = None,
) -> SessionContext:
    """Return the session context for one durable run-state backend.

    The factory caches one context per backend value (backend equality
    and hash) for the process lifetime, so two separately constructed
    but equal
    :class:`~empiroar.workflows.state.JsonRunStateBackend` values share
    one context -- and therefore one invoker-defaults snapshot. That
    sharing is the point for durable backends, whose equality means
    "same storage location".

    This factory is for durable backends. An
    :class:`~empiroar.workflows.state.InMemoryRunStateBackend` is each
    instance's own isolated store, and a process-lifetime cache entry
    would keep its run state alive forever, so in-memory users construct
    ``SessionContext(state_backend=InMemoryRunStateBackend())`` directly
    (which never consults the cache).

    ``invoker`` is applied with
    :meth:`SessionContext.set_default_invoker` on the (possibly already
    cached) context, so it replaces the session default for every holder
    of that context. It exists so the execution backend is chosen where
    the session is composed: without a session default, an execution that
    resolves no other invoker falls back to ``empiroar`` on ``PATH``,
    which is rarely what a caller who built a configured invoker wants.
    ``None`` leaves any existing session default untouched rather than
    clearing it, so a plain ``get_session_context()`` lookup elsewhere in
    the process cannot silently drop a default set earlier; clear it
    explicitly with ``ctx.set_default_invoker(None)``.

    Usage:
        >>> ctx = get_session_context()
        >>> ctx = get_session_context(
        ...     state_backend=JsonRunStateBackend(state_dir="/data/state"),
        ...     invoker=SubprocessInvoker(workspace_dir="/tmp/gwas-workspaces"),
        ... )

    Args:
        state_backend: The durable backend to key on; ``None`` means the
            default :class:`~empiroar.workflows.state.JsonRunStateBackend`
            root.
        invoker: The execution backend to install as the session default
            via ``set_default_invoker``, or ``None`` (the default) to
            leave the session's current default unchanged.

    Returns:
        The one context cached for this backend value.

    Raises:
        TypeError: If ``state_backend`` does not provide the state
            backend surface, is in-memory, or is unhashable (the cache
            keys by value; construct ``SessionContext(state_backend=...)``
            directly for a process-local or unhashable backend).
    """
    backend = JsonRunStateBackend() if state_backend is None else state_backend
    _require_state_backend_surface(backend)
    if isinstance(backend, InMemoryRunStateBackend):
        raise TypeError(
            "in-memory state_backend cannot be cached; construct "
            "SessionContext(state_backend=...) directly"
        )
    try:
        hash(backend)
    except TypeError as error:
        raise TypeError(
            "get_session_context keys its cache by backend value, so "
            "state_backend must be hashable; construct SessionContext("
            "state_backend=...) directly for an unhashable backend"
        ) from error
    context = _SESSIONS.get_or_create(backend)
    if invoker is not None:
        context.set_default_invoker(invoker)
    return context


# ---------------------------------------------------------------------------
# the private shared execution bridge
# ---------------------------------------------------------------------------


def _reject_foreign_spec(
    spec: ToolRunSpec[Any, Any], *, tool: Tool[Any, Any], state_backend: RunStateBackend
) -> None:
    """Reject a spec created for another tool or on another backend.

    Both checks run before any state or submission: a spec's tool must
    match the executing handle's tool exactly (a handle returns runs
    typed by its own tool's reader, so executing a foreign tool through
    it would be a typed lie), and its snapshotted backend must be equal
    to the execution's backend (the run must initialize state where the
    creating session intended).

    Args:
        spec: The candidate spec input element.
        tool: The executing handle's exact tool descriptor.
        state_backend: The execution's resolved state backend.

    Raises:
        ValueError: If the spec's tool or backend does not match.
    """
    if spec.tool != tool:
        raise ValueError(
            f"steps entry is a spec for tool {spec.tool.name!r}, not {tool.name!r}"
        )
    if spec.state_backend != state_backend:
        raise ValueError(
            f"steps entry for tool {spec.tool.name!r} snapshots a state "
            "backend different from this execution's; execute it through "
            "the session that created it"
        )


def _reject_foreign_config(
    config: object, *, tool: Tool[Any, Any], position: int
) -> None:
    """Reject a raw config whose exact class is not the handle's tool's.

    The exact-class rule mirrors the coordinator's mixed-type rule at
    the handle boundary: the coordinator derives a run's tool, output
    reader, and typed results from the first config's class, so a config
    of another tool passed through this handle would execute correctly
    but be returned as a run typed by the *handle's* results binding.

    Args:
        config: The candidate raw config element.
        tool: The executing handle's exact tool descriptor.
        position: The element's zero-based position, for the message.

    Raises:
        ValueError: If ``type(config)`` is not ``tool.config_type``.
    """
    if type(config) is not tool.config_type:
        raise ValueError(
            f"steps entry at position {position} is a "
            f"{type(config).__name__!r} value, but the {tool.name!r} handle "
            f"runs {tool.config_type.__name__!r} configs"
        )


def _normalize_execution_input(
    *,
    tool: Tool[Any, Any],
    state_backend: RunStateBackend,
    steps: ToolHandleSteps[Any, Any],
) -> tuple[Steps[Any] | tuple[Any, ...], list[Invoker]]:
    """Validate one execution input and unwrap or split its specs.

    The one place the session's mixed-input rules are enforced: a bare
    spec or a sequence element that is a spec must be for ``tool`` and
    snapshot an equal ``state_backend``; raw configs (loose or inside a
    caller-supplied :class:`~empiroar.workflows.batching.Steps`) must be
    exactly ``tool``'s config class; empty input is rejected. Unwrapped
    specs contribute their configs (so they schedule under the ordinary
    positional index keys) and collect their non-``None`` captured
    invokers for the bridge's precedence resolution; a caller-supplied
    ``Steps`` passes through unchanged, keeping its own keys and
    provenance.

    One batched spec is the sole exception to spec unwrapping: a spec
    carrying validated batching options plans the *whole split*, so it
    executes only by itself -- directly, or as the single element of a
    sequence -- and its planned ``Steps`` (the model's own keys and
    provenance) is handed to the coordinator. Pairing it with any other
    entry, or two batched specs together, is rejected before any state
    or submission. The discriminator is the stored options, never the
    spec's class: an unbatched batchable spec has none and mixes like
    any other unbatched spec.

    Args:
        tool: The executing handle's (or spec's own) exact tool
            descriptor.
        state_backend: The execution's resolved state backend.
        steps: The public steps input: one config, one spec, one
            ``Steps``, or a non-string sequence of configs and specs.

    Returns:
        The executor-ready steps (the original or a planned ``Steps``,
        or a tuple of configs) plus the non-``None`` spec invokers in
        encounter order.

    Raises:
        ValueError: If a spec is for another tool, snapshots a
            different backend, a raw config's exact class differs from
            the handle's tool's, or a batched spec is combined with any
            other entry.
        InvalidConfigurationError: For empty input, or a string/bytes
            or otherwise mis-shaped input (the coordinator's own shape
            messages, reused verbatim through ``_tupleize_steps``).
    """
    spec_invokers: list[Invoker] = []
    if isinstance(steps, ToolRunSpec):
        _reject_foreign_spec(steps, tool=tool, state_backend=state_backend)
        if steps.invoker is not None:
            spec_invokers.append(steps.invoker)
        if _stored_batching_options(steps) is not None:
            return steps.planned_steps(), spec_invokers
        return (steps.config,), spec_invokers
    if isinstance(steps, Steps):
        if not steps.configs:
            raise InvalidConfigurationError(
                "steps must contain at least one tool config; got an empty collection"
            )
        for position, config in enumerate(steps.configs):
            _reject_foreign_config(config, tool=tool, position=position)
        return steps, spec_invokers
    # Every remaining shape goes through the coordinator's own
    # tuple-izer so strings, bytes, and non-sequence values report
    # exactly the errors the executor itself raises for them.
    items = _tupleize_steps(steps)
    if not items:
        raise InvalidConfigurationError(
            "steps must contain at least one tool config; got an empty collection"
        )
    configs: list[Any] = []
    batched_specs: list[ToolRunSpec[Any, Any]] = []
    for position, item in enumerate(items):
        if isinstance(item, ToolRunSpec):
            _reject_foreign_spec(item, tool=tool, state_backend=state_backend)
            if item.invoker is not None:
                spec_invokers.append(item.invoker)
            if _stored_batching_options(item) is not None:
                batched_specs.append(item)
            else:
                configs.append(item.config)
        else:
            _reject_foreign_config(item, tool=tool, position=position)
            configs.append(item)
    if batched_specs:
        if len(items) != 1:
            raise ValueError(
                "a batched spec executes only by itself: its plan is the "
                "whole validated split, so it cannot share a run with "
                "other configs or specs; run it alone (spec.run(), "
                "handle.run(spec), or handle.run([spec])) or hand a "
                "facade Steps collection to the handle instead"
            )
        return batched_specs[0].planned_steps(), spec_invokers
    return tuple(configs), spec_invokers


def _resolve_invoker(
    *,
    invoker: Invoker | None,
    spec_invokers: list[Invoker],
    tool_default: Invoker | None,
    session_default: Invoker | None,
) -> Invoker:
    """Resolve exactly one execution invoker in the documented precedence.

    Explicit argument, then the spec-carried invokers (which must all be
    one and the same object -- one execution runs through exactly one
    invoker), then the tool default, then the session default, then the
    lazily constructed local
    :class:`~empiroar.workflows.invokers.local.subprocess.SubprocessInvoker`
    fallback. Identity (``is``), not equality, defines "the same
    invoker", because handles are owned by the invoker instance that
    created them.

    Args:
        invoker: The caller's explicit override, or ``None``.
        spec_invokers: The non-``None`` invokers the input specs carry.
        tool_default: This tool's default at call time, or ``None``.
        session_default: The session default at call time, or ``None``.

    Returns:
        The one invoker the execution runs through.

    Raises:
        ValueError: If the specs carry more than one distinct invoker
            instance and no explicit ``invoker`` overrides them.
    """
    if invoker is not None:
        return invoker
    selected: Invoker | None = None
    for candidate in spec_invokers:
        if selected is None:
            selected = candidate
        elif candidate is not selected:
            raise ValueError(
                "steps carry more than one distinct invoker instance; pass "
                "one explicit invoker to override them"
            )
    if selected is not None:
        return selected
    if tool_default is not None:
        return tool_default
    if session_default is not None:
        return session_default
    # The local fallback is constructed here and only here -- at
    # execution time, after every input check -- so a session with no
    # invoker configured anywhere is fully usable for composition and
    # planning on a machine without the ``empiroar`` binary.
    return SubprocessInvoker()


def _placement_strategy_from_steps(
    steps: ToolHandleSteps[Any, Any],
) -> PlacementStrategy:
    """Read a batched spec's own ``placement_strategy()``, else the default.

    The stored batching options model plans the strategy (the
    ``_BatchingOptions`` contract); every unbatched input gets
    :class:`~empiroar.workflows.invokers.gcp.placement.DefaultPoolStrategy`.
    """
    options = None
    if isinstance(steps, ToolRunSpec):
        options = _stored_batching_options(steps)
    elif isinstance(steps, (list, tuple)):
        for item in steps:
            if isinstance(item, ToolRunSpec):
                options = _stored_batching_options(item)
                if options is not None:
                    break
    if options is None:
        return DefaultPoolStrategy()
    return options.placement_strategy()


def _execute_tool(
    tool: Tool[Any, R],
    steps: ToolHandleSteps[Any, Any],
    *,
    invoker: Invoker | None,
    state_backend: RunStateBackend,
    mode: _ExecutionMode,
    tool_default: Invoker | None = None,
    session_default: Invoker | None = None,
    max_concurrency: int = 1,
    print_progress: bool = False,
    dry_run: bool = False,
    poll_interval_seconds: float = _POLL_INTERVAL_SECONDS,
    placement_strategy: PlacementStrategy | None = None,
) -> ToolRun[R]:
    """The one private execution bridge every ``run``/``submit`` uses.

    Both the tool handles (:meth:`ToolHandle.run`/`ToolHandle.submit`
    through ``SessionContext._execute``, which supplies the session
    backend and the call-time defaults) and the specs (whose own
    ``run``/``submit`` supply the spec's snapshotted backend and no
    call-time defaults -- a spec's captured invoker already collapsed
    the creation-time resolution) dispatch through this function. It
    validates and normalizes the mixed input, resolves one invoker,
    builds one fresh coordinator over the resolved invoker and backend,
    and forwards the execution keywords to the coordinator's
    synchronous ``execute`` (``mode="run"``) or background-thread
    ``start`` (``mode="submit"``) verbatim.

    Args:
        tool: The exact tool descriptor the input must belong to; also
            the source of the returned run's results type ``R``.
        steps: The public steps input (see
            :func:`_normalize_execution_input`).
        invoker: The caller's explicit invoker override, or ``None``.
        state_backend: The execution's resolved state backend (the
            spec's own snapshot on the spec path, the session's backend
            on the handle path).
        mode: Which coordinator entry point to dispatch to.
        tool_default: The tool-level default at call time; ``None`` on
            the spec path (defaults were resolved at creation there).
        session_default: The session-level default at call time;
            ``None`` on the spec path.
        max_concurrency: Forwarded to the coordinator verbatim.
        print_progress: Forwarded to the coordinator verbatim.
        dry_run: Forwarded to the coordinator verbatim.
        poll_interval_seconds: Forwarded to the coordinator verbatim.

    Returns:
        The coordinator's :class:`~empiroar.workflows.runs.ToolRun`,
        typed by ``tool``'s results binding.

    Raises:
        ValueError: If the input mixes tools, backends, or invoker
            instances, or combines a batched spec with any other entry
            (see :func:`_normalize_execution_input` and
            :func:`_resolve_invoker`), always before any state
            reservation or submission.
        InvalidConfigurationError: For the same invalid-input conditions
            the coordinator rejects, or when the lazily constructed
            local fallback finds no ``empiroar`` executable on ``PATH``.
    """
    normalized, spec_invokers = _normalize_execution_input(
        tool=tool, state_backend=state_backend, steps=steps
    )
    resolved = _resolve_invoker(
        invoker=invoker,
        spec_invokers=spec_invokers,
        tool_default=tool_default,
        session_default=session_default,
    )
    if placement_strategy is None:
        placement_strategy = _placement_strategy_from_steps(steps)
    executor = _Executor(
        invoker=resolved,
        state_backend=state_backend,
        placement_strategy=placement_strategy,
    )
    if mode == "run":
        return executor.execute(
            normalized,
            max_concurrency=max_concurrency,
            print_progress=print_progress,
            dry_run=dry_run,
            poll_interval_seconds=poll_interval_seconds,
        )
    if mode == "submit":
        return executor.start(
            normalized,
            max_concurrency=max_concurrency,
            print_progress=print_progress,
            dry_run=dry_run,
            poll_interval_seconds=poll_interval_seconds,
        )
    # Unreachable for the two literal modes every caller passes; the
    # guard exists so a future mode typo fails loudly instead of
    # silently falling through to synchronous execution.
    raise InternalError(f"unknown execution mode {mode!r}")
