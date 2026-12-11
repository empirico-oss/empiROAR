"""Frozen run specifications: the smallest execution unit of a session.

``specs`` owns the immutable value calling a tool handle returns
produces. One :class:`ToolRunSpec` pairs one complete generated config
with the exact :class:`~empiroar.core.Tool` descriptor that runs it, the
state backend snapshotted from the creating session, and the invoker
resolved at creation -- either an explicit :meth:`ToolRunSpec.with_invoker`
value or the tool/session default that was current when the spec was
created. The value is frozen and execution never mutates it. Direct spec
execution cannot see later defaults; handle execution deliberately treats a
captured ``None`` as no contributed invoker and may use the handle's current
defaults.

Tools whose configs can be split into independently scheduled steps get a
subclass pair instead of a second execution path: the batchable handle's
calling the GWAS handle returns a :class:`BatchableToolRunSpec` carrying the real
batching-options model class, and ``.batched(...)`` validates and stores
one options model value on a new frozen spec. GWAS is the one batchable
tool. The subclass delegates every plan and execution to the stored
model's own ``split`` -- there is no second batching algorithm here -- and
until ``.batched`` is called it behaves exactly like the base spec, so an
unbatched GWAS spec mixes with raw configs and other specs like any other
unbatched spec. A batched spec executes only by itself (the session bridge
rejects every mixture before any state exists) because its plan is the
whole split, not one positional step.

The spec deliberately holds no
:class:`~empiroar.workflows.session.SessionContext` reference: everything
an execution needs (config, tool, backend, captured invoker) is already
in its frozen fields. ``run`` and ``submit`` therefore hand the spec
itself to the shared private execution bridge in
:mod:`empiroar.workflows.session`, which builds one fresh internal
coordinator per call: ``run`` blocks in the caller thread until the run
is terminal, ``submit`` returns immediately while a single non-daemon
coordinator thread runs it.

:meth:`ToolRunSpec.planned_steps` is side-effect free: it derives the
positional single-step :class:`~empiroar.workflows.batching.Steps`
collection a lone spec executes as, without any state reservation,
command construction, or submission.

The module also owns the spec's strict, versioned JSON serialization
(:meth:`ToolRunSpec.to_dict` / :meth:`ToolRunSpec.from_dict`). JSON --
never pickle -- is the format: a document is portable across hosts and
Python versions, inspectable as plain data, and safe to decode because
decoding executes no code. Every reference the document carries resolves
through a closed decoder (the tool table in
:mod:`empiroar.workflows.tools.registry`, the invoker registry in
:mod:`empiroar.workflows.invokers`, and the one durable state backend);
a tool, invoker, batching model, or backend outside those tables is
rejected rather than imported. The document version is independent of
the run-state schema version. Paths inside a document (the state root,
the local executable, the subprocess workspace) are machine-local values
recorded verbatim: a document replays on a machine where those locations
mean the same thing, and decode revalidates them rather than assuming.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Generic,
    ParamSpec,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,
)

from empiroar.core import Tool

from empiroar.workflows._validation import _require_invoker_surface
from empiroar.workflows.batching import DictRoundTripConfig, Steps
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.executors import _POLL_INTERVAL_SECONDS
from empiroar.workflows.invokers import invoker_from_config
from empiroar.workflows.invokers.local.subprocess import SubprocessInvoker
from empiroar.workflows.model import JSONValue, is_json
from empiroar.workflows.state import JsonRunStateBackend

if TYPE_CHECKING:
    from typing import Self

    from empiroar.workflows.invokers.gcp.placement import PlacementStrategy
    from empiroar.workflows.invokers.interfaces import Invoker
    from empiroar.workflows.runs import ToolRun
    from empiroar.workflows.session import _ExecutionMode
    from empiroar.workflows.state import RunStateBackend

#: The generated config class a spec runs (``GwasConfig``, ``WgrConfig``,
#: ...). Bounded to the structural reconstruction contract ``Steps``
#: already requires (``to_dict``) so ``planned_steps`` can return
#: ``Steps[C]``; every generated config class satisfies it, and the full
#: execution contract (``tool()``/``to_cli_tokens()``) stays enforced by
#: the coordinator's preflight. Shared by the tool registry and the
#: session so a handle and the specs it creates use one vocabulary.
C = TypeVar("C", bound=DictRoundTripConfig)

#: The results-reader type solved from the tool descriptor: a GWAS spec
#: is ``ToolRunSpec[GwasConfig, GwasResults]`` and a reader-less PCA spec
#: is ``ToolRunSpec[PcaConfig, None]``.
R = TypeVar("R")

#: The batching-options model constructor's parameters, solved from the
#: real model class a batchable handle stores (``GwasBatching.__init__``
#: for GWAS), exactly like ``P`` on the handle side: ``.batched(...)``
#: accepts the model's own arguments verbatim and never a mirrored field
#: schema.
BP = ParamSpec("BP")


class _BatchingOptions(Protocol[C]):
    """The internal contract every batchable spec's options model satisfies.

    A batchable spec stores one *options model* -- ``GwasBatching`` for
    GWAS -- and delegates its whole plan to that model's validated
    ``split``. The model also plans its own placement strategy, so the
    session bridge and the tool handles call ``placement_strategy()``
    instead of duck-typing the stored options object. The protocol exists
    only as the ``B`` bound so ``BatchableToolRunSpec.planned_steps`` can
    call ``split`` generically; callers construct the concrete model
    classes, never this protocol.
    """

    def split(self, config: C) -> Steps[C]:
        """Return the validated keyed steps one config splits into.

        Args:
            config: The complete config to split; implementations
                validate it belongs to their tool.

        Returns:
            The ordered keyed steps for the coordinator to run.
        """
        ...

    def placement_strategy(self) -> PlacementStrategy:
        """Return the strategy the batched split should submit through."""
        ...


#: The validated batching-options model a batchable spec may carry
#: (``GwasBatching`` for GWAS). Bound to the private split contract above
#: so planning delegates to the model's own algorithm; the bound is over
#: ``Any`` config because the batchable spec pairs the model with its
#: tool's exact ``C`` at the registry, not in the bound.
B = TypeVar("B", bound=_BatchingOptions[Any])

#: The version of the serialized-spec JSON document. It starts at 1 and is
#: deliberately independent of the run-state schema version (2): one
#: describes a *specification* before any run exists, the other the run
#: state a coordinator persists, and they must evolve separately.
SPEC_SCHEMA_VERSION: Final[int] = 1

#: The exact key set a v1 serialized-spec document carries -- nothing more
#: and nothing less; decoding rejects both directions of drift.
_SPEC_DOCUMENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "tool_name",
        "config",
        "batching",
        "invoker",
        "state_backend",
    }
)

#: The exact key set a recorded batching entry carries: a self-describing
#: ``type`` discriminator plus the batching model's own options dump.
_BATCHING_CONFIG_KEYS: Final[frozenset[str]] = frozenset({"type", "options"})

#: The one batching model a serialized spec can name. The set is closed
#: exactly like the invoker and backend discriminators below: a value
#: outside it is rejected, never imported or resolved dynamically.
_BATCHING_TYPE: Final[str] = "GwasBatching"

#: The exact key set a recorded state-backend entry carries.
_STATE_BACKEND_CONFIG_KEYS: Final[frozenset[str]] = frozenset({"type", "state_dir"})

#: The one state backend a serialized spec can name: the durable JSON
#: backend. In-memory and custom backends are process-local values that no
#: document could honor on another decode, so they are rejected at encode
#: time rather than silently changing meaning.
_STATE_BACKEND_TYPE: Final[str] = "JsonRunStateBackend"


@dataclasses.dataclass(frozen=True, slots=True)
class ToolRunSpec(Generic[C, R]):
    """One frozen, executable specification of a single tool run.

    A spec is what calling a tool handle's callable form with the
    constructor's arguments
    returns and what callers can store, compare, and hand around before
    executing: the generated config, the exact tool descriptor that runs
    it, the session's state backend at creation, and the invoker captured
    at creation (a ``with_invoker`` value, the tool default, or the
    session default -- or ``None`` when none was set).

    Usage:
        >>> ctx = get_session_context()
        >>> spec = ctx.tools.gwas(
        ...     "genotypes.roar", "phenotypes.parquet", "out"
        ... )                                    # ToolRunSpec[GwasConfig, GwasResults]
        >>> spec.planned_steps().step_keys      # ('gwas-00000',)
        >>> run = spec.run()                    # blocks; ToolRun[GwasResults]
        >>> background = spec.submit()           # non-blocking ToolRun

    Args:
        config: The complete generated config for this run.
        tool: The exact ``Config.tool()`` descriptor for that config's
            tool; the source of the tool identity and the typed results
            reader the returned run's ``get_results`` opens.
        state_backend: The run-state backend snapshotted from the
            creating session at spec-creation time. ``run``/``submit``
            initialize the run through this backend, so a spec created on
            one session's backend is rejected by a handle bound to a
            different (non-equal) backend before any state exists.
        invoker: The execution backend captured at creation -- ``None``
            when nothing was set. Direct execution resolves an explicit
            argument, then this captured value, then the lazy local
            subprocess fallback. A handle call treats ``None`` as no
            contributed spec invoker before consulting its current defaults.
    """

    config: C
    tool: Tool[C, R]
    state_backend: RunStateBackend
    invoker: Invoker | None = None

    def run(
        self,
        *,
        invoker: Invoker | None = None,
        max_concurrency: int = 1,
        print_progress: bool = False,
        dry_run: bool = False,
        poll_interval_seconds: float = _POLL_INTERVAL_SECONDS,
    ) -> ToolRun[R]:
        """Execute this spec synchronously, blocking until it is terminal.

        The spec's own frozen fields resolve the execution: its
        snapshotted state backend is the run's backend, and its captured
        invoker is the execution backend unless an explicit ``invoker``
        overrides it. Call-time session defaults never apply to a spec:
        defaults were resolved once, at creation.

        Usage:
            ``run = spec.run()``

        Args:
            invoker: Explicit execution backend overriding the spec's
                captured invoker for this call.
            max_concurrency: The maximum number of steps to execute
                concurrently (an unbatched spec schedules exactly one
                step; a batched spec schedules its whole split).
            print_progress: Print progress messages while polling.
            dry_run: Validate and plan without executing or consulting
                the state backend.
            poll_interval_seconds: Seconds between coordinator poll passes
                while work remains active; must be a finite positive
                number. Defaults to 5.0 seconds.

        Returns:
            A read-only :class:`~empiroar.workflows.runs.ToolRun` typed
            by this spec's tool; ``run`` returns only after every step
            is terminal.

        Raises:
            InvalidConfigurationError: If a keyword setting is invalid,
                or (for the local fallback) no ``empiroar`` executable is
                on ``PATH`` -- raised here, at execution time, because
                the local invoker is constructed lazily only when no
                other invoker resolved.
        """
        return _execute(
            mode="run",
            spec=self,
            invoker=invoker,
            max_concurrency=max_concurrency,
            print_progress=print_progress,
            dry_run=dry_run,
            poll_interval_seconds=poll_interval_seconds,
        )

    def submit(
        self,
        *,
        invoker: Invoker | None = None,
        max_concurrency: int = 1,
        print_progress: bool = False,
        dry_run: bool = False,
        poll_interval_seconds: float = _POLL_INTERVAL_SECONDS,
    ) -> ToolRun[R]:
        """Run this spec asynchronously on one background coordinator thread.

        Preflight and run-state initialization complete synchronously in
        the caller thread (so input and configuration errors raise here,
        before any thread exists); coordination then transfers to a
        single dedicated non-daemon thread and the run is returned
        immediately.

        Usage:
            ``run = spec.submit()``

        Args:
            invoker: Explicit execution backend overriding the spec's
                captured invoker for this call.
            max_concurrency: The maximum number of steps to execute
                concurrently.
            print_progress: Print progress messages while polling.
            dry_run: Validate and plan without executing or consulting
                the state backend.
            poll_interval_seconds: Seconds between coordinator poll passes
                while work remains active; must be a finite positive
                number. Defaults to 5.0 seconds.

        Returns:
            A :class:`~empiroar.workflows.runs.ToolRun` carrying a
            private completion observer whose wait re-raises any
            coordinator failure (``poll_for_completion``).

        Raises:
            InvalidConfigurationError: Under the same conditions as
                :meth:`run`, raised synchronously before any thread is
                created.
        """
        return _execute(
            mode="submit",
            spec=self,
            invoker=invoker,
            max_concurrency=max_concurrency,
            print_progress=print_progress,
            dry_run=dry_run,
            poll_interval_seconds=poll_interval_seconds,
        )

    def with_invoker(self, invoker: Invoker) -> Self:
        """Return a frozen copy of this spec bound to one invoker.

        The original spec is unchanged; the copy's captured invoker wins
        over every default during execution, exactly like a spec created
        while that invoker was the session default.

        Usage:
            ``exec_spec = spec.with_invoker(GcpBatchInvoker(...))``

        Args:
            invoker: The execution backend to capture; validated
                structurally here so a broken invoker fails at capture
                time rather than at execution time.

        Returns:
            One new frozen spec; every other field is carried over.

        Raises:
            TypeError: If ``invoker`` does not provide the invoker
                surface (``submit``/``poll``/``result``/``cancel``/
                ``to_config`` and a non-empty ``executable``).
        """
        _require_invoker_surface(invoker)
        return dataclasses.replace(self, invoker=invoker)

    def planned_steps(self) -> Steps[C]:
        """Return the single-step ``Steps`` collection this spec runs as.

        Side-effect free: no state reservation, no command construction,
        no submission. The value uses the same positional index key the
        coordinator assigns when this spec executes alone
        (``{tool}-00000``), so planning is exactly what a later
        ``run``/``submit`` of this spec would schedule.

        Usage:
            ``keys = spec.planned_steps().step_keys``

        Returns:
            One :class:`~empiroar.workflows.batching.Steps` collection
            holding this spec's config alone, with empty raw-input
            provenance.
        """
        return Steps.from_raw(tool=self.tool.name, configs=(self.config,))

    def to_dict(self) -> dict[str, JSONValue]:
        """Return this spec as one strict, newly owned JSON document.

        The document is the spec's portable form -- the exact outer shape
        ``{"schema_version": 1, "tool_name": ..., "config": ...,
        "batching": ..., "invoker": ..., "state_backend": ...}`` -- built
        entirely from freshly constructed plain JSON containers (no
        container is shared with the spec or an earlier document) and
        validated with :func:`~empiroar.workflows.model.is_json`, so it
        always survives ``json.dumps`` unchanged. An unresolved invoker
        (``None``) stays unresolved: the document records ``null`` and
        never constructs the local fallback. A captured built-in invoker
        records its own self-describing config, batching options record
        the model's own JSON dump, and the snapshotted state backend
        records its normalized durable root.

        Usage:
            ``document = spec.to_dict()``

        Returns:
            One newly owned ``dict`` of strict JSON values describing this
            spec completely.

        Raises:
            TypeError: If the spec carries a concrete invoker or state
                backend no document can represent -- only the two built-in
                invokers and the durable JSON backend serialize; the error
                names the unsupported concrete type.
            InvalidConfigurationError: If a component's emitted values are
                not strict JSON data (never true for generated configs and
                validated batching options; the guard keeps the document
                contract total).
        """
        options = _stored_batching_options(self)
        document: dict[str, JSONValue] = {
            "schema_version": SPEC_SCHEMA_VERSION,
            "tool_name": self.tool.name,
            "config": cast("dict[str, JSONValue]", dict(self.config.to_dict())),
            "batching": _batching_config_for_document(options),
            "invoker": _invoker_config_for_document(self.invoker),
            "state_backend": _state_backend_config_for_document(self.state_backend),
        }
        if not is_json(document):
            raise InvalidConfigurationError(
                "a serialized spec document must be strict JSON data "
                "(string keys, finite numbers, only nested objects, arrays, "
                "and scalars); the spec's config or batching options "
                "emitted non-JSON values"
            )
        return document

    @classmethod
    def from_dict(cls, data: Mapping[str, JSONValue]) -> ToolRunSpec[Any, Any]:
        """Reconstruct one executable spec from its serialized JSON document.

        The strict inverse of :meth:`to_dict`: the document must carry
        exactly the v1 key set and exactly the integer schema version,
        every nested entry must match its own exact shape, and every
        reference resolves through a closed decoder -- the tool table in
        :mod:`empiroar.workflows.tools.registry`, the invoker registry in
        :mod:`empiroar.workflows.invokers`, and the one durable state
        backend. Nothing recorded in the document is ever imported or
        executed. The generated config is rebuilt through the tool's own
        config class (``tool.config_type(**config)``), batching is rebuilt
        only for the one batchable tool, and the reconstructed JSON backend
        becomes the spec's snapshotted backend -- no
        :class:`~empiroar.workflows.session.SessionContext` is created,
        consulted, or cached. Decoding is credential-free and creates no
        run state; a recorded local executable is merely revalidated to
        still exist. Every rejection happens here, during decode.

        Usage:
            ``spec = ToolRunSpec.from_dict(json.loads(document_json))``

        Args:
            data: The mapping a previous ``to_dict()`` call (or its plain
                ``json.loads`` form) produced; copied, never mutated.

        Returns:
            The executable spec: the batchable runtime subtype for the one
            batchable tool, otherwise the base spec. The return type is
            ``ToolRunSpec[Any, Any]`` because identity comes from the
            document; typed construction returns through
            ``ctx.tools.<tool>(...)``.

        Raises:
            InvalidConfigurationError: If the document is not a mapping,
                carries extra or missing keys, an unsupported schema
                version, an unknown tool identity, a malformed config, an
                unknown or tool-incompatible batching entry, or an
                unsupported state backend.
        """
        # The registry imports this module to build handles, so this lookup
        # lives inside the method -- the same documented cycle break
        # ``_execute`` uses for the session bridge. By the time any spec
        # decodes, the registry is fully loaded.
        from empiroar.workflows.tools.registry import _decode_tool_binding

        if not isinstance(data, Mapping):
            raise InvalidConfigurationError(
                "a serialized spec must be a mapping of JSON values, got "
                f"{type(data).__name__}"
            )
        document_keys = set(data)
        if document_keys != _SPEC_DOCUMENT_KEYS:
            unknown = sorted(document_keys - _SPEC_DOCUMENT_KEYS)
            missing = sorted(_SPEC_DOCUMENT_KEYS - document_keys)
            details: list[str] = []
            if unknown:
                details.append(f"unknown keys {unknown}")
            if missing:
                details.append(f"missing keys {missing}")
            raise InvalidConfigurationError(
                "a serialized spec document must carry exactly the keys "
                f"{sorted(_SPEC_DOCUMENT_KEYS)}; " + "; ".join(details)
            )

        version = data["schema_version"]
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version != SPEC_SCHEMA_VERSION
        ):
            raise InvalidConfigurationError(
                f"unsupported spec schema_version {version!r}; this package "
                f"reads schema version {SPEC_SCHEMA_VERSION} documents only"
            )

        tool_name = data["tool_name"]
        if not isinstance(tool_name, str) or not tool_name:
            raise InvalidConfigurationError(
                "serialized spec tool_name must be a non-empty string naming "
                "a generated tool"
            )
        binding = _decode_tool_binding(tool_name)

        config_document = data["config"]
        if not isinstance(config_document, Mapping):
            raise InvalidConfigurationError(
                "serialized spec config must be a mapping of the generated "
                f"config's fields, got {type(config_document).__name__}"
            )
        try:
            config = binding.tool.config_type(**config_document)
        except (TypeError, ValueError) as error:
            # Generated constructors are implemented across the PyO3/Python
            # boundary and expose ordinary TypeError/ValueError failures. The
            # serialized-document boundary normalizes those implementation
            # details so callers need only one documented decode exception.
            raise InvalidConfigurationError(
                f"serialized spec generated config is invalid: {error}"
            ) from error

        invoker_document = data["invoker"]
        invoker: Invoker | None = None
        if invoker_document is not None:
            if not isinstance(invoker_document, Mapping):
                raise InvalidConfigurationError(
                    "serialized spec invoker must be a mapping carrying a "
                    f"'type' discriminator, got {type(invoker_document).__name__}"
                )
            invoker = invoker_from_config(invoker_document)

        state_backend = _state_backend_from_document(data["state_backend"])
        options = _batching_from_document(
            data["batching"], tool_name=tool_name, batching=binding.batching
        )

        if binding.batching is None:
            return ToolRunSpec(
                config=config,
                tool=binding.tool,
                state_backend=state_backend,
                invoker=invoker,
            )
        return BatchableToolRunSpec(
            config=config,
            tool=binding.tool,
            state_backend=state_backend,
            invoker=invoker,
            _batching=binding.batching,
            _batching_options=options,
        )


#: The mixed steps input every execution entry point accepts: one bare
#: config, one spec, a facade's ``Steps[C]``, or a sequence mixing configs
#: and specs. Shared by the tool registry, the session bridge, and the
#: coordinator so all three name one vocabulary.
ToolHandleSteps: TypeAlias = (
    C | ToolRunSpec[C, R] | Steps[C] | Sequence[C | ToolRunSpec[C, R]]
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class BatchableToolRunSpec(ToolRunSpec[C, R], Generic[C, R, BP, B]):
    """One frozen run specification of a tool whose configs can be split.

    The value calling a *batchable* tool handle returns;
    GWAS is the one batchable tool. Until :meth:`batched` is called
    the value is exactly the base :class:`ToolRunSpec` -- it plans one
    positional step, mixes with raw configs and other specs, and executes
    like any other unbatched spec. Calling :meth:`batched` stores one
    validated options model on a new frozen spec whose
    :meth:`planned_steps` and ``run``/``submit`` delegate to the model's
    own split: the batcher's human-readable step keys and the
    ``{"strategy": ..., "options": ...}`` provenance are the model's, with
    no copied batching algorithm or field schema here.

    Usage:
        >>> spec = ctx.tools.gwas(
        ...     "genotypes.roar", "phenotypes.parquet", "out"
        ... )                                   # unbatched: base behavior
        >>> plan = spec.batched(chroms_per_batch=1).planned_steps()
        >>> run = spec.batched(chroms_per_batch=1).run()

    Args:
        config: Inherited from :class:`ToolRunSpec` -- the complete
            generated config this run (or its split) executes.
        tool: Inherited; the exact ``Config.tool()`` descriptor.
        state_backend: Inherited; the backend snapshotted at creation.
        invoker: Inherited; the invoker captured at creation, or ``None``.
        _batching: The real batching-options model class (``GwasBatching``
            for GWAS), carried from the handle so :meth:`batched`
            constructs and validates options through the model's own
            constructor signature rather than a mirrored field schema.
        _batching_options: The validated options model :meth:`batched`
            stored, or ``None`` while the spec is unbatched. Stored as the
            model value itself, never its dictionary dump.
    """

    _batching: Callable[BP, B]
    _batching_options: B | None = None

    def batched(self, *args: BP.args, **kwargs: BP.kwargs) -> Self:
        """Store validated batching options on one new frozen spec.

        The arguments are the batching model's own constructor
        parameters (carried through ``ParamSpec`` from the real model
        class, never mirrored), so validation happens immediately through
        the model itself -- an unknown or invalid option raises here, at
        composition time, not at execution time. The call is
        whole-value replacement semantics: the returned spec carries
        exactly the options of this call (fields omitted here fall back
        to the model's own defaults, never to a previous call's values),
        and neither the original spec nor any earlier batched value is
        mutated. A batched spec executes only by itself.

        Usage:
            ``batched = spec.batched(sample_sets_per_batch=2)``

        Args:
            *args: Positional arguments of the batching model's
                constructor, verbatim.
            **kwargs: Keyword arguments of the batching model's
                constructor, verbatim.

        Returns:
            One new frozen batchable spec carrying the validated options;
            every other field is carried over.

        Raises:
            ValueError: If the options model rejects the arguments
                (``pydantic.ValidationError`` is a ``ValueError``
                subclass).
        """
        options = self._batching(*args, **kwargs)
        return dataclasses.replace(self, _batching_options=options)

    def planned_steps(self) -> Steps[C]:
        """Return the keyed steps this spec runs as, side-effect free.

        With batching options stored, the plan is the options model's own
        validated split of this spec's config -- the same keyed steps and
        provenance the facade's ``split`` returns, with no state
        reservation, command construction, or submission. Without
        options, the base single positional step is planned.

        Usage:
            ``keys = spec.batched(chroms_per_batch=1).planned_steps().step_keys``

        Returns:
            One :class:`~empiroar.workflows.batching.Steps` collection:
            the options model's split when options are stored, otherwise
            the base singleton step.
        """
        if self._batching_options is not None:
            return self._batching_options.split(self.config)
        # Explicit base-method call, not zero-arg ``super()``: the
        # ``slots=True`` dataclass decorator recreates this class object
        # (to add the subclass slots), and the original class body's
        # ``__class__`` cell keeps pointing at the discarded pre-recreation
        # class, which makes ``super().__init__``-style zero-argument
        # calls raise ``TypeError`` on every instance of the recreated
        # class. Naming the base method is version-independent and keeps
        # the slotted frozen layout.
        return ToolRunSpec.planned_steps(self)


# ---------------------------------------------------------------------------
# serialization codecs: strict JSON documents in both directions
# ---------------------------------------------------------------------------


def _invoker_config_for_document(
    invoker: Invoker | None,
) -> dict[str, JSONValue] | None:
    """Encode one captured invoker as its self-describing JSON config.

    ``None`` -- the unresolved lazy local fallback -- stays ``None``: a
    document never constructs the fallback, so a spec serialized without
    an invoker decodes without one and still needs no local binary until
    it executes. A captured invoker serializes only if it is one of the
    two built-in classes, whose ``to_config`` emits the stable ``type``
    discriminator and exact field set the closed invoker decoder
    (``invoker_from_config``) is the strict inverse of.

    Args:
        invoker: The spec's captured invoker, or ``None``.

    Returns:
        One newly owned config mapping, or ``None`` for no invoker.

    Raises:
        TypeError: If the invoker is not one of the two built-in classes
            (the error names its concrete type): a custom invoker's config
            could never be decoded by the closed registry, so encoding it
            would produce a document this package cannot read back.
    """
    if invoker is None:
        return None
    if type(invoker) is SubprocessInvoker:
        return dict(invoker.to_config())
    # Check the stable built-in name before the static import so an arbitrary
    # custom invoker is rejected without loading the GCP SDK chain. The
    # identity check after import is still authoritative: a custom class that
    # merely copies the built-in name must not enter the closed codec.
    if type(invoker).__name__ == "GcpBatchInvoker":
        from empiroar.workflows.invokers.gcp.batch import GcpBatchInvoker

        if type(invoker) is GcpBatchInvoker:
            return dict(invoker.to_config())
    raise TypeError(
        f"cannot serialize a spec with invoker of unsupported type "
        f"{type(invoker).__name__}: only the built-in SubprocessInvoker and "
        "GcpBatchInvoker are serializable"
    )


def _state_backend_config_for_document(
    state_backend: RunStateBackend,
) -> dict[str, JSONValue]:
    """Encode the snapshotted state backend as its JSON config.

    Args:
        state_backend: The backend the spec snapshotted at creation.

    Returns:
        One mapping naming the durable JSON backend and its normalized
        state root -- a machine-local path recorded verbatim; replaying
        the document on another host means whatever that path means
        there.

    Raises:
        TypeError: If the backend is not the durable JSON backend (the
            error names its concrete type): ``InMemoryRunStateBackend`` is
            process-local and a custom backend has no closed decoder, so
            neither could be honored on decode.
    """
    if type(state_backend) is JsonRunStateBackend:
        # ``state_dir`` was normalized once, at backend construction, so
        # the recorded root is already the canonical spelling.
        return {
            "type": _STATE_BACKEND_TYPE,
            "state_dir": state_backend.state_dir,
        }
    raise TypeError(
        f"cannot serialize a spec snapshotted on state backend of "
        f"unsupported type {type(state_backend).__name__}: only "
        "JsonRunStateBackend is serializable"
    )


def _batching_config_for_document(options: Any) -> dict[str, JSONValue] | None:
    """Encode one spec's stored batching options as a JSON entry.

    Args:
        options: The validated batching-options model a batched spec
            stores (``GwasBatching``) -- read back as ``Any`` from
            the stored-options slot, because the ``_BatchingOptions``
            protocol pins only the split contract, not the pydantic JSON
            surface -- or ``None`` for every unbatched spec.

    Returns:
        ``None`` for no options, otherwise a mapping carrying the
        model's exact class name as its ``type`` discriminator and the
        model's own JSON dump as its ``options`` -- the same dump the
        split provenance records, so the document and any executed run
        describe the same batch sizes.
    """
    if options is None:
        return None
    return {
        "type": type(options).__name__,
        "options": options.model_dump(mode="json"),
    }


def _state_backend_from_document(value: object) -> JsonRunStateBackend:
    """Decode the document's state-backend entry through the public class.

    Args:
        value: The ``state_backend`` entry of a serialized spec document.

    Returns:
        One freshly constructed durable JSON backend. The public
        constructor re-normalizes the recorded root, so the decoded spec
        reserves state under the canonical spelling of the same location.

    Raises:
        InvalidConfigurationError: If the entry is not a mapping with
            exactly the recorded keys, names a backend other than the
            durable JSON backend, or its ``state_dir`` is not a non-empty
            string.
    """
    if not isinstance(value, Mapping) or set(value) != _STATE_BACKEND_CONFIG_KEYS:
        raise InvalidConfigurationError(
            "serialized spec state_backend must be a mapping with exactly "
            f"the keys {sorted(_STATE_BACKEND_CONFIG_KEYS)}"
        )
    backend_type = value["type"]
    if backend_type != _STATE_BACKEND_TYPE:
        raise InvalidConfigurationError(
            f"unsupported state backend type {backend_type!r}; only "
            f"{_STATE_BACKEND_TYPE!r} is serializable"
        )
    state_dir = value["state_dir"]
    if not isinstance(state_dir, str) or not state_dir:
        raise InvalidConfigurationError(
            "serialized spec state_backend state_dir must be a non-empty string"
        )
    return JsonRunStateBackend(state_dir=state_dir)


def _batching_from_document(
    value: object,
    *,
    tool_name: str,
    batching: Callable[..., Any] | None,
) -> Any:
    """Decode the document's batching entry through the tool's own model.

    Args:
        value: The ``batching`` entry of a serialized spec document --
            ``None`` for an unbatched spec.
        tool_name: The recorded tool identity, already resolved through
            the closed registry; used to reject options recorded for a
            tool that has no batching.
        batching: The tool's batching-options model class from the same
            closed registry lookup (``GwasBatching`` for GWAS), or
            ``None`` when the tool is not batchable.

    Returns:
        ``None`` for an unbatched spec, otherwise one freshly validated
        options model constructed through the model's own constructor --
        the same validation ``.batched(...)`` applies, so an unknown or
        malformed option fails here, during decode.

    Raises:
        InvalidConfigurationError: If the tool does not support batching,
            the entry is not a mapping with exactly the recorded keys, the
            ``type`` discriminator is not the one batching model, or the
            options value is not a mapping, or the batching model rejects
            the reconstructed options.
    """
    if value is None:
        return None
    if batching is None:
        raise InvalidConfigurationError(
            f"tool {tool_name!r} does not support batching; only the gwas "
            "tool records batching options in a serialized spec"
        )
    if not isinstance(value, Mapping) or set(value) != _BATCHING_CONFIG_KEYS:
        raise InvalidConfigurationError(
            "serialized spec batching must be a mapping with exactly the "
            f"keys {sorted(_BATCHING_CONFIG_KEYS)}"
        )
    batch_type = value["type"]
    if batch_type != _BATCHING_TYPE:
        raise InvalidConfigurationError(
            f"unknown batching type {batch_type!r}; supported batching "
            f"types: [{_BATCHING_TYPE!r}]"
        )
    options = value["options"]
    if not isinstance(options, Mapping):
        raise InvalidConfigurationError(
            "serialized spec batching options must be a mapping of the "
            f"batching model's fields, got {type(options).__name__}"
        )
    try:
        return batching(**options)
    except (TypeError, ValueError) as error:
        # Pydantic validation errors and constructor signature errors are
        # implementation details of the batching model. Normalize them at
        # the same untrusted-document boundary as generated config errors.
        raise InvalidConfigurationError(
            f"serialized spec batching options are invalid: {error}"
        ) from error


def _stored_batching_options(
    spec: ToolRunSpec[Any, Any],
) -> _BatchingOptions[Any] | None:
    """Return the validated batching options ``spec`` carries, or ``None``.

    The session bridge's batched-input discriminator. A spec is *batched*
    exactly when it stores options -- never merely by being a batchable
    class, because an unbatched GWAS spec must mix like any other
    unbatched spec. The lookup reads the stored value rather than using
    the batchable subclass alone as the discriminator because an
    unbatched instance of that subclass has no expanded plan.

    Args:
        spec: The candidate spec input element.

    Returns:
        The stored options model, or ``None`` for every unbatched spec.
    """
    if isinstance(spec, BatchableToolRunSpec):
        return spec._batching_options
    return None


def _execute(
    *,
    mode: _ExecutionMode,
    spec: ToolRunSpec[C, R],
    invoker: Invoker | None,
    max_concurrency: int,
    print_progress: bool,
    dry_run: bool,
    poll_interval_seconds: float = _POLL_INTERVAL_SECONDS,
) -> ToolRun[R]:
    """Bridge one spec execution to the shared session normalizer.

    The import stays inside this function on purpose: ``session`` imports
    ``specs`` at module level (its normalizer unwraps spec values), so a
    module-level import here would be a cycle. By the time any spec
    executes, ``session`` is fully loaded.
    """
    from empiroar.workflows.session import _execute_tool

    return _execute_tool(
        tool=spec.tool,
        steps=(spec,),
        invoker=invoker,
        state_backend=spec.state_backend,
        mode=mode,
        max_concurrency=max_concurrency,
        print_progress=print_progress,
        dry_run=dry_run,
        poll_interval_seconds=poll_interval_seconds,
    )
