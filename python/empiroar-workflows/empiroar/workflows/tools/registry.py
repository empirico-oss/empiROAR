"""The closed registry of session-scoped handles to the generated tools.

``tools.registry`` owns the per-tool facade layer of the session surface:
one handle plain attribute per generated empiroar tool, built at
:class:`~empiroar.workflows.session.SessionContext` construction from the
real generated config classes (never from mirrored signatures or code
generation). The registry is closed by construction -- there is no
registration, mutation, or lookup API -- because the tool set is exactly
the set the extension generates, and the closed results-reader table in
``empiroar.results.results`` is the non-codegen completeness oracle the
registry test compares against. GWAS is the one batchable tool: its
attribute is a :class:`BatchableToolHandle`, every other attribute a
plain :class:`ToolHandle`, so the fluent ``.batched(...)`` chain exists
exactly where a validated split exists and nowhere else.

Each attribute name is its tool's clap token with hyphens mapped to
underscores -- the Python spelling (``pca-project`` -> ``pca_project``,
``variant-filter`` -> ``variant_filter``, ``variant-qc`` -> ``variant_qc``,
``ld-prune`` -> ``ld_prune``, ``ld-clump`` -> ``ld_clump``, ``pheno-assoc``
-> ``pheno_assoc``, ``sample-qc`` -> ``sample_qc``) -- so
the attribute-to-tool mapping is a bijection and ``handle.tool.name``
always carries the persisted identity.

The module also backs the decode side of spec serialization with a
private closed lookup (``_decode_tool_binding``): a frozen table mapping
each tool identity to its descriptor and, for the one batchable tool, its
batching-options model class. It is built from the same generated classes
as the handles and resolved nowhere else, so a serialized spec can only
ever decode back through this registry -- never through a dynamic import
or a user-supplied tool.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Generic, ParamSpec, cast

from empiroar.core import (
    FinemapSusiexConfig,
    BurdenConfig,
    ConvertConfig,
    GrmConfig,
    GwasConfig,
    GwasFilterConfig,
    HailFilterConfig,
    KingConfig,
    LdClumpConfig,
    LdConfig,
    LdPruneConfig,
    MetaConfig,
    MrConfig,
    MulticomboConfig,
    PcaConfig,
    PhenoAssocConfig,
    ProjectionConfig,
    SampleConfig,
    SampleQcConfig,
    Tool,
    VariantFilterConfig,
    VariantQcConfig,
    WgrConfig,
)

from empiroar.workflows.batching import Steps
from empiroar.workflows.exceptions import InvalidConfigurationError
from empiroar.workflows.executors import _POLL_INTERVAL_SECONDS
from empiroar.workflows.invokers.gcp.placement import (
    DefaultPoolStrategy,
    PlacementStrategy,
)
from empiroar.workflows.specs import (
    BP,
    B,
    BatchableToolRunSpec,
    C,
    R,
    ToolHandleSteps,
    ToolRunSpec,
    _BatchingOptions,
    _stored_batching_options,
)
from empiroar.workflows.tools.gwas.gwas import GwasBatching

if TYPE_CHECKING:
    from empiroar.workflows.invokers.interfaces import Invoker
    from empiroar.workflows.runs import ToolRun
    from empiroar.workflows.session import SessionContext

#: The generated config constructor's parameters, solved from the real
#: generated class when a handle is built (never hand-copied), so
#: calling the handle (``__call__``) accepts exactly the arguments the
#: config class does.
P = ParamSpec("P")


class ToolHandle(Generic[P, C, R]):
    """One stable session-bound handle to a single generated tool.

    A handle is the caller-facing name for "this session's ``gwas``" (or
    any other tool): it creates frozen :class:`ToolRunSpec` values when
    called directly (``ctx.tools.gwas(...)``; :meth:`config` is the
    deprecated spelling), executes raw configs, specs, and batching
    ``Steps`` through :meth:`run`/:meth:`submit`, holds this tool's
    default invoker, and serves as a typed selector for session run
    lookup.

    The handle owns no execution state: it delegates every internal step
    to its :class:`~empiroar.workflows.session.SessionContext`, which resolves
    defaults, validates mixed inputs, and builds one coordinator per execution.

    Usage:
        >>> ctx = get_session_context()
        >>> spec = ctx.tools.gwas("genotypes.roar", "phenotypes.parquet", "out")
        >>> run = ctx.tools.gwas.run(spec)          # ToolRun[GwasResults]
        >>> dataset_run = ctx.tools.convert.run(one_convert_config)
        >>>

    Args:
        config_type: The generated config class this tool runs.
        tool: The exact ``Config.tool()`` descriptor, carrying the tool
            identity, output reader, and typed results binding ``R``.
        context: The owning session; resolves defaults, snapshots, and
            execution. The handle keeps no other collaborators.
    """

    __slots__ = ("_config_type", "_tool", "_context")

    def __init__(
        self,
        *,
        config_type: Callable[P, C],
        tool: Tool[C, R],
        context: SessionContext,
    ) -> None:
        """Store the generated config class, its tool, and the session.

        Args:
            config_type: The generated config class; called by
                :meth:`__call__` with the caller's arguments verbatim.
            tool: The exact tool descriptor (identity, output reader,
                and the results type the handle's executions return).
            context: The session this handle belongs to; never ``None``
                and never shared across sessions.
        """
        self._config_type = config_type
        self._tool = tool
        self._context = context

    @property
    def tool(self) -> Tool[C, R]:
        """The exact generated tool descriptor this handle is bound to.

        The single identity source for the handle: the name matches the
        persisted ``tool_name``, the config type is the exact class
        executions accept, and the results binding is the reader this
        handle's runs open.
        """
        return self._tool

    @property
    def name(self) -> str:
        """The persisted tool identity this handle is bound to.

        The closed lookup key for typed selectors: it equals the
        ``tool_name`` a run's plan records, so handle-based session lookup
        and group filtering compare exactly this value.
        """
        return self._tool.name

    def placement_strategy(self) -> PlacementStrategy:
        """Return the placement walk this handle uses.

        Plain tools always walk the ranked pool with the planned argv
        unchanged.
        """
        return DefaultPoolStrategy()

    def _placement_strategy_for(
        self, steps: ToolHandleSteps[C, R]
    ) -> PlacementStrategy:
        """Resolve placement for ``steps``; :class:`BatchableToolHandle` replaces this."""
        return self.placement_strategy()

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> ToolRunSpec[C, R]:
        """Create one frozen run specification for this tool.

        Calling the handle directly constructs one spec from the
        generated config constructor's own parameters: this callable form
        is the preferred spelling, and the deprecated :meth:`config`
        delegates here.

        Usage:
            >>> spec = ctx.tools.gwas("genotypes.roar", "phenotypes.parquet", "out")

        Args:
            *args: Positional arguments of the generated config
                constructor, verbatim.
            **kwargs: Keyword arguments of the generated config
                constructor, verbatim.

        Returns:
            One frozen :class:`~empiroar.workflows.specs.ToolRunSpec`
            over the constructed config, typed by this tool's config and
            results classes.
        """
        config = self._config_type(*args, **kwargs)
        return self._context._create_spec(tool=self._tool, config=config)

    def config(self, *args: P.args, **kwargs: P.kwargs) -> ToolRunSpec[C, R]:
        """Deprecated: call the handle directly instead.

        .. deprecated::
            Use ``ctx.tools.<tool>(...)`` -- the handle's callable form
            (:meth:`__call__`) -- rather than ``ctx.tools.<tool>.config(...)``.
            This method emits a :class:`DeprecationWarning` and will be
            removed in a future release.

        Args:
            *args: Positional arguments of the generated config
                constructor, verbatim.
            **kwargs: Keyword arguments of the generated config
                constructor, verbatim.

        Returns:
            One frozen :class:`~empiroar.workflows.specs.ToolRunSpec`
            over the constructed config, typed by this tool's config and
            results classes.
        """
        warnings.warn(
            "ToolHandle.config(...) is deprecated; call the handle directly, "
            "e.g. ctx.tools.gwas(...) instead of ctx.tools.gwas.config(...)",
            DeprecationWarning,
            stacklevel=2,
        )
        return self(*args, **kwargs)

    def run(
        self,
        steps: ToolHandleSteps[C, R],
        *,
        invoker: Invoker | None = None,
        max_concurrency: int = 1,
        print_progress: bool = False,
        dry_run: bool = False,
        poll_interval_seconds: float = _POLL_INTERVAL_SECONDS,
        placement_strategy: PlacementStrategy | None = None,
    ) -> ToolRun[R]:
        """Execute this tool synchronously, blocking until the run has reached a terminal state.

        Accepts one raw config, one spec, one batching facade's ``Steps``
        collection, or a sequence of configs or specs.
        Every config becomes its own independently scheduled step;
        One call creates exactly one multi-step :class:`~empiroar.workflows.runs.ToolRun` object.

        Usage:
            >>> run = ctx.tools.convert.run(one_config)
            >>> run = ctx.tools.gwas.run([cfg, spec])
            >>> run = ctx.tools.gwas.run(GwasBatching(...).split(cfg))

        Args:
            steps: The steps input: one raw config, one spec, one
                ``Steps`` collection, or a sequence of raw configs and
                specs for this tool.
            invoker: Explicit execution backend for this call; wins over
                every spec-carried and default invoker and skips the
                distinct-spec-invoker conflict check.
            max_concurrency: The maximum number of steps to execute
                concurrently.
            print_progress: Print progress messages while polling.
            dry_run: Validate and plan without executing or consulting
                the state backend.
            poll_interval_seconds: Seconds between coordinator poll passes
                while work remains active; must be a finite positive
                number. Defaults to 5.0 seconds.
            placement_strategy: Explicit placement walk for this call, e.g.
                a :class:`~empiroar.workflows.tools.gwas.sizing.GwasPhenotypeStrategy`;
                wins over the strategy a batched input would plan. ``None``
                keeps the handle's own choice. Only invokers that expose a
                placement walk (``GcpBatchInvoker``) consult it.

        Returns:
            A read-only :class:`~empiroar.workflows.runs.ToolRun` typed
            by this tool's results binding, returned only after every
            step is terminal.

        Raises:
            ValueError: If a spec is for another tool, a raw config's
                exact class differs from this tool's, a spec snapshots a
                state backend other than the session's, the specs carry
                more than one distinct invoker with no explicit
                ``invoker``, or a batched spec is combined with any other
                entry (a batched spec executes only by itself) -- always
                before any state or submission.
            InvalidConfigurationError: For the same invalid-input
                conditions the underlying coordinator rejects (empty
                input, mixed exact config types, differing output paths),
                or when the lazily constructed local fallback finds no
                ``empiroar`` executable on ``PATH``.
        """
        return self._context._execute(
            tool=self._tool,
            steps=steps,
            invoker=invoker,
            mode="run",
            max_concurrency=max_concurrency,
            print_progress=print_progress,
            dry_run=dry_run,
            poll_interval_seconds=poll_interval_seconds,
            placement_strategy=(
                placement_strategy
                if placement_strategy is not None
                else self._placement_strategy_for(steps)
            ),
        )

    def submit(
        self,
        steps: ToolHandleSteps[C, R],
        *,
        invoker: Invoker | None = None,
        max_concurrency: int = 1,
        print_progress: bool = False,
        dry_run: bool = False,
        poll_interval_seconds: float = _POLL_INTERVAL_SECONDS,
        placement_strategy: PlacementStrategy | None = None,
    ) -> ToolRun[R]:
        """Run this tool asynchronously on one background coordinator thread.

        Users must call :meth:`~empiroar.workflows.runs.ToolRun.poll_for_completion`
        to wait for the run to complete before calling :meth:`~empiroar.workflows.runs.ToolRun.get_results`.

        Usage:
            >>> run = ctx.tools.gwas.submit(spec)
            >>> run.poll_for_completion(timeout=3600, poll_interval=5)
            >>> results = run.get_results()

        Args:
            steps: The steps input, exactly as documented on
                :meth:`run`.
            invoker: Explicit execution backend for this call.
            max_concurrency: The maximum number of steps to execute
                concurrently.
            print_progress: Print progress messages while polling.
            dry_run: Validate and plan without executing or consulting
                the state backend.
            poll_interval_seconds: Seconds between coordinator poll passes
                while work remains active; must be a finite positive
                number. Defaults to 5.0 seconds.
            placement_strategy: Explicit placement walk for this call, e.g.
                a :class:`~empiroar.workflows.tools.gwas.sizing.GwasPhenotypeStrategy`;
                wins over the strategy a batched input would plan. ``None``
                keeps the handle's own choice. Only invokers that expose a
                placement walk (``GcpBatchInvoker``) consult it.

        Returns:
            A :class:`~empiroar.workflows.runs.ToolRun` typed by this
            tool's results binding, carrying a private completion
            observer whose wait re-raises any coordinator failure.

        Raises:
            ValueError: Under the same conditions as :meth:`run`.
            InvalidConfigurationError: Under the same conditions as
                :meth:`run`, raised synchronously before any thread is
                created.
        """
        return self._context._execute(
            tool=self._tool,
            steps=steps,
            invoker=invoker,
            mode="submit",
            placement_strategy=(
                placement_strategy
                if placement_strategy is not None
                else self._placement_strategy_for(steps)
            ),
            max_concurrency=max_concurrency,
            print_progress=print_progress,
            dry_run=dry_run,
            poll_interval_seconds=poll_interval_seconds,
        )

    def set_default_invoker(self, invoker: Invoker | None) -> None:
        """Set this tool's default invoker, or clear it with ``None``.

        A tool default beats the session default during resolution but
        is beaten by an explicit execution argument and a spec's own
        invoker. Specs created after this call capture the new value;
        existing specs keep what they captured.

        Usage:
            ``ctx.tools.gwas.set_default_invoker(GcpBatchInvoker(...))``

        Args:
            invoker: The execution backend to make this tool's default,
                or ``None`` to clear it (falling back to the session
                default).
        """
        self._context._set_tool_default_invoker(
            tool_name=self._tool.name, invoker=invoker
        )

    def get_default_invoker(self) -> Invoker | None:
        """Return this tool's default invoker, or ``None`` if none is set.

        The pure getter of the tool level: it does not fall back to the
        session default (that resolution order is documented on
        execution; use the session getter to inspect the session level).
        """
        return self._context._get_tool_default_invoker(tool_name=self._tool.name)


class BatchableToolHandle(ToolHandle[P, C, R], Generic[P, C, R, BP, B]):
    """ToolHandle type that provides functionality for splitting a config into multiple batches,
        executing the batches as separate steps represented as a ToolRun object.

    Usage:
        >>> spec = ctx.tools.gwas(
        ...     "genotypes.roar", "phenotypes.parquet", "out"
        ... ).batched(chroms_per_batch=1)
        >>> run = spec.run()                     # the split, as one run
        >>> run = ctx.tools.gwas.run(GwasBatching(...).split(cfg))  # direct

    Args:
        config_type: The real generated config class this tool runs;
            its constructor's ``ParamSpec`` becomes ``P``.
        tool: The exact ``Config.tool()`` descriptor for that config.
        context: The owning session.
        batching: The real batching-options model class for this tool
            (``GwasBatching`` for GWAS). Its constructor's ``ParamSpec``
            becomes ``BP`` on the returned spec's ``.batched(...)``,
            again carried verbatim rather than mirrored.
    """

    __slots__ = ("_batching",)

    def __init__(
        self,
        *,
        config_type: Callable[P, C],
        tool: Tool[C, R],
        context: SessionContext,
        batching: Callable[BP, B],
    ) -> None:
        """Store the plain handle state plus the batching model class.

        Args:
            config_type: The generated config class; called by
                :meth:`__call__` with the caller's arguments verbatim.
            tool: The exact tool descriptor (identity, output reader,
                and the results type the handle's executions return).
            context: The session this handle belongs to.
            batching: The real batching-options model class stored on
                every spec this handle creates, so ``.batched`` can
                construct and validate options through the model itself.
        """
        super().__init__(config_type=config_type, tool=tool, context=context)
        self._batching = batching

    def placement_strategy(
        self, steps: ToolHandleSteps[C, R] | None = None
    ) -> PlacementStrategy:
        """Reconstruct the batched split's own placement strategy.

        The stored or provenance-reconstructed batching options model
        plans the strategy; with no batched input this is
        :class:`~empiroar.workflows.invokers.gcp.placement.DefaultPoolStrategy`.
        """
        options = self._batching_options_from(steps)
        if options is None:
            return DefaultPoolStrategy()
        return options.placement_strategy()

    def _placement_strategy_for(
        self, steps: ToolHandleSteps[C, R]
    ) -> PlacementStrategy:
        return self.placement_strategy(steps)

    def _batching_options_from(
        self, steps: ToolHandleSteps[C, R] | None
    ) -> _BatchingOptions[Any] | None:
        if steps is None:
            return None
        if isinstance(steps, Steps):
            raw = steps.provenance.get("options")
            if isinstance(raw, Mapping):
                # ``_batching`` is a ParamSpec constructor. Calling it with
                # ``**dict`` loses the parameter list, so construct through
                # the class object the provenance already names.
                model = getattr(self._batching, "__call__", self._batching)
                return cast("Any", model)(**dict(raw))
            return None
        if isinstance(steps, ToolRunSpec):
            return _stored_batching_options(steps)
        if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)):
            for item in steps:
                if isinstance(item, ToolRunSpec):
                    stored = _stored_batching_options(item)
                    if stored is not None:
                        return stored
                elif isinstance(item, Steps):
                    reconstructed = self._batching_options_from(item)
                    if reconstructed is not None:
                        return reconstructed
        return None

    def __call__(
        self, *args: P.args, **kwargs: P.kwargs
    ) -> BatchableToolRunSpec[C, R, BP, B]:
        """Create one frozen *batchable* run specification for this tool.

        Calling the handle directly creates the spec: the returned spec
        additionally carries this handle's batching-options model class
        -- ready for
        :meth:`~empiroar.workflows.specs.BatchableToolRunSpec.batched`,
        and behaving exactly like a plain spec until then. The spec
        snapshots the session's state backend and the invoker resolved
        at creation (tool default, else session default, else none).

        Usage:
            >>> spec = ctx.tools.gwas(
            ...     "genotypes.roar", "phenotypes.parquet", "out"
            ... ).batched(sample_sets_per_batch=1)

        Args:
            *args: Positional arguments of the generated config
                constructor, verbatim.
            **kwargs: Keyword arguments of the generated config
                constructor, verbatim.

        Returns:
            One frozen
            :class:`~empiroar.workflows.specs.BatchableToolRunSpec`
            over the constructed config, typed by this tool's config and
            results classes and the batching model.
        """
        config = self._config_type(*args, **kwargs)
        return self._context._create_spec(
            tool=self._tool, config=config, batching=self._batching
        )

    def config(
        self, *args: P.args, **kwargs: P.kwargs
    ) -> BatchableToolRunSpec[C, R, BP, B]:
        """Deprecated: call the handle directly instead.

        .. deprecated::
            Use ``ctx.tools.gwas(...)`` -- the handle's callable form
            (:meth:`__call__`) -- rather than
            ``ctx.tools.gwas.config(...)``. This method emits a
            :class:`DeprecationWarning` and will be removed in a future
            release.

        Args:
            *args: Positional arguments of the generated config
                constructor, verbatim.
            **kwargs: Keyword arguments of the generated config
                constructor, verbatim.

        Returns:
            One frozen
            :class:`~empiroar.workflows.specs.BatchableToolRunSpec`
            over the constructed config, typed by this tool's config and
            results classes and the batching model.
        """
        warnings.warn(
            "ToolHandle.config(...) is deprecated; call the handle directly, "
            "e.g. ctx.tools.gwas(...) instead of ctx.tools.gwas.config(...)",
            DeprecationWarning,
            stacklevel=2,
        )
        return self(*args, **kwargs)


class ToolRegistry:
    """The closed set of one handle per generated empiroar tool.

    The registry is constructed by :class:`~empiroar.workflows.session.SessionContext`.
    Users should not need to construct this object directly.

    Usage:
        >>> tool_handle =  ctx.tools.gwas
    """

    __slots__ = (
        "burden",
        "convert",
        "finemap_susiex",
        "grm",
        "gwas",
        "gwas_filter",
        "hail_filter",
        "king",
        "ld",
        "ld_clump",
        "ld_prune",
        "meta",
        "mr",
        "multicombo",
        "pca",
        "pca_project",
        "pheno_assoc",
        "sample",
        "sample_qc",
        "variant_filter",
        "variant_qc",
        "wgr",
    )

    def __init__(self, *, context: SessionContext) -> None:
        """Build every handle explicitly from the real generated classes.

        Each handle receives its tool's real generated config class
        (carrying the constructor's ``ParamSpec``) and its exact
        ``Tool`` descriptor from that class's own ``tool()`` classmethod,
        so identity and typing can never drift from the extension.

        Args:
            context: The owning session; stored by every handle.
        """
        self.gwas = BatchableToolHandle(
            config_type=GwasConfig,
            tool=GwasConfig.tool(),
            context=context,
            batching=GwasBatching,
        )
        self.meta = ToolHandle(
            config_type=MetaConfig, tool=MetaConfig.tool(), context=context
        )
        self.wgr = ToolHandle(
            config_type=WgrConfig, tool=WgrConfig.tool(), context=context
        )
        self.pca = ToolHandle(
            config_type=PcaConfig, tool=PcaConfig.tool(), context=context
        )
        # pca-project's generated config class is ProjectionConfig; the
        # attribute spelling is the clap token's hyphen-to-underscore
        # mapping, not the class name.
        self.pca_project = ToolHandle(
            config_type=ProjectionConfig, tool=ProjectionConfig.tool(), context=context
        )
        self.grm = ToolHandle(
            config_type=GrmConfig, tool=GrmConfig.tool(), context=context
        )
        self.king = ToolHandle(
            config_type=KingConfig, tool=KingConfig.tool(), context=context
        )
        self.convert = ToolHandle(
            config_type=ConvertConfig, tool=ConvertConfig.tool(), context=context
        )
        self.burden = ToolHandle(
            config_type=BurdenConfig, tool=BurdenConfig.tool(), context=context
        )
        self.variant_filter = ToolHandle(
            config_type=VariantFilterConfig,
            tool=VariantFilterConfig.tool(),
            context=context,
        )
        self.variant_qc = ToolHandle(
            config_type=VariantQcConfig, tool=VariantQcConfig.tool(), context=context
        )
        self.sample = ToolHandle(
            config_type=SampleConfig, tool=SampleConfig.tool(), context=context
        )
        self.sample_qc = ToolHandle(
            config_type=SampleQcConfig, tool=SampleQcConfig.tool(), context=context
        )
        self.ld = ToolHandle(
            config_type=LdConfig, tool=LdConfig.tool(), context=context
        )
        self.ld_prune = ToolHandle(
            config_type=LdPruneConfig, tool=LdPruneConfig.tool(), context=context
        )
        self.ld_clump = ToolHandle(
            config_type=LdClumpConfig, tool=LdClumpConfig.tool(), context=context
        )
        self.mr = ToolHandle(
            config_type=MrConfig, tool=MrConfig.tool(), context=context
        )
        self.gwas_filter = ToolHandle(
            config_type=GwasFilterConfig,
            tool=GwasFilterConfig.tool(),
            context=context,
        )
        self.hail_filter = ToolHandle(
            config_type=HailFilterConfig,
            tool=HailFilterConfig.tool(),
            context=context,
        )
        self.finemap_susiex = ToolHandle(
            config_type=FinemapSusiexConfig,
            tool=FinemapSusiexConfig.tool(),
            context=context,
        )
        self.multicombo = ToolHandle(
            config_type=MulticomboConfig,
            tool=MulticomboConfig.tool(),
            context=context,
        )
        self.pheno_assoc = ToolHandle(
            config_type=PhenoAssocConfig,
            tool=PhenoAssocConfig.tool(),
            context=context,
        )


# ---------------------------------------------------------------------------
# private decode metadata: the closed tool lookup behind spec serialization
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class _DecodeBinding:
    """The closed decode metadata for one generated tool identity.

    The serialization side of the registry: everything
    :meth:`~empiroar.workflows.specs.ToolRunSpec.from_dict` needs to rebuild
    a spec for one tool -- the exact descriptor (whose ``config_type`` is
    the generated config class and whose name is the persisted identity)
    and, for the one batchable tool, its batching-options model class.
    Built from the same generated classes as the handles above, so encode
    and decode can never disagree about which class a tool name means.
    """

    tool: Tool[Any, Any]
    #: The batching-options model class (``GwasBatching`` for GWAS), or
    #: ``None`` for every tool whose configs cannot be split.
    batching: Callable[..., Any] | None


#: The closed name-to-binding table every serialized spec decodes through.
#: Like the handle attributes, it is built explicitly from the generated
#: classes and exposes no registration or mutation surface; a name absent
#: from it is rejected rather than looked up anywhere else.
_DECODE_BINDINGS: Final[Mapping[str, _DecodeBinding]] = MappingProxyType(
    {
        "burden": _DecodeBinding(tool=BurdenConfig.tool(), batching=None),
        "convert": _DecodeBinding(tool=ConvertConfig.tool(), batching=None),
        "finemap-susiex": _DecodeBinding(
            tool=FinemapSusiexConfig.tool(), batching=None
        ),
        "grm": _DecodeBinding(tool=GrmConfig.tool(), batching=None),
        "gwas": _DecodeBinding(tool=GwasConfig.tool(), batching=GwasBatching),
        "gwas-filter": _DecodeBinding(tool=GwasFilterConfig.tool(), batching=None),
        "hail-filter": _DecodeBinding(tool=HailFilterConfig.tool(), batching=None),
        "king": _DecodeBinding(tool=KingConfig.tool(), batching=None),
        "ld": _DecodeBinding(tool=LdConfig.tool(), batching=None),
        "ld-clump": _DecodeBinding(tool=LdClumpConfig.tool(), batching=None),
        "ld-prune": _DecodeBinding(tool=LdPruneConfig.tool(), batching=None),
        "meta": _DecodeBinding(tool=MetaConfig.tool(), batching=None),
        "mr": _DecodeBinding(tool=MrConfig.tool(), batching=None),
        "multicombo": _DecodeBinding(tool=MulticomboConfig.tool(), batching=None),
        "pca": _DecodeBinding(tool=PcaConfig.tool(), batching=None),
        "pca-project": _DecodeBinding(tool=ProjectionConfig.tool(), batching=None),
        "pheno-assoc": _DecodeBinding(tool=PhenoAssocConfig.tool(), batching=None),
        "sample": _DecodeBinding(tool=SampleConfig.tool(), batching=None),
        "sample-qc": _DecodeBinding(tool=SampleQcConfig.tool(), batching=None),
        "variant-filter": _DecodeBinding(
            tool=VariantFilterConfig.tool(), batching=None
        ),
        "variant-qc": _DecodeBinding(tool=VariantQcConfig.tool(), batching=None),
        "wgr": _DecodeBinding(tool=WgrConfig.tool(), batching=None),
    }
)


def _decode_tool_binding(tool_name: str) -> _DecodeBinding:
    """Return the closed decode binding for one generated tool identity.

    The single tool-resolution step of spec decoding: a recorded identity
    is looked up in the static table and nowhere else -- no dynamic import,
    no plugin discovery, no ``tool_by_name`` pass-through -- so a document
    can only ever name one of the tools this registry was built from.
    Callers receive the descriptor and (for GWAS) the batching model class
    needed to reconstruct the exact runtime spec shape.

    Usage:
        ``binding = _decode_tool_binding(document["tool_name"])``

    Args:
        tool_name: The persisted tool identity (the clap token, e.g.
            ``"gwas"`` or ``"pca-project"``).

    Returns:
        The frozen decode binding for that identity.

    Raises:
        InvalidConfigurationError: If ``tool_name`` is not one of the
            generated tools this registry knows.
    """
    binding = _DECODE_BINDINGS.get(tool_name)
    if binding is None:
        raise InvalidConfigurationError(
            f"unknown tool_name {tool_name!r} in serialized spec; generated "
            f"tools: {sorted(_DECODE_BINDINGS)}"
        )
    return binding
