"""Pyright-checked typing regression tests for the session-scoped tool surface.

This is a static typing test suite, not a runtime one: ``pytest`` collects
this module but executes nothing but the trivial import-surface test below;
``just py-pyright`` evaluates the ``assert_type`` calls (pyright fails on any
mismatch), pinning the session typing that runtime tests cannot see:

- ``ctx.tools.<tool>(...)`` (the handle's callable form) solves ``P`` from the
  generated config
  constructor itself (the handle is built from the real config class, never
  from a mirrored signature), so real positional and keyword arguments
  type-check and the result is the exact
  :class:`~empiroar.workflows.specs.ToolRunSpec[C, R]` — including the
  reader-less ``R = None`` binding;
- ``ToolRunSpec.run``/``submit`` and the tool-level
  ``ToolHandle.run``/``submit`` project the same reader binding onto
  ``ToolRun[R]`` for every accepted input shape: one raw config, a
  homogeneous sequence, a facade ``Steps`` collection, one spec, and mixed
  raw-config-plus-spec lists;
- ``SessionContext.get_run`` is typed by its selector: no selector stays
  ``Any`` (the tool identity arrives from persisted run state), while a
  ``ToolHandle`` supplies the exact results type of that tool;
- ``SessionContext.list_runs`` and ``RunGroup`` follow the same selector
  typing: a string selector stays ``Any``, a handle selector types both
  the returned group and everything derived from it (``for_tool``,
  ``filter``, ``refresh``, ``get``);
- result chaining (reader inputs): a run's ``get_results()`` reader stands
  in for a downstream config's annotated path parameter (``input`` of
  ``VariantFilterConfig``, typed ``str | RoarDataset``), solving the
  downstream ``ToolRunSpec[C, R]`` exactly as a plain string would, while
  the stored attribute keeps the plain ``str`` getter type;
- call-first GWAS batching: the GWAS handle is the one
  ``BatchableToolHandle`` and calling it solves the
  ``BatchableToolRunSpec`` typed by the tool's config and results classes
  plus the real ``GwasBatching`` model; ``.batched(...)`` carries the
  model's own keyword signature and returns the same batchable spec,
  while every non-GWAS handle and spec stays plain (``.batched`` does not
  exist on it);
- the underlying protocol solve — ``ToolConfig[R]`` carrying the reader
  through ``tool()``'s stub-only parameter — is the mechanism every one of
  these assertions rides, mirroring ``empiroar.results._typing``.

Everything is inert at runtime. Every assertion sits under ``TYPE_CHECKING``
so pytest can import (collect) this module without executing it: importing
runs no analysis call and constructs no default-backed context. The
commented-out deliberate-error calls document pyright's rejection of
misspelled arguments but are not themselves checked; the enforced part of
this suite is the ``assert_type`` set. Pyright's test suppression in the
root ``pyproject.toml`` lists the tests directories explicitly, and this
file's ``*_test.py`` name keeps it outside the workflows ``test_*.py``
ignore pattern, so the pyright gate checks it.

The assertions import through the package root
(``from empiroar.workflows import ...``) — the exact public import callers
use — so the pins also exercise the published root surface, not just the
concrete modules beneath it. ``ToolConfig`` is stub-only (it lives in
``_empiroar.pyi``), so it is imported under ``TYPE_CHECKING``. The
assertions construct generated configs purely statically, following the
``empiroar.results._typing`` convention.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar, assert_type

from empiroar.core import (
    ConvertConfig,
    GwasConfig,
    PcaConfig,
    Tool,
    VariantFilterConfig,
    VariantQcConfig,
    WgrConfig,
    tool_by_name,
)
from empiroar.results import GwasResults, RoarDataset, VariantQcResults, WgrResults
from empiroar.workflows import (
    SessionContext,
    ToolRunSpec,
    get_session_context,
)
from empiroar.workflows.batching import Steps
from empiroar.workflows.model import ToolRunStatus
from empiroar.workflows.runs import RunGroup, ToolRun
from empiroar.workflows.specs import B, BatchableToolRunSpec, C
from empiroar.workflows.tools.gwas.gwas import GwasBatching
from empiroar.workflows.tools.registry import BatchableToolHandle

if TYPE_CHECKING:
    from empiroar.core._empiroar import ToolConfig

R = TypeVar("R")

# `B` is imported from `specs` rather than defined locally like `R`: the
# production type variable carries the private split-protocol bound the
# batchable spec's `planned_steps` delegates through, so a local unbounded
# `B` would not satisfy the solved batchable class slots below.


# The batching assertions need one more mechanism: the solved
# batchable types carry the generated config constructor and the batching
# model constructor as two ParamSpec slots that have no source-nameable
# form, so these identity helpers re-expose their argument through the
# gradual ``Any`` in those slots. Everything the assertions can then name --
# the tool's config and results classes and the batching model -- is
# exactly assertable through each helper's return type, and a plain
# (non-batchable) handle or spec does not satisfy either parameter type,
# which is how the GWAS-only surface is pinned. They are defined before the
# ``TYPE_CHECKING`` block that uses them: ruff resolves that block at its
# source position, so a later module-level definition would read as
# undefined.
def _as_batchable_spec(
    spec: BatchableToolRunSpec[C, R, Any, B], /
) -> BatchableToolRunSpec[C, R, Any, B]:
    """Typing identity for one batchable spec's nameable components."""
    raise AssertionError("typing assertion helper; never called")


def _as_batchable_handle(
    handle: BatchableToolHandle[Any, C, R, Any, B], /
) -> BatchableToolHandle[Any, C, R, Any, B]:
    """Typing identity for one batchable handle's nameable components."""
    raise AssertionError("typing assertion helper; never called")


# The mechanism beneath every assertion below: `ToolConfig[R]` is solved
# from the config's own `tool()` classmethod, and the reader rides with it.
def _reader_of(steps: ToolConfig[R], /) -> R:
    """Protocol solve: the reader type a `ToolConfig[R]` carries."""
    raise AssertionError("typing assertion helper; never called")


def test_pinned_surface_imports_from_root() -> None:
    """The static pins import through the package root; keep it published."""
    import empiroar.workflows

    for name in (
        "SessionContext",
        "ToolRunSpec",
        "get_session_context",
        "ToolHandle",
        "ToolRegistry",
        "InMemoryRunStateBackend",
        "JsonRunStateBackend",
    ):
        assert hasattr(empiroar.workflows, name), name


# The assertions never run: TYPE_CHECKING keeps this module inert even though
# pytest imports it (`get_session_context()` would construct and cache a
# durable default-backed context).
if TYPE_CHECKING:
    ctx = get_session_context()
    assert_type(ctx, SessionContext)

    _gwas_config = GwasConfig("genotypes.roar", "phenotypes.parquet", "out")
    _convert_config = ConvertConfig(
        output="out.roar", bed="x.bed", bim="x.bim", fam="x.fam"
    )
    _wgr_config = WgrConfig(
        genetic_data="genotypes.roar",
        phenotype_data="phenotypes.parquet",
        covariate_data="covariates.parquet",
        output="wgr-out",
        phenotypes=["trait_q"],
    )
    _pca_config = PcaConfig("genotypes.roar", "out")

    # Calling the handle carries the real generated constructor signature
    # through ParamSpec: positional and keyword arguments of the actual
    # `GwasConfig.__init__` are accepted and the exact spec type is solved.
    _gwas_spec = ctx.tools.gwas(
        "genotypes.roar", "phenotypes.parquet", "out", block_size=256
    )

    # Pyright rejects a misspelled or incorrect constructor argument exactly
    # as it rejects one on `GwasConfig` itself, because `P` is bound to the
    # real generated signature rather than mirrored:
    #
    #   ctx.tools.gwas(
    #       "genotypes.roar", "phenotypes.parquet", "out", block_siz=256
    #   )  # ERROR: No parameter named "block_siz" (reportCallIssue)
    #
    # The deliberate-error call stays in this comment so the gate remains
    # green, following the static-error documentation convention of
    # `python/empiroar/tests/test_typing.py`.

    # GWAS is the one batchable tool: its handle is the
    # `BatchableToolHandle` and its callable form solves the
    # `BatchableToolRunSpec`. The solved types carry two ParamSpec slots
    # with no source-nameable form -- the generated config constructor
    # (`P`, carried by the call and misspelled-argument comment above) and
    # the batching model constructor (`BP`, carried by the `.batched`
    # calls below) -- so the identity helpers defined above this block
    # re-expose those slots as the gradual `Any`, making the nameable
    # components exactly assertable: the tool's config and results classes
    # and the real `GwasBatching` model.
    assert_type(
        _as_batchable_spec(_gwas_spec),
        BatchableToolRunSpec[GwasConfig, GwasResults, Any, GwasBatching],
    )
    assert_type(
        _as_batchable_handle(ctx.tools.gwas),
        BatchableToolHandle[Any, GwasConfig, GwasResults, Any, GwasBatching],
    )

    # `.batched` carries the real `GwasBatching` keyword signature (the
    # model's own field names type-check here because `BP` is bound to the
    # real model, never mirrored) and returns the same batchable spec
    # (`Self`), so repeated calls -- the whole-value replacement surface --
    # keep every solved component.
    assert_type(
        _as_batchable_spec(
            _gwas_spec.batched(
                sample_sets_per_batch=2,
                phenotypes_per_batch=3,
                chroms_per_batch=2,
            )
        ),
        BatchableToolRunSpec[GwasConfig, GwasResults, Any, GwasBatching],
    )
    # A misspelled batching field is rejected exactly as `GwasBatching`
    # itself rejects it, because `BP` is bound to the real model
    # signature rather than mirrored:
    #
    #   _gwas_spec.batched(chroms_per_batc=1)
    #   # ERROR: No parameter named "chroms_per_batc" (reportCallIssue)
    #
    # The deliberate-error call stays in this comment so the gate remains
    # green, following the static-error documentation convention of
    # `python/empiroar/tests/test_typing.py`.

    # A plain non-batchable handle carries its own tool's exact types
    # through the same chain, and only the GWAS handle is batchable:
    # `ctx.tools.wgr` stays a plain handle and its config call solves the
    # plain spec. This exact assertion fails if the wgr handle ever
    # becomes batchable, because a batchable handle's `config` call solves
    # the batchable spec type instead.
    _wgr_spec = ctx.tools.wgr(
        genetic_data="genotypes.roar",
        phenotype_data="phenotypes.parquet",
        covariate_data="covariates.parquet",
        output="wgr-out",
        phenotypes=["trait_q"],
    )
    assert_type(_wgr_spec, ToolRunSpec[WgrConfig, WgrResults])

    # GWAS-only `.batched` is a typing guarantee rather than a runtime
    # `hasattr` check: a plain spec has no such attribute, so pyright
    # rejects the call on every non-GWAS tool.
    #
    #   _wgr_spec.batched(chroms_per_batch=1)
    #   # ERROR: Cannot access attribute "batched" for class
    #   #   "ToolRunSpec[WgrConfig, WgrResults]"
    #   #   Attribute "batched" is unknown (reportAttributeAccessIssue)
    #
    # The deliberate-error call stays in this comment so the gate remains
    # green, following the convention above.

    # A reader-less tool solves R = None through the same chain.
    _pca_spec = ctx.tools.pca("genotypes.roar", "out")
    assert_type(_pca_spec, ToolRunSpec[PcaConfig, None])
    assert_type(_pca_spec.run(), ToolRun[None])

    # The per-chromosome variant-qc scatter is a plain list of configs: no
    # batching facade, one multi-step run typed by the tool's reader.
    _variant_qc_steps = [
        ctx.tools.variant_qc(
            "genotypes.roar",
            "qc-out",
            sample_set={"EUR": "eur.ids"},
            chromosomes=[chrom],
            write_mode="append-skip-existing",
        )
        for chrom in ("chr21", "chr22")
    ]
    assert_type(_variant_qc_steps[0], ToolRunSpec[VariantQcConfig, VariantQcResults])
    assert_type(ctx.tools.variant_qc.run(_variant_qc_steps), ToolRun[VariantQcResults])

    # Spec execution: run/submit return the run typed by the spec's reader,
    # with the full execution keyword surface.
    assert_type(_gwas_spec.run(), ToolRun[GwasResults])
    assert_type(
        _gwas_spec.run(
            invoker=None, max_concurrency=2, print_progress=False, dry_run=True
        ),
        ToolRun[GwasResults],
    )
    assert_type(_gwas_spec.submit(), ToolRun[GwasResults])

    # Tool-level execution accepts every documented input shape and keeps
    # the handle's own exact results type.
    assert_type(ctx.tools.gwas.run(_gwas_config), ToolRun[GwasResults])
    assert_type(ctx.tools.gwas.run([_gwas_config, _gwas_config]), ToolRun[GwasResults])
    assert_type(ctx.tools.gwas.run([_gwas_config, _gwas_spec]), ToolRun[GwasResults])
    assert_type(ctx.tools.gwas.submit(_gwas_spec), ToolRun[GwasResults])
    assert_type(ctx.tools.convert.run(_convert_config), ToolRun[RoarDataset])

    # Result chaining: `get_results()` stays typed through the run's own
    # reader binding, and its reader stands in for a downstream config's
    # annotated path parameter (the stub's `str | RoarDataset` union),
    # solving the downstream spec exactly as a plain string would.
    _raw = ctx.tools.convert.run(_convert_config).get_results()
    assert_type(_raw, RoarDataset)
    assert_type(
        ctx.tools.variant_filter(input=_raw, output="filtered.roar", max_missing=0.025),
        ToolRunSpec[VariantFilterConfig, RoarDataset],
    )
    # The stored attribute stays the resolved string: the union exists only
    # on the constructor parameter, never on the getter.
    assert_type(
        ctx.tools.variant_filter(input=_raw, output="filtered.roar")
        .planned_steps()[0]
        .input,
        str,
    )

    # The GWAS batching facade's split stays a first-class handle input: its
    # Steps[GwasConfig] feeds the handle with the same typed solve.
    _facade_steps = GwasBatching(chroms_per_batch=1).split(_gwas_config)
    assert_type(_facade_steps, Steps[GwasConfig])
    assert_type(ctx.tools.gwas.run(_facade_steps), ToolRun[GwasResults])

    # Typed session lookup: a handle selector supplies the exact results
    # type of that tool; no selector is untyped by design because the tool
    # identity arrives from persisted run state, not the caller.
    assert_type(ctx.get_run("a" * 32), ToolRun[Any])
    assert_type(ctx.get_run("a" * 32, tool=ctx.tools.gwas), ToolRun[GwasResults])
    assert_type(ctx.get_run("a" * 32, tool=ctx.tools.convert), ToolRun[RoarDataset])

    # Typed run discovery: list_runs returns one eager immutable group whose
    # element type follows the selector exactly like get_run -- a string
    # filter stays Any, a handle supplies that tool's exact results type.
    _runs = ctx.list_runs()
    assert_type(_runs, RunGroup[Any])
    assert_type(ctx.list_runs(tool="gwas"), RunGroup[Any])
    assert_type(ctx.list_runs(tool=ctx.tools.gwas), RunGroup[GwasResults])
    assert_type(ctx.list_runs(tool=ctx.tools.convert), RunGroup[RoarDataset])

    # Every derived group keeps the selector's typing, and the element
    # accessors (`get`, `filter`, `refresh`) keep the group's own type.
    assert_type(_runs.for_tool("wgr"), RunGroup[Any])
    assert_type(_runs.for_tool(ctx.tools.convert), RunGroup[RoarDataset])
    assert_type(_runs.get("a" * 32), ToolRun[Any])
    assert_type(_runs.filter(status=ToolRunStatus.SUCCEEDED), RunGroup[Any])
    assert_type(_runs.refresh(), RunGroup[Any])
    assert_type(ctx.list_runs(tool=ctx.tools.gwas).get("a" * 32), ToolRun[GwasResults])
    assert_type(
        ctx.list_runs(tool=ctx.tools.gwas).filter(status=ToolRunStatus.SUCCEEDED),
        RunGroup[GwasResults],
    )
    assert_type(ctx.list_runs(tool=ctx.tools.gwas).refresh(), RunGroup[GwasResults])

    # Protocol solve: the reader type rides with each config's `tool()`.
    assert_type(
        _reader_of(GwasConfig("genotypes.roar", "phenotypes.parquet", "out")),
        GwasResults,
    )
    assert_type(_reader_of(VariantFilterConfig("in.roar", "out.roar")), RoarDataset)
    assert_type(_reader_of(PcaConfig("genotypes.roar", "out")), None)

    # The persisted-reopen descriptor is untyped by design (the tool identity
    # arrives from run state, not the caller), exactly like the selector-less
    # `SessionContext.get_run` path above.
    assert_type(tool_by_name("convert"), Tool[Any, Any])
