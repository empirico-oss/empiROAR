# pyright: reportUnnecessaryTypeIgnoreComment=error
"""Pyright-checked typing assertions for the generated tool surface.

This module is never imported at runtime; ``just py-pyright`` evaluates the
``assert_type`` calls below (pyright fails on any mismatch), pinning the
stub-only typing that runtime tests cannot see:

- every config class's ``tool()`` return type, including its results reader
  ``R`` binding from the codegen tool table;
- the ``ToolConfig`` protocol: that a config instance satisfies it and that
  pyright solves ``R`` through ``tool()``'s return type — the mechanism the
  workflow executor's ``ToolRun[R]`` typing rides on;
- ``open_results``: that the reader a tool opens is solved from the same
  binding, including the reader-less ``R = None`` case and the untyped
  ``tool_by_name`` lookup path a persisted run reopens through;
- ``Config.run``: that a run returns the ``RunHandle[C, R]`` parameterized by
  its tool's own bindings — the native return shape's representative — and
  that the handle's accessors carry those bindings and the optional run id
  (identity is the whole payload; the run's information is the persisted
  metadata envelope). The one remaining ``Tool.run`` assertion is the
  untyped ``tool_by_name`` path, which has no config class to call ``run`` on;
- ``from_run``: that every reader's native-handle factory returns the
  reader its tool's binding names — the runtime counterpart of the
  wrong-tool rejections in the reader tests;
- reader inputs: that a table-annotated constructor parameter accepts the
  concrete reader union the stub declares (``str | RoarDataset``,
  ``str | WgrResults | None``) while the stored attribute stays ``str``,
  that every generated config carries ``input_provenance``, and — enforced
  rather than merely documented — that the wrong reader kind is an
  argument-type error. The file-level
  ``reportUnnecessaryTypeIgnoreComment=error`` directive above makes the
  suppressing ignore on that last pin load-bearing: if the union ever
  widens to admit ``GwasResults`` there, the ignore becomes unnecessary
  and ``just py-pyright`` fails.

It lives in ``empiroar.results`` rather than ``empiroar.core`` because it
asserts the tool-to-reader binding, which is this layer's contract: the core
layering guard (``test_pep420_layout.py::test_core_does_not_import_results``)
forbids any ``.py`` file under ``empiroar.core`` from referencing
``empiroar.results``, even under ``TYPE_CHECKING``, and the readers may only
be named from this side of the boundary. ``ToolConfig`` itself is stub-only
(it lives in ``_empiroar.pyi``), so it too is imported under
``TYPE_CHECKING``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar, assert_type

from empiroar.core import (
    BurdenConfig,
    ConvertConfig,
    GrmConfig,
    GwasConfig,
    FinemapSusiexConfig,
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
    tool_by_name,
)

if TYPE_CHECKING:
    # The metadata records are the extension's frozen value classes: the
    # stub declares them, and the from_dict/from_json pins below exercise
    # the serde-backed mapping surface the results readers' metadata
    # accessors hand back. (No tool binds them in its `tool()` return type
    # — a run's information is the metadata envelope, not the handle.)
    from empiroar.core._empiroar import (
        LdPruneSampleSetSummary,
        LdReportSummary,
        RunHandle,
        ToolConfig,
    )
    from empiroar.results.results import (
        GwasResults,
        LdClumpResults,
        LdPairsResults,
        LdPruneResults,
        MetaResults,
        MrInstrumentsResults,
        MrResults,
        PhenoAssocResults,
        RoarDataset,
        SampleQcResults,
        SusiexResults,
        VariantQcResults,
        WgrResults,
        open_results,
    )

# The stub type table: one assertion per generated config, so a
# regenerated stub that rebinds a reader fails pyright here rather than
# surfacing in a caller. Every tool binds exactly a config and a reader —
# no summary parameter remains (the run's information is the metadata
# envelope), so the two-parameter subscript is the whole contract.
assert_type(GwasConfig.tool(), Tool[GwasConfig, GwasResults])
assert_type(WgrConfig.tool(), Tool[WgrConfig, WgrResults])
assert_type(MetaConfig.tool(), Tool[MetaConfig, MetaResults])
assert_type(PcaConfig.tool(), Tool[PcaConfig, None])
assert_type(ProjectionConfig.tool(), Tool[ProjectionConfig, None])
assert_type(GrmConfig.tool(), Tool[GrmConfig, None])
assert_type(KingConfig.tool(), Tool[KingConfig, None])
assert_type(ConvertConfig.tool(), Tool[ConvertConfig, RoarDataset])
assert_type(VariantFilterConfig.tool(), Tool[VariantFilterConfig, RoarDataset])
assert_type(SampleConfig.tool(), Tool[SampleConfig, RoarDataset])
assert_type(BurdenConfig.tool(), Tool[BurdenConfig, RoarDataset])
assert_type(SampleQcConfig.tool(), Tool[SampleQcConfig, SampleQcResults])
assert_type(LdConfig.tool(), Tool[LdConfig, LdPairsResults])
assert_type(LdPruneConfig.tool(), Tool[LdPruneConfig, LdPruneResults])
assert_type(LdClumpConfig.tool(), Tool[LdClumpConfig, LdClumpResults])
assert_type(PhenoAssocConfig.tool(), Tool[PhenoAssocConfig, PhenoAssocResults])
assert_type(MrConfig.tool(), Tool[MrConfig, MrResults])
assert_type(GwasFilterConfig.tool(), Tool[GwasFilterConfig, None])
assert_type(HailFilterConfig.tool(), Tool[HailFilterConfig, None])
assert_type(FinemapSusiexConfig.tool(), Tool[FinemapSusiexConfig, SusiexResults])
assert_type(MulticomboConfig.tool(), Tool[MulticomboConfig, RoarDataset])
assert_type(VariantQcConfig.tool(), Tool[VariantQcConfig, VariantQcResults])

# The name lookup is untyped by design (the name arrives from persisted run
# state); its descriptor is every tool.
assert_type(tool_by_name("gwas"), Tool[Any, Any])

# The summary value types load the payloads the engines serialize:
# the constructor stubs resolve to the same extension classes the `tool()`
# bindings above carry, including the serde-backed mapping surface of the
# metadata records (from_dict/to_dict) and the retained from_json
# conveniences.
if TYPE_CHECKING:
    import empiroar.core._empiroar as _ext

assert_type(_ext.LdReportSummary.from_json("{}"), LdReportSummary)
assert_type(
    _ext.LdPruneSampleSetSummary.from_dict({}),
    LdPruneSampleSetSummary,
)
assert_type(_ext.LdReportSummary.from_dict({}).to_dict(), dict[str, Any])
assert_type(_ext.PairwiseMrCounts.from_dict({}).to_dict(), dict[str, Any])

# `output_path` is parameterized by the tool's own config class.
assert_type(
    GwasConfig.tool().output_path(
        GwasConfig("genotypes.roar", "phenotypes.parquet", "out")
    ),
    str,
)

R = TypeVar("R")


def _reader_for(config: ToolConfig[R], /) -> R:
    """Protocol solve: the reader type a `ToolConfig[R]` carries."""
    raise AssertionError("typing assertion helper; never called")


# A generated config satisfies the protocol, and pyright solves R through
# `tool()`'s return type — including the reader-less `R = None` case.
assert_type(
    _reader_for(GwasConfig("genotypes.roar", "phenotypes.parquet", "out")),
    GwasResults,
)
assert_type(_reader_for(VariantFilterConfig("in.roar", "out.roar")), RoarDataset)
assert_type(_reader_for(LdPruneConfig("genotypes.roar", "out")), LdPruneResults)
assert_type(_reader_for(VariantQcConfig("genotypes.roar", "out")), VariantQcResults)

# `open_results` solves the reader from the tool's own binding: the typed
# reader arrives without the caller naming it, reader-less tools yield None,
# and the persisted-reopen path through `tool_by_name` is untyped by design
# (the name arrives from run state).
assert_type(open_results(GwasConfig.tool(), "out"), GwasResults)
assert_type(open_results(VariantFilterConfig.tool(), "out"), RoarDataset)
assert_type(open_results(LdPruneConfig.tool(), "out"), LdPruneResults)
assert_type(open_results(PcaConfig.tool(), "out"), None)
assert_type(open_results(VariantQcConfig.tool(), "out"), VariantQcResults)
assert_type(open_results(tool_by_name("ld-clump"), "out"), Any)

# Reader inputs: the stub types each table-annotated constructor parameter
# as a concrete union (`str | RoarDataset`, `str | WgrResults | None`)
# while the stored attribute stays `str`, and every generated config
# carries `input_provenance` as `dict[str, InputRef]`. The placeholder
# readers are opened through `open_results` so these pins ride the same
# tool bindings as the block above. The last line is the enforced negative
# case: passing a `GwasResults` where `str | RoarDataset` is accepted is an
# argument-type error, suppressed by the ignore below only because this
# module asserts the rejection rather than fixing the call. The file-level
# `reportUnnecessaryTypeIgnoreComment=error` directive turns that ignore
# into a contract — if the union ever widens to admit `GwasResults`, the
# ignore becomes unnecessary and pyright fails, so the pin cannot silently
# rot.
if TYPE_CHECKING:
    from empiroar.core.inputs import InputRef

    _raw: RoarDataset = open_results(ConvertConfig.tool(), "raw")
    assert_type(VariantFilterConfig(input=_raw, output="f").input, str)
    assert_type(
        VariantFilterConfig("in.roar", "f").input_provenance, dict[str, InputRef]
    )
    _gwas: GwasResults = open_results(GwasConfig.tool(), "g")
    assert_type(MetaConfig(_gwas, "m").gwas_output, str)
    _wgr: WgrResults = open_results(WgrConfig.tool(), "w")
    GwasConfig(_raw, "p", "o", loco_root=_wgr)
    VariantFilterConfig(input=_gwas, output="f")  # pyright: ignore[reportArgumentType]

# `Config.run` returns the handle parameterized by the tool's own
# bindings. These assertions sit under `TYPE_CHECKING` because calling
# `run` would launch a real engine run — this module must stay inert even
# if something accidentally imports it.
if TYPE_CHECKING:
    _gwas_handle = GwasConfig("genotypes.roar", "phenotypes.parquet", "out").run()
    assert_type(_gwas_handle, RunHandle[GwasConfig, GwasResults])

    # Every native return shape, through its representative tool: the
    # run-id string shape (gwas and every other analysis tool — the run's
    # information is the persisted metadata envelope) and the unit shape
    # (no id; variant-filter and sample).
    assert_type(
        VariantFilterConfig("in.roar", "out.roar").run(),
        RunHandle[VariantFilterConfig, RoarDataset],
    )
    assert_type(
        PcaConfig("genotypes.roar", "out").run(),
        RunHandle[PcaConfig, None],
    )
    assert_type(
        LdConfig("genotypes.roar", "out").run(),
        RunHandle[LdConfig, LdPairsResults],
    )
    assert_type(
        LdPruneConfig("genotypes.roar", "out").run(),
        RunHandle[LdPruneConfig, LdPruneResults],
    )
    assert_type(
        LdClumpConfig("genotypes.roar", "out").run(),
        RunHandle[LdClumpConfig, LdClumpResults],
    )
    # Pheno-assoc and MR handles carry the reader and
    # the run id — no summary parameter (the metadata envelope owns the
    # run's information).
    assert_type(
        PhenoAssocConfig("/olink", "/pheno", "/pwas-out").run(),
        RunHandle[PhenoAssocConfig, PhenoAssocResults],
    )
    assert_type(
        MrConfig("gs://bucket/gwas", "gs://bucket/mr").run(),
        RunHandle[MrConfig, MrResults],
    )
    # The persisted-reopen path is untyped by design, like `open_results`
    # above: the name arrives from run state.
    assert_type(
        tool_by_name("gwas").run(
            GwasConfig("genotypes.roar", "phenotypes.parquet", "out")
        ),
        RunHandle[Any, Any],
    )

    # The handle's accessors: the tool and config carry the descriptor's own
    # parameterization, every tool reports the run id bound before dispatch,
    # and identity is the whole payload — no summary accessor remains (the
    # metadata envelope owns the run's information).
    assert_type(_gwas_handle.tool, Tool[GwasConfig, GwasResults])
    assert_type(_gwas_handle.config, GwasConfig)
    assert_type(_gwas_handle.run_id, str)
    assert_type(_gwas_handle.output_path, str)
    _prune_handle = LdPruneConfig("genotypes.roar", "out").run()
    assert_type(_prune_handle.run_id, str)

    # `from_run` accepts the native handle parameterized by the tool's
    # own bindings and returns the reader that tool's output feeds: the
    # ordinary readers through `open_results`'s `R`, the MR readers from the
    # run root, and the clump reader as its recorded-path per-run view.
    _ld_handle = LdConfig("genotypes.roar", "out").run()
    _clump_handle = LdClumpConfig("genotypes.roar", "out").run()
    _pheno_handle = PhenoAssocConfig("/olink", "/pheno", "/pwas-out").run()
    _mr_handle = MrConfig("gs://bucket/gwas", "gs://bucket/mr").run()
    _convert_handle = ConvertConfig("out.roar").run()
    _wgr_handle = WgrConfig(
        genetic_data="/g",
        phenotype_data="/p",
        covariate_data="/c",
        output="/wgr-out",
        phenotypes=["y1"],
    ).run()
    _meta_handle = MetaConfig("gs://bucket/gwas", "gs://bucket/meta").run()
    assert_type(GwasResults.from_run(_gwas_handle), GwasResults)
    assert_type(WgrResults.from_run(_wgr_handle), WgrResults)
    assert_type(MetaResults.from_run(_meta_handle), MetaResults)
    assert_type(PhenoAssocResults.from_run(_pheno_handle), PhenoAssocResults)
    assert_type(LdPairsResults.from_run(_ld_handle), LdPairsResults)
    assert_type(LdClumpResults.from_run(_clump_handle), LdClumpResults)
    # The metadata-scoped view of one clump run, with its run id carried.
    assert_type(
        LdClumpResults.from_path("clumps-out").for_run("run-id"),
        LdClumpResults,
    )
    # The prune reader's from_run returns the run-scoped reader, like
    # clump's — the recorded triples view, not the cumulative listing.
    assert_type(LdPruneResults.from_run(_prune_handle), LdPruneResults)
    assert_type(MrResults.from_run(_mr_handle), MrResults)
    assert_type(MrInstrumentsResults.from_run(_mr_handle), MrInstrumentsResults)
    assert_type(RoarDataset.from_run(_convert_handle), RoarDataset)
    _multicombo_handle = MulticomboConfig("in.roar", "combos.jsonl", "out.roar").run()
    assert_type(RoarDataset.from_run(_multicombo_handle), RoarDataset)
