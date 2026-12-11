"""Smoke tests for the empiroar public API surface.

Under PEP 420 the top-level ``empiroar`` namespace has no ``__init__.py`` and no
public surface; the regular packages ``empiroar.core`` (extension, configs, run
entrypoints, LD summaries, logging, settings, CLI shim) and ``empiroar.results``
(results readers) own the public API. This file is the export list.
"""

from __future__ import annotations

from empiroar.core import EmpiroarError

# Every tool runs through `config.run()`; the only surviving
# module-level run entry points are the conditional-GWAS wrappers (no
# generated Tool descriptor covers them yet). The native run re-exports
# (`run_sample`, `run_variant_filter`) were deleted together with their Rust
# registrations.
_CORE_EXPECTED = {
    "__version__",
    "citation",
    "BurdenConfig",
    "ConditionalLociRunHandle",
    "ConditionalRunHandle",
    "ConvertConfig",
    "EmpiroarError",
    "EmpiroarWarning",
    "GenotypeColumnCompression",
    "GrmConfig",
    "KingConfig",
    "LogExportIncompleteWarning",
    "GwasConditionalConfig",
    "GwasConditionalLociConfig",
    "GwasConfig",
    "LdChromosomeStats",
    "LdClumpConfig",
    "LdClumpUnitSummary",
    "LdConfig",
    "LdPruneChromosomeStats",
    "LdPruneConfig",
    "LdPruneSampleSetSummary",
    "LdReportSummary",
    "MetaConfig",
    "PcaConfig",
    # Experimental: the pairwise-MR surface, behind the `empiroar-experimental`
    # boundary but present in the wheel because cargo features do not reach a wheel
    # installer. This comment is a reading aid, not the source of truth --
    # `test_experimental_gate.py::TestIntrospection` asserts the marked set via
    # `is_experimental`, so a new prototype export cannot hide behind a stale comment.
    # Pheno/MR run information is read from the v2 metadata envelope, not from
    # PhenoAssocSummary or MrSummary projections.
    "FinemapSusiexConfig",
    "GwasFilterConfig",
    "HailFilterConfig",
    "MrConfig",
    "MulticomboConfig",
    "PairwiseMrCounts",
    "PhenoAssocConfig",
    "ProjectionConfig",
    "RunHandle",
    "SampleConfig",
    "SampleQcConfig",
    "Tool",
    "VariantFilterConfig",
    "VariantQcConfig",
    "WgrConfig",
    "run_gwas_conditional",
    "run_gwas_conditional_loci",
    "get_logger",
    "tool_by_name",
}

_RESULTS_EXPECTED = {
    "CLOUD_MIN_REFRESH",
    "GenomicInterval",
    "DRAIN_BUDGET",
    "EmpiroarArrowDatasetHandoff",
    "EmpiroarFilesystemHandoff",
    "Filter",
    "GrmResults",
    "GrmRunMetadata",
    "GwasConditionalResults",
    "GwasConditionalRunMetadata",
    "SusiexResults",
    "SusiexRunMetadata",
    "GwasFilterResults",
    "GwasFilterRunMetadata",
    "MulticomboResults",
    "MulticomboRunMetadata",
    "GwasResultRecord",
    "GwasResults",
    "GwasRunMetadata",
    "HardCallRule",
    "LdClumpRecord",
    "LdClumpResults",
    "LdClumpRunMetadata",
    "LdPairRecord",
    "LdPairsResults",
    "LdPruneResults",
    "LdPruneRunMetadata",
    "LdReportRunMetadata",
    "LOCAL_MIN_REFRESH",
    "LogAvailability",
    "LogBudgetExpired",
    "LogExportError",
    "LogRetrievalError",
    "LogStatus",
    "LogsUnavailableError",
    "MachineInfo",
    "MetaResultRecord",
    "MetaResults",
    "MetaRunMetadata",
    # Experimental: prototype readers behind the `empiroar-experimental` boundary.
    # Present in the wheel because cargo features do not reach a wheel installer, so
    # the extension ships them; their stability contract is the crate's, not this
    # allowlist's. Membership is asserted programmatically -- see the note above.
    "MrInstrumentRecord",
    "MrInstrumentsResults",
    "MrResultRecord",
    "MrResults",
    "PairwiseMrRunMetadata",
    "PcaProjectResults",
    "PcaProjectRunMetadata",
    "PcaResults",
    "PcaRunMetadata",
    "PhenoAssocResultRecord",
    "PhenoAssocResults",
    "PhenoAssocRunMetadata",
    "REQUEST_BUDGET",
    "ResultLocation",
    "ResultSet",
    "RoarDataset",
    "RoarDatasetSummary",
    "RoarVariantRecord",
    "RunLogLocation",
    "RunLogReader",
    "SampleQcResults",
    "SampleQcRunMetadata",
    "SupportsArrowDatasetHandoff",
    "SupportsArrowMaterialization",
    "SupportsFilesystemHandoff",
    "WgrResultRecord",
    "VariantQcResults",
    "VariantQcRunMetadata",
    "WgrResults",
    "WgrRunMetadata",
    "and_",
    "chroms",
    "outcome",
    "outcomes",
    "not_",
    "open_results",
    "or_",
    "phenotypes",
    "sample_set",
    "sample_sets",
}


def test_core___all___matches_public_api() -> None:
    import empiroar.core

    # `__all__` itself must be duplicate-free: the set comparison below dedupes,
    # so a repeated entry would otherwise hide a missing one.
    assert len(empiroar.core.__all__) == len(set(empiroar.core.__all__))
    assert set(empiroar.core.__all__) == _CORE_EXPECTED
    for name in empiroar.core.__all__:
        assert hasattr(empiroar.core, name)


def test_results___all___matches_public_api() -> None:
    import empiroar.results

    assert len(empiroar.results.__all__) == len(set(empiroar.results.__all__))
    assert set(empiroar.results.__all__) == _RESULTS_EXPECTED
    for name in empiroar.results.__all__:
        assert hasattr(empiroar.results, name)


def test_empiroar_error_is_runtime_error_subclass() -> None:
    assert issubclass(EmpiroarError, RuntimeError)


def test_grm_config_defaults_match_saige_conventions() -> None:
    from empiroar.core import GrmConfig

    config = GrmConfig("genotypes.roar", "out")

    assert config.compute_mode == "screen-refine"
    assert config.relatedness_cutoff == 0.05
    assert config.min_maf == 0.01
    assert config.max_missing == 0.15
    assert config.screen_markers == 2000
    assert config.band_size == 2048
    assert config.output_formats == "parquet"
    assert config.write_mode == "error-if-exists"
    assert config.no_cutoff is False
    assert config.diagonal_one is False
