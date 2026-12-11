from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

try:
    __version__ = _dist_version("empiroar")
except PackageNotFoundError:  # pragma: no cover - dev tree before install
    __version__ = "0.0.0"

from empiroar.core._empiroar import (
    citation,
    BurdenConfig,
    ConvertConfig,
    EmpiroarError,
    GenotypeColumnCompression,
    GrmConfig,
    GwasConditionalConfig,
    GwasConditionalLociConfig,
    GwasConfig,
    FinemapSusiexConfig,
    GwasFilterConfig,
    HailFilterConfig,
    KingConfig,
    LdChromosomeStats,
    LdClumpConfig,
    LdClumpUnitSummary,
    LdConfig,
    LdPruneChromosomeStats,
    LdPruneConfig,
    LdPruneSampleSetSummary,
    LdReportSummary,
    MetaConfig,
    MrConfig,
    MulticomboConfig,
    PairwiseMrCounts,
    PcaConfig,
    PhenoAssocConfig,
    ProjectionConfig,
    RunHandle,
    SampleConfig,
    SampleQcConfig,
    Tool,
    VariantFilterConfig,
    VariantQcConfig,
    WgrConfig,
    tool_by_name,
)

# Aliased on purpose. Binding the bare name `experimental` here would rebind the
# `empiroar.core.experimental` package attribute from the submodule to this
# function, breaking `import empiroar.core.experimental as m`.
from empiroar.core.experimental import experimental as _mark_experimental
from empiroar.core.logs import get_logger
from empiroar.core.runs import (
    ConditionalLociRunHandle,
    ConditionalRunHandle,
    run_gwas_conditional,
    run_gwas_conditional_loci,
)
from empiroar.core.warnings import EmpiroarWarning, LogExportIncompleteWarning

# `MrConfig` and `PairwiseMrCounts` are defined in Rust, so unlike every other
# prototype surface they have no Python definition site to decorate. Marking
# them here -- in the module that publishes the names -- keeps
# `is_experimental` complete without making the answer depend on whether
# `empiroar.experimental` happens to have been imported yet. Discovery only:
# building a config or parsing a counts payload runs nothing. There is no run
# gate to carry (`MrConfig.run` is deliberately ungated);
# the `MrResults` / `MrInstrumentsResults` readers are the experimental funnels.
# Pheno/MR run information is the v2 metadata envelope, not a summary projection.
_mark_experimental(emit_runtime_warning=False)(MrConfig)
_mark_experimental(emit_runtime_warning=False)(GwasFilterConfig)
_mark_experimental(emit_runtime_warning=False)(HailFilterConfig)
_mark_experimental(emit_runtime_warning=False)(FinemapSusiexConfig)
_mark_experimental(emit_runtime_warning=False)(MulticomboConfig)
_mark_experimental(emit_runtime_warning=False)(BurdenConfig)
_mark_experimental(emit_runtime_warning=False)(SampleConfig)
_mark_experimental(emit_runtime_warning=False)(PairwiseMrCounts)

__all__ = [
    "BurdenConfig",
    "ConditionalLociRunHandle",
    "ConditionalRunHandle",
    "ConvertConfig",
    "EmpiroarError",
    "EmpiroarWarning",
    "LogExportIncompleteWarning",
    "GenotypeColumnCompression",
    "GrmConfig",
    "FinemapSusiexConfig",
    "MulticomboConfig",
    "GwasFilterConfig",
    "HailFilterConfig",
    "GwasConditionalConfig",
    "GwasConditionalLociConfig",
    "GwasConfig",
    "KingConfig",
    "LdChromosomeStats",
    "LdClumpConfig",
    "LdClumpUnitSummary",
    "LdConfig",
    "LdPruneChromosomeStats",
    "LdPruneConfig",
    "LdPruneSampleSetSummary",
    "LdReportSummary",
    "MetaConfig",
    "MrConfig",
    "PairwiseMrCounts",
    "PcaConfig",
    "PhenoAssocConfig",
    "ProjectionConfig",
    "RunHandle",
    "SampleConfig",
    "SampleQcConfig",
    "Tool",
    "VariantFilterConfig",
    "VariantQcConfig",
    "WgrConfig",
    "__version__",
    "citation",
    "get_logger",
    "run_gwas_conditional",
    "run_gwas_conditional_loci",
    "tool_by_name",
]
