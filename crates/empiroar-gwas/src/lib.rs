//! Genome-Wide Association Studies (GWAS) module
//!
//! This module provides a high-performance streaming framework for conducting GWAS analysis
//! inspired by wgr's efficient approach. It processes variants in chunks with maximum
//! thread utilization and memory efficiency.

// Core domain
pub mod conditional;
mod conditional_loci;
mod eligible_cohort;
pub mod entities;

// Statistical methods
mod firth;
mod glm;
mod headline_effect;
mod logistic_null_model_fit;
mod spa;
/// The covariate-preflight engine lives in `empiroar-regression` so that
/// consumers other than GWAS can use it without depending on this crate. Re-
/// exported under the original path: in-crate `crate::covariate_preflight::...`
/// and external `empiroar_gwas::covariate_preflight::...` paths are unchanged.
pub use empiroar_regression::covariate_preflight;
pub(crate) mod spa_simd;

// High-performance streaming components
mod block_consolidation;
pub mod block_observer;
mod cache_optimized_blocks;
mod case_count_gate;
mod coding_validation;
#[cfg(test)]
mod log_census;
mod streaming_firth;
pub mod streaming_runner;
pub mod vectorized_batch_processor;

// Meta-analysis (IVW fixed-effect / random-effects) over GWAS results
pub mod meta;

// Utilities
pub mod binary_correction;
mod error_ledger;
#[doc(hidden)]
pub use headline_effect::spa_beta_magnitude_matches_chi_square;
pub mod loco_offset_repo;
mod loco_offset_store;
mod log_format;
pub mod metadata;
pub mod results_repo;
mod slice_cost_model;
mod stats;
mod string_interner;
pub mod variant_qc_filter {
    pub use empiroar_variant_ops::{
        SampleSetVariantQcFilter, SampleSetVariantQcPolicy, VariantQcFilterStats,
        VariantQcFilterStatsAccumulator, VariantQcGenotypeContext,
    };
}

pub mod parameter_report;
pub mod resolved_strategy;
pub mod run;

#[cfg(test)]
mod test_support;

// Re-export core components for backward compatibility.
// Globs have been narrowed to the symbols external callers actually import
// from the crate root; in-crate consumers use `crate::<module>::...` directly.
pub use entities::{
    AssociationResult, BinaryContingencyTable, RegressionType, ResultStatus, VariantPhenotypePair,
};

/// The Fisher's-exact kernel lives in `empiroar-regression`, so the
/// pheno-assoc engine can use it without a sibling-crate dependency edge. Re-
/// exported here because the crate root is the path every GWAS caller imports
/// it from.
pub use empiroar_regression::fast_fisher_exact_p_value;
pub use logistic_null_model_fit::fit_logistic_null;

// `PartitionConfig` is generic and lives in `empiroar-results`; re-exported here
// so existing `empiroar_gwas::PartitionConfig` paths keep resolving.
pub use empiroar_results::PartitionConfig;
pub use vectorized_batch_processor::{
    z_threshold_from_pvalue, FeScoreRowMode, VectorizedBatchConfig, VectorizedBatchProcessor,
    VectorizedBatchProcessorBuilder,
};

pub use conditional::{
    admit_gwas_conditional_write_mode, conditional_parameter_report,
    gwas_conditional_analysis_json, run_gwas_conditional, run_gwas_conditional_with_provenance,
    ConditionalGwasConfig, ConditionalInvocation, ConditionalProvenance, ConditionalRegionSpec,
    CONDITIONAL_DOCUMENTED_NON_CLAP, CONDITIONAL_REPORT_ALLOWLIST, GWAS_CONDITIONAL_RUN,
};
pub use conditional_loci::{
    admit_gwas_conditional_loci_write_mode, conditional_loci_parameter_report,
    conditional_loci_parameters_json, run_gwas_conditional_loci,
    run_gwas_conditional_loci_with_provenance, ConditionalLociConfig, ConditionalLociInvocation,
    ConditionalLociOutcome, ConditionalLociProvenance, DiscoveryParams, LocusRegion, LocusStrategy,
    CONDITIONAL_LOCI_DOCUMENTED_NON_CLAP, CONDITIONAL_LOCI_REPORT_ALLOWLIST, CONDITIONAL_LOCI_RUN,
};
pub use empiroar_core::PhenotypePlan;
pub use parameter_report::{
    parameter_report, placeholder_report, GwasInvocation, DOCUMENTED_NON_CLAP,
};
pub use resolved_strategy::{from_config as gwas_strategy_from_config, GwasStrategyReport};
pub use results_repo::{GwasOutputSchema, OutputSchemaError};
pub use run::{execute_gwas_analysis_with_occurrences, GwasConfig, SharedRunHandles};

/// Run GWAS from a resolved config (CLI-free entry point).
///
/// The run id is `config.annotations.run_id`, generated when absent.
pub fn run_gwas(config: GwasConfig) -> Result<(), Box<dyn std::error::Error>> {
    run::execute_gwas_analysis(config).map(|_| ())
}
