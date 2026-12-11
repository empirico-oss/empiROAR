//! `empiroar-genetic-utils`: population-genetic analyses over Roar datasets.
//!
//! The first feature is a configurable principal component analysis,
//! numerically equivalent to Hail's `hwe_normalized_pca`, with plink-compatible
//! conventions exposed as non-default toggles.
//!
//! PCA is computed via the sample×sample Gram `G = MᵀM` as an internal kernel
//! (the same quantity plink forms for `--pca`). The `grm` module additionally
//! emits a standardized GRM (GCTA `--make-grm-alg 0` / SAIGE), either as a
//! scalable sparse output (screen + refine) or a full dense matrix. KING-robust
//! kinship (Manichaikul et al. 2010) is available via [`run_king`].

mod config;
mod entities;
mod gram;
mod grm;
mod king;
mod loadings;
mod normalize;
mod output;
mod parameter_report;
mod parquet_output;
mod projection;
mod run;
mod run_metadata;
mod solver;
mod streaming;

pub use config::{IdListProvenance, PcaConfig};
pub use entities::{MissingnessMode, PcaError, PcaResult, PcaSolverKind, ScoreScaling};
pub use grm::config::GrmConfig;
pub use grm::entities::{
    DenseGrmResult, GrmComputeMode, GrmError, GrmOutputFormat, GrmResult, SparseGrmEntry,
    SparseGrmResult,
};
pub use grm::gather::gather_scattered_sparse;
pub use grm::gather_report::{
    parameter_report as grm_gather_parameter_report, GrmGatherInvocation,
    GRM_GATHER_REPORT_ALLOWLIST,
};
pub use king::config::KingConfig;
pub use king::entities::{KingError, KingOutputKind, KingResult, KingTableRow, PairRestriction};
pub use king::parameter_report::{
    parameter_report as king_parameter_report, KingInvocation, KING_DOCUMENTED_NON_CLAP,
    KING_REPORT_ALLOWLIST,
};
#[cfg(feature = "king-bench")]
pub use king::{accumulate_block, accumulate_variant, pair_len};
#[cfg(feature = "king-bench")]
pub use king::{
    scan_stripes, KingCountsU32, StripeEmit, StripeEngineOutput, KING_COUNTS_U32_BYTES,
    STRIPE_RECORD_BYTES,
};
#[cfg(feature = "king-bench")]
pub use king::{DenseAccumulator, HybridAccumulator, PairCountAccumulator};
pub use output::{make_pca_eigenvalues_schema, make_pca_loadings_schema, make_pca_scores_schema};
pub use parameter_report::{
    grm_parameter_report, grm_sidecar_json, pca_parameter_report, pca_project_parameter_report,
    pca_sidecar_json, project_sidecar_json, GrmInvocation, PcaInvocation, PcaProjectInvocation,
    GRM_REPORT_ALLOWLIST, PCA_PROJECT_REPORT_ALLOWLIST, PCA_REPORT_ALLOWLIST,
};
pub use projection::{ProjectionConfig, ProjectionResult};
pub use run_metadata::{GRM_RUN, PCA_PROJECT_RUN, PCA_RUN};

/// Run genetic PCA from a domain config, writing partitioned parquet output and
/// returning the in-memory [`PcaResult`].
pub fn run_pca(config: PcaConfig) -> Result<PcaResult, Box<dyn std::error::Error>> {
    run::execute_pca_analysis(PcaInvocation::from_config(config))
}

/// [`run_pca`] with the boundary occurrence set.
///
/// `explicit` is the set of canonical field names the operator passed.
/// Membership, not equality with a default, decides `explicit` versus
/// `default`. `threads_explicit` covers `--threads` / the Python `threads`
/// keyword, which the occurrence extractor excludes.
pub fn run_pca_with_occurrences(
    config: PcaConfig,
    explicit: std::collections::BTreeSet<String>,
    source: empiroar_runtime::parameter_report::ParameterSource,
    threads_explicit: bool,
) -> Result<PcaResult, Box<dyn std::error::Error>> {
    run::execute_pca_analysis(PcaInvocation {
        config,
        explicit,
        source,
        threads_explicit,
    })
}

/// Project query genotypes onto a reference PCA's loadings, writing partitioned
/// parquet output and returning the in-memory [`ProjectionResult`]. The
/// analogue of Hail's `hl.experimental.pc_project`.
pub fn pc_project(
    config: ProjectionConfig,
) -> Result<ProjectionResult, Box<dyn std::error::Error>> {
    projection::execute_pc_projection(PcaProjectInvocation::from_config(config))
}

/// [`pc_project`] with the boundary occurrence set.
pub fn pc_project_with_occurrences(
    config: ProjectionConfig,
    explicit: std::collections::BTreeSet<String>,
    source: empiroar_runtime::parameter_report::ParameterSource,
    threads_explicit: bool,
) -> Result<ProjectionResult, Box<dyn std::error::Error>> {
    projection::execute_pc_projection(PcaProjectInvocation {
        config,
        explicit,
        source,
        threads_explicit,
    })
}

/// Compute a standardized GRM (GCTA `--make-grm-alg 0` / SAIGE) from a domain
/// config, writing the selected output formats and returning the in-memory
/// [`GrmResult`].
pub fn run_grm(config: GrmConfig) -> Result<GrmResult, Box<dyn std::error::Error>> {
    grm::execute_grm(GrmInvocation::from_config(config))
}

/// [`run_grm`] with the boundary occurrence set.
pub fn run_grm_with_occurrences(
    config: GrmConfig,
    explicit: std::collections::BTreeSet<String>,
    source: empiroar_runtime::parameter_report::ParameterSource,
    threads_explicit: bool,
) -> Result<GrmResult, Box<dyn std::error::Error>> {
    grm::execute_grm(GrmInvocation {
        config,
        explicit,
        source,
        threads_explicit,
    })
}

/// Compute dense KING-robust kinship (Manichaikul et al. 2010) from a domain
/// config, writing the selected table / matrix / cutoff outputs and returning
/// the in-memory [`KingResult`].
pub fn run_king(
    config: KingConfig,
    run_id: Option<String>,
) -> Result<KingResult, Box<dyn std::error::Error>> {
    king::execute_king(config, run_id)
}
