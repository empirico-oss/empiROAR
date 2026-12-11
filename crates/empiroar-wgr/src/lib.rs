//! WGR Step 1: LOCO Offset Generation
//!
//! Fast ridge regression with Leave-One-Chromosome-Out cross-validation
//! to generate polygenic predictions for use as covariates in GWAS.

pub mod eigendecomposition_solver;
pub mod entities;
pub mod fold_io;
pub mod level0_spill;
mod level1;
pub mod loco_generator;
pub mod metadata;
pub mod preprocessing;
pub mod runner;
pub mod sparse_carrier;
mod target_chromosomes;
pub mod traits;

pub mod cohort;
pub mod parameter_report;
pub mod run;

// Re-export the minimal set of symbols consumed via the crate root by
// external callers. In-crate consumers use `crate::<module>::...` directly.
pub use entities::{
    GramStrategy, Level0Dimensions, Level0Schedule, LocoOffsets, WgrError, WgrFailedPhenotype,
    WgrInputs, WgrParameters, WgrPhenotypeResult, WgrPhenotypeRunStatus, WgrProcessingMetadata,
    WgrResults, WgrRunMetadata, WgrSampleSetMetadata, WgrTiming,
};
pub use parameter_report::{
    parameter_report, WgrInvocation, DOCUMENTED_NON_CLAP as WGR_DOCUMENTED_NON_CLAP,
    REPORT_ALLOWLIST as WGR_REPORT_ALLOWLIST,
};
pub use preprocessing::WgrPreprocessor;
pub use run::SimpleWgrConfig;
pub use run::{run_simple_wgr_with_case_count_gate, run_simple_wgr_with_occurrences};
pub use runner::cap_low_mem_malloc_arenas;

/// Run WGR LOCO generation from a domain config.
pub fn run_wgr(config: SimpleWgrConfig) -> Result<(), Box<dyn std::error::Error>> {
    run::run_simple_wgr_loco_generation(config)
}
