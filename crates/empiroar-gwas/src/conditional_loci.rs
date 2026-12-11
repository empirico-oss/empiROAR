//! Genome-wide stepwise-conditional loci mode.
//!
//! Discovers independent association loci from an existing GWAS Parquet output
//! (per chromosome, for a single sample-set/phenotype target), then runs the
//! existing stepwise-conditional decomposition inside each locus. Outputs one
//! flat per-round Parquet file and one contiguous summary Parquet file (both
//! keyed by `locus_id`), plus a JSONL metadata envelope carrying the full locus
//! catalog and run parameters.
//!
//! Internal layout (private modules; items are re-exported below):
//!
//! - `discovery`: read + filter the prior GWAS output and shape loci
//!   (`fixed-merge` faithful to the reference sketch, or `adaptive` for broad
//!   peaks).
//! - `runner`: orchestrate discovery + per-locus conditioning + combined
//!   output writing.
//! - `metadata`: run-level JSONL envelope with the locus catalog.

mod discovery;
mod metadata;
mod parameter_report;
mod runner;

pub use discovery::{DiscoveryParams, LocusRegion, LocusStrategy};
pub use metadata::{conditional_loci_parameters_json, CONDITIONAL_LOCI_RUN};
pub use parameter_report::{
    parameter_report_for as conditional_loci_parameter_report, ConditionalLociInvocation,
    DOCUMENTED_NON_CLAP as CONDITIONAL_LOCI_DOCUMENTED_NON_CLAP,
    REPORT_ALLOWLIST as CONDITIONAL_LOCI_REPORT_ALLOWLIST,
};
pub use runner::{
    admit_gwas_conditional_loci_write_mode, run_gwas_conditional_loci,
    run_gwas_conditional_loci_with_provenance, ConditionalLociConfig, ConditionalLociOutcome,
    ConditionalLociProvenance,
};
