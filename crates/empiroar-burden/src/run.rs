//! Burden aggregation config and run entry point.

use std::error::Error;

use empiroar_genotype_io::agg_burdens::{process_gene_burdens, BurdenRunSummary};
use empiroar_storage::WriteMode;

/// Resolved inputs for a gene burden aggregation run.
///
/// Storage setup is not part of the config: the dataset read consumes
/// the process's accepted storage policy (a local dataset needs no
/// setup), so there is no worker field to forward.
#[derive(Debug, Clone)]
pub struct BurdenConfig {
    /// Path to the source roar genotype dataset (directory with `metadata.json`).
    pub dataset_path: String,
    /// Path to a burden-definition parquet file, directory, or glob pattern.
    pub burden_path: String,
    /// Destination directory for the partitioned roar output.
    pub output_path: String,
    /// Target variants per decode block (0 uses the aggregator default).
    pub block_size: usize,
    /// Overwrite/append semantics for the output dataset.
    pub write_mode: WriteMode,
}

/// Run gene burden aggregation from a resolved config.
pub fn run_burden(config: BurdenConfig) -> Result<BurdenRunSummary, Box<dyn Error>> {
    process_gene_burdens(
        &config.dataset_path,
        &config.burden_path,
        &config.output_path,
        config.block_size,
        config.write_mode,
    )
}
