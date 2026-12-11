//! Linkage disequilibrium engines: window LD reporting, LD-prune, and LD-clump.

mod inter_chrom;
pub mod ld_clump;
pub mod ld_matrix;
pub mod ld_output_policy;
pub mod ld_prune;
mod ld_stream;
pub mod packed_dense;
pub mod parameter_report;
pub mod parquet_ld;
mod prune_partition;
pub mod run_metadata;
mod sharded_sink;

pub use ld_clump::{
    make_ld_clump_schema, run_ld_clump, ClumpConfig, ClumpMode, ClumpOutputLayout, ClumpSampleSet,
    ClumpUnitKey, ClumpUnitSummary, DelimitedTextPValueSource, LdClumpRun, PValueSource,
    ParquetColumns, ParquetPValueSource, TextColumns,
};
pub use ld_matrix::{
    fetch_genotypes, signed_r_matrix, signed_r_matrix_from_genotypes, subset_variant_stats,
    LdSampleSubset, SignedLdMatrix, VariantSubsetStats,
};
pub use ld_prune::{
    run_ld_prune, DenseFastPath, LdPruneConfig, LdPruneRun, LdPruneSampleSet, PackMode, PruneMode,
    R2BoundSkip, SampleSetSummary,
};
pub use parameter_report::{LdClumpResolved, LdProvenance, LdPruneResolved, LdReportResolved};
pub use parquet_ld::{
    calculate_ld, calculate_ld_from_parquet, extract_position, make_ld_schema, LDConfig, LdMetrics,
    LdReportSummary,
};
