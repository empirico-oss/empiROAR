//! Partition work filter for determining remaining work.
//!
//! This module provides functionality to compute which (sample_set, chrom, phenotype)
//! combinations need processing based on existing partitions. It enables efficient
//! skip-existing behavior by computing the work manifest upfront.
//!
//! The work filter is reusable for any parquet partitioned output operation.

use log::{debug, info};
use std::collections::{HashMap, HashSet};

use super::partition_columns::{CHROM, PHENOTYPE_ID, SAMPLE_SET_ID};
use super::WriteMode;

/// Canonical log line emitted by callers when [`compute_skip_manifest`] reports
/// that every requested `(sample_set, chrom, phenotype)` triplet already exists
/// on disk. Pinned as a `pub const` so downstream tooling (e.g. the e2e smoke
/// checks) can grep for the exact substring across both the GWAS and WGR
/// binaries without per-callsite drift.
pub const ALL_PARTITIONS_EXIST_LOG: &str = "All partitions already exist - nothing to process";

/// Remaining work manifest: sample_set -> chrom -> phenotypes to process.
/// This structure enables efficient lookup during processing.
pub type WorkManifest = HashMap<String, HashMap<String, Vec<String>>>;

/// Summary statistics for work filtering.
#[derive(Debug, Clone)]
pub struct WorkSummary {
    /// Total number of (sample_set, chrom, phenotype) combinations
    pub total_combinations: usize,
    /// Number of combinations that already exist
    pub existing_combinations: usize,
    /// Number of combinations remaining to process
    pub remaining_combinations: usize,
    /// Number of sample sets with at least one remaining combination
    pub sample_sets_with_work: usize,
}

/// Partition work filter for determining remaining work.
///
/// This filter takes existing partition keys and input dimensions, then computes
/// which combinations need processing. It handles various partition column
/// configurations generically.
pub struct PartitionWorkFilter {
    existing_partitions: HashSet<String>,
    partition_columns: Vec<String>,
}

impl PartitionWorkFilter {
    /// Create a new partition work filter.
    ///
    /// # Arguments
    /// * `existing_partitions` - Set of existing partition keys (e.g., "sample_set_id=EUR/chrom=1/phenotype_id=pheno1")
    /// * `partition_columns` - Ordered list of partition columns (e.g., ["sample_set_id", "chrom", "phenotype_id"])
    pub fn new(existing_partitions: HashSet<String>, partition_columns: Vec<String>) -> Self {
        debug!(
            "Created PartitionWorkFilter with {} existing partitions and columns: {:?}",
            existing_partitions.len(),
            partition_columns
        );
        Self {
            existing_partitions,
            partition_columns,
        }
    }

    /// Build a partition key from context values.
    ///
    /// Only includes columns that are in the configured partition_columns.
    ///
    /// # Arguments
    /// * `sample_set_id` - Sample set identifier
    /// * `chrom` - Chromosome identifier
    /// * `phenotype_id` - Phenotype identifier
    ///
    /// # Returns
    /// Partition key string (e.g., "sample_set_id=EUR/chrom=1/phenotype_id=pheno1")
    pub fn build_partition_key(
        &self,
        sample_set_id: &str,
        chrom: &str,
        phenotype_id: &str,
    ) -> String {
        self.partition_columns
            .iter()
            .filter_map(|col| {
                let value = match col.as_str() {
                    SAMPLE_SET_ID => Some(sample_set_id),
                    CHROM => Some(chrom),
                    PHENOTYPE_ID => Some(phenotype_id),
                    _ => None,
                };
                value.map(|v| format!("{}={}", col, v))
            })
            .collect::<Vec<_>>()
            .join("/")
    }

    /// Check if a partition exists for the given combination.
    pub fn partition_exists(&self, sample_set_id: &str, chrom: &str, phenotype_id: &str) -> bool {
        let key = self.build_partition_key(sample_set_id, chrom, phenotype_id);
        self.existing_partitions.contains(&key)
    }

    /// Partition keys of the requested combinations that already exist.
    ///
    /// The complement of [`Self::compute_remaining_work`]: a merge preflight
    /// needs the keys it would write into, not the keys it would still compute.
    pub fn existing_work(
        &self,
        sample_sets: &[String],
        chroms: &[String],
        phenotypes: &[String],
    ) -> Vec<String> {
        let mut keys = Vec::new();
        for sample_set in sample_sets {
            for chrom in chroms {
                for phenotype in phenotypes {
                    if self.partition_exists(sample_set, chrom, phenotype) {
                        keys.push(self.build_partition_key(sample_set, chrom, phenotype));
                    }
                }
            }
        }
        keys
    }

    /// Compute the remaining work manifest.
    ///
    /// Returns a nested map: sample_set_id -> chrom -> Vec<phenotype_id>
    /// Only includes combinations that don't have existing partitions.
    ///
    /// # Arguments
    /// * `sample_sets` - All sample set IDs to consider
    /// * `chroms` - All chromosome IDs to consider
    /// * `phenotypes` - All phenotype IDs to consider
    pub fn compute_remaining_work(
        &self,
        sample_sets: &[String],
        chroms: &[String],
        phenotypes: &[String],
    ) -> WorkManifest {
        let mut manifest: WorkManifest = HashMap::new();

        for sample_set in sample_sets {
            let mut chr_map: HashMap<String, Vec<String>> = HashMap::new();

            for chrom in chroms {
                let remaining_phenotypes: Vec<String> = phenotypes
                    .iter()
                    .filter(|pheno| !self.partition_exists(sample_set, chrom, pheno))
                    .cloned()
                    .collect();

                if !remaining_phenotypes.is_empty() {
                    chr_map.insert(chrom.clone(), remaining_phenotypes);
                }
            }

            if !chr_map.is_empty() {
                manifest.insert(sample_set.clone(), chr_map);
            }
        }

        manifest
    }

    /// Compute summary statistics for the work filter.
    pub fn work_summary(
        &self,
        sample_sets: &[String],
        chroms: &[String],
        phenotypes: &[String],
    ) -> WorkSummary {
        let total_combinations = sample_sets.len() * chroms.len() * phenotypes.len();

        let mut existing_count = 0;
        let mut sample_sets_with_work = 0;

        for sample_set in sample_sets {
            let mut has_work = false;

            for chrom in chroms {
                for phenotype in phenotypes {
                    if self.partition_exists(sample_set, chrom, phenotype) {
                        existing_count += 1;
                    } else {
                        has_work = true;
                    }
                }
            }

            if has_work {
                sample_sets_with_work += 1;
            }
        }

        WorkSummary {
            total_combinations,
            existing_combinations: existing_count,
            remaining_combinations: total_combinations - existing_count,
            sample_sets_with_work,
        }
    }

    /// Log a summary of the work filter results.
    pub fn log_summary(&self, sample_sets: &[String], chroms: &[String], phenotypes: &[String]) {
        let summary = self.work_summary(sample_sets, chroms, phenotypes);

        info!("Work filter summary:");
        info!("  Total combinations: {}", summary.total_combinations);
        info!("  Existing (will skip): {}", summary.existing_combinations);
        info!(
            "  Remaining (will process): {}",
            summary.remaining_combinations
        );
        info!(
            "  Sample sets with work: {}/{}",
            summary.sample_sets_with_work,
            sample_sets.len()
        );

        if summary.remaining_combinations == 0 {
            info!("  {}", ALL_PARTITIONS_EXIST_LOG);
        } else {
            let skip_pct =
                (summary.existing_combinations as f64 / summary.total_combinations as f64) * 100.0;
            info!("  Skipping {:.1}% of work", skip_pct);
        }
    }

    /// Get the configured partition columns.
    pub fn partition_columns(&self) -> &[String] {
        &self.partition_columns
    }

    /// Get the number of existing partitions.
    pub fn existing_partition_count(&self) -> usize {
        self.existing_partitions.len()
    }

    /// Get the existing partitions set.
    pub fn existing_partitions(&self) -> &HashSet<String> {
        &self.existing_partitions
    }
}

/// Single source of truth for the skip-existing preflight decision shared by
/// the GWAS and WGR CLI handlers.
///
/// The caller scans the output prefix once, moves the scanned set into one
/// [`PartitionWorkFilter`], and hands that filter to every preflight that
/// reads the scan — the GWAS exact conflict enumeration borrows the same
/// filter this does — so the scanned set is never cloned per consumer. This
/// function maps `(write_mode, filter, dimensions)` to one of three outcomes:
///
/// - `None`: the write mode is not `AppendSkipExisting`, or the scan found
///   no existing partitions, so the caller should run normally without any
///   skip logic.
/// - `Some(manifest)` with `manifest.is_empty() == true`: every requested
///   `(sample_set, chrom, phenotype)` triplet already exists. The caller should
///   log [`ALL_PARTITIONS_EXIST_LOG`] and short-circuit before performing any
///   compute.
/// - `Some(manifest)` with non-empty content: partial coverage. The caller
///   should pass the manifest to its processing engine to filter out the
///   already-existing triplets while still computing the remaining ones.
///
/// The helper does not emit [`ALL_PARTITIONS_EXIST_LOG`]; that decision stays
/// with the caller so that each binary can decide what to do
/// (Tell-Don't-Ask). It does not perform any I/O either: the filter and the
/// dimension lists are computed by the caller from cheap metadata reads
/// (object-store list + parquet schema).
pub fn compute_skip_manifest(
    write_mode: WriteMode,
    filter: &PartitionWorkFilter,
    sample_sets: &[String],
    chromosomes: &[String],
    phenotypes: &[String],
) -> Option<WorkManifest> {
    // The gate for append-skip-existing (formerly `create_work_filter_for_mode`):
    // only append-skip-existing skips, and only a scan that found something
    // is worth filtering against.
    if write_mode != WriteMode::AppendSkipExisting || filter.existing_partition_count() == 0 {
        return None;
    }
    info!(
        "Creating partition work filter for skip-existing mode ({} existing partitions)",
        filter.existing_partition_count()
    );
    filter.log_summary(sample_sets, chromosomes, phenotypes);
    Some(filter.compute_remaining_work(sample_sets, chromosomes, phenotypes))
}
