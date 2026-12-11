//! Variant filtering module for transforming existing roar parquet datasets.
//!
//! Pipeline shape:
//!
//! 1. `plan_blocks` prunes row groups using a variant list, `--region`
//!    intervals, or both. The producer checks stored positions again after
//!    decode because a row group can overlap a region without all rows being
//!    inside it.
//! 2. Without an allowlist, selected row groups are packed into blocks of
//!    `rows_per_batch * batches_per_file`. With an allowlist, each decode
//!    block is one row group (`ALLOWLIST_DECODE_BLOCK_ROWS` plus
//!    `row_group_aligned`). Part size stays the writer threshold in both
//!    cases. Blocks are iterated in plan order so each chromosome's output
//!    positions stay monotonic.
//! 3. Each block is decoded via `process_block_genotype_batch` and the decoded
//!    variants are filtered in parallel with rayon. QC that does not use
//!    `--qc-samples` counts on the master index and returns before remap. A
//!    passing row is remapped at most once and handed to the writer as an
//!    `OrientedVariantRow`; the writer serializes it once.
//! 4. Passing rows are pushed to the current chromosome's `ChromosomeWriter`.
//!    A chromosome change finalizes that writer's partial part and drops the
//!    buffer. `batches_per_file` still closes a full part before the chromosome
//!    ends. A variant-id allowlist is pushed into the parquet `RowFilter` with
//!    `row_group_aligned(true)` and a one-row-group decode block. Part size
//!    stays the configured variant count.
//! 5. `StorageBackend::write_file` is the single output path for finalized
//!    parquet bytes and metadata.

use std::collections::HashSet;
use std::error::Error;
use std::time::Instant;

use log::{info, warn};
use serde::{Deserialize, Serialize};

use crate::convert_filters::{FilterCriteria, FilterStats};
use croaring::Bitmap;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_genotype_io::container_scope::union_decode_scope;
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_genotype_io::genotype_parquet_write::{
    GenotypeColumnCompression, GenotypeShardWriteOptions,
};
use empiroar_genotype_io::parquet_utils::{
    ChromosomeFileMapping, DatasetCodingMetadata, ParquetDatasetMetadata,
};
use empiroar_identity::variant_utils::RegionalInterval;
use empiroar_storage::{
    clear_analysis_output, create_storage_backend, refuse_overlapping_output, WriteMode,
};

mod metadata;
mod producer;
mod qc;
mod runner;
mod samples;
mod sink;

pub use metadata::write_filtered_metadata_run_metrics;

/// Number of blocks decoded ahead of the filter/sink consumer. Bounds peak
/// memory to roughly this many decoded blocks while giving the rayon pool
/// enough concurrent decode work to overlap with the serial sink write.
pub(super) const DECODE_PREFETCH_DEPTH: usize = 3;

/// Allowlist decode unit. `row_group_aligned` treats this as a lower bound, so
/// `1` plans one row group per block. Part size stays
/// `rows_per_batch * batches_per_file` and is not a decode-block size.
pub(super) const ALLOWLIST_DECODE_BLOCK_ROWS: usize = 1;

/// Test hook. A chromosome change finalizes the previous part before the next
/// chromosome is written. The integration child sets both variables so that
/// close is the moment cancellation becomes visible. The child variable keeps
/// the hook off in the parent harness, where the flag would cancel siblings.
#[cfg(test)]
pub(super) fn after_chromosome_finalized() {
    if std::env::var_os("EMPIROAR_FILTER_CANCEL_AFTER_CHROM").is_some()
        && std::env::var_os("EMPIROAR_FILTER_CANCEL_AFTER_CHROM_CHILD").is_some()
    {
        empiroar_core::cancel::request_cancel();
    }
}

/// Test hook. After this many successful part uploads, the next upload fails
/// before the bytes are stored. The child variable keeps the hook off in the
/// parent harness.
#[cfg(test)]
pub(super) fn fail_part_upload_if_armed(
    parts_already_uploaded: usize,
) -> Result<(), Box<dyn Error>> {
    let armed = std::env::var_os("EMPIROAR_FILTER_FAIL_PART_AFTER").is_some()
        && std::env::var_os("EMPIROAR_FILTER_FAIL_PART_AFTER_CHILD").is_some();
    if !armed {
        return Ok(());
    }
    let fail_after = std::env::var("EMPIROAR_FILTER_FAIL_PART_AFTER")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(usize::MAX);
    if parts_already_uploaded >= fail_after {
        return Err("forced part upload failure".into());
    }
    Ok(())
}

#[cfg(not(test))]
pub(super) fn after_chromosome_finalized() {}

#[cfg(not(test))]
pub(super) fn fail_part_upload_if_armed(
    _parts_already_uploaded: usize,
) -> Result<(), Box<dyn Error>> {
    Ok(())
}

/// Producer error sentinel: the writer thread exited before the producer
/// finished (its `sink_processed` or close failed), so a channel `send`
/// failed. The caller surfaces the writer's concrete error in place of this
/// generic marker.
pub(super) const WRITER_GONE: &str = "variant-filter writer thread terminated early";

/// Writer outcome sentinel: the producer failed and the writer kept mappings
/// for parts already finalized. The caller returns the producer's error.
pub(super) const WRITER_ABORTED: &str = "variant-filter writer aborted after producer error";

/// Configuration for the variant filter operation
#[derive(Debug, Clone)]
pub struct VariantFilterConfig {
    /// Input roar dataset path
    pub input_path: String,
    /// Output roar dataset path
    pub output_path: String,
    /// Sample IDs to include (if None, include all)
    pub include_samples_file: Option<String>,
    /// Sample IDs to exclude
    pub exclude_samples_file: Option<String>,
    /// Variant list file for inclusion filtering
    pub variant_list_file: Option<String>,
    /// `--region` intervals. Empty keeps every position. With a variant list,
    /// a row must satisfy both.
    pub regions: Vec<RegionalInterval>,
    /// Minimum minor allele count
    pub min_mac: Option<u32>,
    /// Maximum minor allele count
    pub max_mac: Option<u32>,
    /// Minimum minor allele frequency
    pub min_maf: Option<f64>,
    /// Maximum minor allele frequency
    pub max_maf: Option<f64>,
    /// Maximum missingness rate
    pub max_missingness: Option<f64>,
    /// Minimum HWE p-value
    pub min_hwe_pvalue: Option<f64>,
    /// Sample file the MAC/MAF/missingness/HWE counts are taken over.
    /// `--exclude-samples` drops a QC id. An `--include-samples` omission
    /// does not: the id is still in the source cohort.
    pub qc_samples_file: Option<String>,
    /// Number of threads for processing
    pub num_threads: usize,
    /// Description for output dataset
    pub description: String,
    /// Rows per batch for output
    pub rows_per_batch: usize,
    /// Batches per file for output
    pub batches_per_file: usize,
    /// Parquet compression for the `genotypes` column
    pub genotype_compression: GenotypeColumnCompression,
    /// Write mode for handling existing output data
    pub write_mode: WriteMode,
    /// Enable resource profiling for this run.
    pub resource_profile_enabled: bool,
    /// Sampling interval for resource profiling, in seconds.
    pub resource_profile_interval_seconds: f64,
    /// Optional output parquet path for resource profile timeseries.
    pub resource_profile_output_timeseries: Option<String>,
    /// In-memory variant-id allowlist. When set, it takes precedence over
    /// `variant_list_file` (the file is not read). Both `sample` modes inject
    /// their pre-resolved selection here (count's bottom-N and fraction's
    /// Bernoulli-kept ids), so neither stages a temporary list file.
    pub variant_ids: Option<HashSet<String>>,
    /// Sampling provenance to attach to the output metadata. `selected_count`
    /// and `selected_by_chrom` are completed during finalize from the write
    /// mappings; the rest is supplied by the sample runner.
    pub sample_provenance: Option<SampleProvenance>,
}

/// Catalog description of a filtered dataset when the operator gives none.
pub const DEFAULT_DESCRIPTION: &str = "Filtered dataset";

/// Provenance recorded in the sampled dataset's `metadata.json` alongside the
/// `variant_filter` provenance. `selected_count` and `selected_by_chrom` are
/// filled in once the write pass has determined which variants landed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleProvenance {
    /// `"count"` or `"fraction"`.
    pub mode: String,
    /// Seed keying the per-variant hash.
    pub seed: u64,
    /// Requested exact count (count mode only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_count: Option<usize>,
    /// Requested keep-probability (fraction mode only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_fraction: Option<f64>,
    /// Number of variants actually written.
    pub selected_count: usize,
    /// Total variants in the input dataset.
    pub total_variants: usize,
    /// Selected variant count per chromosome (documents genome-wide coverage).
    pub selected_by_chrom: std::collections::BTreeMap<String, usize>,
    /// RFC 3339 timestamp when sampling ran.
    pub sampled_at_utc: String,
    /// empiroar package version that produced the sample.
    pub package_version: String,
}

impl Default for VariantFilterConfig {
    fn default() -> Self {
        Self {
            input_path: String::new(),
            output_path: String::new(),
            include_samples_file: None,
            exclude_samples_file: None,
            variant_list_file: None,
            regions: Vec::new(),
            min_mac: None,
            max_mac: None,
            min_maf: None,
            max_maf: None,
            max_missingness: None,
            min_hwe_pvalue: None,
            qc_samples_file: None,
            num_threads: num_cpus::get(),
            description: DEFAULT_DESCRIPTION.to_string(),
            rows_per_batch: 1000,
            batches_per_file: 10,
            genotype_compression: GenotypeColumnCompression::default(),
            write_mode: WriteMode::ErrorIfExists,
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 10.0,
            resource_profile_output_timeseries: None,
            variant_ids: None,
            sample_provenance: None,
        }
    }
}

impl VariantFilterConfig {
    /// MAC, MAF, and missingness bounds as the shared value.
    pub fn thresholds(&self) -> empiroar_identity::variant_qc_thresholds::VariantQcThresholds {
        empiroar_identity::variant_qc_thresholds::VariantQcThresholds {
            min_mac: self.min_mac,
            max_mac: self.max_mac,
            min_maf: self.min_maf,
            max_maf: self.max_maf,
            max_missingness: self.max_missingness,
        }
    }

    pub fn shard_write_options(&self) -> GenotypeShardWriteOptions {
        GenotypeShardWriteOptions {
            rows_per_batch: self.rows_per_batch,
            batches_per_file: self.batches_per_file,
            genotype_compression: self.genotype_compression,
        }
    }
}

/// Provenance information for filtered datasets
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterProvenance {
    /// Source dataset path
    pub source_path: String,
    /// Original sample count before filtering
    pub original_sample_count: usize,
    /// Sample count after filtering
    pub filtered_sample_count: usize,
    /// Include samples file used (if any)
    pub include_samples_file: Option<String>,
    /// Number of samples in include file
    pub include_samples_count: Option<usize>,
    /// Exclude samples file used (if any)
    pub exclude_samples_file: Option<String>,
    /// Number of samples in exclude file
    pub exclude_samples_count: Option<usize>,
    /// Variant QC filter criteria
    pub variant_qc_criteria: Option<FilterCriteria>,
    /// QC samples file used (if any)
    pub qc_samples_file: Option<String>,
    /// Variant filter statistics
    pub variant_filter_stats: Option<FilterStatsInfo>,
    /// Timestamp when filtering was performed
    pub filtered_at_utc: String,
    /// Package version
    pub package_version: String,
}

/// Serializable version of FilterStats
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterStatsInfo {
    pub total_input: usize,
    pub passed: usize,
    pub rejected_by_invalid_id: usize,
    pub rejected_by_variant_list: usize,
    pub rejected_by_mac: usize,
    pub rejected_by_maf: usize,
    pub rejected_by_missingness: usize,
    pub rejected_by_hwe: usize,
    /// Absent from metadata written before `--region`, which reads as 0.
    #[serde(default)]
    pub rejected_by_region: usize,
}

impl From<&FilterStats> for FilterStatsInfo {
    fn from(stats: &FilterStats) -> Self {
        Self {
            total_input: stats.total_input,
            passed: stats.passed,
            rejected_by_invalid_id: stats.rejected_by_invalid_id,
            rejected_by_variant_list: stats.rejected_by_variant_list,
            rejected_by_mac: stats.rejected_by_mac,
            rejected_by_maf: stats.rejected_by_maf,
            rejected_by_missingness: stats.rejected_by_missingness,
            rejected_by_hwe: stats.rejected_by_hwe,
            rejected_by_region: stats.rejected_by_region,
        }
    }
}

/// Extended metadata for filtered datasets.
#[derive(Clone, Serialize, Deserialize)]
pub struct FilteredDatasetMetadata {
    #[serde(flatten)]
    pub base: ParquetDatasetMetadata,
    pub filter_provenance: FilterProvenance,
    /// Present only for `sample` runs; documents the random selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_provenance: Option<SampleProvenance>,
}

impl std::ops::Deref for FilteredDatasetMetadata {
    type Target = ParquetDatasetMetadata;

    fn deref(&self) -> &ParquetDatasetMetadata {
        &self.base
    }
}

impl std::ops::DerefMut for FilteredDatasetMetadata {
    fn deref_mut(&mut self) -> &mut ParquetDatasetMetadata {
        &mut self.base
    }
}

impl FilteredDatasetMetadata {
    pub fn new(base: ParquetDatasetMetadata, filter_provenance: FilterProvenance) -> Self {
        Self {
            base,
            filter_provenance,
            sample_provenance: None,
        }
    }
}

/// Runner for variant filtering operations
pub struct VariantFilterRunner {
    pub(super) config: VariantFilterConfig,
    /// Mode admitted by the entry point. Direct callers copy `config.write_mode`.
    pub(super) write_mode: WriteMode,
}

impl VariantFilterRunner {
    /// A runner that writes with `config.write_mode`. Variant-filter supports
    /// every mode, so a direct caller needs no admission.
    pub fn new(config: VariantFilterConfig) -> Self {
        let write_mode = config.write_mode;
        Self::admitted(config, write_mode)
    }

    /// A runner that writes with the mode its entry admitted.
    pub(crate) fn admitted(config: VariantFilterConfig, write_mode: WriteMode) -> Self {
        Self { config, write_mode }
    }

    /// Validate and prepare output path according to write mode.
    pub fn validate_output_path(&self) -> Result<(), Box<dyn Error>> {
        // Refuse before any clear or write. The output is the input tree when
        // it equals the input, aliases it, contains it, or sits inside it.
        // Overwrite of a parent deletes the input with the rest of that
        // parent. The other modes would replace or skip the source they
        // still need to read.
        // A resolve error is not "distinct". Falling open to the lexical
        // spelling would clear an alias whose canonical path could not be read.
        refuse_overlapping_output([&self.config.input_path], &self.config.output_path)?;
        let storage = create_storage_backend(&self.config.output_path)
            .map_err(|e| format!("Failed to create storage backend: {}", e))?;
        let metadata_path = storage.join_path(&self.config.output_path, "metadata.json");
        let metadata_exists = storage.file_exists(&metadata_path).map_err(|e| {
            format!(
                "Failed checking output metadata path '{}': {}",
                metadata_path, e
            )
        })?;

        match self.write_mode {
            WriteMode::ErrorIfExists if metadata_exists => Err(format!(
                "Output directory '{}' already contains metadata.json. \
                 Use a different output path or choose a different --write-mode.",
                self.config.output_path
            )
            .into()),
            WriteMode::Overwrite => {
                let exists = storage.exists(&self.config.output_path).map_err(|e| {
                    format!(
                        "Failed checking output path '{}': {}",
                        self.config.output_path, e
                    )
                })?;
                if exists {
                    check_cancelled()?;
                    // Leave `logs/` in place. `remove_dir_all` on the whole
                    // root would unlink the open run log dispatch already opened.
                    clear_analysis_output(storage.as_ref(), &self.config.output_path)
                        .map_err(|e| format!("Failed to clear output directory: {}", e))?;
                }
                storage
                    .create_dir_all(&self.config.output_path)
                    .map_err(|e| format!("Failed to create output directory: {}", e))?;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Execute the variant filtering operation
    #[cfg_attr(
        feature = "otel",
        tracing::instrument(skip_all, name = "variant_filter.execute")
    )]
    pub fn execute(&self) -> Result<FilteringResult, Box<dyn Error>> {
        check_cancelled()?;
        let start_time = Instant::now();
        // Resolved before the output is prepared, so a missing list or an
        // ambiguous ld-prune root leaves an overwrite target untouched.
        let variant_list = self.resolve_variant_list()?;
        let storage = create_storage_backend(&self.config.output_path)
            .map_err(|e| format!("Failed to create storage backend: {}", e))?;
        let write_plan = self.prepare_output_plan(storage.as_ref())?;
        let input_repo = ParquetGenotypeRepository::new(&self.config.input_path)?;
        if let Some(list) = &variant_list {
            list.report_coverage(&input_repo.dataset_chromosomes(), &[], None);
        }
        let input_context =
            self.load_input_context(&input_repo, write_plan.existing_metadata.as_ref())?;
        let pipeline =
            self.build_filter_pipeline(&input_repo, &input_context, variant_list.as_deref())?;
        let decode_scope = decode_scope_bitmap(&input_repo, &input_context);
        let sink_result = self.run_streaming_pipeline(
            &input_repo,
            &pipeline,
            &decode_scope,
            write_plan,
            storage.clone(),
            &input_context,
        )?;
        self.finalize(
            input_context,
            pipeline.criteria,
            sink_result,
            storage,
            start_time,
        )
    }

    fn resolve_sample_filtering(
        &self,
        source_sample_ids: &[String],
    ) -> Result<(Vec<String>, Option<usize>, Option<usize>, HashSet<String>), Box<dyn Error>> {
        info!("Resolving sample filtering...");
        let include_path = self.config.include_samples_file.clone();
        let include_set = if let Some(ref file_path) = include_path {
            let ids = Self::load_sample_ids_from_file(file_path)?;
            info!("Loaded {} sample IDs from include file", ids.len());
            Some(ids)
        } else {
            None
        };

        let exclude_path = self.config.exclude_samples_file.clone();
        let exclude_set = if let Some(ref file_path) = exclude_path {
            let ids = Self::load_sample_ids_from_file(file_path)?;
            info!("Loaded {} sample IDs from exclude file", ids.len());
            Some(ids)
        } else {
            None
        };

        let filtered_sample_ids = Self::filter_samples_preserving_order(
            source_sample_ids,
            include_set.as_ref(),
            exclude_set.as_ref(),
        );

        if filtered_sample_ids.is_empty() {
            return Err(empty_sample_filter_message(
                source_sample_ids,
                include_set.as_ref(),
                exclude_set.as_ref(),
                include_path.as_deref(),
                exclude_path.as_deref(),
            )
            .into());
        }

        let original = source_sample_ids.len();
        info!(
            "Sample filtering: {} -> {} samples ({} removed)",
            original,
            filtered_sample_ids.len(),
            original - filtered_sample_ids.len()
        );

        let source_set: HashSet<&String> = source_sample_ids.iter().collect();
        if let Some(ref include_ids) = include_set {
            let missing = include_ids
                .iter()
                .filter(|id| !source_set.contains(id))
                .count();
            if missing > 0 {
                warn!(
                    "{} samples from include file '{}' not found in source dataset",
                    missing,
                    include_path.as_deref().unwrap_or("")
                );
            }
        }
        if let Some(ref exclude_ids) = exclude_set {
            let missing = exclude_ids
                .iter()
                .filter(|id| !source_set.contains(id))
                .count();
            if missing > 0 {
                warn!(
                    "{} samples from exclude file '{}' not found in source dataset",
                    missing,
                    exclude_path.as_deref().unwrap_or("")
                );
            }
        }

        let include_count = include_set.as_ref().map(|s| s.len());
        let exclude_count = exclude_set.as_ref().map(|s| s.len());
        let excluded_ids = exclude_set.unwrap_or_default();
        Ok((
            filtered_sample_ids,
            include_count,
            exclude_count,
            excluded_ids,
        ))
    }
}

/// Result of a filtering operation
#[derive(Debug)]
pub struct FilteringResult {
    pub total_samples_input: usize,
    pub total_samples_output: usize,
    pub total_variants_input: usize,
    pub total_variants_output: usize,
    pub filter_stats: Option<FilterStats>,
    pub elapsed_seconds: f64,
}

fn absent_sample_id<'a>(
    requested: Option<&'a HashSet<String>>,
    source_sample_ids: &'a [String],
) -> Option<&'a str> {
    let source: HashSet<&str> = source_sample_ids.iter().map(String::as_str).collect();
    requested
        .and_then(|set| set.iter().find(|id| !source.contains(id.as_str())))
        .map(String::as_str)
}

fn empty_sample_filter_message(
    source_sample_ids: &[String],
    include: Option<&HashSet<String>>,
    exclude: Option<&HashSet<String>>,
    include_path: Option<&str>,
    exclude_path: Option<&str>,
) -> String {
    let dataset = source_sample_ids
        .first()
        .map(String::as_str)
        .unwrap_or("(none)");
    // Quote an id from the named file that is absent from the dataset. An
    // include file is named first. When every id in that file is present, the
    // other file removed the remaining cohort — do not quote a dataset id as
    // if it were the miss.
    if let Some(path) = include_path {
        if let Some(missing) = absent_sample_id(include, source_sample_ids) {
            return format!(
                "No samples remain after filtering. --include-samples '{path}' requested '{missing}' but the dataset sample ids include '{dataset}'."
            );
        }
        if exclude_path.is_some() {
            return format!(
                "No samples remain after filtering. --exclude-samples removed the remaining cohort. --include-samples '{path}' named only ids present in the dataset, which include '{dataset}'."
            );
        }
        return format!(
            "No samples remain after filtering. --include-samples '{path}' requested '(none)' but the dataset sample ids include '{dataset}'."
        );
    }
    if let Some(path) = exclude_path {
        if let Some(missing) = absent_sample_id(exclude, source_sample_ids) {
            return format!(
                "No samples remain after filtering. --exclude-samples '{path}' requested '{missing}' but the dataset sample ids include '{dataset}'."
            );
        }
        return format!(
            "No samples remain after filtering. --exclude-samples '{path}' removed the remaining cohort. Every id in that file is present in the dataset, which includes '{dataset}'."
        );
    }
    format!(
        "No samples remain after filtering. Requested '(none)' but the dataset sample ids include '{dataset}'."
    )
}

pub(super) fn check_cancelled() -> Result<(), Box<dyn Error>> {
    if empiroar_core::cancel::is_cancelled() {
        Err(Box::new(empiroar_core::cancel::Cancelled))
    } else {
        Ok(())
    }
}

#[derive(Clone)]
pub(super) struct ExistingOutputMetadata {
    pub(super) sample_ids: Vec<String>,
    pub(super) file_mappings: Vec<ChromosomeFileMapping>,
}

pub(super) struct InputContext {
    pub(super) original_sample_count: usize,
    pub(super) source_sample_ids: Vec<String>,
    pub(super) filtered_sample_ids: Vec<String>,
    pub(super) include_count: Option<usize>,
    pub(super) exclude_count: Option<usize>,
    pub(super) qc_sample_ids: Option<Vec<String>>,
    /// The input's coding contract, which the output carries forward.
    pub(super) coding: DatasetCodingMetadata,
}

/// Master indices QC counts and the writer both observe.
///
/// QC ids and output ids can occupy different containers. Either bitmap
/// alone drops a container the other still needs. Ids absent from the
/// master have no bit. Built once, before the request borrows it.
fn decode_scope_bitmap(
    input_repo: &ParquetGenotypeRepository,
    input_context: &InputContext,
) -> Bitmap {
    let output = input_repo.build_sample_filter(&input_context.filtered_sample_ids);
    match input_context.qc_sample_ids.as_deref() {
        Some(qc_ids) => {
            let qc = input_repo.build_sample_filter(qc_ids);
            union_decode_scope(&[qc.keep_bitmap(), output.keep_bitmap()])
        }
        None => union_decode_scope(&[output.keep_bitmap()]),
    }
}

pub(super) fn dataset_coding_of(input_context: &InputContext) -> DatasetGenotypeCoding {
    DatasetGenotypeCoding::from_dataset_metadata(
        input_context.coding.minor_allele_encoded,
        input_context.coding.reference_used,
    )
}

use sink::SinkResult;

/// Clears the process-wide cancel flag when a cancellation test returns.
/// Sibling modules can name this; a `pub(super)` item inside the private
/// `tests` module cannot.
#[cfg(test)]
pub(super) struct ResetCancellation;

#[cfg(test)]
impl Drop for ResetCancellation {
    fn drop(&mut self) {
        empiroar_core::cancel::reset_cancel();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    // Test-only: these fixtures open local backends directly through the
    // factory; a local path never consults the storage-policy owner, so no
    // runtime is built.
    use empiroar_storage::create_storage_backend;

    #[test]
    fn cancellation_before_preflight_does_not_create_output() {
        const CHILD: &str = "EMPIROAR_FILTER_CANCEL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "variant_filter::tests::cancellation_before_preflight_does_not_create_output",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let _reset = ResetCancellation;
        empiroar_core::cancel::request_cancel();
        let dir = TempDir::new().unwrap();
        let output = dir.path().join("out");
        let config = VariantFilterConfig {
            input_path: dir
                .path()
                .join("missing-input")
                .to_string_lossy()
                .to_string(),
            output_path: output.to_string_lossy().to_string(),
            ..VariantFilterConfig::default()
        };

        let err = VariantFilterRunner::new(config)
            .execute()
            .expect_err("cancelled preflight");

        assert!(empiroar_core::cancel::is_cancelled_message(
            &err.to_string()
        ));
        assert!(!output.exists());
    }

    fn overwrite_runner(output: &std::path::Path) -> VariantFilterRunner {
        VariantFilterRunner::new(VariantFilterConfig {
            input_path: output
                .parent()
                .unwrap()
                .join("not-the-output")
                .to_string_lossy()
                .to_string(),
            output_path: output.to_string_lossy().to_string(),
            write_mode: WriteMode::Overwrite,
            num_threads: 1,
            ..VariantFilterConfig::default()
        })
    }

    /// Dispatch creates `{output}/logs/` before overwrite. That directory is
    /// not analysis output and must survive the clear.
    #[test]
    fn overwrite_preserves_logs_and_removes_analysis_output() {
        let dir = TempDir::new().unwrap();
        let output = dir.path().join("out");
        let log_path = output.join("logs").join("keep.log");
        std::fs::create_dir_all(log_path.parent().unwrap()).unwrap();
        std::fs::write(&log_path, b"open-run-log").unwrap();
        std::fs::write(output.join("sentinel"), b"stale-analysis").unwrap();
        let chrom = output.join("chrom=1");
        std::fs::create_dir_all(&chrom).unwrap();
        std::fs::write(chrom.join("part.parquet"), b"stale-partition").unwrap();

        overwrite_runner(&output)
            .validate_output_path()
            .expect("overwrite with logs");

        assert_eq!(
            std::fs::read(&log_path).unwrap(),
            b"open-run-log",
            "overwrite must leave logs/ untouched"
        );
        // The open log's inode must still accept an append. Unlink-and-recreate
        // would leave the dispatch handle writing to a deleted file.
        let mut appended = std::fs::OpenOptions::new()
            .append(true)
            .open(&log_path)
            .expect("logs/keep.log still open for append");
        use std::io::Write;
        writeln!(appended, "after-clear").unwrap();
        appended.flush().unwrap();
        let text = std::fs::read_to_string(&log_path).unwrap();
        assert!(
            text.contains("open-run-log") && text.contains("after-clear"),
            "append after overwrite must land in the preserved log: {text}"
        );
        assert!(
            !output.join("sentinel").exists(),
            "overwrite must delete analysis files other than logs/"
        );
        assert!(
            !chrom.exists(),
            "overwrite must delete analysis directories other than logs/"
        );
        assert!(output.is_dir());
    }

    /// A root with no `logs` child is still removed entirely, then recreated.
    #[test]
    fn overwrite_without_logs_clears_root() {
        let dir = TempDir::new().unwrap();
        let output = dir.path().join("out");
        std::fs::create_dir_all(&output).unwrap();
        std::fs::write(output.join("stale.txt"), b"stale").unwrap();

        overwrite_runner(&output)
            .validate_output_path()
            .expect("overwrite without logs");

        assert!(
            !output.join("stale.txt").exists(),
            "overwrite of a root with no logs must remove prior children"
        );
        assert!(output.is_dir());
    }

    #[test]
    fn overwrite_of_missing_root_creates_it() {
        let dir = TempDir::new().unwrap();
        let output = dir.path().join("out");
        assert!(!output.exists());

        overwrite_runner(&output)
            .validate_output_path()
            .expect("overwrite of a missing root");

        assert!(output.is_dir());
        assert!(!output.join("logs").exists());
    }

    #[test]
    fn cancellation_before_metadata_commit_omits_success_metadata() {
        const CHILD: &str = "EMPIROAR_FILTER_METADATA_CANCEL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "variant_filter::tests::cancellation_before_metadata_commit_omits_success_metadata",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let _reset = ResetCancellation;
        let dir = TempDir::new().unwrap();
        let output = dir.path().join("out");
        let config = VariantFilterConfig {
            output_path: output.to_string_lossy().to_string(),
            ..VariantFilterConfig::default()
        };
        let runner = VariantFilterRunner::new(config.clone());
        // Local fixture path: the test-only budget is never consulted.
        let storage = create_storage_backend(&config.output_path).unwrap();
        let input_context = InputContext {
            original_sample_count: 1,
            source_sample_ids: vec!["s1".to_string()],
            filtered_sample_ids: vec!["s1".to_string()],
            include_count: None,
            exclude_count: None,
            qc_sample_ids: None,
            coding: DatasetCodingMetadata::TIER_C,
        };
        let sink_result = SinkResult {
            mappings: Vec::new(),
            stats: FilterStats::default(),
            total_written_new: 1,
            skipped_existing: 0,
        };
        empiroar_core::cancel::request_cancel();

        let err = runner
            .finalize(input_context, None, sink_result, storage, Instant::now())
            .expect_err("cancelled metadata commit");

        assert!(empiroar_core::cancel::is_cancelled_message(
            &err.to_string()
        ));
        assert!(!output.join("metadata.json").exists());
    }

    #[test]
    fn filter_stats_info_without_region_counter_reads_as_zero() {
        let legacy = serde_json::json!({
            "total_input": 3,
            "passed": 2,
            "rejected_by_invalid_id": 0,
            "rejected_by_variant_list": 1,
            "rejected_by_mac": 0,
            "rejected_by_maf": 0,
            "rejected_by_missingness": 0,
            "rejected_by_hwe": 0
        });
        let info: FilterStatsInfo = serde_json::from_value(legacy).expect("legacy stats");
        assert_eq!(info.rejected_by_region, 0);
        assert_eq!(info.rejected_by_variant_list, 1);
        let legacy_criteria: FilterCriteria = serde_json::from_value(serde_json::json!({
            "min_mac": null, "max_mac": null, "min_maf": null, "max_maf": null,
            "max_missingness": null, "min_hwe_pvalue": null,
            "variant_list_file": null, "variant_list_count": null
        }))
        .expect("legacy criteria");
        assert!(legacy_criteria.regions.is_none());
        assert!(serde_json::to_value(&legacy_criteria)
            .unwrap()
            .get("regions")
            .is_none());
    }

    #[test]
    fn filtered_dataset_metadata_flattens_parquet_fields_on_the_wire() {
        let provenance = FilterProvenance {
            source_path: "/in.roar".to_string(),
            original_sample_count: 2,
            filtered_sample_count: 2,
            include_samples_file: None,
            include_samples_count: None,
            exclude_samples_file: None,
            exclude_samples_count: None,
            variant_qc_criteria: None,
            qc_samples_file: None,
            variant_filter_stats: Some(FilterStatsInfo {
                total_input: 10,
                passed: 8,
                rejected_by_invalid_id: 0,
                rejected_by_variant_list: 0,
                rejected_by_mac: 1,
                rejected_by_maf: 0,
                rejected_by_missingness: 1,
                rejected_by_hwe: 0,
                rejected_by_region: 0,
            }),
            filtered_at_utc: "2024-01-01T00:00:00Z".to_string(),
            package_version: "0.1.0".to_string(),
        };
        let metadata = FilteredDatasetMetadata::new(
            ParquetDatasetMetadata {
                total_sample_count: 2,
                total_entity_count: 8,
                sample_ids: vec!["s1".into(), "s2".into()],
                description: "filtered".into(),
                file_mappings: vec![],
                roar_format_version: empiroar_core::CURRENT_ROAR_FORMAT_VERSION,
                package_version: "0.1.0".into(),
                last_updated_utc: "2024-01-01T00:00:00Z".into(),
                duration_seconds: None,
                resource_profile: None,
                reference_used: true,
                minor_allele_encoded: false,
                reference_unaligned_variants: None,
                genetic_entity_type: Default::default(),
                hard_calls: None,
            },
            provenance,
        );

        let json = serde_json::to_value(&metadata).expect("serialize");
        assert_eq!(json["total_sample_count"], 2);
        assert_eq!(json["reference_used"], true);
        assert_eq!(json["filter_provenance"]["source_path"], "/in.roar");

        let round_trip: FilteredDatasetMetadata =
            serde_json::from_value(json).expect("deserialize flat json");
        assert_eq!(round_trip.total_entity_count, 8);
        assert!(round_trip.reference_used);
        assert_eq!(
            round_trip
                .filter_provenance
                .variant_filter_stats
                .expect("stats")
                .passed,
            8
        );
    }

    #[test]
    fn filtered_dataset_metadata_deref_mut_updates_shared_base_fields() {
        let provenance = FilterProvenance {
            source_path: "/in.roar".to_string(),
            original_sample_count: 1,
            filtered_sample_count: 1,
            include_samples_file: None,
            include_samples_count: None,
            exclude_samples_file: None,
            exclude_samples_count: None,
            variant_qc_criteria: None,
            qc_samples_file: None,
            variant_filter_stats: None,
            filtered_at_utc: "2024-01-01T00:00:00Z".to_string(),
            package_version: "0.1.0".to_string(),
        };
        let mut metadata = FilteredDatasetMetadata::new(
            ParquetDatasetMetadata {
                total_sample_count: 1,
                total_entity_count: 1,
                sample_ids: vec!["s1".into()],
                description: "filtered".into(),
                file_mappings: vec![],
                roar_format_version: empiroar_core::CURRENT_ROAR_FORMAT_VERSION,
                package_version: "0.1.0".into(),
                last_updated_utc: "2024-01-01T00:00:00Z".into(),
                duration_seconds: None,
                resource_profile: None,
                reference_used: false,
                minor_allele_encoded: false,
                reference_unaligned_variants: None,
                genetic_entity_type: Default::default(),
                hard_calls: None,
            },
            provenance,
        );

        metadata.duration_seconds = Some(3.5);
        assert_eq!(metadata.base.duration_seconds, Some(3.5));
    }

    #[test]
    fn config_default_has_expected_output_layout() {
        let c = VariantFilterConfig::default();
        assert_eq!(c.rows_per_batch, 1000);
        assert_eq!(c.batches_per_file, 10);
        assert_eq!(c.write_mode, WriteMode::ErrorIfExists);
        assert!(!c.resource_profile_enabled);
        assert_eq!(c.description, "Filtered dataset");
    }

    #[test]
    fn shard_write_options_mirror_config_layout() {
        let c = VariantFilterConfig {
            rows_per_batch: 256,
            batches_per_file: 4,
            ..Default::default()
        };
        let opts = c.shard_write_options();
        assert_eq!(opts.rows_per_batch, 256);
        assert_eq!(opts.batches_per_file, 4);
        assert_eq!(opts.genotype_compression, c.genotype_compression);
    }

    #[test]
    fn an_unresolvable_variant_list_leaves_an_overwrite_target_untouched() {
        let dir = TempDir::new().unwrap();
        let output = dir.path().join("out");
        std::fs::create_dir_all(&output).unwrap();
        std::fs::write(output.join("metadata.json"), b"{}").unwrap();
        let missing = dir.path().join("prune.in").to_string_lossy().into_owned();
        let config = VariantFilterConfig {
            input_path: dir.path().join("in.roar").to_string_lossy().into_owned(),
            output_path: output.to_string_lossy().into_owned(),
            variant_list_file: Some(missing.clone()),
            write_mode: WriteMode::Overwrite,
            ..VariantFilterConfig::default()
        };

        let err = VariantFilterRunner::new(config)
            .execute()
            .expect_err("a missing list must fail");

        assert_eq!(
            err.to_string(),
            format!(
                "--variant-list '{missing}' does not exist. Pass an existing variant list file \
                 or an ld-prune output directory"
            )
        );
        assert_eq!(std::fs::read(output.join("metadata.json")).unwrap(), b"{}");
    }

    #[test]
    fn in_memory_ids_take_precedence_over_the_list_value() {
        let config = VariantFilterConfig {
            variant_list_file: Some("/nonexistent/list.txt".to_string()),
            variant_ids: Some(HashSet::from(["chr1:1:A:G".to_string()])),
            ..VariantFilterConfig::default()
        };
        let runner = VariantFilterRunner::new(config);
        let resolved = runner.resolve_variant_list().expect("nothing is read");
        assert!(resolved.is_none());
        assert_eq!(
            runner.variant_id_allowlist(None),
            Some(HashSet::from(["chr1:1:A:G".to_string()]))
        );
    }

    #[test]
    fn an_empty_include_intersection_names_the_flag_path_and_example_ids() {
        let dir = TempDir::new().unwrap();
        let include = dir.path().join("include.txt");
        std::fs::write(&include, "NOBODY\n").unwrap();
        let source = vec!["SAMPLE_A".to_owned(), "SAMPLE_B".to_owned()];
        let runner = VariantFilterRunner::new(VariantFilterConfig {
            include_samples_file: Some(include.to_string_lossy().into_owned()),
            ..VariantFilterConfig::default()
        });
        let err = runner
            .resolve_sample_filtering(&source)
            .expect_err("no overlap");
        let msg = err.to_string();
        assert!(msg.contains("No samples remain"), "{msg}");
        assert!(msg.contains("--include-samples"), "{msg}");
        assert!(msg.contains(include.to_str().unwrap()), "{msg}");
        assert!(msg.contains("NOBODY"), "{msg}");
        assert!(msg.contains("SAMPLE_A"), "{msg}");
    }

    #[test]
    fn an_exclude_that_empties_the_cohort_quotes_the_id_absent_from_the_dataset() {
        let dir = TempDir::new().unwrap();
        let exclude = dir.path().join("exclude.txt");
        std::fs::write(&exclude, "SAMPLE_A\nNOT_IN_DATASET\n").unwrap();
        let source = vec!["SAMPLE_A".to_owned()];
        let runner = VariantFilterRunner::new(VariantFilterConfig {
            exclude_samples_file: Some(exclude.to_string_lossy().into_owned()),
            ..VariantFilterConfig::default()
        });
        let err = runner
            .resolve_sample_filtering(&source)
            .expect_err("exclude emptied the cohort");
        let msg = err.to_string();
        assert!(msg.contains("--exclude-samples"), "{msg}");
        assert!(msg.contains("NOT_IN_DATASET"), "{msg}");
        assert!(
            !msg.contains("requested 'SAMPLE_A'"),
            "a present id is not the miss: {msg}"
        );
    }

    #[test]
    fn an_exclude_of_only_present_ids_names_the_other_file() {
        let dir = TempDir::new().unwrap();
        let include = dir.path().join("include.txt");
        let exclude = dir.path().join("exclude.txt");
        std::fs::write(&include, "SAMPLE_A\nNOT_IN_DATASET\n").unwrap();
        std::fs::write(&exclude, "SAMPLE_A\n").unwrap();
        let source = vec!["SAMPLE_A".to_owned(), "SAMPLE_B".to_owned()];
        let runner = VariantFilterRunner::new(VariantFilterConfig {
            include_samples_file: Some(include.to_string_lossy().into_owned()),
            exclude_samples_file: Some(exclude.to_string_lossy().into_owned()),
            ..VariantFilterConfig::default()
        });
        let err = runner
            .resolve_sample_filtering(&source)
            .expect_err("include miss is quoted before the exclude");
        let msg = err.to_string();
        assert!(msg.contains("--include-samples"), "{msg}");
        assert!(msg.contains("NOT_IN_DATASET"), "{msg}");

        let include_only = dir.path().join("keep.txt");
        std::fs::write(&include_only, "SAMPLE_A\n").unwrap();
        let runner = VariantFilterRunner::new(VariantFilterConfig {
            include_samples_file: Some(include_only.to_string_lossy().into_owned()),
            exclude_samples_file: Some(exclude.to_string_lossy().into_owned()),
            ..VariantFilterConfig::default()
        });
        let msg = runner
            .resolve_sample_filtering(&source)
            .expect_err("exclude removed the remaining cohort")
            .to_string();
        assert!(msg.contains("removed the remaining cohort"), "{msg}");
        assert!(msg.contains("--exclude-samples"), "{msg}");
        assert!(
            !msg.contains("requested 'SAMPLE_A'"),
            "every exclude id is present: {msg}"
        );
    }
}

/// Run variant-filter from a resolved config (CLI-free entry point).
pub fn run_variant_filter(config: VariantFilterConfig) -> Result<(), Box<dyn Error>> {
    crate::run::execute_variant_filter(config)
}
