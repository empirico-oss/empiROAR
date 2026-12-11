//! Compare-and-swap metadata commit and metadata.json read path.

use std::io;

use empiroar_runtime::run_metadata::ResourceProfileSummary;
use empiroar_storage::{ConditionalWriteError, LocalStorageBackend, ObjectVersion, StorageBackend};

use super::dataset_metadata::{
    ChromosomeFileMapping, DatasetCodingMetadata, FilteredMetadata, ParquetDatasetMetadata,
};
use super::metadata_io::{
    dedupe_and_sort_file_mappings, merge_hard_calls_on_append, partition_err_to_io,
    require_compatible_format_version_on_append, require_uniform_on_append, storage_to_io_error,
};

/// This process's own contribution to a metadata commit.
///
/// Bundles everything a single writer merges onto the dataset's current state so
/// the merge can be recomputed cheaply on each compare-and-swap attempt (see
/// [`commit_metadata_incremental_cas`]). Distinct from
/// [`DatasetCodingMetadata`], which carries only the uniform coding fields.
pub struct MetadataContribution {
    /// Ordered sample IDs produced by this writer. Must match the dataset's
    /// existing `sample_ids` exactly (order included) on append.
    pub sample_ids: Vec<String>,
    /// Dataset description; overwrites the stored value (last commit wins — the
    /// description is not a correctness invariant).
    pub description: String,
    /// New chromosome→file mappings this writer produced.
    pub new_file_mappings: Vec<ChromosomeFileMapping>,
    /// Total run duration, stamped verbatim.
    pub duration_seconds: Option<f64>,
    /// Optional resource profile summary, stamped verbatim.
    pub resource_profile: Option<ResourceProfileSummary>,
    /// Uniform coding fields, subject to the append-uniformity contract.
    pub coding: DatasetCodingMetadata,
}

/// Merge this writer's [`MetadataContribution`] onto the dataset's current
/// `existing` state, yielding the metadata to write back.
///
/// Pure and idempotent: it depends only on its inputs and dedups mappings by
/// `file_path`, so re-applying the same contribution onto the same base state
/// (a CAS retry, or a crashed-then-rerun process) produces identical bytes and
/// never double-counts. `total_entity_count` is **derived** as the sum of
/// `row_count` over the deduped mappings rather than accumulated separately,
/// which is what makes that idempotence hold.
///
/// Enforces the append-uniformity contract: the coding fields go through
/// [`require_uniform_on_append`], and `sample_ids` must match `existing`
/// element-for-element (genotype columns are order-sensitive, so a reorder is a
/// real mismatch and must fail loudly). `Overwrite` starts from an empty base
/// and skips every uniformity check.
///
/// Public so `variant_filter` can merge the flattened base of its
/// `FilteredDatasetMetadata` through the exact same policy convert uses, then
/// re-attach its per-writer provenance — sharing the uniformity + dedup +
/// derived-count contract instead of reimplementing it.
pub fn merge_metadata_state(
    existing: Option<&ParquetDatasetMetadata>,
    contribution: &MetadataContribution,
    write_mode: empiroar_storage::WriteMode,
) -> io::Result<ParquetDatasetMetadata> {
    let is_overwrite = write_mode == empiroar_storage::WriteMode::Overwrite;
    let existing = if is_overwrite { None } else { existing };

    // Fail loudly if a concurrent/append writer disagrees on the cohort. Order
    // matters: genotype columns are positional, so a reordered sample list is a
    // genuine inconsistency, not a benign permutation.
    //
    // This is the authoritative and only append sample-order guard: the convert
    // paths (`execute_plink_conversion`, `execute_roar_conversion`) rely on it
    // rather than an early check, so it must compare against the order actually
    // being written (the permuted `output_sample_ids` under `--optimize-layout`).
    // The `is_empty()` escape hatch skips the comparison when the base carries no
    // sample_ids — the sole legitimate producer of that state is a fresh dataset
    // whose first partition write has not yet populated a cohort, so there is no
    // established order to conflict with. A non-empty base always enforces exact
    // element-for-element (and order-for-order) equality.
    if let Some(existing) = existing {
        if !existing.sample_ids.is_empty() && existing.sample_ids != contribution.sample_ids {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Cannot append partitions with {} sample(s) onto a dataset with {} \
                     sample(s); sample_ids must be identical (and identically ordered) \
                     across the dataset. Use overwrite or re-convert the full dataset.",
                    contribution.sample_ids.len(),
                    existing.sample_ids.len()
                ),
            ));
        }
    }

    let mut file_mappings = existing
        .map(|m| m.file_mappings.clone())
        .unwrap_or_default();
    let stored = file_mappings.len();
    file_mappings.extend(contribution.new_file_mappings.iter().cloned());
    dedupe_and_sort_file_mappings(&mut file_mappings, stored)?;

    let total_entity_count = file_mappings.iter().map(|m| m.row_count).sum();

    let merged_reference_used = require_uniform_on_append(
        "reference_used",
        write_mode,
        existing.map(|m| m.reference_used),
        contribution.coding.reference_used,
    )?;

    let merged_minor_allele_encoded = require_uniform_on_append(
        "minor_allele_encoded",
        write_mode,
        existing.map(|m| m.minor_allele_encoded),
        contribution.coding.minor_allele_encoded,
    )?;

    let merged_roar_format_version = require_compatible_format_version_on_append(
        write_mode,
        existing.map(|m| m.roar_format_version),
    )?;

    let merged_genetic_entity_type = require_uniform_on_append(
        "genetic_entity_type",
        write_mode,
        existing.map(|m| m.genetic_entity_type),
        contribution.coding.genetic_entity_type,
    )?;

    let merged_hard_calls =
        merge_hard_calls_on_append(write_mode, existing, contribution.coding.hard_calls)?;

    let merged_reference_unaligned = if is_overwrite {
        contribution.coding.reference_unaligned_variants
    } else {
        contribution
            .coding
            .reference_unaligned_variants
            .or_else(|| {
                existing
                    .and_then(|m| m.reference_unaligned_variants.as_deref())
                    .and_then(|s| match s {
                        "keep" => Some(empiroar_core::ReferenceUnalignedVariants::Keep),
                        "drop" => Some(empiroar_core::ReferenceUnalignedVariants::Drop),
                        _ => None,
                    })
            })
    };

    Ok(ParquetDatasetMetadata {
        total_sample_count: contribution.sample_ids.len(),
        total_entity_count,
        sample_ids: contribution.sample_ids.clone(),
        description: contribution.description.clone(),
        file_mappings,
        roar_format_version: merged_roar_format_version,
        package_version: empiroar_runtime::package_version().to_string(),
        last_updated_utc: chrono::Utc::now().to_rfc3339(),
        duration_seconds: contribution.duration_seconds,
        resource_profile: contribution.resource_profile.clone(),
        reference_used: merged_reference_used,
        minor_allele_encoded: merged_minor_allele_encoded,
        reference_unaligned_variants: merged_reference_unaligned
            .map(|p| p.as_metadata_str().to_string()),
        genetic_entity_type: merged_genetic_entity_type,
        hard_calls: merged_hard_calls,
    })
}

/// Maximum compare-and-swap attempts before [`commit_metadata_incremental_cas`]
/// gives up. Generous: contention is bounded by the number of concurrent
/// writers (one per chromosome subset), and each retry re-reads fresh state.
pub(super) const CAS_COMMIT_MAX_ATTEMPTS: usize = 32;

/// Base backoff between CAS attempts, in milliseconds. Grows exponentially and
/// is fully jittered per attempt to de-synchronize colliding writers.
pub(super) const CAS_COMMIT_BASE_BACKOFF_MS: u64 = 20;

/// Ceiling on the per-attempt backoff window.
///
/// Without this the exponential term is unbounded across
/// [`CAS_COMMIT_MAX_ATTEMPTS`] attempts: `20ms * 2^31` is roughly 497 days, so a
/// writer that reached the tail of the retry schedule would appear to hang
/// forever rather than fail.
///
/// Two seconds is far longer than a `metadata.json` compare-and-swap round trip
/// even against object storage, and bounds the whole schedule: 32 attempts
/// against a fully-jittered `[0, ceiling]` draw is a 64s worst case and roughly
/// 32s expected, which an operator will wait out and which
/// [`tests::cas_backoff_total_schedule_stays_operator_scale`] pins.
pub(super) const CAS_COMMIT_MAX_BACKOFF_MS: u64 = 2_000;

/// Serialize `metadata` to the pretty JSON bytes stored at `metadata.json`.
fn serialize_metadata(metadata: &ParquetDatasetMetadata) -> io::Result<Vec<u8>> {
    serde_json::to_vec_pretty(metadata)
        .map_err(|e| io::Error::other(format!("Failed to serialize metadata: {}", e)))
}

/// Fully-jittered exponential backoff for CAS retry `attempt` (0-based).
///
/// Returns a duration uniformly in `[0, min(base * 2^attempt, cap)]`, which
/// avoids the thundering-herd resync a deterministic schedule would cause when
/// N writers collide on the same revision.
///
/// The cap is not cosmetic. The exponential term reaches `20ms * 2^31` — about
/// 497 days — by the tail of [`CAS_COMMIT_MAX_ATTEMPTS`], so an uncapped
/// schedule turns a contended commit into an apparent hang instead of a clear
/// failure. See [`CAS_COMMIT_MAX_BACKOFF_MS`].
pub(super) fn cas_backoff(attempt: usize) -> std::time::Duration {
    let exp = u32::try_from(attempt).unwrap_or(u32::MAX);
    let ceiling_ms = CAS_COMMIT_BASE_BACKOFF_MS
        .saturating_mul(1u64.checked_shl(exp).unwrap_or(u64::MAX))
        .min(CAS_COMMIT_MAX_BACKOFF_MS);
    std::time::Duration::from_millis(fastrand::u64(0..=ceiling_ms))
}

/// Commit this writer's metadata contribution race-free via compare-and-swap.
///
/// The concurrency-safe replacement for
/// [`write_metadata_file_incremental_with_storage`] for concurrent converts: N
/// independent processes writing disjoint chromosomes to the **same** output
/// prefix each call this, and `metadata.json` converges to the union of their
/// contributions with no lock service and no finalize step.
///
/// - **First writer** creates `metadata.json` with `expected == None`.
/// - **Subsequent writers** read the current object + its [`ObjectVersion`],
///   [`merge_metadata_state`] their own contribution onto the freshly-read
///   state, and write back with `expected == Some(version)`. A losing writer
///   ([`ConditionalWriteError::PreconditionFailed`], or an `AlreadyExists` race
///   on the very first create) re-reads and retries with jittered backoff.
///
/// `Overwrite` has single-writer semantics (see the mode table in the umbrella
/// plan) and takes an unconditional write, matching
/// [`write_metadata_file_incremental_with_storage`].
///
/// Errors after [`CAS_COMMIT_MAX_ATTEMPTS`] exhausted contention (clearly, and
/// re-runnably — no partial state is committed), or on any fatal storage error.
///
/// Requires a backend implementing the CAS primitives
/// ([`StorageBackend::read_file_with_version`] /
/// [`StorageBackend::write_file_conditional`]); the default "unsupported" impls
/// surface as [`io::ErrorKind::Unsupported`].
pub fn commit_metadata_incremental_cas(
    base_path: &str,
    contribution: MetadataContribution,
    write_mode: empiroar_storage::WriteMode,
    storage: &dyn StorageBackend,
) -> io::Result<()> {
    let metadata_path = storage.join_path(base_path, "metadata.json");

    // The merge policy for the canonical `ParquetDatasetMetadata` object: parse
    // the freshly-read state (with reader-compat + reference-used inference),
    // merge this writer's contribution onto it, and serialize. The generic CAS
    // loop owns retry/backoff and calls this once per attempt.
    commit_metadata_cas(&metadata_path, write_mode, storage, |existing_bytes| {
        let existing = match existing_bytes {
            Some(bytes) => Some(parse_parquet_dataset_metadata(bytes, base_path, storage)?),
            None => None,
        };
        let metadata = merge_metadata_state(existing.as_ref(), &contribution, write_mode)?;
        serialize_metadata(&metadata)
    })
}

/// Generic compare-and-swap commit for any single-object metadata file.
///
/// Extracted from [`commit_metadata_incremental_cas`] so both
/// `convert` and `variant_filter` share one implementation of the CAS
/// transaction — read current object + [`ObjectVersion`], render the new bytes
/// from the freshly-read state, conditional-write, retry losers with jittered
/// backoff — while each caller supplies its own metadata *shape* and merge
/// policy via `render`. The loop is byte-level and knows nothing about the
/// metadata type: `render` receives the current raw bytes (`None` on first
/// write) and returns the bytes to commit, owning parse + merge + serialize.
///
/// - **First writer** commits with `expected == None` (create).
/// - **Subsequent writers** commit with `expected == Some(version)`; a loser
///   ([`ConditionalWriteError::PreconditionFailed`], or an `AlreadyExists` race
///   on the first create) re-reads and retries.
/// - **`Overwrite`** has single-writer semantics: one unconditional write with
///   no read, no CAS, no retry (matching the non-concurrent fast-path).
///
/// `render` is called once per attempt so the merge always sees the latest
/// committed state; it must be idempotent w.r.t. its own contribution (the
/// `ParquetDatasetMetadata` merge is, via dedup-by-path + derived count).
///
/// Errors after [`CAS_COMMIT_MAX_ATTEMPTS`] exhausted contention (clearly, and
/// re-runnably — no partial state is committed), or on any fatal storage error.
/// Requires the CAS primitives; unsupported backends surface as
/// [`io::ErrorKind::Unsupported`].
///
/// Public so `variant_filter` commits its
/// `FilteredDatasetMetadata` through this same transaction, supplying a `render`
/// closure that owns (de)serialization of its own wrapper type — the loop stays
/// byte-level and shape-agnostic.
pub fn commit_metadata_cas<F>(
    metadata_path: &str,
    write_mode: empiroar_storage::WriteMode,
    storage: &dyn StorageBackend,
    mut render: F,
) -> io::Result<()>
where
    F: FnMut(Option<Vec<u8>>) -> io::Result<Vec<u8>>,
{
    // Overwrite is not a concurrent mode: single writer, unconditional replace.
    if write_mode == empiroar_storage::WriteMode::Overwrite {
        let bytes = render(None)?;
        return storage
            .write_file(metadata_path, bytes)
            .map_err(storage_to_io_error);
    }

    for attempt in 0..CAS_COMMIT_MAX_ATTEMPTS {
        let versioned = storage
            .read_file_with_version(metadata_path)
            .map_err(storage_to_io_error)?;

        let (existing_bytes, expected): (Option<Vec<u8>>, Option<ObjectVersion>) = match versioned {
            Some((bytes, version)) => (Some(bytes), Some(version)),
            None => (None, None),
        };

        let bytes = render(existing_bytes)?;

        match storage.write_file_conditional(metadata_path, bytes, expected.as_ref()) {
            Ok(_) => return Ok(()),
            // Lost the create race (someone created it first) or the CAS race
            // (object advanced since we read it): re-read fresh state and retry.
            Err(ConditionalWriteError::AlreadyExists)
            | Err(ConditionalWriteError::PreconditionFailed) => {
                std::thread::sleep(cas_backoff(attempt));
                continue;
            }
            Err(ConditionalWriteError::Storage(err)) => return Err(storage_to_io_error(err)),
        }
    }

    Err(io::Error::new(
        io::ErrorKind::TimedOut,
        format!(
            "Failed to commit {metadata_path} after {CAS_COMMIT_MAX_ATTEMPTS} compare-and-swap \
             attempts under concurrent contention; no changes were committed. Re-run the command."
        ),
    ))
}

/// Update run metrics fields in an existing metadata.json.
pub fn write_metadata_run_metrics_with_storage(
    base_path: &str,
    duration_seconds: f64,
    resource_profile: Option<ResourceProfileSummary>,
    storage: &dyn StorageBackend,
) -> io::Result<()> {
    let mut metadata =
        read_existing_metadata_with_storage(base_path, storage)?.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("metadata.json not found under '{}'", base_path),
            )
        })?;
    metadata.duration_seconds = Some(duration_seconds);
    metadata.resource_profile = resource_profile;
    let metadata_path = storage.join_path(base_path, "metadata.json");
    let metadata_bytes = serde_json::to_vec_pretty(&metadata)
        .map_err(|e| io::Error::other(format!("Failed to serialize metadata: {}", e)))?;
    storage
        .write_file(&metadata_path, metadata_bytes)
        .map_err(storage_to_io_error)?;
    Ok(())
}

/// Scan existing chromosome directory to find the next file index
pub fn get_next_file_index(base_path: &str, chrom: &str) -> io::Result<usize> {
    get_next_file_index_with_storage(base_path, chrom, &LocalStorageBackend::new())
}

pub fn get_next_file_index_with_storage(
    base_path: &str,
    chrom: &str,
    storage: &dyn StorageBackend,
) -> io::Result<usize> {
    let chrom_segment =
        empiroar_storage::partition_encoding::build_partition_segment("chrom", chrom)
            .map_err(partition_err_to_io)?;
    let chrom_dir = storage.join_path(base_path, &chrom_segment);
    empiroar_storage::part_files::next_part_index(storage, &chrom_dir).map_err(storage_to_io_error)
}

/// Read existing metadata file if it exists
pub fn read_existing_metadata(base_path: &str) -> io::Result<Option<ParquetDatasetMetadata>> {
    read_existing_metadata_with_storage(base_path, &LocalStorageBackend::new())
}

/// True when `metadata.json` explicitly contains a `reference_used` field.
pub fn metadata_json_has_reference_used_field(bytes: &[u8]) -> io::Result<bool> {
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|e| io::Error::other(format!("Failed to parse metadata JSON: {}", e)))?;
    Ok(value.get("reference_used").is_some())
}

/// When pre-branch metadata omits `reference_used`, infer from `conversion_report.json`.
///
/// `storage` is the backend the *caller* already holds for the dataset's
/// root — the repository's remote branch passes the backend it built
/// through the checked owner, the CAS commit and `read_existing_metadata`
/// callers pass the backend they were given — so the inference's existence
/// check rides the same budget the caller's read already installed instead
/// of constructing a second store with a count of its own choosing. A
/// bare-count factory with a literal `1` here would make a legacy remote
/// dataset the process's one-worker first-remote caller.
pub fn apply_reference_used_inference(
    metadata: &mut ParquetDatasetMetadata,
    field_present: bool,
    dataset_path: &str,
    storage: &dyn StorageBackend,
) -> io::Result<()> {
    if field_present {
        return Ok(());
    }
    let report_path = storage.join_path(dataset_path, "conversion_report.json");
    metadata.reference_used = storage
        .file_exists(&report_path)
        .map_err(storage_to_io_error)?;
    Ok(())
}

/// Parse `metadata.json` bytes and resolve `reference_used` when the field was omitted.
///
/// `storage` is the backend used for the `reference_used` inference when the
/// field is missing from a pre-branch metadata document — see
/// [`apply_reference_used_inference`] for why it is the caller's backend
/// rather than one this function builds.
pub fn parse_parquet_dataset_metadata(
    mut bytes: Vec<u8>,
    dataset_path: &str,
    storage: &dyn StorageBackend,
) -> io::Result<ParquetDatasetMetadata> {
    let field_present = metadata_json_has_reference_used_field(&bytes)?;
    let mut metadata: ParquetDatasetMetadata = simd_json::serde::from_slice(&mut bytes)
        .map_err(|e| io::Error::other(format!("Failed to parse metadata JSON: {}", e)))?;
    // Surface a distinct, actionable error kind so callers can branch on
    // "reader upgrade needed" vs generic parse/IO failures. The typed
    // `IncompatibleRoarFormatVersion` is preserved as the error source for
    // callers that want to downcast rather than match on the message.
    empiroar_core::check_reader_compatibility(metadata.roar_format_version)
        .map_err(|e| io::Error::new(io::ErrorKind::Unsupported, e))?;
    apply_reference_used_inference(&mut metadata, field_present, dataset_path, storage)?;
    Ok(metadata)
}

pub fn read_existing_metadata_with_storage(
    base_path: &str,
    storage: &dyn StorageBackend,
) -> io::Result<Option<ParquetDatasetMetadata>> {
    let metadata_path = storage.join_path(base_path, "metadata.json");
    let exists = storage
        .file_exists(&metadata_path)
        .map_err(storage_to_io_error)?;
    if !exists {
        return Ok(None);
    }
    let bytes = storage
        .read_file(&metadata_path)
        .map_err(storage_to_io_error)?;
    Ok(Some(parse_parquet_dataset_metadata(
        bytes, base_path, storage,
    )?))
}

/// Backup existing metadata file with timestamp
pub fn backup_metadata(base_path: &str) -> io::Result<()> {
    backup_metadata_with_storage(base_path, &LocalStorageBackend::new())
}

pub fn backup_metadata_with_storage(
    base_path: &str,
    storage: &dyn StorageBackend,
) -> io::Result<()> {
    let metadata_path = storage.join_path(base_path, "metadata.json");
    let exists = storage
        .file_exists(&metadata_path)
        .map_err(storage_to_io_error)?;
    if !exists {
        return Ok(());
    }
    let timestamp = chrono::Utc::now().format("%Y%m%dT%H%M%SZ");
    let backup_path = storage.join_path(base_path, &format!("metadata-{}.json", timestamp));
    let bytes = storage
        .read_file(&metadata_path)
        .map_err(storage_to_io_error)?;
    storage
        .write_file(&backup_path, bytes)
        .map_err(storage_to_io_error)?;
    Ok(())
}

/// Write filtered metadata file
pub fn write_filtered_metadata(
    base_path: &str,
    filter_stats: &crate::variant_row_filter::VariantFilterStats,
    filter_criteria: crate::variant_row_filter::VariantFilterCriteria,
    filter_sample_set: Option<String>,
) -> io::Result<()> {
    write_filtered_metadata_with_storage(
        base_path,
        filter_stats,
        filter_criteria,
        filter_sample_set,
        &LocalStorageBackend::new(),
    )
}

pub fn write_filtered_metadata_with_storage(
    base_path: &str,
    filter_stats: &crate::variant_row_filter::VariantFilterStats,
    filter_criteria: crate::variant_row_filter::VariantFilterCriteria,
    filter_sample_set: Option<String>,
    storage: &dyn StorageBackend,
) -> io::Result<()> {
    log::debug!("Writing filtered metadata...");

    let package_version = empiroar_runtime::package_version().to_string();
    let filtered_at_utc = chrono::Utc::now().to_rfc3339();

    let metadata = FilteredMetadata {
        filter_applied: true,
        filters: filter_criteria,
        filter_sample_set,
        total_variants_input: filter_stats.total_input,
        variants_passed: filter_stats.passed,
        variants_filtered: filter_stats.total_filtered(),
        filter_breakdown: filter_stats.get_breakdown(),
        package_version,
        filtered_at_utc,
    };

    let metadata_path = storage.join_path(base_path, "filtered_metadata.json");
    let metadata_bytes = serde_json::to_vec_pretty(&metadata)
        .map_err(|e| io::Error::other(format!("Failed to serialize filtered metadata: {}", e)))?;
    storage
        .write_file(&metadata_path, metadata_bytes)
        .map_err(storage_to_io_error)?;

    log::debug!("Filtered metadata file created successfully");
    Ok(())
}

/// Check for position range overlaps and warn
pub fn check_position_overlaps(
    existing_metadata: &ParquetDatasetMetadata,
    chrom: &str,
    min_pos: u32,
    max_pos: u32,
) -> bool {
    let mut has_overlap = false;

    for mapping in &existing_metadata.file_mappings {
        if mapping.chrom == chrom {
            // Check if ranges overlap
            if !(max_pos < mapping.min_pos || min_pos > mapping.max_pos) {
                println!("WARNING: Position overlap detected on {}:", chrom);
                println!("   New range: {}-{}", min_pos, max_pos);
                println!(
                    "   Existing range: {}-{} (file: {})",
                    mapping.min_pos, mapping.max_pos, mapping.file_path
                );
                has_overlap = true;
            }
        }
    }

    has_overlap
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CAS retry schedule must stay bounded at every attempt, including the
    /// tail. `20ms * 2^31` is roughly 497 days: an uncapped schedule turns a
    /// contended commit into an apparent hang instead of the clear
    /// retries-exhausted error the caller is supposed to see. This asserts the
    /// bound over the whole schedule, not just the attempts a happy path reaches.
    #[test]
    fn cas_backoff_is_bounded_at_every_attempt() {
        let cap = std::time::Duration::from_millis(CAS_COMMIT_MAX_BACKOFF_MS);
        // The window is fully jittered, so sample each attempt repeatedly rather
        // than trusting one draw to expose an unbounded ceiling.
        for attempt in 0..=CAS_COMMIT_MAX_ATTEMPTS {
            for _ in 0..64 {
                let delay = cas_backoff(attempt);
                assert!(
                    delay <= cap,
                    "attempt {attempt} slept {delay:?}, above the {cap:?} cap"
                );
            }
        }
        // And one attempt past the u32 range the exponent is clamped to, since
        // `attempt` is a `usize` and the clamp is the only thing standing
        // between a large value and a shift overflow.
        assert!(cas_backoff(usize::MAX) <= cap);
    }

    /// Whole-schedule bound: every attempt capped is only useful if the sum is
    /// also something an operator would wait out. This pins it to under two
    /// minutes so a future change to the cap or the attempt count cannot quietly
    /// turn the schedule into an hours-long stall.
    #[test]
    fn cas_backoff_total_schedule_stays_operator_scale() {
        let worst_case_ms = CAS_COMMIT_MAX_ATTEMPTS as u64 * CAS_COMMIT_MAX_BACKOFF_MS;
        assert!(
            worst_case_ms < 120_000,
            "worst-case CAS schedule is {worst_case_ms}ms; keep it under two minutes"
        );
    }

    /// Early attempts must still back off *briefly* — capping is not the same as
    /// flattening the curve, and a schedule pinned at the cap from attempt 0
    /// would serialise contending writers behind multi-second sleeps.
    #[test]
    fn cas_backoff_still_grows_before_it_saturates() {
        let early_ceiling = CAS_COMMIT_BASE_BACKOFF_MS * 2;
        for _ in 0..64 {
            assert!(
                cas_backoff(1) <= std::time::Duration::from_millis(early_ceiling),
                "attempt 1 must draw from a small window, not the cap"
            );
        }
    }
}
