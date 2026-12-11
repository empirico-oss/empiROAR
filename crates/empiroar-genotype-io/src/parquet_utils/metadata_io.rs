//! metadata.json directory scan, incremental write, and filtered-metadata write.

use std::fs::{self, File};
use std::io;
use std::path::PathBuf;

use empiroar_core::hard_call_rule::HardCallRule;
use empiroar_runtime::run_metadata::ResourceProfileSummary;
use empiroar_storage::{LocalStorageBackend, StorageBackend};

use super::dataset_metadata::{
    ChromosomeFileMapping, DatasetCodingMetadata, ParquetDatasetMetadata,
};
use super::scan;
use super::VariantSource;

/// Writes metadata file after all parquet files have been written.
///
/// Used by the legacy [`super::partition_write::write_all_partitions`] test/fixture path only; production
/// convert uses `write_metadata_file_incremental*` with explicit `reference_used`.
#[cfg_attr(
    feature = "otel",
    tracing::instrument(skip_all, name = "convert.write_metadata_file")
)]
pub fn write_metadata_file(
    base_path: &str,
    source: &dyn VariantSource,
    total_entity_count: usize,
    description: &str,
    coding: DatasetCodingMetadata,
) -> io::Result<()> {
    println!("Generating metadata file...");

    // Get sample IDs if available (for PLINK source)
    let sample_ids = source.get_sample_ids();

    let total_sample_count = sample_ids.len();

    // Collect file mappings by scanning the directory structure
    let mut file_mappings = Vec::new();

    // Discover all chromosome directories by scanning the base path
    // This ensures we find ALL chromosomes, not just those in the source
    let base_dir = PathBuf::from(base_path);
    let mut discovered_chroms = Vec::new();

    for entry in fs::read_dir(&base_dir)? {
        let entry = entry?;
        let path = entry.path();

        if path.is_dir() {
            if let Some(dir_name) = path.file_name().and_then(|n| n.to_str()) {
                if dir_name.starts_with("chrom=") {
                    let chrom = dir_name.strip_prefix("chrom=").unwrap().to_string();
                    discovered_chroms.push(chrom);
                }
            }
        }
    }

    // Sort chromosomes numerically instead of lexicographically
    discovered_chroms.sort_by(|a, b| {
        let num_a = a.strip_prefix("chr").and_then(|s| s.parse::<u32>().ok());
        let num_b = b.strip_prefix("chr").and_then(|s| s.parse::<u32>().ok());

        match (num_a, num_b) {
            (Some(na), Some(nb)) => na.cmp(&nb),
            _ => a.cmp(b), // Fallback to string comparison for non-numeric chromosomes
        }
    });

    println!("Discovered chromosomes: {:?}", discovered_chroms);

    // For each discovered chromosome directory
    for chrom in discovered_chroms {
        let chrom_segment =
            empiroar_storage::partition_encoding::build_partition_segment("chrom", &chrom)
                .map_err(partition_err_to_io)?;
        let chrom_dir = base_dir.join(&chrom_segment);

        // Scan for parquet files
        for entry in fs::read_dir(chrom_dir)? {
            let entry = entry?;
            let path = entry.path();

            if path.is_file() && path.extension().is_some_and(|ext| ext == "parquet") {
                // Extract min/max positions and row count from the file
                let (min_pos, max_pos, row_count) = scan::extract_position_range(&path)?;

                // Create relative path from base
                let rel_path = path
                    .strip_prefix(base_path)
                    .map_err(io::Error::other)?
                    .to_string_lossy()
                    .to_string();

                file_mappings.push(ChromosomeFileMapping {
                    chrom: chrom.clone(),
                    min_pos,
                    max_pos,
                    file_path: rel_path,
                    row_count,
                });
            }
        }
    }

    // Sort file mappings by chromosome and min position
    file_mappings.sort_by(|a, b| a.chrom.cmp(&b.chrom).then(a.min_pos.cmp(&b.min_pos)));

    // Get package version and timestamp
    let package_version = empiroar_runtime::package_version().to_string();
    let last_updated_utc = chrono::Utc::now().to_rfc3339();

    // Create metadata structure
    let metadata = ParquetDatasetMetadata {
        total_sample_count,
        total_entity_count,
        sample_ids,
        description: description.to_string(),
        file_mappings,
        roar_format_version: empiroar_core::CURRENT_ROAR_FORMAT_VERSION,
        package_version,
        last_updated_utc,
        duration_seconds: None,
        resource_profile: None,
        reference_used: coding.reference_used,
        minor_allele_encoded: coding.minor_allele_encoded,
        reference_unaligned_variants: coding
            .reference_unaligned_variants
            .map(|p| p.as_metadata_str().to_string()),
        genetic_entity_type: coding.genetic_entity_type,
        hard_calls: coding.hard_calls,
    };

    // Write metadata to file
    let metadata_path = PathBuf::from(base_path).join("metadata.json");
    let metadata_file = File::create(metadata_path)?;
    serde_json::to_writer_pretty(metadata_file, &metadata)
        .map_err(|e| io::Error::other(format!("Failed to write metadata: {}", e)))?;

    println!("Metadata file created successfully");
    Ok(())
}

pub fn sort_file_mappings(file_mappings: &mut [ChromosomeFileMapping]) {
    file_mappings.sort_by(|a, b| {
        empiroar_core::chromosome::compare(&a.chrom, &b.chrom)
            .then(a.min_pos.cmp(&b.min_pos))
            .then(a.file_path.cmp(&b.file_path))
    });
}

/// One mapping per `file_path`, then the canonical order, over a file map
/// whose first `stored` mappings are the dataset's and the rest this write's.
///
/// This is the single dedup+sort policy every metadata merge path shares
/// (`convert`'s `merge_metadata_state` and `write_metadata_file_incremental`),
/// and it dedups as opening a dataset does
/// ([`super::dataset_metadata::drop_repeated_paths`]): an identical repeat is
/// dropped, keeping the first entry, so re-committing an already-recorded
/// part path keeps it; a repeat with a different chromosome or range refuses
/// the write, naming which entry is stored and which is new. Because paths
/// are unique afterward, a `total_entity_count` derived as the sum of
/// `row_count` is idempotent under re-run.
pub fn dedupe_and_sort_file_mappings(
    file_mappings: &mut Vec<ChromosomeFileMapping>,
    stored: usize,
) -> io::Result<()> {
    super::dataset_metadata::drop_repeated_paths(file_mappings).map_err(|conflict| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            conflict.refusing_a_write(stored),
        )
    })?;
    sort_file_mappings(file_mappings);
    Ok(())
}

pub(super) fn storage_to_io_error(err: Box<dyn std::error::Error + Send + Sync>) -> io::Error {
    io::Error::other(err.to_string())
}

/// Convert a partition-encoding validation error into an `io::Error`.
///
/// `chrom` is data-derived (not boundary-validated), so a rejected value is a
/// genuine data error surfaced through the fallible write path.
pub(super) fn partition_err_to_io(
    err: empiroar_storage::partition_encoding::PartitionValueError,
) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, err.to_string())
}

/// Enforce that a dataset-wide field stays uniform across partitions on append.
///
/// Overwrite (and the first write, when no metadata exists yet) accept the
/// candidate value as-is. Append modes require the candidate to equal the
/// existing dataset value, otherwise partitions would carry mixed semantics
/// (e.g. Tier-A/Tier-C encoding, reference-aligned vs raw labels, or divergent
/// on-disk format versions). Routing every uniform coding field through this
/// single guard keeps the append-uniformity contract from drifting field by
/// field.
pub(super) fn require_uniform_on_append<T>(
    field: &str,
    write_mode: empiroar_storage::WriteMode,
    existing: Option<T>,
    candidate: T,
) -> io::Result<T>
where
    T: PartialEq + std::fmt::Display,
{
    if write_mode == empiroar_storage::WriteMode::Overwrite {
        return Ok(candidate);
    }
    match existing {
        Some(existing) if existing != candidate => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Cannot append partitions with {field}={candidate} onto a dataset with \
                 {field}={existing}; {field} must be uniform across the dataset. \
                 Use overwrite or re-convert the full dataset."
            ),
        )),
        _ => Ok(candidate),
    }
}

/// Append-time guard for the on-disk format version specifically.
///
/// The reader is backward-compatible (Hail-style): a current binary opens any
/// dataset at or below [`empiroar_core::READER_MAX_ROAR_FORMAT_VERSION`], with
/// per-version read shims (e.g. the v2 `id` -> v3 `genetic_entity_id` column
/// fallback). Writes are *not* mixed-version: the writer always emits partitions
/// at [`empiroar_core::CURRENT_ROAR_FORMAT_VERSION`], so appending onto a dataset
/// stamped at a different version would interleave partitions with incompatible
/// physical layouts (e.g. a v3 writer emitting a `genetic_entity_id` column into
/// a v2 dataset whose existing files carry `id`). That silent schema drift is
/// exactly what the read-compat shim cannot repair after the fact, so it is
/// refused here with actionable guidance instead of the generic uniformity text.
///
/// Overwrite re-stamps the whole dataset at the current version and is allowed.
pub(super) fn require_compatible_format_version_on_append(
    write_mode: empiroar_storage::WriteMode,
    existing: Option<u32>,
) -> io::Result<u32> {
    let candidate = empiroar_core::CURRENT_ROAR_FORMAT_VERSION;
    if write_mode == empiroar_storage::WriteMode::Overwrite {
        return Ok(candidate);
    }
    match existing {
        Some(existing) if existing != candidate => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Cannot append to a .roar dataset written in format version {existing} \
                 with this binary, which writes format version {candidate}. Appending \
                 would mix partitions with incompatible on-disk layouts in one dataset. \
                 Reading the v{existing} dataset is still supported; to add partitions, \
                 re-convert the full dataset (or use overwrite) so every partition shares \
                 format version {candidate}."
            ),
        )),
        _ => Ok(candidate),
    }
}

/// Merge `hard_calls` onto the dataset a write lands in.
///
/// Unlike the fields [`require_uniform_on_append`] guards, absence is a value
/// here: it means the provenance of some partitions is unknown. So `existing`
/// being `None` (no dataset yet) takes the candidate, while a dataset whose
/// `metadata.json` lacks the key keeps it absent; stamping this run's rule onto
/// it would claim partitions that were never called under that rule. For the
/// same reason an append that states no rule clears a recorded one. Two stated
/// rules merge through [`HardCallRule::merged_with`], so the result does not
/// depend on the order partitions were appended in: the rule and threshold must
/// match, and a field-only difference records the field as `mixed`.
pub(super) fn merge_hard_calls_on_append(
    write_mode: empiroar_storage::WriteMode,
    existing: Option<&ParquetDatasetMetadata>,
    candidate: Option<HardCallRule>,
) -> io::Result<Option<HardCallRule>> {
    let existing = match existing {
        Some(existing) if write_mode != empiroar_storage::WriteMode::Overwrite => existing,
        _ => return Ok(candidate),
    };
    match (existing.hard_calls, candidate) {
        (Some(recorded), Some(candidate)) => {
            recorded.merged_with(candidate).map(Some).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "Cannot append partitions whose hard calls were made by {candidate} \
                         onto a dataset whose hard calls were made by {recorded}; the rule and \
                         its threshold must match. Use overwrite or re-convert the full dataset."
                    ),
                )
            })
        }
        (None, Some(candidate)) => {
            log::warn!(
                "the existing dataset records no hard_calls, so its earlier partitions have \
                 unknown provenance; hard_calls stays absent rather than recording {candidate}"
            );
            Ok(None)
        }
        (Some(recorded), None) => {
            log::warn!(
                "the appended partitions state no hard_calls; the dataset's hard_calls \
                 ({recorded}) is removed because it no longer describes every partition"
            );
            Ok(None)
        }
        (None, None) => Ok(None),
    }
}

/// Merge existing and new file mappings and write metadata without rescanning parquet files.
///
/// This function is optimized for append and incremental workflows where min/max ranges
/// are already known at write time.
pub fn write_metadata_file_incremental(
    base_path: &str,
    sample_ids: Vec<String>,
    new_entity_count: usize,
    description: &str,
    new_file_mappings: Vec<ChromosomeFileMapping>,
    write_mode: empiroar_storage::WriteMode,
    duration_seconds: Option<f64>,
    resource_profile: Option<ResourceProfileSummary>,
    coding: DatasetCodingMetadata,
) -> io::Result<()> {
    write_metadata_file_incremental_with_storage(
        base_path,
        sample_ids,
        new_entity_count,
        description,
        new_file_mappings,
        write_mode,
        duration_seconds,
        resource_profile,
        coding,
        &LocalStorageBackend::new(),
    )
}

pub fn write_metadata_file_incremental_with_storage(
    base_path: &str,
    sample_ids: Vec<String>,
    new_entity_count: usize,
    description: &str,
    new_file_mappings: Vec<ChromosomeFileMapping>,
    write_mode: empiroar_storage::WriteMode,
    duration_seconds: Option<f64>,
    resource_profile: Option<ResourceProfileSummary>,
    coding: DatasetCodingMetadata,
    storage: &dyn StorageBackend,
) -> io::Result<()> {
    let existing_metadata =
        super::metadata_commit::read_existing_metadata_with_storage(base_path, storage)?;

    let mut file_mappings = if write_mode == empiroar_storage::WriteMode::Overwrite {
        Vec::new()
    } else {
        existing_metadata
            .as_ref()
            .map(|m| m.file_mappings.clone())
            .unwrap_or_default()
    };
    let stored = file_mappings.len();
    file_mappings.extend(new_file_mappings);
    dedupe_and_sort_file_mappings(&mut file_mappings, stored)?;

    let existing_count = if write_mode == empiroar_storage::WriteMode::Overwrite {
        0
    } else {
        existing_metadata
            .as_ref()
            .map_or(0, |metadata| metadata.total_entity_count)
    };

    let merged_reference_used = require_uniform_on_append(
        "reference_used",
        write_mode,
        existing_metadata.as_ref().map(|m| m.reference_used),
        coding.reference_used,
    )?;

    let merged_minor_allele_encoded = require_uniform_on_append(
        "minor_allele_encoded",
        write_mode,
        existing_metadata.as_ref().map(|m| m.minor_allele_encoded),
        coding.minor_allele_encoded,
    )?;

    let merged_roar_format_version = require_compatible_format_version_on_append(
        write_mode,
        existing_metadata.as_ref().map(|m| m.roar_format_version),
    )?;

    let merged_genetic_entity_type = require_uniform_on_append(
        "genetic_entity_type",
        write_mode,
        existing_metadata.as_ref().map(|m| m.genetic_entity_type),
        coding.genetic_entity_type,
    )?;

    let merged_hard_calls =
        merge_hard_calls_on_append(write_mode, existing_metadata.as_ref(), coding.hard_calls)?;

    let merged_reference_unaligned = if write_mode == empiroar_storage::WriteMode::Overwrite {
        coding.reference_unaligned_variants
    } else {
        coding.reference_unaligned_variants.or_else(|| {
            existing_metadata
                .as_ref()
                .and_then(|m| m.reference_unaligned_variants.as_deref())
                .and_then(|s| match s {
                    "keep" => Some(empiroar_core::ReferenceUnalignedVariants::Keep),
                    "drop" => Some(empiroar_core::ReferenceUnalignedVariants::Drop),
                    _ => None,
                })
        })
    };

    let metadata = ParquetDatasetMetadata {
        total_sample_count: sample_ids.len(),
        total_entity_count: existing_count + new_entity_count,
        sample_ids,
        description: description.to_string(),
        file_mappings,
        roar_format_version: merged_roar_format_version,
        package_version: empiroar_runtime::package_version().to_string(),
        last_updated_utc: chrono::Utc::now().to_rfc3339(),
        duration_seconds,
        resource_profile,
        reference_used: merged_reference_used,
        minor_allele_encoded: merged_minor_allele_encoded,
        reference_unaligned_variants: merged_reference_unaligned
            .map(|p| p.as_metadata_str().to_string()),
        genetic_entity_type: merged_genetic_entity_type,
        hard_calls: merged_hard_calls,
    };

    let metadata_path = storage.join_path(base_path, "metadata.json");
    let metadata_bytes = serde_json::to_vec_pretty(&metadata)
        .map_err(|e| io::Error::other(format!("Failed to serialize metadata: {}", e)))?;
    storage
        .write_file(&metadata_path, metadata_bytes)
        .map_err(storage_to_io_error)?;

    Ok(())
}
