//! Filtered-dataset metadata commit and run-metric writeback.
//!
//! The CAS loop merges this run's chromosome mappings onto fresh state and
//! re-attaches this writer's filter provenance. Overwrite uses the loop's
//! single-write path.

use std::error::Error;
use std::io;

use log::info;

use super::{FilterProvenance, FilteredDatasetMetadata, SampleProvenance};
use empiroar_genotype_io::parquet_utils::{
    commit_metadata_cas, merge_metadata_state, ChromosomeFileMapping, DatasetCodingMetadata,
    MetadataContribution,
};
use empiroar_runtime::run_metadata::ResourceProfileSummary;
use empiroar_storage::{create_storage_backend, StorageBackend, WriteMode};

pub(super) fn write_filtered_metadata_with_provenance(
    storage: &dyn StorageBackend,
    output_path: &str,
    sample_ids: &[String],
    description: &str,
    provenance: FilterProvenance,
    sample_provenance: Option<SampleProvenance>,
    new_file_mappings: Vec<ChromosomeFileMapping>,
    coding: DatasetCodingMetadata,
    write_mode: WriteMode,
) -> Result<usize, Box<dyn Error>> {
    let metadata_path = storage.join_path(output_path, "metadata.json");

    // This writer's contribution, merged onto fresh state on each CAS attempt.
    let contribution = MetadataContribution {
        sample_ids: sample_ids.to_vec(),
        description: description.to_string(),
        new_file_mappings,
        duration_seconds: None,
        resource_profile: None,
        coding,
    };

    // The CAS loop calls `render` once per attempt; the render that precedes the
    // winning conditional-write is the committed one, so the count it recorded
    // here is the authoritative persisted value once the loop returns Ok.
    let committed_count = std::cell::Cell::new(0usize);

    commit_metadata_cas(&metadata_path, write_mode, storage, |existing_bytes| {
        // variant_filter appends only onto its own outputs, which always carry
        // the current-format base fields, so a plain deserialize suffices here
        // (no reader-compat inference — that path is convert's).
        let existing_base = match existing_bytes {
            Some(bytes) => {
                let existing: FilteredDatasetMetadata =
                    serde_json::from_slice(&bytes).map_err(|e| {
                        io::Error::other(format!(
                            "Failed to parse existing metadata as FilteredDatasetMetadata: {e}"
                        ))
                    })?;
                Some(existing.base)
            }
            None => None,
        };
        let merged_base = merge_metadata_state(existing_base.as_ref(), &contribution, write_mode)?;
        committed_count.set(merged_base.total_entity_count);
        let mut metadata = FilteredDatasetMetadata::new(merged_base, provenance.clone());
        metadata.sample_provenance = sample_provenance.clone();
        serde_json::to_vec_pretty(&metadata)
            .map_err(|e| io::Error::other(format!("Failed to serialize metadata: {e}")))
    })
    .map_err(|e| format!("Failed committing metadata '{}': {}", metadata_path, e))?;

    info!("Metadata file committed successfully");
    Ok(committed_count.get())
}

/// Write the run metrics into an existing output's `metadata.json`.
///
/// The backend for `output_path` consumes the process's accepted storage
/// policy; a local output needs no setup.
pub fn write_filtered_metadata_run_metrics(
    output_path: &str,
    duration_seconds: f64,
    resource_profile: Option<ResourceProfileSummary>,
) -> Result<(), Box<dyn Error>> {
    let storage = create_storage_backend(output_path)
        .map_err(|e| format!("Failed to create storage backend: {}", e))?;
    let metadata_path = storage.join_path(output_path, "metadata.json");
    let bytes = storage
        .read_file(&metadata_path)
        .map_err(|e| format!("Failed to read metadata '{}': {}", metadata_path, e))?;
    let mut metadata = serde_json::from_slice::<FilteredDatasetMetadata>(&bytes).map_err(|e| {
        format!(
            "Failed to parse metadata '{}' as FilteredDatasetMetadata: {}",
            metadata_path, e
        )
    })?;
    metadata.duration_seconds = Some(duration_seconds);
    metadata.resource_profile = resource_profile;
    let json = serde_json::to_vec_pretty(&metadata)?;
    storage
        .write_file(&metadata_path, json)
        .map_err(|e| format!("Failed writing metadata '{}': {}", metadata_path, e))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{
        run_variant_filter, FilterProvenance, FilteredDatasetMetadata, VariantFilterConfig,
    };
    use super::*;
    use empiroar_storage::create_storage_backend;
    use tempfile::TempDir;

    fn mapping(file_path: &str, row_count: usize) -> ChromosomeFileMapping {
        ChromosomeFileMapping {
            chrom: "1".to_string(),
            min_pos: 1,
            max_pos: 100,
            file_path: file_path.to_string(),
            row_count,
        }
    }

    fn provenance_stub(source: &str) -> FilterProvenance {
        FilterProvenance {
            source_path: source.to_string(),
            original_sample_count: 2,
            filtered_sample_count: 2,
            include_samples_file: None,
            include_samples_count: None,
            exclude_samples_file: None,
            exclude_samples_count: None,
            variant_qc_criteria: None,
            qc_samples_file: None,
            variant_filter_stats: None,
            filtered_at_utc: "1970-01-01T00:00:00+00:00".to_string(),
            package_version: "test".to_string(),
        }
    }

    /// Commit `mappings` as one writer's contribution via the CAS path and read
    /// back the persisted `FilteredDatasetMetadata`.
    fn commit_and_read(
        storage: &dyn StorageBackend,
        output_path: &str,
        sample_ids: &[String],
        provenance: FilterProvenance,
        mappings: Vec<ChromosomeFileMapping>,
        write_mode: WriteMode,
    ) -> (usize, FilteredDatasetMetadata) {
        let count = write_filtered_metadata_with_provenance(
            storage,
            output_path,
            sample_ids,
            "desc",
            provenance,
            None,
            mappings,
            DatasetCodingMetadata::TIER_C,
            write_mode,
        )
        .expect("commit should succeed");
        let bytes = storage
            .read_file(&storage.join_path(output_path, "metadata.json"))
            .expect("metadata.json should exist");
        let metadata: FilteredDatasetMetadata =
            serde_json::from_slice(&bytes).expect("valid FilteredDatasetMetadata");
        (count, metadata)
    }

    #[test]
    fn cas_commit_two_writers_converge_to_union() {
        let storage = empiroar_storage::InMemoryStorageBackend::new();
        let out = "gs://bucket/out";
        let samples = vec!["s0".to_string(), "s1".to_string()];

        let (_, _) = commit_and_read(
            &storage,
            out,
            &samples,
            provenance_stub("/a.roar"),
            vec![mapping("chrom=1/part-0.parquet", 30)],
            WriteMode::AppendSkipExisting,
        );
        let (count, metadata) = commit_and_read(
            &storage,
            out,
            &samples,
            provenance_stub("/b.roar"),
            vec![mapping("chrom=2/part-0.parquet", 20)],
            WriteMode::AppendSkipExisting,
        );

        assert_eq!(count, 50);
        assert_eq!(metadata.base.total_entity_count, 50);
        let paths: Vec<&str> = metadata
            .base
            .file_mappings
            .iter()
            .map(|m| m.file_path.as_str())
            .collect();
        assert_eq!(
            paths,
            vec!["chrom=1/part-0.parquet", "chrom=2/part-0.parquet"]
        );
    }

    /// This writer's provenance survives the merge (last-writer-wins on the
    /// shared object), and `#[serde(flatten)]` round-trips the base fields.
    #[test]
    fn cas_commit_preserves_committing_writers_provenance() {
        let storage = empiroar_storage::InMemoryStorageBackend::new();
        let out = "gs://bucket/out";
        let samples = vec!["s0".to_string()];

        commit_and_read(
            &storage,
            out,
            &samples,
            provenance_stub("/first.roar"),
            vec![mapping("chrom=1/part-0.parquet", 10)],
            WriteMode::AppendSkipExisting,
        );
        let (_, metadata) = commit_and_read(
            &storage,
            out,
            &samples,
            provenance_stub("/second.roar"),
            vec![mapping("chrom=2/part-0.parquet", 10)],
            WriteMode::AppendSkipExisting,
        );

        assert_eq!(metadata.filter_provenance.source_path, "/second.roar");
    }

    /// Re-committing the same part path (crash-then-rerun) converges: the count
    /// stays stable rather than doubling, and the mapping is not duplicated.
    #[test]
    fn cas_commit_recommit_of_same_path_is_idempotent() {
        let storage = empiroar_storage::InMemoryStorageBackend::new();
        let out = "gs://bucket/out";
        let samples = vec!["s0".to_string()];
        let mappings = vec![mapping("chrom=1/part-0.parquet", 42)];

        commit_and_read(
            &storage,
            out,
            &samples,
            provenance_stub("/x.roar"),
            mappings.clone(),
            WriteMode::AppendSkipExisting,
        );
        let (count, metadata) = commit_and_read(
            &storage,
            out,
            &samples,
            provenance_stub("/x.roar"),
            mappings,
            WriteMode::AppendSkipExisting,
        );

        assert_eq!(count, 42);
        assert_eq!(metadata.base.file_mappings.len(), 1);
    }

    #[test]
    fn a_filtered_dataset_carries_the_input_hard_call_rule() {
        use empiroar_core::genetic_utils::ETXRoaringGenotype;
        use empiroar_core::hard_call_rule::{HardCallRule, SourceField};
        use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

        let dir = TempDir::new().expect("temp dir");
        let input = dir.path().join("input.roar").to_string_lossy().to_string();
        let output = dir.path().join("output.roar").to_string_lossy().to_string();
        let rule = HardCallRule::file(SourceField::Genotypes);
        let mut genotype = ETXRoaringGenotype::new("chr1:100:A:G".to_string());
        genotype.hets.add(0);
        ParquetGenotypeRepository::build_dataset(&[genotype], vec!["s0".into(), "s1".into()])
            .output_path(&input)
            .coding(DatasetCodingMetadata::TIER_C.with_hard_calls(Some(rule)))
            .build()
            .expect("input dataset");

        run_variant_filter(VariantFilterConfig {
            input_path: input,
            output_path: output.clone(),
            ..Default::default()
        })
        .expect("variant filter");

        let storage = create_storage_backend(&output).expect("storage backend");
        let bytes = storage
            .read_file(&storage.join_path(&output, "metadata.json"))
            .expect("metadata.json");
        let metadata: FilteredDatasetMetadata =
            serde_json::from_slice(&bytes).expect("valid FilteredDatasetMetadata");
        assert_eq!(metadata.hard_calls, Some(rule));
    }

    /// `Overwrite` starts from an empty base: a prior commit's mappings are
    /// dropped, not merged (single-writer fast-path).
    #[test]
    fn cas_commit_overwrite_replaces_prior_state() {
        let storage = empiroar_storage::InMemoryStorageBackend::new();
        let out = "gs://bucket/out";
        let samples = vec!["s0".to_string()];

        commit_and_read(
            &storage,
            out,
            &samples,
            provenance_stub("/old.roar"),
            vec![mapping("chrom=1/part-0.parquet", 30)],
            WriteMode::AppendSkipExisting,
        );
        let (count, metadata) = commit_and_read(
            &storage,
            out,
            &samples,
            provenance_stub("/new.roar"),
            vec![mapping("chrom=2/part-0.parquet", 5)],
            WriteMode::Overwrite,
        );

        assert_eq!(count, 5);
        let paths: Vec<&str> = metadata
            .base
            .file_mappings
            .iter()
            .map(|m| m.file_path.as_str())
            .collect();
        assert_eq!(paths, vec!["chrom=2/part-0.parquet"]);
    }
}
