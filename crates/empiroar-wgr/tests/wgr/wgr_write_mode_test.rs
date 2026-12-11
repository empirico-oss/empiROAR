//! Unit tests for WGR write mode functionality
//!
//! Tests verify:
//! - ErrorIfExists mode (default) fails when partitions exist
//! - Overwrite mode clears existing partitions before writing
//! - AppendSkipExisting mode skips partitions that already have files
//! - Upfront partition scanning detects existing partitions correctly

use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;
use empiroar_genotype_io::genetic_entity_repo::GenotypeRepository;
use empiroar_repos::covariate_repo::{CovariateRepository, CovariateValidationResult};
use empiroar_repos::phenotype_repo::PhenotypeRepository;
use empiroar_repos::sample_intersection::{GlobalSampleIntersection, InputSampleCounts};
use empiroar_storage::{scan_existing_partitions_with_storage, LocalStorageBackend, WriteMode};
use empiroar_wgr::entities::*;
use empiroar_wgr::runner::DefaultWgrRunner;
use empiroar_wgr::traits::LocoExporter;
use ndarray::Array1;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use tempfile::TempDir;

/// Count the `.parquet` files written to a
/// `sample_set_id=<ss>/chrom=<chrom>/phenotype_id=<pheno>` partition under
/// `root`. Returns 0 when the partition directory does not exist (so a missing
/// write is distinguishable from an empty one).
fn count_parquet_files(root: &Path, sample_set_id: &str, chrom: &str, phenotype: &str) -> usize {
    let partition_dir = root
        .join(format!("sample_set_id={sample_set_id}"))
        .join(format!("chrom={chrom}"))
        .join(format!("phenotype_id={phenotype}"));
    match fs::read_dir(&partition_dir) {
        Ok(entries) => entries
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "parquet"))
            .count(),
        Err(_) => 0,
    }
}

/// Helper to create mock LOCO offsets for testing
fn create_test_loco_offsets() -> LocoOffsets {
    let mut predictions = HashMap::new();

    // Create offsets for 2 phenotypes × 2 chromosomes
    for phenotype in &["trait1", "trait2"] {
        let mut chr_offsets = HashMap::new();
        for chr in &["chr1", "chr2"] {
            let offsets = Array1::from_vec((0..100).map(|i| i as f64 * 0.1).collect());
            chr_offsets.insert(chr.to_string(), offsets);
        }
        predictions.insert(phenotype.to_string(), chr_offsets);
    }

    LocoOffsets::new(predictions, HashSet::new())
}

/// Helper to create single phenotype LOCO offsets
fn create_single_phenotype_offsets(phenotype: &str) -> LocoOffsets {
    let mut predictions = HashMap::new();
    let mut chr_offsets = HashMap::new();
    for chr in &["chr1", "chr2"] {
        let offsets = Array1::from_vec((0..100).map(|i| i as f64 * 0.1).collect());
        chr_offsets.insert(chr.to_string(), offsets);
    }
    predictions.insert(phenotype.to_string(), chr_offsets);
    LocoOffsets::new(predictions, HashSet::new())
}

/// Helper to create a test runner with sample IDs
fn create_test_runner() -> DefaultWgrRunner {
    let sample_ids: Vec<String> = (0..100).map(|i| format!("SAMPLE_{:05}", i)).collect();
    DefaultWgrRunner::new().with_repositories(
        Arc::new(MockGenotypeRepo),
        Arc::new(MockPhenotypeRepo),
        Arc::new(MockCovariateRepo),
        sample_ids,
    )
}

/// Helper to create test config with specified write mode
fn create_test_config_with_write_mode(sample_set_id: &str, write_mode: WriteMode) -> WgrConfig {
    WgrConfig {
        sample_set_id: sample_set_id.to_string(),
        cv_folds: 5,
        variants_per_block: 1000,
        num_threads: 4,
        genotype_file_path: Some("test_genotypes.parquet".to_string()),
        phenotype_file_path: Some("test_phenotypes.parquet".to_string()),
        covariate_file_path: Some("test_covariates.parquet".to_string()),
        covariate_list: Some(vec!["PC1".to_string(), "PC2".to_string()]),
        write_mode,
        ..WgrConfig::default()
    }
}

/// Helper to create test timing
fn create_test_timing() -> WgrTiming {
    WgrTiming {
        total_time_seconds: 100.0,
        loco_time_seconds: 0.0,
        data_loading_time_seconds: 0.0,
        duration_level_0_seconds: 0.0,
        duration_level_1_seconds: 0.0,
        level0_block_duration_seconds_min: 0.0,
        level0_block_duration_seconds_max: 0.0,
        level0_block_duration_seconds_avg: 0.0,
        per_phenotype_cpu_time_level0_seconds: std::collections::HashMap::new(),
        per_phenotype_cpu_time_gram_matrix_seconds: std::collections::HashMap::new(),
        per_phenotype_cpu_time_preprocess_seconds: std::collections::HashMap::new(),
        per_phenotype_level1_seconds: std::collections::HashMap::new(),
        shared_preprocess_time_seconds: 0.0,
        shared_gram_time_seconds: 0.0,
        n_blocks: 0,
        per_phenotype_fold_info: std::collections::HashMap::new(),
        per_phenotype_fold_sample_ids: std::collections::HashMap::new(),
    }
}

/// Helper to create a test export context
fn create_test_export_context() -> WgrExportContext {
    WgrExportContext {
        global_sample_intersection: GlobalSampleIntersection {
            before_intersection: InputSampleCounts {
                genotype: 120,
                covariate: 110,
            },
            per_phenotype: Vec::new(),
            intersected_count: 100,
        },
        sample_set_phenotype_counts: Vec::new(),
        genotype_file_sample_count: 120,
        per_phenotype_counts: HashMap::new(),
        covariate_missingness: None,
    }
}

/// Helper to create existing partition structure
fn create_existing_partition(
    temp_dir: &TempDir,
    sample_set_id: &str,
    chrom: &str,
    phenotype_id: &str,
) {
    let partition_dir = temp_dir
        .path()
        .join(format!("sample_set_id={}", sample_set_id))
        .join(format!("chrom={}", chrom))
        .join(format!("phenotype_id={}", phenotype_id));
    fs::create_dir_all(&partition_dir).unwrap();
    fs::write(
        partition_dir.join("offsets-existing.parquet"),
        b"dummy parquet content",
    )
    .unwrap();
}

// Mock repositories for testing
struct MockGenotypeRepo;
impl GenotypeRepository for MockGenotypeRepo {
    fn plan_blocks(
        &self,
        _request: &empiroar_genotype_io::genetic_entity_repo::BlockPlanRequest<'_>,
    ) -> empiroar_genotype_io::genetic_entity_repo::GenericResult<Vec<BlockMetadata>> {
        Ok(Vec::new())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn get_by_variant_id(
        &self,
        _: &str,
    ) -> Result<Option<empiroar_core::genetic_utils::ETXRoaringGenotype>, Box<dyn std::error::Error>>
    {
        Ok(None)
    }
    fn get_by_variant_ids(
        &self,
        _: &[String],
    ) -> Result<
        Box<
            dyn Iterator<
                    Item = Result<
                        Vec<empiroar_core::genetic_utils::ETXRoaringGenotype>,
                        Box<dyn std::error::Error>,
                    >,
                > + '_,
        >,
        Box<dyn std::error::Error>,
    > {
        Ok(Box::new(std::iter::empty()))
    }
    fn stream_by_position(
        &self,
        _: &str,
        _: u64,
        _: u64,
    ) -> Result<
        Box<
            dyn Iterator<
                    Item = Result<
                        Vec<empiroar_core::genetic_utils::ETXRoaringGenotype>,
                        Box<dyn std::error::Error>,
                    >,
                > + '_,
        >,
        Box<dyn std::error::Error>,
    > {
        Ok(Box::new(std::iter::empty()))
    }
    fn stream_variants(
        &self,
        _: usize,
        _: Option<&[String]>,
    ) -> Result<
        Box<
            dyn Iterator<
                    Item = Result<
                        Vec<empiroar_core::genetic_utils::ETXRoaringGenotype>,
                        Box<dyn std::error::Error>,
                    >,
                > + '_,
        >,
        Box<dyn std::error::Error>,
    > {
        Ok(Box::new(std::iter::empty()))
    }
}

struct MockPhenotypeRepo;
impl PhenotypeRepository for MockPhenotypeRepo {
    fn get_binary_phenotypes(
        &self,
    ) -> Result<Vec<empiroar_core::phenotype::PhenotypeBitmap>, Box<dyn std::error::Error>> {
        Ok(vec![])
    }
    fn get_binary_phenotypes_by_ids(
        &self,
        _: &[String],
    ) -> Result<Vec<empiroar_core::phenotype::PhenotypeBitmap>, Box<dyn std::error::Error>> {
        Ok(vec![])
    }
    fn get_binary_non_null_sample_ids(
        &self,
        _: &[String],
    ) -> Result<Vec<String>, Box<dyn std::error::Error>> {
        Ok(vec![])
    }
    fn get_original_sample_ids(&self) -> &[String] {
        &[]
    }
}

struct MockCovariateRepo;
impl CovariateRepository for MockCovariateRepo {
    fn get_covariates(&self) -> Result<polars::prelude::DataFrame, Box<dyn std::error::Error>> {
        use polars::prelude::*;
        let n_samples = 100;
        let pc1 = Series::new("PC1".into(), vec![1.0f64; n_samples]);
        let pc2 = Series::new("PC2".into(), vec![2.0f64; n_samples]);
        let eid = Series::new(
            "eid".into(),
            (0..n_samples)
                .map(|i| format!("SAMPLE_{:05}", i))
                .collect::<Vec<String>>(),
        );
        Ok(DataFrame::new_infer_height(vec![
            eid.into(),
            pc1.into(),
            pc2.into(),
        ])?)
    }
    fn get_aligned_covariates(
        &self,
        sample_ids: &[String],
    ) -> Result<polars::prelude::DataFrame, Box<dyn std::error::Error>> {
        use polars::prelude::*;
        let n_samples = sample_ids.len();
        let pc1 = Series::new("PC1".into(), vec![1.0f64; n_samples]);
        let pc2 = Series::new("PC2".into(), vec![2.0f64; n_samples]);
        let eid = Series::new("eid".into(), sample_ids.to_vec());
        Ok(DataFrame::new_infer_height(vec![
            eid.into(),
            pc1.into(),
            pc2.into(),
        ])?)
    }
    fn get_original_sample_ids(&self) -> &[String] {
        &[]
    }
    fn get_available_sample_ids(&self) -> Result<Vec<String>, Box<dyn std::error::Error>> {
        Ok((0..100).map(|i| format!("SAMPLE_{:05}", i)).collect())
    }
    fn validate_covariates(&self) -> Result<CovariateValidationResult, Box<dyn std::error::Error>> {
        Ok(CovariateValidationResult {
            found: vec!["PC1".to_string(), "PC2".to_string()],
            missing: Vec::new(),
        })
    }
    fn sample_id_column(&self) -> &str {
        "eid"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scan_existing_partitions_detects_files() {
        let temp_dir = TempDir::new().unwrap();

        // Create existing partition structure
        create_existing_partition(&temp_dir, "eur", "chr1", "pheno1");
        create_existing_partition(&temp_dir, "eur", "chr2", "pheno1");

        // Scan for existing partitions
        let storage = LocalStorageBackend::new();
        let partition_columns = vec![
            "sample_set_id".to_string(),
            "chrom".to_string(),
            "phenotype_id".to_string(),
        ];

        let existing = scan_existing_partitions_with_storage(
            &temp_dir.path().to_string_lossy(),
            &partition_columns,
            &storage,
        )
        .unwrap();

        assert_eq!(existing.len(), 2, "Should detect 2 existing partitions");
        assert!(existing.contains("sample_set_id=eur/chrom=chr1/phenotype_id=pheno1"));
        assert!(existing.contains("sample_set_id=eur/chrom=chr2/phenotype_id=pheno1"));
    }

    #[test]
    fn test_scan_empty_directory() {
        let temp_dir = TempDir::new().unwrap();

        let storage = LocalStorageBackend::new();
        let partition_columns = vec![
            "sample_set_id".to_string(),
            "chrom".to_string(),
            "phenotype_id".to_string(),
        ];

        let existing = scan_existing_partitions_with_storage(
            &temp_dir.path().to_string_lossy(),
            &partition_columns,
            &storage,
        )
        .unwrap();

        assert!(
            existing.is_empty(),
            "Should detect no partitions in empty directory"
        );
    }

    #[test]
    fn test_error_if_exists_fails_on_conflict() {
        let temp_dir = TempDir::new().unwrap();
        let runner = create_test_runner();
        let timing = create_test_timing();

        // First export should succeed
        let loco_offsets = create_single_phenotype_offsets("trait1");
        let config = create_test_config_with_write_mode("pop1", WriteMode::ErrorIfExists);

        let storage = LocalStorageBackend::new();
        let root_path = temp_dir.path().to_string_lossy().to_string();

        let result = runner.export_partitioned_loco_offsets(
            &loco_offsets,
            "pop1",
            &root_path,
            &config,
            &timing,
            &storage,
            &[],
            &std::collections::HashMap::new(),
            &create_test_export_context(),
        );
        assert!(result.is_ok(), "First export should succeed");

        // Second export with same phenotype should fail (partition already exists)
        let result2 = runner.export_partitioned_loco_offsets(
            &loco_offsets,
            "pop1",
            &root_path,
            &config,
            &timing,
            &storage,
            &[],
            &std::collections::HashMap::new(),
            &create_test_export_context(),
        );
        assert!(
            result2.is_err(),
            "Second export should fail in ErrorIfExists mode"
        );

        let err_msg = result2.err().unwrap().to_string();
        assert!(
            err_msg.contains("error-if-exists") || err_msg.contains("already exists"),
            "Error should mention error-if-exists mode: {}",
            err_msg
        );
    }

    #[test]
    fn test_error_if_exists_succeeds_for_different_phenotypes() {
        let temp_dir = TempDir::new().unwrap();
        let runner = create_test_runner();
        let timing = create_test_timing();

        // Export trait1
        let loco_offsets1 = create_single_phenotype_offsets("trait1");
        let config = create_test_config_with_write_mode("pop1", WriteMode::ErrorIfExists);

        let storage = LocalStorageBackend::new();
        let root_path = temp_dir.path().to_string_lossy().to_string();

        let result1 = runner.export_partitioned_loco_offsets(
            &loco_offsets1,
            "pop1",
            &root_path,
            &config,
            &timing,
            &storage,
            &[],
            &std::collections::HashMap::new(),
            &create_test_export_context(),
        );
        assert!(result1.is_ok(), "First export should succeed");

        // Export trait2 (different phenotype) should also succeed
        let loco_offsets2 = create_single_phenotype_offsets("trait2");
        let result2 = runner.export_partitioned_loco_offsets(
            &loco_offsets2,
            "pop1",
            &root_path,
            &config,
            &timing,
            &storage,
            &[],
            &std::collections::HashMap::new(),
            &create_test_export_context(),
        );
        assert!(
            result2.is_ok(),
            "Export of different phenotype should succeed"
        );

        // Both phenotypes must actually be on disk: one parquet per (chrom,
        // phenotype) partition. A silent no-op on the second export would leave
        // trait2 unwritten yet still return Ok — that is exactly what this now
        // catches. create_single_phenotype_offsets writes chr1 and chr2.
        for phenotype in ["trait1", "trait2"] {
            for chrom in ["chr1", "chr2"] {
                assert_eq!(
                    count_parquet_files(temp_dir.path(), "pop1", chrom, phenotype),
                    1,
                    "expected exactly one parquet in sample_set_id=pop1/chrom={chrom}/phenotype_id={phenotype}"
                );
            }
        }
    }

    #[test]
    fn test_overwrite_mode_replaces_existing_files() {
        let temp_dir = TempDir::new().unwrap();
        let runner = create_test_runner();
        let timing = create_test_timing();

        // First export
        let loco_offsets = create_single_phenotype_offsets("trait1");
        let config = create_test_config_with_write_mode("pop1", WriteMode::Overwrite);

        let storage = LocalStorageBackend::new();
        let root_path = temp_dir.path().to_string_lossy().to_string();

        runner
            .export_partitioned_loco_offsets(
                &loco_offsets,
                "pop1",
                &root_path,
                &config,
                &timing,
                &storage,
                &[],
                &std::collections::HashMap::new(),
                &create_test_export_context(),
            )
            .unwrap();

        // Get the first file's name
        let partition_dir = temp_dir
            .path()
            .join("sample_set_id=pop1")
            .join("chrom=chr1")
            .join("phenotype_id=trait1");

        let first_files: Vec<_> = fs::read_dir(&partition_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "parquet"))
            .collect();
        assert_eq!(
            first_files.len(),
            1,
            "Should have 1 file after first export"
        );
        let first_filename = first_files[0].file_name();

        // Second export with overwrite
        runner
            .export_partitioned_loco_offsets(
                &loco_offsets,
                "pop1",
                &root_path,
                &config,
                &timing,
                &storage,
                &[],
                &std::collections::HashMap::new(),
                &create_test_export_context(),
            )
            .unwrap();

        // Should still have exactly 1 file (old one deleted, new one created)
        let second_files: Vec<_> = fs::read_dir(&partition_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "parquet"))
            .collect();
        assert_eq!(
            second_files.len(),
            1,
            "Should still have 1 file after overwrite"
        );

        // Filename should be different (new UUID)
        let second_filename = second_files[0].file_name();
        assert_ne!(
            first_filename, second_filename,
            "File should have new UUID after overwrite"
        );
    }

    #[test]
    fn test_append_skip_existing_skips_existing_partitions() {
        let temp_dir = TempDir::new().unwrap();
        let runner = create_test_runner();
        let timing = create_test_timing();

        // First export with trait1
        let loco_offsets = create_single_phenotype_offsets("trait1");
        let config = create_test_config_with_write_mode("pop1", WriteMode::AppendSkipExisting);

        let storage = LocalStorageBackend::new();
        let root_path = temp_dir.path().to_string_lossy().to_string();

        runner
            .export_partitioned_loco_offsets(
                &loco_offsets,
                "pop1",
                &root_path,
                &config,
                &timing,
                &storage,
                &[],
                &std::collections::HashMap::new(),
                &create_test_export_context(),
            )
            .unwrap();

        // Get the first file's name for chr1
        let partition_dir = temp_dir
            .path()
            .join("sample_set_id=pop1")
            .join("chrom=chr1")
            .join("phenotype_id=trait1");

        let first_files: Vec<_> = fs::read_dir(&partition_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "parquet"))
            .collect();
        assert_eq!(first_files.len(), 1);
        let original_filename = first_files[0].file_name();

        // Second export should skip existing (same partition exists)
        runner
            .export_partitioned_loco_offsets(
                &loco_offsets,
                "pop1",
                &root_path,
                &config,
                &timing,
                &storage,
                &[],
                &std::collections::HashMap::new(),
                &create_test_export_context(),
            )
            .unwrap();

        // Should still have only 1 file (skipped, not appended)
        let after_files: Vec<_> = fs::read_dir(&partition_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "parquet"))
            .collect();
        assert_eq!(after_files.len(), 1, "Should still have 1 file (skipped)");

        // Filename should be the same (original file preserved)
        let after_filename = after_files[0].file_name();
        assert_eq!(
            original_filename, after_filename,
            "Original file should be preserved in append-skip-existing mode"
        );
    }

    #[test]
    fn test_empty_output_all_modes_succeed() {
        let temp_dir = TempDir::new().unwrap();
        let runner = create_test_runner();
        let timing = create_test_timing();
        let loco_offsets = create_single_phenotype_offsets("trait1");
        let storage = LocalStorageBackend::new();

        for write_mode in [
            WriteMode::ErrorIfExists,
            WriteMode::Overwrite,
            WriteMode::AppendSkipExisting,
        ] {
            let sub_dir = temp_dir.path().join(format!("{:?}", write_mode));
            fs::create_dir_all(&sub_dir).unwrap();
            let sub_dir_path = sub_dir.to_string_lossy().to_string();

            let config = create_test_config_with_write_mode("pop1", write_mode);

            let result = runner.export_partitioned_loco_offsets(
                &loco_offsets,
                "pop1",
                &sub_dir_path,
                &config,
                &timing,
                &storage,
                &[],
                &std::collections::HashMap::new(),
                &create_test_export_context(),
            );

            assert!(
                result.is_ok(),
                "{:?} mode should succeed on empty directory",
                write_mode
            );

            // Succeeding is not enough: on a fresh directory every mode must
            // actually write trait1's chr1/chr2 partitions (one parquet each).
            for chrom in ["chr1", "chr2"] {
                assert_eq!(
                    count_parquet_files(&sub_dir, "pop1", chrom, "trait1"),
                    1,
                    "{:?} mode wrote no parquet to chrom={chrom}/phenotype_id=trait1",
                    write_mode
                );
            }
        }
    }

    #[test]
    fn test_wgr_config_default_is_error_if_exists() {
        let config = WgrConfig::default();
        assert_eq!(
            config.write_mode,
            WriteMode::ErrorIfExists,
            "Default write_mode should be ErrorIfExists"
        );
    }

    #[test]
    fn test_partial_overlap_append_skip_existing() {
        let temp_dir = TempDir::new().unwrap();
        let runner = create_test_runner();
        let timing = create_test_timing();

        // Export trait1 first
        let loco_offsets1 = create_single_phenotype_offsets("trait1");
        let config = create_test_config_with_write_mode("pop1", WriteMode::AppendSkipExisting);

        let storage = LocalStorageBackend::new();
        let root_path = temp_dir.path().to_string_lossy().to_string();

        runner
            .export_partitioned_loco_offsets(
                &loco_offsets1,
                "pop1",
                &root_path,
                &config,
                &timing,
                &storage,
                &[],
                &std::collections::HashMap::new(),
                &create_test_export_context(),
            )
            .unwrap();

        // Now export both trait1 and trait2 - trait1 should be skipped, trait2 should be written
        let loco_offsets_both = create_test_loco_offsets(); // has trait1 and trait2

        runner
            .export_partitioned_loco_offsets(
                &loco_offsets_both,
                "pop1",
                &root_path,
                &config,
                &timing,
                &storage,
                &[],
                &std::collections::HashMap::new(),
                &create_test_export_context(),
            )
            .unwrap();

        // Check trait1/chr1 - should still have only 1 file (skipped)
        let trait1_dir = temp_dir
            .path()
            .join("sample_set_id=pop1")
            .join("chrom=chr1")
            .join("phenotype_id=trait1");
        let trait1_files: Vec<_> = fs::read_dir(&trait1_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "parquet"))
            .collect();
        assert_eq!(trait1_files.len(), 1, "trait1 should have 1 file (skipped)");

        // Check trait2/chr1 - should have 1 file (newly written)
        let trait2_dir = temp_dir
            .path()
            .join("sample_set_id=pop1")
            .join("chrom=chr1")
            .join("phenotype_id=trait2");
        let trait2_files: Vec<_> = fs::read_dir(&trait2_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "parquet"))
            .collect();
        assert_eq!(trait2_files.len(), 1, "trait2 should have 1 file (new)");
    }
}
