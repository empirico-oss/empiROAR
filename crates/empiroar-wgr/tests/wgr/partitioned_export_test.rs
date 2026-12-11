//! Unit tests for partitioned LOCO offset export functionality
//!
//! Tests verify:
//! - Partitioned directory structure creation
//! - Parquet schema with sample_set_id column
//! - Metadata JSON generation and content
//! - Multi-phenotype, multi-chromosome scenarios
//! - End-to-end export and reload cycle

use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;
use empiroar_genotype_io::genetic_entity_repo::GenotypeRepository;
use empiroar_repos::covariate_repo::{CovariateRepository, CovariateValidationResult};
use empiroar_repos::phenotype_repo::PhenotypeRepository;
use empiroar_repos::sample_intersection::{GlobalSampleIntersection, InputSampleCounts};
use empiroar_storage::LocalStorageBackend;
use empiroar_wgr::entities::*;
use empiroar_wgr::runner::DefaultWgrRunner;
use empiroar_wgr::traits::LocoExporter;
use ndarray::Array1;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::RowAccessor;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::sync::Arc;
use tempfile::TempDir;

/// Mock LOCO offsets: `trait1` fitted as binary, `trait2` as quantitative.
fn create_test_loco_offsets() -> LocoOffsets {
    let mut predictions = HashMap::new();

    // Create offsets for 2 phenotypes × 3 chromosomes
    for phenotype in &["trait1", "trait2"] {
        let mut chr_offsets = HashMap::new();
        for chr in &["chr1", "chr2", "chr3"] {
            // 100 samples per chromosome-phenotype
            let offsets = Array1::from_vec((0..100).map(|i| i as f64 * 0.1).collect());
            chr_offsets.insert(chr.to_string(), offsets);
        }
        predictions.insert(phenotype.to_string(), chr_offsets);
    }

    LocoOffsets::new(predictions, HashSet::from(["trait1".to_string()]))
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

/// Helper to create test config
fn create_test_config(sample_set_id: &str) -> WgrConfig {
    WgrConfig {
        sample_set_id: sample_set_id.to_string(),
        cv_folds: 5,
        variants_per_block: 1000,
        num_threads: 4,
        genotype_file_path: Some("test_genotypes.parquet".to_string()),
        phenotype_file_path: Some("test_phenotypes.parquet".to_string()),
        covariate_file_path: Some("test_covariates.parquet".to_string()),
        covariate_list: Some(vec![
            "PC1".to_string(),
            "PC2".to_string(),
            "Age".to_string(),
        ]),
        ..WgrConfig::default()
    }
}

/// Helper to create test timing with specified total time
fn create_test_timing(total_time: f64) -> WgrTiming {
    WgrTiming {
        total_time_seconds: total_time,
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

/// Helper to create a test export context with distinct genotype/intersected counts.
/// genotype_file_sample_count (120) > n_samples (100) to exercise the funnel.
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
        let age = Series::new("Age".into(), vec![50.0f64; n_samples]);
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
            age.into(),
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
        let age = Series::new("Age".into(), vec![50.0f64; n_samples]);
        let eid = Series::new("eid".into(), sample_ids.to_vec());
        Ok(DataFrame::new_infer_height(vec![
            eid.into(),
            pc1.into(),
            pc2.into(),
            age.into(),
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
            found: vec!["PC1".to_string(), "PC2".to_string(), "Age".to_string()],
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
    fn partitioned_export_writes_expected_files_and_rows() {
        let temp_dir = TempDir::new().unwrap();
        let loco_offsets = create_test_loco_offsets();
        let runner = create_test_runner();
        let config = create_test_config("pop1");
        let timing = create_test_timing(123.45);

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

        for (phenotype, trait_type) in [("trait1", "binary"), ("trait2", "quantitative")] {
            for chr in &["chr1", "chr2", "chr3"] {
                let partition_dir = temp_dir
                    .path()
                    .join("sample_set_id=pop1")
                    .join(format!("chrom={}", chr))
                    .join(format!("phenotype_id={}", phenotype));

                let files: Vec<_> = fs::read_dir(&partition_dir)
                    .unwrap_or_else(|err| panic!("read {}: {err}", partition_dir.display()))
                    .map(|entry| entry.unwrap().path())
                    .filter(|path| path.extension().is_some_and(|ext| ext == "parquet"))
                    .collect();

                assert_eq!(
                    files.len(),
                    1,
                    "Should have exactly one parquet file in {}",
                    partition_dir.display()
                );

                let path = &files[0];
                let stem = path.file_stem().unwrap().to_str().unwrap();
                let id = stem.strip_prefix("offsets-").expect("offsets filename");
                assert_eq!(id.len(), 36);
                uuid::Uuid::parse_str(id).expect("filename must contain a UUID");

                // Read back the actual sample-to-offset mapping; finiteness
                // of a single row cannot detect misalignment or truncation.
                let reader = SerializedFileReader::new(fs::File::open(path).unwrap()).unwrap();
                let expected = loco_offsets.get_prediction(phenotype, chr).unwrap();
                let rows: Vec<_> = reader.get_row_iter(None).unwrap().collect();
                assert_eq!(rows.len(), expected.len(), "{}", path.display());
                for (i, (row, &offset)) in rows.into_iter().zip(expected).enumerate() {
                    let row = row.unwrap();
                    assert_eq!(row.get_string(0).unwrap(), &format!("SAMPLE_{i:05}"));
                    assert_eq!(row.get_double(1).unwrap(), offset);
                    assert_eq!(row.get_string(2).unwrap(), trait_type);
                }
            }
        }
    }

    /// The in-file schema is derived from `make_wgr_schema` minus the partition
    /// columns, so the two cannot drift. Before this was derived, the physical
    /// schema was a hand-written two-field list next to a five-field logical
    /// one: adding a logical column silently missed the physical schema, with
    /// no test and no compile error to catch it.
    #[test]
    fn wgr_physical_schema_plus_partition_columns_equals_logical_schema() {
        let table = empiroar_wgr::runner::wgr_partitioned_schema();

        // Field-for-field, order and nullability included — not a name-set
        // comparison. `make_wgr_schema()` *interleaves* its partition columns
        // (sample_set_id, sample_id, phenotype_id, chrom, loco_offset,
        // trait_type), so a
        // name-set assertion would pass even if the derivation reordered the
        // in-file columns, which would change the parquet layout silently.
        assert_eq!(
            table.logical().expect("WGR declares a logical schema"),
            &empiroar_wgr::runner::make_wgr_schema(),
            "the logical schema must be make_wgr_schema() verbatim"
        );

        let expected_physical: Vec<_> = empiroar_wgr::runner::make_wgr_schema()
            .fields()
            .iter()
            .filter(|f| !table.partition_columns().contains(f.name()))
            .cloned()
            .collect();
        assert_eq!(
            table.physical().fields().iter().collect::<Vec<_>>(),
            expected_physical.iter().collect::<Vec<_>>(),
            "the in-file schema must be the logical fields minus the partition \
             columns, in declaration order"
        );
        assert_eq!(
            table
                .physical()
                .fields()
                .iter()
                .map(|f| f.name().as_str())
                .collect::<Vec<_>>(),
            ["sample_id", "loco_offset", "trait_type"],
            "in-file column order is what parquet writes; pin it explicitly"
        );
        let trait_type = table.physical().field_with_name("trait_type").unwrap();
        assert_eq!(trait_type.data_type(), &arrow::datatypes::DataType::Utf8);
        assert!(
            trait_type.is_nullable(),
            "offsets written before trait_type existed must read back as null"
        );
        assert_eq!(
            table.partition_columns(),
            ["sample_set_id", "phenotype_id", "chrom"],
            "partition columns are the Hive layout GWAS and WGR share"
        );
        assert_eq!(
            empiroar_wgr::runner::wgr_physical_schema(),
            table.physical().clone(),
            "wgr_physical_schema must stay a view of the same declaration"
        );
    }

    /// The LOCO output gets BYTE_STREAM_SPLIT on its float column, ZSTD-3, and
    /// a dictionary only on its single-valued `trait_type`, from the one
    /// encoding policy every WGR output shares.
    /// The Level 0 cache schema is pinned by the crate's own unit test.
    #[test]
    fn wgr_encoding_policy_follows_the_loco_schema() {
        use parquet::basic::{Compression, Encoding, ZstdLevel};
        use parquet::schema::types::ColumnPath;

        let path = |c: &str| ColumnPath::new(vec![c.to_string()]);

        let loco = empiroar_wgr::runner::wgr_writer_properties(
            empiroar_wgr::runner::wgr_physical_schema().as_ref(),
        );
        assert_eq!(
            loco.compression(&path("loco_offset")),
            Compression::ZSTD(ZstdLevel::try_new(3).unwrap())
        );
        assert_eq!(
            loco.encoding(&path("loco_offset")),
            Some(Encoding::BYTE_STREAM_SPLIT)
        );
        assert!(!loco.dictionary_enabled(&path("sample_id")));
        assert!(loco.dictionary_enabled(&path("trait_type")));
    }

    #[test]
    fn test_parquet_schema_with_sample_set_id() {
        let temp_dir = TempDir::new().unwrap();
        let loco_offsets = create_test_loco_offsets();
        let runner = create_test_runner();
        let config = create_test_config("test_ancestry");
        let timing = create_test_timing(123.45);

        let storage = LocalStorageBackend::new();
        let root_path = temp_dir.path().to_string_lossy().to_string();

        runner
            .export_partitioned_loco_offsets(
                &loco_offsets,
                "test_ancestry",
                &root_path,
                &config,
                &timing,
                &storage,
                &[],
                &std::collections::HashMap::new(),
                &create_test_export_context(),
            )
            .unwrap();

        // Read one parquet file to verify schema
        let partition_dir = temp_dir
            .path()
            .join("sample_set_id=test_ancestry")
            .join("chrom=chr1")
            .join("phenotype_id=trait1");

        let parquet_file = fs::read_dir(&partition_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .find(|e| {
                e.path()
                    .extension()
                    .map(|s| s == "parquet")
                    .unwrap_or(false)
            })
            .unwrap();

        let file = fs::File::open(parquet_file.path()).unwrap();
        let reader = SerializedFileReader::new(file).unwrap();
        let schema = reader.metadata().file_metadata().schema();

        // The partition columns (sample_set_id, phenotype_id, chrom) are
        // encoded in the directory path (already verified above via
        // `partition_dir`) and are not written into the file body.
        // Only the physical columns remain in-file.
        let expected_columns = vec!["sample_id", "loco_offset", "trait_type"];

        for col_name in &expected_columns {
            assert!(
                schema.get_fields().iter().any(|f| f.name() == *col_name),
                "Schema should contain column '{}'",
                col_name
            );
        }

        assert_eq!(
            schema.get_fields().len(),
            3,
            "Schema should have exactly 3 columns (partition columns stripped)"
        );
    }

    fn export(
        runner: &DefaultWgrRunner,
        sample_set_id: &str,
        root_path: &str,
        timing: &WgrTiming,
    ) -> empiroar_wgr::traits::CohortExportRecord {
        runner
            .export_partitioned_loco_offsets(
                &create_test_loco_offsets(),
                sample_set_id,
                root_path,
                &create_test_config(sample_set_id),
                timing,
                &LocalStorageBackend::new(),
                &[],
                &std::collections::HashMap::new(),
                &create_test_export_context(),
            )
            .unwrap()
    }

    #[test]
    fn test_export_writes_no_run_metadata() {
        let temp_dir = TempDir::new().unwrap();
        let root_path = temp_dir.path().to_string_lossy().to_string();

        let record = export(
            &create_test_runner(),
            "pop1",
            &root_path,
            &create_test_timing(123.45),
        );

        assert!(
            !temp_dir.path().join("metadata").exists(),
            "offset export leaves run metadata to the run session"
        );
        assert_eq!(record.sample_set.sample_set_id, "pop1");
        assert_eq!(
            record.sample_set.phenotype_results.len(),
            2,
            "Should have 2 phenotype results (one per phenotype)"
        );
    }

    #[test]
    fn test_export_record_content() {
        let temp_dir = TempDir::new().unwrap();
        let root_path = temp_dir.path().to_string_lossy().to_string();

        let record = export(
            &create_test_runner(),
            "test_pop",
            &root_path,
            &create_test_timing(456.78),
        );

        assert_eq!(record.sample_set.sample_set_id, "test_pop");
        assert_eq!(record.sample_set.output_partition_root, root_path);

        let trait1 = record
            .sample_set
            .phenotype_results
            .iter()
            .find(|pr| pr.phenotype_id == "trait1")
            .expect("Should have result for trait1");
        assert_eq!(
            trait1.offsets_rel_paths.len(),
            3,
            "Should have paths for 3 chromosomes"
        );

        assert_eq!(record.parameters.cv_folds, 5, "cv_folds should be 5");
        assert_eq!(
            record.parameters.variants_per_block, 1000,
            "variants_per_block should be 1000"
        );
        assert_eq!(record.parameters.num_threads, 4, "num_threads should be 4");
        assert_eq!(
            record.inputs.genotype_file_path,
            Some("test_genotypes.parquet".to_string()),
            "genotype_file_path should match"
        );
        assert_eq!(
            record.inputs.phenotype_file_path,
            Some("test_phenotypes.parquet".to_string()),
            "phenotype_file_path should match"
        );
        assert_eq!(
            record.inputs.covariate_file_path,
            Some("test_covariates.parquet".to_string()),
            "covariate_file_path should match"
        );
        assert_eq!(
            record.parameters.covariate_list,
            Some(vec![
                "PC1".to_string(),
                "PC2".to_string(),
                "Age".to_string()
            ]),
            "covariate_list should match"
        );
        assert_eq!(
            record.parameters.n_covariates, 3,
            "n_covariates should be 3"
        );

        for chr in &["chr1", "chr2", "chr3"] {
            let rel_path = trait1
                .offsets_rel_paths
                .get(*chr)
                .unwrap_or_else(|| panic!("Should have path for {}", chr));
            assert!(
                rel_path.starts_with(&format!(
                    "sample_set_id=test_pop/chrom={}/phenotype_id=trait1/",
                    chr
                )),
                "offsets_rel_path for {} should have correct structure: {}",
                chr,
                rel_path
            );
            assert!(
                rel_path.ends_with(".parquet"),
                "offsets_rel_path for {} should end with .parquet: {}",
                chr,
                rel_path
            );
        }

        let chrom_keys: Vec<&String> = trait1.offsets_rel_paths.keys().collect();
        assert_eq!(
            chrom_keys,
            vec![
                &"chr1".to_string(),
                &"chr2".to_string(),
                &"chr3".to_string()
            ],
            "Chromosomes should be in natural sorted order"
        );
    }

    #[test]
    fn test_multiple_sample_sets_isolation() {
        let temp_dir = TempDir::new().unwrap();
        let runner = create_test_runner();
        let root_path = temp_dir.path().to_string_lossy().to_string();

        let first = export(&runner, "ancestry1", &root_path, &create_test_timing(100.0));
        let second = export(&runner, "ancestry2", &root_path, &create_test_timing(200.0));

        assert!(temp_dir.path().join("sample_set_id=ancestry1").exists());
        assert!(temp_dir.path().join("sample_set_id=ancestry2").exists());
        for (record, sample_set_id) in [(&first, "ancestry1"), (&second, "ancestry2")] {
            assert_eq!(record.sample_set.sample_set_id, sample_set_id);
            assert_eq!(record.sample_set.phenotype_results.len(), 2);
            for result in &record.sample_set.phenotype_results {
                assert!(result
                    .offsets_rel_paths
                    .values()
                    .all(|p| p.starts_with(&format!("sample_set_id={sample_set_id}/"))));
            }
        }
    }

    #[test]
    fn test_relative_paths_in_metadata() {
        let temp_dir = TempDir::new().unwrap();
        let root_path = temp_dir.path().to_string_lossy().to_string();

        let record = export(
            &create_test_runner(),
            "pop1",
            &root_path,
            &create_test_timing(123.45),
        );

        let trait1 = record
            .sample_set
            .phenotype_results
            .iter()
            .find(|pr| pr.phenotype_id == "trait1")
            .expect("Should have result for trait1");
        for (chr, rel_path) in &trait1.offsets_rel_paths {
            let parquet_path = temp_dir.path().join(rel_path);
            assert!(
                parquet_path.is_file(),
                "Parquet file for {} should exist at: {}",
                chr,
                parquet_path.display()
            );
        }
    }

    #[test]
    fn test_sequential_processing_order() {
        let temp_dir = TempDir::new().unwrap();
        let loco_offsets = create_test_loco_offsets();
        let runner = create_test_runner();
        let config = create_test_config("pop1");

        let timing = create_test_timing(123.45);
        let storage = LocalStorageBackend::new();
        let root_path = temp_dir.path().to_string_lossy().to_string();

        // Export should succeed without errors (sequential processing is internal)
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

        assert!(result.is_ok(), "Sequential export should succeed");

        // Verify all expected files were created
        let expected_count = 2 * 3; // 2 phenotypes × 3 chromosomes
        let mut actual_count = 0;

        for phenotype in &["trait1", "trait2"] {
            for chr in &["chr1", "chr2", "chr3"] {
                let partition_dir = temp_dir
                    .path()
                    .join("sample_set_id=pop1")
                    .join(format!("chrom={}", chr))
                    .join(format!("phenotype_id={}", phenotype));

                if partition_dir.exists() {
                    let files: Vec<_> = fs::read_dir(&partition_dir)
                        .unwrap()
                        .filter_map(|e| e.ok())
                        .filter(|e| {
                            e.path()
                                .extension()
                                .map(|s| s == "parquet")
                                .unwrap_or(false)
                        })
                        .collect();
                    actual_count += files.len();
                }
            }
        }

        assert_eq!(
            actual_count, expected_count,
            "Should have created exactly {} parquet files",
            expected_count
        );
    }

    #[test]
    fn test_empty_loco_offsets() {
        let temp_dir = TempDir::new().unwrap();
        let loco_offsets = LocoOffsets::empty();
        let runner = create_test_runner();
        let config = create_test_config("pop1");

        let timing = create_test_timing(0.0);
        let storage = LocalStorageBackend::new();
        let root_path = temp_dir.path().to_string_lossy().to_string();

        // Export should succeed even with empty offsets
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

        let record = result.expect("Export should succeed with empty offsets");
        assert!(record.sample_set.phenotype_results.is_empty());

        // No sample_set_id subdirectories should exist
        let sample_set_dir = temp_dir.path().join("sample_set_id=pop1");
        assert!(
            !sample_set_dir.exists(),
            "No sample_set_id directory should exist for empty offsets"
        );
    }
}
