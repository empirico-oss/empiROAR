use arrow::array::Array;
use empiroar_gwas::entities::{
    AssociationResult, BinaryContingencyTable, RegressionType, ResultStatus, VariantPhenotypePair,
};
use empiroar_results::{PartitionConfig, ResultsRepository, StagingResultsRepository};
use empiroar_storage::LocalStorageBackend;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::fs;
use std::sync::Arc;
use tempfile::TempDir;

const TEST_COMPACTION_WORKERS: usize = 4;

fn make_partition_config() -> PartitionConfig {
    // The canonical GWAS table: partition columns and in-file schema declared
    // together by the record type.
    PartitionConfig::new(empiroar_gwas::results_repo::gwas_partitioned_schema()).unwrap()
}

fn create_test_result(
    variant_id: &str,
    phenotype_id: &str,
    sample_set_id: &str,
    chromosome: &str,
) -> AssociationResult {
    AssociationResult {
        variant_phenotype_pair: VariantPhenotypePair {
            variant_id: variant_id.to_string(),
            phenotype_id: Arc::from(phenotype_id),
        },
        sample_set_id: Arc::from(sample_set_id),
        chromosome: Arc::from(chromosome),
        position: 12345,
        p_value: 0.001,
        score_p_value: Some(0.001),
        firth_p_value: None,
        spa_p_value: None,
        fe_p_value: None,
        error_details: None,
        error_kind: None,
        result_status: ResultStatus::Ok,
        score_beta: Some(0.5_f32),
        firth_beta: None,
        score_odds_ratio: Some(1.5_f32),
        firth_odds_ratio: None,
        contingency_odds_ratio: None,
        beta: Some(0.5_f32),
        standard_error: Some(0.1_f32),
        chi_square: Some(10.0),
        score_statistic: Some(3.16),
        score_variance: Some(1.0),
        regression_type: RegressionType::ScoreTest,
        table: BinaryContingencyTable {
            n_alt_cases: 10,
            n_alt_controls: 20,
            n_ref_cases: 30,
            n_ref_controls: 40,
            n: 100,
            n_cases: 20,
            n_controls: 80,
            n_alt_alleles: 30,
            n_ref_alleles: 70,
            min_cell_count: 10,
            n_gt_missing: 0,
        },
        forced_firth: None,
        forced_firth_attempted: None,
        genotype_recoded: None,
        reoriented: false,
        fisher_route: None,
        alleles: None,
    }
}

/// `store_batch` returns when the write is queued, not when the parquet is
/// readable. Mid-run compaction that races the writer could open a 0-byte
/// `.parquet` (`EOF("Parquet file too small")`); the writer publishes by
/// rename, but compaction of an empty directory is still a no-op, so tests
/// that assert on recompaction wait for the file to land first.
fn wait_for_staged_files(repo: &StagingResultsRepository<AssociationResult>, expected: u64) {
    for _ in 0..200 {
        if repo.finalize_profile().staged_files_written >= expected {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!(
        "background writer did not complete {} staged file(s) within 2s (saw {})",
        expected,
        repo.finalize_profile().staged_files_written
    );
}

fn count_partition_rows(final_dir: &std::path::Path, partition_key: &str) -> usize {
    let path = final_dir.join(partition_key).join("data.parquet");
    assert!(
        path.exists(),
        "expected compacted file at {}",
        path.display()
    );
    let file = fs::File::open(&path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    reader.map(|batch| batch.unwrap().num_rows()).sum()
}

/// AssociationResult rows stage, compact, and land as one data.parquet per
/// (sample set, phenotype, chromosome) partition with the canonical schema.
#[test]
fn association_results_stage_and_compact_end_to_end() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    fs::create_dir_all(&final_dir).unwrap();

    let storage = Arc::new(LocalStorageBackend::new());
    let repo = StagingResultsRepository::<AssociationResult>::new(
        staging_dir.to_str().unwrap(),
        "test-run",
        final_dir.to_str().unwrap(),
        storage,
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
    )
    .unwrap();

    repo.store_batch(&[
        create_test_result("chr1:100:A:G", "pheno1", "eur", "chr1"),
        create_test_result("chr2:100:A:G", "pheno1", "eur", "chr2"),
        create_test_result("chr1:100:A:G", "pheno2", "eur", "chr1"),
    ])
    .unwrap();
    repo.finalize().unwrap();

    assert_eq!(repo.get_compacted_file_count(), 3);
    for key in [
        "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1",
        "sample_set_id=eur/phenotype_id=pheno1/chrom=chr2",
        "sample_set_id=eur/phenotype_id=pheno2/chrom=chr1",
    ] {
        assert_eq!(count_partition_rows(&final_dir, key), 1);
    }
}

/// The partition the re-compaction test publishes twice before finalize.
const PARTITION: &str = "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1";

#[test]
fn recompaction_merges_with_existing_final() {
    let temp_dir = TempDir::new().unwrap();
    let staging_dir = temp_dir.path().join("staging");
    let final_dir = temp_dir.path().join("final");
    fs::create_dir_all(&final_dir).unwrap();

    let storage = Arc::new(LocalStorageBackend::new());
    let repo = StagingResultsRepository::<AssociationResult>::new(
        staging_dir.to_str().unwrap(),
        "test-run",
        final_dir.to_str().unwrap(),
        storage,
        make_partition_config(),
        TEST_COMPACTION_WORKERS,
    )
    .unwrap();

    repo.store_batch(&[create_test_result("chr1:100:A:G", "pheno1", "eur", "chr1")])
        .unwrap();
    wait_for_staged_files(&repo, 1);
    repo.on_partition_complete(PARTITION).unwrap();
    repo.wait_for_compactions();

    repo.store_batch(&[create_test_result("chr1:200:C:T", "pheno1", "eur", "chr1")])
        .unwrap();
    wait_for_staged_files(&repo, 2);
    repo.on_partition_complete(PARTITION).unwrap();
    repo.wait_for_compactions();

    repo.store_batch(&[create_test_result("chr1:300:G:A", "pheno1", "eur", "chr1")])
        .unwrap();
    repo.finalize().unwrap();

    assert_eq!(
        count_partition_rows(
            &final_dir,
            "sample_set_id=eur/phenotype_id=pheno1/chrom=chr1"
        ),
        3
    );
}

/// A subset of the GWAS physical schema writes exactly those columns. The
/// partition columns stay in the path; they are not file columns.
#[test]
fn a_subset_gwas_table_writes_only_its_columns() {
    use arrow::datatypes::{DataType, Field, Schema};
    use empiroar_parquet::PartitionedSchema;
    use empiroar_storage::partition_columns;

    let temp_dir = TempDir::new().unwrap();
    let final_dir = temp_dir.path().join("final");
    fs::create_dir_all(&final_dir).unwrap();

    let logical = Arc::new(Schema::new(vec![
        Field::new("genetic_entity_id", DataType::Utf8, false),
        Field::new(partition_columns::PHENOTYPE_ID, DataType::Utf8, false),
        Field::new(partition_columns::SAMPLE_SET_ID, DataType::Utf8, false),
        Field::new(partition_columns::CHROM, DataType::Utf8, false),
        Field::new("position", DataType::UInt32, false),
        Field::new("p_value", DataType::Float64, true),
    ]));
    let table = PartitionedSchema::from_logical(logical, partition_columns::GWAS_PARTITION_COLUMNS)
        .unwrap();
    let config = PartitionConfig::new(table).unwrap();

    let storage = Arc::new(LocalStorageBackend::new());
    let repo = StagingResultsRepository::<AssociationResult>::new(
        temp_dir.path().join("staging").to_str().unwrap(),
        "subset-gwas",
        final_dir.to_str().unwrap(),
        storage,
        config,
        TEST_COMPACTION_WORKERS,
    )
    .expect("AssociationResult opts into an ordered subset");

    repo.store_batch(&[create_test_result("chr1:100:A:G", "pheno1", "eur", "chr1")])
        .unwrap();
    repo.finalize().unwrap();

    let path = final_dir
        .join("sample_set_id=eur/phenotype_id=pheno1/chrom=chr1")
        .join("data.parquet");
    let file = fs::File::open(&path).unwrap();
    let mut reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let batch = reader.next().unwrap().unwrap();
    let produced = batch.schema();
    let names: Vec<&str> = produced
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .collect();
    assert_eq!(names, ["genetic_entity_id", "position", "p_value"]);
    let p_value = batch
        .column_by_name("p_value")
        .unwrap()
        .as_any()
        .downcast_ref::<arrow::array::Float64Array>()
        .unwrap();
    assert!(!p_value.is_null(0));
    assert_eq!(p_value.value(0), 0.001);
    assert!(reader.next().is_none());
}
