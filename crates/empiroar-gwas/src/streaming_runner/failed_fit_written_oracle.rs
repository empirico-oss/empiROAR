//! Written-Parquet oracle for a default run's failed Firth fit, inside and
//! outside the Fisher ceilings.
//!
//! No production-path test drives a cross-ancestry reprocess failure: no known
//! data makes that Firth fit fail on demand inside the rayon reprocess loop.
//! The oracle starts at the production seam instead. `mark_firth_reprocess_failure`
//! builds the failed row and `finalize_buffered_result` applies the run's
//! default Fisher rules with no `--always-fisher-exact` companion; the row is
//! then written through `StagingResultsRepository` and read back.

use std::fs;
use std::sync::Arc;

use arrow::array::{Array, Float64Array, StringArray};
use arrow::record_batch::RecordBatch;
use empiroar_results::{PartitionConfig, ResultsRepository, StagingResultsRepository};
use empiroar_storage::LocalStorageBackend;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use super::row::{finalize_buffered_result, mark_firth_reprocess_failure};
use crate::entities::{
    AssociationResult, BinaryContingencyTable, GwasError, GwasErrorKind, RegressionType,
    ResultStatus, VariantPhenotypePair,
};
use crate::results_repo::gwas_partitioned_schema;
use crate::run::defaults::{GWAS_FET_MAX_EMCC, GWAS_FET_MAX_MAC};
use crate::vectorized_batch_processor::FisherHeadline;

/// `scipy.stats.fisher_exact([[2, 58], [3, 1937]], alternative="two-sided")[1]`
/// from scipy 1.18.1.
const SCIPY_INSIDE_FISHER_P: f64 = 0.008351278802299944;
const REL_TOLERANCE: f64 = 1e-6;

/// 30 cases and 970 controls. Effective MAC 5 and expected min cell 0.15, so
/// both default ceilings hold.
fn inside_table() -> BinaryContingencyTable {
    BinaryContingencyTable {
        n_alt_cases: 2,
        n_ref_cases: 58,
        n_alt_controls: 3,
        n_ref_controls: 1937,
        n: 1000,
        n_cases: 30,
        n_controls: 970,
        n_alt_alleles: 5,
        n_ref_alleles: 1995,
        min_cell_count: 2,
        n_gt_missing: 0,
    }
}

/// Effective MAC 101, one past the default `--fet-max-mac`.
fn outside_table() -> BinaryContingencyTable {
    BinaryContingencyTable {
        n_alt_cases: 10,
        n_ref_cases: 50,
        n_alt_controls: 91,
        n_ref_controls: 1849,
        n_alt_alleles: 101,
        n_ref_alleles: 1899,
        ..inside_table()
    }
}

/// A scored cross-ancestry target whose forced Firth refit failed, with no
/// companion `fe_p_value`.
fn failed_reprocess_row(sample_set_id: &str, table: BinaryContingencyTable) -> AssociationResult {
    let target = AssociationResult {
        variant_phenotype_pair: VariantPhenotypePair {
            variant_id: "chr1:123:A:G".to_string(),
            phenotype_id: Arc::from("phe1"),
        },
        sample_set_id: Arc::from(sample_set_id),
        chromosome: Arc::from("chr1"),
        position: 123,
        p_value: 0.2,
        score_p_value: Some(0.2),
        firth_p_value: None,
        spa_p_value: None,
        fe_p_value: None,
        error_details: None,
        error_kind: None,
        result_status: ResultStatus::Ok,
        score_beta: Some(0.4),
        firth_beta: None,
        score_odds_ratio: Some(1.5),
        firth_odds_ratio: None,
        contingency_odds_ratio: table.odds_ratio(),
        beta: Some(0.4),
        standard_error: None,
        chi_square: Some(1.6),
        score_statistic: Some(1.3),
        score_variance: Some(1.0),
        regression_type: RegressionType::ScoreTest,
        table,
        forced_firth: Some(true),
        forced_firth_attempted: Some(true),
        genotype_recoded: Some(false),
        reoriented: false,
        fisher_route: None,
        alleles: None,
    };
    let failed =
        mark_firth_reprocess_failure(target, &GwasError::from_kind(GwasErrorKind::FirthReprocess));
    assert!(
        failed.fe_p_value.is_none(),
        "a default run has no companion"
    );
    finalize_buffered_result(failed, FisherHeadline::default())
}

/// Writes `row` alone and reads its one-row partition back.
fn write_and_read(row: &AssociationResult) -> RecordBatch {
    let temp = tempfile::TempDir::new().expect("tempdir");
    let staging = temp.path().join("staging");
    let final_dir = temp.path().join("final");
    fs::create_dir_all(&final_dir).expect("final dir");
    let repo = StagingResultsRepository::<AssociationResult>::new(
        staging.to_str().expect("staging path"),
        "failed-fit-written-oracle",
        final_dir.to_str().expect("final path"),
        Arc::new(LocalStorageBackend::new()),
        PartitionConfig::new(gwas_partitioned_schema()).expect("partition config"),
        1,
    )
    .expect("staging repo");
    repo.store_batch(std::slice::from_ref(row))
        .expect("store row");
    repo.finalize().expect("finalize row");

    let path = final_dir
        .join(format!("sample_set_id={}", row.sample_set_id))
        .join("phenotype_id=phe1")
        .join("chrom=chr1")
        .join("data.parquet");
    let file = fs::File::open(&path)
        .unwrap_or_else(|err| panic!("written parquet missing at {}: {err}", path.display()));
    let batch = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("parquet reader")
        .build()
        .expect("parquet batches")
        .next()
        .expect("one batch")
        .expect("batch");
    assert_eq!(batch.num_rows(), 1);
    batch
}

fn string_at<'a>(batch: &'a RecordBatch, name: &str) -> &'a str {
    batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("column {name}"))
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap_or_else(|| panic!("{name} is not utf8"))
        .value(0)
}

fn f64_column<'a>(batch: &'a RecordBatch, name: &str) -> &'a Float64Array {
    batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("column {name}"))
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap_or_else(|| panic!("{name} is not f64"))
}

#[test]
fn the_oracle_uses_the_default_ceilings() {
    assert_eq!(
        FisherHeadline::default().sparse_ceilings_for_test(),
        (GWAS_FET_MAX_MAC, GWAS_FET_MAX_EMCC)
    );
}

/// Inside both ceilings the failed fit is relabelled `FisherExact` with
/// Fisher's exact computed for the row. The Firth failure kind stays, so the
/// written headline is null and the Fisher p is in `fe_p_value`.
#[test]
fn a_default_failed_firth_fit_inside_the_ceilings_writes_fisher_in_fe_p_value() {
    let batch = write_and_read(&failed_reprocess_row("inside", inside_table()));

    assert_eq!(
        string_at(&batch, "regression_type"),
        RegressionType::FisherExact.label()
    );
    assert_eq!(string_at(&batch, "error_kind"), "firth_reprocess");
    assert!(f64_column(&batch, "p_value").is_null(0));
    let fe_p_value = f64_column(&batch, "fe_p_value");
    assert!(!fe_p_value.is_null(0), "fe_p_value must be written");
    let written = fe_p_value.value(0);
    assert!(
        ((written - SCIPY_INSIDE_FISHER_P) / SCIPY_INSIDE_FISHER_P).abs() < REL_TOLERANCE,
        "written fe_p_value {written} vs scipy {SCIPY_INSIDE_FISHER_P}"
    );
}

/// Outside a ceiling the failed fit keeps its own test, and no Fisher p is
/// computed.
#[test]
fn a_default_failed_firth_fit_outside_the_ceilings_writes_no_fisher() {
    let batch = write_and_read(&failed_reprocess_row("outside", outside_table()));

    assert_eq!(
        string_at(&batch, "regression_type"),
        RegressionType::FirthRegression.label()
    );
    assert_eq!(string_at(&batch, "error_kind"), "firth_reprocess");
    assert!(f64_column(&batch, "p_value").is_null(0));
    assert!(f64_column(&batch, "fe_p_value").is_null(0));
}
