//! Written Fisher p for the field-oracle `gt_missing_cases` 2x2, against scipy.
//!
//! The table is `(n_alt_cases, n_ref_cases, n_alt_controls, n_ref_controls) =
//! (30, 8, 27, 33)`. PLINK 1.9 printed `0.001448` for that site. This test does
//! not use that printout. The comparison value is scipy's two-sided
//! `fisher_exact([[30, 8], [27, 33]])[1]`.
//!
//! `execute_gwas_analysis` needs a genotype dataset, phenotype parquet, and the
//! runner's private sample-filter wiring. An integration test cannot name
//! `VariantSelection`, so it cannot call
//! `process_binary_with_ancestry_null_model`. The public entry that still
//! reaches the writer is `VectorizedBatchProcessor::process_batches_concurrent`:
//! with `FeScoreRowMode::Always` and no precomputed null model it builds a
//! Fisher-only bundle and calls `emit_fisher_exact_result`. That seam stores
//! `fast_fisher_exact_p_value(n_alt_cases, n_ref_cases, n_alt_controls,
//! n_ref_controls)` in both `p_value` and `fe_p_value`
//! (`vectorized_batch_processor/fisher_exact.rs:16-21` and `:37-41`). The
//! `FisherFallbackNoNullModelAvailable` tag describes the terminal Fisher
//! test (the companion never writes a headline), so the Parquet `p_value`
//! column is null and the written Fisher p is read from `fe_p_value`.
//! The row is then written through `StagingResultsRepository` and read back.

use std::fs;
use std::sync::Arc;

use arrow::array::{Array, Float64Array, StringArray, UInt32Array};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_gwas::entities::{GwasErrorKind, GwasErrorLedger};
use empiroar_gwas::results_repo::gwas_partitioned_schema;
use empiroar_gwas::{
    AssociationResult, FeScoreRowMode, RegressionType, ResultStatus, VectorizedBatchConfig,
    VectorizedBatchProcessorBuilder,
};
use empiroar_results::{PartitionConfig, ResultsRepository, StagingResultsRepository};
use empiroar_storage::LocalStorageBackend;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

/// scipy.stats.fisher_exact([[30, 8], [27, 33]], alternative="two-sided")[1]
/// from scipy 1.13.1 (`python3 -c "from scipy.stats import fisher_exact; ..."`).
const SCIPY_TWO_SIDED_FISHER_P: f64 = 0.0014483544989520188;
const REL_TOLERANCE: f64 = 1e-6;

const N_ALT_CASES: u32 = 30;
const N_REF_CASES: u32 = 8;
const N_ALT_CONTROLS: u32 = 27;
const N_REF_CONTROLS: u32 = 33;

const N_CASES: u32 = (N_ALT_CASES + N_REF_CASES) / 2;
const N_CONTROLS: u32 = (N_ALT_CONTROLS + N_REF_CONTROLS) / 2;
const N_SAMPLES: u32 = N_CASES + N_CONTROLS;

fn gt_missing_cases_genotype() -> ETXRoaringGenotype {
    // Allele counts, not sample counts: each case contributes two alleles.
    // 11 alternate homozygotes and 8 heterozygotes give 30 alt / 8 ref.
    // 6 alternate homozygotes and 15 heterozygotes give 27 alt / 33 ref.
    let mut genotype = ETXRoaringGenotype::new("chr1:7:G:T".to_string());
    for index in 0..11 {
        genotype.encoded_homs.add(index);
    }
    for index in 11..19 {
        genotype.hets.add(index);
    }
    let control_start = N_CASES;
    for index in control_start..control_start + 6 {
        genotype.encoded_homs.add(index);
    }
    for index in control_start + 6..control_start + 21 {
        genotype.hets.add(index);
    }
    genotype
}

fn written_fisher_row() -> AssociationResult {
    let sample_ids: Vec<String> = (0..N_SAMPLES).map(|index| format!("s{index}")).collect();
    let mut config = VectorizedBatchConfig::default();
    config.fe_score_row_mode = FeScoreRowMode::Always;
    config.min_effective_mac_filter = None;
    config.max_effective_mac_filter = None;
    let recorder: Arc<dyn empiroar_runtime::run_errors::ErrorRecorder<_, _, _>> =
        Arc::new(GwasErrorLedger::new(None));
    let processor = VectorizedBatchProcessorBuilder::new(
        sample_ids,
        config,
        recorder,
        DatasetGenotypeCoding::STANDARD,
    )
    .build()
    .expect("processor");

    let mut cases = croaring::Bitmap::new();
    for index in 0..N_CASES {
        cases.add(index);
    }
    let phenotype = PhenotypeBitmap {
        id: "gt_missing_cases".to_string(),
        cases,
        missing: croaring::Bitmap::new(),
    };
    let rows = processor
        .process_batches_concurrent(vec![vec![gt_missing_cases_genotype()]], &[phenotype])
        .expect("fisher row");
    assert_eq!(
        rows.len(),
        1,
        "the public processor must emit one Fisher row"
    );
    rows.into_iter().next().expect("row")
}

fn write_and_read_p_value(row: &AssociationResult) -> f64 {
    let temp = tempfile::TempDir::new().expect("tempdir");
    let staging = temp.path().join("staging");
    let final_dir = temp.path().join("final");
    fs::create_dir_all(&final_dir).expect("final dir");
    let repo = StagingResultsRepository::<AssociationResult>::new(
        staging.to_str().expect("staging path"),
        "fisher-written-oracle",
        final_dir.to_str().expect("final path"),
        Arc::new(LocalStorageBackend::new()),
        PartitionConfig::new(gwas_partitioned_schema()).expect("partition config"),
        1,
    )
    .expect("staging repo");
    repo.store_batch(std::slice::from_ref(row))
        .expect("store fisher row");
    repo.finalize().expect("finalize fisher row");

    let path = final_dir
        .join("sample_set_id=all_samples")
        .join("phenotype_id=gt_missing_cases")
        .join("chrom=chr1")
        .join("data.parquet");
    let file = fs::File::open(&path).unwrap_or_else(|err| {
        panic!(
            "written Fisher parquet missing at {}: {err}",
            path.display()
        )
    });
    let batch = ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("parquet reader")
        .build()
        .expect("parquet batches")
        .next()
        .expect("one batch")
        .expect("batch");
    assert_eq!(batch.num_rows(), 1);

    let column = |name: &str| {
        batch
            .column_by_name(name)
            .unwrap_or_else(|| panic!("column {name}"))
    };
    let u32_at = |name: &str| {
        column(name)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap_or_else(|| panic!("{name} is not u32"))
            .value(0)
    };
    assert_eq!(u32_at("n_alt_cases"), N_ALT_CASES);
    assert_eq!(u32_at("n_ref_cases"), N_REF_CASES);
    assert_eq!(u32_at("n_alt_controls"), N_ALT_CONTROLS);
    assert_eq!(u32_at("n_ref_controls"), N_REF_CONTROLS);
    let regression_type = column("regression_type")
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("regression_type")
        .value(0);
    assert_eq!(regression_type, RegressionType::FisherExact.label());

    let p_value = column("p_value")
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("p_value");
    assert!(
        p_value.is_null(0),
        "a companion-only Fisher row writes no headline"
    );
    let fe_p_value = column("fe_p_value")
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("fe_p_value");
    assert!(
        !fe_p_value.is_null(0),
        "written fe_p_value must not be null"
    );
    fe_p_value.value(0)
}

#[test]
fn written_gt_missing_cases_fisher_p_matches_scipy() {
    let row = written_fisher_row();
    assert_eq!(
        (
            row.table.n_alt_cases,
            row.table.n_ref_cases,
            row.table.n_alt_controls,
            row.table.n_ref_controls,
        ),
        (N_ALT_CASES, N_REF_CASES, N_ALT_CONTROLS, N_REF_CONTROLS),
        "public processor did not emit the gt_missing_cases 2x2"
    );
    assert_eq!(row.regression_type, RegressionType::FisherExact);
    assert_eq!(
        row.error_kind,
        Some(GwasErrorKind::FisherFallbackNoNullModelAvailable),
        "Always-mode null-miss is the public Fisher writer this test can reach"
    );
    // The companion never writes a headline: the emitted p is null and the
    // row is Failed, while both in-memory fields still hold the kernel p.
    assert_eq!(row.result_status, ResultStatus::Failed);
    assert_eq!(
        row.fe_p_value.map(f64::to_bits),
        Some(row.p_value.to_bits()),
        "the writer stores the kernel p in both headline fields"
    );

    let written = write_and_read_p_value(&row);
    assert_eq!(
        written.to_bits(),
        row.p_value.to_bits(),
        "Parquet p_value must be the row headline the Fisher seam stored"
    );

    let scale = written
        .abs()
        .max(SCIPY_TWO_SIDED_FISHER_P.abs())
        .max(1e-300);
    let relative = (written - SCIPY_TWO_SIDED_FISHER_P).abs() / scale;
    assert!(
        relative <= REL_TOLERANCE,
        "written Fisher p {written:.16e} vs scipy {SCIPY_TWO_SIDED_FISHER_P:.16e} \
         (relative {relative:.3e}, tolerance {REL_TOLERANCE:.1e}); \
         PLINK printed 0.001448 and is not the oracle"
    );
}
