//! A real binary GWAS with SPA on and Firth off, then `gwas-filter` over the
//! tree it wrote.
//!
//! The cohort is 2,000 cases in 20,000 samples. `chr1:1000:A:G` has 400 of its
//! 500 ALT homozygotes and 1,124 of its 6,000 heterozygotes among the cases:
//! score chi-square ~3,000 at SPA separation ratio ~0.26, with both
//! saddlepoint tails below the smallest positive f64. The GWAS row must be
//! SPA with p at the 1e-308 floor and `neg_log10_p_value` past 308, and
//! `--p-threshold 0.05` must keep that row unchanged.
//!
//! The covariate makes this a different null fit from the intercept-only
//! fixture in `score_path_route`, so its reference `-log10 p` does not apply.

use std::fs;
use std::path::{Path, PathBuf};

use arrow::array::{Array, AsArray, Float64Array};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_gwas::binary_correction::BinaryCorrection;
use empiroar_gwas::run::{execute_gwas_analysis, GwasConfig};
use empiroar_gwas::{z_threshold_from_pvalue, FeScoreRowMode, GwasOutputSchema, PhenotypePlan};
use empiroar_gwas_filter::{run_filter, FilterPlan, FilterReportInputs};
use empiroar_runtime::parameter_report::ParameterSource;
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::WriteMode;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use polars::prelude::{df, DataFrame, ParquetWriter};

const N_SAMPLES: u32 = 20_000;
const N_CASES: u32 = 2_000;
const EXTREME: &str = "chr1:1000:A:G";
const P_THRESHOLD: f64 = 0.05;
const P_FLOOR: f64 = 1e-308;

fn sample_ids() -> Vec<String> {
    (0..N_SAMPLES).map(|i| format!("s{i}")).collect()
}

fn extreme_variant() -> ETXRoaringGenotype {
    let mut variant = ETXRoaringGenotype::new(EXTREME.to_string());
    variant.encoded_homs.add_range(0..400);
    variant.encoded_homs.add_range(N_CASES..N_CASES + 100);
    variant.hets.add_range(400..1_524);
    variant.hets.add_range(N_CASES + 100..N_CASES + 4_976);
    variant
}

fn write_parquet(path: &Path, mut frame: DataFrame) {
    ParquetWriter::new(fs::File::create(path).unwrap())
        .finish(&mut frame)
        .unwrap();
}

/// Genotypes, phenotype, and a covariate unrelated to case status.
fn write_inputs(work: &Path) {
    ParquetGenotypeRepository::build_dataset(&[extreme_variant()], sample_ids())
        .output_path(work.join("geno").to_str().unwrap())
        .description("extreme SPA tail")
        .build()
        .unwrap();
    let bt: Vec<i32> = (0..N_SAMPLES).map(|i| i32::from(i < N_CASES)).collect();
    let c1: Vec<f64> = (0..N_SAMPLES)
        .map(|i| ((i * 37) % 101) as f64 / 100.0)
        .collect();
    write_parquet(
        &work.join("pheno.parquet"),
        df!("person_id" => sample_ids(), "bt" => bt).unwrap(),
    );
    write_parquet(
        &work.join("covar.parquet"),
        df!("person_id" => sample_ids(), "c1" => c1).unwrap(),
    );
}

fn path(work: &Path, name: &str) -> String {
    work.join(name).to_str().unwrap().to_string()
}

fn gwas_config(work: &Path) -> GwasConfig {
    GwasConfig {
        genetic_data_path: path(work, "geno"),
        phenotype_data_path: path(work, "pheno.parquet"),
        covariate_data_path: Some(path(work, "covar.parquet")),
        output_path: path(work, "gwas"),
        num_threads: 1,
        phenotype_plan: PhenotypePlan::from_requested(Some(vec!["bt".to_string()])),
        block_size: 64,
        phenotype_slicing: empiroar_gwas::run::PhenotypeSlicing::OnePass,
        prefetch_depth: 0,
        prefetch_read_concurrency: 0,
        common_carrier_threshold: 1000,
        variant_list: None,
        variant_list_sources: Vec::new(),
        loco_root_config: empiroar_gwas::loco_offset_repo::LocoRootConfig::default(),
        firth_threshold: 0.0,
        firth_sparse_mac_threshold: 50,
        sample_set_config_file: None,
        cli_sample_sets: Vec::new(),
        min_cell_count_threshold: 25,
        chromosomes: vec!["chr1".to_string()],
        regional_analyses: Vec::new(),
        covariate_list: Some(vec!["c1".to_string()]),
        trait_type: Some("binary".to_string()),
        write_mode: WriteMode::Overwrite,
        annotations: RunAnnotations::default(),
        working_dir: path(work, "staging"),
        consistent_test_type_across_sample_sets: false,
        consistent_test_type_mcc_threshold: 5,
        consistent_test_type_mac_threshold: 100,
        consistent_test_type_p_threshold: 0.0,
        consistent_test_type_trigger_mcc: 25,
        fe_score_row_mode: FeScoreRowMode::Off,
        binary_correction: BinaryCorrection::Spa,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        allow_missing_loco_offsets: false,
        spa_pthresh: P_THRESHOLD,
        spa_z_threshold: z_threshold_from_pvalue(P_THRESHOLD),
        fet_max_mac: 0,
        fet_max_emcc: 0.0,
        min_effective_mac_filter: None,
        max_effective_mac_filter: None,
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        sample_id_column: "person_id".to_string(),
        variant_qc_cli_policy: empiroar_gwas::run::VariantQcCliPolicy::default(),
        num_compaction_workers: None,
        meta_output_dir: None,
        meta_method: String::new(),
        meta_min_cohorts: 0,
        meta_min_cohort_mcc: 5,
        meta_cohort_admission: empiroar_gwas::meta::CohortAdmission::new(0, 100),
        meta_regression_types: empiroar_gwas::meta::RegressionAllowlist::DEFAULT,
        meta_require_all_cohorts: false,
        meta_compaction_workers: 1,
        conditioning_covariates: Vec::new(),
        return_results_in_memory: false,
        output_schema: GwasOutputSchema::all(),
        case_count_gate: empiroar_core::phenotype::CaseCountGate::off(),
        quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(
        ),
    }
}

fn filter(input: &Path, output: &Path) {
    let plan = FilterPlan::validate(
        input.to_str().unwrap(),
        output.to_str().unwrap(),
        P_THRESHOLD,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let inputs = FilterReportInputs {
        partition_by: Some(plan.partition_by().join(",")),
        ..FilterReportInputs::default()
    };
    run_filter(
        &plan,
        RunAnnotations::default(),
        WriteMode::Overwrite,
        1,
        &Default::default(),
        ParameterSource::Cli,
        &inputs,
    )
    .unwrap();
}

fn result_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).unwrap() {
            let entry = entry.unwrap().path();
            if entry.is_dir() && entry.file_name().is_some_and(|name| name != "metadata") {
                pending.push(entry);
            } else if entry.extension().is_some_and(|ext| ext == "parquet") {
                files.push(entry);
            }
        }
    }
    files
}

#[derive(Debug, Clone, PartialEq)]
struct Row {
    id: String,
    regression_type: String,
    p_value: Option<f64>,
    neg_log10_p_value: Option<f64>,
}

fn f64_at(column: &Float64Array, i: usize) -> Option<f64> {
    column.is_valid(i).then(|| column.value(i))
}

/// Every result row under `root`.
fn rows(root: &Path) -> Vec<Row> {
    let mut rows = Vec::new();
    for file in result_files(root) {
        let reader = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(file).unwrap())
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let batch = batch.unwrap();
            let string = |name: &str| batch.column_by_name(name).unwrap().as_string::<i32>();
            let float = |name: &str| {
                batch
                    .column_by_name(name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap()
            };
            let (ids, regression_types) = (string("genetic_entity_id"), string("regression_type"));
            let (p, neg_log10_p) = (float("p_value"), float("neg_log10_p_value"));
            for i in 0..batch.num_rows() {
                rows.push(Row {
                    id: ids.value(i).to_string(),
                    regression_type: regression_types.value(i).to_string(),
                    p_value: f64_at(p, i),
                    neg_log10_p_value: f64_at(neg_log10_p, i),
                });
            }
        }
    }
    rows
}

fn extreme_row(rows: &[Row], tree: &str) -> Row {
    let matching: Vec<&Row> = rows.iter().filter(|row| row.id == EXTREME).collect();
    assert_eq!(matching.len(), 1, "{tree} {EXTREME} rows: {rows:?}");
    matching[0].clone()
}

#[test]
fn gwas_filter_keeps_an_spa_row_whose_tail_is_below_double_range() {
    let tmp = tempfile::tempdir().unwrap();
    write_inputs(tmp.path());
    execute_gwas_analysis(gwas_config(tmp.path())).unwrap();
    let gwas = extreme_row(&rows(&tmp.path().join("gwas")), "GWAS");
    assert_eq!(gwas.regression_type, "SPA", "{gwas:?}");
    assert_eq!(gwas.p_value, Some(P_FLOOR), "{gwas:?}");
    let neg_log10_p = gwas
        .neg_log10_p_value
        .expect("neg_log10_p_value is written");
    assert!(neg_log10_p > 308.0, "{gwas:?}");

    filter(&tmp.path().join("gwas"), &tmp.path().join("filtered"));

    let kept = extreme_row(&rows(&tmp.path().join("filtered")), "filtered");
    assert_eq!(kept, gwas);
}
