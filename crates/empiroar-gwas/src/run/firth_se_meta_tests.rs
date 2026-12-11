//! A new inline run stores the LRT width on every converged Firth row. Inline
//! meta pools that stored width, and replaying the same GWAS output pools the
//! same value.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use arrow::array::{AsArray, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Float64Type};
use empiroar_runtime::run_metadata::RunId;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use super::execute_gwas_analysis;
use crate::meta::aggregator::InverseVarianceFE;
use crate::meta::replay_driver::MetaReplayDriver;
use crate::meta::result_record::MetaResult;
use crate::meta::sink::{MetaSink, MinCohortFilter};
use crate::meta::ParquetGwasResultsSource;
use crate::results_repo::ResultsRepository;
use crate::test_support::case_count_gate_fixture;

const COHORTS: [&str; 2] = ["EUR", "AFR"];

/// One GWAS row: the stored SE, beta, and chi-square of a Firth fit.
struct GwasRow {
    se: f64,
    beta: f64,
    chi_square: f64,
}

struct InlineRun {
    gwas_root: PathBuf,
    /// Per variant, the Firth rows of every cohort.
    gwas: BTreeMap<String, Vec<GwasRow>>,
    meta_se: BTreeMap<String, f64>,
    meta_sidecar: serde_json::Value,
}

fn data_parquet_paths(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                out.push(path);
            }
        }
    }
    out
}

fn read_batches(path: &Path) -> Vec<RecordBatch> {
    ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path).unwrap())
        .unwrap()
        .build()
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

fn f64_column(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let column = cast(batch.column_by_name(name).unwrap(), &DataType::Float64).unwrap();
    column.as_primitive::<Float64Type>().iter().collect()
}

fn str_column(batch: &RecordBatch, name: &str) -> Vec<String> {
    let column = batch.column_by_name(name).unwrap();
    column
        .as_string::<i32>()
        .iter()
        .map(|value| value.unwrap_or("").to_string())
        .collect()
}

fn firth_gwas_rows(root: &Path) -> BTreeMap<String, Vec<GwasRow>> {
    let mut out: BTreeMap<String, Vec<GwasRow>> = BTreeMap::new();
    for batch in data_parquet_paths(root)
        .iter()
        .flat_map(|p| read_batches(p))
    {
        let variants = str_column(&batch, "genetic_entity_id");
        let types = str_column(&batch, "regression_type");
        let se = f64_column(&batch, "standard_error");
        let beta = f64_column(&batch, "beta");
        let chi = f64_column(&batch, "chi_square");
        for i in 0..batch.num_rows() {
            if types[i] != "FirthRegression" {
                continue;
            }
            out.entry(variants[i].clone()).or_default().push(GwasRow {
                se: se[i].expect("a Firth row stores an SE"),
                beta: beta[i].expect("a Firth row stores a beta"),
                chi_square: chi[i].expect("a Firth row stores chi-square"),
            });
        }
    }
    out
}

fn meta_se(root: &Path) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for batch in data_parquet_paths(root)
        .iter()
        .flat_map(|p| read_batches(p))
    {
        let variants = str_column(&batch, "genetic_entity_id");
        for (variant, se) in variants.into_iter().zip(f64_column(&batch, "meta_se")) {
            out.insert(variant, se.unwrap());
        }
    }
    out
}

/// Every row is a Firth fit (`firth_threshold = 1`) in both cohorts.
fn run_inline(dir: &Path) -> InlineRun {
    let run_id = "firth-se-lrt";
    let meta_dir = dir.join("meta");
    let mut config = case_count_gate_fixture(dir);
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec!["common".to_string()]));
    config.firth_threshold = 1.0;
    config.meta_output_dir = Some(meta_dir.display().to_string());
    config.meta_method = crate::meta::IVW_FE_METHOD_DESCRIPTOR.method_id.to_string();
    config.meta_min_cohorts = 2;
    // The claim is which SE was pooled. The 40-sample cohorts cannot pass
    // the production MAC default.
    config.meta_cohort_admission = crate::meta::CohortAdmission::OFF;
    config.annotations.run_id = Some(RunId::parse(&run_id).unwrap());
    execute_gwas_analysis(config.clone()).expect("inline meta run");

    let gwas_root = PathBuf::from(&config.output_path);
    let sidecar = meta_dir
        .join("metadata")
        .join(format!("meta_ivw_fe__{run_id}.jsonl"));
    InlineRun {
        gwas: firth_gwas_rows(&gwas_root),
        meta_se: meta_se(&meta_dir),
        meta_sidecar: serde_json::from_slice(&std::fs::read(sidecar).unwrap()).unwrap(),
        gwas_root,
    }
}

struct RecordingRepo(Mutex<Vec<MetaResult>>);

impl ResultsRepository<MetaResult> for RecordingRepo {
    fn store_batch(&self, results: &[MetaResult]) -> Result<(), Box<dyn std::error::Error>> {
        self.0.lock().unwrap().extend_from_slice(results);
        Ok(())
    }
    fn finalize(&self) -> Result<(), Box<dyn std::error::Error>> {
        Ok(())
    }
}

fn replay_meta_se(gwas_root: &Path) -> BTreeMap<String, f64> {
    let storage: Arc<dyn empiroar_storage::StorageBackend> =
        Arc::new(empiroar_storage::LocalStorageBackend::new());
    let source = ParquetGwasResultsSource::discover(gwas_root.to_str().unwrap(), storage, None)
        .expect("discover the inline run's GWAS output");
    let resolver = source.resolver().clone();
    let repo = Arc::new(RecordingRepo(Mutex::new(Vec::new())));
    let sink = MetaSink::new(
        Arc::new(InverseVarianceFE::new(resolver.clone())),
        resolver,
        MinCohortFilter {
            min_cohorts: 2,
            require_all_cohorts: false,
            n_cohorts: COHORTS.len(),
        },
        repo.clone(),
        crate::meta::regression_allowlist::RegressionAllowlist::ALL,
    )
    .with_min_cohort_mcc(0);
    let outcome = MetaReplayDriver::new(source, sink).run();
    assert!(
        outcome.error_message.is_none(),
        "{:?}",
        outcome.error_message
    );
    let rows = repo.0.lock().unwrap();
    rows.iter()
        .map(|row| (row.variant_id.to_string(), f64::from(row.meta_se)))
        .collect()
}

fn assert_close(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= 1e-5 * expected,
        "{what}: actual {actual} expected {expected}"
    );
}

/// The pooled SE is IVW over the SEs the GWAS file stores, and a replay of
/// that file pools the same value.
fn assert_meta_pools_the_stored_se(run: &InlineRun) {
    let pooled: Vec<_> = run
        .gwas
        .iter()
        .filter(|(_, rows)| rows.len() == COHORTS.len())
        .collect();
    assert!(
        !pooled.is_empty(),
        "no variant has a Firth row in both cohorts"
    );
    let replay = replay_meta_se(&run.gwas_root);
    for (variant, rows) in pooled {
        let expected = rows
            .iter()
            .map(|row| row.se.powi(-2))
            .sum::<f64>()
            .powf(-0.5);
        let inline = run.meta_se[variant];
        assert_close(inline, expected, variant);
        assert_eq!(
            inline.to_bits(),
            replay[variant].to_bits(),
            "{variant}: inline and replay meta_se diverge"
        );
    }
}

fn counter(run: &InlineRun, name: &str) -> u64 {
    run.meta_sidecar["analysis_specific"][name]
        .as_u64()
        .unwrap_or_else(|| panic!("{name} missing from {}", run.meta_sidecar))
}

#[test]
fn inline_meta_pools_the_lrt_se() {
    let temp = tempfile::tempdir().unwrap();
    let run = run_inline(temp.path());
    assert_meta_pools_the_stored_se(&run);
    for row in run.gwas.values().flatten() {
        assert_close(
            row.se,
            row.beta.abs() / row.chi_square.sqrt(),
            "an lrt GWAS row stores the LRT SE",
        );
    }
    assert_eq!(
        run.meta_sidecar["analysis_specific"]["firth_se_policy"],
        "lrt_recomputed"
    );
    assert!(counter(&run, "n_firth_se_recomputed") > 0);
    assert_eq!(counter(&run, "n_firth_se_stored_wald"), 0);
}
