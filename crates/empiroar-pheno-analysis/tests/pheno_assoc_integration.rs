//! Integration test: synthetic predictor + response + covariate parquet trio.
//!
//! Verifies signal recovery (regression beta + partial correlation), that both
//! unadjusted and partial correlation columns are populated, and that
//! degenerate pairs produce graceful `error_kind` rows rather than crashing.

use std::error::Error;
use std::path::Path;

use empiroar_pheno_analysis::{
    pheno_assoc_physical_schema, run_pheno_assoc, PhenoAssocConfig, PhenoAssocSummary,
    PHENO_ASSOC_RUN,
};
use empiroar_runtime::run_metadata::{
    read_run_metadata, sidecar_path, RunAnnotations, RunId, RunMetadataError,
};
use empiroar_storage::{LocalStorageBackend, WriteMode};
use polars::io::HiveOptions;
use polars::polars_utils::pl_path::PlRefPath;
use polars::prelude::*;

const N: usize = 400;

fn sample_ids() -> Vec<String> {
    (0..N).map(|i| format!("s{i}")).collect()
}

fn write_parquet(dir: &Path, file: &str, mut df: DataFrame) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(dir)?;
    let mut f = std::fs::File::create(dir.join(file))?;
    ParquetWriter::new(&mut f).finish(&mut df)?;
    Ok(())
}

/// Build predictor parquet: one clean predictor with a planted linear effect,
/// one constant (degenerate) predictor, and one predictor with missingness.
fn write_predictors(dir: &Path) -> Result<(), Box<dyn Error>> {
    let ids = Series::new("person_id".into(), sample_ids());
    let signal: Vec<f64> = (0..N).map(|i| (i as f64) / 40.0).collect();
    let constant = vec![1.0_f64; N];
    // predictor missing in the first 50 samples.
    let with_missing: Vec<Option<f64>> = (0..N)
        .map(|i| if i < 50 { None } else { Some((i as f64).sin()) })
        .collect();

    let df = DataFrame::new_infer_height(vec![
        ids.into(),
        Series::new("prot_signal".into(), signal).into(),
        Series::new("prot_constant".into(), constant).into(),
        Series::new("prot_missing".into(), with_missing).into(),
    ])?;
    write_parquet(dir, "predictors.parquet", df)
}

/// Build response parquet: a quantitative response linear in the signal
/// predictor and a covariate, and a binary response.
fn write_responses(dir: &Path) -> Result<(), Box<dyn Error>> {
    let ids = Series::new("person_id".into(), sample_ids());
    // qt = 1 + 2*signal + 0.5*age + small noise
    let qt: Vec<f64> = (0..N)
        .map(|i| {
            let signal = (i as f64) / 40.0;
            let age = (i % 50) as f64;
            1.0 + 2.0 * signal + 0.5 * age + 0.01 * ((i * 7 % 13) as f64 - 6.0)
        })
        .collect();
    // Binary response: threshold on signal so both models exercise; not fully
    // separated (pseudo-random flips) so IRLS converges.
    let bt: Vec<i64> = (0..N)
        .map(|i| {
            let signal = (i as f64) / 40.0;
            let flip = (i * 37 + 11) % 5 == 0;
            let base = signal > 5.0;
            i64::from(base ^ flip)
        })
        .collect();

    let df = DataFrame::new_infer_height(vec![
        ids.into(),
        Series::new("qt_response".into(), qt).into(),
        Series::new("bt_response".into(), bt).into(),
    ])?;
    write_parquet(dir, "responses.parquet", df)
}

fn write_covariates(dir: &Path) -> Result<(), Box<dyn Error>> {
    let ids = Series::new("person_id".into(), sample_ids());
    let age: Vec<f64> = (0..N).map(|i| (i % 50) as f64).collect();
    let df = DataFrame::new_infer_height(vec![ids.into(), Series::new("age".into(), age).into()])?;
    write_parquet(dir, "covariates.parquet", df)
}

fn read_results(output: &Path) -> Result<DataFrame, Box<dyn Error>> {
    // Results are partitioned under sample_set_id=.../response_id=.../*.parquet.
    let pattern = format!("{}/**/*.parquet", output.display());
    let df =
        LazyFrame::scan_parquet(PlRefPath::new(pattern), ScanArgsParquet::default())?.collect()?;
    Ok(df)
}

/// Fitted `(linear, logistic)` pair counts summed across sample sets, read from
/// the run whose `run_id` matches. Distinguishes fitted pairs
/// (`pair_model_counts`) from written rows so resume runs can assert that
/// skipped partitions were never fit, not merely dropped before staging. The
/// model split also proves the correct response type was skipped.
fn fitted_pair_counts(output: &Path, run_id: &str) -> Result<(u64, u64), Box<dyn Error>> {
    let path = output
        .join("metadata")
        .join(format!("pheno_assoc_run__{run_id}.jsonl"));
    let content = std::fs::read_to_string(&path)?;
    let line = content.lines().next().ok_or("empty metadata file")?;
    let value: serde_json::Value = serde_json::from_str(line)?;
    let sample_sets = value["analysis_specific"]["sample_sets"]
        .as_array()
        .ok_or("missing sample_sets array")?;
    let (mut linear, mut logistic) = (0u64, 0u64);
    for ss in sample_sets {
        let counts = &ss["pair_model_counts"];
        linear += counts["linear"].as_u64().unwrap_or(0);
        logistic += counts["logistic"].as_u64().unwrap_or(0);
    }
    Ok((linear, logistic))
}

/// Baseline config for the synthetic trio, parameterized by the fields that
/// vary across write-mode tests.
fn base_config(
    predictor_dir: &Path,
    response_dir: &Path,
    covariate_dir: &Path,
    output_dir: &Path,
    write_mode: WriteMode,
) -> PhenoAssocConfig {
    PhenoAssocConfig {
        predictor_data_path: predictor_dir.to_string_lossy().to_string(),
        response_data_path: response_dir.to_string_lossy().to_string(),
        covariate_data_path: Some(covariate_dir.to_string_lossy().to_string()),
        output_path: output_dir.to_string_lossy().to_string(),
        predictors: None,
        responses: None,
        covariate_list: Some(vec!["age".to_string()]),
        sample_id_column: "person_id".to_string(),
        sample_set_id: "all_samples".to_string(),
        block_size: 2,
        min_samples: Some(10),
        normalize_predictors: false,
        normalize_responses: false,
        logistic_ols_fallback: true,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        output_min_p: None,
        correlation_gate_adjusted_p: None,
        correlation_gate_unadjusted_p: None,
        correlation_gate_fisher_p: None,
        write_mode,
        num_threads: 2,
        annotations: RunAnnotations::default(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
    }
}

/// Write the synthetic predictor/response/covariate trio into `root` and return
/// the four directories (predictors, responses, covariates, output).
fn setup_trio(
    root: &Path,
) -> Result<
    (
        std::path::PathBuf,
        std::path::PathBuf,
        std::path::PathBuf,
        std::path::PathBuf,
    ),
    Box<dyn Error>,
> {
    let predictor_dir = root.join("predictors");
    let response_dir = root.join("responses");
    let covariate_dir = root.join("covariates");
    let output_dir = root.join("out");
    write_predictors(&predictor_dir)?;
    write_responses(&response_dir)?;
    write_covariates(&covariate_dir)?;
    Ok((predictor_dir, response_dir, covariate_dir, output_dir))
}

fn f64_at(df: &DataFrame, col: &str, row: usize) -> Option<f64> {
    df.column(col).ok()?.f64().ok()?.get(row)
}

// ---- Self-covariate exclusion fixture ----
//
// `bmi` appears in three places at once: as a covariate column, as a predictor
// column, and as a response column. That is the whole point — it is what makes
// a pair's own predictor/response collide with the design by name. Every column
// is generated from one deterministic formula per name so the same `bmi` values
// appear on all three axes.

fn self_cov_age(i: usize) -> f64 {
    30.0 + (i % 37) as f64
}

fn self_cov_bmi(i: usize) -> f64 {
    21.0 + (i % 11) as f64 * 0.8
}

/// `ldl` is genuinely associated with `bmi` (slope 2.0 plus a deterministic
/// wobble), so the correct beta is clearly non-zero and the degenerate ~0 that
/// the un-excluded design produces is unmistakable.
fn self_cov_ldl(i: usize) -> f64 {
    2.0 * self_cov_bmi(i) + 0.5 * ((i % 7) as f64 - 3.0)
}

/// A column that is never a covariate, so it never collides. Used as the control
/// axis when proving exclusion is per pair rather than run-wide.
fn self_cov_hdl(i: usize) -> f64 {
    45.0 - 0.4 * self_cov_bmi(i) + 0.2 * self_cov_age(i) + ((i % 5) as f64 - 2.0)
}

fn self_cov_column(name: &str) -> Vec<f64> {
    let f = match name {
        "age" => self_cov_age,
        "bmi" => self_cov_bmi,
        // `bmi_alias` is value-identical to `bmi` under a different name. Since
        // self-exclusion matches by name it cannot see this column, so a run
        // using it as a covariate reproduces the numerics of the earlier code exactly.
        // That is how these tests obtain a before-baseline for an always-on rule
        // with no flag to turn off, without hand-transcribing expected numbers.
        "bmi_alias" => self_cov_bmi,
        "ldl" => self_cov_ldl,
        "hdl" => self_cov_hdl,
        // Duplicates `age` exactly, making `[1, age, age_copy, ...]` rank
        // deficient so the screening has something to drop.
        "age_copy" => self_cov_age,
        other => panic!("unknown self-covariate fixture column '{other}'"),
    };
    (0..N).map(f).collect()
}

/// Write a parquet holding the named subset of the self-covariate fixture
/// columns. Used for all three roles (predictors, responses, covariates) so the
/// values of a shared name are identical across roles by construction.
fn write_self_cov_columns(dir: &Path, names: &[&str]) -> Result<(), Box<dyn Error>> {
    let mut columns: Vec<Column> = vec![Series::new("person_id".into(), sample_ids()).into()];
    for name in names {
        columns.push(Series::new((*name).into(), self_cov_column(name)).into());
    }
    write_parquet(dir, "data.parquet", DataFrame::new_infer_height(columns)?)
}

/// Full row projection for the self-covariate tests: estimate columns plus the
/// error kind, keyed by pair so comparisons are order independent.
#[derive(Debug, Clone, PartialEq)]
struct SelfCovRow {
    error_kind: Option<String>,
    beta: Option<f64>,
    standard_error: Option<f64>,
    p_value: Option<f64>,
    test_statistic: Option<f64>,
    r_adjusted: Option<f64>,
    n_samples: Option<u32>,
}

fn self_cov_rows(
    df: &DataFrame,
) -> Result<std::collections::BTreeMap<(String, String), SelfCovRow>, Box<dyn Error>> {
    let predictor_ids = df.column("predictor_id")?.str()?;
    let response_ids = df.column("response_id")?.str()?;
    let error_kinds = df.column("error_kind")?.str()?;
    let mut map = std::collections::BTreeMap::new();
    for i in 0..df.height() {
        let key = (
            predictor_ids.get(i).unwrap_or("").to_string(),
            response_ids.get(i).unwrap_or("").to_string(),
        );
        let row = SelfCovRow {
            error_kind: error_kinds.get(i).map(str::to_string),
            beta: f64_at(df, "beta", i),
            standard_error: f64_at(df, "standard_error", i),
            p_value: f64_at(df, "p_value", i),
            test_statistic: f64_at(df, "test_statistic", i),
            r_adjusted: f64_at(df, "r_adjusted", i),
            n_samples: u32_at(df, "n_samples", i),
        };
        // A pair must appear at most once; a silent overwrite would hide a
        // duplicated row and make every assertion below read the survivor.
        assert!(
            map.insert(key.clone(), row).is_none(),
            "duplicate row for pair {key:?}"
        );
    }
    Ok(map)
}

/// The run's `self_covariate_exclusions` metadata map. `None` when the key is
/// absent, so a test can tell "omitted" from "present but empty".
fn self_covariate_exclusions_in_metadata(
    output: &Path,
    run_id: &str,
) -> Result<Option<std::collections::BTreeMap<String, String>>, Box<dyn Error>> {
    let path = output
        .join("metadata")
        .join(format!("pheno_assoc_run__{run_id}.jsonl"));
    let content = std::fs::read_to_string(&path)?;
    let line = content.lines().next().ok_or("empty metadata file")?;
    let value: serde_json::Value = serde_json::from_str(line)?;
    let Some(map) = value["analysis_specific"]["self_covariate_exclusions"].as_object() else {
        return Ok(None);
    };
    Ok(Some(
        map.iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
            .collect(),
    ))
}

/// Per-kind exception counts from the run metadata's exception summary.
fn exceptions_per_kind(
    output: &Path,
    run_id: &str,
) -> Result<std::collections::BTreeMap<String, u64>, Box<dyn Error>> {
    let path = output
        .join("metadata")
        .join(format!("pheno_assoc_run__{run_id}.jsonl"));
    let content = std::fs::read_to_string(&path)?;
    let line = content.lines().next().ok_or("empty metadata file")?;
    let value: serde_json::Value = serde_json::from_str(line)?;
    let Some(map) =
        value["analysis_specific"]["exception_summary"]["exceptions_per_kind"].as_object()
    else {
        return Ok(std::collections::BTreeMap::new());
    };
    Ok(map
        .iter()
        .map(|(k, v)| (k.clone(), v.as_u64().unwrap_or(0)))
        .collect())
}

/// Run the self-covariate fixture with `covariate_list` and the given axis
/// column sets, returning `(rows, run_id)`.
fn run_self_cov_fixture(
    root: &Path,
    label: &str,
    predictors: &[&str],
    responses: &[&str],
    covariate_list: &[&str],
) -> Result<
    (
        std::collections::BTreeMap<(String, String), SelfCovRow>,
        String,
        std::path::PathBuf,
    ),
    Box<dyn Error>,
> {
    let predictor_dir = root.join(format!("{label}_predictors"));
    let response_dir = root.join(format!("{label}_responses"));
    let covariate_dir = root.join(format!("{label}_covariates"));
    let output_dir = root.join(format!("{label}_out"));
    write_self_cov_columns(&predictor_dir, predictors)?;
    write_self_cov_columns(&response_dir, responses)?;
    // The covariate parquet holds every covariate the run may ask for.
    write_self_cov_columns(&covariate_dir, covariate_list)?;

    let mut config = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::Overwrite,
    );
    config.covariate_list = Some(covariate_list.iter().map(|s| s.to_string()).collect());
    let summary = run_pheno_assoc(config)?;
    let rows = self_cov_rows(&read_results(&output_dir)?)?;
    Ok((rows, summary.run_id, output_dir))
}

// Stage files are included, not submodules, so this binary's test paths stay
// `pheno_assoc_integration::<test>`. Included files share this module in both
// directions. They live under pheno_assoc_integration/ because Cargo
// auto-discovers every tests/*.rs as its own integration binary, and that
// binary cannot see the helpers defined here.
include!("pheno_assoc_integration/signal_and_write_mode.rs");
include!("pheno_assoc_integration/run_identity.rs");
include!("pheno_assoc_integration/binary_and_covariate_design.rs");
include!("pheno_assoc_integration/covariate_screening.rs");
include!("pheno_assoc_integration/self_pairs.rs");
include!("pheno_assoc_integration/axis_normalization.rs");
include!("pheno_assoc_integration/multi_file_and_gates.rs");
include!("pheno_assoc_integration/missing_covariates.rs");
