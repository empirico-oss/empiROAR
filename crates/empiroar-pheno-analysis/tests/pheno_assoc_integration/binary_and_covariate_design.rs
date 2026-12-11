// Included into `pheno_assoc_integration`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

/// Write a binary-predictor parquet: a 0/1 indicator that drives a planted
/// two-group mean difference in the response, plus a quantitative predictor as
/// the control case. Uses a distinct directory from the shared trio so the
/// row-count assertions of the other tests stay untouched.
fn write_binary_predictors(dir: &Path) -> Result<(), Box<dyn Error>> {
    let ids = Series::new("person_id".into(), sample_ids());
    // Alternating 0/1 as i64, so type detection classifies it as binary.
    let group: Vec<i64> = (0..N).map(|i| (i % 2) as i64).collect();
    let continuous: Vec<f64> = (0..N).map(|i| (i as f64) / 40.0).collect();

    let df = DataFrame::new_infer_height(vec![
        ids.into(),
        Series::new("bin_pred".into(), group).into(),
        Series::new("qt_pred".into(), continuous).into(),
    ])?;
    write_parquet(dir, "predictors.parquet", df)
}

/// Response driven by the binary predictor with a known group offset, so the
/// recovered beta must equal that offset.
const BINARY_GROUP_EFFECT: f64 = 4.0;

fn write_binary_predictor_responses(dir: &Path) -> Result<(), Box<dyn Error>> {
    let ids = Series::new("person_id".into(), sample_ids());
    // qt = 10 + 4*group (exact, no noise) so beta is exactly the group effect.
    let qt: Vec<f64> = (0..N)
        .map(|i| 10.0 + BINARY_GROUP_EFFECT * ((i % 2) as f64))
        .collect();
    let df = DataFrame::new_infer_height(vec![
        ids.into(),
        Series::new("qt_response".into(), qt).into(),
    ])?;
    write_parquet(dir, "responses.parquet", df)
}

fn str_at(df: &DataFrame, col: &str, row: usize) -> Option<String> {
    Some(df.column(col).ok()?.str().ok()?.get(row)?.to_string())
}

fn u32_at(df: &DataFrame, col: &str, row: usize) -> Option<u32> {
    df.column(col).ok()?.u32().ok()?.get(row)
}

/// A binary predictor must be detected as binary end to end (not silently
/// loaded as continuous): the row reports `predictor_type = binary`, carries the
/// predictor's case/control split, and recovers the planted group-mean
/// difference exactly. `normalize` is left ON to prove a binary predictor is
/// exempt from z-scoring — if it were z-scored, beta would be rescaled by the
/// column SD and would not equal the raw group effect.
#[test]
fn binary_predictor_is_detected_and_not_normalized() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let output_dir = tmp.path().join("out");
    write_binary_predictors(&predictor_dir)?;
    write_binary_predictor_responses(&response_dir)?;

    let mut config = PhenoAssocConfig {
        predictor_data_path: predictor_dir.to_string_lossy().to_string(),
        response_data_path: response_dir.to_string_lossy().to_string(),
        covariate_data_path: None,
        output_path: output_dir.to_string_lossy().to_string(),
        predictors: None,
        responses: None,
        covariate_list: None,
        sample_id_column: "person_id".to_string(),
        sample_set_id: "all_samples".to_string(),
        block_size: 2,
        min_samples: Some(10),
        // Deliberately ON: binary columns must still be exempt from z-scoring.
        normalize_predictors: true,
        normalize_responses: true,
        logistic_ols_fallback: true,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        output_min_p: None,
        correlation_gate_adjusted_p: None,
        correlation_gate_unadjusted_p: None,
        correlation_gate_fisher_p: None,
        write_mode: WriteMode::Overwrite,
        num_threads: 2,
        annotations: RunAnnotations::default(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
    };
    config.predictors = Some(vec!["bin_pred".to_string(), "qt_pred".to_string()]);

    let summary = run_pheno_assoc(config)?;
    assert_eq!(summary.rows_written, 2, "2 predictors x 1 response");

    let df = read_results(&output_dir)?;
    let predictor_ids = df.column("predictor_id")?.str()?;
    let bin_row = (0..df.height())
        .find(|&i| predictor_ids.get(i) == Some("bin_pred"))
        .expect("bin_pred row present");
    let qt_row = (0..df.height())
        .find(|&i| predictor_ids.get(i) == Some("qt_pred"))
        .expect("qt_pred row present");

    // Detected as binary, and reported as such on the row.
    assert_eq!(
        str_at(&df, "predictor_type", bin_row).as_deref(),
        Some("binary"),
        "0/1 predictor must be detected as binary, not loaded as continuous"
    );
    assert_eq!(
        str_at(&df, "predictor_type", qt_row).as_deref(),
        Some("quantitative")
    );

    // The response is quantitative, so the model stays linear regardless of the
    // predictor's type — and the response axis says so on its own column rather
    // than leaving `test_type` as the only signal.
    assert_eq!(str_at(&df, "test_type", bin_row).as_deref(), Some("linear"));
    for row in [bin_row, qt_row] {
        assert_eq!(
            str_at(&df, "response_type", row).as_deref(),
            Some("quantitative"),
            "the response axis reports its own detected type"
        );
    }
    // And on the binary-predictor row the two type columns disagree, which is what
    // makes them independently readable rather than one being a copy of the other.
    assert_ne!(
        str_at(&df, "response_type", bin_row),
        str_at(&df, "predictor_type", bin_row)
    );

    // And the estimator that produced `beta` survives the parquet round-trip,
    // which is the layer the in-crate unit tests cannot see: both rows are OLS
    // on a quantitative response, so neither carries an odds ratio.
    for row in [bin_row, qt_row] {
        assert_eq!(
            str_at(&df, "estimator", row).as_deref(),
            Some("ols"),
            "a quantitative response is plain OLS, not the linear-probability variant"
        );
        assert_eq!(
            f64_at(&df, "odds_ratio", row),
            None,
            "an OLS slope has no odds interpretation"
        );
    }

    // The binary predictor is exempt from z-scoring even though --normalize is
    // on, and `beta` is the single observable that pins it. The quantitative
    // response WAS z-scored, so the planted offset is expressed in response-SD
    // units: beta == effect / sd(response). That value separates all three
    // possibilities on this one run — normalization off entirely would give
    // exactly `effect`, and a z-scored binary predictor would additionally
    // scale by sd(predictor) ~ 0.5.
    //
    // The divisor is read off the row's own `response_sd` rather than recomputed
    // here. That is the column's entire purpose — returning a z-scored `beta` to raw
    // response units — so recomputing it in the test body would leave the shipped
    // column unexercised while asserting the very quantity it carries.
    let response_sd = f64_at(&df, "response_sd", bin_row).expect("response_sd present");
    {
        // Cross-checked once against the fixture's own definition, so the column is
        // pinned to the master-level sample SD rather than merely self-consistent.
        let qt: Vec<f64> = (0..N)
            .map(|i| 10.0 + BINARY_GROUP_EFFECT * ((i % 2) as f64))
            .collect();
        let mean = qt.iter().sum::<f64>() / N as f64;
        let ss: f64 = qt.iter().map(|v| (v - mean) * (v - mean)).sum();
        let expected = (ss / (N as f64 - 1.0)).sqrt();
        assert!(
            (response_sd - expected).abs() < 1e-12,
            "response_sd {response_sd} must be the response column's master-level \
             sample SD (ddof = 1) {expected}"
        );
    }
    let expected_beta = BINARY_GROUP_EFFECT / response_sd;
    let beta = f64_at(&df, "beta", bin_row).expect("beta present");
    assert!(
        (beta - expected_beta).abs() < 1e-9,
        "beta {beta} must equal the planted group effect in response-SD units \
         ({expected_beta}); a z-scored predictor would have halved it"
    );

    // Predictor case/control split is populated and reconciles with n_samples.
    let cases = u32_at(&df, "n_predictor_cases", bin_row).expect("predictor cases");
    let controls = u32_at(&df, "n_predictor_controls", bin_row).expect("predictor controls");
    let n_samples = u32_at(&df, "n_samples", bin_row).expect("n_samples");
    assert_eq!(cases + controls, n_samples);
    assert_eq!(cases, (N / 2) as u32);

    // The quantitative predictor has no split, and neither row has a response
    // split (the response is quantitative).
    assert!(u32_at(&df, "n_predictor_cases", qt_row).is_none());
    assert!(u32_at(&df, "n_response_cases", bin_row).is_none());

    Ok(())
}

/// Covariate parquet whose design is rank deficient: `age_copy` duplicates
/// `age`, so `[1, age, age_copy]` is singular for every pair and every response.
fn write_singular_covariates(dir: &Path) -> Result<(), Box<dyn Error>> {
    let ids = Series::new("person_id".into(), sample_ids());
    let age: Vec<f64> = (0..N).map(|i| (i % 50) as f64).collect();
    let df = DataFrame::new_infer_height(vec![
        ids.into(),
        Series::new("age".into(), age.clone()).into(),
        Series::new("age_copy".into(), age).into(),
    ])?;
    write_parquet(dir, "covariates.parquet", df)
}

/// Sample index at which the `late_site` covariate switches from 0 to 1, and
/// where the `resp_early` response's non-missing cohort ends. Chosen so both
/// cohorts stay far above `min_samples`.
const SPLIT: usize = N / 2;

/// Responses that force *per-response* screening decisions on one shared
/// covariate matrix:
/// - `resp_early` is non-missing only on samples `[0, SPLIT)`, where the
///   `late_site` covariate is constant 0 → `late_site` must be dropped.
/// - `resp_full` is non-missing everywhere, where `late_site` varies → nothing
///   may be dropped.
///
/// A once-per-run screen cannot satisfy both, so this fixture is what proves the
/// decision is per response column.
fn write_per_response_rank_responses(dir: &Path) -> Result<(), Box<dyn Error>> {
    let ids = Series::new("person_id".into(), sample_ids());
    let signal = |i: usize| (i as f64) / 40.0;
    let early: Vec<Option<f64>> = (0..N)
        .map(|i| (i < SPLIT).then(|| 1.0 + 2.0 * signal(i) + 0.5 * ((i % 50) as f64)))
        .collect();
    let full: Vec<f64> = (0..N)
        .map(|i| 1.0 + 2.0 * signal(i) + 0.5 * ((i % 50) as f64) + f64::from(i >= SPLIT))
        .collect();

    let df = DataFrame::new_infer_height(vec![
        ids.into(),
        Series::new("resp_early".into(), early).into(),
        Series::new("resp_full".into(), full).into(),
    ])?;
    write_parquet(dir, "responses.parquet", df)
}

/// Covariates for the per-response rank fixture: `age` always varies, while
/// `late_site` is 0 for the first half of the samples and 1 for the second.
fn write_late_site_covariates(dir: &Path) -> Result<(), Box<dyn Error>> {
    let ids = Series::new("person_id".into(), sample_ids());
    let age: Vec<f64> = (0..N).map(|i| (i % 50) as f64).collect();
    let late_site: Vec<f64> = (0..N).map(|i| f64::from(i >= SPLIT)).collect();
    let df = DataFrame::new_infer_height(vec![
        ids.into(),
        Series::new("age".into(), age).into(),
        Series::new("late_site".into(), late_site).into(),
    ])?;
    write_parquet(dir, "covariates.parquet", df)
}

/// Covariate names dropped per response, read from the run-metadata sidecar.
fn dropped_covariates_by_response(
    output: &Path,
    run_id: &str,
) -> Result<std::collections::BTreeMap<String, Vec<String>>, Box<dyn Error>> {
    let path = output
        .join("metadata")
        .join(format!("pheno_assoc_run__{run_id}.jsonl"));
    let content = std::fs::read_to_string(&path)?;
    let line = content.lines().next().ok_or("empty metadata file")?;
    let value: serde_json::Value = serde_json::from_str(line)?;
    let mut by_response = std::collections::BTreeMap::new();
    let Some(entries) = value["analysis_specific"]["covariate_remediations"].as_array() else {
        return Ok(by_response);
    };
    for entry in entries {
        let response_id = entry["response_id"]
            .as_str()
            .ok_or("remediation missing response_id")?
            .to_string();
        let dropped: Vec<String> = entry["dropped_covariates"]
            .as_array()
            .ok_or("remediation missing dropped_covariates")?
            .iter()
            .map(|v| v.as_str().unwrap_or_default().to_string())
            .collect();
        by_response.insert(response_id, dropped);
    }
    Ok(by_response)
}

/// Whether the run recorded that screening was enabled.
fn preflight_flag_in_metadata(output: &Path, run_id: &str) -> Result<bool, Box<dyn Error>> {
    let path = output
        .join("metadata")
        .join(format!("pheno_assoc_run__{run_id}.jsonl"));
    let content = std::fs::read_to_string(&path)?;
    let line = content.lines().next().ok_or("empty metadata file")?;
    let value: serde_json::Value = serde_json::from_str(line)?;
    Ok(
        value["analysis_specific"]["parameters"]["covariate_preflight_auto_remediate"]
            .as_bool()
            .ok_or("missing covariate_preflight_auto_remediate")?,
    )
}

/// Every `(predictor_id, response_id)` row's `(error_kind, beta)`.
///
/// Keyed by pair rather than positional because row order is not stable across
/// runs (predictor blocks are staged in parallel), so any run-to-run comparison
/// must be order-independent.
fn rows_by_pair(
    df: &DataFrame,
) -> Result<
    std::collections::BTreeMap<(String, String), (Option<String>, Option<f64>)>,
    Box<dyn Error>,
> {
    let predictor_ids = df.column("predictor_id")?.str()?;
    let response_ids = df.column("response_id")?.str()?;
    let error_kinds = df.column("error_kind")?.str()?;
    let mut map = std::collections::BTreeMap::new();
    for i in 0..df.height() {
        let key = (
            predictor_ids.get(i).unwrap_or("").to_string(),
            response_ids.get(i).unwrap_or("").to_string(),
        );
        map.insert(
            key,
            (
                error_kinds.get(i).map(|s| s.to_string()),
                f64_at(df, "beta", i),
            ),
        );
    }
    Ok(map)
}

/// Every estimate column of every row, keyed by pair so two runs can be compared
/// without depending on row order. `to_bits` is used so the comparison is exact
/// (bit-identical), not approximate, and so NaN compares equal to NaN.
fn estimates_by_pair(
    df: &DataFrame,
) -> Result<std::collections::BTreeMap<(String, String), Vec<Option<u64>>>, Box<dyn Error>> {
    const COLUMNS: [&str; 8] = [
        "beta",
        "standard_error",
        "p_value",
        "test_statistic",
        "r_unadjusted",
        "r2_unadjusted",
        "r_adjusted",
        "p_adjusted",
    ];
    let predictor_ids = df.column("predictor_id")?.str()?;
    let response_ids = df.column("response_id")?.str()?;
    let mut map = std::collections::BTreeMap::new();
    for i in 0..df.height() {
        let key = (
            predictor_ids.get(i).unwrap_or("").to_string(),
            response_ids.get(i).unwrap_or("").to_string(),
        );
        let values = COLUMNS
            .iter()
            .map(|c| f64_at(df, c, i).map(f64::to_bits))
            .collect();
        map.insert(key, values);
    }
    Ok(map)
}

/// Partition columns are encoded in the Hive directory path, so the parquet
/// file body must NOT duplicate them. This pins the documented contract that
/// `pheno_assoc_physical_schema` (not the logical schema) is what lands on disk,
/// while a Hive-aware read still surfaces both columns.
#[test]
fn partition_columns_are_not_duplicated_in_the_file_body() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(tmp.path())?;

    run_pheno_assoc(annotated(
        base_config(
            &predictor_dir,
            &response_dir,
            &covariate_dir,
            &output_dir,
            WriteMode::Overwrite,
        ),
        "pa-body",
    ))?;

    // Read a single run-named leaf directly (no Hive inference) to see the
    // true physical columns.
    let partition_file = leaf_path(
        &output_dir,
        "all_samples",
        "qt_response",
        &run_leaf("pa-body"),
    );
    assert!(partition_file.is_file(), "expected {partition_file:?}");

    let physical = scan_leaf_direct(&partition_file)?.limit(1).collect()?;
    let physical_columns: Vec<String> = physical
        .get_column_names()
        .iter()
        .map(|c| c.to_string())
        .collect();

    for column in ["sample_set_id", "response_id"] {
        assert!(
            !physical_columns.contains(&column.to_string()),
            "partition column '{column}' must live in the path only, not the file body: {physical_columns:?}"
        );
    }
    // The body is exactly the physical projection, in schema order.
    let expected: Vec<String> = pheno_assoc_physical_schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    assert_eq!(
        physical_columns, expected,
        "file body must match pheno_assoc_physical_schema exactly"
    );
    // Non-partition columns are of course still present.
    assert!(physical_columns.contains(&"predictor_id".to_string()));
    assert!(physical_columns.contains(&"beta".to_string()));

    // A Hive-aware scan still reconstructs both partition columns, so consumers
    // see the full logical schema.
    let hive = read_results(&output_dir)?;
    let hive_columns: Vec<String> = hive
        .get_column_names()
        .iter()
        .map(|c| c.to_string())
        .collect();
    for column in ["sample_set_id", "response_id"] {
        assert!(
            hive_columns.contains(&column.to_string()),
            "hive scan must reconstruct '{column}': {hive_columns:?}"
        );
    }

    Ok(())
}

/// THE BUG. A rank-deficient covariate set (`age_copy` duplicates `age`) makes
/// `[1, age, age_copy]` singular, so with screening OFF every single pair fails
/// with `singular_design` and no estimate is produced — the silent total failure
/// this phase exists to fix. Asserted as the baseline so a regression
/// that quietly re-enables the failure is caught.
#[test]
fn singular_covariate_design_fails_every_pair_without_the_flag() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let covariate_dir = tmp.path().join("covariates");
    let output_dir = tmp.path().join("out");
    write_predictors(&predictor_dir)?;
    write_responses(&response_dir)?;
    write_singular_covariates(&covariate_dir)?;

    let mut config = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::Overwrite,
    );
    config.covariate_list = Some(vec!["age".to_string(), "age_copy".to_string()]);
    config.covariate_preflight_auto_remediate = false;

    let summary = run_pheno_assoc(config)?;
    let df = read_results(&output_dir)?;
    let rows = rows_by_pair(&df)?;
    assert_eq!(rows.len(), 6, "3 predictors x 2 responses");

    for ((predictor, response), (error_kind, beta)) in &rows {
        assert_eq!(
            error_kind.as_deref(),
            Some("singular_design"),
            "({predictor}, {response}) must fail with singular_design when the \
             duplicated covariate is left in the design"
        );
        assert!(
            beta.is_none(),
            "({predictor}, {response}) must produce no estimate"
        );
    }

    // Nothing was screened, and the metadata says so rather than leaving the
    // absence ambiguous.
    assert!(!preflight_flag_in_metadata(&output_dir, &summary.run_id)?);
    assert!(
        dropped_covariates_by_response(&output_dir, &summary.run_id)?.is_empty(),
        "no remediation may be recorded when screening is off"
    );

    Ok(())
}

/// The same rank-deficient design with screening ON: `age_copy` is dropped per
/// response, the well-conditioned pairs recover finite estimates, and the
/// metadata names the dropped covariate for each response.
#[test]
fn flag_on_drops_the_duplicate_covariate_and_recovers_estimates() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let covariate_dir = tmp.path().join("covariates");
    let output_dir = tmp.path().join("out");
    write_predictors(&predictor_dir)?;
    write_responses(&response_dir)?;
    write_singular_covariates(&covariate_dir)?;

    let mut config = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::Overwrite,
    );
    config.covariate_list = Some(vec!["age".to_string(), "age_copy".to_string()]);
    config.covariate_preflight_auto_remediate = true;

    let summary = run_pheno_assoc(config)?;
    let df = read_results(&output_dir)?;
    let rows = rows_by_pair(&df)?;

    // The signal predictor now fits against both responses instead of failing,
    // and recovers the planted effect (~2.0) on the quantitative response.
    let (signal_error, signal_beta) = rows
        .get(&("prot_signal".to_string(), "qt_response".to_string()))
        .expect("prot_signal x qt_response row");
    assert_eq!(
        signal_error.as_deref(),
        None,
        "screening must rescue the pair that singular_design was failing"
    );
    let beta = signal_beta.expect("finite beta after remediation");
    assert!(beta.is_finite(), "beta must be finite, got {beta}");
    assert!((beta - 2.0).abs() < 0.2, "beta {beta} not near planted 2.0");

    // The degenerate *predictor* is a separate failure that screening must NOT
    // paper over: only the covariate design is remediated.
    let (constant_error, _) = rows
        .get(&("prot_constant".to_string(), "qt_response".to_string()))
        .expect("prot_constant x qt_response row");
    assert!(
        constant_error.is_some(),
        "a constant predictor must still fail; screening only fixes covariates"
    );

    // Metadata records the flag and names the dropped covariate per response.
    assert!(preflight_flag_in_metadata(&output_dir, &summary.run_id)?);
    let dropped = dropped_covariates_by_response(&output_dir, &summary.run_id)?;
    for response in ["qt_response", "bt_response"] {
        assert_eq!(
            dropped.get(response).map(Vec::as_slice),
            Some(["age_copy".to_string()].as_slice()),
            "response '{response}' must record age_copy as dropped; got {dropped:?}"
        );
    }

    Ok(())
}

/// Turning the flag on must not perturb a healthy run: with a well-conditioned
/// covariate design, screening drops nothing and every row is bit-identical to
/// the flag-off run. This is the safety property that makes the default-off
/// flag's ON path trustworthy, and it also pins that the flag-off path is
/// unchanged.
#[test]
fn flag_is_a_no_op_on_a_healthy_covariate_design() -> Result<(), Box<dyn Error>> {
    let run = |enabled: bool, output_dir: &Path| -> Result<DataFrame, Box<dyn Error>> {
        let tmp_root = output_dir.parent().expect("output has a parent");
        let predictor_dir = tmp_root.join("predictors");
        let response_dir = tmp_root.join("responses");
        let covariate_dir = tmp_root.join("covariates");
        let mut config = base_config(
            &predictor_dir,
            &response_dir,
            &covariate_dir,
            output_dir,
            WriteMode::Overwrite,
        );
        config.covariate_preflight_auto_remediate = enabled;
        run_pheno_assoc(config)?;
        read_results(output_dir)
    };

    let tmp = tempfile::tempdir()?;
    let (_, _, _, _) = setup_trio(tmp.path())?;
    let off = run(false, &tmp.path().join("out_off"))?;
    let on = run(true, &tmp.path().join("out_on"))?;

    assert_eq!(off.height(), on.height());
    assert_eq!(rows_by_pair(&off)?, rows_by_pair(&on)?);
    // Bit-identical estimates for every pair, across every estimate column.
    assert_eq!(
        estimates_by_pair(&off)?,
        estimates_by_pair(&on)?,
        "enabling screening must not change any estimate when the covariate \
         design is already fittable"
    );

    Ok(())
}
