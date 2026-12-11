// Included into `pheno_assoc_integration`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

// ---- Per-axis normalization ----

/// The estimate and the two inversion scalars for the single pair a per-axis
/// normalization run produces.
///
/// `predictor_sd` / `response_sd` ride along because they are the columns that undo
/// the run's own normalization, so any assertion about `beta`'s units should be
/// expressible from the row alone.
struct SinglePairRow {
    beta: f64,
    p_value: f64,
    r_unadjusted: f64,
    predictor_sd: Option<f64>,
    response_sd: Option<f64>,
}

fn single_pair_estimate(output: &Path) -> Result<SinglePairRow, Box<dyn Error>> {
    let df = read_results(output)?;
    assert_eq!(df.height(), 1, "fixture is one predictor x one response");
    Ok(SinglePairRow {
        beta: f64_at(&df, "beta", 0).expect("beta"),
        p_value: f64_at(&df, "p_value", 0).expect("p_value"),
        r_unadjusted: f64_at(&df, "r_unadjusted", 0).expect("r_unadjusted"),
        predictor_sd: f64_at(&df, "predictor_sd", 0),
        response_sd: f64_at(&df, "response_sd", 0),
    })
}

/// `(normalize_predictors, normalize_responses)` from the run metadata.
fn normalize_axes_in_metadata(
    output: &Path,
    run_id: &str,
) -> Result<(Option<bool>, Option<bool>), Box<dyn Error>> {
    let path = output
        .join("metadata")
        .join(format!("pheno_assoc_run__{run_id}.jsonl"));
    let content = std::fs::read_to_string(&path)?;
    let line = content.lines().next().ok_or("empty metadata file")?;
    let value: serde_json::Value = serde_json::from_str(line)?;
    let parameters = &value["analysis_specific"]["parameters"];
    assert!(
        parameters.get("normalize").is_none(),
        "the superseded run-wide key must not be written"
    );
    Ok((
        parameters["normalize_predictors"].as_bool(),
        parameters["normalize_responses"].as_bool(),
    ))
}

/// Sample standard deviation, matching the engine's z-score denominator.
fn sample_sd(values: &[f64]) -> f64 {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
}

/// The per-axis flags must be genuinely independent, not merely plumbed through.
///
/// Normalization is a per-axis affine rescale, so OLS gives the exact expected
/// relationship for `beta = cov(x, y) / var(x)`: z-scoring the predictor
/// multiplies `beta` by `sd_x`, and z-scoring the response divides it by `sd_y`.
/// Asserting those ratios (rather than merely "the four runs differ") pins
/// *which* axis each flag scaled, so transposing the two fields anywhere along
/// the config -> pyo3 -> engine path fails here.
///
/// The fixture deliberately gives the axes very different SDs; were they equal,
/// the predictor-only and response-only runs would coincide and the test could
/// not tell the two flags apart.
///
/// The same four runs also pin the **inversion** direction: `predictor_sd` and
/// `response_sd` are reported on every row, and `beta / predictor_sd * response_sd`
/// must recover the raw-units estimate under each setting. That is the property the
/// two column pairs exist for, and it is only checkable across settings.
#[test]
fn each_axis_is_normalized_independently() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("p");
    let response_dir = tmp.path().join("r");

    let ids = Series::new("person_id".into(), sample_ids());
    let x: Vec<f64> = (0..N).map(|i| (i as f64) / 40.0).collect();
    let y: Vec<f64> = (0..N)
        .map(|i| 3.0 * (i as f64) + 0.25 * ((i % 13) as f64 - 6.0))
        .collect();
    write_parquet(
        &predictor_dir,
        "data.parquet",
        DataFrame::new_infer_height(vec![
            ids.clone().into(),
            Series::new("x".into(), x.clone()).into(),
        ])?,
    )?;
    write_parquet(
        &response_dir,
        "data.parquet",
        DataFrame::new_infer_height(vec![ids.into(), Series::new("y".into(), y.clone()).into()])?,
    )?;

    let (sd_x, sd_y) = (sample_sd(&x), sample_sd(&y));
    assert!(
        (sd_x / sd_y - 1.0).abs() > 0.5,
        "the fixture must give the axes distinguishable SDs"
    );

    let run = |label: &str,
               normalize_predictors: bool,
               normalize_responses: bool|
     -> Result<(SinglePairRow, String), Box<dyn Error>> {
        let output_dir = tmp.path().join(label);
        let mut config = shared_column_config(
            &predictor_dir,
            &response_dir,
            &output_dir,
            &["x"],
            &["y"],
            8,
        );
        config.normalize_predictors = normalize_predictors;
        config.normalize_responses = normalize_responses;
        let summary = run_pheno_assoc(config)?;
        Ok((single_pair_estimate(&output_dir)?, summary.run_id))
    };

    let (raw_row, raw_run) = run("neither", false, false)?;
    let (pred_row, _) = run("predictor_only", true, false)?;
    let (resp_row, _) = run("response_only", false, true)?;
    let (both_row, both_run) = run("both", true, true)?;

    let (raw, raw_p, raw_r) = (raw_row.beta, raw_row.p_value, raw_row.r_unadjusted);
    let (pred_only, pred_p, pred_r) = (pred_row.beta, pred_row.p_value, pred_row.r_unadjusted);
    let (resp_only, resp_p, resp_r) = (resp_row.beta, resp_row.p_value, resp_row.r_unadjusted);
    let (both, both_p, both_r) = (both_row.beta, both_row.p_value, both_row.r_unadjusted);

    // No two settings collapse onto the same estimate.
    let betas = [raw, pred_only, resp_only, both];
    for (i, a) in betas.iter().enumerate() {
        for b in betas.iter().skip(i + 1) {
            assert!(
                (a - b).abs() > 1e-9,
                "each (predictor, response) normalization setting must give a \
                 distinct beta, got {betas:?}"
            );
        }
    }

    let close = |got: f64, want: f64, what: &str| {
        assert!(
            (got - want).abs() <= 1e-6 * want.abs().max(1.0),
            "{what}: got {got}, want {want}"
        );
    };
    close(
        pred_only,
        raw * sd_x,
        "z-scoring only the predictor scales beta by sd_x",
    );
    close(
        resp_only,
        raw / sd_y,
        "z-scoring only the response divides beta by sd_y",
    );
    close(
        both,
        raw * sd_x / sd_y,
        "z-scoring both axes applies both factors",
    );

    // The two moment columns must return every one of those betas to raw units.
    // This is the assertion the columns exist to support, and it is what a
    // cohort-scoped implementation would fail: the response has no missingness here,
    // so master and cohort coincide — the *predictor*-side factor is what would
    // break, and the four settings between them exercise both divisors.
    //
    // The columns are reported regardless of whether that axis was normalized (they
    // are column provenance, not a record of what the run did), so the expected
    // factor is keyed off the flags rather than off the columns' presence.
    for (label, row, normalized_predictor, normalized_response) in [
        ("neither", &raw_row, false, false),
        ("predictor_only", &pred_row, true, false),
        ("response_only", &resp_row, false, true),
        ("both", &both_row, true, true),
    ] {
        let predictor_sd = row
            .predictor_sd
            .unwrap_or_else(|| panic!("{label}: predictor_sd is column provenance"));
        let response_sd = row
            .response_sd
            .unwrap_or_else(|| panic!("{label}: response_sd is column provenance"));
        assert!(
            (predictor_sd - sd_x).abs() < 1e-9 && (response_sd - sd_y).abs() < 1e-9,
            "{label}: both moment columns describe the raw columns, so they must not \
             move with the flags: got ({predictor_sd}, {response_sd}), want \
             ({sd_x}, {sd_y})"
        );

        let mut recovered = row.beta;
        if normalized_predictor {
            recovered /= predictor_sd;
        }
        if normalized_response {
            recovered *= response_sd;
        }
        close(
            recovered,
            raw,
            &format!("{label}: the row's own SDs return beta to raw units"),
        );
    }

    // Normalization is affine, so the correlation and p-value are
    // scale-invariant even though beta is not. That is exactly why per-axis
    // control is a units decision rather than a statistical one.
    for (p, r, label) in [
        (pred_p, pred_r, "predictor_only"),
        (resp_p, resp_r, "response_only"),
        (both_p, both_r, "both"),
    ] {
        close(p, raw_p, &format!("{label} p_value is scale-invariant"));
        close(
            r,
            raw_r,
            &format!("{label} r_unadjusted is scale-invariant"),
        );
    }

    assert_eq!(
        normalize_axes_in_metadata(&tmp.path().join("neither"), &raw_run)?,
        (Some(false), Some(false))
    );
    assert_eq!(
        normalize_axes_in_metadata(&tmp.path().join("both"), &both_run)?,
        (Some(true), Some(true))
    );

    Ok(())
}

/// Only one axis normalized: the sidecar must report the two axes separately
/// rather than collapsing them to a single flag.
#[test]
fn metadata_records_a_single_normalized_axis() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let shared_dir = tmp.path().join("shared");
    let output_dir = tmp.path().join("out");
    write_shared_columns(&shared_dir, "data.parquet", &["c0", "c1"])?;

    let mut config =
        shared_column_config(&shared_dir, &shared_dir, &output_dir, &["c0"], &["c1"], 8);
    config.normalize_predictors = false;
    config.normalize_responses = true;
    let summary = run_pheno_assoc(config)?;

    assert_eq!(
        normalize_axes_in_metadata(&output_dir, &summary.run_id)?,
        (Some(false), Some(true))
    );
    Ok(())
}

/// A duplicated phenotype — the response is the predictor in different units —
/// fits exactly, so the reported `test_statistic` is the limit `±inf` and the
/// p-value sits at the floor. Both must survive the Parquet write and read back
/// intact.
///
/// This runs the whole pipeline because the risk is not in the arithmetic (unit
/// tested) but in serialization: an infinity coerced to a null on write would
/// turn "a perfect relationship" into "no test was run", and the row's
/// self-consistency (`r = 1` alongside the regression verdict) is only
/// observable on the written row.
///
/// The written verdict must also not depend on the host. Under the former
/// absolute `se > 1e-300` branch this exact pair reported `p = 1.0` where the
/// residual cancellation happened to be exact and `p = 0.0` where it did not.
#[test]
fn a_duplicated_phenotype_writes_a_limiting_p_value_and_an_infinite_statistic(
) -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("p");
    let response_dir = tmp.path().join("r");
    let output_dir = tmp.path().join("out");

    // `dup` is `10 + 2 * base`: a unit rescale of the predictor, so the fit
    // leaves no residual error at all.
    let ids = Series::new("person_id".into(), sample_ids());
    let base: Vec<f64> = (0..N).map(|i| (i as f64) / 40.0 + 1.0).collect();
    let dup: Vec<f64> = base.iter().map(|&v| 10.0 + 2.0 * v).collect();
    write_parquet(
        &predictor_dir,
        "data.parquet",
        DataFrame::new_infer_height(vec![
            ids.clone().into(),
            Series::new("base".into(), base).into(),
        ])?,
    )?;
    write_parquet(
        &response_dir,
        "data.parquet",
        DataFrame::new_infer_height(vec![ids.into(), Series::new("dup".into(), dup).into()])?,
    )?;

    let config = shared_column_config(
        &predictor_dir,
        &response_dir,
        &output_dir,
        &["base"],
        &["dup"],
        8,
    );
    // The default floor is what a consumer sees, and it is what turns the
    // limiting `0` into a value usable in log space.
    let floor = 2.2250738585072014e-308;
    let config = PhenoAssocConfig {
        output_min_p: Some(floor),
        correlation_gate_adjusted_p: None,
        correlation_gate_unadjusted_p: None,
        correlation_gate_fisher_p: None,
        ..config
    };
    run_pheno_assoc(config)?;

    let df = read_results(&output_dir)?;
    assert_eq!(df.height(), 1, "one pair, one row");

    assert_eq!(
        df.column("error_kind")?.str()?.get(0),
        None,
        "an exact fit is a result, not a failure"
    );
    let beta = f64_at(&df, "beta", 0).expect("beta present");
    assert!(
        (beta - 2.0).abs() < 1e-9,
        "the slope is exact: dup = 10 + 2*base, got {beta}"
    );

    let statistic = f64_at(&df, "test_statistic", 0).expect("test_statistic present");
    assert_eq!(
        statistic,
        f64::INFINITY,
        "the diverging t must round-trip through parquet as an infinity, not \
         collapse to a null or a finite sentinel"
    );

    let p_value = f64_at(&df, "p_value", 0).expect("p_value present");
    assert_eq!(
        p_value, floor,
        "the limiting p-value is reported at the configured floor"
    );
    // The row must not contradict itself: the correlation half describes the
    // same perfect relationship.
    let r = f64_at(&df, "r_unadjusted", 0).expect("r_unadjusted present");
    assert!((r - 1.0).abs() < 1e-12, "r is 1 for a duplicated column");
    assert_eq!(
        f64_at(&df, "p_unadjusted", 0),
        Some(floor),
        "the correlation half must report the same verdict as the regression"
    );

    Ok(())
}

/// Disjoint axes must be untouched: no pair is skipped and the sidecar omits the
/// count entirely, so existing consumers of the metadata see no new key.
#[test]
fn disjoint_axes_skip_nothing_and_omit_the_metadata_key() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("p");
    let response_dir = tmp.path().join("r");
    let output_dir = tmp.path().join("out");
    write_shared_columns(&predictor_dir, "data.parquet", &["p0", "p1"])?;
    write_shared_columns(&response_dir, "data.parquet", &["r0", "r1", "r2"])?;

    let config = shared_column_config(
        &predictor_dir,
        &response_dir,
        &output_dir,
        &["p0", "p1"],
        &["r0", "r1", "r2"],
        2,
    );
    let summary = run_pheno_assoc(config)?;

    assert_eq!(summary.self_pairs_skipped, 0);
    assert_eq!(summary.rows_written, 6, "2 predictors x 3 responses");
    assert_eq!(
        self_pairs_skipped_in_metadata(&output_dir, &summary.run_id)?,
        None,
        "a zero count must not appear in the sidecar"
    );

    Ok(())
}

/// The `analysis_specific.profile` object from a run's metadata sidecar, if the
/// build emitted one.
fn profile_in_metadata(
    output: &Path,
    run_id: &str,
) -> Result<Option<serde_json::Value>, Box<dyn Error>> {
    let path = output
        .join("metadata")
        .join(format!("pheno_assoc_run__{run_id}.jsonl"));
    let content = std::fs::read_to_string(&path)?;
    let line = content.lines().next().ok_or("empty metadata file")?;
    let value: serde_json::Value = serde_json::from_str(line)?;
    Ok(value["analysis_specific"]
        .get("profile")
        .filter(|v| !v.is_null())
        .cloned())
}

/// A default build must serialize exactly as it did before the profiling surface
/// existed: the `profile` key is absent, not present-and-empty.
///
/// This is the guard that makes the instrumentation safe to ship off by default —
/// every consumer of this sidecar (the SDK translator, the perf gate, the e2e
/// checks) keeps seeing the same document.
#[test]
#[cfg(not(feature = "pheno-assoc-profiling"))]
fn default_build_omits_the_profile_object_entirely() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(temp.path())?;
    let summary = run_pheno_assoc(base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::ErrorIfExists,
    ))?;

    assert!(
        profile_in_metadata(&output_dir, &summary.run_id)?.is_none(),
        "an unprofiled build must not emit a `profile` key"
    );
    assert!(
        !output_dir
            .join("metadata")
            .join(format!("pheno_assoc_profile__{}.json", summary.run_id))
            .exists(),
        "an unprofiled build must not write a distribution artifact"
    );
    Ok(())
}

/// A profiling build attributes real cost, and the attribution reconciles against
/// the coarse `fit_seconds` it decomposes.
///
/// The bound is one-sided and deliberately loose. Per-pair phase sums are
/// aggregate CPU across rayon workers, so they may legitimately exceed wall-clock
/// `fit_seconds` — up to roughly the worker count. What is *not* legitimate is
/// exceeding `fit_seconds * threads`: that would mean the timers are
/// double-counting, which is the failure mode worth pinning.
#[test]
#[cfg(feature = "pheno-assoc-profiling")]
fn profiling_build_attributes_cost_and_reconciles_against_fit_seconds() -> Result<(), Box<dyn Error>>
{
    let temp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(temp.path())?;
    let config = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::ErrorIfExists,
    );
    let threads = config.num_threads.max(1) as f64;
    let summary = run_pheno_assoc(config)?;

    let profile = profile_in_metadata(&output_dir, &summary.run_id)?
        .ok_or("profiling build wrote no profile")?;

    // Every fitted pair must be measured, or some pairs are escaping the timers.
    assert_eq!(
        profile["pairs_measured"].as_u64(),
        Some(summary.rows_written as u64),
        "every emitted row should carry phase measurements"
    );

    let phases = &profile["pair_phases"];
    let phase_sum: f64 = [
        "cohort_seconds",
        "fill_seconds",
        "residualize_seconds",
        "correlation_seconds",
        "regression_seconds",
    ]
    .iter()
    .map(|k| phases[k].as_f64().unwrap_or(0.0))
    .sum();
    assert!(
        phase_sum > 0.0,
        "phase attribution must record real time, got {phase_sum}"
    );

    let path = output_dir
        .join("metadata")
        .join(format!("pheno_assoc_run__{}.jsonl", summary.run_id));
    let content = std::fs::read_to_string(&path)?;
    let value: serde_json::Value =
        serde_json::from_str(content.lines().next().ok_or("empty metadata")?)?;
    let fit_seconds = value["analysis_specific"]["timing"]["fit_seconds"]
        .as_f64()
        .ok_or("no fit_seconds")?;
    assert!(
        phase_sum <= fit_seconds * threads,
        "phase sum {phase_sum}s exceeds fit_seconds {fit_seconds}s x {threads} workers, \
         which means the phase timers are double-counting"
    );

    // Both axes stream, so both must have recorded at least one load, and a load
    // must never be credited to the wrong axis.
    let io = &profile["block_io"];
    assert!(io["predictor_loads"].as_u64().unwrap_or(0) > 0);
    assert!(io["response_loads"].as_u64().unwrap_or(0) > 0);

    // The staging write-amplification evidence: rows offered vs files created.
    let staging = &profile["staging"];
    assert_eq!(
        staging["store_batch_rows"].as_u64(),
        Some(summary.rows_written as u64),
        "every row should pass through a timed store_batch"
    );
    assert!(
        staging["staged_files_written"].as_u64().unwrap_or(0) > 0,
        "staged files must be counted"
    );
    assert!(staging["finalize"]["total_seconds"].as_f64().is_some());

    // Saturation observables must describe the pool that actually ran.
    let saturation = &profile["saturation"];
    assert!(saturation["rayon_threads"].as_u64().unwrap_or(0) > 0);
    assert!(saturation["blocks_fit"].as_u64().unwrap_or(0) > 0);

    Ok(())
}

/// The distribution sidecar lands beside the run metadata and carries per-axis
/// rows whose pair counts reconcile with the run's row count.
#[test]
#[cfg(feature = "pheno-assoc-profiling")]
fn profiling_build_writes_a_reconciling_distribution_artifact() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let (predictor_dir, response_dir, covariate_dir, output_dir) = setup_trio(temp.path())?;
    let summary = run_pheno_assoc(base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::ErrorIfExists,
    ))?;

    let path = output_dir
        .join("metadata")
        .join(format!("pheno_assoc_profile__{}.json", summary.run_id));
    let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;

    // Each axis partitions the same pair set, so each axis's pair counts must sum
    // to the run's row count. This catches a column being dropped from, or
    // double-counted in, the distribution.
    for axis in ["per_response", "per_predictor"] {
        let rows = doc[axis].as_array().ok_or("axis rows missing")?;
        assert!(!rows.is_empty(), "{axis} must have rows");
        let pairs: u64 = rows.iter().map(|r| r["pairs"].as_u64().unwrap_or(0)).sum();
        assert_eq!(
            pairs, summary.rows_written as u64,
            "{axis} pair counts must partition the run's rows"
        );
        // Per-fit cost is the mean over pairs, never the accumulated total.
        for row in rows {
            let total = row["total_seconds"].as_f64().unwrap_or(0.0);
            let mean = row["mean_pair_seconds"].as_f64().unwrap_or(0.0);
            let n = row["pairs"].as_u64().unwrap_or(0);
            assert!(
                (mean * n as f64 - total).abs() < 1e-9,
                "mean_pair_seconds x pairs must equal total_seconds for {}",
                row["id"]
            );
            assert!(
                row["max_pair_seconds"].as_f64().unwrap_or(0.0) <= total + 1e-9,
                "a single pair cannot cost more than the column's total"
            );
        }
    }

    // The response axis carries case counts so a slow response is explainable;
    // the responses in this fixture include binary columns.
    assert!(
        doc["per_response"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r.get("n_cases").is_some()),
        "binary responses must carry a case count"
    );

    assert!(doc["slowest_pairs"]
        .as_array()
        .is_some_and(|s| !s.is_empty()));
    Ok(())
}
