// Included into `pheno_assoc_integration`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

/// A multi-file input must contribute every file's samples to the master
/// intersection, not just one file's.
///
/// # Regression
///
/// `read_sample_ids` resolved the master sample order from
/// `list_parquet_files(...).first()` — a single file — while the column loaders
/// iterate *every* file. A wide matrix sharded across N parquet files therefore
/// fit on only the samples present in whichever file came first, silently
/// dropping the rest of the cohort. No error was raised anywhere: the run
/// reported a plausible `intersected_sample_count` and correct-looking rows, just
/// computed on a fraction of the data.
///
/// Two things made this severe rather than cosmetic. `list_parquet_files` builds
/// its list with `fs::read_dir`, which is **unordered**, so "first" is filesystem
/// order — the same inputs could silently fit on different cohorts on different
/// machines, or after a copy. And a real 6-file 452,401-sample matrix was observed
/// fitting on 13,976 samples (3.1%) because a small shard happened to sort first.
///
/// This fixture reproduces the shape that triggers it: three shards of unequal
/// size where the smallest is not the one a sorted order would pick first.
#[test]
fn multi_file_inputs_intersect_samples_across_every_shard() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let predictor_dir = root.join("predictors");
    let response_dir = root.join("responses");
    let covariate_dir = root.join("covariates");
    let output_dir = root.join("out");

    // 30 samples split 5 / 20 / 5 across three shards. Any single-shard read of
    // the sample axis yields at most 20, so the assertion below cannot pass by
    // accident regardless of which shard is visited first.
    let shards: [(&str, usize, usize); 3] = [
        ("part-b.parquet", 0, 5),
        ("part-a.parquet", 5, 25),
        ("part-c.parquet", 25, 30),
    ];
    let n_total = 30usize;

    for (file, lo, hi) in shards {
        let ids: Vec<String> = (lo..hi).map(|i| format!("s{i:03}")).collect();
        let pred: Vec<f64> = (lo..hi).map(|i| (i % 7) as f64).collect();
        let resp: Vec<f64> = (lo..hi).map(|i| (i % 5) as f64 * 1.5).collect();
        let age: Vec<f64> = (lo..hi).map(|i| 40.0 + (i % 11) as f64).collect();

        write_parquet(
            &predictor_dir,
            file,
            DataFrame::new_infer_height(vec![
                Series::new("person_id".into(), ids.clone()).into(),
                Series::new("p0".into(), pred).into(),
            ])?,
        )?;
        write_parquet(
            &response_dir,
            file,
            DataFrame::new_infer_height(vec![
                Series::new("person_id".into(), ids.clone()).into(),
                Series::new("r0".into(), resp).into(),
            ])?,
        )?;
        write_parquet(
            &covariate_dir,
            file,
            DataFrame::new_infer_height(vec![
                Series::new("person_id".into(), ids).into(),
                Series::new("age".into(), age).into(),
            ])?,
        )?;
    }

    let mut config = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::ErrorIfExists,
    );
    // Below the shard sizes, so a truncated cohort still produces a row rather
    // than an `insufficient_samples` failure — the bug must surface as a wrong
    // sample count, not as an error that masks it.
    config.min_samples = Some(3);
    let summary = run_pheno_assoc(config)?;

    assert_eq!(
        summary.n_master_samples, n_total,
        "master intersection must span all three shards ({n_total} samples), not \
         just the one `list_parquet_files` happened to return first"
    );

    // And the fit must actually use them: the emitted row's `n_samples` is the
    // per-pair complete-case cohort, which here is every sample.
    let results = read_results(&output_dir)?;
    assert_eq!(results.height(), 1, "1 predictor x 1 response");
    let n_samples = results.column("n_samples")?.u32()?.get(0);
    assert_eq!(
        n_samples,
        Some(n_total as u32),
        "the fitted cohort must include every shard's samples"
    );

    Ok(())
}

/// End-to-end contract for the correlation preflight gate, through the real engine
/// and the real parquet output.
///
/// The fixture is two binary predictors against one binary response, chosen so
/// the gate must make opposite decisions about them:
///
/// - `bin_null` is independent of the response by construction (its 2x2 is
///   balanced), so every statistic is null and it is declined;
/// - `bin_strong` agrees with the response on all but a handful of samples, so
///   every statistic is far below any sane threshold and it is fitted.
///
/// A test with only one of those would pass on a gate that declined everything (or
/// nothing), which is the failure mode worth guarding.
///
/// The gate is configured with all three terms so the OR semantics are exercised
/// end to end: the declined pair requires unanimity across the terms that voted,
/// and the fitted one needs only one dissent.
#[test]
fn the_correlation_gate_declines_the_null_pair_and_fits_the_associated_one(
) -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let covariate_dir = tmp.path().join("covariates");
    let output_dir = tmp.path().join("out");

    let ids = sample_ids();
    // Response: first half cases, second half controls.
    let response: Vec<i64> = (0..N).map(|i| i64::from(i < N / 2)).collect();
    // Independent predictor: alternates every sample, so it splits each response
    // half evenly and the cross-tab is 100/100/100/100.
    let bin_null: Vec<i64> = (0..N).map(|i| (i % 2) as i64).collect();
    // Strongly associated predictor: equals the response except on 10 samples,
    // which keeps every cell populated (so it is neither separated nor
    // degenerate) while making the association overwhelming.
    let bin_strong: Vec<i64> = (0..N)
        .map(|i| {
            let flip = i % 40 == 0;
            i64::from((i < N / 2) ^ flip)
        })
        .collect();

    write_parquet(
        &predictor_dir,
        "predictors.parquet",
        DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids.clone()).into(),
            Series::new("bin_null".into(), bin_null).into(),
            Series::new("bin_strong".into(), bin_strong).into(),
        ])?,
    )?;
    write_parquet(
        &response_dir,
        "responses.parquet",
        DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids.clone()).into(),
            Series::new("bt".into(), response).into(),
        ])?,
    )?;
    let age: Vec<f64> = (0..N).map(|i| (i % 50) as f64).collect();
    write_parquet(
        &covariate_dir,
        "covariates.parquet",
        DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids).into(),
            Series::new("age".into(), age).into(),
        ])?,
    )?;

    let mut config = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::ErrorIfExists,
    );
    config.correlation_gate_adjusted_p = Some(0.10);
    config.correlation_gate_unadjusted_p = Some(0.10);
    config.correlation_gate_fisher_p = Some(0.10);
    let summary = run_pheno_assoc(config)?;

    let results = read_results(&output_dir)?;
    assert_eq!(results.height(), 2, "2 predictors x 1 response");

    let predictor_ids = results.column("predictor_id")?.str()?;
    let error_kinds = results.column("error_kind")?.str()?;
    let fisher_ps = results.column("fisher_p")?.f64()?;
    let p_values = results.column("p_value")?.f64()?;
    let r_unadjusted = results.column("r_unadjusted")?.f64()?;
    let p_adjusted = results.column("p_adjusted")?.f64()?;
    let error_details = results.column("error_details")?.str()?;

    let mut screened = 0;
    let mut fitted = 0;
    for row in 0..results.height() {
        let predictor = predictor_ids.get(row).expect("predictor_id is non-null");
        let fisher_p = fisher_ps.get(row).unwrap_or_else(|| {
            panic!(
                "{predictor}: every binary x binary row carries fisher_p, whatever \
                 the gate decided about it"
            )
        });
        assert!(
            r_unadjusted.get(row).is_some(),
            "{predictor}: the unadjusted correlation survives onto either row"
        );
        assert!(
            p_adjusted.get(row).is_some(),
            "{predictor}: and so does the adjusted one, which is the term the gate \
             leans on hardest"
        );
        match predictor {
            "bin_null" => {
                screened += 1;
                assert_eq!(
                    error_kinds.get(row),
                    Some("preflight_screened"),
                    "an independent pair must be declined"
                );
                assert!(
                    fisher_p >= 0.10,
                    "and every voting term must agree, including Fisher: {fisher_p}"
                );
                let adjusted = p_adjusted.get(row).expect("checked above");
                assert!(
                    adjusted >= 0.10,
                    "the adjusted term is what would have rescued it, so it too \
                     must find nothing: {adjusted}"
                );
                assert_eq!(
                    p_values.get(row),
                    None,
                    "a declined pair produces no estimate"
                );
                let details = error_details
                    .get(row)
                    .expect("a declined row explains itself");
                for term in ["p_adjusted", "p_unadjusted", "fisher_p"] {
                    assert!(
                        details.contains(term),
                        "the row must name each term it was judged on: {details}"
                    );
                }
            }
            "bin_strong" => {
                fitted += 1;
                assert_eq!(
                    error_kinds.get(row),
                    None,
                    "a strongly associated pair must be fitted"
                );
                assert!(
                    fisher_p < 0.10,
                    "and must have passed the gate on its real p: {fisher_p}"
                );
                assert!(
                    p_values.get(row).is_some(),
                    "with an adjusted estimate beside its marginal p"
                );
            }
            other => panic!("unexpected predictor {other}"),
        }
    }
    assert_eq!((screened, fitted), (1, 1));

    // The declined pair is counted as a diagnostic, not a failure: an operator
    // watching failures must not see a healthy screened run as a broken one.
    assert_eq!(
        summary.error_counts.get("preflight_screened"),
        Some(&1),
        "screened pairs reach the ledger with no new counting code"
    );

    // And the run records the gate it used, so the output set documents its own
    // coverage rather than leaving a consumer to guess why rows are missing.
    let metadata_path = output_dir
        .join("metadata")
        .join(format!("pheno_assoc_run__{}.jsonl", summary.run_id));
    let content = std::fs::read_to_string(&metadata_path)?;
    let line = content.lines().next().ok_or("empty metadata file")?;
    let value: serde_json::Value = serde_json::from_str(line)?;
    let analysis = &value["analysis_specific"];
    let gate = &analysis["parameters"]["correlation_gate"];
    for term in ["adjusted_p", "unadjusted_p", "fisher_p"] {
        assert_eq!(
            gate[term].as_f64(),
            Some(0.10),
            "every configured term must be recorded, not only the ones that fired"
        );
    }
    assert_eq!(
        analysis["exception_summary"]["diagnostics_per_kind"]["preflight_screened"].as_u64(),
        Some(1),
        "the structured summary must carry diagnostics, not only the flat counts"
    );
    assert_eq!(
        analysis["exception_summary"]["work_units_with_failures"].as_u64(),
        Some(0),
        "a screened pair is not a failure"
    );

    Ok(())
}

/// `fisher_p` is populated on **every** binary x binary row, including the two
/// degenerate shapes that are otherwise null, and `error_kind` is what still tells the
/// three dispositions apart.
///
/// Run end to end rather than as a unit test because the claim is about the written
/// row: a null and a `1.0` are indistinguishable in a summary, and the earlier
/// behaviour was precisely that a separated or constant-axis row carried no value at
/// all. The three pairs share one response, so they land in one partition and one
/// file — which also makes this the row set that would expose an accidentally
/// cohort-scoped `response_sd` (it must be constant across the file).
#[test]
fn every_binary_pair_carries_a_fisher_p_while_error_kind_still_separates_them(
) -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let covariate_dir = tmp.path().join("covariates");
    let output_dir = tmp.path().join("out");

    let ids = sample_ids();
    // First half cases.
    let response: Vec<i64> = (0..N).map(|i| i64::from(i < N / 2)).collect();
    // Identical to the response: complete separation on both off-diagonal cells.
    let bin_separated = response.clone();
    // No variation at all: an empty predictor margin, so the support collapses and
    // the kernel returns exactly 1.0.
    let bin_constant: Vec<i64> = vec![0; N];
    // Strongly but not perfectly associated: every cell populated, so it is neither
    // separated nor degenerate and it fits.
    let bin_ordinary: Vec<i64> = (0..N)
        .map(|i| i64::from((i < N / 2) ^ (i % 40 == 0)))
        .collect();

    write_parquet(
        &predictor_dir,
        "predictors.parquet",
        DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids.clone()).into(),
            Series::new("bin_separated".into(), bin_separated).into(),
            Series::new("bin_constant".into(), bin_constant).into(),
            Series::new("bin_ordinary".into(), bin_ordinary).into(),
        ])?,
    )?;
    write_parquet(
        &response_dir,
        "responses.parquet",
        DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids.clone()).into(),
            Series::new("bt".into(), response).into(),
        ])?,
    )?;
    let age: Vec<f64> = (0..N).map(|i| (i % 50) as f64).collect();
    write_parquet(
        &covariate_dir,
        "covariates.parquet",
        DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids).into(),
            Series::new("age".into(), age).into(),
        ])?,
    )?;

    let mut config = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::ErrorIfExists,
    );
    // Off, so the separated pair surfaces as the `separation` failure rather than
    // being absorbed by the OLS fallback exception.
    config.logistic_ols_fallback = false;
    run_pheno_assoc(config)?;

    let results = read_results(&output_dir)?;
    assert_eq!(results.height(), 3, "3 predictors x 1 response");

    let predictor_ids = results.column("predictor_id")?.str()?;
    let mut seen = std::collections::BTreeMap::new();
    for row in 0..results.height() {
        let predictor = predictor_ids.get(row).expect("predictor_id is non-null");
        let fisher_p = f64_at(&results, "fisher_p", row).unwrap_or_else(|| {
            panic!(
                "{predictor}: a binary x binary pair always has a 2x2, so it always \
                 carries fisher_p -- whatever its table's shape"
            )
        });
        let error_kind = str_at(&results, "error_kind", row);
        seen.insert(predictor.to_string(), (error_kind.clone(), fisher_p));

        assert_eq!(
            str_at(&results, "response_type", row).as_deref(),
            Some("binary"),
            "{predictor}: the response axis reports its own type on every row shape"
        );
        assert_eq!(
            str_at(&results, "predictor_type", row).as_deref(),
            Some("binary"),
            "{predictor}"
        );
    }

    // Each disposition is distinct, and each carries its own real Fisher value.
    let (separated_kind, separated_p) = seen["bin_separated"].clone();
    assert_eq!(
        separated_kind.as_deref(),
        Some("separation"),
        "an identical predictor is complete separation"
    );
    assert!(
        separated_p < 1e-100,
        "the empty cells are on the overwhelming side here, so the p is tiny -- \
         which is exactly why it must be read alongside `error_kind` rather than as \
         evidence: {separated_p:e}"
    );

    let (constant_kind, constant_p) = seen["bin_constant"].clone();
    assert!(
        constant_kind.is_some() && constant_kind.as_deref() != Some("preflight_screened"),
        "a constant predictor keeps a real degeneracy diagnosis: {constant_kind:?}"
    );
    assert_eq!(
        constant_p, 1.0,
        "an empty margin collapses the support to one point, so the kernel returns \
         exactly 1.0 -- reported, and never handed to a gate"
    );

    let (ordinary_kind, ordinary_p) = seen["bin_ordinary"].clone();
    assert_eq!(
        ordinary_kind, None,
        "the well-populated pair fits cleanly: {ordinary_kind:?}"
    );
    assert!(
        ordinary_p < 1e-10,
        "and its marginal table shows the association: {ordinary_p:e}"
    );

    // The three values are mutually distinct, which is what rules out a placeholder
    // being written for the degenerate shapes.
    assert!(
        separated_p != constant_p && constant_p != ordinary_p && separated_p != ordinary_p,
        "each row reports its own table's p: {separated_p:e}, {constant_p}, \
         {ordinary_p:e}"
    );

    // Master-scoping signature: `response_mean` / `response_sd` describe the response
    // column, so they are identical on all three rows even though the three pairs
    // have different cohorts and wildly different dispositions. A cohort-scoped
    // implementation would vary here (and would have to be null on a no-fit row).
    let response_means: Vec<Option<f64>> = (0..results.height())
        .map(|row| f64_at(&results, "response_mean", row))
        .collect();
    let response_sds: Vec<Option<f64>> = (0..results.height())
        .map(|row| f64_at(&results, "response_sd", row))
        .collect();
    assert_eq!(
        response_means[0],
        Some(0.5),
        "the master case rate: half the cohort are cases"
    );
    for row in 1..results.height() {
        assert_eq!(
            response_means[row], response_means[0],
            "response_mean is a property of the column, so it is invariant across \
             every row the response appears in"
        );
        assert_eq!(
            response_sds[row], response_sds[0],
            "and so is response_sd -- the invariance is what keeps `beta` on one \
             unit across the matrix"
        );
    }
    assert!(
        response_sds[0].is_some_and(|sd| sd > 0.0),
        "a 0/1 column with both classes present has a positive SD: {:?}",
        response_sds[0]
    );

    Ok(())
}

/// Separated-pair case, written through the engine rather than the in-memory fitter.
///
/// A predictor identical to a binary response is complete separation. With the
/// production default fallback on, the row keeps `logistic_ols_fallback` and
/// the separation detail, and every column a consumer would rank on is null.
/// Before the fix this row was `beta = 1`, `se = 0`, `p` at the reporting
/// floor, `r = r2 = 1`.
#[test]
fn a_completely_separated_fallback_row_nulls_rankable_numerics() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let output_dir = tmp.path().join("out");

    let ids = sample_ids();
    let response: Vec<i64> = (0..N).map(|i| i64::from(i < 86)).collect();
    let predictor = response.clone();

    write_parquet(
        &predictor_dir,
        "predictors.parquet",
        DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids.clone()).into(),
            Series::new("opcs".into(), predictor).into(),
        ])?,
    )?;
    write_parquet(
        &response_dir,
        "responses.parquet",
        DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids).into(),
            Series::new("dx".into(), response).into(),
        ])?,
    )?;

    let mut config = base_config(
        &predictor_dir,
        &response_dir,
        &predictor_dir,
        &output_dir,
        WriteMode::ErrorIfExists,
    );
    config.covariate_data_path = None;
    config.covariate_list = None;
    config.logistic_ols_fallback = true;
    run_pheno_assoc(config)?;

    let results = read_results(&output_dir)?;
    assert_eq!(results.height(), 1);
    assert_eq!(
        str_at(&results, "error_kind", 0).as_deref(),
        Some("logistic_ols_fallback")
    );
    let details = str_at(&results, "error_details", 0).expect("detail");
    assert!(
        details.contains("perfect separation") && details.contains("p1r0=0"),
        "{details}"
    );
    for col in [
        "beta",
        "standard_error",
        "p_value",
        "test_statistic",
        "r_unadjusted",
        "r2_unadjusted",
        "p_unadjusted",
        "r_adjusted",
        "r2_adjusted",
        "p_adjusted",
        "odds_ratio",
    ] {
        assert_eq!(
            f64_at(&results, col, 0),
            None,
            "{col} must be null on a completely separated fallback"
        );
    }
    assert_eq!(str_at(&results, "estimator", 0), None);
    assert!(
        f64_at(&results, "fisher_p", 0).is_some(),
        "fisher_p stays, as a description of the empty cell"
    );
    assert_eq!(u32_at(&results, "n_response_cases", 0), Some(86));
    assert_eq!(u32_at(&results, "n_predictor_cases", 0), Some(86));

    Ok(())
}

/// The operator footgun, end to end: an **adjusted-only** gate on a
/// **covariate-free** run declines nothing and costs full compute.
///
/// `GateStatistics::adjusted_p` is deliberately sourced from
/// `covariate_adjusted_stat`, which is `None` for an intercept-only design —
/// otherwise the gate would compare the *marginal* Pearson p against the
/// adjusted term's threshold, silently becoming the marginal gate that was
/// measured to discard 152 real findings. So on a run with no covariates the
/// only configured term can never vote, the gate fails open, and every pair is
/// fitted at full cost while the CLI flag suggests screening is happening.
///
/// `correlation_gate.rs` proves the fail-open rule on a `GateStatistics` value.
/// This test proves the *consequence* through `run_pheno_assoc`, on a fixture
/// built to be discriminating: `bin_null`'s 2x2 is perfectly balanced, so the
/// `p_adjusted` column this run *does* emit (≈1.0) sits above the configured
/// 0.10 threshold. A regression that switched the gate back to `stat()` would
/// therefore read that column and screen the pair out, flipping the assertions
/// below rather than passing quietly.
///
/// Note the deliberate asymmetry it pins down: the `p_adjusted` **column** is
/// populated here — for reporting, an intercept-only design's adjusted columns
/// are its unadjusted ones — while the **gate** sees nothing. Column presence is
/// not gate availability.
///
/// The threshold is also recorded in the metadata sidecar, which is the only
/// artifact that distinguishes this configured-but-inert gate from no gate at
/// all — a consumer seeing zero declines needs it to tell "screening found
/// nothing" from "screening could not run".
#[test]
fn an_adjusted_only_gate_on_a_covariate_free_run_declines_nothing() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let output_dir = tmp.path().join("out");

    let ids = sample_ids();
    let response: Vec<i64> = (0..N).map(|i| i64::from(i < N / 2)).collect();
    // Same independent predictor the three-way gate test declines: its 2x2 is
    // 100/100/100/100, so its marginal terms are maximally null.
    let bin_null: Vec<i64> = (0..N).map(|i| (i % 2) as i64).collect();
    let bin_strong: Vec<i64> = (0..N)
        .map(|i| {
            let flip = i % 40 == 0;
            i64::from((i < N / 2) ^ flip)
        })
        .collect();

    write_parquet(
        &predictor_dir,
        "predictors.parquet",
        DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids.clone()).into(),
            Series::new("bin_null".into(), bin_null).into(),
            Series::new("bin_strong".into(), bin_strong).into(),
        ])?,
    )?;
    write_parquet(
        &response_dir,
        "responses.parquet",
        DataFrame::new_infer_height(vec![
            Series::new("person_id".into(), ids).into(),
            Series::new("bt".into(), response).into(),
        ])?,
    )?;

    let mut config = base_config(
        &predictor_dir,
        &response_dir,
        // Unused: the covariate inputs are cleared immediately below.
        &predictor_dir,
        &output_dir,
        WriteMode::ErrorIfExists,
    );
    // The intercept-only design that makes the adjusted term unavailable.
    config.covariate_data_path = None;
    config.covariate_list = None;
    // Only the adjusted term. The other two are left off precisely because
    // either one would have declined `bin_null`.
    config.correlation_gate_adjusted_p = Some(0.10);
    let summary = run_pheno_assoc(config)?;

    let results = read_results(&output_dir)?;
    assert_eq!(results.height(), 2, "2 predictors x 1 response");

    let predictor_ids = results.column("predictor_id")?.str()?;
    let error_kinds = results.column("error_kind")?.str()?;
    let p_values = results.column("p_value")?.f64()?;
    let p_adjusted = results.column("p_adjusted")?.f64()?;

    let mut saw_null_column_above_threshold = false;
    for row in 0..results.height() {
        let predictor = predictor_ids.get(row).expect("predictor_id is non-null");
        assert_eq!(
            error_kinds.get(row),
            None,
            "{predictor}: the gate could not vote, so no pair may be screened out"
        );
        assert!(
            p_values.get(row).is_some(),
            "{predictor}: every pair paid for its full regression"
        );
        // The `p_adjusted` *column* is populated on a covariate-free run — for
        // reporting, an intercept-only design's adjusted columns are the
        // unadjusted ones (`AdjustedCorrelation::NotApplicable`). The gate reads
        // `covariate_adjusted_stat`, which is `None` here, so the column and the
        // gate deliberately disagree. That is the trap this test pins down.
        let adjusted = p_adjusted.get(row).unwrap_or_else(|| {
            panic!("{predictor}: the adjusted column still reports the marginal value")
        });
        if predictor == "bin_null" {
            assert!(
                adjusted >= 0.10,
                "the fixture is only discriminating if the reported column would \
                 itself have declined this pair: {adjusted}"
            );
            saw_null_column_above_threshold = true;
        }
    }
    assert!(
        saw_null_column_above_threshold,
        "bin_null must be present, or the test proves nothing about what the \
         gate declined to read"
    );

    assert_eq!(
        summary.error_counts.get("preflight_screened"),
        None,
        "an inert gate must produce no screened pairs at all"
    );
    assert_eq!(
        summary.rows_written, 2,
        "and the full grid must still be written"
    );

    // The sidecar is what makes the inert gate diagnosable.
    let metadata_path = output_dir
        .join("metadata")
        .join(format!("pheno_assoc_run__{}.jsonl", summary.run_id));
    let content = std::fs::read_to_string(&metadata_path)?;
    let line = content.lines().next().ok_or("empty metadata file")?;
    let value: serde_json::Value = serde_json::from_str(line)?;
    let gate = &value["analysis_specific"]["parameters"]["correlation_gate"];
    assert_eq!(
        gate["adjusted_p"].as_f64(),
        Some(0.10),
        "the configured threshold must be recorded even though it never fired"
    );
    for term in ["unadjusted_p", "fisher_p"] {
        assert!(
            gate[term].is_null(),
            "{term} was not configured, so it must not appear as a threshold"
        );
    }

    Ok(())
}
