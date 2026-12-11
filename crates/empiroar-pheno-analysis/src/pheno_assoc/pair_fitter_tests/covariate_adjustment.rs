#[test]
fn linear_pair_recovers_planted_signal() {
    let n = 50;
    let predictor: Vec<f64> = (0..n).map(|i| i as f64 / 10.0).collect();
    let response: Vec<f64> = predictor.iter().map(|&p| 1.0 + 2.0 * p).collect();

    let res = Pair::linear(predictor, response).fit();
    assert_eq!(res.test_type, TestType::Linear);
    assert_eq!(res.predictor_type, ColumnKind::Quantitative);
    assert!(res.error_kind.is_none());
    assert!((res.beta.unwrap() - 2.0).abs() < 1e-6);
    // Correlation fields always present.
    assert!(res.r_unadjusted.is_some());
    assert!(res.r_adjusted.is_some());
    // No covariates => adjusted equals unadjusted.
    assert!((res.r_adjusted.unwrap() - res.r_unadjusted.unwrap()).abs() < 1e-9);
}

/// Restricting the fit to a subset of covariate columns must be exactly
/// equivalent to never having supplied the dropped columns at all. If it is
/// not, screening changes estimates rather than just rescuing them.
#[test]
fn kept_covariate_subset_matches_a_design_built_from_only_those_columns() {
    let n = 60;
    let predictor: Vec<f64> = (0..n).map(|i| (i % 7) as f64 + i as f64 / 11.0).collect();
    let age: Vec<f64> = (0..n).map(|i| 30.0 + (i % 13) as f64).collect();
    let noise: Vec<f64> = (0..n).map(|i| ((i * 5) % 9) as f64).collect();
    let response: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * predictor[i] + 0.3 * age[i])
        .collect();

    // Fit [age, noise] but keep only column 0 (age)...
    let sliced = Pair::linear(predictor.clone(), response.clone())
        .with_covariates(covariate_design(&[age.clone(), noise]))
        .with_kept_covariates(vec![0])
        .fit();
    // ...and compare against a design that only ever contained age.
    let reference = Pair::linear(predictor, response)
        .with_covariates(covariate_design(&[age]))
        .fit();

    assert!(sliced.error_kind.is_none());
    assert_eq!(
        sliced.beta, reference.beta,
        "a sliced design must produce bit-identical estimates to the \
             equivalent narrower design"
    );
    assert_eq!(sliced.standard_error, reference.standard_error);
    assert_eq!(sliced.p_value, reference.p_value);
    assert_eq!(sliced.r_adjusted, reference.r_adjusted);
}

/// The unscreened path (`kept_covariate_indices: None`) must be identical to
/// passing the full identity selection, so the flag-off default cannot
/// change any number.
#[test]
fn no_selection_matches_the_full_identity_selection() {
    let n = 45;
    let predictor: Vec<f64> = (0..n).map(|i| (i % 5) as f64 * 1.5).collect();
    let age: Vec<f64> = (0..n).map(|i| 40.0 + (i % 11) as f64).collect();
    let sex: Vec<f64> = (0..n).map(|i| f64::from(i % 2 == 0)).collect();
    let response: Vec<f64> = (0..n)
        .map(|i| 0.5 * predictor[i] + 0.2 * age[i] + sex[i])
        .collect();
    let design = covariate_design(&[age, sex]);

    let implicit = Pair::linear(predictor.clone(), response.clone())
        .with_covariates(design.clone())
        .fit();
    let explicit = Pair::linear(predictor, response)
        .with_covariates(design)
        .with_kept_covariates(vec![0, 1])
        .fit();

    assert_eq!(implicit.beta, explicit.beta);
    assert_eq!(implicit.standard_error, explicit.standard_error);
    assert_eq!(implicit.p_value, explicit.p_value);
}

/// Independent oracle: fit the full design `[1, covariates..., predictor]`
/// with the crate OLS solver and read off the predictor coefficient. Used
/// to pin the pair-fitter's FWL slope against a from-scratch full fit.
fn full_ols_predictor_coefficient(
    predictor: &[f64],
    response: &[f64],
    covariates: &Array2<f64>,
) -> f64 {
    use empiroar_regression::{coefficient_inference, ols_solve};

    let n = predictor.len();
    let n_cov = covariates.ncols();
    let predictor_col = 1 + n_cov;
    let mut x = Array2::<f64>::zeros((n, predictor_col + 1));
    for i in 0..n {
        x[[i, 0]] = 1.0;
        for c in 0..n_cov {
            x[[i, 1 + c]] = covariates[[i, c]];
        }
        x[[i, predictor_col]] = predictor[i];
    }
    let y = Array1::from(response.to_vec());
    let fit = ols_solve(x.view(), y.view()).expect("full OLS solves");
    coefficient_inference(&fit, x.view(), y.view(), predictor_col, NO_FLOOR)
        .expect("coefficient inference")
        .beta
}

/// With a covariate that drives both axes, the adjusted (partial)
/// correlation must shrink toward zero relative to the inflated unadjusted
/// correlation. This is the only path that exercises the covariate branch
/// of `correlation_bundle` end-to-end through the fitter.
#[test]
fn covariate_adjustment_shrinks_the_correlation() {
    let z: [f64; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    // Predictor and response are both ~linear in z, so raw correlation is
    // near 1; conditioning on z should collapse the association.
    let predictor: Vec<f64> = z.iter().map(|&zi| zi + 0.03 * (zi * 1.3).sin()).collect();
    let response: Vec<f64> = z
        .iter()
        .map(|&zi| 2.0 * zi + 0.03 * (zi * 0.7).cos())
        .collect();
    let cov = covariate_design(&[z.to_vec()]);

    let res = Pair::linear(predictor, response).with_covariates(cov).fit();

    assert_eq!(res.error_kind, None);
    let r_unadj = res.r_unadjusted.expect("unadjusted r");
    let r_adj = res.r_adjusted.expect("adjusted r");
    assert!(r_unadj > 0.99, "raw correlation inflated by z: {r_unadj}");
    assert!(
        r_adj.abs() < r_unadj,
        "adjusted correlation must shrink after conditioning on z (unadj {r_unadj}, adj {r_adj})"
    );
}

/// The pair-fitter's covariate-adjusted beta (FWL slope) must equal an
/// independent full-design OLS fit of `y ~ [1, covariate, predictor]`.
#[test]
fn covariate_adjusted_beta_matches_full_ols_fit() {
    // Predictor and covariate are distinct signals so the design is well
    // conditioned; response has a known partial dependence on each.
    let predictor = vec![0.4, 1.1, 1.9, 3.2, 3.8, 5.1, 6.0, 6.7];
    let covariate = vec![2.0, 1.0, 3.0, 0.5, 2.5, 1.5, 3.5, 2.2];
    let response: Vec<f64> = (0..predictor.len())
        .map(|i| 1.0 + 1.5 * predictor[i] - 0.8 * covariate[i])
        .collect();
    let cov = covariate_design(&[covariate]);

    let res = Pair::linear(predictor.clone(), response.clone())
        .with_covariates(cov.clone())
        .fit();

    let expected = full_ols_predictor_coefficient(&predictor, &response, &cov);
    let beta = res.beta.expect("beta present");
    assert!(
        (beta - expected).abs() < 1e-9,
        "FWL slope {beta} must match the full-design OLS coefficient {expected}"
    );
    // Response is an exact linear combination, so the recovered slope is the
    // planted 1.5 within numerical tolerance.
    assert!((beta - 1.5).abs() < 1e-9, "planted partial slope recovered");
}

/// A sample marked covariate-invalid must be excluded from the complete-case
/// cohort: `n_samples` drops by one and the fit matches the same fit run on
/// the explicitly reduced data.
#[test]
fn covariate_invalid_sample_is_dropped_from_the_cohort() {
    let predictor = vec![0.4, 1.1, 1.9, 3.2, 3.8, 5.1, 6.0, 6.7];
    let covariate = vec![2.0, 1.0, 3.0, 0.5, 2.5, 1.5, 3.5, 2.2];
    let response: Vec<f64> = (0..predictor.len())
        .map(|i| 1.0 + 1.5 * predictor[i] - 0.8 * covariate[i])
        .collect();
    let cov = covariate_design(std::slice::from_ref(&covariate));

    // Drop sample index 3 via covariate invalidity.
    let dropped = 3usize;
    let res = Pair::linear(predictor.clone(), response.clone())
        .with_covariates(cov)
        .with_covariate_invalid(dropped)
        .fit();

    assert_eq!(res.error_kind, None);
    assert_eq!(
        res.n_samples,
        predictor.len() as u32 - 1,
        "the covariate-invalid sample is excluded from the cohort"
    );

    // The fit must equal the same pair with that row physically removed.
    let keep = |v: &[f64]| -> Vec<f64> {
        v.iter()
            .enumerate()
            .filter(|(i, _)| *i != dropped)
            .map(|(_, &x)| x)
            .collect()
    };
    let reduced_cov = covariate_design(&[keep(&covariate)]);
    let expected =
        full_ols_predictor_coefficient(&keep(&predictor), &keep(&response), &reduced_cov);
    let beta = res.beta.expect("beta present");
    assert!(
        (beta - expected).abs() < 1e-9,
        "cohort fit {beta} must match the row-reduced full fit {expected}"
    );
}

/// Reusing one `PairFitBuffers` across a large-cohort pair and then a
/// smaller-cohort pair must not let stale rows from the larger cohort leak
/// into the smaller fit. The second fit through the shared buffer must equal
/// the same pair fit through a fresh buffer.
///
/// This pins the hot-path reuse contract (`rebuild` clears the index set and
/// `filled_n` slices the design), which is the exact invariant the
/// buffer-reuse optimization depends on.
#[test]
fn reused_buffers_do_not_leak_prior_cohort_rows() {
    // Both pairs share the same master sample count (8), as every pair in a
    // run does, so one buffer set sized for the master count serves both.
    let master_n = 8;
    let mut buffers = PairFitBuffers::new(master_n, 0);

    // First pair: full 8-sample cohort with a steep planted slope.
    let large_predictor: Vec<f64> = (0..master_n).map(|i| i as f64).collect();
    let large_response: Vec<f64> = large_predictor.iter().map(|&p| 10.0 * p).collect();
    let large = Pair::linear(large_predictor, large_response);
    let _ = large.fit_with(&mut buffers);

    // Second pair: a smaller cohort (drop the trailing 3 samples via
    // missingness on each axis) with a different planted slope. Its tail
    // rows in the shared design still hold the large pair's values.
    let mut small = Pair::linear(
        (0..master_n).map(|i| i as f64).collect(),
        (0..master_n).map(|i| 1.0 + 2.0 * i as f64).collect(),
    );
    small.predictor_missing[7] = true;
    small.response_missing[6] = true;
    small.predictor_missing[5] = true;

    let reused = small.fit_with(&mut buffers);
    let fresh = small.fit();

    assert_eq!(reused.error_kind, None);
    assert_eq!(
        reused.n_samples, 5,
        "cohort excludes the three dropped rows"
    );
    assert_eq!(
        reused.n_samples, fresh.n_samples,
        "reused-buffer cohort size must match a fresh fit"
    );
    assert_eq!(
        reused.beta, fresh.beta,
        "reused-buffer fit must be bit-identical to a fresh-buffer fit (no stale tail rows)"
    );
    assert_eq!(reused.standard_error, fresh.standard_error);
    assert_eq!(reused.test_statistic, fresh.test_statistic);
    assert_eq!(reused.r_unadjusted, fresh.r_unadjusted);
}

/// The logistic reuse path has its own wide-design buffer (`logistic_x`,
/// filled by `fill_logistic_design`) that the linear reuse test above never
/// touches, and with covariates present the wide design is `[1, cov..,
/// predictor]` so a stale tail *row* in `logistic_x` would corrupt a smaller
/// follow-on fit. Reuse one buffer set across a full-cohort logistic pair and
/// then a smaller-cohort logistic pair (both with a covariate) and require
/// the reused-buffer fit to be bit-identical to a fresh-buffer fit of the
/// same smaller pair.
///
/// Scope: **rows only**. Both pairs here fit the full covariate width, so
/// this cannot observe the returned view's *column* width. Stale trailing
/// columns under a narrowed design are covered by
/// `narrowing_composes_on_the_logistic_path_through_reused_buffers`.
#[test]
fn reused_buffers_do_not_leak_prior_cohort_rows_on_the_logistic_covariate_path() {
    let master_n = 12;
    // One covariate column, so the wide logistic design is [1, cov, pred]
    // and `fill_logistic_design` must place the predictor after the
    // covariate columns for exactly the filled rows.
    let mut buffers = PairFitBuffers::new(master_n, 1);

    // A separable-but-convergent design: predictor and covariate both nudge
    // the log-odds, and the labels are not perfectly separated (a couple of
    // deliberate flips) so IRLS converges rather than diverging.
    let predictor: Vec<f64> = (0..master_n).map(|i| i as f64 - 5.5).collect();
    let covariate: Vec<f64> = (0..master_n).map(|i| ((i * 3) % 7) as f64 - 3.0).collect();
    let response: Vec<f64> = (0..master_n)
        .map(|i| {
            let base = i >= master_n / 2;
            let flip = i == 2 || i == master_n - 3;
            f64::from(base ^ flip)
        })
        .collect();
    let cov = covariate_design(std::slice::from_ref(&covariate));

    let large = Pair::logistic(predictor.clone(), response.clone())
        .with_covariates(cov.clone())
        .with_min_samples(4)
        .with_logistic_ols_fallback(true);
    let _ = large.fit_with(&mut buffers);

    // Smaller cohort: drop the trailing three rows via missingness on each
    // axis. Their stale values still sit in the reused wide design's tail.
    let mut small = Pair::logistic(predictor, response)
        .with_covariates(cov)
        .with_min_samples(4)
        .with_logistic_ols_fallback(true);
    small.predictor_missing[master_n - 1] = true;
    small.response_missing[master_n - 2] = true;
    small.predictor_missing[master_n - 3] = true;

    let reused = small.fit_with(&mut buffers);
    let fresh = small.fit();

    // Guard that the fixture exercises the IRLS success path, not a
    // fallback/failure row: a converged logistic fit is the only path that
    // reads the wide `[1, cov, predictor]` design out of `logistic_x`, and
    // it is the only one that reports an odds ratio. If this ever degrades
    // to an OLS fallback the reuse assertion below would stop guarding the
    // wide-design slicing.
    assert_eq!(
        fresh.error_kind, None,
        "fixture must converge as logistic to exercise the wide design"
    );
    assert!(
        fresh.odds_ratio.is_some(),
        "a converged logistic fit reports an odds ratio (OLS fallback does not)"
    );
    assert_eq!(
        reused.n_samples, fresh.n_samples,
        "reused-buffer logistic cohort size must match a fresh fit"
    );
    assert_eq!(
        reused.n_samples,
        (master_n - 3) as u32,
        "cohort excludes the three dropped rows"
    );
    assert_eq!(reused.test_type, TestType::Logistic);
    assert_eq!(
        reused.error_kind, fresh.error_kind,
        "reused-buffer fit must reach the same fit disposition as a fresh fit"
    );
    assert_eq!(
        reused.beta, fresh.beta,
        "reused-buffer logistic fit must be bit-identical to a fresh-buffer fit (no stale tail rows in the wide design)"
    );
    assert_eq!(reused.standard_error, fresh.standard_error);
    assert_eq!(reused.test_statistic, fresh.test_statistic);
    assert_eq!(reused.odds_ratio, fresh.odds_ratio);
    assert_eq!(reused.r_adjusted, fresh.r_adjusted);
}

/// A singular covariate design (a covariate collinear with the intercept)
/// makes the covariate residualization fail, so the regression cannot
/// produce an estimate and the row is a failure. But the unadjusted Pearson
/// correlation depends only on the raw cohort vectors, so it must still land
/// on the failure row rather than being discarded alongside the regression.
/// The adjusted correlation, which needs the (failed) residualization, must
/// be null.
#[test]
fn singular_covariate_design_keeps_unadjusted_correlation_on_failure_row() {
    // A constant covariate column is collinear with the intercept, so the
    // design `[1, covariate]` is rank deficient and residualization fails.
    let predictor = vec![0.4, 1.1, 1.9, 3.2, 3.8, 5.1, 6.0, 6.7];
    let response = vec![1.0, 2.1, 2.9, 4.2, 4.8, 6.1, 7.0, 7.9];
    let constant_covariate = vec![2.0; predictor.len()];
    let cov = covariate_design(std::slice::from_ref(&constant_covariate));

    let res = Pair::linear(predictor.clone(), response.clone())
        .with_covariates(cov)
        .with_min_samples(3)
        .fit();

    // The regression failed on the singular design.
    assert_eq!(
        res.error_kind.as_deref(),
        Some("singular_design"),
        "a covariate collinear with the intercept is a singular design"
    );
    assert!(res.beta.is_none(), "no estimate is produced");

    // The unadjusted correlation survives: it is the plain Pearson result of
    // the raw predictor/response, independent of the covariate design.
    let expected = pearson(
        ArrayView1::from(predictor.as_slice()),
        ArrayView1::from(response.as_slice()),
        NO_FLOOR,
    )
    .expect("pearson of the raw vectors");
    let r_unadj = res
        .r_unadjusted
        .expect("unadjusted correlation must survive a residualization failure");
    assert!(
        (r_unadj - expected.r).abs() < 1e-12,
        "unadjusted r {r_unadj} must equal the raw Pearson r {}",
        expected.r
    );
    assert!(res.r2_unadjusted.is_some());
    assert!(res.p_unadjusted.is_some());

    // The adjusted correlation needs the failed residualization, so it is
    // null — the failure is isolated to the covariate-adjusted axis.
    assert_eq!(
        res.r_adjusted, None,
        "adjusted correlation is dropped when residualization fails"
    );
    assert_eq!(res.r2_adjusted, None);
    assert_eq!(res.p_adjusted, None);
}

/// The regression slope and the adjusted correlation have *different*
/// degeneracy guards: both the FWL slope and the partial correlation
/// require the response residual to have variance. When the response is
/// exactly a linear function of the covariate it residualizes to ~zero, so
/// neither is identifiable.
///
/// This case produced the worst row in the output: `beta ~ 0`,
/// `se = 0`, `p ~ 1` with **no `error_kind` at all**, because
/// `predictor_slope` guarded only the predictor residual. A null adjusted
/// correlation was the sole hint. Now the row is an explicit
/// `degenerate_response` failure with null statistics.
///
/// The unadjusted Pearson — which never touches the residuals — still
/// stands, and that is what distinguishes `degenerate_response` from
/// `constant_response`: this response demonstrably varies, so calling it
/// constant would misdirect triage.
///
/// Self-covariate exclusion does NOT retire this case. It fires on *name
/// identity* between a fitted column and a covariate; here the response is
/// a differently-named column that merely happens to be an affine function
/// of the covariate, so no exclusion applies and the degenerate axis
/// remains reachable. The fixture deliberately leaves
/// `self_excluded_covariates` empty to assert exactly that.
#[test]
fn response_explained_by_covariate_fails_as_degenerate_response_keeping_unadjusted_correlation() {
    let covariate = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    // Response is an exact affine function of the covariate, so it
    // residualizes to ~0 and the partial correlation has no variance to
    // work with.
    let response: Vec<f64> = covariate.iter().map(|&z| 3.0 + 2.0 * z).collect();
    // Predictor varies and is not collinear with the covariate, so both the
    // FWL slope (predictor residual has variance) and the raw Pearson are
    // well defined.
    let predictor = vec![5.0, 1.0, 4.0, 2.0, 7.0, 3.0, 6.0, 0.0];
    let cov = covariate_design(std::slice::from_ref(&covariate));

    let pair = Pair::linear(predictor.clone(), response.clone())
        .with_covariates(cov)
        .with_min_samples(3);
    assert!(
        pair.self_exclusion().is_empty(),
        "this degeneracy must be reached WITHOUT self-exclusion: it is the \
             differently-named-collinear-covariate case, which stays reachable"
    );
    let res = pair.fit();

    // No slope is identifiable, so the row is an explicit failure rather
    // than the old silent beta=0 / se=0 / p=1 placeholder.
    assert_eq!(
        res.error_kind.as_deref(),
        Some("degenerate_response"),
        "a response with no residual variation has no identifiable slope"
    );
    assert_eq!(
        (
            res.beta,
            res.standard_error,
            res.p_value,
            res.test_statistic
        ),
        (None, None, None, None),
        "no placeholder statistics on an unidentifiable fit"
    );

    // The unadjusted correlation is the plain Pearson of the raw vectors and
    // survives regardless of the residualization.
    let expected = pearson(
        ArrayView1::from(predictor.as_slice()),
        ArrayView1::from(response.as_slice()),
        NO_FLOOR,
    )
    .expect("raw Pearson");
    let r_unadj = res.r_unadjusted.expect("unadjusted correlation present");
    assert!((r_unadj - expected.r).abs() < 1e-12);

    // The adjusted correlation is undefined for the same reason the slope
    // is: the response residual has no variance.
    assert_eq!(
        res.r_adjusted, None,
        "adjusted correlation is null when the response residualizes to zero variance"
    );
    assert_eq!(res.r2_adjusted, None);
    assert_eq!(res.p_adjusted, None);
}

/// A quantitative pair has no case/control split on either axis, so all four
/// count columns must be null rather than a meaningless threshold count.
#[test]
fn quantitative_pair_reports_no_case_control_counts() {
    let res = Pair::linear(vec![1.0, 2.0, 3.0, 4.0], vec![2.0, 4.1, 5.9, 8.0]).fit();
    assert_eq!(res.n_response_cases, None);
    assert_eq!(res.n_response_controls, None);
    assert_eq!(res.n_predictor_cases, None);
    assert_eq!(res.n_predictor_controls, None);
}

#[test]
fn insufficient_samples_yields_failure_row() {
    let res = Pair::linear(vec![1.0, 2.0], vec![1.0, 2.0]).fit();
    assert_eq!(res.error_kind.as_deref(), Some("insufficient_samples"));
    assert!(res.beta.is_none());
}

#[test]
fn logistic_separation_falls_back_to_ols_on_row() {
    let res = Pair::logistic(
        vec![-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, -2.5, 2.5],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0],
    )
    .fit();
    assert_eq!(res.test_type, TestType::Logistic);
    assert_eq!(res.error_kind.as_deref(), Some("logistic_ols_fallback"));
    assert!(res.beta.is_some());
    assert!(res.n_response_cases.is_some());
    // The exception row carries the stable prefix and the underlying IRLS
    // cause (formatted like a failure row), not just the prefix.
    let details = res.error_details.expect("exception details present");
    assert!(
        details.starts_with("Logistic IRLS failed; fell back to OLS: "),
        "details keep the stable prefix and separator: {details}"
    );
    assert!(
        details.len() > "Logistic IRLS failed; fell back to OLS: ".len(),
        "the underlying IRLS cause is appended, not discarded: {details}"
    );
}

/// A binary predictor against a quantitative response is a two-group mean
/// difference: the OLS slope must equal `mean(group 1) - mean(group 0)`, and
/// the row must report the predictor's case/control split while leaving the
/// response counts null.
#[test]
fn binary_predictor_slope_is_the_group_mean_difference() {
    // 4 controls (0) with mean 2.0, 4 cases (1) with mean 5.0 => beta = 3.0.
    let predictor = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let response = vec![1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0];

    let res = Pair::linear(predictor, response)
        .with_binary_predictor()
        .fit();

    assert_eq!(res.predictor_type, ColumnKind::Binary);
    assert_eq!(res.test_type, TestType::Linear, "response drives the model");
    assert_eq!(res.error_kind, None);
    assert!(
        (res.beta.unwrap() - 3.0).abs() < 1e-9,
        "beta {:?} must equal the group mean difference",
        res.beta
    );
    assert_eq!(res.n_predictor_cases, Some(4));
    assert_eq!(res.n_predictor_controls, Some(4));
    assert_eq!(
        (res.n_response_cases, res.n_response_controls),
        (None, None),
        "a quantitative response has no case/control split"
    );
}

/// Both axes binary: the row must carry both splits independently, and the
/// predictor split must be counted on the complete-case cohort (not the full
/// master order), so it reconciles with `n_samples`.
#[test]
fn binary_predictor_and_response_report_both_splits_on_the_cohort() {
    let mut pair = Pair::logistic(
        vec![0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0],
        vec![0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
    )
    .with_binary_predictor();
    // Drop the last two samples via missingness on each axis, so the cohort
    // is the leading 6 rows: predictor 3 cases / 3 controls.
    pair.predictor_missing[7] = true;
    pair.response_missing[6] = true;

    let res = pair.fit();

    assert_eq!(res.n_samples, 6, "cohort excludes both missing samples");
    assert_eq!(res.n_predictor_cases, Some(3));
    assert_eq!(res.n_predictor_controls, Some(3));
    assert_eq!(
        res.n_predictor_cases.unwrap() + res.n_predictor_controls.unwrap(),
        res.n_samples,
        "predictor split must reconcile with n_samples"
    );
    assert_eq!(
        res.n_response_cases.unwrap() + res.n_response_controls.unwrap(),
        res.n_samples,
        "response split must reconcile with n_samples"
    );
}

/// A constant binary response (all controls or all cases) must fail as a
/// constant response, not as a constant predictor — and must do so
/// *regardless of the OLS fallback*, which is enabled by default.
///
/// The fallback-enabled case is the reported defect: the blanket fallback
/// swallowed `ConstantResponse` and stamped the `logistic_ols_fallback`
/// exception over a `beta = 0 / se = 0 / p = 1.0` row, reporting a hard
/// failure as a benign caveat on 14,245 production rows.
///
/// Every correlation column is null here too, which is *not* the usual
/// "the unadjusted correlation survives onto a failure row" property: a
/// constant response trips `pearson`'s zero-variance guard, so the whole
/// bundle is `Err` and projects to `CorrelationFields::empty()`.
#[test]
fn constant_binary_response_fails_as_constant_response() {
    for fallback in [false, true] {
        for response in [vec![0.0; 6], vec![1.0; 6]] {
            let res = Pair::logistic(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], response)
                .with_min_samples(3)
                .with_logistic_ols_fallback(fallback)
                .fit();
            assert_eq!(
                res.error_kind.as_deref(),
                Some("constant_response"),
                "constant 0/1 response must fail as constant_response with \
                     fallback = {fallback}, not as constant_predictor or a \
                     logistic_ols_fallback exception"
            );
            assert_eq!(
                (res.beta, res.standard_error, res.p_value),
                (None, None, None),
                "no placeholder estimate on an inestimable pair"
            );
            assert_eq!(res.test_statistic, None);
            assert_eq!(res.odds_ratio, None);
            for (name, value) in [
                ("r_unadjusted", res.r_unadjusted),
                ("r2_unadjusted", res.r2_unadjusted),
                ("p_unadjusted", res.p_unadjusted),
                ("r_adjusted", res.r_adjusted),
                ("r2_adjusted", res.r2_adjusted),
                ("p_adjusted", res.p_adjusted),
            ] {
                assert_eq!(
                    value, None,
                    "{name} must be null: a constant response has zero \
                         variance, so even the unadjusted Pearson fails"
                );
            }
        }
    }
}

/// The linear-path counterpart of the same defect, and the worse case: a
/// response with no residual variation would yield `beta = 0 / se = 0 /
/// p = 1.0` with **no `error_kind` at all**, because `predictor_slope`
/// guarded only the predictor residual.
///
/// Case (a): the response is raw-constant, so `pearson` also fails its
/// zero-variance guard and the correlation columns go null.
#[test]
fn raw_constant_quantitative_response_fails_as_degenerate_response() {
    let res = Pair::linear(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![7.0; 6])
        .with_min_samples(3)
        .fit();

    assert_eq!(res.error_kind.as_deref(), Some("degenerate_response"));
    assert_eq!(
        (res.beta, res.standard_error, res.p_value),
        (None, None, None),
        "no beta=0/se=0/p=1 placeholder"
    );
    assert_eq!(res.r_unadjusted, None, "zero-variance response");
    assert_eq!(res.p_unadjusted, None);
}

/// The response guard must not fire on a *healthy* response that merely
/// carries a large mean offset. This is the false-positive direction of the
/// same guard, and it runs through the full fitter rather than
/// `predictor_slope` alone, because that is the path production uses.
///
/// Reachable without normalization: `--normalize-responses false` on a
/// raw-unit measurement lands exactly here. The guard originally scaled its
/// tolerance by the uncentered `sum y^2`, so the offset alone pushed the
/// threshold above the real residual and deleted every association for the
/// column while reporting a degeneracy that was not in the data.
///
/// The old rule rejects when `var <= n * offset^2 * EPSILON`, so exposing it
/// needs both a cohort and an offset: at `n = 2048` the crossover is near
/// `6e6`, which is why the offsets below run past it. A smaller fixture
/// would pass under either rule and assert nothing.
///
/// Pinning `beta` against the offset-free fit is what makes this a
/// correctness test rather than a smoke test: a pure shift is absorbed by
/// the intercept, so the slope must be unchanged.
#[test]
fn a_large_response_mean_offset_is_not_degenerate() {
    let n = 2048;
    let predictor: Vec<f64> = (0..n).map(|i| f64::from(i % 7) - 3.0).collect();
    let spread: Vec<f64> = (0..n)
        .map(|i| f64::from(i * 37 % 23) / 23.0 - 0.5)
        .collect();
    let fit_at = |offset: f64| {
        let response: Vec<f64> = predictor
            .iter()
            .zip(spread.iter())
            .map(|(&p, &s)| offset + 2.0 * p + s)
            .collect();
        Pair::linear(predictor.clone(), response)
            .with_min_samples(10)
            .fit()
    };

    let baseline = fit_at(0.0);
    assert_eq!(
        baseline.error_kind, None,
        "the fixture must fit cleanly at mean 0, or the comparison below \
             is vacuous"
    );
    let baseline_beta = baseline.beta.expect("baseline beta");

    for offset in [1e2, 1e5, 1e7, 1e8] {
        let shifted = fit_at(offset);
        assert_eq!(
            shifted.error_kind, None,
            "a response shifted by {offset:e} is the same data and must \
                 still fit; got {:?}",
            shifted.error_details
        );
        let beta = shifted.beta.expect("beta present");
        assert!(
            (beta - baseline_beta).abs() < 1e-6 * baseline_beta.abs(),
            "a pure offset is absorbed by the intercept, so beta must not \
                 move: {beta} vs {baseline_beta} at offset {offset:e}"
        );
    }
}

/// A constant binary predictor (all controls) is collinear with the
/// intercept, so it must fail as a degenerate design rather than produce a
/// spurious estimate. The counts still surface for triage.
#[test]
fn constant_binary_predictor_fails_with_counts_retained() {
    let res = Pair::linear(vec![0.0; 6], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .with_binary_predictor()
        .with_min_samples(3)
        .fit();

    assert_eq!(res.error_kind.as_deref(), Some("constant_predictor"));
    assert!(res.beta.is_none());
    assert_eq!(res.n_predictor_cases, Some(0));
    assert_eq!(res.n_predictor_controls, Some(6));
}

/// A failure row must still carry the predictor type and counts so a
/// consumer can triage without joining back to the inputs.
#[test]
fn failure_row_retains_predictor_type_and_counts() {
    let res = Pair::linear(vec![0.0, 1.0], vec![1.0, 2.0])
        .with_binary_predictor()
        .fit();

    assert_eq!(res.error_kind.as_deref(), Some("insufficient_samples"));
    assert_eq!(res.predictor_type, ColumnKind::Binary);
    assert_eq!(res.n_predictor_cases, Some(1));
    assert_eq!(res.n_predictor_controls, Some(1));
}
