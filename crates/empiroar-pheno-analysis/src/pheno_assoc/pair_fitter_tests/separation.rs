// ---- Phase 1: 2x2 contingency separation pre-check ----

/// Both cohort walks fused into one must leave the reported marginals exactly
/// as they were. The marginals are now *derived* from the joint cells by
/// addition, so a mis-assigned cell would show up here as a swapped split —
/// which is the one way this refactor could silently corrupt a shipped column.
#[test]
fn fusing_the_two_cohort_walks_preserves_both_marginal_splits() {
    // Deliberately asymmetric so a transposed cell cannot coincidentally
    // produce the right marginals: 5 predictor cases, 3 response cases, and
    // the two overlap on exactly 2 samples.
    let predictor = vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let response = vec![1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];

    let res = Pair::logistic(predictor, response)
        .with_binary_predictor()
        .fit();

    assert_eq!(res.n_predictor_cases, Some(5));
    assert_eq!(res.n_predictor_controls, Some(5));
    assert_eq!(res.n_response_cases, Some(3));
    assert_eq!(res.n_response_controls, Some(7));
    assert_eq!(
        res.n_predictor_cases.unwrap() + res.n_predictor_controls.unwrap(),
        res.n_samples,
        "the derived predictor split must still reconcile with n_samples"
    );
    assert_eq!(
        res.n_response_cases.unwrap() + res.n_response_controls.unwrap(),
        res.n_samples,
        "and so must the derived response split"
    );
}

/// The headline of Phase 1: a completely separated binary-binary pair must
/// spend **zero** IRLS iterations instead of exhausting `MAX_ITER`.
///
/// The predictor is 1 only on controls, so the (predictor = 1, response = 1)
/// cell is empty, the MLE diverges, and no finite Wald estimate exists.
///
/// Asserted under **both** fallback settings, because they exercise different
/// halves of the saving: with the fallback off the pair produces no estimate
/// at all, and with it on (the production default) the pair still produces an
/// OLS row — but at zero iterations rather than 50. The second case is the one
/// that matters for cost, and it is the one a `None`-only assertion would miss.
#[test]
fn a_separated_pair_spends_no_irls_iterations() {
    // 6 cases (leading rows), predictor positive only on controls.
    let n = 24;
    let response: Vec<f64> = (0..n).map(|i| f64::from(i < 6)).collect();
    let predictor: Vec<f64> = (0..n).map(|i| f64::from((6..14).contains(&i))).collect();

    let rejected = Pair::logistic(predictor.clone(), response.clone())
        .with_binary_predictor()
        .with_logistic_ols_fallback(false);
    assert_eq!(
        rejected.irls_iterations(),
        None,
        "with no fallback the pair yields no estimate, and IRLS was never \
             entered to discover that"
    );

    let fell_back = Pair::logistic(predictor, response)
        .with_binary_predictor()
        .with_logistic_ols_fallback(true);
    assert_eq!(
        fell_back.irls_iterations(),
        Some(0),
        "with the fallback on the pair still emits a row, but the iteration \
             cap is not paid to get there"
    );
}

/// The pre-check must not change what a *non*-separated pair computes. Every
/// reported statistic must be bit-identical to the same fit before the check
/// existed, which is pinned here by comparing against an independent
/// `logistic_irls` fit of the same design.
#[test]
fn a_non_separated_pair_is_numerically_untouched_by_the_precheck() {
    let n = 60;
    // Every cell comfortably populated, and a real association.
    let predictor: Vec<f64> = (0..n).map(|i| f64::from(i % 2 == 0)).collect();
    let response: Vec<f64> = (0..n)
        .map(|i| f64::from((i % 2 == 0) ^ (i % 7 == 0)))
        .collect();
    let age: Vec<f64> = (0..n).map(|i| 30.0 + (i % 13) as f64).collect();
    let design = covariate_design(std::slice::from_ref(&age));

    let pair = Pair::logistic(predictor.clone(), response.clone())
        .with_binary_predictor()
        .with_covariates(design.clone());
    let res = pair.fit();
    assert_eq!(
        res.error_kind, None,
        "the fixture must be a clean converging fit, or this proves nothing"
    );

    // Independent oracle: IRLS on [1, age, predictor] directly.
    let mut x = Array2::<f64>::zeros((n, 3));
    for i in 0..n {
        x[[i, 0]] = 1.0;
        x[[i, 1]] = age[i];
        x[[i, 2]] = predictor[i];
    }
    let y = Array1::from(response);
    let fit = empiroar_regression::logistic_irls(x.view(), y.view(), None)
        .expect("the oracle design converges");
    let expected = empiroar_regression::logistic_coefficient_inference(&fit, 2, NO_FLOOR)
        .expect("oracle inference");

    assert_eq!(
        res.beta,
        Some(expected.beta),
        "a non-separated pair must be bit-identical to a direct IRLS fit"
    );
    assert_eq!(res.standard_error, Some(expected.se));
    assert_eq!(res.p_value, Some(expected.p_value));
    assert_eq!(res.test_statistic, Some(expected.statistic));
    assert!(
        pair.irls_iterations().is_some_and(|iters| iters > 0),
        "the pair really did run IRLS, so the pre-check no-opped rather than \
             short-circuiting it"
    );
}

/// The defect the pre-check fixes, stated as the behaviour that must NOT
/// return: a capped separated fit reported a finite `beta` with an `se` in the
/// thousands at `p ~ 1`, which reads as "tested, no association".
///
/// Measured on this exact shape: 50 iterations, then
/// `beta = -23.17, se = 1238.63, p = 0.985`. With `logistic_ols_fallback`
/// off, the pair must be a labelled *failure* carrying no statistics.
#[test]
fn a_separated_pair_is_a_labelled_failure_not_a_spurious_null_result() {
    let n = 40;
    let response: Vec<f64> = (0..n).map(|i| f64::from(i < 10)).collect();
    let predictor: Vec<f64> = (0..n).map(|i| f64::from((10..25).contains(&i))).collect();

    let res = Pair::logistic(predictor, response)
        .with_binary_predictor()
        .with_logistic_ols_fallback(false)
        .fit();

    assert_eq!(
        res.error_kind.as_deref(),
        Some("separation"),
        "complete separation must be reported as such"
    );
    assert_eq!(
        (
            res.beta,
            res.standard_error,
            res.p_value,
            res.test_statistic
        ),
        (None, None, None, None),
        "no finite estimate exists, so none may be reported -- a huge se at \
             p ~ 1 is the spurious null result this check exists to prevent"
    );
    let details = res.error_details.expect("a failure explains itself");
    assert!(
        details.contains("p1r1=0"),
        "the four counts travel with the row so the verdict is checkable: {details}"
    );
    assert!(
        res.n_response_cases.is_some() && res.n_predictor_cases.is_some(),
        "a rejected pair still reports its case/control splits: they were \
             counted before the check ran"
    );
}

/// Reusing `PerfectSeparation` means a separated pair routes through the
/// *existing* fallback policy rather than a second one. With the production
/// default (`logistic_ols_fallback = true`) the row is therefore a
/// linear-probability estimate stamped `logistic_ols_fallback` — exactly what
/// a pair IRLS already rejects on weight collapse produces. This fixture's
/// empty cell is on the joint-case side, so the OLS residual is real and
/// the estimate is reported. A completely separated table (the response is
/// a deterministic function of the predictor) keeps the same label and
/// withholds the numerics; see
/// `a_completely_separated_fallback_does_not_report_a_perfect_hit`.
#[test]
fn a_separated_pair_still_honours_the_configured_ols_fallback() {
    let n = 40;
    let response: Vec<f64> = (0..n).map(|i| f64::from(i < 10)).collect();
    let predictor: Vec<f64> = (0..n).map(|i| f64::from((10..25).contains(&i))).collect();

    let res = Pair::logistic(predictor, response)
        .with_binary_predictor()
        .with_logistic_ols_fallback(true)
        .fit();

    assert_eq!(
        res.error_kind.as_deref(),
        Some("logistic_ols_fallback"),
        "the pre-check must not bypass the run's configured fallback policy"
    );
    assert!(
        res.beta.is_some(),
        "this separation is not an exact OLS fit, so the fallback estimate stands"
    );
    assert_eq!(
        res.odds_ratio, None,
        "the estimate is on the probability scale, so no odds ratio"
    );
    assert_eq!(
        res.estimator,
        Some(Estimator::LinearProbability),
        "and the row names the estimator that produced it, so the scale is \
             readable without inferring it from the null odds ratio"
    );
}

/// A completely separated binary-on-binary pair, with the
/// production default fallback on, must not read as the strongest hit in
/// the table.
///
/// The 2x2 is the reported shape (`p0r0` populated, `p0r1 = 0`, `p1r0 = 0`,
/// `p1r1` populated): the predictor is 1 only where the response is 1, so
/// the response is a deterministic function of the predictor. OLS then fits
/// exactly (`sse ~ 0`, `se = 0`) and `exact_fit_inference` reports
/// `beta = 1`, `test_statistic = +inf`, and a p-value pinned at the
/// reporting floor. That signature sorts above every real association.
///
/// Expected: the audit trail stays (`logistic_ols_fallback`,
/// the separation detail, the four counts, `fisher_p`, `odds_ratio` null)
/// and every rankable numeric is null.
#[test]
fn a_completely_separated_fallback_does_not_report_a_perfect_hit() {
    // 86 joint cases, the rest joint controls. Same empty-cell pattern as
    // OPCS4_K61 x C0348625 (p0r1 = 0, p1r0 = 0).
    let mut predictor = vec![0.0; 200];
    let mut response = vec![0.0; 200];
    for i in 0..86 {
        predictor[i] = 1.0;
        response[i] = 1.0;
    }
    let res = Pair::logistic(predictor, response)
        .with_binary_predictor()
        .with_logistic_ols_fallback(true)
        .with_p_value_floor(PValueFloor::default())
        .fit();

    assert_eq!(res.error_kind.as_deref(), Some("logistic_ols_fallback"));
    assert_eq!(res.odds_ratio, None);
    assert!(
        res.error_details
            .as_deref()
            .is_some_and(|d| d.contains("perfect separation")),
        "the separation cause must stay in the audit trail: {:?}",
        res.error_details
    );
    // fisher_p stays. On this table (86 joint cases, 114 joint controls)
    // the kernel returns a tiny two-sided p, which locates the empty
    // cells and is not a rankable association: the documented safe read
    // excludes `logistic_ols_fallback`. Flooring it would still sort
    // first, and the issue asked for the column to stay as the kernel
    // wrote it.
    let fisher_p = res.fisher_p.expect("fisher_p stays descriptive");
    assert!(
        fisher_p > 0.0 && fisher_p < 1e-50,
        "measured kernel p on this 2x2, not a sentinel: {fisher_p}"
    );
    assert!(res.n_predictor_cases.is_some() && res.n_response_cases.is_some());

    for (name, value) in [
        ("beta", res.beta),
        ("standard_error", res.standard_error),
        ("p_value", res.p_value),
        ("test_statistic", res.test_statistic),
        ("r_unadjusted", res.r_unadjusted),
        ("r2_unadjusted", res.r2_unadjusted),
        ("p_unadjusted", res.p_unadjusted),
        ("r_adjusted", res.r_adjusted),
        ("r2_adjusted", res.r2_adjusted),
        ("p_adjusted", res.p_adjusted),
    ] {
        assert!(
            value.is_none(),
            "{name} must be null on a completely separated fallback, got {value:?}"
        );
    }
    assert_eq!(
        res.estimator, None,
        "no finite estimate was produced, so no estimator may be named"
    );
}

/// The other deterministic function: response = 1 - predictor. OLS is
/// exact with a negative slope, which `exact_fit_inference` reports as
/// `-inf`. Nulling only the positive copy would leave this as the
/// strongest inverse hit.
#[test]
fn an_inverse_exact_fallback_nulls_the_negative_perfect_hit() {
    let n = 80;
    let predictor: Vec<f64> = (0..n).map(|i| f64::from(i < 30)).collect();
    let response: Vec<f64> = predictor.iter().map(|&p| 1.0 - p).collect();
    let res = Pair::logistic(predictor, response)
        .with_binary_predictor()
        .with_logistic_ols_fallback(true)
        .with_p_value_floor(PValueFloor::default())
        .fit();

    assert_eq!(res.error_kind.as_deref(), Some("logistic_ols_fallback"));
    assert!(
        res.error_details
            .as_deref()
            .is_some_and(|d| d.contains("perfect separation") && d.contains("p1r1=0")),
        "the empty joint-case cell stays in the detail: {:?}",
        res.error_details
    );
    for (name, value) in [
        ("beta", res.beta),
        ("standard_error", res.standard_error),
        ("p_value", res.p_value),
        ("test_statistic", res.test_statistic),
        ("r_unadjusted", res.r_unadjusted),
        ("r_adjusted", res.r_adjusted),
    ] {
        assert!(value.is_none(), "{name} must be null, got {value:?}");
    }
    assert_eq!(res.estimator, None);
    assert!(res.fisher_p.is_some());
}

/// Covariate adjustment does not rescue a deterministic 0/1 copy. The
/// residual-on-residual fit is still exact, so the same numerics are
/// withheld. A covariate-adjusted perfect hit would otherwise sort above
/// every adjusted association.
#[test]
fn a_covariate_adjusted_exact_fallback_nulls_rankable_numerics() {
    let n = 60;
    let predictor: Vec<f64> = (0..n).map(|i| f64::from(i < 20)).collect();
    let response = predictor.clone();
    let age: Vec<f64> = (0..n).map(|i| (i % 7) as f64).collect();
    let mut covariates = Array2::<f64>::zeros((n, 1));
    for i in 0..n {
        covariates[[i, 0]] = age[i];
    }
    let res = Pair::logistic(predictor, response)
        .with_binary_predictor()
        .with_covariates(covariates)
        .with_logistic_ols_fallback(true)
        .with_p_value_floor(PValueFloor::default())
        .fit();

    assert_eq!(res.error_kind.as_deref(), Some("logistic_ols_fallback"));
    assert_eq!(res.beta, None);
    assert_eq!(res.p_value, None);
    assert_eq!(res.r_adjusted, None);
    assert_eq!(res.p_adjusted, None);
    assert_eq!(res.estimator, None);
    assert!(res.fisher_p.is_some());
}

/// The other empty cell (predictor = 1 only on controls) is separation,
/// but the linear probability model is *not* exact: controls exist on
/// both sides of the predictor, so OLS reports a finite negative slope.
/// That slope is the approximation the fallback exists to publish.
/// Nulling every separated fallback would delete it.
///
/// Measured on this fixture before the assertion was written:
/// `beta = -0.4`, `se = 0.130`, `p = 0.00381`, `r = -0.447`.
#[test]
fn a_non_exact_separated_fallback_keeps_its_finite_slope() {
    let n = 40;
    let response: Vec<f64> = (0..n).map(|i| f64::from(i < 10)).collect();
    let predictor: Vec<f64> = (0..n).map(|i| f64::from((10..25).contains(&i))).collect();
    let pair = Pair::logistic(predictor, response)
        .with_binary_predictor()
        .with_logistic_ols_fallback(true)
        .with_p_value_floor(PValueFloor::default());
    let res = pair.fit();

    assert_eq!(res.error_kind.as_deref(), Some("logistic_ols_fallback"));
    assert!(
        res.error_details
            .as_deref()
            .is_some_and(|d| d.contains("perfect separation") && d.contains("p1r1=0")),
        "this row is still separation, just not an exact OLS fit: {:?}",
        res.error_details
    );
    let beta = res
        .beta
        .expect("a non-exact separated fallback reports beta");
    assert!(
        beta.is_finite() && beta < 0.0,
        "the empty cell is on the joint-case side, so the slope is negative: {beta}"
    );
    let se = res.standard_error.expect("se");
    assert!(se.is_finite() && se > 0.0, "se = {se}");
    assert!(res
        .p_value
        .is_some_and(|p| p.is_finite() && p > 0.0 && p < 1.0));
    assert!(res.test_statistic.is_some_and(|t| t.is_finite()));
    assert!(res
        .r_unadjusted
        .is_some_and(|r| r.is_finite() && r > -1.0 && r < 0.0));
    assert_eq!(res.estimator, Some(Estimator::LinearProbability));
    assert_eq!(res.odds_ratio, None);
    assert!(res.fisher_p.is_some());

    // The same empty cell after a covariate that does not line up with
    // the response. If FWL cancelled `sse` here, the withhold would
    // delete the finite slope this test exists to keep.
    let mut covariates = Array2::<f64>::zeros((n, 1));
    for i in 0..n {
        covariates[[i, 0]] = (i % 5) as f64;
    }
    let adjusted = pair.with_covariates(covariates).fit();
    assert_eq!(
        adjusted.error_kind.as_deref(),
        Some("logistic_ols_fallback")
    );
    assert!(
        adjusted.beta.is_some_and(|b| b.is_finite() && b < 0.0),
        "a covariate must not turn this non-exact separation into a withheld hit: {:?}",
        adjusted.beta
    );
}

/// A fallback that is not separation must also keep its estimate. The
/// withhold is gated on an exact fit, so a non-converged pair whose OLS
/// residual is real is the other arm that must not be nulled.
#[test]
fn a_nonconverged_fallback_keeps_its_finite_estimate() {
    // Continuous predictor, binary response, no empty cell to pre-check.
    // The signal is strong enough that IRLS exhausts its iteration cap
    // and the fallback publishes a finite probability-scale slope.
    let predictor = vec![-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, -2.5, 2.5];
    let response = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0];
    let res = Pair::logistic(predictor, response)
        .with_logistic_ols_fallback(true)
        .with_p_value_floor(PValueFloor::default())
        .fit();

    assert_eq!(
        res.error_kind.as_deref(),
        Some("logistic_ols_fallback"),
        "the fixture must reach the fallback: {:?}",
        res.error_details
    );
    assert!(
        res.error_details
            .as_deref()
            .is_some_and(|d| !d.contains("perfect separation")),
        "this arm is non-convergence, not separation: {:?}",
        res.error_details
    );
    let beta = res.beta.expect("a non-exact fallback reports its slope");
    assert!(beta.is_finite() && beta != 0.0, "beta = {beta}");
    let se = res.standard_error.expect("se");
    assert!(se.is_finite() && se > 0.0, "se = {se}");
    assert!(res.p_value.is_some_and(|p| p.is_finite() && p > 0.0));
    assert!(res.test_statistic.is_some_and(|t| t.is_finite()));
    assert!(res
        .r_unadjusted
        .is_some_and(|r| r.is_finite() && r.abs() < 1.0));
    assert_eq!(res.estimator, Some(Estimator::LinearProbability));
    assert_eq!(res.odds_ratio, None);
}
