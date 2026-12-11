/// The defect `estimator` exists to fix: a fallback row and a converged IRLS
/// row carry the **same** `test_type` while their `beta`s are on different
/// scales (log-odds vs probability difference). `test_type` cannot separate
/// them — it is stamped from the response type before any fit runs — so the
/// two rows must be distinguishable by `estimator` alone.
///
/// Asserted as a pair rather than as two independent tests because the claim
/// is about the *contrast*: it is the sameness of `test_type` alongside the
/// difference in `estimator` that makes the column load-bearing.
#[test]
fn a_fallback_row_and_a_converged_row_share_test_type_but_differ_by_estimator() {
    // Converged IRLS: a well-populated 2x2 with a real but non-degenerate
    // association.
    let n = 40;
    let response: Vec<f64> = (0..n).map(|i| f64::from(i % 2 == 0)).collect();
    let predictor: Vec<f64> = (0..n).map(|i| f64::from(i % 3 == 0)).collect();
    let converged = Pair::logistic(predictor, response.clone())
        .with_binary_predictor()
        .with_min_samples(3)
        .fit();

    // Separated pair whose OLS fallback is *not* exact (predictor = 1 only
    // on controls). A completely separated table now withholds beta, so it
    // cannot be the row this contrast reads an estimate from.
    let separated_predictor: Vec<f64> = (0..n).map(|i| f64::from((10..25).contains(&i))).collect();
    let response_sep: Vec<f64> = (0..n).map(|i| f64::from(i < 10)).collect();
    let fallback = Pair::logistic(separated_predictor, response_sep)
        .with_binary_predictor()
        .with_logistic_ols_fallback(true)
        .fit();

    // Both are fitted rows with a finite beta...
    assert!(converged.beta.is_some(), "converged row has an estimate");
    assert!(fallback.beta.is_some(), "fallback row has an estimate");
    // ...and both report the same test_type, which is the whole problem.
    assert_eq!(converged.test_type, TestType::Logistic);
    assert_eq!(
        fallback.test_type,
        TestType::Logistic,
        "the fallback does not rewrite test_type: the response is still binary, \
             and relabelling it `linear` would make that value mean two \
             non-comparable things"
    );
    // The estimator is what tells them apart.
    assert_eq!(converged.estimator, Some(Estimator::LogisticIrls));
    assert_eq!(fallback.estimator, Some(Estimator::LinearProbability));
    assert_ne!(
        converged.estimator, fallback.estimator,
        "same test_type, different beta scale: estimator must discriminate"
    );
    // And the odds ratio agrees with the estimator on both rows.
    assert!(
        converged.odds_ratio.is_some(),
        "a converged log-odds fit reports exp(beta)"
    );
    assert_eq!(fallback.odds_ratio, None);
}

/// A quantitative response is plain OLS, distinct from the linear-probability
/// variant that shares its code path. Collapsing the two would tell a consumer
/// that a response-units coefficient and a probability-difference coefficient
/// are the same scale.
#[test]
fn a_quantitative_response_reports_the_ols_estimator() {
    let res = Pair::linear(vec![1.0, 2.0, 3.0, 4.0], vec![2.0, 4.1, 5.9, 8.0]).fit();
    assert_eq!(res.test_type, TestType::Linear);
    assert_eq!(res.estimator, Some(Estimator::Ols));
    assert_eq!(
        res.odds_ratio, None,
        "an OLS slope on a quantitative response has no odds interpretation"
    );
}

/// `estimator` is null on **every** row where no solver ran, across all the
/// distinct routes that produce one: below the minimum cohort, a gate decline,
/// a constant response, and a separation with the fallback off. That is what
/// makes `estimator IS NOT NULL` a reliable "this row has an estimate" filter,
/// and what stops `estimator = 'logistic_irls'` from selecting rows with no
/// odds ratio.
///
/// Enumerated by route rather than asserted once, because each route reaches a
/// different construction site (the early return in `fit_with_buffers_profiled`,
/// `screened_row`, and `failure_row` via two different error kinds) and a
/// regression could easily hit one and not the others.
#[test]
fn a_row_with_no_fit_carries_no_estimator() {
    // Below the minimum cohort: the early return, before any model is chosen.
    let insufficient = Pair::linear(vec![1.0, 2.0], vec![1.0, 2.0]).fit();
    // Gate decline: `screened_row`.
    let declined = independent_binary_pair().with_three_way_gate(GATE_T).fit();
    // Constant response: `failure_row` with the fallback deliberately on, the
    // shape that must not be mislabelled as an exception.
    let constant = Pair::logistic(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![0.0; 6])
        .with_min_samples(3)
        .with_logistic_ols_fallback(true)
        .fit();
    // Separation with no fallback: `failure_row` via a pre-fit verdict.
    let n = 40;
    let response: Vec<f64> = (0..n).map(|i| f64::from(i < 10)).collect();
    let predictor: Vec<f64> = (0..n).map(|i| f64::from((10..25).contains(&i))).collect();
    let separated = Pair::logistic(predictor, response)
        .with_binary_predictor()
        .with_logistic_ols_fallback(false)
        .fit();

    for (route, res) in [
        ("insufficient_samples", &insufficient),
        ("preflight_screened", &declined),
        ("constant_response", &constant),
        ("separation", &separated),
    ] {
        assert_eq!(
            res.error_kind.as_deref(),
            Some(route),
            "fixture must exercise the {route} route"
        );
        assert_eq!(
            res.beta, None,
            "{route}: no estimate was produced on this route"
        );
        assert_eq!(
            res.estimator, None,
            "{route}: no solver ran, so naming one would assert an estimate \
                 that does not exist"
        );
        assert_eq!(res.odds_ratio, None, "{route}");
    }
}

/// `response_type` must be reported on **every** row shape, since each reaches
/// a different construction site (the min-samples early return, `screened_row`,
/// `failure_row` via two error kinds, and the fitted-row literal). The
/// enumeration mirrors `a_row_with_no_fit_carries_no_estimator`, which found
/// exactly this class of gap for `estimator`.
///
/// The routes are covered on the *binary* response axis specifically, because
/// `binary` is the value a construction site could plausibly lose: it is the
/// one the code does not re-derive from `ModelKind`.
#[test]
fn response_type_is_reported_on_every_row_shape() {
    let n = 40;
    let early_cases: Vec<f64> = (0..n).map(|i| f64::from(i < 10)).collect();
    let separating: Vec<f64> = (0..n).map(|i| f64::from((10..25).contains(&i))).collect();

    // Below the minimum cohort: the early return, before any model is chosen.
    let insufficient = Pair::logistic(vec![1.0, 0.0], vec![1.0, 0.0])
        .with_binary_predictor()
        .with_min_samples(10)
        .fit();
    // Gate decline: `screened_row`.
    let declined = independent_binary_pair().with_three_way_gate(GATE_T).fit();
    // Constant response: `failure_row`.
    let constant = Pair::logistic(vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0], vec![0.0; 6])
        .with_binary_predictor()
        .with_min_samples(3)
        .fit();
    // Separation with no fallback: `failure_row` via a pre-fit verdict.
    let separated = Pair::logistic(separating.clone(), early_cases.clone())
        .with_binary_predictor()
        .with_logistic_ols_fallback(false)
        .fit();
    // A converged fit: the fitted-row literal.
    let fitted = associated_binary_pair().fit();

    for (route, res) in [
        ("insufficient_samples", &insufficient),
        ("preflight_screened", &declined),
        ("constant_response", &constant),
        ("separation", &separated),
        ("fitted", &fitted),
    ] {
        assert_eq!(
            res.response_type,
            ColumnKind::Binary,
            "{route}: the response's detected type is a property of the column, \
                 so it survives every disposition"
        );
        assert_eq!(
            res.test_type,
            TestType::Logistic,
            "{route}: and it agrees with the model the type dictated"
        );
    }
}

/// The two type columns must be read from their own axes. A binary response
/// against a quantitative predictor and the mirror image must not produce the
/// same pair of values — which is what a re-derivation of either side from the
/// other (or from `ModelKind`) would give.
#[test]
fn each_axis_reports_its_own_detected_type() {
    // Binary response, quantitative predictor: logistic with no 2x2.
    let binary_response = Pair::logistic(
        vec![0.1, 0.4, 0.9, 1.6, 2.5, 3.6, 4.9, 6.4],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    )
    .fit();
    assert_eq!(binary_response.response_type, ColumnKind::Binary);
    assert_eq!(binary_response.predictor_type, ColumnKind::Quantitative);

    // The mirror: binary predictor, quantitative response — linear, and the one
    // shape where `test_type` alone cannot tell you the response is not binary
    // without also knowing the mapping is one-to-one.
    let binary_predictor = Pair::linear(
        vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        vec![9.5, 10.2, 9.8, 10.4, 4.9, 5.3, 5.1, 4.7],
    )
    .with_binary_predictor()
    .fit();
    assert_eq!(binary_predictor.response_type, ColumnKind::Quantitative);
    assert_eq!(binary_predictor.predictor_type, ColumnKind::Binary);
    assert_eq!(binary_predictor.test_type, TestType::Linear);
}

/// **The scoping decision, as an executable assertion.**
///
/// `response_mean` / `response_sd` are the *column's* moments over the master
/// intersection, not the pair's complete-case cohort. That is what makes them
/// invariant across every row the response appears in, and therefore what keeps
/// `beta` on one unit across an all-by-all matrix.
///
/// The fixture makes the two scopings numerically distinguishable: the response
/// is missing on samples the predictor observes, and the missing samples are the
/// extreme ones, so the cohort SD is visibly smaller than the master SD. The
/// **inequality** is the load-bearing half — without it the test would pass under
/// either scoping.
#[test]
fn the_reported_moments_are_the_columns_master_level_ones_not_the_cohorts() {
    let response: Vec<f64> = vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 40.0, 50.0,
    ];
    let predictor: Vec<f64> = (0..response.len()).map(|i| (i as f64) * 0.5).collect();

    let sample_moments = |values: &[f64]| -> (f64, f64) {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let sd = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        (mean, sd)
    };
    let (master_mean, master_sd) = sample_moments(&response);

    // The two extreme samples drop out of the cohort, so its SD is far smaller.
    let mut pair =
        Pair::linear(predictor, response.clone()).with_response_moments(master_mean, master_sd);
    pair.response_missing[10] = true;
    pair.response_missing[11] = true;
    let (cohort_mean, cohort_sd) = sample_moments(&response[..10]);
    assert!(
        (master_sd - cohort_sd).abs() > 1.0,
        "the fixture must make the two scopings distinguishable: master \
             {master_sd} vs cohort {cohort_sd}"
    );

    let res = pair.fit();
    assert_eq!(res.n_samples, 10, "the fit itself is on the cohort");
    assert_eq!(
        res.response_sd,
        Some(master_sd),
        "the reported SD is the divisor the loader actually z-scored by; a \
             cohort SD here would be wrong by sd_cohort / sd_master with nothing on \
             the row exposing the gap"
    );
    assert_eq!(res.response_mean, Some(master_mean));
    assert_ne!(
        res.response_sd,
        Some(cohort_sd),
        "and it must not be the cohort's, which would make beta's unit depend \
             on the other axis's missingness"
    );
    assert_ne!(res.response_mean, Some(cohort_mean));
}

/// The moments must survive the min-samples early return, where no cohort vector
/// is ever assembled. This is the case that rules cohort scoping out entirely
/// rather than merely arguing against it: a cohort-scoped statistic would have to
/// be null on this row.
///
/// The declared moments are deliberately *not* recomputable from this two-sample
/// fixture: they are the loader's master-level values, and the row must report
/// them verbatim rather than deriving anything from the two rows it can see.
#[test]
fn the_reported_moments_survive_the_min_samples_early_return() {
    let res = Pair::linear(vec![1.0, 2.0], vec![10.0, 20.0])
        .with_min_samples(10)
        .with_predictor_moments(1.25, 0.8125)
        .with_response_moments(15.5, 6.25)
        .fit();

    assert_eq!(
        res.error_kind.as_deref(),
        Some("insufficient_samples"),
        "fixture must exercise the early return"
    );
    assert_eq!(res.beta, None, "no cohort vector was ever assembled");
    assert_eq!(res.response_mean, Some(15.5));
    assert_eq!(res.response_sd, Some(6.25));
    assert_eq!(res.predictor_mean, Some(1.25));
    assert_eq!(res.predictor_sd, Some(0.8125));
}

/// Both axes' moment pairs must be independently addressable. They share a type
/// and a nullability, so a transposed field assignment in the row literal is
/// invisible to every other assertion — and it would silently swap the two
/// divisors a reader uses to undo normalization.
#[test]
fn the_two_moment_pairs_are_not_transposed() {
    let res = Pair::linear(vec![1.0, 2.0, 3.0, 4.0], vec![2.0, 4.1, 5.9, 8.0])
        .with_predictor_moments(2.5, 1.2909944487358056)
        .with_response_moments(5.0, 2.5495097567963922)
        .fit();

    assert_eq!(res.error_kind, None, "the fixture is a clean fit");
    assert_eq!(res.predictor_mean, Some(2.5));
    assert_eq!(res.predictor_sd, Some(1.2909944487358056));
    assert_eq!(res.response_mean, Some(5.0));
    assert_eq!(res.response_sd, Some(2.5495097567963922));
}

/// The row-level half of the odds-ratio invariant: across a mixed set of
/// fitted and non-fitted rows, `odds_ratio IS NOT NULL` and `estimator =
/// logistic_irls` select exactly the same rows. This is the equivalence a
/// consumer relies on when stratifying `beta` by scale, and it is the property
/// that would silently rot if the two columns were ever set independently.
#[test]
fn an_odds_ratio_is_present_exactly_on_the_log_odds_estimator_rows() {
    let n = 40;
    let alternating: Vec<f64> = (0..n).map(|i| f64::from(i % 2 == 0)).collect();
    let every_third: Vec<f64> = (0..n).map(|i| f64::from(i % 3 == 0)).collect();
    let separating: Vec<f64> = (0..n).map(|i| f64::from((10..25).contains(&i))).collect();
    let early_cases: Vec<f64> = (0..n).map(|i| f64::from(i < 10)).collect();

    let rows = vec![
        // Converged IRLS.
        Pair::logistic(every_third, alternating)
            .with_binary_predictor()
            .with_min_samples(3)
            .fit(),
        // Linear probability (separated, fallback on).
        Pair::logistic(separating, early_cases)
            .with_binary_predictor()
            .with_logistic_ols_fallback(true)
            .fit(),
        // Plain OLS.
        Pair::linear(vec![1.0, 2.0, 3.0, 4.0], vec![2.0, 4.1, 5.9, 8.0]).fit(),
        // No fit at all.
        Pair::linear(vec![1.0, 2.0], vec![1.0, 2.0]).fit(),
        independent_binary_pair().with_three_way_gate(GATE_T).fit(),
    ];

    for res in &rows {
        assert_eq!(
            res.odds_ratio.is_some(),
            res.estimator == Some(Estimator::LogisticIrls),
            "odds_ratio presence must track the log-odds estimator exactly, \
                 got estimator = {:?}, odds_ratio = {:?}",
            res.estimator,
            res.odds_ratio
        );
    }

    // The fixture must actually cover both sides, or the loop above is vacuous.
    assert!(
        rows.iter().any(|r| r.odds_ratio.is_some()),
        "fixture must include at least one log-odds row"
    );
    assert!(
        rows.iter().any(|r| r.odds_ratio.is_none()),
        "fixture must include at least one row without an odds ratio"
    );
}

/// The two routes to complete separation must now agree. A predictor identical
/// to the response collapses IRLS's weights and was already rejected; a
/// predictor positive only on controls hit the cap and returned a bogus
/// estimate. Both are an empty cell, so both must now be `separation`.
#[test]
fn both_shapes_of_complete_separation_reach_the_same_disposition() {
    let n = 40;
    let response: Vec<f64> = (0..n).map(|i| f64::from(i < 10)).collect();

    // Shape A: predictor IS the response (weight collapse; already rejected).
    let identical = Pair::logistic(response.clone(), response.clone())
        .with_binary_predictor()
        .with_logistic_ols_fallback(false)
        .fit();
    // Shape B: predictor positive only on controls (would reach the cap).
    let controls_only: Vec<f64> = (0..n).map(|i| f64::from((10..25).contains(&i))).collect();
    let disjoint = Pair::logistic(controls_only, response)
        .with_binary_predictor()
        .with_logistic_ols_fallback(false)
        .fit();

    assert_eq!(
        identical.error_kind, disjoint.error_kind,
        "weight collapse caught one shape and missed the other; the cross-tab \
             catches both, so their dispositions must now agree"
    );
    assert_eq!(disjoint.error_kind.as_deref(), Some("separation"));
    assert_eq!(disjoint.beta, None);
}

/// The check must **no-op** rather than guess when there is no 2x2 table. A
/// quantitative predictor against a binary response has no cross-tab, so the
/// pair must fit through IRLS exactly as before — thresholding the continuous
/// column at 0.5 to manufacture a table would reject real estimates.
#[test]
fn a_quantitative_predictor_bypasses_the_precheck_entirely() {
    let n = 40;
    // Perfectly separating *continuous* predictor: every case above the split,
    // every control below. There is no empty 2x2 cell because there is no 2x2
    // table, so the pre-check must not fire and IRLS must own the decision.
    let response: Vec<f64> = (0..n).map(|i| f64::from(i >= 20)).collect();
    let predictor: Vec<f64> = (0..n).map(|i| i as f64).collect();

    let pair = Pair::logistic(predictor, response).with_logistic_ols_fallback(false);
    let res = pair.fit();

    assert_eq!(
        res.n_predictor_cases, None,
        "the predictor axis is quantitative, so there is no 2x2 table"
    );
    // Whatever IRLS decides here, it must be IRLS deciding it: the pair either
    // yields an estimate or an IRLS-derived failure, never the pre-check's.
    let details = res.error_details.unwrap_or_default();
    assert!(
        !details.contains("2x2 counts"),
        "the pre-check must not have fired on a pair with no cross-tab: {details}"
    );
}

/// A pair whose *cohort* separates while the full column does not. Separation
/// is a property of the complete-case cohort, so the table must be tallied on
/// cohort rows — counting the master order would miss this and burn the cap.
#[test]
fn separation_is_judged_on_the_cohort_not_the_full_column() {
    let n = 24;
    // Over the full column every cell is populated: sample 0 is the only
    // (predictor = 1, response = 1) sample.
    let response: Vec<f64> = (0..n).map(|i| f64::from(i < 6)).collect();
    let predictor: Vec<f64> = (0..n)
        .map(|i| f64::from(i == 0 || (6..14).contains(&i)))
        .collect();

    let populated = Pair::logistic(predictor.clone(), response.clone())
        .with_binary_predictor()
        .with_logistic_ols_fallback(false);
    assert_ne!(
        populated.fit().error_kind.as_deref(),
        Some("separation"),
        "with sample 0 present the table is populated, so the fixture is only \
             separated once that sample drops out"
    );

    // Drop sample 0 from the cohort: the (1, 1) cell empties.
    let separated = Pair::logistic(predictor, response)
        .with_binary_predictor()
        .with_logistic_ols_fallback(false)
        .with_covariate_invalid(0);
    let res = separated.fit();

    assert_eq!(
        res.error_kind.as_deref(),
        Some("separation"),
        "the cohort separates even though the full columns do not"
    );
    assert_eq!(res.n_samples, n as u32 - 1);
}
