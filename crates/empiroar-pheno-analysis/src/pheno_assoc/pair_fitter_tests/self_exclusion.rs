// ---- Self-covariate exclusion ----

/// A predictor that IS a covariate: before self-exclusion the predictor is
/// exactly collinear with a covariate column, so it residualizes to ~0 and
/// the FWL slope is rejected. Pin both halves: the un-excluded fit really
/// does fail as `constant_predictor`, and the excluded fit produces the same
/// finite estimate as a design that never contained that covariate.
#[test]
fn a_predictor_that_is_a_covariate_stops_failing_and_matches_the_reference_fit() {
    let n = 40;
    let age: Vec<f64> = (0..n).map(|i| 30.0 + (i % 13) as f64).collect();
    let sex: Vec<f64> = (0..n).map(|i| f64::from(i % 2 == 0)).collect();
    let bmi: Vec<f64> = (0..n).map(|i| 22.0 + (i % 7) as f64 * 0.9).collect();
    let response: Vec<f64> = (0..n)
        .map(|i| 100.0 + 1.7 * bmi[i] + 0.4 * age[i] - 2.0 * sex[i])
        .collect();
    let full = covariate_design(&[age.clone(), sex.clone(), bmi.clone()]);

    // Today's behavior with BMI left in the design.
    let degenerate = Pair::linear(bmi.clone(), response.clone())
        .with_covariates(full.clone())
        .fit();
    assert_eq!(
        degenerate.error_kind.as_deref(),
        Some("constant_predictor"),
        "the fixture must reproduce the bug: a predictor collinear with a \
             covariate is rejected as degenerate"
    );
    assert_eq!(degenerate.beta, None);

    // With BMI excluded from its own pair's design.
    let excluded = Pair::linear(bmi.clone(), response.clone())
        .with_covariates(full)
        .with_self_covariate_predictor(2)
        .fit();

    // Reference: the same fit with BMI simply absent from the covariate
    // list, which is what "do not adjust a column for itself" means.
    let reference = Pair::linear(bmi, response)
        .with_covariates(covariate_design(&[age, sex]))
        .fit();

    assert_eq!(
        excluded.beta, reference.beta,
        "excluding the self-covariate must be bit-identical to never having \
             supplied it"
    );
    assert!(
        excluded.beta.expect("finite beta").is_finite(),
        "the pair now yields an estimate instead of a failure row"
    );
    assert_eq!(excluded.standard_error, reference.standard_error);
    assert_eq!(excluded.p_value, reference.p_value);
    assert_eq!(excluded.test_statistic, reference.test_statistic);
    assert_eq!(excluded.r_adjusted, reference.r_adjusted);
}

/// A response that IS a covariate residualizes to ~0, so no slope is
/// identifiable. That must not "succeed" with a meaningless `beta ~ 0` at
/// `p ~ 1`; it is rejected as `degenerate_response`. Either way the
/// point of self-exclusion is the same: the pair must yield the *reference*
/// estimate, not a non-answer.
///
/// Pin both halves — the un-excluded fit produces no estimate at all, and
/// the excluded fit is bit-identical to never having supplied the covariate
/// — so a regression in either the guard or the exclusion is caught here.
#[test]
fn a_response_that_is_a_covariate_is_rescued_by_self_exclusion() {
    let n = 40;
    let age: Vec<f64> = (0..n).map(|i| 30.0 + (i % 13) as f64).collect();
    let sex: Vec<f64> = (0..n).map(|i| f64::from(i % 2 == 0)).collect();
    let bmi: Vec<f64> = (0..n).map(|i| 22.0 + (i % 7) as f64 * 0.9).collect();
    // A predictor genuinely associated with BMI, so the correct answer is
    // clearly non-zero and the degenerate ~0 is unmistakable.
    let ldl: Vec<f64> = (0..n)
        .map(|i| 2.0 * bmi[i] + 0.5 * (i % 5) as f64)
        .collect();
    let full = covariate_design(&[age.clone(), sex.clone(), bmi.clone()]);

    let degenerate = Pair::linear(ldl.clone(), bmi.clone())
        .with_covariates(full.clone())
        .fit();
    assert_eq!(
        degenerate.error_kind.as_deref(),
        Some("degenerate_response"),
        "the un-excluded response residualizes to ~0, so no slope is \
             identifiable; this would be a silent beta ~ 0 at p ~ 1"
    );
    // The near-zero beta at p ~ 1 is not merely small now, it is absent:
    // `predictor_slope` rejects the unidentifiable fit outright. That also
    // makes this particular assertion immune to the cross-BLAS noise-floor
    // drift that a `p > 0.98` threshold on a near-zero quantity was exposed
    // to — there is no p-value to threshold. `ensure_serial_blas`
    // still matters for the fixtures that pin exact estimates.
    assert_eq!(
        (
            degenerate.beta,
            degenerate.standard_error,
            degenerate.p_value
        ),
        (None, None, None),
        "the meaningless near-zero estimate must not be reported at all"
    );
    assert_eq!(
        degenerate.r_adjusted, None,
        "the adjusted correlation is undefined for the same reason"
    );

    let excluded = Pair::linear(ldl.clone(), bmi.clone())
        .with_covariates(full)
        .with_self_covariate_response(2)
        .fit();
    let reference = Pair::linear(ldl, bmi)
        .with_covariates(covariate_design(&[age, sex]))
        .fit();

    assert_eq!(
        excluded.beta, reference.beta,
        "the excluded fit must match the BMI-free reference fit"
    );
    let good_beta = excluded.beta.expect("finite beta");
    assert!(
        good_beta.abs() > 0.1,
        "the fixture must plant a clearly non-zero effect, or 'the bad value \
             is gone' would be vacuous: {good_beta}"
    );
    assert!(
        excluded.p_value.expect("p present") < 0.01,
        "the association is detected instead of reported at p ~ 1: {:?}",
        excluded.p_value
    );
    assert_eq!(excluded.standard_error, reference.standard_error);
    assert_eq!(
        excluded.r_adjusted, reference.r_adjusted,
        "the adjusted correlation axis is restored, not null"
    );
    assert!(
        excluded.r_adjusted.is_some(),
        "the reference fit has a defined adjusted correlation"
    );
}

/// Dropping a covariate gains one residual degree of freedom. `df` flows
/// from `CovariateResidualization::n_covariate_cols`, which is derived from
/// the *filled* design width, so this should be automatic — but "should be"
/// is not evidence. Demonstrate it: the standard error and p-value must match
/// the narrower reference design exactly. Matching alone would still pass if
/// the fixture were simply insensitive to df, so a genuinely 3-covariate
/// design is fitted as a control and must disagree with the reference.
#[test]
fn excluding_a_self_covariate_gains_one_residual_degree_of_freedom() {
    let n = 24;
    let age: Vec<f64> = (0..n).map(|i| 30.0 + (i % 11) as f64).collect();
    let sex: Vec<f64> = (0..n).map(|i| f64::from(i % 3 == 0)).collect();
    let bmi: Vec<f64> = (0..n).map(|i| 21.0 + (i % 5) as f64 * 1.3).collect();
    let ldl: Vec<f64> = (0..n)
        .map(|i| 1.5 * bmi[i] + 0.7 * (i % 4) as f64)
        .collect();

    let excluded = Pair::linear(ldl.clone(), bmi.clone())
        .with_covariates(covariate_design(&[age.clone(), sex.clone(), bmi.clone()]))
        .with_self_covariate_response(2)
        .fit();
    let reference = Pair::linear(ldl.clone(), bmi.clone())
        .with_covariates(covariate_design(&[age.clone(), sex.clone()]))
        .fit();

    assert_eq!(
        excluded.standard_error, reference.standard_error,
        "the standard error carries the df; it must equal the 2-covariate \
             reference, not the 3-covariate one"
    );
    assert_eq!(excluded.p_value, reference.p_value);

    // Independent check that the df really is the narrower design's. A
    // three-covariate design over the same cohort has one fewer residual df,
    // so its p-value for an identical t statistic differs. Fit a
    // three-covariate design whose third column is a *distinct* covariate
    // (not the response) to get a genuine 3-covariate df.
    let noise: Vec<f64> = (0..n).map(|i| ((i * 7) % 9) as f64).collect();
    let wider = Pair::linear(ldl, bmi)
        .with_covariates(covariate_design(&[age, sex, noise]))
        .fit();
    assert_ne!(
        wider.p_value, reference.p_value,
        "the fixture must be sensitive to df at all, or the assertion above \
             proves nothing"
    );
    assert_eq!(
        excluded.n_samples, reference.n_samples,
        "exclusion drops a column, never a sample"
    );
}

/// A colliding pair must report `self_covariate_excluded` so the narrowed
/// design is visible, and the row must still be a *result* row (finite beta),
/// not a failure — the disposition is Exception, not Failure.
#[test]
fn a_self_excluded_pair_reports_the_exception_and_still_emits_estimates() {
    let n = 30;
    let age: Vec<f64> = (0..n).map(|i| 30.0 + (i % 9) as f64).collect();
    let bmi: Vec<f64> = (0..n).map(|i| 21.0 + (i % 6) as f64).collect();
    let ldl: Vec<f64> = (0..n).map(|i| 1.4 * bmi[i] + (i % 3) as f64).collect();
    let design = covariate_design(&[age, bmi.clone()]);

    let res = Pair::linear(ldl, bmi)
        .with_covariates(design)
        .with_self_covariate_response(1)
        .fit();

    assert_eq!(
        res.error_kind.as_deref(),
        Some("self_covariate_excluded"),
        "the narrowed design must be reported on the row"
    );
    assert!(
        res.beta.is_some() && res.p_value.is_some(),
        "an exception row still carries estimates; it is not a failure"
    );
    let details = res.error_details.expect("exception details present");
    assert!(
        details.starts_with("Covariate excluded because it is the pair's own predictor/response: "),
        "details keep the stable prefix and separator: {details}"
    );
    assert!(
        details.contains("response"),
        "the detail names which axis collided, so triage can distinguish the \
             silent response case from the predictor case: {details}"
    );
}

/// A pair in the same run that shares no name with a covariate must keep the
/// full covariate set. Buffers are shared across pairs and self-exclusion
/// narrows the *filled* width, so this is the regression guard against a
/// per-pair narrowing leaking run-wide.
#[test]
fn a_non_colliding_pair_keeps_the_full_covariate_set_and_reports_nothing() {
    let n = 30;
    let age: Vec<f64> = (0..n).map(|i| 30.0 + (i % 9) as f64).collect();
    let bmi: Vec<f64> = (0..n).map(|i| 21.0 + (i % 6) as f64).collect();
    let ldl: Vec<f64> = (0..n).map(|i| 1.4 * bmi[i] + (i % 3) as f64).collect();
    let hdl: Vec<f64> = (0..n)
        .map(|i| 40.0 + 0.3 * age[i] - 0.2 * bmi[i] + (i % 4) as f64)
        .collect();
    let design = covariate_design(&[age, bmi.clone()]);

    // Same reusable buffers: fit the narrowed colliding pair first, then the
    // full-width non-colliding pair, so a stale width would be caught.
    let mut buffers = PairFitBuffers::new(n, 2);
    let colliding = Pair::linear(ldl.clone(), bmi.clone())
        .with_covariates(design.clone())
        .with_self_covariate_response(1)
        .fit_with(&mut buffers);
    assert_eq!(
        colliding.error_kind.as_deref(),
        Some("self_covariate_excluded")
    );

    let independent = Pair::linear(ldl.clone(), hdl.clone())
        .with_covariates(design.clone())
        .fit_with(&mut buffers);
    let reference = Pair::linear(ldl, hdl)
        .with_covariates(design)
        .fit_with(&mut PairFitBuffers::new(n, 2));

    assert_eq!(
        independent.error_kind, None,
        "a pair that collides with nothing reports nothing"
    );
    assert_eq!(
        independent.beta, reference.beta,
        "the non-colliding pair must fit the FULL covariate set, unaffected \
             by the previous pair's narrowing"
    );
    assert_eq!(independent.standard_error, reference.standard_error);
    assert_eq!(independent.p_value, reference.p_value);
}

/// Screening and self-exclusion must *compose*, not overwrite.
/// Here screening keeps `[0, 2]` (dropping column 1) and the pair's response
/// is the covariate at column 2, so the design must end up with column 0
/// only — proving both drops applied.
#[test]
fn per_response_screening_and_self_exclusion_both_apply() {
    let n = 32;
    let age: Vec<f64> = (0..n).map(|i| 30.0 + (i % 9) as f64).collect();
    let degenerate: Vec<f64> = vec![1.0; n];
    let bmi: Vec<f64> = (0..n).map(|i| 21.0 + (i % 6) as f64).collect();
    let ldl: Vec<f64> = (0..n).map(|i| 1.4 * bmi[i] + (i % 5) as f64).collect();
    let full = covariate_design(&[age.clone(), degenerate, bmi.clone()]);

    let composed = Pair::linear(ldl.clone(), bmi.clone())
        .with_covariates(full.clone())
        // Screening already dropped the constant column 1.
        .with_kept_covariates(vec![0, 2])
        // Self-exclusion additionally drops column 2 (the response itself).
        .with_self_covariate_response(2)
        .fit();

    // Only `age` should survive both rules.
    let reference = Pair::linear(ldl.clone(), bmi.clone())
        .with_covariates(covariate_design(std::slice::from_ref(&age)))
        .fit();
    assert_eq!(
        composed.beta, reference.beta,
        "both drops must apply: the design must reduce to [age] alone"
    );
    assert_eq!(composed.standard_error, reference.standard_error);

    // Guard against "one rule overwrote the other". If self-exclusion had
    // replaced the screening decision the design would be [age, degenerate];
    // if screening had won it would be [age, bmi]. Both differ from the
    // reference, so the equality above is discriminating.
    let self_exclusion_only = Pair::linear(ldl.clone(), bmi.clone())
        .with_covariates(covariate_design(&[age.clone(), vec![1.0; n]]))
        .fit();
    assert_ne!(
        self_exclusion_only.standard_error, reference.standard_error,
        "a design that kept the screened-out constant column must differ, or \
             the composition assertion proves nothing"
    );
    let screening_only = Pair::linear(ldl, bmi.clone())
        .with_covariates(covariate_design(&[age, bmi]))
        .fit();
    assert_ne!(
        screening_only.beta, reference.beta,
        "a design that kept the self-colliding column must differ, or the \
             composition assertion proves nothing"
    );
}

/// A column already dropped by screening must not be double-counted when it
/// is also self-excluded: the design width is *counted*, not derived by
/// subtracting the exclusion size. Getting this wrong would understate the
/// width and hand the regression a stale trailing column.
#[test]
fn a_column_dropped_by_both_rules_is_dropped_once() {
    let n = 32;
    let age: Vec<f64> = (0..n).map(|i| 30.0 + (i % 9) as f64).collect();
    let bmi: Vec<f64> = (0..n).map(|i| 21.0 + (i % 6) as f64).collect();
    let ldl: Vec<f64> = (0..n).map(|i| 1.4 * bmi[i] + (i % 5) as f64).collect();
    let full = covariate_design(&[age.clone(), bmi.clone()]);

    // Screening already removed column 1; self-exclusion names the same
    // column. The result must be the single-covariate fit.
    let res = Pair::linear(ldl.clone(), bmi.clone())
        .with_covariates(full)
        .with_kept_covariates(vec![0])
        .with_self_covariate_response(1)
        .fit();
    let reference = Pair::linear(ldl, bmi)
        .with_covariates(covariate_design(&[age]))
        .fit();

    assert_eq!(
        res.beta, reference.beta,
        "the overlapping drop must not narrow the design twice"
    );
    assert_eq!(res.standard_error, reference.standard_error);
}

/// The narrowing rules must compose identically on the *logistic* path,
/// which is a genuinely different code path: linear reads its slope from the
/// covariate residualization and never materializes the wide design, while
/// logistic assembles `[Z, predictor]` in a separate reused buffer
/// (`logistic_x`) via `fill_logistic_design`. Narrowing shrinks only the
/// *filled* prefix of that buffer, so the composition tests above — all
/// linear — cannot observe whether the wide design's returned width tracks
/// the narrowed covariate width.
///
/// Fitted through buffers reused *after a full-width pair*, which is the
/// production `fit_block` arrangement and the only one where a stale
/// trailing column holds live data (the prior pair's predictor) rather than
/// zeros — i.e. the configuration that produces a finite, plausible, wrong
/// estimate with no failure signal instead of a loud rank-deficiency error.
#[test]
fn narrowing_composes_on_the_logistic_path_through_reused_buffers() {
    let n = 40;
    let age: Vec<f64> = (0..n).map(|i| 30.0 + (i % 9) as f64).collect();
    let bmi: Vec<f64> = (0..n)
        .map(|i| 21.0 + (i % 6) as f64 + 0.1 * i as f64)
        .collect();
    // A distinctive prior-pair predictor: if it leaks into the narrowed
    // pair's design as a stale trailing column, the estimate shifts.
    let other: Vec<f64> = (0..n).map(|i| 100.0 - 2.0 * i as f64).collect();
    let response: Vec<f64> = (0..n).map(|i| f64::from((i % 3) == 0)).collect();
    let full = covariate_design(&[age.clone(), bmi.clone()]);

    // Prior pair fills the FULL covariate width, leaving live values in
    // every column of the shared wide-design buffer.
    let mut buffers = PairFitBuffers::new(n, 2);
    let prior = Pair::logistic(other, response.clone())
        .with_covariates(full.clone())
        .fit_with(&mut buffers);
    assert_eq!(
        prior.error_kind, None,
        "the prior full-width pair must converge so it leaves live values \
             in the shared wide design"
    );

    // The narrowed pair: its predictor IS covariate column 1, so
    // self-exclusion drops that column and the filled width shrinks.
    let narrowed = Pair::logistic(bmi.clone(), response.clone())
        .with_covariates(full)
        .with_self_covariate_predictor(1)
        .fit_with(&mut buffers);

    // Reference: a run that never listed `bmi` as a covariate at all. The
    // narrowed fit must equal it exactly — the design is the same matrix.
    let reference = Pair::logistic(bmi.clone(), response.clone())
        .with_covariates(covariate_design(std::slice::from_ref(&age)))
        .fit_with(&mut PairFitBuffers::new(n, 1));

    assert_eq!(
        reference.error_kind, None,
        "the reference must converge as logistic, or the equality below \
             would be comparing two failure rows"
    );
    assert!(
        reference.odds_ratio.is_some(),
        "a converged logistic fit reports an odds ratio (OLS fallback does \
             not), so this pins the IRLS path that reads the wide design"
    );
    assert_eq!(
        narrowed.error_kind.as_deref(),
        Some("self_covariate_excluded"),
        "the narrowed pair reports the exclusion, not a fit failure"
    );
    assert_eq!(
        narrowed.beta, reference.beta,
        "a self-excluded LOGISTIC pair must be bit-identical to a reference \
             run that never listed the covariate; a wide design returned at the \
             full buffer width instead carries the prior pair's predictor as a \
             stale trailing column and silently biases beta"
    );
    assert_eq!(narrowed.standard_error, reference.standard_error);
    assert_eq!(narrowed.test_statistic, reference.test_statistic);
    assert_eq!(narrowed.odds_ratio, reference.odds_ratio);

    // The leaked column really would change the answer, so the equality
    // above is discriminating rather than accidentally true.
    let unnarrowed = Pair::logistic(bmi.clone(), response)
        .with_covariates(covariate_design(&[age, bmi]))
        .fit_with(&mut PairFitBuffers::new(n, 2));
    assert_ne!(
        unnarrowed.beta, reference.beta,
        "keeping the colliding column must change the estimate, or a leaked \
             trailing column would be undetectable"
    );
}

/// Screening and self-exclusion composing on the logistic path, with the
/// screened-out column sitting *between* two kept columns so an off-by-one
/// in the filled width cannot coincidentally land on the right answer.
/// The linear twin of this case is
/// `per_response_screening_and_self_exclusion_both_apply`.
#[test]
fn per_response_screening_and_self_exclusion_both_apply_on_the_logistic_path() {
    let n = 40;
    let age: Vec<f64> = (0..n).map(|i| 30.0 + (i % 9) as f64).collect();
    let degenerate: Vec<f64> = vec![1.0; n];
    let bmi: Vec<f64> = (0..n)
        .map(|i| 21.0 + (i % 6) as f64 + 0.1 * i as f64)
        .collect();
    let response: Vec<f64> = (0..n).map(|i| f64::from((i % 3) == 0)).collect();
    let full = covariate_design(&[age.clone(), degenerate, bmi.clone()]);

    // Screening dropped the constant column 1; self-exclusion drops column 2
    // (the pair's own predictor). Only `age` survives both.
    let composed = Pair::logistic(bmi.clone(), response.clone())
        .with_covariates(full)
        .with_kept_covariates(vec![0, 2])
        .with_self_covariate_predictor(2)
        .fit();
    let reference = Pair::logistic(bmi, response)
        .with_covariates(covariate_design(std::slice::from_ref(&age)))
        .fit();

    assert_eq!(
        reference.error_kind, None,
        "the reference must converge as logistic"
    );
    assert_eq!(
        composed.beta, reference.beta,
        "both drops must apply on the logistic path: the wide design must \
             reduce to [1, age, predictor]"
    );
    assert_eq!(composed.standard_error, reference.standard_error);
    assert_eq!(composed.odds_ratio, reference.odds_ratio);
}

/// The row carries one `error_kind`, so `self_covariate_excluded` and
/// `logistic_ols_fallback` can contend. The fit-time exception wins; see
/// `PairFitter::row_exception` for the rationale. Pinned here so the
/// precedence cannot drift silently.
#[test]
fn a_logistic_fallback_outranks_self_covariate_exclusion_on_the_row() {
    // Perfectly separable binary response that is also covariate column 0,
    // so IRLS fails over to OLS *and* the pair self-excludes.
    let predictor = vec![-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, -2.5, 2.5];
    let response = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0];
    let design = covariate_design(&[
        response.clone(),
        vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
    ]);

    let res = Pair::logistic(predictor, response)
        .with_covariates(design)
        .with_self_covariate_response(0)
        .fit();

    assert_eq!(
        res.error_kind.as_deref(),
        Some("logistic_ols_fallback"),
        "the fit-time exception changed the estimate's interpretation, which \
             outranks the benign design narrowing"
    );
    assert!(
        res.beta.is_some(),
        "the row is still a result row under either kind"
    );
}

/// Buffers are reused across pairs, and screening changes the *filled*
/// covariate width rather than the allocation. A narrow fill followed by a
/// wide one must not leave stale columns visible to the wide fit.
#[test]
fn reused_buffers_do_not_leak_a_narrower_fill_into_a_later_wide_fit() {
    let n = 50;
    let predictor: Vec<f64> = (0..n).map(|i| (i % 6) as f64 + 0.25 * i as f64).collect();
    let age: Vec<f64> = (0..n).map(|i| 25.0 + (i % 17) as f64).collect();
    let sex: Vec<f64> = (0..n).map(|i| f64::from(i % 3 == 0)).collect();
    let response: Vec<f64> = (0..n)
        .map(|i| 1.0 + predictor[i] + 0.4 * age[i] - 0.7 * sex[i])
        .collect();
    let design = covariate_design(&[age, sex]);

    let mut buffers = PairFitBuffers::new(n, 2);
    // Narrow fit first, so the buffer's filled width shrinks to [1, age].
    let narrow = Pair::linear(predictor.clone(), response.clone())
        .with_covariates(design.clone())
        .with_kept_covariates(vec![0]);
    let _ = narrow.fit_with(&mut buffers);

    // Then a full-width fit through the same buffers.
    let wide = Pair::linear(predictor, response).with_covariates(design);
    let reused = wide.fit_with(&mut buffers);
    let fresh = wide.fit();

    assert_eq!(
        reused.beta, fresh.beta,
        "the wide fit must not be contaminated by the prior narrow fill"
    );
    assert_eq!(reused.standard_error, fresh.standard_error);
    assert_eq!(reused.p_value, fresh.p_value);
}

/// The complement of the narrow->wide reuse test: a *wide* fill followed by
/// a maximally-narrow one (screening kept nothing, so the design is
/// intercept-only) through the same reused buffer. This exercises the
/// width-underflow arithmetic directly — `written == 0`, `n_selected == 0`,
/// `filled_cov_cols == 1` — which the narrow->wide direction never does, and
/// pins that no stale covariate column from the prior wide fill survives
/// into the intercept-only fit.
#[test]
fn reused_buffers_do_not_leak_a_wide_fill_into_a_later_intercept_only_fit() {
    let n = 40;
    let predictor: Vec<f64> = (0..n).map(|i| (i % 7) as f64 + 0.2 * i as f64).collect();
    let age: Vec<f64> = (0..n).map(|i| 25.0 + (i % 17) as f64).collect();
    let sex: Vec<f64> = (0..n).map(|i| f64::from(i % 3 == 0)).collect();
    let response: Vec<f64> = (0..n)
        .map(|i| 2.0 + 1.3 * predictor[i] + 0.4 * age[i] - 0.5 * sex[i])
        .collect();
    let design = covariate_design(&[age, sex]);

    let mut buffers = PairFitBuffers::new(n, 2);
    // Wide fill first: the buffer's filled width grows to [1, age, sex].
    let wide = Pair::linear(predictor.clone(), response.clone()).with_covariates(design.clone());
    let _ = wide.fit_with(&mut buffers);

    // Then an intercept-only fit: screening kept no covariate, so the
    // selection is empty and the filled width must collapse to [1] with no
    // stale age/sex column trailing behind it.
    let narrow = Pair::linear(predictor.clone(), response.clone())
        .with_covariates(design)
        .with_kept_covariates(vec![]);
    let reused = narrow.fit_with(&mut buffers);
    let fresh = narrow.fit();

    assert_eq!(reused.error_kind, None);
    assert_eq!(
        reused.beta, fresh.beta,
        "the intercept-only fit must not be contaminated by the prior wide fill"
    );
    assert_eq!(reused.standard_error, fresh.standard_error);
    assert_eq!(reused.p_value, fresh.p_value);

    // And it must actually differ from the covariate-adjusted fit, or the
    // test would pass even if the stale columns leaked through.
    assert_ne!(
        reused.beta,
        wide.fit().beta,
        "an intercept-only fit must differ from the covariate-adjusted fit, \
             or a leaked stale column would go undetected"
    );
}
