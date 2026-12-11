// Included into `pheno_assoc_integration`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

/// PER-RESPONSE GRANULARITY. One covariate matrix, two responses, opposite
/// verdicts: `late_site` is constant (hence collinear with the intercept) on
/// `resp_early`'s non-missing cohort but varies on `resp_full`'s. Screening must
/// drop it for `resp_early` only. A once-per-run screen would necessarily either
/// over-drop (losing a real covariate from `resp_full`) or under-drop (leaving
/// `resp_early` singular), so this asymmetry is only satisfiable per response.

#[test]
fn screening_decision_differs_between_responses_on_one_covariate_matrix(
) -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let covariate_dir = tmp.path().join("covariates");
    let output_dir = tmp.path().join("out");
    write_predictors(&predictor_dir)?;
    write_per_response_rank_responses(&response_dir)?;
    write_late_site_covariates(&covariate_dir)?;

    let mut config = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::Overwrite,
    );
    config.covariate_list = Some(vec!["age".to_string(), "late_site".to_string()]);
    config.covariate_preflight_auto_remediate = true;

    let summary = run_pheno_assoc(config)?;
    let dropped = dropped_covariates_by_response(&output_dir, &summary.run_id)?;

    assert_eq!(
        dropped.get("resp_early").map(Vec::as_slice),
        Some(["late_site".to_string()].as_slice()),
        "late_site is constant on resp_early's cohort and must be dropped there; \
         got {dropped:?}"
    );
    assert_eq!(
        dropped.get("resp_full"),
        None,
        "late_site varies on resp_full's cohort and must be kept there; got {dropped:?}"
    );

    // Both responses produce finite estimates for the signal predictor: the one
    // that needed remediation got it, and the one that did not was left alone.
    let rows = rows_by_pair(&read_results(&output_dir)?)?;
    for response in ["resp_early", "resp_full"] {
        let (error_kind, beta) = rows
            .get(&("prot_signal".to_string(), response.to_string()))
            .unwrap_or_else(|| panic!("prot_signal x {response} row"));
        assert_eq!(
            error_kind.as_deref(),
            None,
            "prot_signal x {response} must fit cleanly"
        );
        assert!(
            beta.expect("beta present").is_finite(),
            "prot_signal x {response} beta must be finite"
        );
    }

    Ok(())
}
/// THE HEADLINE BUG, predictor side. With `bmi` in `--covariates` and `bmi`
/// also a predictor, the predictor is exactly collinear with a covariate column,
/// residualizes to ~0, and the pair is rejected as a degenerate predictor. The
/// pair yields nothing at all.
///
/// After self-exclusion the pair must produce a finite estimate identical to a
/// reference run that simply never listed `bmi` as a covariate.
#[test]
fn bmi_as_a_predictor_stops_failing_and_matches_the_bmi_free_reference_run(
) -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;

    let (fixed, run_id, output_dir) = run_self_cov_fixture(
        tmp.path(),
        "pred",
        &["bmi", "ldl"],
        &["ldl"],
        &["age", "bmi"],
    )?;
    // Reference: the same grid with `bmi` absent from the covariate list, which
    // is precisely what "do not adjust a column for itself" should mean.
    let (reference, _, _) =
        run_self_cov_fixture(tmp.path(), "pred_ref", &["bmi", "ldl"], &["ldl"], &["age"])?;

    let key = ("bmi".to_string(), "ldl".to_string());
    let fixed_row = fixed.get(&key).expect("bmi x ldl row");
    let reference_row = reference.get(&key).expect("reference bmi x ldl row");

    assert_eq!(
        fixed_row.error_kind.as_deref(),
        Some("self_covariate_excluded"),
        "the pair must report the narrowed design, not constant_predictor"
    );
    let beta = fixed_row.beta.expect("a finite estimate is produced");
    assert!(beta.is_finite(), "beta must be finite, got {beta}");
    assert_eq!(
        fixed_row.beta, reference_row.beta,
        "beta must match the bmi-free reference run exactly"
    );
    assert_eq!(
        fixed_row.standard_error, reference_row.standard_error,
        "the standard error carries the residual df; dropping bmi gains one df, \
         so it must equal the reference's 1-covariate value"
    );
    assert_eq!(fixed_row.p_value, reference_row.p_value);
    assert_eq!(fixed_row.test_statistic, reference_row.test_statistic);
    assert_eq!(fixed_row.r_adjusted, reference_row.r_adjusted);
    assert_eq!(
        fixed_row.n_samples, reference_row.n_samples,
        "exclusion drops a covariate column, never a sample"
    );

    // The reference run reports nothing: it has no colliding covariate, so the
    // exception is genuinely attributable to the exclusion.
    assert_eq!(reference_row.error_kind, None);

    // Metadata names the collision, and the ledger counted it.
    assert_eq!(
        self_covariate_exclusions_in_metadata(&output_dir, &run_id)?,
        Some(std::collections::BTreeMap::from([(
            "bmi".to_string(),
            "bmi".to_string()
        )])),
        "the run metadata must record which fitted column lost a covariate"
    );
    assert_eq!(
        exceptions_per_kind(&output_dir, &run_id)?
            .get("self_covariate_excluded")
            .copied(),
        Some(1),
        "exactly the one colliding pair is counted"
    );

    Ok(())
}

/// THE HEADLINE BUG, response side. With `bmi` in `--covariates` and `bmi` also
/// a response, the response residualizes to ~0 so no slope is identifiable.
/// The pair is a non-answer either way; self-exclusion is what turns it into
/// the real estimate.
///
/// The before-baseline is obtained with `bmi_alias` — a value-identical
/// covariate under a different name, which the name-based rule cannot see — so
/// the degenerate state is produced by the real pipeline rather than
/// transcribed. Then the same grid with the covariate actually named `bmi` must
/// produce the bmi-free reference estimate.
///
/// A baseline that emits `beta ~ 0` at `p ~ 1` with *no* `error_kind`, a
/// silently wrong answer whose only hint was a null `r_adjusted`. The
/// response-residual guard in `predictor_slope` now rejects it outright as
/// `degenerate_response`, so the baseline asserts a labelled failure with null
/// statistics. Both halves still matter: without self-exclusion the pair yields
/// nothing usable, with it the pair yields the reference estimate.
#[test]
fn bmi_as_a_response_stops_returning_a_silent_near_zero_beta() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let key = ("ldl".to_string(), "bmi".to_string());

    // BEFORE: the covariate is value-identical to the response but differently
    // named, so no exclusion fires and the pair stays unidentifiable.
    let (before, before_run, before_out) = run_self_cov_fixture(
        tmp.path(),
        "resp_before",
        &["ldl"],
        &["bmi"],
        &["age", "bmi_alias"],
    )?;
    let bad = before.get(&key).expect("before ldl x bmi row");
    assert_eq!(
        bad.error_kind.as_deref(),
        Some("degenerate_response"),
        "an aliased covariate leaves the response with no residual variation, so \
         the pair must be a labelled failure rather than the old silent \
         beta ~ 0 at p ~ 1"
    );
    assert_eq!(
        (bad.beta, bad.standard_error, bad.p_value),
        (None, None, None),
        "no placeholder statistics survive onto the failure row"
    );
    assert_eq!(
        bad.r_adjusted, None,
        "the adjusted correlation is undefined for the same reason the slope is"
    );
    assert_eq!(
        self_covariate_exclusions_in_metadata(&before_out, &before_run)?,
        None,
        "the aliased covariate must NOT trip the name-based rule, or the \
         before-baseline would not be a real before"
    );

    // AFTER: the same numbers, but the covariate is named `bmi`, so it collides
    // with the response and is excluded.
    let (after, run_id, output_dir) = run_self_cov_fixture(
        tmp.path(),
        "resp_after",
        &["ldl"],
        &["bmi"],
        &["age", "bmi"],
    )?;
    // Reference: `bmi` never listed as a covariate at all.
    let (reference, _, _) =
        run_self_cov_fixture(tmp.path(), "resp_ref", &["ldl"], &["bmi"], &["age"])?;

    let fixed = after.get(&key).expect("after ldl x bmi row");
    let reference_row = reference.get(&key).expect("reference ldl x bmi row");

    assert_eq!(
        fixed.error_kind.as_deref(),
        Some("self_covariate_excluded"),
        "the silent case must now be labelled"
    );
    assert_eq!(
        fixed.beta, reference_row.beta,
        "beta must match the bmi-free reference run exactly"
    );
    assert_eq!(
        fixed.standard_error, reference_row.standard_error,
        "residual df must match the reference's 1-covariate design"
    );
    assert_eq!(fixed.p_value, reference_row.p_value);
    assert_eq!(fixed.test_statistic, reference_row.test_statistic);

    let good_beta = fixed.beta.expect("finite beta");
    assert!(
        good_beta.abs() > 0.1,
        "the fixture must plant a clearly non-zero effect or 'the bad value is \
         gone' would be vacuous: {good_beta}"
    );
    let good_p = fixed.p_value.expect("p present");
    assert!(
        good_p < 0.01,
        "the association is detected instead of reported at p ~ 1: {good_p}"
    );
    assert!(
        fixed.r_adjusted.is_some(),
        "the adjusted-correlation axis is restored, not null"
    );
    assert_eq!(fixed.r_adjusted, reference_row.r_adjusted);

    assert_eq!(
        self_covariate_exclusions_in_metadata(&output_dir, &run_id)?,
        Some(std::collections::BTreeMap::from([(
            "bmi".to_string(),
            "bmi".to_string()
        )]))
    );

    Ok(())
}

/// Exclusion is PER PAIR, not run-wide. In a single run where `bmi` is both a
/// covariate and one of two responses, the non-colliding response must keep the
/// full covariate set and report nothing. Cohort buffers are shared across pairs
/// and exclusion narrows the *filled* covariate width, so this is the regression
/// guard against a per-pair narrowing leaking into neighbouring pairs.
#[test]
fn a_non_colliding_pair_in_the_same_run_keeps_the_full_covariate_set() -> Result<(), Box<dyn Error>>
{
    let tmp = tempfile::tempdir()?;

    // One run, one shared covariate matrix [age, bmi], two responses:
    //   ldl x hdl -> collides with nothing, must keep [age, bmi]
    //   ldl x bmi -> response is a covariate, must drop bmi
    let (mixed, run_id, output_dir) = run_self_cov_fixture(
        tmp.path(),
        "mixed",
        &["ldl"],
        &["hdl", "bmi"],
        &["age", "bmi"],
    )?;

    // Reference for the non-colliding pair: the identical fit in a run where no
    // name can collide at all (`bmi_alias` is value-identical to `bmi` but
    // invisible to the name-based rule), so the full 2-covariate design is
    // provably what produced these numbers.
    let (untouched, untouched_run, untouched_out) = run_self_cov_fixture(
        tmp.path(),
        "mixed_ref",
        &["ldl"],
        &["hdl"],
        &["age", "bmi_alias"],
    )?;
    assert_eq!(
        self_covariate_exclusions_in_metadata(&untouched_out, &untouched_run)?,
        None,
        "the reference run must have no exclusions at all"
    );

    let clean_key = ("ldl".to_string(), "hdl".to_string());
    let mixed_clean = mixed.get(&clean_key).expect("ldl x hdl row");
    let reference_clean = untouched.get(&clean_key).expect("reference ldl x hdl row");

    assert_eq!(
        mixed_clean.error_kind, None,
        "a pair that collides with nothing must report nothing, even though \
         another pair in the same run was narrowed"
    );
    assert_eq!(
        mixed_clean, reference_clean,
        "the non-colliding pair must be bit-identical to the full 2-covariate \
         fit: a neighbouring pair's narrowing must not leak through the shared \
         cohort buffers"
    );

    // The fixture must actually exercise a narrowed pair, or the isolation claim
    // above is vacuous.
    let collided = mixed
        .get(&("ldl".to_string(), "bmi".to_string()))
        .expect("ldl x bmi row");
    assert_eq!(
        collided.error_kind.as_deref(),
        Some("self_covariate_excluded"),
        "the run must contain a genuinely narrowed pair"
    );
    assert_ne!(
        collided.standard_error, mixed_clean.standard_error,
        "the two pairs must have different designs, or 'the clean pair kept the \
         full set' would be indistinguishable"
    );

    // One pair excluded, not two: the rule fired per pair, not run-wide.
    assert_eq!(
        exceptions_per_kind(&output_dir, &run_id)?
            .get("self_covariate_excluded")
            .copied(),
        Some(1),
        "exactly one of the two pairs collided"
    );
    assert_eq!(
        self_covariate_exclusions_in_metadata(&output_dir, &run_id)?,
        Some(std::collections::BTreeMap::from([(
            "bmi".to_string(),
            "bmi".to_string()
        )])),
        "only `bmi` is both fitted and a covariate; `age` is a covariate but is \
         never fitted, and `ldl`/`hdl` are fitted but are not covariates"
    );

    Ok(())
}

/// A run with no name collision at all must be byte-identical to the same run
/// before this always-on rule existed, and must not add a metadata key. An
/// always-on rule with no flag has to be provably inert when it does not apply,
/// since there is no way for a user to opt out of it.
#[test]
fn self_exclusion_is_inert_when_no_fitted_column_is_a_covariate() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let (_, _, _, output_dir) = setup_trio(tmp.path())?;
    let predictor_dir = tmp.path().join("predictors");
    let response_dir = tmp.path().join("responses");
    let covariate_dir = tmp.path().join("covariates");

    // The standard trio: covariate `age` is never a predictor or a response.
    let summary = run_pheno_assoc(base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::Overwrite,
    ))?;
    let df = read_results(&output_dir)?;

    for (pair, (error_kind, _)) in rows_by_pair(&df)? {
        assert_ne!(
            error_kind.as_deref(),
            Some("self_covariate_excluded"),
            "{pair:?} shares no name with a covariate and must not be labelled"
        );
    }
    assert_eq!(
        self_covariate_exclusions_in_metadata(&output_dir, &summary.run_id)?,
        None,
        "the metadata key must be omitted entirely when nothing collided, so \
         existing sidecar consumers see no change"
    );
    assert_eq!(
        exceptions_per_kind(&output_dir, &summary.run_id)?
            .get("self_covariate_excluded")
            .copied(),
        None,
        "no exception may be counted"
    );

    Ok(())
}

/// PHASE 3 x PHASE 4 COMPOSITION. Screening (per response) and self-exclusion
/// (per pair) must both apply, not one overwrite the other.
///
/// Fixture: covariates `[age, age_copy, bmi]` where `age_copy` duplicates `age`,
/// so `[1, age, age_copy, bmi]` is rank deficient for every response and
/// screening must drop `age_copy`. The response `bmi` additionally collides with
/// the `bmi` covariate. The surviving design must therefore be `[1, age]`.
///
/// Both drops are load-bearing here:
/// - without screening the design is singular and the pair fails outright;
/// - without self-exclusion the response residualizes to ~0 and the pair returns
///   the silent near-zero beta.
///
/// So a run that produces the `[1, age]` reference numbers can only have applied
/// both.
#[test]
fn screening_and_self_exclusion_compose_on_the_same_pair() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let key = ("ldl".to_string(), "bmi".to_string());

    let run = |label: &str,
               covariates: &[&str],
               screening: bool|
     -> Result<
        (
            std::collections::BTreeMap<(String, String), SelfCovRow>,
            String,
            std::path::PathBuf,
        ),
        Box<dyn Error>,
    > {
        let predictor_dir = tmp.path().join(format!("{label}_p"));
        let response_dir = tmp.path().join(format!("{label}_r"));
        let covariate_dir = tmp.path().join(format!("{label}_c"));
        let output_dir = tmp.path().join(format!("{label}_out"));
        write_self_cov_columns(&predictor_dir, &["ldl"])?;
        write_self_cov_columns(&response_dir, &["bmi"])?;
        write_self_cov_columns(&covariate_dir, covariates)?;
        let mut config = base_config(
            &predictor_dir,
            &response_dir,
            &covariate_dir,
            &output_dir,
            WriteMode::Overwrite,
        );
        config.covariate_list = Some(covariates.iter().map(|s| s.to_string()).collect());
        config.covariate_preflight_auto_remediate = screening;
        let summary = run_pheno_assoc(config)?;
        let rows = self_cov_rows(&read_results(&output_dir)?)?;
        Ok((rows, summary.run_id, output_dir))
    };

    // Both rules on.
    let (composed, run_id, output_dir) = run("compose", &["age", "age_copy", "bmi"], true)?;
    // Reference: the design both rules should reduce to.
    let (reference, _, _) = run("compose_ref", &["age"], true)?;

    let composed_row = composed.get(&key).expect("composed ldl x bmi row");
    let reference_row = reference.get(&key).expect("reference ldl x bmi row");

    assert_eq!(
        composed_row.beta, reference_row.beta,
        "both drops must apply: the surviving design must be [1, age]"
    );
    assert_eq!(
        composed_row.standard_error, reference_row.standard_error,
        "the residual df must be the [1, age] design's, proving neither drop was \
         lost nor double-counted"
    );
    assert_eq!(composed_row.p_value, reference_row.p_value);
    assert_eq!(composed_row.test_statistic, reference_row.test_statistic);
    assert!(
        composed_row.r_adjusted.is_some(),
        "the adjusted-correlation axis is defined once bmi is out of the design"
    );

    // Both mechanisms are recorded, each in its own channel.
    assert_eq!(
        dropped_covariates_by_response(&output_dir, &run_id)?
            .get("bmi")
            .map(Vec::as_slice),
        Some(["age_copy".to_string()].as_slice()),
        "screening must record the rank-deficiency drop"
    );
    assert_eq!(
        self_covariate_exclusions_in_metadata(&output_dir, &run_id)?,
        Some(std::collections::BTreeMap::from([(
            "bmi".to_string(),
            "bmi".to_string()
        )])),
        "self-exclusion must record its own drop separately"
    );

    // Neither rule alone reaches the reference numbers, so the equality above is
    // discriminating rather than coincidental.
    let (screening_only, _, _) = run("screen_only", &["age", "age_copy", "bmi_alias"], true)?;
    let screening_only_row = screening_only
        .get(&key)
        .expect("screening-only ldl x bmi row");
    // Screening alone leaves the value-identical covariate in the design, so
    // the response still residualizes to ~0 and no slope is identifiable at
    // all. That is a strictly stronger statement than "beta differs from the
    // reference": the pair produces no estimate to compare. (Not producing an estimate
    // avoids the silent near-zero beta.)
    assert_eq!(
        screening_only_row.error_kind.as_deref(),
        Some("degenerate_response"),
        "screening alone cannot rescue the pair: got {:?}",
        screening_only_row.error_kind
    );
    assert_eq!(screening_only_row.beta, None);
    assert!(
        reference_row.beta.is_some(),
        "the reference must have an estimate, or 'screening alone falls short' \
         would be vacuous"
    );

    let (self_only, _, _) = run("self_only", &["age", "age_copy", "bmi"], false)?;
    let self_only_row = self_only.get(&key).expect("self-only ldl x bmi row");
    assert_eq!(
        self_only_row.error_kind.as_deref(),
        Some("singular_design"),
        "self-exclusion alone leaves the duplicated covariate, so the design is \
         still rank deficient and the pair fails: got {:?}",
        self_only_row.error_kind
    );

    Ok(())
}

/// EXCEPTION-SLOT PRECEDENCE. A row carries one `error_kind`, so a binary
/// response that is also a covariate can contend for it: self-exclusion fires,
/// and IRLS on the narrowed design may still fall back to OLS.
///
/// `logistic_ols_fallback` wins the row, because it changed the estimate's
/// interpretation, whereas self-exclusion produced the *correct* estimate for a
/// deliberately narrowed design. The ledger still counts both, so
/// `exceptions_per_kind` remains complete — that is what makes yielding the row
/// slot safe. Pinned end to end so the precedence cannot drift silently.
#[test]
fn logistic_fallback_wins_the_row_but_both_exceptions_are_counted() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let predictor_dir = tmp.path().join("p");
    let response_dir = tmp.path().join("r");
    let covariate_dir = tmp.path().join("c");
    let output_dir = tmp.path().join("out");

    // A perfectly separable binary response: `sep` is 1 exactly when `ldl` is
    // above its midpoint, so IRLS diverges and falls back to OLS.
    //
    // Thresholded on `ldl`'s VALUE, not on the sample index: `self_cov_ldl` is
    // periodic in `i` (it is driven by `i % 11` and `i % 7`), so `i >= N / 2`
    // would not separate on `ldl` at all and the pair would converge — leaving
    // this test unable to produce the fit-time exception it exists to pin.
    let ids = Series::new("person_id".into(), sample_ids());
    let ldl = self_cov_column("ldl");
    let ldl_midpoint = {
        let lo = ldl.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = ldl.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    };
    let sep: Vec<i64> = ldl.iter().map(|&v| i64::from(v > ldl_midpoint)).collect();
    assert!(
        sep.contains(&0) && sep.contains(&1),
        "the separable fixture needs both classes present"
    );
    write_self_cov_columns(&predictor_dir, &["ldl"])?;
    write_parquet(
        &response_dir,
        "data.parquet",
        DataFrame::new_infer_height(vec![
            ids.clone().into(),
            Series::new("sep".into(), sep.clone()).into(),
        ])?,
    )?;
    // `sep` is also a covariate, so the pair self-excludes it.
    write_parquet(
        &covariate_dir,
        "data.parquet",
        DataFrame::new_infer_height(vec![
            ids.into(),
            Series::new("age".into(), self_cov_column("age")).into(),
            Series::new(
                "sep".into(),
                sep.iter().map(|&v| v as f64).collect::<Vec<f64>>(),
            )
            .into(),
        ])?,
    )?;

    let mut config = base_config(
        &predictor_dir,
        &response_dir,
        &covariate_dir,
        &output_dir,
        WriteMode::Overwrite,
    );
    config.covariate_list = Some(vec!["age".to_string(), "sep".to_string()]);
    let summary = run_pheno_assoc(config)?;

    let rows = self_cov_rows(&read_results(&output_dir)?)?;
    let row = rows
        .get(&("ldl".to_string(), "sep".to_string()))
        .expect("ldl x sep row");

    assert_eq!(
        row.error_kind.as_deref(),
        Some("logistic_ols_fallback"),
        "the fit-time exception must win the single row slot: it changed the \
         estimate's interpretation, while self-exclusion produced the correct \
         estimate for the intended design"
    );
    assert!(
        row.beta.is_some(),
        "the row is still a result row under either kind"
    );

    // The self-exclusion is not lost: the ledger recorded it too, so run-level
    // triage still sees that a covariate was dropped for this pair.
    let counts = exceptions_per_kind(&output_dir, &summary.run_id)?;
    assert_eq!(
        counts.get("logistic_ols_fallback").copied(),
        Some(1),
        "the winning kind is counted: {counts:?}"
    );
    assert_eq!(
        counts.get("self_covariate_excluded").copied(),
        Some(1),
        "and the yielding kind is ALSO counted, so ceding the row slot loses no \
         information: {counts:?}"
    );
    assert_eq!(
        self_covariate_exclusions_in_metadata(&output_dir, &summary.run_id)?,
        Some(std::collections::BTreeMap::from([(
            "sep".to_string(),
            "sep".to_string()
        )])),
        "and the metadata map records the collision independently of the row"
    );

    Ok(())
}

/// SELF-EXCLUSION ON THE LOGISTIC PATH. A **binary** response that is also a
/// covariate must produce exactly the estimates of a run that never listed the
/// covariate at all.
///
/// This is the logistic twin of `screening_and_self_exclusion_compose_on_the_same_pair`
/// (which is linear-only), and it covers a genuinely different code path: the
/// linear fit reads its slope from the covariate residualization, while the
/// logistic fit assembles the wide design `[1, cov.., predictor]` into a
/// separate reused buffer. Narrowing shrinks only that buffer's filled prefix,
/// so a wide design returned at the full allocated width carries trailing
/// columns never written for the pair — a finite, plausible, wrong odds ratio
/// with no failure signal.
///
/// Runs with `block_size` > 1 and multiple predictors so the narrowed pair is
/// fitted through buffers a full-width pair already used, which is what puts
/// live values (rather than zeros) in the stale columns.
#[test]
fn a_binary_response_that_is_also_a_covariate_matches_the_covariate_free_run(
) -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;

    // A binary response driven by `bmi` but not separable by it: flip a
    // deterministic slice of labels so IRLS converges and the row is a real
    // logistic estimate rather than an OLS fallback.
    let bmi = self_cov_column("bmi");
    let bmi_midpoint = {
        let lo = bmi.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = bmi.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    };
    let binary: Vec<f64> = bmi
        .iter()
        .enumerate()
        .map(|(i, &v)| f64::from((v > bmi_midpoint) ^ (i % 4 == 0)))
        .collect();

    let run = |label: &str, covariates: &[&str]| -> Result<_, Box<dyn Error>> {
        let predictor_dir = tmp.path().join(format!("{label}_p"));
        let response_dir = tmp.path().join(format!("{label}_r"));
        let covariate_dir = tmp.path().join(format!("{label}_c"));
        let output_dir = tmp.path().join(format!("{label}_out"));
        let ids = Series::new("person_id".into(), sample_ids());

        // Two predictors so one pair fits before the colliding pair does,
        // priming the shared buffers at full covariate width.
        write_self_cov_columns(&predictor_dir, &["hdl", "ldl"])?;
        // `binary` is the response under test; its name is `bmi` so it collides
        // with the `bmi` covariate by name, exactly as an operator listing a
        // phenotype as both a covariate and a fitted axis would.
        write_parquet(
            &response_dir,
            "data.parquet",
            DataFrame::new_infer_height(vec![
                ids.clone().into(),
                Series::new("bmi".into(), binary.clone()).into(),
            ])?,
        )?;

        let mut columns: Vec<Column> = vec![ids.into()];
        for name in covariates {
            // The `bmi` covariate must hold the *quantitative* bmi values, so
            // dropping it genuinely changes the design (a covariate identical to
            // the 0/1 response would instead make the design singular and mask
            // the comparison as a mutual failure).
            columns.push(Series::new((*name).into(), self_cov_column(name)).into());
        }
        write_parquet(
            &covariate_dir,
            "data.parquet",
            DataFrame::new_infer_height(columns)?,
        )?;

        let mut config = base_config(
            &predictor_dir,
            &response_dir,
            &covariate_dir,
            &output_dir,
            WriteMode::Overwrite,
        );
        config.covariate_list = Some(covariates.iter().map(|s| s.to_string()).collect());
        let summary = run_pheno_assoc(config)?;
        let rows = self_cov_rows(&read_results(&output_dir)?)?;
        Ok((rows, summary.run_id, output_dir))
    };

    // The colliding run lists `bmi` as a covariate; self-exclusion drops it per
    // pair. The reference run never lists it, so its design is the one the
    // colliding run's narrowing should reproduce.
    let (colliding, run_id, output_dir) = run("logistic_self", &["age", "bmi"])?;
    let (reference, _, _) = run("logistic_ref", &["age"])?;

    for predictor in ["hdl", "ldl"] {
        let key = (predictor.to_string(), "bmi".to_string());
        let got = colliding.get(&key).expect("colliding row");
        let want = reference.get(&key).expect("reference row");

        assert_eq!(
            want.error_kind, None,
            "{predictor}: the reference logistic pair must converge, or the \
             comparison below is between two failure rows"
        );
        assert_eq!(
            got.error_kind.as_deref(),
            Some("self_covariate_excluded"),
            "{predictor}: the colliding pair reports the exclusion, not a fit \
             failure"
        );
        assert_eq!(
            got.beta, want.beta,
            "{predictor}: a self-excluded binary-response pair must be \
             bit-identical to a run that never listed the covariate"
        );
        assert_eq!(got.standard_error, want.standard_error, "{predictor}");
        assert_eq!(got.p_value, want.p_value, "{predictor}");
        assert_eq!(got.test_statistic, want.test_statistic, "{predictor}");
    }

    assert_eq!(
        self_covariate_exclusions_in_metadata(&output_dir, &run_id)?,
        Some(std::collections::BTreeMap::from([(
            "bmi".to_string(),
            "bmi".to_string()
        )])),
        "the exclusion is recorded in the run metadata"
    );

    // The dropped covariate is load-bearing: a run that KEEPS a bmi-valued
    // covariate for this response reaches different numbers, so the equalities
    // above cannot be coincidentally satisfied by an unnarrowed design. Uses
    // `bmi_alias` (value-identical to `bmi`, different name) so self-exclusion
    // cannot see it.
    let (unnarrowed, _, _) = run("logistic_keep", &["age", "bmi_alias"])?;
    let unnarrowed_row = unnarrowed
        .get(&("ldl".to_string(), "bmi".to_string()))
        .expect("unnarrowed row");
    assert_ne!(
        unnarrowed_row.beta,
        reference
            .get(&("ldl".to_string(), "bmi".to_string()))
            .unwrap()
            .beta,
        "keeping a bmi-valued covariate must change the estimate, or a leaked \
         trailing column would be undetectable"
    );

    Ok(())
}
